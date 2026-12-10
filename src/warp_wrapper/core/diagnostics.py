"""Solver diagnostics: the phase timer, linear-system dumps and guards.

Three parts, in this order: the phase timer (``profile_phases``), the
linear-system dumps (``debug_dump_linear_system``) and the guard for solver
configurations that silently change the answer.  None of them changes a result.

Phase timer for the solver's build and Newton phases (``profile_phases``)
-------------------------------------------------------------------------
The solver has no other timers, so every later stage that claims a speed-up
(C5 GMG, C6 fast paths, C8 assembly) measures it with this one.  It is a
process-global timer because the phases it brackets live in free functions
(``condense_bsr_inplace``, ``solve_linear_system``, ``solve_jaxamg``) that
never see the field object.

Off (the default) it costs one global lookup and a ``None`` test per hook:
``section`` hands back a shared ``nullcontext`` and ``timed`` calls straight
through, so nothing is synchronised and nothing is recorded.  On, each section
boundary synchronises Warp and Torch, so a section's time is the GPU work
launched inside it rather than the time Python took to enqueue it.  Those
synchronisations serialise the GPU pipeline, so totals with the timer on are an
upper bound on the unprofiled wall time; compare timings only between runs that
both had it on, on the same device.

Sections nest.  A section's time includes its children.  A section opened while
one of the same name is already open is not timed again, so a subclass override
that calls ``super()`` through two timed methods is counted once.

Linear-system dumps for ``debug_dump_linear_system`` (one .npz per Newton solve)
--------------------------------------------------------------------------------
Written from ``AbstractField.step`` after condensation and the Dirichlet
projection, immediately before ``solve_linear_system``: exactly the (K, b) the
Krylov solver receives.  The stored systems feed the GMG work (C5) and offline
solver studies, so each file is self-describing:

* ``K_offsets``, ``K_columns``, ``K_values`` -- BSR arrays trimmed to nnz;
  ``K_values`` is ``(nnz, bs, bs)``.  ``K_shape`` = (nrow, ncol, bs);
* ``b`` -- ``(n, bs)`` right-hand side (masked: zero on constrained DOFs);
* ``free_mask`` -- ``(n, bs)`` 1 on free DOFs, 0 on Dirichlet and slave DOFs;
  ``dirichlet_free_mask`` excludes slaves from the constrained set;
* ``node_positions`` -- ``(n, dim)``; octree keys do not exist before C1a;
* ``element_levels`` -- leaf level relative to the finest element (octree
  meshes; empty otherwise);
* ``edge_hanging``, ``face_hanging`` -- the constraint rows, as the solver
  holds them;
* scalars: ``newton_iteration``, ``solve_index``, ``load_scale``,
  ``tape_pass`` (the post-convergence assembly the adjoint reuses),
  ``config_hash`` (sha256 of the scalar parameters), ``precision``.

File name: ``sys_{solve_index:04d}_it{iteration:03d}[_tape].npz``, where
``solve_index`` counts ``step()`` calls of this field.

Non-fatal guards for solver configurations that silently change the answer
--------------------------------------------------------------------------
``linear_solver="matrix_free_cg"`` applies only the bulk tangent integrand in
its matvec (abstract_field.py, the matrix-free branch of ``step``).  It never
calls ``_add_to_tangent``, so on a field that adds tangent terms there -- the
diffuse Nitsche boundary terms of ``NitscheNeoHookean`` -- the Krylov solve
uses a different operator from the residual it is meant to reduce.  Newton
then converges slowly or not at all, and the adjoint (which reuses the same
matvec) is wrong.  Today nothing says so.  ``nitsche_matrix_free_guard``
decides what happens: "warn" (default) logs once per class, "raise" refuses,
"off" is silent.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import time
import warnings

import numpy as np
import torch


# ===========================================================================
# Phase timer
# ===========================================================================


_TIMER = None  # the active PhaseTimer, or None when the timer is off
_NULL = contextlib.nullcontext()


def _synchronize():
    try:
        import warp as wp

        wp.synchronize()
    except Exception:  # noqa: BLE001 -- timing must never break a solve
        pass
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
    except Exception:  # noqa: BLE001
        pass


class PhaseTimer:
    """Accumulates wall time per named section, with device synchronisation."""

    def __init__(self, sync: bool = True):
        self.sync = bool(sync)
        self._totals: dict[str, float] = {}
        self._counts: dict[str, int] = {}
        self._max: dict[str, float] = {}
        self._open: list[str] = []
        self._order: list[str] = []

    # -- recording ---------------------------------------------------------
    def start(self, name: str):
        """Open section *name*; returns a token for :meth:`stop` (or None)."""
        if name in self._open:
            return None
        if self.sync:
            _synchronize()
        self._open.append(name)
        return (name, time.perf_counter())

    def stop(self, token) -> None:
        if token is None:
            return
        if self.sync:
            _synchronize()
        name, t0 = token
        dt = time.perf_counter() - t0
        # Pop the innermost matching entry; sections are well nested in
        # practice, but an exception path must not corrupt the stack.
        for i in range(len(self._open) - 1, -1, -1):
            if self._open[i] == name:
                del self._open[i]
                break
        if name not in self._totals:
            self._order.append(name)
            self._totals[name] = 0.0
            self._counts[name] = 0
            self._max[name] = 0.0
        self._totals[name] += dt
        self._counts[name] += 1
        if dt > self._max[name]:
            self._max[name] = dt

    @contextlib.contextmanager
    def section(self, name: str):
        token = self.start(name)
        try:
            yield
        finally:
            self.stop(token)

    def add(self, name: str, seconds: float, count: int = 1) -> None:
        """Record an externally measured duration under *name*."""
        if name not in self._totals:
            self._order.append(name)
            self._totals[name] = 0.0
            self._counts[name] = 0
            self._max[name] = 0.0
        self._totals[name] += float(seconds)
        self._counts[name] += int(count)
        self._max[name] = max(self._max[name], float(seconds))

    # -- reading -----------------------------------------------------------
    def report(self) -> dict:
        """``{name: {"total_s", "count", "mean_s", "max_s"}}`` in first-seen order."""
        out = {}
        for name in self._order:
            n = self._counts[name]
            tot = self._totals[name]
            out[name] = {
                "total_s": tot,
                "count": n,
                "mean_s": tot / n if n else 0.0,
                "max_s": self._max[name],
            }
        return out

    def reset(self) -> None:
        self._totals.clear()
        self._counts.clear()
        self._max.clear()
        self._order.clear()
        self._open.clear()

    def format(self) -> str:
        rep = self.report()
        if not rep:
            return "PhaseTimer: no sections recorded"
        width = max(len(k) for k in rep)
        lines = ["PhaseTimer (s, device-synchronised; nested sections include children):"]
        for k, v in rep.items():
            lines.append(
                f"  {k:<{width}}  total {v['total_s']:9.4f}  n {v['count']:6d}  "
                f"mean {v['mean_s']:9.5f}  max {v['max_s']:9.5f}"
            )
        return "\n".join(lines)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.report(), f, indent=2)


# ---------------------------------------------------------------------------
# Process-global switch and the hooks the solver calls
# ---------------------------------------------------------------------------


def enable(sync: bool = True) -> PhaseTimer:
    """Turn the phase timer on (idempotent) and return the active timer."""
    global _TIMER
    if _TIMER is None:
        _TIMER = PhaseTimer(sync=sync)
    return _TIMER


def disable() -> None:
    global _TIMER
    _TIMER = None


def get_timer():
    """The active :class:`PhaseTimer`, or None when the timer is off."""
    return _TIMER


def section(name: str):
    """Context manager for one section; a shared no-op when the timer is off."""
    t = _TIMER
    if t is None:
        return _NULL
    return t.section(name)


def start(name: str):
    """Statement-style hook: ``tok = start(name)`` ... ``stop(tok)``."""
    t = _TIMER
    if t is None:
        return None
    return t.start(name)


def stop(token) -> None:
    if token is None:
        return
    t = _TIMER
    if t is not None:
        t.stop(token)


def timed(name: str):
    """Decorator that times every call of the wrapped function as *name*."""

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            t = _TIMER
            if t is None:
                return fn(*args, **kwargs)
            token = t.start(name)
            try:
                return fn(*args, **kwargs)
            finally:
                t.stop(token)

        return wrapper

    return deco


# ===========================================================================
# Linear-system dumps
# ===========================================================================


def config_hash(params) -> str:
    """sha256 of the JSON-serialisable scalar parameters, sorted by key."""
    flat = {}
    for k in sorted(params.keys()):
        v = params[k]
        if isinstance(v, (bool, int, float, str)) or v is None:
            flat[k] = v
        elif isinstance(v, (list, tuple)) and all(
            isinstance(x, (bool, int, float, str)) for x in v
        ):
            flat[k] = list(v)
    return hashlib.sha256(json.dumps(flat, sort_keys=True).encode()).hexdigest()


def _bsr_numpy(K):
    nrow = int(K.nrow)
    offsets = K.offsets.numpy()[: nrow + 1].copy()
    nnz = int(offsets[-1])
    columns = K.columns.numpy()[:nnz].copy()
    values = K.values.numpy()[:nnz].copy()
    bs = int(K.block_shape[0])
    values = values.reshape(nnz, bs, bs)
    return offsets, columns, values, (nrow, int(K.ncol), bs)


def dump_linear_system(field, K, b, iteration, tape_pass=False):
    if not field.params.get("debug_dump_linear_system", False):
        return None
    # One solve index per step() call: a new index starts at iteration 0.
    if iteration == 0 and not tape_pass:
        field._dump_solve_index = getattr(field, "_dump_solve_index", -1) + 1
    solve_index = max(getattr(field, "_dump_solve_index", 0), 0)
    only = field.params.get("debug_dump_iteration", None)
    if only is not None and int(only) != int(iteration):
        return None

    out_dir = field.params.get("debug_dump_dir", None) or os.path.join(
        field.path, "linear_systems"
    )
    os.makedirs(out_dir, exist_ok=True)

    offsets, columns, values, shape = _bsr_numpy(K)
    data = {
        "K_offsets": offsets,
        "K_columns": columns,
        "K_values": values,
        "K_shape": np.asarray(shape, dtype=np.int64),
        "b": b.numpy().copy(),
        "free_mask": field.free_mask_wp.numpy().copy(),
        "dirichlet_free_mask": field.dirichlet_free_mask_wp.numpy().copy(),
        "node_positions": field._node_positions_torch().detach().cpu().numpy(),
        "newton_iteration": np.int64(iteration),
        "solve_index": np.int64(solve_index),
        "load_scale": np.float64(getattr(field, "current_load_scale", 1.0)),
        "tape_pass": np.bool_(tape_pass),
        "config_hash": np.str_(config_hash(field.params)),
        "precision": np.str_("f64" if field.use_mixed_precision else "f32"),
    }
    elems = getattr(field, "_prev_octree_elements", None)
    if elems is not None and field.params.get("octree_mesh", None) is not None:
        from .octree_cut import element_levels

        nodes = getattr(field, "_prev_octree_nodes")
        data["element_levels"] = (
            element_levels(nodes, elems).to(torch.int8).cpu().numpy()
        )
    else:
        data["element_levels"] = np.zeros(0, dtype=np.int8)
    for slaves, masters, _w in getattr(field, "affine_constraints", []):
        rows = torch.cat([slaves.reshape(-1, 1).long(), masters.long()], dim=1)
        key = "edge_hanging" if masters.shape[1] == 2 else "face_hanging"
        data[key] = rows.cpu().numpy().astype(np.int32)

    suffix = "_tape" if tape_pass else ""
    path = os.path.join(out_dir, f"sys_{solve_index:04d}_it{int(iteration):03d}{suffix}.npz")
    np.savez(path, **data)
    return path


# ===========================================================================
# Solver configuration guards
# ===========================================================================


_WARNED_CLASSES = set()


def _adds_tangent_terms(field) -> bool:
    from .abstract_field import AbstractField

    return type(field)._add_to_tangent is not AbstractField._add_to_tangent


def matrix_free_guard(field):
    mode = str(field.params.get("nitsche_matrix_free_guard", "warn")).lower()
    if mode == "off" or not _adds_tangent_terms(field):
        return
    if mode not in ("warn", "raise"):
        raise ValueError(
            f"nitsche_matrix_free_guard must be 'warn', 'raise' or 'off', got {mode!r}"
        )
    cls = type(field).__name__
    msg = (
        f"linear_solver='matrix_free_cg' on {cls}: the matrix-free matvec omits "
        f"the _add_to_tangent terms (the Nitsche boundary tangent), so Newton "
        f"and the adjoint use the wrong operator.  Use linear_solver='cg'."
    )
    if mode == "raise":
        raise RuntimeError(msg)
    if cls in _WARNED_CLASSES:
        return
    _WARNED_CLASSES.add(cls)
    log = getattr(field, "log", None)
    if callable(log):
        log("WARNING: " + msg)
    warnings.warn(msg, RuntimeWarning, stacklevel=2)
