"""Phase timer for the solver's build and Newton phases (``profile_phases``).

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
synchronisations serialise the GPU pipeline, so totals with profiling on are an
upper bound on the unprofiled wall time; compare timings only between runs that
both had it on, on the same device.

Sections nest.  A section's time includes its children.  A section opened while
one of the same name is already open is not timed again, so a subclass override
that calls ``super()`` through two timed methods is counted once.
"""

from __future__ import annotations

import contextlib
import functools
import json
import time

_TIMER = None  # the active PhaseTimer, or None when profiling is off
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
    """Turn profiling on (idempotent) and return the active timer."""
    global _TIMER
    if _TIMER is None:
        _TIMER = PhaseTimer(sync=sync)
    return _TIMER


def disable() -> None:
    global _TIMER
    _TIMER = None


def get_timer():
    """The active :class:`PhaseTimer`, or None when profiling is off."""
    return _TIMER


def section(name: str):
    """Context manager for one section; a shared no-op when profiling is off."""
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
