"""MechFoundry glue for the GMG preconditioner (``cg_backend_assembled="gmg"``).

Stage C5b added it; since C5c it is the default.  Fields without an octree mesh
(grid meshes) and 2-D problems use AMGX automatically (``AbstractField.
_init_solver_cache`` and ``utils.solve_linear_system`` check the capability).

The hierarchy lives in a per-mesh cache dict (``_mesh_cache["gmg_cache"]``),
built lazily at the first solve on a mesh from
``OctreeCut.from_octree_dict(params.octree_mesh)`` (the trimmed mesh), the
field's free mask and its hanging-node constraint groups.  ``step()`` calls
:func:`update` after the Dirichlet projection of every tangent; the adjoint
receives the same cache dict, so it reuses the tape pass's values.

Precision.  The hierarchy follows ``K`` (MechFoundry's tangent is float32
unless ``tangent_f64``); if a float32 hierarchy fails (a coarse matrix that is
not positive semi-definite, a Lanczos breakdown), it is rebuilt once in
float64 before GMG falls back.  With ``use_mixed_precision`` the outer Krylov solve
runs in float64 on a float64 copy of ``K`` and the float32 V-cycle is the
preconditioner (vectors are cast at its boundary).

Tolerances default to JAX-AMG's (5e-6 relative in float32, 1e-6 in float64,
relative to ``‖b − K x₀‖`` as AMGX's ``RELATIVE_INI``), so the backends stop at
the same accuracy.  If GMG fails (no octree mesh, a non-SPD level, no
convergence within ``maxiter``) the solve is redone with ``gmg_fallback``
(default ``"amgx"``) and the reason is logged once per mesh.

Parameters read from the field (all optional):
``gmg_options`` (dict of :class:`~.gmg.GMGOptions` fields), ``gmg_tol``,
``gmg_maxiter``, ``gmg_fallback``.
"""

from __future__ import annotations

import time
import weakref

import warp as wp

__all__ = ["make_cache", "update", "solve"]


def make_cache(field):
    """An empty per-mesh GMG cache for ``field`` (no GPU work)."""
    p = field.params
    return {
        "field_ref": weakref.ref(field),
        "hierarchy": None,
        "options": dict(p.get("gmg_options", None) or {}),
        "tol": p.get("gmg_tol", None),
        "maxiter": p.get("gmg_maxiter", None),
        "fallback": str(p.get("gmg_fallback", "amgx")).lower(),
        "refresh_every": int(p.get("gmg_refresh_every", 8)),
        "disabled": None,  # reason string once GMG cannot be used on this mesh
        "update_count": 0,
        "K_outer": None,
        "timings": {},
        "last": {},
        "history": [],
    }


def _log(cache, msg):
    f = cache.get("field_ref")
    f = f() if f is not None else None
    if f is not None and hasattr(f, "log"):
        f.log(msg)


def _build(cache, K):
    """Topology set-up of the hierarchy (once per mesh)."""
    from .gmg import GMGHierarchy, GMGOptions
    from .octree_cut import OctreeCut

    field = cache["field_ref"]()
    if field is None:
        raise RuntimeError("the field that owns this GMG cache is gone")
    octree = field.params.get("octree_mesh", None)
    if octree is None:
        raise RuntimeError("GMG needs an octree mesh (params.octree_mesh)")
    t0 = time.perf_counter()
    cut = OctreeCut.from_octree_dict(octree)
    if cut.n_nodes != K.nrow:
        raise RuntimeError(f"octree cut has {cut.n_nodes} nodes, K has {K.nrow} block rows")
    opts = GMGOptions(**cache["options"])
    h = GMGHierarchy(opts, device=field.device)
    groups = getattr(field, "_constraint_groups", None) or None
    h.setup_topology(cut, field.free_mask_wp, groups)
    wp.synchronize_device(field.device)
    cache["timings"]["setup_topology_s"] = time.perf_counter() - t0
    cache["hierarchy"] = h
    return h


def _want_light(cache) -> bool:
    """Reuse λmax and the coarse factor of the last full update?

    Yes while the solves after it stay cheap: at most ``gmg_refresh_every``
    (default 8) light updates in a row, and the last solve needed at most
    ``max(2, ¼)`` more iterations than the first one after the full update.
    """
    h = cache.get("hierarchy")
    every = int(cache.get("refresh_every", 8))
    if h is None or not h._values_ready or every <= 0 or cache.get("force_full"):
        return False
    first, last = cache.get("full_its"), cache.get("last_its")
    if first is None or last is None or cache.get("since_full", 0) >= every:
        return False
    return last <= first + max(2, first // 4)


def update(cache, K, full: bool = False):
    """New tangent values: build the hierarchy if needed, then ``update_values``.

    Light updates (``GMGHierarchy.update_values(light=True)``) are used while
    ``_want_light`` allows; ``full=True`` forces a full one.  Never raises: a
    failure disables GMG for this mesh and the solves use the fallback backend.
    """
    if cache is None or cache.get("disabled"):
        return False
    try:
        h = cache["hierarchy"] or _build(cache, K)
        t0 = time.perf_counter()
        light = (not full) and _want_light(cache)
        h.update_values(K, light=light)
        light = bool(h._timings.get("light"))
        cache["force_full"] = False
        if light:
            cache["since_full"] = cache.get("since_full", 0) + 1
        else:
            cache["since_full"] = 0
            cache["full_its"] = None
        cache["last_light"] = light
        cache["update_count"] += 1
        cache["values_of"] = cache["update_count"]
        cache["timings"]["update_values_s"] = time.perf_counter() - t0
        cache["timings"]["update_detail"] = dict(h._timings)
        return True
    except Exception as e:  # noqa: BLE001 - every GMG failure falls back
        h = cache.get("hierarchy")
        if h is not None and h._precision == "f32" and h.opts.precision is None:
            # A float32 Galerkin product can lose positive (semi-)definiteness
            # on nearly singular systems (weak supports: the jackhammer's
            # rigid-mode stiffness ratio is about 1e-4).  Retry once with a
            # float64 hierarchy before giving up on GMG for this mesh.
            _log(cache, f"[GMG] float32 hierarchy failed ({type(e).__name__}: {e}); "
                        "retrying in float64")
            h.opts.precision = "f64"
            cache["options"]["precision"] = "f64"
            return update(cache, K)
        cache["disabled"] = f"{type(e).__name__}: {e}"
        _log(cache, f"[GMG] disabled on this mesh ({cache['disabled']}); "
                    f"solving with '{cache['fallback']}'")
        return False


def _outer_matrix(cache, K, scalar):
    """``K`` itself, or a cached copy of it in ``scalar`` precision."""
    if K.scalar_type == scalar:
        return K
    from warp.sparse import bsr_assign, bsr_copy

    Ko = cache.get("K_outer")
    key = (cache["update_count"], id(K))
    if Ko is not None and cache.get("K_outer_key") == key:
        return Ko
    if Ko is not None and Ko.nrow == K.nrow and Ko.scalar_type == scalar:
        bsr_assign(dest=Ko, src=K, structure_only=False)
    else:
        Ko = bsr_copy(K, scalar_type=scalar)
    cache["K_outer"] = Ko
    cache["K_outer_key"] = key
    return Ko


def solve(K, b, cache, use_mixed_precision=False, x0=None, debug_log=None):
    """GMG-preconditioned Krylov solve of ``K x = b``.

    Returns ``du`` (vector array in the outer precision) or ``None`` when GMG
    is unavailable or failed; the caller then uses the fallback backend.
    """
    from .gmg import solve_gmg

    if cache is None or cache.get("disabled"):
        return None
    h = cache.get("hierarchy")
    if h is None or not h._values_ready:
        if not update(cache, K):
            return None
        h = cache["hierarchy"]
    outer = wp.float64 if (use_mixed_precision or K.scalar_type == wp.float64) else wp.float32
    vec = wp.types.vector(length=3, dtype=outer)
    try:
        Ko = _outer_matrix(cache, K, outer)
        bb = b
        if b.dtype != vec:
            bb = wp.empty(len(b), dtype=vec, device=b.device)
            wp.utils.array_cast(in_array=b, out_array=bb)
        xx = None
        if x0 is not None:
            xx = x0
            if x0.dtype != vec:
                xx = wp.empty(len(x0), dtype=vec, device=x0.device)
                wp.utils.array_cast(in_array=x0, out_array=xx)
        tol = cache["tol"]
        if tol is None:
            tol = 1e-6 if outer == wp.float64 else 5e-6
        t0 = time.perf_counter()
        for attempt in (0, 1):
            info = {}
            err = None
            try:
                x, its, true_res = solve_gmg(
                    Ko, bb, h, tol=float(tol), maxiter=cache["maxiter"], x0=xx,
                    relative_to_initial=True, info=info,
                )
            except RuntimeError as e:
                err = e
            if (err is None and info.get("converged")) or attempt == 1 or not cache.get("last_light"):
                break
            # a light update (stale λmax / coarse factor) did not do: refresh fully, retry
            _log(cache, "[GMG] light update insufficient; full update and retry")
            if not update(cache, K, full=True):
                return None
        if err is not None:
            raise err
        t_solve = time.perf_counter() - t0
    except Exception as e:  # noqa: BLE001
        _log(cache, f"[GMG] solve failed ({type(e).__name__}: {e}); using '{cache['fallback']}'")
        cache["last"] = {"failed": str(e)}
        cache["history"].append(dict(cache["last"]))
        cache["force_full"] = True
        return None
    cache["last_its"] = its
    if cache.get("full_its") is None:
        cache["full_its"] = its
    cache["last"] = {"iterations": its, "true_rel": true_res, "solve_s": t_solve,
                     "light": bool(cache.get("last_light")), **info}
    cache["history"].append(dict(cache["last"]))
    if debug_log is not None:
        debug_log(f"[DEBUG] GMG PCG ({'float64' if outer == wp.float64 else 'float32'}): "
                  f"iters={its}, res={info.get('recursive_rel', float('nan')):.3e}")
    if not info.get("converged", False):
        _log(cache, f"[GMG] not converged in {its} iterations (rel {info.get('recursive_rel'):.2e}); "
                    f"using '{cache['fallback']}'")
        return None
    return x
