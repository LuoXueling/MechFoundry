"""Stage C5a benchmark: GMG on elasticity boxes, against AMGX (today's settings).

For each case and depth it builds the box cut, assembles the condensed,
projected elasticity system (``src/warp_wrapper/tests/gmg_box_problem.py``)
and measures

* GMG: hierarchy sizes, operator complexity, V-cycle cost; times of
  ``setup_topology`` (torch, symbolic levels and prolongations), the first
  ``update_values`` (Warp patterns + numeric), a repeated ``update_values``
  (numeric only), one V-cycle, and PCG iterations and time to 1e-8 (f64) and
  to AMGX's own tolerance;
* AMGX through ``solve_jaxamg`` with MechFoundry's current configuration
  (f32: scalar AMGX, tolerance 5e-6; f64: block-3 AMGX, tolerance 1e-6):
  cold time (CSR prep, upload, setup, solve), warm time (``reuse_setup``) and
  iterations.

Run only through the GPU gate, e.g.::

    gpu_run.sh 1 c5a_bench -- python experiments/octree_gmg/bench_gmg_box.py --out results.json

Cases: ``beam`` (uniform box 1 x 1/4 x 1/4, fixed at x = 0), ``face`` (unit
cube graded from level 3 toward x = 0, width 2, fixed at x = 1) and
``face5`` / ``edge5`` (graded from level 5 toward x = 0 / the edge
x = y = 0, width 2, fixed at x = 1: clamping coarsens weakly near the base
level).  Graded cases run three hierarchies: family merges (``gmg``, the default,
fix 2), clamp only (``gmg_clamp``) and clamp + skipping weak levels
(``gmg_clamp_skip``, fix 1).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "warp_wrapper"))
sys.path.insert(0, str(REPO / "src" / "warp_wrapper" / "tests"))
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
import warp as wp  # noqa: E402

wp.config.log_level = wp.LOG_WARNING

from core.gmg import GMGHierarchy, GMGOptions, solve_gmg  # noqa: E402
from gmg_box_problem import box_cut, box_system  # noqa: E402

CASES = {
    "beam": dict(cut=dict(extent=(1.0, 0.25, 0.25)), fixed="x0"),
    "face": dict(cut=dict(base_level=3, toward="face", width=2.0), fixed="x1"),
    "face5": dict(cut=dict(base_level=5, toward="face", width=2.0), fixed="x1"),
    "edge5": dict(cut=dict(base_level=5, toward="edge", width=2.0), fixed="x1"),
}
# hierarchy variants: (skip_weak_ratio, coarsening)
VARIANTS = {"gmg": (None, "family"), "gmg_clamp": (None, "clamp"), "gmg_clamp_skip": (0.6, "clamp")}


def _t(dev):
    wp.synchronize_device(dev)
    return time.perf_counter()


def run_gmg(s, dev, precision, skip, coarsening="clamp", reps=20):
    out = {}
    K, b, cut = s["K"], s["b"], s["cut"]
    h = GMGHierarchy(GMGOptions(skip_weak_ratio=skip, coarsening=coarsening), device=dev)
    t0 = _t(dev)
    h.setup_topology(cut, s["free"])
    t1 = _t(dev)
    h.update_values(K)
    t2 = _t(dev)
    out["setup_topology_s"] = t1 - t0
    out["first_update_s"] = t2 - t1
    out["first_update_parts"] = dict(h._timings)
    upd = []
    for _ in range(3):
        ta = _t(dev)
        h.update_values(K)
        upd.append(_t(dev) - ta)
    out["update_values_s"] = min(upd)
    out["update_parts"] = {k: h._timings[k] for k in ("rap_s", "smoother_s", "coarse_s")}
    z = wp.zeros_like(b)
    h.vcycle(b, z)
    ta = _t(dev)
    for _ in range(reps):
        h.vcycle(b, z)
    out["vcycle_ms"] = 1e3 * (_t(dev) - ta) / reps
    from warp.sparse import bsr_mv

    y = wp.zeros_like(b)
    ta = _t(dev)
    for _ in range(reps):
        bsr_mv(K, b, y)
    out["fine_matvec_ms"] = 1e3 * (_t(dev) - ta) / reps
    st = h.stats()
    out["levels"] = st["levels"]
    out["operator_complexity"] = st["operator_complexity"]
    out["vcycle_fine_matvecs"] = st["vcycle_fine_matvecs"]
    out["free_ratios"] = st["free_ratios"]
    tols = {"f64": [1e-8, 1e-6], "f32": [1e-5, 5e-6]}[precision]
    for tol in tols:
        for krylov in ("cg", "fcg") if precision == "f32" else ("cg",):
            hist = []
            ta = _t(dev)
            try:
                _, it, res = solve_gmg(K, b, h, tol=tol, maxiter=200, krylov=krylov, history=hist)
                err = None
            except RuntimeError as e:  # report, do not abort the sweep
                it, res, err = None, None, str(e)
            out[f"pcg_{krylov}_{tol:g}"] = dict(
                iterations=it, true_rel_res=res, time_s=_t(dev) - ta, error=err
            )
    out["total_first_solve_s"] = (
        out["setup_topology_s"] + out["first_update_s"] + out[f"pcg_cg_{tols[1]:g}"]["time_s"]
    )
    out["newton5_s"] = (
        out["setup_topology_s"] + out["first_update_s"] + 4 * out["update_values_s"]
        + 5 * out[f"pcg_cg_{tols[1]:g}"]["time_s"]
    )
    del h
    return out


def run_amgx(s, dev, precision):
    from core.jax_amg_solver import jaxamg_availability, solve_jaxamg

    ok, why = jaxamg_availability()
    if not ok:
        return {"error": f"JAX-AMG unavailable: {why}"}
    mp = precision == "f64"
    out = {}
    cache = {}
    try:
        ta = _t(dev)
        x, it, res = solve_jaxamg(s["K"], s["b"], use_mixed_precision=mp, cache=cache, device=dev)
        out["cold_s"] = _t(dev) - ta
        out["iterations"] = it
        out["amgx_residual"] = res
        warm = []
        for _ in range(3):
            ta = _t(dev)
            x, it2, _ = solve_jaxamg(s["K"], s["b"], use_mixed_precision=mp, cache=cache, device=dev)
            warm.append(_t(dev) - ta)
        out["warm_s"] = min(warm)
        out["warm_iterations"] = it2
        from warp.sparse import bsr_mv

        r = wp.clone(s["b"])
        bsr_mv(s["K"], x, r, alpha=-1.0, beta=1.0)
        bn = float(wp.utils.array_inner(s["b"], s["b"])) ** 0.5
        out["true_rel_res"] = float(wp.utils.array_inner(r, r)) ** 0.5 / bn
        out["newton5_s"] = out["cold_s"] + 4 * out["warm_s"]
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="beam,face,face5,edge5")
    ap.add_argument("--variants", default="gmg,gmg_clamp,gmg_clamp_skip")
    ap.add_argument("--amgx-only", action="store_true")
    ap.add_argument("--depths", default="5,6,7,8")
    ap.add_argument("--precisions", default="f64,f32")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-amgx", action="store_true")
    ap.add_argument("--out", default="bench_gmg_box.json")
    args = ap.parse_args()
    dev = args.device
    results = []
    if os.path.exists(args.out):
        results = json.load(open(args.out))
    for case in args.cases.split(","):
        spec = CASES[case]
        for depth in [int(d) for d in args.depths.split(",")]:
            tdev = "cpu" if dev == "cpu" else "cuda:0"
            t0 = time.perf_counter()
            cut = box_cut(depth=depth, device=tdev, **spec["cut"])
            for prec in args.precisions.split(","):
                ta = time.perf_counter()
                s = box_system(cut, precision=prec, fixed_face=spec["fixed"], device=dev)
                row = dict(case=case, depth=depth, precision=prec, nodes=cut.n_nodes, elems=cut.n_elems,
                           free_dofs=int(s["free"].sum()), hanging=int(s["is_slave"].sum()),
                           K_nnz_blocks=int(s["K"].nnz), build_s=time.perf_counter() - ta + (ta - t0))
                variants = args.variants.split(",") if case != "beam" else ["gmg"]
                if args.amgx_only:
                    variants = []
                for key in variants:
                    skip, co = VARIANTS[key]
                    row[key] = run_gmg(s, dev, prec, skip, co)
                    gc.collect()
                if not args.no_amgx and dev != "cpu":
                    row["amgx"] = run_amgx(s, dev, prec)
                print(json.dumps(_brief(row)), flush=True)
                results.append(row)
                json.dump(results, open(args.out, "w"), indent=1)
                del s
                gc.collect()
                torch.cuda.empty_cache() if dev != "cpu" else None


def _brief(row):
    out = {k: row[k] for k in ("case", "depth", "precision", "nodes", "free_dofs")}
    for key in VARIANTS:
        g = row.get(key)
        if g:
            pc = {k: v["iterations"] for k, v in g.items() if k.startswith("pcg_")}
            out[key] = dict(levels=[lv["free_dofs"] for lv in g["levels"]], oc=round(g["operator_complexity"], 2),
                            setup=round(g["setup_topology_s"], 3), first_upd=round(g["first_update_s"], 3),
                            upd=round(g["update_values_s"], 4), vc_ms=round(g["vcycle_ms"], 2), its=pc,
                            t=round(g[[k for k in g if k.startswith("pcg_cg_")][-1]]["time_s"], 3))
    if "amgx" in row:
        a = row["amgx"]
        out["amgx"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in a.items()}
    return out


if __name__ == "__main__":
    main()
