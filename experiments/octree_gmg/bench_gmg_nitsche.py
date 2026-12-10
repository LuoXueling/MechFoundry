"""Stage C5b/C5c: GMG against AMGX on diffuse-Nitsche Newton systems.

One process = one case (mesh, depth, precision), built as Probe B builds it
(``NitscheNeoHookean``, ``trim_exterior``, ε = h/2, 2×2×2 Gauss, hanging
constraints kept, support on the lowest 6 %, traction on the highest 6 %).
``forward()`` runs with ``cg_backend_assembled="gmg"``; every forward Newton
system is solved by GMG (its numbers are recorded) and, on request, also by
JAX-AMG with today's configuration on the same (K, b):

* ``--amgx first``: AMGX cold (fresh cache), resetup and warm on the first
  system; ``--amgx all``: warm AMGX on every system; ``--amgx none``.
* in float64 runs (``use_mixed_precision``; K is float32), each system is also
  solved with flexible CG under the same float32 hierarchy, and with
  ``--f64-hierarchy`` with a float64 hierarchy.

Newton continues with GMG's update (AMGX's if GMG fails and AMGX ran).

    gpu_run.sh 1 c5b -- python bench_gmg_nitsche.py --mesh sphere --depth 7 --precision f32 \\
        --out results/sphere_d7_f32.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (str(REPO), str(REPO / "src" / "warp_wrapper"), str(HERE / "goldens")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

BUNNY_STL = Path(os.environ.get(
    "MF_PROBE_BUNNY", "/tmp/claude-1000/s/827916125482/scratchpad/gmg/probes/meshes/bunny.stl"))


def sync():
    wp.synchronize()
    torch.cuda.synchronize()


def now():
    sync()
    return time.perf_counter()


class NvidiaSmiPeak:
    """Peak GPU memory of this process (all allocators), from nvidia-smi."""

    def __init__(self, period=0.1):
        self.period, self.peak_mib, self.pid = period, 0, os.getpid()
        self._stop = threading.Event()

    def _sample(self):
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                  "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            for line in out.strip().splitlines():
                pid, mem = [s.strip() for s in line.split(",")]
                if int(pid) == self.pid:
                    return int(mem)
        except Exception:
            pass
        return 0

    def _run(self):
        while not self._stop.is_set():
            self.peak_mib = max(self.peak_mib, self._sample())
            time.sleep(self.period)

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()


def make_mesh(name):
    import trimesh

    if name == "sphere":
        return trimesh.creation.icosphere(subdivisions=4, radius=0.5), 1.0
    if name == "beam":
        return trimesh.creation.box(extents=[1.75, 0.4375, 0.4375]), 1.0
    if name == "bunny":
        m = trimesh.load(os.fspath(BUNNY_STL), force="mesh")
        lo, hi = m.bounds
        return m, 0.5 * 1.16 * float(np.max(hi - lo))
    raise ValueError(name)


def build_solver(name, depth, precision, out_root, extra=None):
    from src.triposg_wrapper import trimesh_sdf
    from core.nitsche_field import NitscheNeoHookean

    mesh, half = make_mesh(name)
    gen = trimesh_sdf.trimesh_to_octree(
        mesh, bounds=(-half, -half, -half, half, half, half), init_octree_depth=4,
        octree_depth=depth, domain_length=2.0 * half, device="cuda", sdf_truncation=0.01)
    octree = {"nodes": gen["nodes"].to(torch.float32).cuda(),
              "elements": gen["elements"].long().cuda(),
              "sdf": gen["node_sdf"].to(torch.float32).cuda(),
              "domain_length": 2.0 * half}
    for k in ("edge_hanging", "face_hanging"):
        if k in gen:
            octree[k] = gen[k].cuda()
    lo, hi = np.asarray(mesh.bounds, dtype=float)
    d = 0.06 * float((hi - lo).max())
    ax = 0 if name == "beam" else 2
    a_lo, a_hi = float(lo[ax]) + d, float(hi[ax]) - d
    if ax == 0:
        fixed = lambda x, y, z: x < a_lo  # noqa: E731
        loaded = lambda x, y, z: x > a_hi  # noqa: E731
    else:
        fixed = lambda x, y, z: z < a_lo  # noqa: E731
        loaded = lambda x, y, z: z > a_hi  # noqa: E731
    h_min = 2.0 * half / 2 ** depth
    f64 = precision == "f64"
    params = {
        "project_name": f"c5b_{name}_d{depth}_{precision}",
        "output_root": os.fspath(out_root),
        "octree_mesh": octree, "phase_field_epsilon": 0.5 * h_min,
        "relative_tol": 1e-6 if f64 else 1e-3, "use_mixed_precision": f64, "tangent_f64": False,
        "cg_backend_assembled": "gmg", "async_io": False, "trim_exterior": True,
        "dirichlet_bcs_dict": {fixed: 0.0}, "neumann_bcs_dict": {loaded: (0.0, 0.0, -0.02)},
        "output_per_step": 0, "line_search_enabled": False, "ew_enabled": False,
        "load_steps": 1, "E": 10.0, "nu": 0.3,
    }
    params.update(extra or {})
    sys.path.insert(0, os.fspath(REPO / "examples/analysis/bunny_nitsche"))
    solver = NitscheNeoHookean("config", override_params=params)
    return solver, {"h_min": h_min, "half": half, "n_elems_pre_trim": int(octree["elements"].shape[0])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--precision", default="f32", choices=["f32", "f64"])
    ap.add_argument("--amgx", default="first", choices=["none", "first", "all"])
    ap.add_argument("--f64-hierarchy", action="store_true")
    ap.add_argument("--max-iter", type=int, default=6)
    ap.add_argument("--load-steps", type=int, default=2)
    ap.add_argument("--gmg-options", default="{}", help="JSON dict of GMGOptions fields")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import core.abstract_field as af
    import core.gmg_backend as gb
    from core.gmg import GMGHierarchy, GMGOptions, solve_gmg
    import core.jax_amg_solver as jas

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rec = {"case": f"{args.mesh}_d{args.depth}_{args.precision}", "args": vars(args), "systems": []}
    orig_sls = af.solve_linear_system
    mp = args.precision == "f64"
    state = {"n": 0, "h64": None}

    def amgx_time(K, b, x0, cache, regime):
        if regime == "cold":
            import jaxamg

            jaxamg.clear_solver_cache()
            cache.clear()
        if regime == "resetup":
            cache["jaxamg_force_rebuild"] = True
        t = now()
        du, its, res = jas.solve_jaxamg(K, b, use_mixed_precision=mp, cache=cache, device="cuda", x0=x0)
        return du, {"its": int(its), "res": float(res), "s": now() - t}

    def wrap(K, b, **kw):
        if kw.get("cg_backend") != "gmg" or K is None:
            return orig_sls(K, b, **kw)
        cache = kw["_cache"]
        x0 = kw.get("x0")
        i = state["n"]
        state["n"] += 1
        h = cache["hierarchy"]
        r = {"index": i, "update": dict(cache["timings"])}
        if i == 0 and h is not None:
            st = h.stats()
            r["levels"] = [{k: lv[k] for k in ("clamp_level", "free_dofs", "nnz_blocks", "lambda_max",
                                                "coarsened_by")} for lv in st["levels"]]
            r["operator_complexity"] = st["operator_complexity"]
            r["vcycle_fine_matvecs"] = st["vcycle_fine_matvecs"]
        t = now()
        x = gb.solve(K, b, cache, use_mixed_precision=mp, x0=x0)
        r["gmg_wall_s"] = now() - t
        r["gmg"] = dict(cache["last"])
        r["dofs"] = 3 * K.nrow
        # V-cycle time
        if h is not None and h._values_ready and i == 0:
            lev0 = h.levels[0]
            rr = wp.zeros(lev0.n, dtype=lev0.b.dtype, device=lev0.b.device)
            zz = wp.zeros_like(rr)
            h.vcycle(rr, zz)
            t = now()
            for _ in range(5):
                h.vcycle(rr, zz)
            r["vcycle_s"] = (now() - t) / 5
        if mp and h is not None and h._values_ready:
            Ko = gb._outer_matrix(cache, K, wp.float64)
            info = {}
            t = now()
            _, its, tr = solve_gmg(Ko, b, h, tol=1e-6, x0=x0, krylov="fcg", relative_to_initial=True, info=info)
            r["gmg_fcg"] = {"iterations": its, "true_rel": tr, "solve_s": now() - t, **info}
            if args.f64_hierarchy:
                if state["h64"] is None:
                    state["h64"] = GMGHierarchy(GMGOptions(precision="f64"), device="cuda")
                    state["h64"].setup_topology(*_topology_args(af, cache))
                t = now()
                state["h64"].update_values(K)
                tu = now() - t
                info = {}
                t = now()
                _, its, tr = solve_gmg(Ko, b, state["h64"], tol=1e-6, x0=x0, relative_to_initial=True, info=info)
                r["gmg_h64"] = {"iterations": its, "true_rel": tr, "solve_s": now() - t, "update_s": tu, **info}
        xa = None
        if args.amgx == "all" or (args.amgx == "first" and i == 0):
            ac = state.setdefault("amgx_cache", {})
            try:
                if i == 0:
                    for reg in ("cold", "resetup", "warm", "warm"):
                        xa, r.setdefault("amgx", {})[reg] = amgx_time(K, b, x0, ac, reg)
                else:
                    xa, r["amgx"] = amgx_time(K, b, x0, ac, "warm")
                    r["amgx"] = {"warm": r["amgx"]}
            except Exception as e:  # noqa: BLE001
                r["amgx_error"] = str(e)[:300]
        rec["systems"].append(r)
        print(json.dumps(r, default=str), flush=True)
        if x is None:
            x = xa if xa is not None else None
        if x is None:
            # keep Newton going with GMG's unconverged iterate
            Ko = gb._outer_matrix(cache, K, wp.float64 if mp else K.scalar_type)
            vec = wp.types.vector(3, wp.float64 if mp else K.scalar_type)
            bb = wp.empty(len(b), dtype=vec, device=b.device)
            wp.utils.array_cast(in_array=b, out_array=bb)
            x, _, _ = solve_gmg(Ko, bb, h, tol=1e-6, maxiter=400)
        return x

    af.solve_linear_system = wrap
    with NvidiaSmiPeak() as mem:
        t = now()
        S, info = build_solver(args.mesh, args.depth, args.precision, out.parent / "solver_out" / rec["case"],
                               extra={"max_iter": args.max_iter, "load_steps": args.load_steps,
                                      "gmg_options": json.loads(args.gmg_options),
                                      "gmg_fallback": "native"})
        rec["build_s"] = now() - t
        rec.update(info)
        t = now()
        try:
            S.forward()
            rec["forward_ok"] = True
        except Exception as e:  # noqa: BLE001
            rec["forward_ok"] = False
            rec["forward_error"] = str(e)[:300]
        rec["forward_s"] = now() - t
    rec["peak_mib"] = mem.peak_mib
    rec["newton_iterations"] = getattr(S, "newton_iterations", None)
    gc = S._mesh_cache.get("gmg_cache") or {}
    rec["gmg_disabled"] = gc.get("disabled")
    out.write_text(json.dumps(rec, indent=1, default=str))
    its = [s["gmg"].get("iterations") for s in rec["systems"]]
    print("SUMMARY", rec["case"], "gmg its", its, "peak", mem.peak_mib, flush=True)


def _topology_args(af, cache):
    f = cache["field_ref"]()
    from core.octree_cut import OctreeCut

    return (OctreeCut.from_octree_dict(f.params.octree_mesh), f.free_mask_wp,
            getattr(f, "_constraint_groups", None) or None)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
