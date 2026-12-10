#!/usr/bin/env python
"""Record C0 golden outputs of MechFoundry's forward and shape-optimization paths.

A golden is a stored result that later code is compared with (compare_goldens.py).
Under the plan's change policy a merge is either a refactor, which must reproduce
the goldens within the measured run-to-run noise, or one replacement, which comes
with a change report against them and is then re-baselined.

Each case (golden_cases.py) runs in a fresh child process against the source tree
given by --repo (default: the tree this script sits in), so the same recorder
measures any branch, including the unmodified release.  Around the unmodified
solver it installs, by monkeypatching in the child only:

  * per Newton solve (``AbstractField.step``): load scale, Newton iterations,
    residual history, wall time;
  * per linear solve (``jax_amg_solver.solve_jaxamg``): AMGX iterations, final
    residual, whether the AMG set-up was rebuilt;
  * per ShapeOptTrimmed step: inner/outer topology hash and counts, Newton
    iterations, wall time; per objective evaluation: objective, SE, volume; per
    backward pass: gradient norms; every outer remesh: the leaf set, for the leaf
    churn C6c needs;
  * the phase timer (core/profiling.py) when the tree has it (C0 and later).

Output, per run set (``<golden_dir>/sets/<tag>/``):
  manifest.json                 commit, branch, dirty files, environment and package
                                versions, GPU snapshot, settings, date
  <case>/result.json            scalars, histories, topology hashes, timings
  <case>/fields.npz             displacement(s), node positions, gradients, SDF

Usage (GPU work only through the GPU gate):
  gpu_run.sh 1 goldens -- python record_goldens.py run --tag ref_a
  python record_goldens.py run --cases fwd_sphere_d7,so_cantilever --tag try
Options: --repo PATH  --golden-dir DIR (env MF_GOLDEN_DIR)  --no-profile
         --override key=json (solver override, repeatable; e.g. a replacement's switch)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_REPO = HERE.parents[2]
GOLDEN_DIR = Path(
    os.environ.get("MF_GOLDEN_DIR", "/mnt/hdd/xl2254/mechfoundry-ipc/baselines/goldens")
)
DEPENDENCY_SRC = Path(
    os.environ.get("MF_DEPENDENCY_SRC", "/mnt/hdd/xl2254/implicit_optimize/src/dependency")
)


# ---------------------------------------------------------------------------
# Environment facts (same conventions as baselines/bench50_subset/run_baseline.py)
# ---------------------------------------------------------------------------


def git_info(path):
    def run(*a):
        try:
            return subprocess.run(["git", "-C", str(path), *a], capture_output=True,
                                  text=True, timeout=60).stdout.strip()
        except Exception:  # noqa: BLE001
            return None
    status = run("status", "--porcelain")
    commit = run("rev-parse", "HEAD")
    rev_file = Path(path) / ".mf_revision"
    if not commit and rev_file.is_file():
        # An exported tree (git archive) records its commit in .mf_revision.
        return {"path": str(path), "commit": rev_file.read_text().strip(),
                "branch": None, "clean": True, "dirty_files": [], "exported": True}
    return {"path": str(path), "commit": commit,
            "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "clean": status == "", "dirty_files": (status or "").splitlines()[:50]}


def gpu_snapshot():
    def q(args):
        try:
            return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True,
                                  timeout=30).stdout.strip()
        except Exception as exc:  # noqa: BLE001
            return f"nvidia-smi failed: {exc}"
    return {"gpus": q(["--query-gpu=index,uuid,name,driver_version,utilization.gpu,"
                       "memory.used,memory.total", "--format=csv"]),
            "apps": q(["--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv"])}


def versions():
    out = {"python": sys.version.split()[0], "executable": sys.executable,
           "conda_env": os.environ.get("CONDA_DEFAULT_ENV")}
    import importlib.metadata as md
    for name in ("warp-lang", "jax", "jaxlib", "jaxamg", "torch", "numpy", "scipy", "trimesh"):
        try:
            out[name] = md.version(name)
        except Exception:  # noqa: BLE001
            out[name] = None
    return out


def map_dependency(repo):
    """Map ``src.dependency`` to the development checkout when the tree lacks it
    (the release clone ships without the untracked TripoSG code)."""
    import types
    if (repo / "src" / "dependency" / "TripoSG" / "scripts").is_dir():
        return {"src.dependency": str(repo / "src" / "dependency"), "mapped": False}
    import src  # noqa: F401
    mod = types.ModuleType("src.dependency")
    mod.__path__ = [str(DEPENDENCY_SRC)]
    sys.modules["src.dependency"] = mod
    sys.path.append(str(DEPENDENCY_SRC / "TripoSG"))
    return {"src.dependency": str(DEPENDENCY_SRC), "mapped": True}


# ---------------------------------------------------------------------------
# Topology and leaves
# ---------------------------------------------------------------------------


def _np(x, dtype=None):
    import numpy as np
    import torch
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    a = np.asarray(x)
    return a.astype(dtype) if dtype is not None else a


def topology(mesh):
    """Hash and counts of a mesh dict (nodes as float32 bits, connectivity, rows)."""
    import numpy as np
    nodes = _np(mesh["nodes"], np.float32)
    elems = _np(mesh["elements"], np.int64)
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(nodes).tobytes())
    h.update(np.ascontiguousarray(elems).tobytes())
    counts = {"nodes": int(nodes.shape[0]), "elements": int(elems.shape[0])}
    for key, w in (("edge_hanging", 3), ("face_hanging", 5)):
        rows = mesh.get(key)
        rows = np.zeros((0, w), np.int64) if rows is None or len(rows) == 0 else _np(rows, np.int64)
        h.update(key.encode())
        h.update(np.ascontiguousarray(rows).tobytes())
        counts[key] = int(rows.shape[0])
    return {"hash": h.hexdigest(), **counts}


def leaf_keys(mesh):
    """Set of (i, j, k, level) leaf keys on the finest lattice of a hex octree.

    Corner 0 of each hex is its min corner (VTK order from sdf2octree); the leaf
    level is read off its edge length.  Coordinates are divided by the finest
    edge, so two meshes on the same physical lattice give comparable keys.
    """
    import numpy as np
    nodes = _np(mesh["nodes"], np.float64)
    elems = _np(mesh["elements"], np.int64)
    p0 = nodes[elems[:, 0]]
    size = np.abs(nodes[elems[:, 6]] - p0).max(axis=1)
    h = size.min()
    anchor = np.rint(p0 / h).astype(np.int64)
    level = np.rint(np.log2(size / h)).astype(np.int64)
    keys = np.concatenate([anchor, level[:, None]], axis=1)
    return keys, float(h)


def churn(prev, cur):
    """Leaf churn between two leaf-key arrays (same lattice)."""
    import numpy as np
    a = {tuple(r) for r in prev.tolist()}
    b = {tuple(r) for r in cur.tolist()}
    inter = len(a & b)
    return {"n_prev": len(a), "n_new": len(b), "kept": inter,
            "frac_new_not_in_prev": 1.0 - inter / max(len(b), 1),
            "frac_prev_removed": 1.0 - inter / max(len(a), 1),
            "jaccard_distance": 1.0 - inter / max(len(a | b), 1)}


# ---------------------------------------------------------------------------
# Child: one case in its own process
# ---------------------------------------------------------------------------


class Ctx:
    """What a case function sees; collects everything the instrumentation records."""

    def __init__(self, case, repo, out, work_root, solver_overrides):
        self.case = case
        self.repo = repo
        self.out = out
        self.work_root = work_root
        self.solver_overrides = solver_overrides
        self.rec = {"newton_solves": [], "linear_solves": [], "trimmed_steps": [],
                    "objective_evals": [], "gradients": [], "outer_meshes": [],
                    "leaf_churn_outer": [], "leaf_churn_inner": []}
        self.fields = {}
        self.trimmed = None
        self._prev_outer_leaves = None
        self._prev_inner_leaves = None

    # -- helpers used by golden_cases --------------------------------------
    def cfg_module_dir(self, leaf):
        sys.path.insert(0, os.fspath(leaf))

    def pre_trim_mesh(self, octree):
        self.rec["pre_trim_topology"] = topology(octree)

    def forward_solver(self, solver):
        import numpy as np
        mesh = solver.params.octree_mesh
        self.rec["topology"] = topology(mesh)
        self.fields["u"] = solver.u.dof_values.numpy().astype(np.float64)
        self.fields["nodes"] = _np(mesh["nodes"], np.float64)
        self.rec["newton_iterations_total"] = int(sum(
            s["newton_iterations"] for s in self.rec["newton_solves"]))

    def forward_trimmed(self):
        S = self.trimmed
        self.forward_solver(S._inner)
        self.rec["outer_topology"] = topology(S.params["octree_mesh"])

    def shape_opt_done(self):
        import numpy as np
        S = self.trimmed
        inner = S._inner
        self.rec["topology_final_inner"] = topology(inner.params.octree_mesh)
        self.rec["topology_final_outer"] = topology(S.params["octree_mesh"])
        self.rec["objective_history"] = [float(v) for v in getattr(S, "_optimize_history", [])]
        self.fields["u_final"] = inner.u.dof_values.numpy().astype(np.float64)
        self.fields["sdf_final"] = S.e.dof_values.numpy().astype(np.float64).reshape(-1)
        self.rec["newton_iterations_total"] = int(sum(
            s["newton_iterations"] for s in self.rec["newton_solves"]))


def install(ctx):
    """Monkeypatch timers/recorders around the unmodified solver (child only)."""
    import numpy as np
    import torch
    import warp as wp
    import core.abstract_field as af
    import core.jax_amg_solver as jas
    from core.shape_opt import ShapeOptTrimmed

    def sync():
        wp.synchronize()
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    orig_step = af.AbstractField.step

    def step(self, tape=None):
        n0 = len(self.residual_history)
        it0 = self.newton_iterations
        sync()
        t = time.perf_counter()
        try:
            return orig_step(self, tape=tape)
        finally:
            sync()
            ctx.rec["newton_solves"].append({
                "load_scale": float(getattr(self, "current_load_scale", 1.0)),
                "taped": tape is not None,
                "newton_iterations": int(self.newton_iterations - it0)
                if self.newton_iterations >= it0 else int(self.newton_iterations),
                "residuals": [float(r) for r in self.residual_history[n0:]],
                "wall_s": time.perf_counter() - t,
            })

    af.AbstractField.step = step

    orig_sj = jas.solve_jaxamg

    def solve_jaxamg(K, b, **kw):
        cache = kw.get("cache") or {}
        forced = bool(cache.get("jaxamg_force_rebuild", False)) or bool(
            kw.get("rebuild_every_iter", False))
        sync()
        t = time.perf_counter()
        out = orig_sj(K, b, **kw)
        sync()
        ctx.rec["linear_solves"].append({
            "iterations": int(out[1]), "residual": float(out[2]),
            "setup_rebuilt": forced, "wall_s": time.perf_counter() - t})
        return out

    jas.solve_jaxamg = solve_jaxamg

    # Solver overrides (--override) also reach ShapeOptTrimmed, which the
    # shape-optimization cases and run_forward construct themselves; its
    # trimmed inner solver inherits the merged parameters.
    if ctx.solver_overrides:
        orig_init = ShapeOptTrimmed.__init__

        def tinit(self, config_module, override_params=None):
            merged = dict(override_params or {})
            merged.update(ctx.solver_overrides)
            orig_init(self, config_module, override_params=merged)

        ShapeOptTrimmed.__init__ = tinit

    orig_tstep = ShapeOptTrimmed.step

    def tstep(self, tape=None):
        ctx.trimmed = self
        first = not ctx.rec["outer_meshes"]
        if first:
            _note_outer(self, "initial")
        n_solves = len(ctx.rec["newton_solves"])
        sync()
        t = time.perf_counter()
        out = orig_tstep(self, tape=tape)
        sync()
        inner = self._inner
        inner_mesh = inner.params.octree_mesh
        rec = {"load_scale": float(self.current_load_scale), "taped": tape is not None,
               "wall_s": time.perf_counter() - t,
               "inner_topology": topology(inner_mesh),
               "outer_hash": ctx.rec["outer_meshes"][-1]["hash"],
               "newton_iterations": int(sum(s["newton_iterations"]
                                            for s in ctx.rec["newton_solves"][n_solves:]))}
        keys, _ = leaf_keys(inner_mesh)
        if ctx._prev_inner_leaves is not None:
            rec["inner_leaf_churn"] = churn(ctx._prev_inner_leaves, keys)
        ctx._prev_inner_leaves = keys
        ctx.rec["trimmed_steps"].append(rec)
        if "u_first" not in ctx.fields:
            ctx.fields["u_first"] = inner.u.dof_values.numpy().astype(np.float64)
        return out

    ShapeOptTrimmed.step = tstep

    def _note_outer(S, why):
        mesh = S.params["octree_mesh"]
        topo = topology(mesh)
        keys, h = leaf_keys(mesh)
        entry = {"why": why, "h_fine": h, **topo}
        if ctx._prev_outer_leaves is not None:
            c = churn(ctx._prev_outer_leaves, keys)
            entry["leaf_churn"] = c
            ctx.rec["leaf_churn_outer"].append(c)
        ctx._prev_outer_leaves = keys
        ctx.rec["outer_meshes"].append(entry)

    orig_reinit = ShapeOptTrimmed.reinit_with_sdf

    def reinit(self, new_octree_mesh):
        out = orig_reinit(self, new_octree_mesh)
        if isinstance(self, ShapeOptTrimmed) and getattr(self, "_inner", None) is not None \
                and self.params.get("octree_mesh") is new_octree_mesh:
            _note_outer(self, "remesh")
        return out

    ShapeOptTrimmed.reinit_with_sdf = reinit

    orig_obj = ShapeOptTrimmed._objective_function

    def objective(self, tape):
        out = orig_obj(self, tape)
        try:
            ctx.rec["objective_evals"].append({
                "objective": float(out.numpy()[0]),
                "se": float(np.asarray(self._last_se_raw.numpy()).reshape(-1)[0])
                if hasattr(self._last_se_raw, "numpy") else float(self._last_se_raw),
                "vol": float(np.asarray(self._last_vol_raw.numpy()).reshape(-1)[0])
                if hasattr(self._last_vol_raw, "numpy") else float(self._last_vol_raw),
                "taped": tape is not None})
        except Exception as exc:  # noqa: BLE001
            ctx.rec["objective_evals"].append({"error": str(exc)})
        return out

    ShapeOptTrimmed._objective_function = objective

    orig_ptb = ShapeOptTrimmed._post_tape_backward

    def post_tape_backward(self):
        out = orig_ptb(self)
        g = self.e.dof_values.grad
        if g is not None:
            ga = g.numpy().astype(np.float64).reshape(-1)
            ctx.rec["gradients"].append({"l2": float(np.linalg.norm(ga)),
                                         "linf": float(np.abs(ga).max()) if ga.size else 0.0})
            if "grad_first" not in ctx.fields:
                ctx.fields["grad_first"] = ga
        return out

    ShapeOptTrimmed._post_tape_backward = post_tape_backward


def child(args):
    repo = Path(args.repo).resolve()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(HERE), str(repo), str(repo / "src" / "warp_wrapper")]
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.chdir(out)
    dep = map_dependency(repo)
    overrides = {}
    for item in args.override or []:
        k, v = item.split("=", 1)
        overrides[k] = json.loads(v)

    import numpy as np
    import torch
    import warp as wp  # noqa: F401
    import core  # noqa: F401
    import golden_cases

    profiling = None
    if not args.no_profile:
        try:
            from core import profiling as _p
            profiling = _p
            profiling.enable()
        except ImportError:
            profiling = None

    ctx = Ctx(args.case, repo, out, Path(args.work_root), overrides)
    install(ctx)
    rec = {"case": args.case, "kind": golden_cases.KIND[args.case],
           "started": datetime.now().isoformat(timespec="seconds"),
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "solver_overrides": overrides, "dependency_mapping": dep,
           "profiled": profiling is not None}
    t0 = time.perf_counter()
    error = None
    try:
        golden_cases.CASES[args.case](ctx)
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {str(exc)[:800]}"
        rec["traceback"] = traceback.format_exc()[-6000:]
    rec["wall_s"] = time.perf_counter() - t0
    rec["error"] = error
    rec.update(ctx.rec)
    ls = ctx.rec["linear_solves"]
    rec["amgx_iterations_total"] = int(sum(s["iterations"] for s in ls))
    rec["amgx_setups"] = int(sum(1 for s in ls if s["setup_rebuilt"]))
    rec["linear_solves_count"] = len(ls)
    if profiling is not None and profiling.get_timer() is not None:
        rec["phase_timings"] = profiling.get_timer().report()
    rec["peak_mib_torch"] = (torch.cuda.max_memory_allocated() / 2**20
                             if torch.cuda.is_available() else None)
    (out / "result.json").write_text(json.dumps(rec, indent=1, default=float))
    if ctx.fields:
        np.savez_compressed(out / "fields.npz", **ctx.fields)
    print(f"[{args.case}] {'ERROR ' + error if error else 'ok'} in {rec['wall_s']:.1f} s")
    return 0 if error is None else 1


# ---------------------------------------------------------------------------
# Parent
# ---------------------------------------------------------------------------


def run(args):
    sys.path.insert(0, str(HERE))
    import golden_cases

    repo = Path(args.repo).resolve()
    gdir = Path(args.golden_dir)
    set_dir = gdir / "sets" / args.tag
    set_dir.mkdir(parents=True, exist_ok=True)
    work_root = gdir / "work"
    work_root.mkdir(parents=True, exist_ok=True)
    cases = golden_cases.ALL if args.cases == "all" else tuple(args.cases.split(","))
    manifest = {
        "tag": args.tag, "created": datetime.now().isoformat(timespec="seconds"),
        "host": platform.node(), "repo": git_info(repo), "recorder": git_info(HERE),
        "versions": versions(), "gpu_at_start": gpu_snapshot(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "settings": {"cases": list(cases), "profile_phases": not args.no_profile,
                     "solver_overrides": args.override or [],
                     "env": {k: os.environ.get(k) for k in
                             ("XLA_PYTHON_CLIENT_PREALLOCATE", "MF_DEPENDENCY_SRC")}},
        "cases": {},
    }
    for case in cases:
        out = set_dir / case
        cmd = [sys.executable, str(Path(__file__).resolve()), "child", "--case", case,
               "--repo", str(repo), "--out", str(out), "--work-root", str(work_root)]
        if args.no_profile:
            cmd.append("--no-profile")
        for o in args.override or []:
            cmd += ["--override", o]
        t = time.perf_counter()
        with open(set_dir / f"{case}.log", "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}).returncode
        manifest["cases"][case] = {"returncode": rc, "process_s": time.perf_counter() - t}
        print(f"{case}: rc={rc} ({time.perf_counter() - t:.0f} s)", flush=True)
        (set_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    manifest["finished"] = datetime.now().isoformat(timespec="seconds")
    manifest["gpu_at_end"] = gpu_snapshot()
    (set_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return 0 if all(c["returncode"] == 0 for c in manifest["cases"].values()) else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--cases", default="all")
    r.add_argument("--repo", default=str(DEFAULT_REPO))
    r.add_argument("--golden-dir", default=str(GOLDEN_DIR))
    r.add_argument("--no-profile", action="store_true")
    r.add_argument("--override", action="append")
    c = sub.add_parser("child")
    c.add_argument("--case", required=True)
    c.add_argument("--repo", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--work-root", required=True)
    c.add_argument("--no-profile", action="store_true")
    c.add_argument("--override", action="append")
    a = ap.parse_args()
    sys.exit(run(a) if a.cmd == "run" else child(a))


if __name__ == "__main__":
    main()
