"""The C0 golden cases: what each one builds and solves.

Each case is a function ``run(ctx)`` executed in a fresh child process by
``record_goldens.py``.  It builds today's problem exactly as the example or
probe it comes from, solves it, and hands the solver object(s) back through
``ctx`` (the recorder's instrumentation has already been installed, so per
step data is collected while it runs).

Forward cases
  fwd_bunny_example   examples/analysis/bunny_nitsche at its own depth (6)
  fwd_sphere_d7       Probe B's sphere at depth 7 (NitscheNeoHookean,
                      trim_exterior, eps = h/2, 2x2x2 Gauss -- Probe B's
                      "nogeometric" variant, which fits in memory), float32
  fwd_sphere_d7_f64   the same in float64 (rel. tol 1e-6): the f64 reference
  fwd_beam_d7         Probe B's beam and bunny at depth 7, float64.  In float32
  fwd_bunny_d7        Newton stalls at rel. 2e-3 / 4e-3 (the f32 residual
                      floor Probe D measured), so a float32 golden would only
                      record noise.
  fwd_mug_ramp        run_forward (ShapeOptTrimmed) on bench50's coffee-mug
                      depth-7 case with a 3-step load ramp (float64)
Shape optimization (remeshing on, 10 iterations)
  so_cantilever       examples/optimization/sdf_shape_cantilever at depth 6
  so_hidden_pf        examples/optimization/hidden_phase_field at depth 6,
                      phase-field updates from iteration 0
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

BENCH50 = Path(
    os.environ.get(
        "MF_BENCH50_DIR", "/mnt/hdd/xl2254/mechfoundry-ipc/baselines/bench50_subset"
    )
)

FORWARD = ("fwd_bunny_example", "fwd_sphere_d7", "fwd_sphere_d7_f64", "fwd_beam_d7",
           "fwd_bunny_d7", "fwd_mug_ramp")
SHAPE_OPT = ("so_cantilever", "so_hidden_pf")
ALL = FORWARD + SHAPE_OPT
KIND = {**{c: "forward" for c in FORWARD}, **{c: "shape_opt" for c in SHAPE_OPT}}


# ---------------------------------------------------------------------------
# Shared geometry: the bunny of examples/analysis/bunny_nitsche
# ---------------------------------------------------------------------------


def prepared_bunny_leaf(ctx):
    """A copy of the bunny_nitsche leaf with prepare.py's outputs.

    prepare.py writes into its own directory, so it runs on a copy under the
    golden work directory (once; later runs reuse it) and never touches the
    repository.
    """
    leaf = ctx.work_root / "bunny_nitsche_leaf"
    if not (leaf / "bunny.stl").is_file():
        shutil.rmtree(leaf, ignore_errors=True)
        shutil.copytree(ctx.repo / "examples/analysis/bunny_nitsche", leaf)
        subprocess.run(
            [sys.executable, "prepare.py"], cwd=leaf, check=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            stdout=subprocess.DEVNULL,
        )
    return leaf


def _bunny_mesh(ctx):
    import trimesh

    leaf = prepared_bunny_leaf(ctx)
    half = float((leaf / "bunny_sdf.meta").read_text().splitlines()[0])
    return trimesh.load(leaf / "bunny.stl", force="mesh"), half


def _probe_mesh(ctx, name):
    import trimesh

    if name == "sphere":
        return trimesh.creation.icosphere(subdivisions=4, radius=0.5), 1.0
    if name == "beam":
        return trimesh.creation.box(extents=[1.75, 0.4375, 0.4375]), 1.0
    if name == "bunny":
        return _bunny_mesh(ctx)
    raise KeyError(name)


# ---------------------------------------------------------------------------
# Forward cases
# ---------------------------------------------------------------------------


def _probe_b_case(ctx, name, depth, f64=False):
    """Probe B's diffuse-Nitsche forward case (nitsche_case.py), solved fully."""
    import numpy as np
    import torch
    from src.triposg_wrapper import trimesh_sdf
    from core.nitsche_field import NitscheNeoHookean

    mesh, half = _probe_mesh(ctx, name)
    gen = trimesh_sdf.trimesh_to_octree(
        mesh, bounds=(-half, -half, -half, half, half, half),
        init_octree_depth=4, octree_depth=depth,
        domain_length=2.0 * half, device="cuda", sdf_truncation=0.01,
    )
    octree = {
        "nodes": gen["nodes"].to(torch.float32).cuda(),
        "elements": gen["elements"].long().cuda(),
        "sdf": gen["node_sdf"].to(torch.float32).cuda(),
        "domain_length": 2.0 * half,
    }
    for k in ("edge_hanging", "face_hanging"):
        if k in gen:
            octree[k] = gen[k].cuda()
    ctx.pre_trim_mesh(octree)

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

    h_min = 2.0 * half / 2**depth
    params = {
        "project_name": ctx.case,
        "output_root": os.fspath(ctx.out / "solver"),
        "octree_mesh": octree,
        "phase_field_epsilon": 0.5 * h_min,
        # f32: Probe D floor is about 1.0-1.2e-3 relative on this case, so 1e-3 sat
        # one noise draw from a stall (C4a analysis); 2e-3 stays above the floor.
        "relative_tol": 1e-6 if f64 else 2e-3,
        "use_mixed_precision": f64,
        "tangent_f64": False,
        "cg_backend_assembled": "jaxamg",
        "async_io": False,
        "trim_exterior": True,
        "dirichlet_bcs_dict": {fixed: 0.0},
        "neumann_bcs_dict": {loaded: (0.0, 0.0, -0.02)},
        "output_per_step": 0,
        "line_search_enabled": False,
        "ew_enabled": False,
        "load_steps": 1,
        "E": 10.0,
        "nu": 0.3,
        **ctx.solver_overrides,
    }
    ctx.cfg_module_dir(ctx.repo / "examples/analysis/bunny_nitsche")
    solver = NitscheNeoHookean("config", override_params=params)
    solver.forward()
    ctx.forward_solver(solver)


def fwd_sphere_d7(ctx):
    _probe_b_case(ctx, "sphere", 7)


def fwd_sphere_d7_f64(ctx):
    _probe_b_case(ctx, "sphere", 7, f64=True)


def fwd_beam_d7(ctx):
    _probe_b_case(ctx, "beam", 7, f64=True)


def fwd_bunny_d7(ctx):
    _probe_b_case(ctx, "bunny", 7, f64=True)


def fwd_bunny_example(ctx):
    """examples/analysis/bunny_nitsche/run.py's solve (traction -0.02)."""
    import importlib

    import torch
    from core.nitsche_field import NitscheNeoHookean

    leaf = prepared_bunny_leaf(ctx)
    sys.path.insert(0, os.fspath(leaf))
    problem_setup = importlib.import_module("problem_setup")
    setup = problem_setup.build_problem()
    octree = {
        k: v.clone() if isinstance(v, torch.Tensor) else v
        for k, v in setup["octree"].items()
    }
    octree["domain_length"] = setup["domain_length"]
    ctx.pre_trim_mesh(octree)
    params = {
        "project_name": "bunny_nitsche",
        "output_root": os.fspath(ctx.out / "solver"),
        "octree_mesh": octree,
        "phase_field_epsilon": setup["epsilon"],
        "relative_tol": 1e-3,
        "use_mixed_precision": False,
        "tangent_f64": False,
        "cg_backend_assembled": "jaxamg",
        "async_io": False,
        "trim_exterior": True,
        "dirichlet_bcs_dict": {setup["base_selector"]: 0.0},
        "neumann_bcs_dict": {setup["ear_selector"]: (0.0, 0.0, -0.020)},
        "output_per_step": 0,
        **ctx.solver_overrides,
    }
    solver = NitscheNeoHookean("config", override_params=params)
    solver.forward()
    ctx.forward_solver(solver)


def fwd_mug_ramp(ctx):
    """workflow_tool.run_forward on bench50's coffee-mug d7 case, 3 load steps."""
    from src.agents_wrapper.fem_workflow.scripts import workflow_tool

    case = json.loads((BENCH50 / "cases" / "coffee-mug_d7.json").read_text())
    case["output"] = os.fspath(ctx.out / "run")
    case["shape_opt"]["load_steps"] = 3
    for k, v in ctx.solver_overrides.items():
        case["shape_opt"][k] = v
    path = ctx.out / "case.json"
    path.write_text(json.dumps(case, indent=2))
    workflow_tool._mesh_cache.clear()
    workflow_tool.run_forward(SimpleNamespace(case=path))
    ctx.forward_trimmed()


# ---------------------------------------------------------------------------
# Shape-optimization cases: the example leaves' own main(), 10 iterations
# ---------------------------------------------------------------------------


def _run_leaf_main(ctx, leaf_rel, argv):
    import importlib.util

    leaf = ctx.repo / leaf_rel
    ctx.cfg_module_dir(leaf)
    spec = importlib.util.spec_from_file_location(f"_golden_{ctx.case}_run", leaf / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    old = sys.argv
    sys.argv = ["run.py", *argv]
    try:
        mod.main()
    finally:
        sys.argv = old
    ctx.shape_opt_done()


def so_cantilever(ctx):
    _run_leaf_main(ctx, "examples/optimization/sdf_shape_cantilever", [
        "--remeshing", "--n-iters", "10", "--remesh_octree_depth", "6",
        "--remesh_init_octree_depth", "4", "--nx", "60", "--ny", "23", "--nz", "23",
        "--output", os.fspath(ctx.out / "solver"),
    ])


def so_hidden_pf(ctx):
    _run_leaf_main(ctx, "examples/optimization/hidden_phase_field", [
        "--n-iters", "10", "--phi-start-iter", "0", "--depth", "6",
        "--save-every", "1000",
        "--output", os.fspath(ctx.out / "solver"),
        "--result", os.fspath(ctx.out / "result.stl"),
    ])


CASES = {name: globals()[name] for name in ALL}
