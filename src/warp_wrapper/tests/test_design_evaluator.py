"""ShapeOptTrimmed's design-update pieces and its "evaluate J and dJ/dSDF" hook.

``optimize()`` gets J and its gradient from ``_evaluate_design``; on
``ShapeOptTrimmed`` an external evaluator can take the place of the inner
static solve through ``design_evaluator``, and the rest of the design update
(gradient step, reinit, remesh, hidden phi) runs unchanged.  The check: an
evaluator that does the static evaluation itself, through the pieces, must
reproduce the default run bit for bit -- objective history, design, outer mesh
and hidden phi.  Also: an evaluator with no FEM solve at all drives the design
update (and save()) without the inner solver; an evaluator's error reaches the
caller unchanged; the hook refuses MMA and malformed results.  Remeshing beam at depth 4 on the CPU device with the native
CG backend, which is deterministic.

Run:
    conda activate mechfoundry-warp117
    cd src/warp_wrapper && pytest tests/test_design_evaluator.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import warp as wp

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.shape_opt import DesignEvaluation, ShapeOptTrimmed  # noqa: E402

wp.init()


def _overrides(out, mode, iters, **extra):
    import trimesh

    lo, hi = (-1.0, -0.5, -0.5), (1.0, 0.5, 0.5)
    box = trimesh.creation.box(extents=(1.5, 0.5, 0.5)).subdivide().subdivide()
    h = 0.125
    return {
        "device": "cpu",
        "remeshing": True,
        "remesh_octree_depth": 4,
        "remesh_init_octree_depth": 2,
        "remeshing_trimesh": {"mesh": box, "mesh_center": (0.0, 0.0, 0.0), "h_target": h,
                              "clip_bbox": (lo, hi)},
        "phase_field_epsilon": 0.5 * h,
        "design_variable": mode,
        "pf_phi_start_iter": 0,
        "pf_phi_lr": 50.0,
        "use_mixed_precision": True,
        "reinit_sdf": True,
        "max_iter": 20,
        "relative_tol": 1e-6,
        "absolute_tol": 1e-8,
        "line_search_enabled": False,
        "load_steps": 1,
        "linear_solver": "cg",
        "cg_backend_assembled": "native",
        "ew_enabled": False,
        "target_volume_fraction": 0.5,
        "shape_opt_w_vol": 10.0,
        "optimizer": "gd",
        "gd_lr": 2e-3,
        "max_optimize_iters": iters,
        "output_per_step": 0,
        "output_per_optimize_step": 0,
        "output_root": out,
        "dirichlet_bcs_dict": {lambda x, y, z: torch.isclose(x, torch.full_like(x, -0.75)): 0.0},
        "neumann_bcs_dict": {
            lambda x, y, z: torch.isclose(x, torch.full_like(x, 0.75)): (0.0, -0.001, 0.0)},
        **extra,
    }


def static_evaluator(problem, iteration):
    """The static inner evaluation, written against the pieces."""
    problem.calls.append(iteration)
    tape = wp.Tape()
    problem._sync_inner(problem._design_remeshed)
    problem._inner.current_load_scale = problem.current_load_scale
    problem._inner.step(tape=tape)
    with tape:
        obj = problem._objective_function(tape)
    tape.zero()
    problem.e.dof_values.grad.zero_()
    tape.backward(loss=obj)
    problem._post_tape_backward()
    phi_grad = problem.__dict__.pop("_last_e_phi_grad", None)
    result = DesignEvaluation(
        objective=float(obj.numpy()[0]),
        grad_sdf=wp.to_torch(problem.e.dof_values.grad).clone(),
        grad_phi=None if phi_grad is None else phi_grad.clone(),
        fixed=problem._e_fixed_bool.clone(),
        reinit_fixed=problem._reinit_fixed_bool.clone(),
    )
    # What the evaluator returns is all the hook may use: wipe what the
    # static path left on the problem.
    problem.e.dof_values.grad.zero_()
    problem._e_free_mask = problem._e_fixed_bool = problem._reinit_fixed_bool = None
    return result


def _run(tmp_path, tag, mode, evaluator, iters=3, **extra):
    s = ShapeOptTrimmed("configs.config_nitsche_example",
                        override_params=_overrides(str(tmp_path / tag), mode, iters, **extra))
    s.calls = []
    if evaluator is not None:
        s.design_evaluator = lambda iteration: evaluator(s, iteration)
    s.optimize()
    return s


# MC remeshing and reinit with the BC zip; the defaults (trilinear remeshing,
# Sussman reinit, mask) with hidden phi.
_MC_ZIP = {"reinit_sdf_method": "marchingcubes", "remeshing_method": "marchingcubes",
           "sdf_bc_fix_method": "zip"}


@pytest.mark.parametrize("mode,extra", [("sdf", _MC_ZIP), ("phase_field", {})],
                         ids=["sdf-mc-zip", "phase_field-defaults"])
def test_external_evaluator_reproduces_the_static_run(tmp_path, mode, extra):
    ref = _run(tmp_path, "default", mode, None, **extra)
    ext = _run(tmp_path, "external", mode, static_evaluator, **extra)

    assert ref.calls == [] and ext.calls == [0, 1, 2]
    assert len(ref._optimize_history) == 3
    assert ref._optimize_history == ext._optimize_history
    assert ref._optimize_steps == ext._optimize_steps
    # The run remeshed: the outer mesh changed, and both runs built the same.
    assert ref.inner_path_counts.get("rebuild", 0) >= 2
    assert ref.inner_path_counts == ext.inner_path_counts
    assert torch.equal(ref._prev_octree_nodes, ext._prev_octree_nodes)
    assert torch.equal(ref._prev_octree_elements, ext._prev_octree_elements)
    assert np.array_equal(ref.e.dof_values.numpy(), ext.e.dof_values.numpy())
    assert torch.equal(ref._sussman_grid_sdf, ext._sussman_grid_sdf)
    pend_ref, pend_ext = ref._pending_remesh_octree, ext._pending_remesh_octree
    assert torch.equal(pend_ref["nodes"], pend_ext["nodes"])
    assert torch.equal(pend_ref["sdf"], pend_ext["sdf"])
    if mode == "phase_field":
        assert ref._hidden_phi is not None
        assert torch.equal(ref._hidden_phi, ext._hidden_phi)


def test_design_gradient_zeroes_the_interior_in_phase_field_mode(tmp_path):
    """_set_design_gradient applies the phase-field rule to any evaluator's
    gradient: the SDF moves in the boundary band only; the input is kept."""
    s = ShapeOptTrimmed("configs.config_nitsche_example",
                        override_params=_overrides(str(tmp_path / "g"), "phase_field", 1))
    s.e.dof_values.requires_grad = True
    sdf = wp.to_torch(s.e.dof_values).detach()
    g = torch.ones_like(sdf)
    phi_g = torch.full_like(sdf, 0.5)
    s._set_design_gradient(g, phi_g)
    got = wp.to_torch(s.e.dof_values.grad)
    interior = sdf.abs() >= 3.0 * float(s._epsilon)
    assert bool(interior.any()) and bool((~interior).any())
    assert torch.all(got[interior] == 0) and torch.all(got[~interior] == 1)
    assert torch.all(g == 1)
    assert torch.equal(s._last_e_phi_grad, phi_g) and s._last_e_phi_grad is not phi_g


def cheap_evaluator(problem, iteration):
    """No FEM solve and no inner solver: J = mean SDF, a constant gradient."""
    problem.calls.append(iteration)
    sdf = wp.to_torch(problem.e.dof_values).detach()
    n = sdf.shape[0]
    pf = problem._use_phase_field_design()
    return DesignEvaluation(
        objective=float(sdf.mean()),
        grad_sdf=torch.full_like(sdf, -1.0 / n),
        grad_phi=torch.full((n,), 1.0e-3, dtype=sdf.dtype) if pf else None,
        fixed=torch.zeros(n, dtype=torch.bool),
        reinit_fixed=torch.zeros(n, dtype=torch.bool),
    )


@pytest.mark.parametrize("mode", ["sdf", "phase_field"])
def test_evaluator_without_the_inner_solver(tmp_path, mode):
    """The design update and save() run with no inner solver ever built."""
    s0 = ShapeOptTrimmed("configs.config_nitsche_example",
                         override_params=_overrides(str(tmp_path / "init"), mode, 1))
    sdf0 = s0.e.dof_values.numpy().copy()
    s = _run(tmp_path, "cheap", mode, cheap_evaluator, output_per_optimize_step=1)
    assert s.calls == [0, 1, 2]
    assert getattr(s, "_inner", None) is None
    assert len(s._optimize_history) == 3
    assert s._optimize_history[0] == pytest.approx(float(sdf0.mean()))
    # The gradient step raised the SDF (shrank the part), and remeshing ran.
    assert s._optimize_history[2] > s._optimize_history[0]
    assert s._pending_remesh_octree is not None
    if mode == "phase_field":
        # Carried over to every new outer mesh.
        assert s._hidden_phi is not None
        assert s._hidden_phi.shape[0] == s.e_space.node_count()


def test_evaluator_error_reaches_the_caller(tmp_path):
    """A failing evaluator: save and finalize run, then its own error is raised."""
    def failing(problem, iteration):
        raise RuntimeError("evaluator failed on purpose")

    with pytest.raises(RuntimeError, match="evaluator failed on purpose"):
        _run(tmp_path, "fail", "sdf", failing)


def test_hook_refuses_mma(tmp_path):
    with pytest.raises(ValueError, match="optimizer='gd'"):
        _run(tmp_path, "mma", "sdf", cheap_evaluator, optimizer="mma")


def _bad(field, value_fn):
    def evaluator(problem, iteration):
        good = cheap_evaluator(problem, iteration)
        return good._replace(**{field: value_fn(getattr(good, field), good)})
    return evaluator


@pytest.mark.parametrize("field,value_fn,message", [
    ("fixed", lambda v, g: v.to(torch.int64), "fixed must be torch.bool"),
    ("reinit_fixed", lambda v, g: v[:-1], "reinit_fixed must have shape"),
    ("grad_sdf", lambda v, g: v.unsqueeze(-1), "grad_sdf must have shape"),
    ("grad_phi", lambda v, g: torch.zeros_like(g.grad_sdf).unsqueeze(-1), "grad_phi must have shape"),
], ids=["int-mask", "short-mask", "grad-2d", "phi-grad-2d"])
def test_hook_refuses_malformed_results(tmp_path, field, value_fn, message):
    with pytest.raises(ValueError, match=message):
        _run(tmp_path, "bad", "phase_field", _bad(field, value_fn), iters=1)
