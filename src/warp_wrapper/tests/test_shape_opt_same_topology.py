"""ShapeOptTrimmed's same-topology path (C6b): a new SDF that trims the outer
mesh to the same elements updates only the SDF-dependent inner state.

The reference is the same sequence of designs solved with the path disabled,
so every step rebuilds the inner solver from scratch.  With the native CG
backend (no hierarchy to lag), the fast path must reproduce the rebuild bit for
bit: displacement and Newton count after every design, and the objective and
design gradient of a taped step.  With GMG the reused hierarchy topology is the
rebuild's, and its values are refreshed from every tangent, so the solution
agrees within the solver tolerance.  Runs on the CPU device.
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

from core.shape_opt import ShapeOptTrimmed  # noqa: E402
from tests.test_phase_field_design import (  # noqa: E402
    CONFIG,
    _common_overrides,
    _make_problem_inputs,
    _octree_mesh_dict,
)


def _make(tmp_path, tag, warm_start=True, mode="sdf", backend="native"):
    # pad 0.5 > the trim distance (about 1.7 h), so the outer mesh is trimmed.
    nodes, elements, sdf, epsilon = _make_problem_inputs(nx=15, ny=9, nz=9, pad=0.5)
    ov = _common_overrides(str(tmp_path / tag), design_variable=mode)
    ov.update(
        phase_field_epsilon=epsilon,
        octree_mesh=_octree_mesh_dict(nodes, elements, sdf),
        device="cpu",
        cg_backend_assembled=backend,
        warm_start_u=warm_start,
        use_mixed_precision=True,
    )
    if backend == "gmg":
        ov["gmg_options"] = {"coarse_max_dofs": 200}
    return ShapeOptTrimmed(CONFIG, override_params=ov)


def _perturb(solver, k):
    """A small smooth design change (1e-3 h): moves the surface, not the trim."""
    x = solver._prev_octree_nodes.to(torch.float64)
    sdf = wp.to_torch(solver.e.dof_values)
    d = 2e-4 * torch.sin((k + 1) * 3.0 * x[:, 0]) * torch.cos(2.0 * x[:, 1])
    sdf += d.to(sdf.dtype)


def _run(solver, monkeypatch, fast):
    if not fast:
        monkeypatch.setattr(solver, "_inner_same_topology", lambda *a: False)
    snaps = []
    for k in range(3):
        if k:
            _perturb(solver, k)
        solver.step()
        snaps.append((solver._inner.u.dof_values.numpy().copy(),
                      solver._inner.newton_iterations))
    # A taped solve of a new design, as an optimizer iteration.
    _perturb(solver, 3)
    tape = wp.Tape()
    solver.e.dof_values.requires_grad = True
    solver.step(tape=tape)
    with tape:
        obj = solver._objective_function(tape)
    tape.zero()
    solver.e.dof_values.grad.zero_()
    tape.backward(loss=obj)
    solver._post_tape_backward()
    return snaps, float(obj.numpy()[0]), solver.e.dof_values.grad.numpy().copy()


@pytest.mark.parametrize(
    "warm_start,mode", [(True, "sdf"), (False, "sdf"), (True, "phase_field")]
)
def test_same_topology_matches_rebuild_bitwise(tmp_path, monkeypatch, warm_start, mode):
    ref = _make(tmp_path, "rebuild", warm_start, mode)
    snaps_ref, obj_ref, grad_ref = _run(ref, monkeypatch, fast=False)
    assert ref.inner_path_counts == {"rebuild": 4}

    fast = _make(tmp_path, "fast", warm_start, mode)
    snaps, obj, grad = _run(fast, monkeypatch, fast=True)
    assert fast.inner_path_counts == {"rebuild": 1, "same_topology": 3}
    n_out, n_in = fast.e_space.node_count(), fast._inner.e_space.node_count()
    assert n_in < n_out, "the test mesh must actually be trimmed"

    assert not np.array_equal(snaps[0][0], snaps[1][0]), "the designs must differ"
    for (u, n), (u_ref, n_ref) in zip(snaps, snaps_ref):
        assert n == n_ref
        assert np.array_equal(u, u_ref)
    assert obj == obj_ref
    assert np.array_equal(grad, grad_ref)


def test_state_reused_and_recomputed(tmp_path):
    """Mesh-only state survives the update; SDF-dependent state is replaced."""
    s = _make(tmp_path, "state")
    s.step()
    inner = s._inner
    mc = inner._mesh_cache
    kept = (inner.geo, inner.space, inner.e_space, mc, mc["K"], mc["tangent_pattern"],
            inner.bd_matrix, s._trim_active_indices)
    replaced = (inner._standard_quadrature, inner._beta_qp, inner._objective_quadrature)
    _perturb(s, 1)
    s.step()
    assert s.inner_path_counts.get("same_topology") == 1
    mc = inner._mesh_cache
    now = (inner.geo, inner.space, inner.e_space, mc, mc["K"], mc["tangent_pattern"],
           inner.bd_matrix, s._trim_active_indices)
    assert all(a is b for a, b in zip(kept, now))
    assert not any(a is b for a, b in zip(
        replaced, (inner._standard_quadrature, inner._beta_qp, inner._objective_quadrature)))
    # The inner SDF is the trimmed outer SDF.
    sdf_out = wp.to_torch(s.e.dof_values).to(torch.float32)
    sdf_in = wp.to_torch(inner.e.dof_values).to(torch.float32)
    assert torch.equal(sdf_in, sdf_out[s._trim_active_indices.long()])


def test_trim_change_rebuilds(tmp_path):
    s = _make(tmp_path, "change")
    s.step()
    sdf = wp.to_torch(s.e.dof_values)
    sdf += 0.1  # shrink the shape by 0.6 h: elements leave the trimmed mesh
    s.step()
    assert s.inner_path_counts == {"rebuild": 2}


def test_gmg_same_topology_matches_rebuild(tmp_path, monkeypatch):
    ref = _make(tmp_path, "rebuild", backend="gmg")
    snaps_ref, obj_ref, grad_ref = _run(ref, monkeypatch, fast=False)
    fast = _make(tmp_path, "fast", backend="gmg")
    snaps, obj, grad = _run(fast, monkeypatch, fast=True)
    assert fast.inner_path_counts == {"rebuild": 1, "same_topology": 3}

    c = fast._inner._mesh_cache["gmg_cache"]
    assert c is not None and c["disabled"] is None, c and c["disabled"]
    assert c["history"] and all(h.get("converged") for h in c["history"])
    for (u, n), (u_ref, n_ref) in zip(snaps, snaps_ref):
        assert abs(n - n_ref) <= 1
        assert np.abs(u - u_ref).max() <= 1e-5 * np.abs(u_ref).max()
    assert abs(obj - obj_ref) <= 1e-6 * abs(obj_ref)
    assert np.abs(grad - grad_ref).max() <= 1e-4 * np.abs(grad_ref).max()
