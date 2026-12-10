"""ShapeOptTrimmed's no-change path (C6a): skip the inner rebuild when the outer
mesh and SDF are unchanged, with the same results as the rebuild.

With the native CG backend there is no AMG hierarchy to reuse, so reusing the
inner solver must reproduce the rebuild bit for bit: displacement after every
load step, Newton counts, and the objective and design gradient of a taped step.
This pins down every side effect of the rebuild that matters for results.  (With
JAX-AMG the reused hierarchy changes the solution within the solver tolerance;
the C0 goldens measure that.)  Runs on the CPU device.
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


def _make(tmp_path, tag, warm_start=True, mode="sdf"):
    nodes, elements, sdf, epsilon = _make_problem_inputs(nx=12, ny=6, nz=6)
    ov = _common_overrides(str(tmp_path / tag), design_variable=mode)
    ov.update(
        phase_field_epsilon=epsilon,
        octree_mesh=_octree_mesh_dict(nodes, elements, sdf),
        device="cpu",
        cg_backend_assembled="native",
        load_steps=3,
        warm_start_u=warm_start,
        use_mixed_precision=True,
    )
    return ShapeOptTrimmed(CONFIG, override_params=ov)


def _run(solver, force_rebuild, monkeypatch):
    if force_rebuild:
        monkeypatch.setattr(solver, "_inner_is_current", lambda *a: False)
    snaps = []
    solver.forward(on_load_step=lambda i, n: snaps.append(
        (solver._inner.u.dof_values.numpy().copy(), solver._inner.newton_iterations)))
    # A taped solve of the same design, as the optimizer's first iteration.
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


def _count_rebuilds(solver, monkeypatch):
    calls = []
    orig = ShapeOptTrimmed._build_inner

    def counting(self, *a, **k):
        calls.append(1)
        return orig(self, *a, **k)

    monkeypatch.setattr(ShapeOptTrimmed, "_build_inner", counting)
    return calls


@pytest.mark.parametrize(
    "warm_start,mode", [(True, "sdf"), (False, "sdf"), (True, "phase_field")]
)
def test_reuse_matches_rebuild_bitwise(tmp_path, monkeypatch, warm_start, mode):
    ref = _make(tmp_path, "rebuild", warm_start, mode)
    snaps_ref, obj_ref, grad_ref = _run(ref, True, monkeypatch)

    fast = _make(tmp_path, "reuse", warm_start, mode)
    calls = _count_rebuilds(fast, monkeypatch)
    snaps, obj, grad = _run(fast, False, monkeypatch)

    assert len(calls) == 1, "only the first step should build the inner solver"
    assert len(snaps) == len(snaps_ref) == 3
    for (u, n), (u_ref, n_ref) in zip(snaps, snaps_ref):
        assert n == n_ref
        assert np.array_equal(u, u_ref)
    assert obj == obj_ref
    assert np.array_equal(grad, grad_ref)


def test_sdf_change_leaves_no_change_path(tmp_path):
    s = _make(tmp_path, "change")
    s.step()
    s.step()
    assert s.inner_path_counts == {"rebuild": 1, "no_change": 1}
    sdf = wp.to_torch(s.e.dof_values)
    sdf += 1e-3 * torch.ones_like(sdf)  # move every node: a new design
    s.step()
    # Same trimmed mesh, so the same-topology update (C6b), not a reuse.
    assert s.inner_path_counts == {"rebuild": 1, "no_change": 1, "same_topology": 1}
