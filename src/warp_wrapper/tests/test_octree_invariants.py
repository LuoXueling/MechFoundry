"""Hanging-node invariant check (core/octree_invariants.py) and the guards.

The check must be silent on every mesh the production extractor builds
(balanced, trimmed or not) and must flag a mesh that breaks 2:1 balance, where
CᵀKC in place would be wrong.  The matrix-free guard must warn once by default
and raise only when asked.  All on the CPU.
"""

import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch  # noqa: E402

from core.octree_invariants import (  # noqa: E402
    check_field_mesh,
    check_hanging_invariants,
)
from tests import harness  # noqa: E402


def _devices():
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append(pytest.param("cuda", marks=pytest.mark.gpu))
    return devs


def _check(octree):
    return check_hanging_invariants(
        octree.get("edge_hanging"),
        octree.get("face_hanging"),
        octree["elements"],
        octree["nodes"],
    )


@pytest.mark.parametrize(
    "depth,base,pts",
    [(3, 1, [(0, 0, 0)]), (4, 2, [(7, 8, 7), (15, 15, 0)]), (5, 2, [(16, 16, 16)])],
)
def test_balanced_octrees_pass(depth, base, pts):
    octree = harness.octree_from_levels(harness.balanced_cell_tensor(depth, base, pts))
    if torch.cuda.is_available():  # the GPU table path as well
        gpu = {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in octree.items()}
        assert _check(gpu).ok
    rep = _check(octree)
    assert rep.ok, rep.summary()
    assert rep.n_edge_rows > 0 and rep.n_face_rows > 0
    assert rep.max_vertex_level_jump == 1


@pytest.mark.parametrize("device", _devices())
def test_unbalanced_octree_is_flagged(device):
    # A level-1 cell refined to level 4 at its corner (7, 7, 7), which touches
    # three other level-1 cells: a 3-level jump at shared vertices and faces.
    cell = harness.balanced_cell_tensor(4, 1, [(7, 7, 7)], balance=False)
    octree = harness.octree_from_levels(cell)
    octree = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in octree.items()}
    rep = _check(octree)
    assert not rep.ok
    assert rep.masters_that_are_slaves > 0 and rep.example_bad_masters
    assert rep.max_vertex_level_jump >= 2
    assert rep.vertex_balance_violations > 0


@pytest.mark.parametrize("device", _devices())
def test_master_that_is_slave_is_flagged(device):
    # Hand-made tables: node 7 is a slave and also a master of node 9.
    edge = torch.tensor([[7, 1, 2], [9, 7, 3]], device=device)
    face = torch.tensor([[11, 1, 2, 3, 4], [7, 1, 2, 5, 6]], device=device)
    rep = check_hanging_invariants(edge, face)
    assert rep.masters_that_are_slaves == 1
    assert rep.example_bad_masters == [7]
    assert rep.slaves_in_both_tables == 1
    assert rep.slaves_with_multiple_rows == 1


def _sphere_octree(depth):
    trimesh = pytest.importorskip("trimesh")
    from src.triposg_wrapper import trimesh_sdf

    mesh = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    return trimesh_sdf.trimesh_to_octree(
        mesh, init_octree_depth=3, octree_depth=depth, device="cpu"
    )


def test_extractor_meshes_pass_trimmed_and_untrimmed():
    repo = str(harness.REPO_ROOT)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from core.nitsche_field import NitscheNeoHookean

    octree = _sphere_octree(5)
    rep = _check(octree)
    assert rep.ok, rep.summary()
    trimmed = {k: v for k, v in octree.items()}
    h = 2.0 / 2**5
    NitscheNeoHookean._trim_exterior_elements(trimmed, 0.5 * h, "cpu")
    assert trimmed["elements"].shape[0] < octree["elements"].shape[0]
    rep_t = _check(trimmed)
    assert rep_t.ok, rep_t.summary()


def _field(mode):
    logs = []
    return SimpleNamespace(params={"check_octree_invariants": mode}, log=logs.append), logs


def test_check_field_mesh_modes():
    cell = harness.balanced_cell_tensor(4, 1, [(7, 7, 7)], balance=False)
    bad = harness.octree_from_levels(cell)
    args = (bad["edge_hanging"], bad["face_hanging"], bad["elements"], bad["nodes"])

    field, logs = _field("warn")
    with pytest.warns(RuntimeWarning, match="VIOLATED"):
        rep = check_field_mesh(field, *args, mode="warn")
    assert not rep.ok and logs and logs[0].startswith("WARNING")

    field, _ = _field("raise")
    with pytest.raises(RuntimeError, match="no master is a slave"):
        check_field_mesh(field, *args, mode="raise")

    field, logs = _field("off")
    assert check_field_mesh(field, *args, mode="off") is None and not logs

    good = harness.octree_from_levels(harness.balanced_cell_tensor(3, 1, [(0, 0, 0)]))
    field, logs = _field("warn")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rep = check_field_mesh(
            field, good["edge_hanging"], good["face_hanging"],
            good["elements"], good["nodes"], mode="warn",
        )
    assert rep.ok and not logs


# ---------------------------------------------------------------------------
# Matrix-free guard
# ---------------------------------------------------------------------------


def _bare(cls, mode):
    obj = object.__new__(cls)
    obj.params = {"nitsche_matrix_free_guard": mode}
    obj._logs = []
    obj.log = obj._logs.append
    return obj


def test_matrix_free_guard(monkeypatch):
    from core import solver_guards
    from core.abstract_field import AbstractField
    from core.nitsche_field import NitscheNeoHookean

    monkeypatch.setattr(solver_guards, "_WARNED_CLASSES", set())

    # A field without extra tangent terms: silent in every mode.
    plain = _bare(AbstractField, "raise")
    solver_guards.matrix_free_guard(plain)
    assert not plain._logs

    nit = _bare(NitscheNeoHookean, "warn")
    with pytest.warns(RuntimeWarning, match="omits"):
        solver_guards.matrix_free_guard(nit)
    assert len(nit._logs) == 1
    with warnings.catch_warnings():  # once per class
        warnings.simplefilter("error")
        solver_guards.matrix_free_guard(nit)

    with pytest.raises(RuntimeError, match="matrix_free_cg"):
        solver_guards.matrix_free_guard(_bare(NitscheNeoHookean, "raise"))

    off = _bare(NitscheNeoHookean, "off")
    solver_guards.matrix_free_guard(off)
    assert not off._logs
