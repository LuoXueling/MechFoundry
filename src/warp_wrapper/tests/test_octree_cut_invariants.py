"""Hanging-node invariant check (core/octree_cut.py) and the guards (core/diagnostics.py).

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

from core.octree_cut import (  # noqa: E402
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
    from core import diagnostics
    from core.abstract_field import AbstractField
    from core.nitsche_field import NitscheNeoHookean

    monkeypatch.setattr(diagnostics, "_WARNED_CLASSES", set())

    # A field without extra tangent terms: silent in every mode.
    plain = _bare(AbstractField, "raise")
    diagnostics.matrix_free_guard(plain)
    assert not plain._logs

    nit = _bare(NitscheNeoHookean, "warn")
    with pytest.warns(RuntimeWarning, match="omits"):
        diagnostics.matrix_free_guard(nit)
    assert len(nit._logs) == 1
    with warnings.catch_warnings():  # once per class
        warnings.simplefilter("error")
        diagnostics.matrix_free_guard(nit)

    with pytest.raises(RuntimeError, match="matrix_free_cg"):
        diagnostics.matrix_free_guard(_bare(NitscheNeoHookean, "raise"))

    off = _bare(NitscheNeoHookean, "off")
    diagnostics.matrix_free_guard(off)
    assert not off._logs


_REPORT_FIELDS = ("n_nodes", "n_elements", "n_edge_rows", "n_face_rows", "masters_that_are_slaves",
                  "slaves_with_multiple_rows", "slaves_in_both_tables", "max_vertex_level_jump",
                  "vertex_balance_violations")


def _mask_cases():
    """A clean mesh and broken tables: a duplicated row, a master made a
    slave, a dropped element, no face table, an unbalanced mesh."""
    o = harness.octree_from_levels(harness.balanced_cell_tensor(5, 2, [(16, 16, 16), (3, 3, 28)]))
    eh, fh = torch.as_tensor(o["edge_hanging"]), torch.as_tensor(o["face_hanging"])
    el, x = torch.as_tensor(o["elements"]), torch.as_tensor(o["nodes"])
    u = harness.octree_from_levels(harness.balanced_cell_tensor(4, 1, [(7, 7, 7)], balance=False))
    return [(eh, fh, el, x), (torch.cat([eh, eh[:3]]), fh, el, x),
            (eh, torch.cat([fh, torch.cat([eh[:1, 1:2], fh[:1, 1:]], 1)]), el, x),
            (eh, fh, el[1:], x), (eh, None, el, x),
            tuple(torch.as_tensor(u[k]) for k in ("edge_hanging", "face_hanging", "elements", "nodes"))]


def test_mask_counts_equal_sorted_sets():
    """``_check_by_masks`` (node masks and scatter-min/max, the route for
    tables on the GPU) gives the sorted-set counts on a clean mesh and
    declines every broken one (the caller then takes the sorted sets)."""
    from core.octree_cut import InvariantReport, _check_by_masks, _rows

    results = []
    for eh, fh, el, x in _mask_cases():
        ref = check_hanging_invariants(eh, fh, el, x)
        rep = InvariantReport()
        rep.n_edge_rows = int(eh.shape[0])
        rep.n_face_rows = int(fh.shape[0]) if fh is not None else 0
        got = _check_by_masks(rep, _rows(eh, 3), _rows(fh, 5), el, x)
        if ref.masters_that_are_slaves or ref.slaves_with_multiple_rows or ref.vertex_balance_violations:
            assert not got
        else:
            assert got and [getattr(rep, f) for f in _REPORT_FIELDS] == [getattr(ref, f) for f in _REPORT_FIELDS]
        results.append(got)
    assert any(results) and not all(results)


def _out_of_range_cases():
    # a master id past the last node in the edge table
    eh, fh, el, x = _mask_cases()[0]
    eh2 = torch.as_tensor(eh).clone()
    eh2[0, 1] = int(torch.as_tensor(x).shape[0]) + 5
    return [(eh2, fh, el, x)]


def test_mask_route_declines_out_of_range_ids():
    """A node id outside the mesh: the mask route declines (no write out of
    bounds), and the caller's sorted-set route answers as before."""
    from core.octree_cut import InvariantReport, _check_by_masks, _rows

    eh, fh, el, x = _out_of_range_cases()[0]
    rep = InvariantReport()
    assert not _check_by_masks(rep, _rows(eh, 3), _rows(fh, 5), el, x)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the mask route runs for tables on the GPU")
def test_gpu_check_with_out_of_range_table_id_equals_host_check():
    eh, fh, el, x = _out_of_range_cases()[0]
    c = (eh, fh, el, x)
    a = check_hanging_invariants(*[None if t is None else torch.as_tensor(t).cuda() for t in c])
    b = check_hanging_invariants(*[None if t is None else torch.as_tensor(t).cpu() for t in c])
    assert [getattr(a, f) for f in _REPORT_FIELDS] == [getattr(b, f) for f in _REPORT_FIELDS]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the mask route runs for tables on the GPU")
def test_gpu_check_equals_host_check():
    for c in _mask_cases():
        a = check_hanging_invariants(*[None if t is None else t.cuda() for t in c])
        b = check_hanging_invariants(*[None if t is None else t.cpu() for t in c])
        assert [getattr(a, f) for f in _REPORT_FIELDS] == [getattr(b, f) for f in _REPORT_FIELDS]
        assert a.ok == b.ok

