"""Stage C2: TransferOp and PointSampler (core/transfer.py).

Pairs of 2:1 vertex-balanced octrees (a sphere band and a shifted, resized
or coarsened copy) are built with ``leaves_to_mesh``.  The tests check:

* values at matched nodes are copied bit for bit (float32 and float64);
* affine fields are reproduced exactly everywhere inside the old domain, for
  split-only, merge-only and mixed changes;
* split-only transfers reproduce the old finite-element field exactly, and
  the round trip fine -> coarse returns it unchanged;
* the result satisfies the new hanging constraints (residual < 1e-12 in
  float64), and old slaves are folded into their masters;
* vector fields of any width, ``apply_many``, ``apply_T`` is the transpose;
* holes: nodes outside the old mesh are filled with convex weights
  (constants exact), equal to today's nearest copy;
* the legacy adapter path (mesh dictionaries, physical scaling, trimmed and
  compacted meshes, frame inference) gives the same operator as the cuts;
* agreement with a frozen copy of today's ``_interpolate_displacement`` and
  ``octree_hex_interpolate`` wherever the old rule is exact.

CPU only.

    conda activate mechfoundry-warp117
    cd src/warp_wrapper
    CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_transfer.py -q
"""

import functools
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent  # src/warp_wrapper
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.octree_cut import (  # noqa: E402
    LatticeFrame,
    OctreeCut,
    check_cut_invariants,
    leaves_to_mesh,
    morton_encode,
)
from core.transfer import (  # noqa: E402
    PointSampler,
    TransferOp,
    common_cuts,
    sample_points,
)

DEPTH = 5


# ---------------------------------------------------------------------------
# Octree builders
# ---------------------------------------------------------------------------
def balanced_leaves(levels: torch.Tensor, depth: int):
    """Leaves of the smallest 2:1 vertex-balanced octree whose finest-cell
    levels are at least ``levels`` (a dense ``(2^D)^3`` array)."""
    L = levels.clone().long()
    while True:
        prev = L.clone()
        L = torch.maximum(L, (F.max_pool3d(L.double()[None, None], 3, 1, 1)[0, 0] - 1).long())
        for lev in range(depth):
            b = 1 << (depth - lev)
            bm = F.max_pool3d(L.double()[None, None], b, b)[0, 0] > lev
            up = bm.repeat_interleave(b, 0).repeat_interleave(b, 1).repeat_interleave(b, 2)
            L = torch.where(up, torch.clamp(L, min=lev + 1), L)
        if torch.equal(L, prev):
            break
    N = 1 << depth
    ijk = torch.stack(torch.meshgrid(*(torch.arange(N),) * 3, indexing="ij"), -1).reshape(-1, 3)
    lv = L.reshape(-1)
    code = morton_encode(ijk >> (depth - lv).unsqueeze(1), lv)
    pair = torch.unique(torch.stack([lv, code], 1), dim=0)
    return pair[:, 1], pair[:, 0]


def band_levels(depth, centre, radius, fine=None, base=2, width=2.0):
    """Finest-cell target levels: ``fine`` within ``width`` cells of a sphere."""
    N = 1 << depth
    fine = depth if fine is None else fine
    x = (torch.arange(N, dtype=torch.float64) + 0.5) / N
    X, Y, Z = torch.meshgrid(x, x, x, indexing="ij")
    d = ((X - centre[0]) ** 2 + (Y - centre[1]) ** 2 + (Z - centre[2]) ** 2).sqrt() - radius
    L = torch.full(X.shape, base, dtype=torch.long)
    L[d.abs() < width / N] = fine
    return L


FRAME = LatticeFrame.centered_cube(1.0, DEPTH)


@functools.lru_cache(maxsize=None)
def make_cut(kind: str) -> OctreeCut:
    D = DEPTH
    if kind == "A":  # sphere band at the finest level
        L = band_levels(D, (0.5, 0.5, 0.5), 0.3)
    elif kind == "B":  # the band moved: splits and merges (mixed)
        L = band_levels(D, (0.53, 0.5, 0.47), 0.3)
    elif kind == "A_fine":  # A plus a refined box: split only
        L = torch.maximum(band_levels(D, (0.5, 0.5, 0.5), 0.3), _box_levels(D, (8, 8, 8), (20, 16, 24), D))
    elif kind == "A_coarse":  # A with its band one level coarser: merge only
        L = band_levels(D, (0.5, 0.5, 0.5), 0.3, fine=D - 1, width=4.0)
    elif kind == "uniform3":
        L = torch.full((1 << D,) * 3, 3, dtype=torch.long)
    else:
        raise ValueError(kind)
    codes, levels = balanced_leaves(L, D)
    return leaves_to_mesh(codes, levels, D, FRAME)


def _box_levels(D, lo, hi, level):
    L = torch.zeros((1 << D,) * 3, dtype=torch.long)
    L[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = level
    return L


def _leafset(cut):
    return set(zip(cut.elem_level.tolist(), cut.elem_code.tolist()))


def affine(x):
    """A 4-component affine field of positions (float64)."""
    return torch.stack(
        [1.0 + 2.0 * x[:, 0] - x[:, 1] + 0.5 * x[:, 2],
         -0.25 + 0.75 * x[:, 1],
         3.0 * x[:, 2] - 2.0 * x[:, 0],
         torch.full_like(x[:, 0], 7.0)],
        dim=1,
    )


def constrained_random(cut, k=3, dtype=torch.float64, seed=0):
    """A random nodal field that satisfies the cut's hanging constraints
    (a member of the cut's finite-element space)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(cut.n_nodes, k, generator=g, dtype=torch.float64)
    return enforce(cut, x).to(dtype)


def enforce(cut, x):
    x = x.clone()
    eh, fh = cut.edge_hanging.long(), cut.face_hanging.long()
    if eh.numel():
        x[eh[:, 0]] = 0.5 * (x[eh[:, 1]] + x[eh[:, 2]])
    if fh.numel():
        x[fh[:, 0]] = 0.25 * (x[fh[:, 1]] + x[fh[:, 2]] + x[fh[:, 3]] + x[fh[:, 4]])
    return x


def tie_residual(cut, x):
    r = torch.zeros((), dtype=x.dtype)
    eh, fh = cut.edge_hanging.long(), cut.face_hanging.long()
    if eh.numel():
        r = torch.maximum(r, (x[eh[:, 0]] - 0.5 * (x[eh[:, 1]] + x[eh[:, 2]])).abs().max())
    if fh.numel():
        r = torch.maximum(r, (x[fh[:, 0]] - 0.25 * x[fh[:, 1:]].sum(1)).abs().max())
    return float(r)


def slave_mask(cut):
    m = torch.zeros(cut.n_nodes, dtype=torch.bool)
    m[cut.edge_hanging[:, 0].long()] = True
    m[cut.face_hanging[:, 0].long()] = True
    return m


# ---------------------------------------------------------------------------
# Fixtures sanity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["A", "B", "A_fine", "A_coarse"])
def test_fixture_cuts_are_valid(kind):
    rep = check_cut_invariants(make_cut(kind))
    assert rep.ok, rep.summary()


def test_fixture_changes_have_the_intended_type():
    A, Af, Ac, B = (_leafset(make_cut(k)) for k in ("A", "A_fine", "A_coarse", "B"))

    def finer_only(new):  # every leaf of `new` is a leaf of A or a descendant
        return all(any(lv >= l0 and (c >> 3 * (lv - l0)) in {cc for ll, cc in A if ll == l0}
                       for l0 in range(lv + 1)) for lv, c in new - A)

    assert Af != A and finer_only(Af)
    assert Ac != A and not finer_only(Ac)
    assert B - A and A - B


# ---------------------------------------------------------------------------
# Exactness
# ---------------------------------------------------------------------------
PAIRS = [("A", "B"), ("B", "A"), ("A", "A_fine"), ("A_fine", "A"), ("A", "A_coarse"),
         ("A_coarse", "A"), ("uniform3", "A"), ("A", "uniform3")]


@pytest.mark.parametrize("old,new", PAIRS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_matched_nodes_are_copied_bit_for_bit(old, new, dtype):
    oc, nc = make_cut(old), make_cut(new)
    op = TransferOp.build(oc, nc)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(oc.n_nodes, 3, generator=g, dtype=torch.float64).to(dtype)  # unconstrained
    y = op.apply(x)
    assert y.dtype == dtype
    m = op.matched & ~slave_mask(nc)
    assert int(m.sum()) > 0
    assert torch.equal(y[m], x[op.new2old[m]])
    # with constrain=False every matched node, slave or not, is a pure copy
    op0 = TransferOp.build(oc, nc, constrain=False)
    y0 = op0.apply(x)
    assert torch.equal(y0[op0.matched], x[op0.new2old[op0.matched]])


@pytest.mark.parametrize("old,new", PAIRS)
def test_affine_fields_are_exact(old, new):
    oc, nc = make_cut(old), make_cut(new)
    op = TransferOp.build(oc, nc)
    assert op.counts["nearest"] == op.counts["unassigned"] == 0
    y = op.apply(affine(oc.positions("f64")))
    want = affine(nc.positions("f64"))
    assert (y - want).abs().max().item() < 1e-13


@pytest.mark.parametrize("old,new", [("A", "A_fine"), ("A_coarse", "A"), ("uniform3", "A"), ("A", "B")])
def test_old_fe_field_is_reproduced_at_new_nodes(old, new):
    """New nodes take the value of the old finite-element function there
    (exact for splits); checked against point sampling of the old cut."""
    oc, nc = make_cut(old), make_cut(new)
    x = constrained_random(oc)
    op = TransferOp.build(oc, nc, constrain=False)
    y = op.apply(x)
    ref = sample_points(oc, x, nc.positions("f64"))
    assert (y - ref).abs().max().item() < 1e-13
    if old != "A" or new == "A_fine":  # split only: new space contains the old one
        yc = TransferOp.build(oc, nc).apply(x)
        assert (yc - ref).abs().max().item() < 1e-13


@pytest.mark.parametrize("old,new", [("A", "A_fine"), ("A_coarse", "A"), ("uniform3", "A")])
def test_split_round_trip_is_identity(old, new):
    oc, nc = make_cut(old), make_cut(new)
    x = constrained_random(oc, k=2)
    fine = TransferOp.build(oc, nc).apply(x)
    back = TransferOp.build(nc, oc)
    assert back.counts["matched"] == oc.n_nodes  # every coarse node survives
    xb = back.apply(fine)
    assert (xb - x).abs().max().item() < 1e-13
    nonslave = ~slave_mask(oc)
    assert torch.equal(xb[nonslave], x[nonslave])


def test_merge_is_injection():
    """Fine -> coarse: every surviving node keeps its value, hanging nodes of
    the coarse mesh are tied, nothing is interpolated or filled."""
    oc, nc = make_cut("A"), make_cut("A_coarse")
    op = TransferOp.build(oc, nc)
    x = constrained_random(oc)
    y = op.apply(x)
    assert op.counts["nearest"] == 0
    free = op.matched & ~slave_mask(nc)
    assert torch.equal(y[free], x[op.new2old[free]])
    assert tie_residual(nc, y) < 1e-12


@pytest.mark.parametrize("old,new", PAIRS)
def test_result_satisfies_new_hanging_constraints(old, new):
    oc, nc = make_cut(old), make_cut(new)
    g = torch.Generator().manual_seed(2)
    x = torch.randn(oc.n_nodes, 3, generator=g, dtype=torch.float64)
    y = TransferOp.build(oc, nc).apply(x)
    assert tie_residual(nc, y) < 1e-12
    assert op_rows_are_affine(TransferOp.build(oc, nc))


def op_rows_are_affine(op):
    s = torch.zeros(op.n_new, dtype=torch.float64)
    rows = torch.repeat_interleave(torch.arange(op.n_new), op.indptr[1:] - op.indptr[:-1])
    s.index_add_(0, rows, op.w)
    return bool(((s - 1).abs() < 1e-14).all())


def test_old_slaves_are_folded_into_masters():
    # constrain=False: with it, a new slave's row is its masters' rows, and a
    # master may be a copied old slave (copies are kept exact on purpose)
    oc, nc = make_cut("A"), make_cut("B")
    op = TransferOp.build(oc, nc, constrain=False)
    sl = slave_mask(oc)
    interp_rows = ~op.matched
    rows = torch.repeat_interleave(torch.arange(op.n_new), op.indptr[1:] - op.indptr[:-1])
    on_interp = interp_rows[rows]
    assert not bool(sl[op.cols[on_interp]].any())
    # an unconstrained old field: folding means old slave values are ignored
    g = torch.Generator().manual_seed(3)
    x = torch.randn(oc.n_nodes, 1, generator=g, dtype=torch.float64)
    x2 = x.clone()
    x2[sl] += 100.0
    d = op.apply(x) - op.apply(x2)
    assert d[interp_rows].abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# Vector fields, transpose
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 3, 7])
def test_vector_fields_of_any_width(k):
    oc, nc = make_cut("A"), make_cut("B")
    op = TransferOp.build(oc, nc)
    x = constrained_random(oc, k=k, seed=k)
    y = op.apply(x)
    assert y.shape == (nc.n_nodes, k)
    for c in range(k):
        assert torch.equal(op.apply(x[:, c]), y[:, c])
    u, v, a = op.apply_many(x, x[:, 0], torch.stack([x, 2 * x], dim=1))
    assert torch.equal(u, y) and torch.equal(v, y[:, 0])
    assert a.shape == (nc.n_nodes, 2, k) and torch.allclose(a[:, 1], 2 * y)


def test_apply_T_is_the_transpose():
    oc, nc = make_cut("A"), make_cut("B")
    op = TransferOp.build(oc, nc)
    g = torch.Generator().manual_seed(4)
    x = torch.randn(oc.n_nodes, 3, generator=g, dtype=torch.float64)
    gn = torch.randn(nc.n_nodes, 3, generator=g, dtype=torch.float64)
    lhs = (op.apply(x) * gn).sum()
    rhs = (x * op.apply_T(gn)).sum()
    assert abs(float(lhs - rhs)) < 1e-10 * float(lhs.abs() + 1)
    assert op.apply_T(gn).shape == (oc.n_nodes, 3)


def test_rows_have_at_most_eight_entries_before_constraints():
    op = TransferOp.build(make_cut("A"), make_cut("B"), constrain=False)
    assert op.max_row_nnz() <= 8


# ---------------------------------------------------------------------------
# Holes
# ---------------------------------------------------------------------------
def trimmed_dict(cut, keep, position_mode="f64", scale=None):
    """Mesh dictionary of ``cut`` restricted to elements ``keep``, compacted
    exactly as ``NitscheField._trim_exterior_elements`` does."""
    d = cut.to_octree_dict(position_mode=position_mode, keep_empty_hanging=True)
    el = d["elements"][keep]
    active = torch.zeros(cut.n_nodes, dtype=torch.bool)
    active[el.reshape(-1)] = True
    out = {}
    for key, nm in (("edge_hanging", 2), ("face_hanging", 4)):
        h = d[key]
        rows = active[h[:, 0]] & active[h[:, 1:1 + nm]].all(1)
        out[key] = h[rows]
    active[:] = False
    active[el.reshape(-1)] = True
    for key in ("edge_hanging", "face_hanging"):
        active[out[key].reshape(-1)] = True
    idx = torch.nonzero(active).squeeze(1)
    new_id = torch.full((cut.n_nodes,), -1, dtype=torch.long)
    new_id[idx] = torch.arange(idx.numel())
    nodes = d["nodes"][idx]
    if scale is not None:
        nodes = (nodes - scale[1]) * scale[0]
    res = {"nodes": nodes, "elements": new_id[el]}
    for key in ("edge_hanging", "face_hanging"):
        res[key] = new_id[out[key]]
    return res, idx


def ball_keep(cut, centre, radius, inside=True):
    a = cut.elem_anchor.double() + 0.5 * cut.elem_scale.double().unsqueeze(1)
    c = (a / (1 << cut.depth)) - torch.tensor(centre, dtype=torch.float64)
    r = c.norm(dim=1)
    return r < radius if inside else r >= radius


def test_hole_fill_reproduces_constants_and_stays_in_range():
    full = make_cut("B")
    # old mesh: A with a ball-shaped hole; new mesh: full B
    A = make_cut("A")
    d, _ = trimmed_dict(A, ball_keep(A, (0.3, 0.5, 0.5), 0.18, inside=False))
    oc = OctreeCut.from_octree_dict(d, frame=FRAME)
    op = TransferOp.build(oc, full)
    assert op.counts["unassigned"] == 0
    assert op.counts["nearest"] > 0
    assert bool((op.w > 0).all())  # convex rows
    assert op_rows_are_affine(op)
    x = constrained_random(oc, k=1)
    y = op.apply(x)
    assert y.min() >= x.min() - 1e-12 and y.max() <= x.max() + 1e-12
    y1 = op.apply(torch.full((oc.n_nodes, 2), 3.25, dtype=torch.float64))
    assert (y1 - 3.25).abs().max().item() < 1e-14
    assert tie_residual(full, y) < 1e-12
    # free nodes inside the old domain stay exact for affine fields (a slave
    # inside may have a master in the hole, whose value is filled)
    ya = op.apply(affine(oc.positions("f64")))
    want = affine(full.positions("f64"))
    ok = sample_inside(oc, full.positions("f64")) & ~slave_mask(full)
    assert (ya[ok] - want[ok]).abs().max().item() < 1e-13


def sample_inside(cut, pts):
    from core.transfer import _locate_closed

    e, _ = _locate_closed(cut, cut.frame.to_lattice(pts))
    return e >= 0


def test_nearest_fill_matches_todays_nearest_copy():
    """With no constraints, every hole node copies the
    value of its nearest assigned node, as today's phase 3 does."""
    A, B = make_cut("A"), make_cut("B")
    d, _ = trimmed_dict(A, ball_keep(A, (0.3, 0.5, 0.5), 0.18, inside=False))
    oc = OctreeCut.from_octree_dict(d, frame=FRAME)
    x = constrained_random(oc, k=3)
    op = TransferOp.build(oc, B, constrain=False)
    y = op.apply(x)
    ref = legacy_interpolate_displacement(oc.positions("f64").float(), x.float(), oc.elements,
                                          B.positions("f64").float())
    inside = sample_inside(oc, B.positions("f64"))
    hole = ~inside
    assert int(hole.sum()) > 0
    # inside the old domain both are the old FE function (float32 rounding)
    assert (y[inside].float() - ref[inside]).abs().max().item() < 1e-5
    # hole nodes: today's nearest copy picks the nearest of the assigned nodes;
    # ties between equidistant nodes may resolve differently, so compare the
    # distance to the source node instead of the value
    pos = B.positions("f64")
    for i in torch.nonzero(hole).squeeze(1)[:50].tolist():
        src_val = y[i]
        cand = torch.nonzero(inside).squeeze(1)
        dmin = (pos[cand] - pos[i]).norm(dim=1).min()
        match = cand[((y[cand] - src_val).abs().max(1).values == 0)]
        assert (pos[match] - pos[i]).norm(dim=1).min() <= dmin + 1e-12


def _holed_cut(radius=0.18):
    """A with a ball-shaped hole (the old mesh of the hole tests)."""
    A = make_cut("A")
    d, _ = trimmed_dict(A, ball_keep(A, (0.3, 0.5, 0.5), radius, inside=False))
    return OctreeCut.from_octree_dict(d, frame=FRAME)


def test_fill_rule_is_checked():
    with pytest.raises(ValueError):
        TransferOp.build(make_cut("A"), make_cut("B"), fill="copy")


def test_extrapolating_fill_is_exact_for_affine_fields():
    """fill="extrapolate": nodes in the hole take the nearest old leaf's trilinear field,
    extrapolated: constants and affine fields carry over exactly everywhere,
    the hole included, and the new hanging constraints hold."""
    full = make_cut("B")
    oc = _holed_cut()
    op = TransferOp.build(oc, full, fill="extrapolate")
    assert op.counts["unassigned"] == 0
    assert op.counts["nearest"] > 0  # the fill count
    assert op_rows_are_affine(op)  # rows sum to one (they are not convex)
    y1 = op.apply(torch.full((oc.n_nodes, 2), 3.25, dtype=torch.float64))
    assert (y1 - 3.25).abs().max().item() < 1e-13
    ya = op.apply(affine(oc.positions("f64")))
    want = affine(full.positions("f64"))
    assert (ya - want).abs().max().item() < 1e-12
    assert tie_residual(full, op.apply(constrained_random(oc, k=1))) < 1e-12


_CORNERS = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))


def test_extrapolating_fill_uses_the_nearest_leaf():
    """fill="extrapolate", no constraints, each hole node's value is the trilinear field of
    its nearest old leaf, evaluated at the node (reference coordinates
    outside [0, 1]); inside the old domain the old FE function is kept."""
    from core.transfer import nearest_leaves

    full = make_cut("B")
    oc = _holed_cut()
    x = constrained_random(oc, k=3)
    y = TransferOp.build(oc, full, constrain=False, fill="extrapolate").apply(x)
    pos = full.positions("f64")
    inside = sample_inside(oc, pos)
    assert (y[inside] - sample_points(oc, x, pos[inside])).abs().max().item() < 1e-13
    hole = torch.nonzero(~inside).squeeze(1)
    assert hole.numel() > 0
    u = full.node_ijk[hole].to(torch.float64)
    e = nearest_leaves(oc, u)
    lo = oc.elem_anchor[e].to(torch.float64)
    sc = oc.elem_scale[e].to(torch.float64).unsqueeze(1)
    ref = (u - lo) / sc
    assert bool(((ref < 0) | (ref > 1)).any(1).all())  # outside their leaf
    off = torch.tensor(_CORNERS, dtype=torch.float64)
    corner = lo.unsqueeze(1) + sc.unsqueeze(1) * off  # [n, 8, 3] lattice
    # the leaf's corner values (sampled, so hanging corners are resolved)
    cv = sample_points(oc, x, oc.frame.positions(corner.reshape(-1, 3))).reshape(-1, 8, 3)
    w = torch.ones(hole.numel(), 8, dtype=torch.float64)
    for a in range(3):
        w = w * torch.where(off[:, a] > 0, ref[:, a:a + 1], 1.0 - ref[:, a:a + 1])
    want = (w.unsqueeze(2) * cv).sum(1)
    assert (y[hole] - want).abs().max().item() < 1e-11


def test_keep_elem_holes_equal_compacted_holes():
    A, B = make_cut("A"), make_cut("B")
    keep = ball_keep(A, (0.3, 0.5, 0.5), 0.18, inside=False)
    d, idx = trimmed_dict(A, keep)
    oc = OctreeCut.from_octree_dict(d, frame=FRAME)
    masked = OctreeCut(**{f: getattr(A, f) for f in (
        "depth", "frame", "node_keys", "elements", "elem_level", "elem_code", "zorder",
        "edge_hanging", "face_hanging")}, keep_elem=keep)
    x = constrained_random(oc, k=2)
    xf = torch.zeros(A.n_nodes, 2, dtype=torch.float64)
    xf[idx] = x
    # the compacted mesh keeps only rows whose nodes survive; mirror that
    masked.edge_hanging = A.edge_hanging[torch.isin(A.edge_hanging[:, 0], idx)
                                         & torch.isin(A.edge_hanging[:, 1:], idx).all(1)]
    masked.face_hanging = A.face_hanging[torch.isin(A.face_hanging[:, 0], idx)
                                         & torch.isin(A.face_hanging[:, 1:], idx).all(1)]
    y1 = TransferOp.build(oc, B).apply(x)
    op2 = TransferOp.build(masked, B)
    y2 = op2.apply(xf)
    inside = sample_inside(oc, B.positions("f64"))
    assert (y1[inside] - y2[inside]).abs().max().item() < 1e-13


# ---------------------------------------------------------------------------
# Legacy adapter path
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("position_mode", ["f32", "f64"])
def test_from_meshes_equals_build_on_cuts(position_mode):
    oc, nc = make_cut("A"), make_cut("B")
    od = oc.to_octree_dict(position_mode=position_mode)
    nd = nc.to_octree_dict(position_mode=position_mode)
    op, oc2, nc2 = TransferOp.from_meshes(od, nd)
    ref = TransferOp.build(oc, nc)
    assert torch.equal(oc2.node_keys, oc.node_keys) and torch.equal(nc2.node_keys, nc.node_keys)
    assert torch.equal(op.indptr, ref.indptr) and torch.equal(op.cols, ref.cols)
    assert torch.equal(op.w, ref.w)
    # reuse of the previous new cut as the next old cut
    op2, _, _ = TransferOp.from_meshes(nd, od, old_cut=nc2)
    ref2 = TransferOp.build(nc, oc)
    assert torch.equal(op2.cols, ref2.cols) and torch.equal(op2.w, ref2.w)


def test_from_meshes_trimmed_physical_meshes_with_inferred_frame():
    """Shape-opt inner meshes: trimmed, compacted, scaled to physical space,
    no frame entry.  The two inferred frames may differ by a shift; the joint
    inference must still give the operator of the true frame."""
    A, B = make_cut("A"), make_cut("B")
    scale = (torch.tensor([2.0, 1.5, 0.75], dtype=torch.float64), torch.tensor([-0.5, -0.5, -0.5],
                                                                                dtype=torch.float64))
    keepA = ball_keep(A, (0.5, 0.5, 0.5), 0.33)
    keepB = ball_keep(B, (0.53, 0.5, 0.47), 0.33)
    dA, idxA = trimmed_dict(A, keepA, scale=scale)
    dB, idxB = trimmed_dict(B, keepB, scale=scale)
    dA["nodes"] = dA["nodes"].float()
    dB["nodes"] = dB["nodes"].float()
    op, ocA, ocB = TransferOp.from_meshes(dA, dB)
    x = affine(dA["nodes"].double())
    y = op.apply(x)
    want = affine(dB["nodes"].double())
    inside = sample_inside(ocA, ocB.positions("f64"))
    assert bool(inside.any())
    err = (y[inside] - want[inside]).abs().max().item()
    assert err < 1e-5  # float32 physical positions
    # matched keys are the true shared nodes
    shared = torch.isin(B.node_keys[idxB], A.node_keys[idxA])
    assert torch.equal(op.matched, shared)


# ---------------------------------------------------------------------------
# Frozen references (today's code, before C2)
# ---------------------------------------------------------------------------
def legacy_interpolate_displacement(old_nodes, old_disp, old_elems, new_nodes):
    """Phases 1-3 of ``AbstractField._interpolate_displacement`` at 4210f78."""
    device = new_nodes.device
    V_new = len(new_nodes)
    D = old_disp.shape[1]
    new_u = torch.zeros(V_new, D, device=device, dtype=old_disp.dtype)
    dx = torch.zeros(3, device=device)
    for ax in range(3):
        sp = []
        for ns in (old_nodes, new_nodes):
            ux = torch.unique(ns[:, ax])
            if len(ux) >= 2:
                sp.append((ux[1:] - ux[:-1]).min())
        dx[ax] = min(sp) if sp else 1.0
    origin = torch.minimum(old_nodes.min(dim=0).values, new_nodes.min(dim=0).values)
    old_gi = torch.round((old_nodes - origin) / dx).long()
    new_gi = torch.round((new_nodes - origin) / dx).long()
    all_gi = torch.cat([old_gi, new_gi], dim=0)
    npa_max = all_gi.max(dim=0).values + 1
    stride = torch.tensor([npa_max[1] * npa_max[2], npa_max[2], 1], device=device, dtype=torch.long)
    old_keys = (old_gi * stride).sum(dim=1)
    new_keys = (new_gi * stride).sum(dim=1)
    oks, osi = old_keys.sort()
    pos = torch.searchsorted(oks, new_keys)
    pc = pos.clamp(max=len(oks) - 1)
    matched = (pos < len(oks)) & (oks[pc] == new_keys)
    new_u[matched] = old_disp[osi[pc][matched]]
    remaining_idx = torch.where(~matched)[0]
    if len(remaining_idx) > 0:
        rem = new_nodes[remaining_idx]
        ep = old_nodes[old_elems.long()]
        lo = ep.min(dim=1).values
        hi = ep.max(dim=1).values
        size = hi - lo
        tol = size.min().item() * 1e-6
        inside = ((rem.unsqueeze(1) >= lo.unsqueeze(0) - tol) & (rem.unsqueeze(1) <= hi.unsqueeze(0) + tol)).all(2)
        has = inside.any(dim=1)
        ei = inside.float().argmax(dim=1)
        ii = remaining_idx[has]
        if len(ii) > 0:
            ie = ei[has]
            loc = ((new_nodes[ii] - lo[ie]) / size[ie].clamp(min=1e-12)).clamp(0.0, 1.0)
            xi, eta, zeta = loc[:, 0], loc[:, 1], loc[:, 2]
            N = torch.stack([(1 - xi) * (1 - eta) * (1 - zeta), xi * (1 - eta) * (1 - zeta),
                             xi * eta * (1 - zeta), (1 - xi) * eta * (1 - zeta),
                             (1 - xi) * (1 - eta) * zeta, xi * (1 - eta) * zeta,
                             xi * eta * zeta, (1 - xi) * eta * zeta], dim=1)
            new_u[ii] = (N.unsqueeze(-1) * old_disp[old_elems[ie].long()]).sum(dim=1)
        oi = remaining_idx[~has]
        if len(oi) > 0:
            ai = torch.cat([torch.where(matched)[0], ii]) if len(ii) else torch.where(matched)[0]
            d = torch.cdist(new_nodes[oi].float(), new_nodes[ai].float())
            new_u[oi] = new_u[ai[d.argmin(dim=1)]]
    return new_u


def legacy_octree_hex_interpolate(nodes, elements, node_field, q):
    """``remeshing.octree_hex_interpolate`` at 4210f78 (unchunked)."""
    nd = nodes.double()
    el = elements.long()
    f = node_field.double()
    sq = f.dim() == 1
    if sq:
        f = f.unsqueeze(-1)
    qd = q.double()
    en = nd[el]
    lo, hi = en.amin(1), en.amax(1)
    ext = (hi - lo).clamp_min(1e-30)
    tol = ext.amin(1, keepdim=True) * 1e-6
    c = ((qd.unsqueeze(1) >= lo.unsqueeze(0) - tol.unsqueeze(0)).all(-1)
         & (qd.unsqueeze(1) <= hi.unsqueeze(0) + tol.unsqueeze(0)).all(-1))
    anyh = c.any(1)
    idx = c.int().argmax(1)
    if bool((~anyh).any()):
        ctr = 0.5 * (lo + hi)
        idx[~anyh] = ((qd[~anyh].unsqueeze(1) - ctr.unsqueeze(0)) ** 2).sum(-1).argmin(1)
    loc = ((qd - lo[idx]) / ext[idx]).clamp(0, 1)
    xi, eta, zeta = loc[:, 0], loc[:, 1], loc[:, 2]
    N = torch.stack([(1 - xi) * (1 - eta) * (1 - zeta), xi * (1 - eta) * (1 - zeta),
                     xi * eta * (1 - zeta), (1 - xi) * eta * (1 - zeta),
                     (1 - xi) * (1 - eta) * zeta, xi * (1 - eta) * zeta,
                     xi * eta * zeta, (1 - xi) * eta * zeta], dim=-1)
    r = (N.unsqueeze(-1) * f[el[idx]]).sum(1)
    return (r.squeeze(-1) if sq else r).to(node_field.dtype)


def legacy_octree_hex_interpolate_chunked(nodes, elements, node_field, q, chunk=512):
    """The same, with today's chunking of query points (for benchmarks)."""
    out = [legacy_octree_hex_interpolate(nodes, elements, node_field, q[i:i + chunk])
           for i in range(0, q.shape[0], chunk)]
    return torch.cat(out)


@pytest.mark.parametrize("old,new", [("A", "B"), ("A", "A_fine"), ("A", "A_coarse")])
def test_agrees_with_todays_warm_start_inside_the_old_mesh(old, new):
    """For an old field in the old FE space, today's first-box rule and the
    new operator give the same values (before constraint enforcement); at
    matched nodes they are bit-identical."""
    oc, nc = make_cut(old), make_cut(new)
    x = constrained_random(oc, k=3, dtype=torch.float32)
    on = oc.positions("f32")
    nn = nc.positions("f32")
    ref = legacy_interpolate_displacement(on, x, oc.elements, nn)
    op = TransferOp.build(oc, nc, constrain=False)
    y = op.apply(x)
    assert torch.equal(y[op.matched], ref[op.matched])
    assert (y - ref).abs().max().item() < 1e-5


def test_point_sampler_agrees_with_todays_octree_hex_interpolate():
    oc = make_cut("A")
    x = constrained_random(oc, k=2)
    g = torch.Generator().manual_seed(5)
    pts = (torch.rand(400, 3, generator=g, dtype=torch.float64) - 0.5) * 0.98
    # include lattice points, face points and the cube's upper corner
    pts = torch.cat([pts, oc.positions("f64")[::37], torch.tensor([[0.5, 0.5, 0.5]], dtype=torch.float64)])
    ref = legacy_octree_hex_interpolate(oc.positions("f64"), oc.elements, x, pts)
    got = sample_points(oc, x, pts)
    assert (got - ref).abs().max().item() < 1e-12
    s = PointSampler.build(oc, pts)
    assert s.n_outside == 0
    assert torch.equal(s.apply(x[:, 0]), got[:, 0])


def test_point_sampler_rim_and_outside_points():
    A = make_cut("A")
    keep = ball_keep(A, (0.5, 0.5, 0.5), 0.25)
    d, _ = trimmed_dict(A, keep)
    oc = OctreeCut.from_octree_dict(d, frame=FRAME)
    x = affine(oc.positions("f64"))
    # rim: nodes of the trimmed mesh lie on hole boundaries
    pts = oc.positions("f64")
    got = sample_points(oc, x, pts)
    assert (got - x).abs().max().item() < 1e-13
    s = PointSampler.build(oc, pts)
    assert s.n_outside == 0
    # outside points: evaluated at the closest point of the nearest leaf
    far = torch.tensor([[0.45, 0.0, 0.0], [0.0, -0.45, 0.1]], dtype=torch.float64)
    s2 = PointSampler.build(oc, far)
    assert s2.n_outside == 2
    v = s2.apply(x)
    assert torch.isfinite(v).all()


def test_common_cuts_rejects_mismatched_lattices():
    oc, nc = make_cut("A"), make_cut("B")
    shifted = LatticeFrame((-0.5 + 0.5 / 32,) * 3, (1 / 32,) * 3, DEPTH)
    nc2 = OctreeCut(**{**{f: getattr(nc, f) for f in (
        "depth", "node_keys", "elements", "elem_level", "elem_code", "zorder",
        "edge_hanging", "face_hanging")}, "frame": shifted})
    with pytest.raises(ValueError):
        TransferOp.build(oc, nc2)
    # common_cuts on dictionaries finds the shared frame
    a, b = common_cuts(oc.to_octree_dict("f64"), nc.to_octree_dict("f64"))
    assert a.frame == b.frame


def test_chained_hanging_rows_resolve():
    """An invalid cut where a master is itself a slave: the constrained
    result still satisfies every row (chains resolved by passes)."""
    oc, nc = make_cut("A"), make_cut("B")
    eh = nc.edge_hanging.clone()
    s, m1, m2 = (int(v) for v in eh[0])
    # tie m1 to two other free nodes
    free = torch.nonzero(~slave_mask(nc)).squeeze(1)
    a, b = (int(v) for v in free[(free != m1) & (free != m2)][:2])
    chained = OctreeCut(**{**{f: getattr(nc, f) for f in (
        "depth", "frame", "node_keys", "elements", "elem_level", "elem_code", "zorder",
        "face_hanging")}, "edge_hanging": torch.cat([eh, torch.tensor([[m1, min(a, b), max(a, b)]])])})
    g = torch.Generator().manual_seed(6)
    x = torch.randn(oc.n_nodes, 2, generator=g, dtype=torch.float64)
    y = TransferOp.build(oc, chained).apply(x)
    assert tie_residual(chained, y) < 1e-12


def test_octree_hex_interpolate_uses_the_keyed_sampler():
    """remeshing.octree_hex_interpolate (now PointSampler) against its frozen
    pre-C2 copy, for nodes in key order and shuffled (meshes read from VTU)."""
    from core.remeshing import octree_hex_interpolate

    oc = make_cut("B")
    x = constrained_random(oc, k=3, dtype=torch.float32)
    nodes = oc.positions("f32")
    g = torch.Generator().manual_seed(7)
    pts = (torch.rand(300, 3, generator=g, dtype=torch.float64) - 0.5) * 0.99
    pts = torch.cat([pts, nodes.double()[::29]]).float()
    ref = legacy_octree_hex_interpolate(nodes, oc.elements, x, pts)
    got = octree_hex_interpolate(nodes, oc.elements, x, pts)
    assert got.dtype == x.dtype and got.shape == ref.shape
    assert (got - ref).abs().max().item() < 1e-5
    perm = torch.randperm(oc.n_nodes, generator=g)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(oc.n_nodes)
    got_p = octree_hex_interpolate(nodes[perm], inv[oc.elements], x[perm], pts)
    assert torch.equal(got_p, got)
    got1 = octree_hex_interpolate(nodes, oc.elements, x[:, 1], pts)
    assert got1.shape == (pts.shape[0],) and torch.equal(got1, got[:, 1])


# ---------------------------------------------------------------------------
# Nearest leaf of points outside every active leaf (local search)
# ---------------------------------------------------------------------------
def _brute_nearest(cut, q):
    """The search ``nearest_leaves`` replaces: every active leaf's box distance."""
    from core import transfer as TR

    act = torch.arange(cut.n_elems)
    if cut.keep_elem is not None:
        act = act[cut.keep_elem.bool()]
    lo = cut.elem_anchor[act].to(torch.float64)
    hi = lo + cut.elem_scale[act].to(torch.float64).unsqueeze(1)
    out = []
    for s in range(0, q.shape[0], 256):
        d = TR._box_dist2(q[s : s + 256].unsqueeze(1), lo.unsqueeze(0), hi.unsqueeze(0))
        out.append(act[d.argmin(dim=1)])
    return torch.cat(out)


def _outside_cuts():
    """Cut A clipped by a plane (points beyond the cap), and the same with a
    trimmed hole (points inside the hole)."""
    from core.octree_cut import clip_cut, trim_cut

    A = make_cut("A")
    clipped = clip_cut(A, (-1.0, -1.0, -1.0), (1.0, 1.0, 0.1))
    holed = trim_cut(clipped, ball_keep(clipped, (0.75, 0.5, 0.4), 0.15, inside=False))
    return clipped, holed


def test_nearest_leaves_equals_testing_every_leaf():
    from core import transfer as TR

    N = 1 << DEPTH
    g = torch.Generator().manual_seed(4)
    for ct in _outside_cuts():
        near = torch.rand(1500, 3, generator=g, dtype=torch.float64) * N
        e, _ = TR._locate_closed(ct, near)
        far = torch.rand(1500, 3, generator=g, dtype=torch.float64) * (N + 12) - 6
        lat = torch.randint(-3, N + 4, (300, 3), generator=g).to(torch.float64)  # ties
        q = torch.cat([near[e < 0], far, lat])
        assert torch.equal(TR.nearest_leaves(ct, q), _brute_nearest(ct, q))


def test_point_sampler_unchanged_by_the_local_search():
    """PointSampler's outside points: same rows as the full search it replaced."""
    from core import transfer as TR

    cut = _outside_cuts()[1]
    g = torch.Generator().manual_seed(9)
    pts = torch.rand(800, 3, generator=g, dtype=torch.float64) * 1.2 - 0.6
    s = TR.PointSampler.build(cut, pts)
    assert s.n_outside > 100
    u = cut.frame.to_lattice(pts)
    elem, ref = TR._locate_closed(cut, u)
    miss = torch.nonzero(elem < 0).squeeze(1)
    elem[miss] = _brute_nearest(cut, u[miss])
    e = elem[miss]
    sc = cut.elem_scale[e].to(torch.float64).unsqueeze(1)
    ref[miss] = ((u[miss] - cut.elem_anchor[e].to(torch.float64)) / sc).clamp(0.0, 1.0)
    r, c, w = TR._trilinear_triplets(cut, torch.arange(u.shape[0]), elem, ref)
    r, c, w = TR._fold_slaves(r, c, w, TR._slave_table(cut))
    indptr, c, w = TR._coalesce(r, c, w, u.shape[0], cut.n_nodes)
    assert torch.equal(s.indptr, indptr) and torch.equal(s.cols, c) and torch.equal(s.w, w)
