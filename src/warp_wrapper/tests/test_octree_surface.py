"""Stages C4a and C4b: the filled lattice, its marching-cubes surface (dense
reference and sparse extraction) and the hole check.

The selector surface of ``NitscheNeoHookean`` and the selectors' SDF grid come
from one filled lattice (``core/octree_surface.py``).  Before C4a, lattice
points that were not mesh nodes kept the "outside" value, which made false
inner shells inside coarse interior leaves.  These tests check:

* ``wp.MarchingCubes`` is closed on any field (ambiguous faces, exact zeros);
* the dense fill equals the point rule ``fill_lattice_values`` (C1a ``locate``);
* no inner shells on adaptive octrees (sphere, torus, bunny at depths 6-8):
  one component, no boundary edges, Euler characteristic of the true genus;
* the outside pad closes parts clipped by the box, and trimmed parts;
* exact zeros on grid planes (analytic beam) give a closed surface;
* on a uniform, all-finest mesh the surface is today's surface;
* C4b: the sparse extraction equals ``wp.MarchingCubes`` on the dense filled
  lattice bit for bit (vertices, their order, triangles, coarse-crossing
  report), on the geometries above, clipped and trimmed, and on random
  unbalanced octrees with holes; the dense lattice is built only when read.

CPU only, except the ``NitscheNeoHookean`` check at the end (CUDA).  Depth 8
is marked ``slow`` (``-m slow`` or ``MF_RUN_SLOW=1``).  The sparse path runs
Warp kernels, on the CPU here and on CUDA in the CUDA tests.

    conda activate mechfoundry-warp117
    cd src/warp_wrapper
    CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_octree_surface.py -q
"""

import functools
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent  # src/warp_wrapper
for p in (ROOT_DIR, ROOT_DIR / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core import octree_surface as S  # noqa: E402
from core.octree_cut import LatticeFrame, OctreeCut, leaves_from_dense, leaves_to_mesh  # noqa: E402
from core.octree_hierarchy import hierarchical_extraction  # noqa: E402

import test_octree_cut_legacy_parity as C1A  # noqa: E402  (geometry and extractor helpers)


@pytest.fixture(autouse=True)
def _skip_slow_unless_selected(request):
    if (
        request.node.get_closest_marker("slow") is not None
        and not request.config.option.markexpr
        and not os.environ.get("MF_RUN_SLOW")
    ):
        pytest.skip("slow: run with -m slow or MF_RUN_SLOW=1")


def _slow(*args):
    return pytest.param(*args, marks=pytest.mark.slow)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def _analytic(kind):
    def torus(p):
        q = torch.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2) - 0.5
        return torch.sqrt(q ** 2 + p[:, 2] ** 2) - 0.2

    def beam(p):  # box 1.75 x 0.4375 x 0.4375: faces on lattice planes from depth 6
        b = torch.tensor([0.875, 0.21875, 0.21875], dtype=p.dtype)
        d = p.abs() - b
        return d.clamp(min=0).norm(dim=1) + d.max(dim=1).values.clamp(max=0)

    def sphere(p):
        return p.norm(dim=1) - 0.5

    return {"torus": torus, "beam": beam, "sphere": sphere}[kind]


@functools.lru_cache(maxsize=None)
def _analytic_cut(kind, depth):
    f = _analytic(kind)

    def gf(x):
        return f(x.squeeze(0).float()).half()[None, :, None]

    _, ts = C1A._modules()
    grid, anchors = hierarchical_extraction(gf, (-1, -1, -1, 1, 1, 1), 4, depth, "cpu")
    codes, levels = leaves_from_dense(anchors)
    return leaves_to_mesh(codes, levels, depth, LatticeFrame.centered_cube(2.0, depth), grid)


def _cut(name, depth):
    """sphere and bunny from today's trimesh extractor; torus and beam analytic
    (the trimesh torus has a flipped sign test, the trimesh beam has wrong
    signs on its medial axis)."""
    if name in ("torus", "beam"):
        return _analytic_cut(name, depth)
    return C1A._cut(name, depth)


def _mesh_arrays(d):
    nodes, el = d["nodes"], d["elements"]
    sdf = torch.as_tensor(d["sdf"]).float()
    npa = _infer_npa(nodes)
    lo = nodes.min(0).values
    span = nodes.max(0).values - lo
    return nodes, el, sdf, npa, lo, span


def _infer_npa(nodes):
    """``OctreeField._infer_full_grid_size`` (copied: that class needs CUDA set-up)."""
    lo, hi = nodes.min(0).values, nodes.max(0).values
    out = []
    for ax in range(3):
        u = torch.unique(nodes[:, ax])
        out.append(2 if len(u) < 2 else int(torch.round((hi[ax] - lo[ax]) / (u[1:] - u[:-1]).min())) + 1)
    return tuple(out)


def _surface(d):
    nodes, el, sdf, npa, lo, span = _mesh_arrays(d)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the hole check warns on an open surface
        return S.filled_lattice_surface(nodes, sdf, el, npa, lo, span)


def _legacy_surface(d):
    """Today's fill (before C4a): nodes scattered, everything else "outside"."""
    nodes, el, sdf, npa, lo, span = _mesh_arrays(d)
    h = span / (torch.tensor(npa, dtype=torch.float32) - 1)
    idx = S.lattice_indices(nodes, lo, h, npa)
    flat = idx[:, 0] * (npa[1] * npa[2]) + idx[:, 1] * npa[2] + idx[:, 2]
    g = torch.full((npa[0] * npa[1] * npa[2],), float(span.max()))  # today's "outside"
    g.scatter_reduce_(0, flat, sdf, reduce="amin", include_self=True)
    g = g.reshape(*npa)
    v, f, _ = _dense_mc(g, lo.double(), h.double())
    return g, v, f


def _dense_mc(values, origin, spacing):
    """Reference: ``wp.MarchingCubes`` at threshold 0 on a dense lattice (the
    pre-C4b ``marching_cubes_lattice``), in ``origin + index * spacing``."""
    import warp as wp

    grid = values.detach().to(torch.float32).contiguous()
    verts_wp, tris_wp = wp.MarchingCubes.extract_surface_marching_cubes(
        wp.from_torch(grid, dtype=wp.float32), threshold=0.0
    )
    vi = wp.to_torch(verts_wp).clone()
    f = wp.to_torch(tris_wp).clone().view(-1, 3).to(torch.int32)
    o = origin.to(device=grid.device, dtype=torch.float64)
    h = spacing.to(device=grid.device, dtype=torch.float64)
    return (o + vi.double() * h).float(), f, vi


def span_cell(d):
    nodes = d["nodes"]
    npa = _infer_npa(nodes)
    return float(((nodes.max(0).values - nodes.min(0).values) / (torch.tensor(npa) - 1)).max())


def _compact(d, keep_elem):
    return C1A._compact(d, keep_elem)[0]


# ---------------------------------------------------------------------------
# Marching-cubes table (condition 1 and 2 of the plan)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(6))
def test_marching_cubes_closed_on_random_fields(seed):
    """Every ambiguous face and every exact zero, closed by the pad."""
    g = torch.Generator().manual_seed(seed)
    n = 14
    if seed % 2 == 0:  # three values: many exact zeros and ambiguous faces
        core = torch.randint(-1, 2, (n, n, n), generator=g).float()
    else:
        core = torch.randn((n, n, n), generator=g)
    vals = torch.ones((n + 2, n + 2, n + 2))
    vals[1:-1, 1:-1, 1:-1] = core
    v, f, _ = _dense_mc(vals, torch.zeros(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64))
    t = S.surface_topology(f, v)
    assert t.boundary_edges == 0 and t.nonmanifold_edges == 0, t.summary()
    assert t.misoriented_edges == 0, t.summary()


def test_hole_check_counts():
    tet = torch.tensor([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]], dtype=torch.int32)
    assert S.surface_boundary_edges(tet) == 0
    assert S.surface_components(tet) == 1
    assert S.surface_boundary_edges(tet[:3]) == 3
    two = torch.cat([tet, tet + 4])
    t = S.surface_topology(two)
    assert (t.components, t.boundary_edges, t.euler_characteristic) == (2, 0, 4)


# ---------------------------------------------------------------------------
# Fill rule
# ---------------------------------------------------------------------------
def test_dense_fill_equals_point_rule():
    """The dense fill and ``fill_lattice_values`` (``locate``, finest leaf
    wins on shared faces) agree bit for bit at every lattice point."""
    cut = _cut("sphere", 6)
    d = cut.to_octree_dict()
    nodes, el, sdf, npa, lo, span = _mesh_arrays(d)
    lat, *_ = S.filled_lattice_surface(nodes, sdf, el, npa, lo, span)
    shift = cut.node_ijk[0] - lat.node_idx[0]  # bbox lattice -> cut frame
    p = lat.pad
    ijk = torch.stack(torch.meshgrid(*[torch.arange(-p, n + p) for n in npa], indexing="ij"), -1).reshape(-1, 3)
    cut.node_sdf = sdf
    got = S.fill_lattice_values(cut, ijk + shift, lat.outside)
    assert torch.equal(got, lat.values.reshape(-1))


def test_fill_reproduces_affine_field():
    """Trilinear interpolation is exact for an affine SDF inside coarse leaves."""
    cut = _cut("sphere", 6)
    d = cut.to_octree_dict()
    nodes, el, _, npa, lo, span = _mesh_arrays(d)
    a = torch.tensor([0.3, -0.2, 0.1])
    sdf = (nodes.double() @ a.double() + 0.05).float()
    h = span / (torch.tensor(npa, dtype=torch.float32) - 1)
    idx = S.lattice_indices(nodes, lo, h, npa)
    vals = S.fill_dense_lattice(idx, sdf, el, npa, 10.0, pad=1)
    grid = torch.stack(torch.meshgrid(*[torch.arange(n) for n in npa], indexing="ij"), -1)
    ref = ((lo.double() + grid.double() * h.double()) @ a.double() + 0.05).float()
    assert torch.allclose(vals[1:-1, 1:-1, 1:-1], ref, atol=2e-6)
    assert bool((vals[0] == 10.0).all() and (vals[:, :, -1] == 10.0).all())  # the pad


def test_point_rule_finest_leaf_wins():
    """A coarse leaf next to fine leaves: the shared face takes the fine values."""
    # Depth 3: level-1 octant 0 is split into level-2 cells, and level-2 cell
    # 0 into level-3 cells (2:1 balanced).
    codes = torch.tensor(list(range(8)) + list(range(1, 8)) + list(range(1, 8)))
    levels = torch.tensor([3] * 8 + [2] * 7 + [1] * 7)
    cut = leaves_to_mesh(codes, levels, 3, LatticeFrame.centered_cube(2.0, 3))
    ijk = cut.node_ijk.double()
    cut.node_sdf = (ijk[:, 0] ** 2 - 3.0 * ijk[:, 1] + ijk[:, 2]).float()  # not affine
    pts = torch.stack(torch.meshgrid(*[torch.arange(0, 9)] * 3, indexing="ij"), -1).reshape(-1, 3)
    got = S.fill_lattice_values(cut, pts, 100.0)
    dense = S.fill_dense_lattice(cut.node_ijk, cut.node_sdf, cut.elements, (9, 9, 9), 100.0, pad=0)
    assert torch.equal(got, dense.reshape(-1))
    # (2, 2, 1) lies on the face between level-3 leaves and a level-2 leaf; it
    # is not a node, so it takes the level-3 (finest) leaf's value
    assert float(got[(2 * 9 + 2) * 9 + 1]) == float(dense[2, 2, 1])


# ---------------------------------------------------------------------------
# No inner shells, watertight
# ---------------------------------------------------------------------------
SHELL_CASES = [(g, dp) for g in ("sphere", "torus", "bunny") for dp in (6, 7)] + [
    _slow(g, 8) for g in ("sphere", "torus", "bunny")
]
GENUS = {"sphere": 0, "torus": 1, "bunny": 0, "beam": 0}


def _components(v, f):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    ff = f.long().numpy()
    n = v.shape[0]
    adj = coo_matrix((np.ones(ff.size), (ff.ravel(), ff[:, [1, 2, 0]].ravel())), shape=(n, n))
    _, lab = connected_components(adj, directed=False)
    return [torch.from_numpy(np.nonzero(lab == c)[0]) for c in np.unique(lab[np.unique(ff)])]


def _unexplained_components(v, f, nodes, sdf, cell, first_only=False):
    """Components whose box (grown by a cell) holds no node of one sign.

    A component that node values bound has nodes of both signs around it.  A
    false inner shell of today's fill is bounded by fill values only: inside a
    coarse interior leaf, around non-node points, with no outside node near.
    """
    bad = []
    for comp in sorted(_components(v, f), key=len):  # small (inner) ones first
        lo = v[comp].min(0).values - cell
        hi = v[comp].max(0).values + cell
        near = ((nodes >= lo) & (nodes <= hi)).all(dim=1)
        s = sdf[near]
        if not (bool((s >= 0).any()) and bool((s < 0).any())):
            bad.append(comp)
            if first_only:
                break
    return bad


@pytest.mark.parametrize("name,depth", SHELL_CASES)
def test_no_inner_shells(name, depth):
    cut = _cut(name, depth)
    assert int(cut.elem_level.min()) < depth  # adaptive
    d = cut.to_octree_dict()
    nodes, _, sdf, _, _, _ = _mesh_arrays(d)
    cell = span_cell(d)
    _, v, f, _, topo = _surface(d)
    full = S.surface_topology(f, v)
    assert full.boundary_edges == 0 and full.nonmanifold_edges == 0, full.summary()
    assert full.misoriented_edges == 0, full.summary()
    assert not _unexplained_components(v, f, nodes, sdf, cell), full.summary()
    # (The bunny at depth 8 had a second, one-cell component while the
    # extractor queried in float16: one node stored +0.0146 where the SDF is
    # -0.0145.  Float32 queries (C1d) store it as -0.0145.)
    assert full.components == 1, full.summary()
    assert full.euler_characteristic == 2 - 2 * GENUS[name], full.summary()
    # The bug this replaces: today's fill makes inner shells here that no
    # node value bounds.
    _, vo, fo = _legacy_surface(d)
    assert S.surface_components(fo) > 1
    assert _unexplained_components(vo, fo, nodes, sdf, cell, first_only=True)


def test_surface_matches_true_surface():
    """Vertices lie on the true sphere to within the extractor's accuracy."""
    cut = _analytic_cut("sphere", 6)
    _, v, f, _, _ = _surface(cut.to_octree_dict())
    r = v.double().norm(dim=1)
    h = 2.0 / 64
    assert float((r - 0.5).abs().max()) < 0.05 * h


# ---------------------------------------------------------------------------
# The pad: clipped and trimmed parts
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["sphere", "torus", "bunny"])
def test_pad_closes_clipped_part(name):
    """A part cut by the clip box is closed on the box face (open before)."""
    cut = _cut(name, 6)
    d = cut.to_octree_dict()
    corner_x = d["nodes"][d["elements"].long()][..., 0]
    dc = _compact(d, (corner_x <= 0.0).all(dim=1))  # clip at the plane x = 0
    _, v, f, _, _ = _surface(dc)
    t = S.surface_topology(f, v)
    assert t.boundary_edges == 0 and t.nonmanifold_edges == 0, t.summary()
    want = {"sphere": 1, "torus": 1, "bunny": None}[name]  # half sphere, half ring
    if want is not None:
        assert t.components == want, t.summary()
    # the cap lies on the clip plane (within 1e-3 cell)
    assert float(v[:, 0].max()) == pytest.approx(0.0, abs=1e-3 * span_cell(dc))
    _, vo, fo = _legacy_surface(dc)
    assert S.surface_boundary_edges(fo) > 0  # today's surface is open there


def test_pad_closes_domain_boundary():
    """A body that fills the mesh to its boundary (no exterior band) is closed."""
    cut = _analytic_cut("sphere", 6)
    d = cut.to_octree_dict()
    c = d["nodes"][d["elements"].long()]
    inner = (c.abs() <= 0.25).all(dim=2).all(dim=1)  # a cube inside the sphere
    dc = _compact(d, inner)
    _, v, f, _, _ = _surface(dc)
    t = S.surface_topology(f, v)
    assert t.watertight and t.components == 1 and t.euler_characteristic == 2, t.summary()


def test_trimmed_part_is_closed():
    """Elements trimmed as ``_trim_exterior_elements`` does leave holes in the
    cut; their lattice points are "outside" and the surface stays closed."""
    cut = _analytic_cut("torus", 6)
    d = cut.to_octree_dict()
    s = d["sdf"].float()[d["elements"].long()]
    eps = 0.5 * 2.0 / 64
    phi = 0.5 * (1 - torch.tanh(s / eps))
    dc = _compact(d, phi.max(dim=1).values >= 1e-3)
    assert dc["elements"].shape[0] < d["elements"].shape[0]
    _, v, f, _, _ = _surface(dc)
    t = S.surface_topology(f, v)
    assert t.watertight and t.components == 1 and t.euler_characteristic == 0, t.summary()


# ---------------------------------------------------------------------------
# Exact zeros on grid planes (the beam)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("depth", [6, 7])
def test_exact_zeros_beam(depth):
    cut = _analytic_cut("beam", depth)
    d = cut.to_octree_dict()
    sdf = d["sdf"].float()
    assert int((sdf == 0).sum()) > 1000  # faces on lattice planes
    _, v, f, _, _ = _surface(d)
    t = S.surface_topology(f, v)
    assert t.watertight and t.components == 1 and t.euler_characteristic == 2, t.summary()
    # Zero counts as outside: the surface lies on the planes, not a cell beyond.
    assert float(v[:, 1].abs().max()) == pytest.approx(0.21875, abs=1e-6)
    assert float(v[:, 0].abs().max()) == pytest.approx(0.875, abs=1e-6)
    # Area, degenerate triangles included (kept, area 0): the box less the
    # one-cell chamfer that marching cubes cuts along each of its 12 edges.
    fi = f.long()
    vv = v.double()
    area = 0.5 * torch.linalg.cross(vv[fi[:, 1]] - vv[fi[:, 0]], vv[fi[:, 2]] - vv[fi[:, 0]]).norm(dim=1).sum()
    a, b, h = 1.75, 0.4375, 2.0 / 2 ** depth
    chamfered = 2 * b * b + 4 * a * b - (2 - 2 ** 0.5) * h * (4 * a + 8 * b)
    assert float(area) == pytest.approx(chamfered, rel=2e-3)


# ---------------------------------------------------------------------------
# Today's output on uniform, all-finest regions
# ---------------------------------------------------------------------------
def test_uniform_mesh_matches_today():
    from test_octree_mesh import make_uniform_hex_mesh

    n = 24
    nodes, el = make_uniform_hex_mesh(n, n, n, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    nodes = torch.tensor(nodes, dtype=torch.float32)
    el = torch.tensor(el, dtype=torch.long)
    sdf = (nodes.norm(dim=1) - 0.6).float()
    d = {"nodes": nodes, "elements": el, "sdf": sdf}
    lat, v, f, _, _ = _surface(d)
    g, vo, fo = _legacy_surface(d)
    assert torch.equal(f, fo)  # same triangles, same vertex order
    assert float((v - vo).abs().max()) < 1e-6
    assert torch.equal(lat.values[1:-1, 1:-1, 1:-1], g)  # the selector grid, unpadded


# ---------------------------------------------------------------------------
# Coarse crossings (thin-feature report)
# ---------------------------------------------------------------------------
def test_coarse_crossing_report_and_lost_features():
    """A thin plate inside one coarse leaf's band is lost by the filled lattice
    and reported by ``lost_crossings``; a thick one is not."""
    cut = _analytic_cut("sphere", 6)
    d = cut.to_octree_dict()
    nodes, el, sdf, npa, lo, span = _mesh_arrays(d)
    lat, *_ = S.filled_lattice_surface(nodes, sdf, el, npa, lo, span)
    grid = torch.stack(torch.meshgrid(*[torch.arange(-1, n + 1) for n in npa], indexing="ij"), -1)
    pos = lo.double() + grid.double() * (span.double() / (torch.tensor(npa) - 1))
    ref = pos.norm(dim=-1) - 0.5
    # add a thin void (plate of positive SDF) deep inside, where leaves are coarse
    plate = (pos[..., 2] - 0.0).abs() < 0.5 * 2.0 / 64
    ref = torch.where(plate & (pos.norm(dim=-1) < 0.3), torch.full_like(ref, 0.01), ref).float()
    rep = S.lost_crossings(lat.node_idx, el, lat.values, ref, pad=lat.pad)
    assert rep["lost"] > 0 and rep["lost"] <= rep["reference_crossing"]
    ref_true = (pos.norm(dim=-1) - 0.5).float()
    assert S.lost_crossings(lat.node_idx, el, lat.values, ref_true, pad=lat.pad)["lost"] == 0
    cc = S.coarse_crossings(lat.node_idx, sdf, el, lat.values, pad=lat.pad)
    assert cc["crossing"] == cc["hanging_only"] + cc["mixed_corners"]


# ---------------------------------------------------------------------------
# C4b: sparse extraction equals dense marching cubes on the filled lattice
# ---------------------------------------------------------------------------
def _variant(d, variant, depth):
    if variant == "clipped":  # the pad closes the cut face: shell search
        corner_x = d["nodes"][d["elements"].long()][..., 0]
        return _compact(d, (corner_x <= 0.0).all(dim=1))
    if variant == "trimmed":
        s = d["sdf"].float()[d["elements"].long()]
        eps = 0.5 * 2.0 / 2 ** depth
        return _compact(d, (0.5 * (1 - torch.tanh(s / eps))).max(dim=1).values >= 1e-3)
    return d


def _assert_sparse_equals_dense(idx, sdf, el, npa, outside):
    """Bit for bit: vertex coordinates and order, triangles, the
    coarse-crossing report, the probe's value; and closed."""
    dense = S.fill_dense_lattice(idx, sdf, el, npa, outside, pad=1)
    _, fd, vd = _dense_mc(dense, torch.zeros(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64))
    sp = S.sparse_lattice_surface(idx, sdf, el, npa, outside, pad=1)
    assert sp.padded_shape == tuple(dense.shape)
    assert torch.equal(sp.verts_idx, vd), "vertices differ"
    assert torch.equal(sp.faces, fd), "triangles differ"
    assert sp.coarse_crossings == S.coarse_crossings(idx, sdf, el, dense, pad=1)
    assert float(dense[tuple(sp.probe_idx.tolist())]) == float(dense.min())
    t = S.surface_topology(sp.faces, sp.verts_idx)
    assert t.watertight and t.misoriented_edges == 0, t.summary()
    # the vertex's lattice edge: lower point * 3 + axis, ascending (dense order)
    assert bool((sp.edge_key[1:] > sp.edge_key[:-1]).all())
    lower = torch.div(sp.edge_key, 3, rounding_mode="floor")
    d1, d2 = sp.padded_shape[1], sp.padded_shape[2]
    ijk = torch.stack((lower // (d1 * d2), (lower // d2) % d1, lower % d2), dim=1).to(sp.verts_idx)
    axis = sp.edge_key % 3
    off = sp.verts_idx - ijk  # along the edge in [0, 1], else 0 (float32 lerp rounding)
    along = torch.nn.functional.one_hot(axis, 3).bool()
    tol = 4 * torch.finfo(torch.float32).eps * max(sp.padded_shape)
    assert bool((off[along].sub(0.5).abs() <= 0.5 + tol).all())
    assert bool((off[~along].abs() <= tol).all())
    return sp


def _arrays(d, device="cpu"):
    nodes, el, sdf, npa, lo, span = _mesh_arrays(d)
    nodes, el, sdf, lo, span = (t.to(device) for t in (nodes, el, sdf, lo, span))
    h = span / (torch.tensor(npa, dtype=torch.float32, device=device) - 1)
    idx = S.lattice_indices(nodes, lo, h, npa)
    return idx, sdf, el, npa, S.OUTSIDE_FACTOR * float(span.max())


SPARSE_CASES = [
    (g, dp, v) for g in ("sphere", "torus", "bunny", "beam") for dp in (6, 7) for v in ("full", "clipped", "trimmed")
] + [_slow(g, 8, v) for g in ("sphere", "bunny") for v in ("full", "trimmed")]


@pytest.mark.parametrize("name,depth,variant", SPARSE_CASES)
def test_sparse_equals_dense(name, depth, variant):
    d = _variant(_cut(name, depth).to_octree_dict(), variant, depth)
    sp = _assert_sparse_equals_dense(*_arrays(d))
    if variant == "clipped":
        assert sp.stats["shell_leaves"] > 0  # the pad's cells were searched
    else:
        assert sp.stats["shell_leaves"] == 0
    # surface cells only: far fewer than the lattice's cells
    assert sp.stats["candidate_cells"] < 0.2 * np.prod([n - 1 for n in sp.padded_shape])


def _random_octree(seed):
    """An unbalanced random octree, random node values (many exact zeros for
    some seeds) and a quarter of its leaves removed (holes with negative
    values on their boundary, which the shell search must find)."""
    from core.octree_cut import morton_encode

    g = torch.Generator().manual_seed(seed)
    depth = 4 + seed % 2
    cells, out = [(0, 0, 0, 0)], []
    while cells:
        lv, i, j, k = cells.pop()
        if lv < depth and (lv < 1 or torch.rand(1, generator=g).item() < 0.45):
            cells += [(lv + 1, 2 * i + (c & 1), 2 * j + ((c >> 1) & 1), 2 * k + (c >> 2)) for c in range(8)]
        else:
            out.append((lv, i, j, k))
    lv = torch.tensor([o[0] for o in out])
    ijk = torch.tensor([o[1:] for o in out])
    cut = leaves_to_mesh(morton_encode(ijk, lv), lv, depth, LatticeFrame.centered_cube(2.0, depth))
    V = cut.n_nodes
    sdf = torch.randint(-1, 2, (V,), generator=g).float() if seed % 3 == 0 else torch.randn(V, generator=g)
    keep = torch.rand(cut.n_elems, generator=g) > (0.25 if seed % 4 else 0.0)
    el = cut.elements[keep]
    used, inv = torch.unique(el.reshape(-1), return_inverse=True)
    idx = cut.node_ijk[used]
    idx = idx - idx.min(0).values
    npa = tuple(int(v) + 1 for v in idx.max(0).values)
    return idx, sdf[used], inv.reshape(-1, 8), npa


@pytest.mark.parametrize("seed", range(12))
def test_sparse_equals_dense_random_octrees(seed):
    idx, sdf, el, npa = _random_octree(seed)
    _assert_sparse_equals_dense(idx, sdf, el, npa, 7.0)


def test_sparse_rejects_non_octree():
    from test_octree_mesh import make_uniform_hex_mesh

    nodes, el = make_uniform_hex_mesh(3, 3, 3, (0.0, 0.0, 0.0), (3.0, 3.0, 3.0))
    idx = torch.tensor(nodes).round().long()
    el = torch.tensor(el, dtype=torch.long)
    sdf = idx.double().norm(dim=1).float() - 2.0
    S.sparse_lattice_surface(idx, sdf, el, (4, 4, 4), 10.0)  # unit cells: an octree
    with pytest.raises(ValueError):  # a 3x3x3 block is not an octree leaf
        S.sparse_lattice_surface(idx, sdf, torch.tensor([[0, 3, 15, 12, 48, 51, 63, 60]]), (4, 4, 4), 10.0)


def test_filled_lattice_is_built_only_when_read():
    d = _cut("bunny", 6).to_octree_dict()
    nodes, el, sdf, npa, lo, span = _mesh_arrays(d)
    lat, *_ = S.filled_lattice_surface(nodes, sdf, el, npa, lo, span)
    assert not lat.built and lat.shape == tuple(n + 2 for n in npa)
    want = S.fill_dense_lattice(lat.node_idx, sdf, el, npa, lat.outside, pad=1)
    sdf.fill_(1.0)  # later changes to the node values do not reach the lattice
    assert torch.equal(lat.values, want) and lat.built


def test_extract_finest_surface_of_a_cut():
    """The cut's kept leaves in the cube lattice: the same triangles as the
    bounding-box lattice surface, vertices within float32 rounding."""
    cut = _analytic_cut("torus", 6)
    d = cut.to_octree_dict()
    s = d["sdf"].float()[d["elements"].long()]
    keep = (0.5 * (1 - torch.tanh(s / (1.0 / 64)))).max(dim=1).values >= 1e-3
    cut.node_sdf = d["sdf"].float()
    cut.keep_elem = keep
    surf = S.extract_finest_surface(cut)
    t = surf.topology
    assert t.watertight and t.components == 1 and t.euler_characteristic == 0, t.summary()
    _, v, f, _, _ = _surface(_compact(d, keep))
    assert torch.equal(surf.faces, f)
    assert float((surf.verts - v.double()).abs().max()) < 1e-5 * 2.0 / 64 * 64
    assert bool((surf.vert_edge_key[1:] > surf.vert_edge_key[:-1]).all())
    # lattice coordinates: the marching-cubes float32 values, verts is built
    # from them, and each vertex lies on the lattice edge its key names
    # (lower end + t along the axis; the other two to float32 rounding)
    lat = surf.verts_lattice
    assert lat.dtype == torch.float64 and lat.shape == surf.verts.shape
    assert torch.equal(lat.float().double(), lat)
    org = torch.tensor(cut.frame.origin, dtype=torch.float64)
    sp = torch.tensor(cut.frame.spacing, dtype=torch.float64)
    assert torch.equal(surf.verts, org + lat * sp)
    n = (1 << cut.depth) + 3
    point, axis = surf.vert_edge_key // 3, surf.vert_edge_key % 3
    lower = torch.stack([point // (n * n), (point // n) % n, point % n], dim=1) - 1
    t = lat - lower.double()
    along = t.gather(1, axis.view(-1, 1)).squeeze(1)
    t.scatter_(1, axis.view(-1, 1), 0.0)
    assert float(t.abs().max()) < 1e-6 * n
    assert bool(((along >= 0) & (along <= 1)).all())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("variant", ["full", "clipped", "trimmed"])
def test_sparse_equals_dense_cuda(variant):
    d = _variant(_cut("bunny", 7).to_octree_dict(), variant, 7)
    _assert_sparse_equals_dense(*_arrays(d, "cuda"))
    idx, sdf, el, npa = _random_octree(5)
    _assert_sparse_equals_dense(idx.cuda(), sdf.cuda(), el.cuda(), npa, 7.0)


# ---------------------------------------------------------------------------
# NitscheNeoHookean call site (CUDA)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_nitsche_selector_surface_is_closed(tmp_path):
    from core.bc_surface_selectors import LowestSelector
    from core.nitsche_field import NitscheNeoHookean

    cut = _cut("sphere", 6)
    d = cut.to_octree_dict()
    octree = {k: d[k].cuda() for k in ("nodes", "elements")}
    octree["sdf"] = d["sdf"].float().cuda()
    for k in ("edge_hanging", "face_hanging"):
        if k in d:
            octree[k] = d[k].cuda()
    sel = LowestSelector("z", fraction=0.05)
    s = NitscheNeoHookean(
        "configs.config_nitsche_example",
        override_params={
            "output_root": str(tmp_path),
            "octree_mesh": octree,
            "phase_field_epsilon": 0.5 * 2.0 / 64,
            "trim_exterior": True,
            "dirichlet_bcs_dict": {sel: 0.0},
            "neumann_bcs_dict": {lambda x, y, z: z > 0.45: (0.0, 0.0, -0.01)},
            "async_io": False,
            "output_per_step": 0,
        },
    )
    verts, faces = s._get_or_build_mc_surface_physical()
    t = S.surface_topology(faces, verts)
    assert t.watertight and t.components == 1, t.summary()
    grid = s._surface_selector_sdf_grid()
    assert not grid.built  # a lowest-z selector does not read the SDF grid
    npa = s._prev_octree_npa
    assert tuple(grid.values.shape) == tuple(n + 2 for n in npa)
    assert sel.is_resolved and int(sel._selected_face_mask.sum()) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_shape_diameter_selector_on_one_segment_surface():
    """The closed torus surface can segment into one segment covering it all;
    the default max_segment_area_fraction=1 must keep it eligible."""
    from core.bc_surface_segmentation import SignedDistanceGrid
    from core.bc_surface_selectors import HighestSelector, ShapeDiameterSegmentSelector

    cut = _analytic_cut("torus", 6)
    d = cut.to_octree_dict()
    s = d["sdf"].float()[d["elements"].long()]
    eps = 0.5 * 2.0 / 64
    d = _compact(d, (0.5 * (1 - torch.tanh(s / eps))).max(dim=1).values >= 1e-3)
    nodes, el, sdf, npa, lo, span = (t.cuda() if torch.is_tensor(t) else t for t in _mesh_arrays(d))
    lat, v, f, _, _ = S.filled_lattice_surface(nodes, sdf, el, npa, lo, span)
    grid = SignedDistanceGrid(lat.values, lat.origin, lat.spacing)
    sel = ShapeDiameterSegmentSelector(HighestSelector("z", 0.02))
    sel.resolve(v, f, eps_expansion=0.75 * 2.0 / 64, sdf_grid=grid)
    assert int(sel._selected_face_mask.sum()) > 0
