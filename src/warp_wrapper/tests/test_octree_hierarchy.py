"""Stage C1b: HierarchicalOctree built from today's dense extractor output.

* Round trip: ``from_legacy`` followed by ``to_dense`` reproduces
  ``(grid_sdf, existing_anchors)`` bit for bit (dtypes included) on six
  geometries at depths 5-8 (Probe A's set; depth 8 is marked ``slow``).
* Every cell corner is a node the SDF source queried (Probe A's check 3), so
  every node is flagged EXACT; a missing query is flagged STALE.
* Structure: sorted codes, parent/child links, complete sibling groups,
  leaves equal to the level array, and the hierarchy leaves mesh to today's
  mesh with SDF read by key.
* Lookups (``sdf_at_keys``, ``locate_deepest``, ``sample``), classes,
  ``eta`` and ``ensure_level`` with its three policies.

CPU only.

    conda activate mechfoundry-warp117
    cd src/warp_wrapper
    CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_octree_hierarchy.py -q
    CUDA_VISIBLE_DEVICES="" MF_RUN_SLOW=1 python -m pytest tests/test_octree_hierarchy.py -q
"""

import functools
import math
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent  # src/warp_wrapper
TESTS_DIR = Path(__file__).resolve().parent
for p in (ROOT_DIR, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core.octree_cut import check_cut_invariants, clamp_cut, leaves_from_dense, leaves_to_mesh  # noqa: E402
from core.octree_hierarchy import (  # noqa: E402
    BAND,
    CROSS,
    EXACT,
    IN,
    INTERP,
    OUT,
    STALE,
    SUBSIGN,
    TRUNC,
    HierarchicalOctree,
    MissingCellsError,
)
from core.octree_keys import LatticeFrame, key_to_ijk, morton_decode, node_key  # noqa: E402

import test_octree_cut_legacy_parity as C1A  # noqa: E402  (geometries and extractor inputs)

GEOMETRIES = C1A.GEOMETRIES
INIT_DEPTH = C1A.INIT_DEPTH


def _slow(*args):
    return pytest.param(*args, marks=pytest.mark.slow)


@pytest.fixture(autouse=True)
def _skip_slow_unless_selected(request):
    if (
        request.node.get_closest_marker("slow") is not None
        and not request.config.option.markexpr
        and not os.environ.get("MF_RUN_SLOW")
    ):
        pytest.skip("slow: run with -m slow or MF_RUN_SLOW=1")


def _hier(name, depth, with_extraction=True, **kw):
    grid_sdf, anchors, L = C1A._octree_input(name, depth)
    h = L / 2
    ex = {"bounds": (-h, -h, -h, h, h, h), "sdf_truncation": 0.01} if with_extraction else None
    return HierarchicalOctree.from_legacy(
        grid_sdf, anchors, LatticeFrame.centered_cube(L, depth), extraction=ex, base_level=INIT_DEPTH, **kw
    )


# ---------------------------------------------------------------------------
# Round trip
# ---------------------------------------------------------------------------
ROUND_TRIP = [(g, d) for g in GEOMETRIES for d in (5, 6, 7)] + [_slow(g, 8) for g in GEOMETRIES]


@pytest.mark.parametrize("name,depth", ROUND_TRIP)
def test_round_trip_bit_identical(name, depth):
    grid_sdf, anchors, L = C1A._octree_input(name, depth)
    hier = _hier(name, depth)
    g2, a2 = hier.to_dense()
    for lab, got, want in (("grid_sdf", g2, grid_sdf), ("existing_anchors", a2, anchors)):
        assert got.dtype == want.dtype, lab
        assert got.shape == want.shape, lab
        assert torch.equal(got, want), f"{lab} differs"

    # without the extraction parameters: leaves exact, values exact at every
    # cell corner (the other lattice points hold the extractor's fill)
    plain = _hier(name, depth, with_extraction=False)
    g3, a3 = plain.to_dense()
    assert torch.equal(a3, anchors)
    flat = grid_sdf.reshape(-1)
    k = plain.nkey.keys
    assert torch.equal(g3.reshape(-1)[k], flat[k])
    s = 1 << (depth - INIT_DEPTH)
    assert torch.equal(g3[::s, ::s, ::s], grid_sdf[::s, ::s, ::s])


@pytest.mark.parametrize("name,depth", [(g, 6) for g in GEOMETRIES] + [("bunny", 7)])
def test_structure_and_leaf_mesh(name, depth):
    grid_sdf, anchors, L = C1A._octree_input(name, depth)
    hier = _hier(name, depth, with_extraction=False)
    D, B = depth, INIT_DEPTH
    for l in range(B + 1, D + 1):
        lev = hier.levels[l]
        assert lev.code.dtype == torch.int64 and lev.parent.dtype == torch.int32
        assert lev.child0.dtype == torch.int32 and lev.cls.dtype == torch.uint8 and lev.eta.dtype == torch.float32
        assert bool((lev.code[1:] > lev.code[:-1]).all())
        assert lev.n % 8 == 0
        par = hier.level(l - 1)
        assert torch.equal(par.code[lev.parent.long()], lev.code >> 3)
        # every child group points back to a split parent
        split = torch.nonzero(par.child0 >= 0).squeeze(1)
        assert torch.equal(par.child0[split].long(), torch.arange(0, lev.n, 8))
        assert torch.isnan(lev.eta[lev.is_leaf]).all()
        assert not torch.isnan(lev.eta[~lev.is_leaf]).any()
    # leaves equal the level array, and mesh to today's mesh with SDF by key
    codes, lv = hier.leaves()
    want_codes, want_lv = leaves_from_dense(anchors)
    order_a = torch.argsort(want_codes * 32 + want_lv)
    order_b = torch.argsort(codes * 32 + lv)
    assert torch.equal(codes[order_b], want_codes[order_a]) and torch.equal(lv[order_b], want_lv[order_a])
    frame = LatticeFrame.centered_cube(L, depth)
    ref = leaves_to_mesh(want_codes, want_lv, depth, frame, grid_sdf)
    got = leaves_to_mesh(codes, lv, depth, frame, lambda ijk: hier.sdf_at_keys(node_key(ijk, depth)))
    for a, b in (
        (got.node_keys, ref.node_keys),
        (got.elements, ref.elements),
        (got.edge_hanging, ref.edge_hanging),
        (got.face_hanging, ref.face_hanging),
        (got.node_sdf, ref.node_sdf),
    ):
        assert a.dtype == b.dtype and torch.equal(a, b)
    assert hier.n_leaves() == ref.n_elems
    # every truncated level is a valid balanced cut (Probe A check 2)
    for l in range(B, D):
        rep = check_cut_invariants(clamp_cut(ref, l))
        assert rep.ok, (l, rep.summary())


# ---------------------------------------------------------------------------
# Every corner was queried (Probe A check 3) and STALE reporting
# ---------------------------------------------------------------------------
def _recorded_extraction(name, depth):
    """Run today's extractor with a recording SDF source; return
    ``(grid_sdf, anchors, L, queried_keys)``."""
    utils, ts = C1A._modules()
    he = C1A._load_source_module(
        "_c1b_he", C1A.PROJECT_SRC / "triposg_wrapper" / "hierarchical_extraction.py"
    )
    mesh, half = C1A._mesh(name)
    base = ts.make_trimesh_geometric_func(mesh, device="cpu")
    seen = []

    def rec(x):
        seen.append(x.reshape(-1, 3).to(torch.float64).clone())
        return base(x)

    grid_sdf, anchors = he.hierarchical_extraction(
        rec, (-half, -half, -half, half, half, half), INIT_DEPTH, depth, "cpu"
    )
    N = 1 << depth
    u = (torch.cat(seen) + half) / (2 * half) * N
    ijk = torch.round(u).long()
    assert float((u - ijk).abs().max()) < 1e-5  # float32 query points (C1d)
    return grid_sdf, anchors, 2 * half, torch.unique(node_key(ijk, depth))


@pytest.mark.parametrize("name,depth", [("sphere", 6), ("bunny", 6), ("torus", 7)])
def test_every_corner_exact(name, depth):
    grid_sdf, anchors, L, q = _recorded_extraction(name, depth)
    frame = LatticeFrame.centered_cube(L, depth)
    hier = HierarchicalOctree.from_legacy(grid_sdf, anchors, frame, base_level=INIT_DEPTH, queried_keys=q)
    assert hier.stale_count == 0
    assert bool((hier.nflag == EXACT).all())
    # every corner of every cell at every level (base included) was queried
    for l in range(INIT_DEPTH, depth + 1):
        lev = hier.level(l)
        s = 1 << (depth - l)
        anchor = node_key(morton_decode(lev.code) * s, depth)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    k = anchor + s * node_key(torch.tensor([dx, dy, dz]), depth)
                    assert bool(torch.isin(k, q).all()), f"level {l}: an unqueried corner"
    # drop one queried node: it is reported STALE
    victim = hier.nkey.keys[len(hier.nkey) // 2]
    h2 = HierarchicalOctree.from_legacy(
        grid_sdf, anchors, frame, base_level=INIT_DEPTH, queried_keys=q[q != victim]
    )
    assert h2.stale_count == 1
    assert int(h2.node_flags_at_keys(victim.view(1))[0]) == STALE


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------
def test_sdf_at_keys_and_sample():
    name, depth = "bunny", 6
    grid_sdf, anchors, L = C1A._octree_input(name, depth)
    hier = _hier(name, depth, with_extraction=False)
    flat = grid_sdf.reshape(-1)
    # node table, base lattice and an absent key
    k = hier.nkey.keys[::7].contiguous()
    assert torch.equal(hier.sdf_at_keys(k), flat[k])
    s = 1 << (depth - INIT_DEPTH)
    bijk = torch.stack(torch.meshgrid(*(torch.arange(0, (1 << depth) + 1, s),) * 3, indexing="ij"), -1).reshape(-1, 3)
    bk = node_key(bijk, depth)
    v, found = hier.sdf_at_keys(bk, return_found=True)
    assert bool(found.all()) and torch.equal(v, flat[bk])
    # a lattice point inside a coarse base leaf is no node
    base = hier.level(INIT_DEPTH)
    leaf = base.code[base.is_leaf][0]
    a = morton_decode(leaf.view(1)) * s
    inner = node_key(a + 1, depth)
    v, found = hier.sdf_at_keys(inner, return_found=True)
    assert not bool(found[0]) and torch.isnan(v[0].float())

    # sample: at nodes it returns the node value; inside a leaf the trilinear
    # interpolant of that leaf's corners
    frame = hier.frame
    pos = frame.key_positions(k)
    assert torch.allclose(hier.sample(pos), flat[k].float(), atol=1e-6, rtol=0)
    assert torch.equal(hier.sample(key_to_ijk(k, depth).double(), coords="lattice"), flat[k].float())
    cut = leaves_to_mesh(*leaves_from_dense(anchors), depth, frame, grid_sdf)
    gen = torch.Generator().manual_seed(0)
    e = torch.randint(0, cut.n_elems, (500,), generator=gen)
    r = torch.rand(500, 3, generator=gen, dtype=torch.float64) * 0.98 + 0.01
    lat = cut.elem_anchor[e].double() + r * cut.elem_scale[e].double().unsqueeze(1)
    pts = frame.positions(lat)
    level, idx, ref = hier.locate_deepest(pts)
    assert torch.equal(level, cut.elem_level[e].long())
    assert torch.allclose(ref, r, atol=1e-9)
    corners = cut.node_sdf[cut.elements[e]].double()
    x, y, z = r[:, 0], r[:, 1], r[:, 2]
    w = torch.stack(
        [(1 - x) * (1 - y) * (1 - z), x * (1 - y) * (1 - z), x * y * (1 - z), (1 - x) * y * (1 - z),
         (1 - x) * (1 - y) * z, x * (1 - y) * z, x * y * z, (1 - x) * y * z], 1
    )
    assert torch.allclose(hier.sample(pts).double(), (w * corners).sum(1), atol=1e-6)
    outside = torch.tensor([[10.0, 0.0, 0.0]], dtype=torch.float64)
    assert int(hier.locate_deepest(outside)[0][0]) == -1
    assert torch.isnan(hier.sample(outside)[0])


# ---------------------------------------------------------------------------
# Analytic SDFs: classes and eta
# ---------------------------------------------------------------------------
def _he():
    return C1A._load_source_module(
        "_c1b_he2", C1A.PROJECT_SRC / "triposg_wrapper" / "hierarchical_extraction.py"
    )


@functools.lru_cache(maxsize=None)
def _analytic(kind, depth, init=3, trunc=0.05):
    """Extract an analytic SDF on [-1, 1]^3 with today's extractor (CPU)."""
    he = _he()

    def f(x):
        p = x.reshape(-1, 3).float()
        if kind == "plane":
            s = p @ torch.tensor([0.3, -0.5, 0.81]) - 0.11
        elif kind == "sphere":
            s = p.norm(dim=1) - 0.55
        elif kind == "slab":  # a wall thinner than the base cells
            s = (p[:, 0] - 0.05).abs() - 0.02
        else:
            raise ValueError(kind)
        return s.reshape(1, -1, 1).to(x.dtype if x.dtype.is_floating_point else torch.float32)

    grid, anchors = he.hierarchical_extraction(f, 1.0, init, depth, "cpu", sdf_truncation=trunc)
    return grid, anchors


def test_classes():
    depth = 6
    grid, anchors = _analytic("sphere", depth)
    hier = HierarchicalOctree.from_legacy(grid, anchors, None, base_level=3)
    D = depth
    for l in range(4, D + 1):
        lev = hier.levels[l]
        s = 1 << (D - l)
        a = morton_decode(lev.code) * s
        cv = torch.stack(
            [grid[a[:, 0] + dx * s, a[:, 1] + dy * s, a[:, 2] + dz * s] for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)], 1
        ).float()
        pos = (cv > 0).sum(1)
        assert torch.equal((lev.cls & CROSS) > 0, (pos > 0) & (pos < 8))
        assert torch.equal((lev.cls & IN) > 0, pos == 0)
        assert torch.equal((lev.cls & OUT) > 0, pos == 8)
        assert not bool(((lev.cls & BAND) > 0).any())  # no epsilon yet
    # BAND with an epsilon: crossing cells, and cells within reach of the band
    eps = 0.01
    hier.classify(eps)
    for l in range(4, D + 1):
        lev = hier.levels[l]
        cross = (lev.cls & CROSS) > 0
        band = (lev.cls & BAND) > 0
        assert bool(band[cross].all())
        h = 2.0 / (1 << l)
        c = (morton_decode(lev.code).double() + 0.5) * h - 1.0
        dist = (c.norm(dim=1) - 0.55).abs()
        # centre farther than the band plus a full diagonal: never BAND
        assert not bool(band[dist > 3.45 * eps + math.sqrt(3) * h + 1e-3].any())
    # TRUNC with a clamp
    hier.classify(eps, sdf_clamp=0.2)
    lev = hier.levels[4]
    s = 1 << (D - 4)
    a = morton_decode(lev.code) * s
    cv = torch.stack([grid[a[:, 0] + dx * s, a[:, 1] + dy * s, a[:, 2] + dz * s] for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)], 1).float()
    assert torch.equal((lev.cls & TRUNC) > 0, (cv.abs() >= 0.999 * 0.2).any(1))


def test_subsign_thin_wall():
    """A wall thinner than a coarse cell: the coarse cell's corners agree in
    sign, its descendants cross, so it is SUBSIGN."""
    depth = 6
    grid, anchors = _analytic("slab", depth, init=2, trunc=0.08)
    hier = HierarchicalOctree.from_legacy(grid, anchors, None, base_level=2)
    found = 0
    for l in range(3, depth):
        lev = hier.levels[l]
        sub = (lev.cls & SUBSIGN) > 0
        cross = (lev.cls & CROSS) > 0
        assert not bool((sub & cross).any())
        assert not bool((sub & lev.is_leaf).any())
        found += int(sub.sum())
    assert found > 0
    # base level (implicit) gets SUBSIGN too
    base = hier.level(2)
    assert bool(((base.cls & SUBSIGN) > 0).any())


def test_eta():
    # an affine SDF is reproduced by trilinear interpolation: eta ~ 0
    grid, anchors = _analytic("plane", 6)
    hier = HierarchicalOctree.from_legacy(grid, anchors, None, sdf_dtype=torch.float32, base_level=3)
    h6 = 2.0 / 64
    for l in range(4, 6):
        eta = hier.levels[l].eta
        e = eta[~torch.isnan(eta)]
        assert e.numel() > 0
        # float16 storage: values carry ~1e-3 relative rounding
        assert float(e.max()) < 2e-3 / h6
    # a sphere: eta equals a direct computation, and decays with level
    grid, anchors = _analytic("sphere", 7)
    hier = HierarchicalOctree.from_legacy(grid, anchors, None, base_level=3)
    D = 7
    lev = hier.levels[5]
    i = int(torch.nonzero(lev.child0 >= 0)[0])
    s = 1 << (D - 5)
    a = morton_decode(lev.code[i].view(1))[0] * s
    sub = grid[a[0]:a[0] + s + 1:s // 2, a[1]:a[1] + s + 1:s // 2, a[2]:a[2] + s + 1:s // 2].float()
    lin = torch.linspace(0, 1, 3)
    X, Y, Z = torch.meshgrid(lin, lin, lin, indexing="ij")
    c = sub[::2, ::2, ::2]
    tri = sum(
        c[ix, iy, iz] * (X if ix else 1 - X) * (Y if iy else 1 - Y) * (Z if iz else 1 - Z)
        for ix in (0, 1) for iy in (0, 1) for iz in (0, 1)
    )
    want = float((sub - tri).abs().max()) / (2.0 * s / (1 << D))
    assert abs(float(lev.eta[i]) - want) < 1e-6
    med = [float(hier.levels[l].eta[~torch.isnan(hier.levels[l].eta)].median()) for l in (4, 5, 6)]
    assert med[0] > med[1] > med[2]


# ---------------------------------------------------------------------------
# ensure_level
# ---------------------------------------------------------------------------
def test_ensure_level_policies():
    depth = 6
    grid, anchors = _analytic("sphere", depth)
    hier = HierarchicalOctree.from_legacy(grid, anchors, None, base_level=3, epsilon=0.01)
    deep_inside = torch.tensor([[0.0, 0.0, 0.05]], dtype=torch.float64)
    lvl, _, _ = hier.locate_deepest(deep_inside)
    assert int(lvl[0]) < depth
    # inside the envelope: nothing to do under any policy
    near = torch.tensor([[0.55, 0.0, 0.0]], dtype=torch.float64)
    assert int(hier.locate_deepest(near)[0][0]) == depth
    assert hier.ensure_level(near, depth, "forbid") == 0
    # forbid
    with pytest.raises(MissingCellsError):
        hier.ensure_level(deep_inside, depth, "forbid")
    n_before = hier.n_nodes
    # interp_far near the surface is refused
    shell = ((0.40, -0.05, -0.05), (0.45, 0.05, 0.05))
    with pytest.raises(MissingCellsError):
        hier.ensure_level(shell, depth, "interp_far")
    assert hier.n_nodes == n_before
    # interp_far deep inside: new nodes INTERP, values trilinear from the parent
    lev0 = int(lvl[0])
    created = hier.ensure_level(deep_inside, depth, "interp_far")
    assert created == 8 * (depth - lev0)
    lvl2, _, ref = hier.locate_deepest(deep_inside)
    assert int(lvl2[0]) == depth
    new = hier.nflag == INTERP
    assert int(new.sum()) > 0
    pos = hier.frame.key_positions(hier.nkey.keys[new])
    old = HierarchicalOctree.from_legacy(grid, anchors, None, base_level=3)
    assert torch.allclose(hier.nsdf[new].float(), old.sample(pos), atol=2e-3)
    _check_structure(hier)
    # query: values from the source, flagged EXACT
    calls = []

    def sdf_fn(p):
        calls.append(p.shape[0])
        assert p.dtype == torch.float32
        return p.double().norm(dim=1) - 0.55

    pt = torch.tensor([[-0.1, 0.12, 0.0]], dtype=torch.float64)
    if int(hier.locate_deepest(pt)[0][0]) < depth:
        n0 = int((hier.nflag == EXACT).sum())
        hier.ensure_level(pt, depth, "query", sdf_fn=sdf_fn)
        assert sum(calls) > 0 and int((hier.nflag == EXACT).sum()) == n0 + sum(calls)
        assert int(hier.locate_deepest(pt)[0][0]) == depth
    _check_structure(hier)


def _check_structure(hier):
    for l in range(hier.base_level + 1, hier.depth + 1):
        lev = hier.levels[l]
        assert bool((lev.code[1:] > lev.code[:-1]).all())
        par = hier.level(l - 1)
        assert torch.equal(par.code[lev.parent.long()], lev.code >> 3)
        assert lev.n % 8 == 0
        # every corner of every cell has a value
        s = 1 << (hier.depth - l)
        a = node_key(morton_decode(lev.code) * s, hier.depth)
        for c in ((0, 0, 0), (1, 1, 1), (1, 0, 1)):
            _, found = hier.sdf_at_keys(a + s * node_key(torch.tensor(c), hier.depth), return_found=True)
            assert bool(found.all())
    assert bool((hier.nkey.keys[1:] > hier.nkey.keys[:-1]).all())


def test_must_query_round_trip():
    """The replay also reproduces runs with must-query positions."""
    he = _he()

    def f(x):
        p = x.reshape(-1, 3).float()
        return (p.norm(dim=1) - 0.5).reshape(1, -1, 1).to(x.dtype)

    mq = torch.tensor([[0.0625 + 1 / 64, 0.0, 0.0], [-0.3, 0.2 + 1 / 32, 0.1]], dtype=torch.float64)
    depth = 6
    grid, anchors = he.hierarchical_extraction(f, 1.0, 3, depth, "cpu", must_query_positions=mq, sdf_truncation=0.02)
    ex = {"bounds": 1.0, "sdf_truncation": 0.02, "must_query_positions": mq}
    hier = HierarchicalOctree.from_legacy(grid, anchors, None, base_level=3, extraction=ex)
    g2, a2 = hier.to_dense()
    assert torch.equal(g2, grid) and torch.equal(a2, anchors)
    # wrong parameters are detected
    hier.extraction = {"bounds": 1.0, "sdf_truncation": 0.02}
    with pytest.raises(RuntimeError):
        hier.to_dense()


def test_memory_and_counts():
    hier = _hier("bunny", 6, with_extraction=False)
    nb = hier.nbytes()
    assert nb["total"] == nb["cells"] + nb["nodes"] + nb["base"]
    n_cells = sum(lev.n for lev in hier.levels.values())
    assert nb["cells"] == n_cells * (8 + 4 + 4 + 1 + 4)
    assert nb["nodes"] == hier.n_nodes * (8 + hier.nsdf.element_size() + 1)


def test_rejects_bad_input():
    grid, anchors = _analytic("sphere", 5)
    with pytest.raises(ValueError):
        HierarchicalOctree.from_legacy(grid[:-1], anchors)
    with pytest.raises(ValueError):
        HierarchicalOctree.from_legacy(grid, anchors, LatticeFrame.centered_cube(2.0, 6))
    bad = anchors.clone()
    i = torch.nonzero(bad == 5)[0]
    bad[i[0], i[1], i[2]] = 0  # a missing sibling
    with pytest.raises(ValueError):
        HierarchicalOctree.from_legacy(grid, bad, None, base_level=3)
