"""Stage C1c: the cut builder with region requests.

* Legacy request: ``build_cut(hier, CutSpec.legacy())`` equals ``sdf2octree``
  on the extractor's arrays bit for bit (nodes, SDF, elements, hanging rows,
  dtypes), on six geometries at depths 5-7 (8 is ``slow``).  The general
  path (top-down flags, balance pass) with legacy semantics gives the same.
* Also after clipping and trimming: ``clip_cut`` / ``trim_cut`` equal
  ``clip_octree_to_bbox`` / ``NitscheNeoHookean._trim_exterior_elements`` on
  the cut's dictionary, and both dictionary paths compact the keyed arrays.
  Both recompute the hanging rows of the compacted mesh (trimming since C1c,
  clipping since fixes3): a subset of the filtered rows, equal to a
  brute-force rule.
* Producers with ``octree_cut_request=CutSpec.legacy()`` return today's mesh,
  and ShapeOptTrimmed passes its ``octree_cut_request`` to both of its
  outer-octree builders.
* The split sets by Warp kernels on dense masks give the host loops' cut bit
  for bit (``test_dense_builder_equals_host_loops``).
* Region requests (box, sphere, point set, surface patch, cell mask; min and
  max; class filters; defaults; eta): the leaves honour the request, the cut
  is 26-neighbour 2:1 balanced, its leaves partition the cube, and
  ``octree_cut.check_hanging_invariants`` finds no master that is a
  slave, also after trimming.
* Part 1 guard: a spec that would coarsen a band leaf is rejected.
* Growth beyond the extractor's envelope (``interp_far``) and ``"forbid"``.
* ``cut_delta`` / ``update_cut``.
* Timing (``MF_RUN_GPU=1``, through the GPU gate): build at depth 8.

    conda activate mechfoundry-warp117
    cd src/warp_wrapper
    CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_octree_cut_builder.py -q
    MF_RUN_GPU=1 MF_RUN_SLOW=1 python -m pytest tests/test_octree_cut_builder.py -q -k timing
"""

import functools
import math
import os
import statistics
import sys
import time
from pathlib import Path

import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent  # src/warp_wrapper
TESTS_DIR = Path(__file__).resolve().parent
for p in (ROOT_DIR, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core import octree_cut as OC  # noqa: E402
from core.octree_cut import (  # noqa: E402
    Box,
    CellMask,
    CutRef,
    CutSpec,
    LatticeFrame,
    LevelRequest,
    OctreeCut,
    PointSet,
    Sphere,
    SurfacePatch,
    TrimSpec,
    build_cut,
    check_cut_invariants,
    check_hanging_invariants,
    clip_cut,
    cut_delta,
    leaves_to_mesh,
    locate,
    morton_decode,
    morton_encode,
    node_key,
    trim_cut,
    update_cut,
)
from core.octree_hierarchy import BAND, CROSS, INTERP, SUBSIGN, HierarchicalOctree, MissingCellsError  # noqa: E402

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


def _hier(name, depth, device="cpu", **kw):
    grid_sdf, anchors, L = C1A._octree_input(name, depth)
    return HierarchicalOctree.from_legacy(
        grid_sdf.to(device), anchors.to(device), LatticeFrame.centered_cube(L, depth), base_level=INIT_DEPTH, **kw
    )


def _eps(name, depth):
    L = C1A._octree_input(name, depth)[2]
    return 0.5 * L / 2**depth


def _arrays(cut):
    return (cut.positions("f32"), cut.node_sdf, cut.elements, cut.edge_hanging, cut.face_hanging)


def _reference(name, depth):
    grid_sdf, anchors, L = C1A._octree_input(name, depth)
    utils, _ = C1A._modules()
    return utils.sdf2octree(anchors, grid_sdf, L)


def _ok(cut, coverage=True):
    rep = check_cut_invariants(cut, require_coverage=coverage)
    assert rep.ok, rep.summary()
    assert rep.balance_violations == 0
    if coverage:
        assert rep.coverage_ok
    r2 = check_hanging_invariants(cut.edge_hanging, cut.face_hanging, cut.elements, cut.positions("f32"))
    assert r2.ok, r2.summary()


def _leaf_set(cut):
    return set(cut.leaf_keys.tolist())


# ---------------------------------------------------------------------------
# Legacy request: bit parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "name,depth",
    [(g, d) for g in GEOMETRIES for d in (5, 6, 7)] + [_slow(g, 8) for g in GEOMETRIES],
)
def test_legacy_cut_equals_sdf2octree(name, depth):
    want = _reference(name, depth)
    hier = _hier(name, depth)
    C1A._assert_identical(_arrays(build_cut(hier)), want)
    C1A._assert_identical(_arrays(build_cut(hier, CutSpec.legacy())), want)
    # the general path (split flags, balance pass) with legacy semantics:
    # eta_tol = inf adds no split but disables the fast path
    general = build_cut(hier, CutSpec(eta_tol=float("inf")))
    C1A._assert_identical(_arrays(general), want)


@pytest.mark.parametrize("name", GEOMETRIES)
def test_balance_pass_keeps_legacy_split_sets(name):
    hier = _hier(name, 6)
    S = OC._split_sets(hier, CutSpec(eta_tol=float("inf")))
    B = OC._balance(S, hier.depth, hier.device)
    for l in range(hier.depth):
        a, b = S.get(l, torch.empty(0, dtype=torch.long)), B.get(l, torch.empty(0, dtype=torch.long))
        assert torch.equal(a, b), f"level {l}"


def _reference_balance(S, depth):
    """Brute force: repeat until nothing changes -- every split cell's 26
    neighbours must be present (their parents split), and every split
    cell's parent is split."""
    S = {l: set(v.tolist()) for l, v in S.items()}
    off = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    changed = True
    while changed:
        changed = False
        for l in range(depth - 1, 0, -1):
            n = 1 << l
            for code in list(S.get(l, ())):
                x, y, z = morton_decode(torch.tensor([code]))[0].tolist()
                for a, b, c in off:
                    q = (x + a, y + b, z + c)
                    if all(0 <= v < n for v in q):
                        par = int(morton_encode(torch.tensor([q]) >> 1, l - 1))
                        if par not in S.setdefault(l - 1, set()):
                            S[l - 1].add(par)
                            changed = True
    return S


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_balance_pass_is_minimal_26_neighbour_balance(seed):
    depth = 6
    gen = torch.Generator().manual_seed(seed)
    S = {0: torch.tensor([0])}
    for l in range(1, depth):
        ch = OC._children(S[l - 1])
        keep = torch.rand(ch.shape, generator=gen) < (0.5 if l < 3 else 0.12)
        S[l] = ch[keep]
    got = OC._balance(S, depth, "cpu")
    want = _reference_balance(S, depth)
    for l in range(depth):
        assert set(got.get(l, torch.empty(0, dtype=torch.long)).tolist()) == want.get(l, set()), f"level {l}"
    codes, levels = OC._leaves(got, depth, "cpu")
    _ok(leaves_to_mesh(codes, levels, depth, LatticeFrame.centered_cube(2.0, depth)))


def _dict_of(cut, position_mode="f32"):
    return cut.to_octree_dict(position_mode=position_mode, include_keys=True)


@pytest.mark.parametrize("name", ["sphere", "torus", "bunny", "beam"])
def test_legacy_cut_after_clip(name):
    _check_clip(name)


def test_clipping_removes_stale_rows():
    """Clipping removes coarse elements whose fine neighbours survive: the
    old row filter kept those rows, the recomputation drops them."""
    removed = [_check_clip(n) for n in ("sphere", "torus", "bunny", "beam")]
    print("rows removed by clipping:", removed)
    assert sum(removed) > 0


@functools.lru_cache(maxsize=None)
def _check_clip(name):
    """Clip the legacy cut's dictionary (with and without keyed arrays) and
    the cut itself; all agree, and the rows are those of the clipped mesh.
    Returns the number of rows that the old filter kept and the
    recomputation removes."""
    from core.remeshing import clip_octree_to_bbox

    depth = 6
    cut = build_cut(_hier(name, depth))
    L = cut.frame.domain_length
    lo, hi = (-0.3 * L, -0.27 * L, -0.5 * L), (0.31 * L, 0.5 * L, 0.2 * L)
    for mode in ("f32", "f64"):
        d = _dict_of(cut, mode)
        plain = {k: d[k] for k in ("nodes", "elements", "sdf", "edge_hanging", "face_hanging")}
        ref = clip_octree_to_bbox(plain, lo, hi)
        got = clip_octree_to_bbox(d, lo, hi)
        for k in ("nodes", "elements", "sdf", "edge_hanging", "face_hanging"):
            assert got[k].dtype == ref[k].dtype and torch.equal(got[k], ref[k]), k
        c = got["octree_cut"].cut
        cc = clip_cut(cut, lo, hi)
        assert torch.equal(c.node_keys, got["node_keys"]) and torch.equal(cc.node_keys, got["node_keys"])
        assert torch.equal(cc.elements, ref["elements"].long())
        assert torch.equal(cc.edge_hanging, ref["edge_hanging"]) and torch.equal(cc.face_hanging, ref["face_hanging"])
        assert torch.equal(c.elements, cc.elements) and torch.equal(c.elem_code, cc.elem_code)
        assert torch.equal(cc.positions(mode), ref["nodes"])
        # the adapter recovers the same keys from the clipped dictionary
        ad = OctreeCut.from_octree_dict(plain | {"nodes": ref["nodes"], "elements": ref["elements"]}, frame=cut.frame)
        assert torch.equal(ad.node_keys, cc.node_keys) and torch.equal(ad.elem_level, cc.elem_level)
    # Replacement (fixes3): the rows are those of the clipped mesh.
    x = cut.positions("f64")[cut.elements].mean(dim=1)
    tol = 1e-6
    keep = ((x >= torch.tensor(lo, dtype=x.dtype) - tol) & (x <= torch.tensor(hi, dtype=x.dtype) + tol)).all(-1)
    used = torch.zeros(cut.n_nodes, dtype=torch.bool)
    used[cut.elements[keep].reshape(-1)] = True
    return _check_recomputed_rows(cut, keep, torch.nonzero(used).squeeze(1), cc)


def _trim_keep(d, eps, thr=1e-3):
    from core import nitsche_rules as nf

    sdf = torch.as_tensor(d["sdf"], dtype=torch.float32)
    phi = (0.5 * (1.0 - torch.tanh(sdf / eps))).clamp(0.0, 1.0)
    el = torch.as_tensor(d["elements"]).long()
    return nf.trim_keep_mask(phi[el], sdf[el], thr)


def _nitsche_trim(d, eps):
    from core.nitsche_field import NitscheNeoHookean

    NitscheNeoHookean._trim_exterior_elements(d, eps, "cpu")
    return d


@pytest.mark.parametrize("name", ["sphere", "torus", "bunny", "beam"])
def test_legacy_cut_after_trim(name):
    _check_trim(name)


@functools.lru_cache(maxsize=None)
def _check_trim(name):
    """Trim the legacy cut's dictionary as the solver does and compare with
    ``trim_cut``; returns the number of hanging rows that today's filter
    kept and the recomputation removes."""
    depth = 6
    cut = build_cut(_hier(name, depth))
    eps = _eps(name, depth)
    d = _dict_of(cut)
    keep = _trim_keep(d, eps)
    plain = {k: d[k] for k in ("nodes", "elements", "sdf", "edge_hanging", "face_hanging")}
    ref = _nitsche_trim(dict(plain), eps)  # keys from the legacy adapter
    got = _nitsche_trim(dict(d), eps)  # keys from the cut reference
    framed = _nitsche_trim(dict(plain, frame=cut.frame.to_dict()), eps)  # keys from the frame entry
    for k in ("nodes", "elements", "sdf", "edge_hanging", "face_hanging", "trim_active_indices"):
        assert got[k].dtype == ref[k].dtype and torch.equal(got[k], ref[k]), k
        assert framed[k].dtype == ref[k].dtype and torch.equal(framed[k], ref[k]), k
    tc = trim_cut(cut, keep)
    n2o = ref["trim_active_indices"]
    assert torch.equal(tc.node_keys, cut.node_keys[n2o]) and torch.equal(tc.node_keys, got["node_keys"])
    assert torch.equal(tc.elements, ref["elements"].long())
    assert torch.equal(tc.elem_level, got["elem_level"]) and torch.equal(tc.elem_code, got["elem_code"])
    for k in ("edge_hanging", "face_hanging"):
        assert torch.equal(getattr(tc, k), ref[k].long()), k
    c = got["octree_cut"].cut
    assert torch.equal(c.elements, tc.elements) and torch.equal(c.edge_hanging, tc.edge_hanging)
    assert torch.equal(tc.positions("f32"), ref["nodes"])
    _ok(tc, coverage=False)

    # Replacement (C1c step 7): the rows are those of the trimmed mesh.
    return _check_recomputed_rows(cut, keep, n2o, tc)


def _check_recomputed_rows(cut, keep, n2o, tc):
    """The rows of ``tc`` (``cut`` compacted to the elements ``keep``, nodes
    ``n2o``) are the rows of the compacted mesh: the old rows whose slave
    still hangs on a kept element, a subset of today's filtered rows (slave
    and masters survive).  Returns the number of filtered rows removed."""
    depth = D = cut.depth
    o2n = torch.full((cut.n_nodes,), -1, dtype=torch.long)
    o2n[n2o] = torch.arange(n2o.numel())
    kept_coarse = keep & (cut.elem_level < depth)
    removed = 0
    for k, w in (("edge_hanging", 3), ("face_hanging", 5)):
        full = getattr(cut, k)
        filt = o2n[full]
        filt = filt[(filt >= 0).all(1)]
        rec = getattr(tc, k)
        fs, rs = set(map(tuple, filt.tolist())), set(map(tuple, rec.tolist()))
        assert rs <= fs
        # brute force: a filtered row survives iff a kept coarse element has
        # its slave as an edge midpoint (edge rows) or face centre (face rows)
        a = cut.elem_anchor[kept_coarse]
        sc = cut.elem_scale[kept_coarse].unsqueeze(1)
        if w == 3:
            pts = [a + sc * torch.tensor(o) // 2 for o in
                   [(1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0), (1, 0, 2), (2, 1, 2), (1, 2, 2), (0, 1, 2),
                    (0, 0, 1), (2, 0, 1), (2, 2, 1), (0, 2, 1)]]
        else:
            pts = [a + sc * torch.tensor(o) // 2 for o in
                   [(1, 1, 0), (1, 1, 2), (1, 0, 1), (2, 1, 1), (1, 2, 1), (0, 1, 1)]]
        hang_keys = set(torch.cat([node_key(p_, D) for p_ in pts]).tolist())
        expect = {r for r in fs if int(tc.node_keys[r[0]]) in hang_keys}
        assert rs == expect, k
        removed += len(fs) - len(rs)
    return removed


def test_trimming_removes_stale_rows():
    """On some geometry, trimming removes a coarse element whose fine
    neighbours survive: today's filter kept that row, the recomputation drops
    it."""
    removed = [_check_trim(n) for n in ("sphere", "torus", "bunny", "beam")]
    print("rows removed by trimming:", removed)
    assert sum(removed) > 0


def _sphere_func(pts):
    p = pts.reshape(-1, 3).float()
    return (p.norm(dim=-1) - 0.55).reshape(1, -1, 1)


@pytest.mark.parametrize("depth", [5, 6])
def test_producers_with_legacy_request(depth):
    from core.remeshing import remesh_to_octree

    a = remesh_to_octree(_sphere_func, 3, depth, device="cpu")
    b = remesh_to_octree(_sphere_func, 3, depth, device="cpu", octree_cut_request=CutSpec.legacy())
    for k in ("nodes", "elements", "sdf", "edge_hanging", "face_hanging", "grid_sdf", "existing_anchors"):
        assert a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]), k
    assert a["frame"] == b["frame"]
    assert isinstance(b["octree_cut"], CutRef)
    c = b["octree_cut"].cut
    assert torch.equal(c.node_keys, b["node_keys"])
    ad = OctreeCut.from_octree_dict(a)
    assert torch.equal(ad.node_keys, c.node_keys) and torch.equal(ad.elem_level, c.elem_level)

    import trimesh

    _, ts = C1A._modules()
    m = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    ta = ts.trimesh_to_octree(m, init_octree_depth=3, octree_depth=depth, device="cpu")
    tb = ts.trimesh_to_octree(m, init_octree_depth=3, octree_depth=depth, device="cpu", octree_cut_request=CutSpec())
    for k in ("nodes", "elements", "node_sdf", "edge_hanging", "face_hanging", "grid_sdf", "existing_anchors"):
        assert ta[k].dtype == tb[k].dtype and torch.equal(ta[k], tb[k]), k
    for k in ("octree_depth", "bounds", "domain_length", "frame"):
        assert ta[k] == tb[k], k
    assert "sdf" not in tb


def test_initial_remesh_octree_with_legacy_request():
    """build_initial_octree_from_trimesh (physical frame, clipped) with the
    legacy request returns today's mesh; the keyed arrays survive the clip."""
    import trimesh
    from core.remeshing import build_initial_octree_from_trimesh

    m = trimesh.creation.box(extents=(1.0, 0.4, 0.3))
    kw = dict(mesh_center=(0.0, 0.0, 0.0), h_target=1.0 / 32, octree_depth=6, init_octree_depth=3,
              device="cpu", clip_bbox=((-0.55, -0.25, -0.2), (0.55, 0.25, 0.2)))
    a = build_initial_octree_from_trimesh(m, **kw)["octree_mesh"]
    b = build_initial_octree_from_trimesh(m, octree_cut_request=CutSpec.legacy(), **kw)["octree_mesh"]
    for k in ("nodes", "elements", "sdf", "edge_hanging", "face_hanging", "grid_sdf", "existing_anchors"):
        assert a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]), k
    assert a["frame"] == b["frame"]
    c = b["octree_cut"].cut
    assert torch.equal(c.positions("f64"), b["nodes"]) and torch.equal(c.node_keys, b["node_keys"])
    assert torch.equal(c.elements, b["elements"].long())
    assert torch.equal(c.edge_hanging, b["edge_hanging"].long())


def test_physical_scaling_keeps_cut_reference():
    from core.remeshing import scale_octree_nodes_to_physical

    b = OC.CutSpec().apply_to(
        {"grid_sdf": C1A._octree_input("sphere", 5)[0], "existing_anchors": C1A._octree_input("sphere", 5)[1],
         "frame": LatticeFrame.centered_cube(2.0, 5).to_dict()},
        position_mode="f32", sdf_key="sdf",
    )
    s = torch.tensor([0.5, 0.25, 0.125], dtype=torch.float64)
    g = torch.tensor([-1.0, 0.5, 0.0], dtype=torch.float64)
    p = scale_octree_nodes_to_physical(b, s, g)
    c = p["octree_cut"].cut
    assert torch.equal(c.positions("f64"), p["nodes"])
    assert torch.equal(c.node_keys, b["node_keys"])


def _keyed_dicts():
    """Mesh dictionaries that reference their own cut: f32 and f64
    positions, a cut request, trimmed, clipped, scaled to physical units."""
    from core.remeshing import scale_octree_nodes_to_physical

    grid, anchors, _ = C1A._octree_input("bunny", 6)
    src = {"grid_sdf": grid, "existing_anchors": anchors, "frame": LatticeFrame.centered_cube(2.0, 6).to_dict()}
    eps = 0.5 * 2.0 / 2**6
    out = {
        "legacy_f32": CutSpec().apply_to(src, position_mode="f32", sdf_key="sdf"),
        "legacy_f64": CutSpec().apply_to(src, position_mode="f64", sdf_key="sdf"),
        "coarsened": CutSpec(default_inside=2, epsilon=eps).apply_to(src, position_mode="f32", sdf_key="sdf"),
        "trimmed": CutSpec(default_inside=3, epsilon=eps, trim=TrimSpec(eps)).apply_to(
            src, position_mode="f32", sdf_key="sdf"),
        "clipped": CutSpec(clip_bbox=((-0.3, -0.9, -0.2), (0.5, 0.1, 0.9))).apply_to(
            src, position_mode="f32", sdf_key="sdf"),
    }
    out["physical"] = scale_octree_nodes_to_physical(
        out["coarsened"], torch.tensor([0.5, 0.25, 0.125], dtype=torch.float64),
        torch.tensor([-1.0, 0.5, 0.0], dtype=torch.float64))
    return out


def test_lattice_extent_equals_node_reductions():
    """``_lattice_extent`` (grid size and span from the referenced cut's
    lattice, one host read) gives what the node reductions and
    ``_infer_full_grid_size`` give, bit for bit, and so the same minimum
    element size; ``exact_node_positions`` from the cut's keys equals the
    positions rounded to the frame."""
    import numpy as np

    from core.abstract_field import OctreeField, _lattice_extent
    from core.octree_cut import exact_node_positions, referenced_cut

    class _F:
        _min_element_size_from_span = OctreeField._min_element_size_from_span

    for name, d in _keyed_dicts().items():
        assert referenced_cut(d) is not None, name
        nodes_t = torch.as_tensor(d["nodes"], dtype=torch.float32)
        npa, lo, span, host = _lattice_extent(d, nodes_t)
        assert npa == OctreeField._infer_full_grid_size(nodes_t), name
        lo0 = nodes_t.min(dim=0).values
        span0 = nodes_t.max(dim=0).values - lo0
        assert torch.equal(lo, lo0) and torch.equal(span, span0), name
        assert np.array_equal(host, span0.numpy()) and host.dtype == np.float32, name
        a, b = _F(), _F()
        a._prev_octree_npa, a._domain_span, a._domain_span_host = npa, span, host
        b._prev_octree_npa, b._domain_span, b._domain_span_host = npa, span0, None
        assert a._min_element_size_from_span() == b._min_element_size_from_span(), name
        fr = LatticeFrame.from_dict(d["frame"])
        ijk, _ = fr.ijk_from_positions(torch.as_tensor(d["nodes"]), 1e-3)
        assert torch.equal(exact_node_positions(d), fr.positions(ijk)), name
    # without the cut reference: the node reductions
    d = {k: v for k, v in _keyed_dicts()["legacy_f32"].items() if k != "octree_cut"}
    assert _lattice_extent(d, torch.as_tensor(d["nodes"], dtype=torch.float32)) is None


def test_moved_nodes_do_not_use_the_stale_cut():
    """A caller that moves the nodes but keeps the cut reference (same counts
    and frame): ``_lattice_extent`` returns None (the node reductions are
    used) and ``exact_node_positions`` does not return the cut's positions."""
    from core.abstract_field import _lattice_extent
    from core.octree_cut import exact_node_positions, referenced_cut

    for name, d in _keyed_dicts().items():
        fr = LatticeFrame.from_dict(d["frame"])
        nodes = torch.as_tensor(d["nodes"]).clone()
        h = torch.tensor(fr.spacing, dtype=nodes.dtype)
        nodes[:, 0] += 3.0 * h[0]  # a rigid shift of three finest cells: every node still on the lattice
        moved = dict(d, nodes=nodes)
        assert referenced_cut(moved) is not None, name
        assert _lattice_extent(moved, nodes.to(torch.float32)) is None, name
        pos = exact_node_positions(moved)
        if pos is not None:
            assert (pos - nodes.to(pos.dtype)).abs().max() <= 1e-3 * float(h.max()), name


# ---------------------------------------------------------------------------
# Region requests
# ---------------------------------------------------------------------------
def _cells_meeting_box(cut, lo, hi):
    fr = cut.frame
    a = fr.positions(cut.elem_anchor)
    b = fr.positions(cut.elem_anchor + cut.elem_scale.unsqueeze(1))
    lo = torch.tensor(lo, dtype=torch.float64)
    hi = torch.tensor(hi, dtype=torch.float64)
    return ((a <= hi) & (b >= lo)).all(dim=1)


@pytest.mark.parametrize("name", ["sphere", "bunny", "torus"])
def test_min_request_box_and_sphere(name):
    depth = 7
    hier = _hier(name, depth)
    legacy = build_cut(hier)
    L = legacy.frame.domain_length
    lo, hi = (-0.5 * L, -0.5 * L, -0.5 * L), (-0.42 * L, -0.4 * L, -0.38 * L)  # a corner, far from the part
    reqs = [LevelRequest(Box(lo, hi), 6), LevelRequest(Sphere((0.45 * L,) * 3, 0.04 * L), 7)]
    with pytest.raises(ValueError, match="epsilon"):
        build_cut(hier, CutSpec(requests=reqs))
    spec = CutSpec(requests=reqs, epsilon=_eps(name, depth))
    cut = build_cut(hier, spec)
    _ok(cut)
    m = _cells_meeting_box(cut, lo, hi)
    assert int(cut.elem_level[m].min()) >= 6
    c = torch.tensor([0.45 * L] * 3, dtype=torch.float64)
    # leaves within the sphere's radius of its centre are at depth 7
    idx, _ = locate(cut, (c + torch.tensor([[0.0, 0, 0], [0.03 * L, 0, 0], [0, -0.03 * L, 0.01 * L]], dtype=torch.float64)))
    assert bool((cut.elem_level[idx] == 7).all())
    # every legacy leaf that the requests do not touch survives or is refined
    lk = _leaf_set(legacy)
    assert len(lk & _leaf_set(cut)) > 0.9 * len(lk)
    assert cut.n_elems > legacy.n_elems
    # new nodes outside the envelope carry interpolated SDF values
    assert bool((hier.nflag == INTERP).any())


def test_point_set_surface_patch_and_cell_mask():
    depth = 6
    hier = _hier("sphere", depth)
    legacy = build_cut(hier)
    L = legacy.frame.domain_length
    pts = torch.tensor([[-0.45 * L, -0.45 * L, 0.0], [0.47 * L, 0.0, -0.46 * L]], dtype=torch.float64)
    eps = _eps("sphere", depth)
    cut = build_cut(hier, CutSpec(requests=[LevelRequest(PointSet(pts), 6)], epsilon=eps))
    _ok(cut)
    idx, _ = locate(cut, pts)
    assert bool((cut.elem_level[idx] == 6).all())
    # dilate: every leaf within 0.05 L of the first point is at level >= 5
    cutd = build_cut(hier, CutSpec(requests=[LevelRequest(PointSet(pts[:1]), 5, dilate=0.05 * L)], epsilon=eps))
    _ok(cutd)
    ctr = cutd.frame.positions(cutd.elem_anchor) + 0.5 * cutd.frame.spacing[0] * cutd.elem_scale.unsqueeze(1)
    half = 0.5 * cutd.frame.spacing[0] * cutd.elem_scale.unsqueeze(1).double()
    gap = ((pts[:1] - ctr).abs() - half).clamp(min=0).norm(dim=1)
    assert int(cutd.elem_level[gap <= 0.05 * L].min()) >= 5
    # a triangle patch in the far corner plane z = -L/2
    v = torch.tensor([[-0.5 * L, -0.5 * L, -0.5 * L], [-0.2 * L, -0.5 * L, -0.5 * L], [-0.5 * L, -0.2 * L, -0.5 * L]],
                     dtype=torch.float64)
    cp = build_cut(hier, CutSpec(requests=[LevelRequest(SurfacePatch(v, torch.tensor([[0, 1, 2]])), 6)], epsilon=eps))
    _ok(cp)
    w = torch.rand(200, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    w = w / w.sum(1, keepdim=True)
    q = w @ v
    idx, _ = locate(cp, q)
    assert bool((cp.elem_level[idx] == 6).all())
    # cell mask: two level-3 cells refined to level 5
    mask = CellMask(torch.tensor([0, 511]), 3)
    cm = build_cut(hier, CutSpec(requests=[LevelRequest(mask, 5)], epsilon=eps))
    _ok(cm)
    inside = (cm.elem_zstart >> (3 * (depth - 3)))
    sel = (inside == 0) | (inside == 511)
    assert int(cm.elem_level[sel].min()) >= 5


@pytest.mark.parametrize("name", ["sphere", "bunny", "beam", "torus"])
def test_coarsening_keeps_band(name):
    depth = 7
    eps = _eps(name, depth)
    hier = _hier(name, depth, epsilon=eps)
    legacy = build_cut(hier)
    cut = build_cut(hier, CutSpec(default_inside=2, default_outside=2, epsilon=eps))
    _ok(cut)
    assert cut.n_elems < legacy.n_elems
    # every legacy leaf that is band or crossing is still a leaf of the cut
    D = depth
    band_keys = []
    for l in range(hier.base_level, D + 1):
        lev = hier.level(l)
        sel = lev.is_leaf & ((lev.cls & (BAND | CROSS)) > 0)
        c = lev.code[sel]
        band_keys.append((torch.ones_like(c) << (3 * l)) | c)
    band_keys = set(torch.cat(band_keys).tolist())
    assert band_keys <= _leaf_set(cut)
    # max request restricted to the inside, and the volumes partition the cube
    L = legacy.frame.domain_length
    capped = build_cut(
        hier,
        CutSpec(requests=[LevelRequest(Box((-L, -L, -L), (L, L, L)), 3, mode="max", on="inside")], epsilon=eps),
    )
    _ok(capped)
    assert band_keys <= _leaf_set(capped)
    vol = (capped.elem_scale.double() ** 3).sum()
    assert float(vol) == float(8**depth)
    # consumers: the legacy adapter (GMG, TransferOp) recovers keys and levels
    # from the cut's dictionary, with and without the frame entry
    d = capped.to_octree_dict(include_keys=True)
    for fr in (None, capped.frame):
        dd = {k: d[k] for k in ("nodes", "elements", "sdf", "edge_hanging", "face_hanging")}
        if fr is None:
            dd["frame"] = capped.frame.to_dict()
        ad = OctreeCut.from_octree_dict(dd, frame=fr)
        assert torch.equal(ad.node_keys, capped.node_keys) and torch.equal(ad.elem_level, capped.elem_level)
        assert torch.equal(ad.elem_code, capped.elem_code)


def test_part1_rejects_band_coarsening():
    depth = 6
    name = "sphere"
    eps = _eps(name, depth)
    hier = _hier(name, depth, epsilon=eps)
    L = hier.frame.domain_length
    whole = Box((-L, -L, -L), (L, L, L))
    with pytest.raises(ValueError, match="band"):
        build_cut(hier, CutSpec(requests=[LevelRequest(whole, 3, mode="max")], epsilon=eps))
    with pytest.raises(ValueError, match="band"):
        build_cut(hier, CutSpec(default_band=3, epsilon=eps))
    # coarsening needs epsilon
    h2 = _hier(name, depth)
    with pytest.raises(ValueError, match="epsilon"):
        build_cut(h2, CutSpec(default_inside=2))
    # min beats max
    both = build_cut(
        hier,
        CutSpec(requests=[LevelRequest(whole, 4, mode="max", on="outside"),
                          LevelRequest(Sphere((0.45 * L,) * 3, 0.01 * L), 6, on="outside")], epsilon=eps),
    )
    _ok(both)
    idx, _ = locate(both, torch.tensor([[0.45 * L] * 3], dtype=torch.float64))
    assert int(both.elem_level[idx]) == 6


def test_growth_policy_and_band_queries():
    depth = 7
    hier = _hier("sphere", depth)
    L = hier.frame.domain_length
    eps = _eps("sphere", depth)
    centre = LevelRequest(Sphere((0.0, 0.0, 0.0), 0.01 * L), 6, on="inside")
    with pytest.raises(MissingCellsError):
        build_cut(_hier("sphere", depth), CutSpec(requests=[centre], epsilon=eps), grow="forbid")
    cut = build_cut(hier, CutSpec(requests=[centre], epsilon=eps))
    _ok(cut)
    idx, _ = locate(cut, torch.zeros(1, 3, dtype=torch.float64))
    assert int(cut.elem_level[idx]) == 6
    # refining band cells beyond the envelope needs SDF queries (open question Q2)
    with pytest.raises(MissingCellsError):
        build_cut(_hier("sphere", 6), CutSpec(requests=[LevelRequest(Box((-L, -L, -L), (L, L, L)), 6)],
                                              epsilon=_eps("sphere", 6)))


def test_eta_and_keep_topology():
    depth = 6
    hier = _hier("torus", depth)
    legacy = build_cut(hier)
    # eta_tol = 0 splits every cell the extractor split: the legacy cut
    assert _leaf_set(build_cut(hier, CutSpec(eta_tol=0.0))) == _leaf_set(legacy)
    # every SUBSIGN cell is split in a cut that coarsens inside and outside
    eps = _eps("torus", depth)
    hier.classify(eps)
    cut = build_cut(hier, CutSpec(default_inside=2, default_outside=2, epsilon=eps))
    _ok(cut)
    leaf_codes = set(cut.leaf_keys.tolist())
    for l in range(hier.base_level, depth):
        lev = hier.level(l)
        c = lev.code[(lev.cls & SUBSIGN) > 0]
        k = ((torch.ones_like(c) << (3 * l)) | c).tolist()
        assert not (set(k) & leaf_codes), f"a SUBSIGN cell at level {l} is a leaf"


def test_trim_spec_and_invariants_after_trim():
    depth = 6
    eps = _eps("bunny", depth)
    hier = _hier("bunny", depth, epsilon=eps)
    spec = CutSpec(default_inside=3, epsilon=eps, trim=TrimSpec(eps))
    cut = build_cut(hier, spec)
    _ok(cut, coverage=False)
    full = build_cut(hier, CutSpec(default_inside=3, epsilon=eps))
    assert cut.n_elems < full.n_elems
    assert set(cut.leaf_keys.tolist()) <= set(full.leaf_keys.tolist())


def _ref_point_cells(t, pts, dilate):
    """``_RegionTest._point_cells`` before it dropped its host read: the
    window per axis read back, the codes unique."""
    L = max(t.level, 0)
    s = float(1 << (t.depth - L))
    n = 1 << L
    u = t.frame.to_lattice(pts)
    r = dilate / t.sp
    a = (torch.ceil((u - r) / s) - 1).clamp(0, n - 1).long()
    b = torch.floor((u + r) / s).clamp(0, n - 1).long()
    k = int((b - a + 1).max())
    off = torch.stack(torch.meshgrid(*(torch.arange(k),) * 3, indexing="ij"), -1).reshape(-1, 3)
    c = a.unsqueeze(1) + off.unsqueeze(0)
    ok = (c <= b.unsqueeze(1)).all(-1)
    lo = c.to(torch.float64) * s
    gap = torch.clamp(torch.maximum(lo - u.unsqueeze(1), u.unsqueeze(1) - (lo + s)), min=0)
    ok &= (gap * t.sp).norm(dim=-1) <= dilate * (1 + 1e-12) + 1e-300
    return torch.unique(morton_encode(c[ok], L))


def _ref_point_hits(t, pts, dilate):
    """The number of (point, cell) hits of ``_ref_point_cells`` before its
    ``unique``."""
    L = max(t.level, 0)
    s = float(1 << (t.depth - L))
    n = 1 << L
    u = t.frame.to_lattice(pts)
    r = dilate / t.sp
    a = (torch.ceil((u - r) / s) - 1).clamp(0, n - 1).long()
    b = torch.floor((u + r) / s).clamp(0, n - 1).long()
    k = int((b - a + 1).max())
    off = torch.stack(torch.meshgrid(*(torch.arange(k),) * 3, indexing="ij"), -1).reshape(-1, 3)
    c = a.unsqueeze(1) + off.unsqueeze(0)
    ok = (c <= b.unsqueeze(1)).all(-1)
    lo = c.to(torch.float64) * s
    gap = torch.clamp(torch.maximum(lo - u.unsqueeze(1), u.unsqueeze(1) - (lo + s)), min=0)
    ok &= (gap * t.sp).norm(dim=-1) <= dilate * (1 + 1e-12) + 1e-300
    return int(ok.sum())


def test_point_cells_without_window_read():
    """The point-set codes (repeats allowed) are the unique codes of the old
    construction, no more of them than the old construction's hits (no
    filler for window cells that miss), and ``meets`` gives the same."""
    depth = 6
    hier = _hier("sphere", depth)
    fr = hier.frame
    L = fr.domain_length
    g = torch.Generator().manual_seed(2)
    pts = (torch.rand(40, 3, generator=g, dtype=torch.float64) - 0.5) * L
    for level, dilate in ((6, 0.0), (5, 0.03 * L), (4, 0.2 * L), (3, 0.0), (6, 0.11 * L)):
        t = OC._RegionTest(LevelRequest(PointSet(pts), level, dilate=dilate), fr, depth, "cpu")
        got = t.codes
        assert bool((got[1:] >= got[:-1]).all())
        assert torch.equal(torch.unique(got), _ref_point_cells(t, pts, dilate))
        assert got.numel() <= _ref_point_hits(t, pts, dilate), (level, dilate)
        for l in range(0, t.level + 1):
            q = torch.arange(8**l)
            assert torch.equal(t.meets(q, l), OC._prefix_hit(_ref_point_cells(t, pts, dilate), q, t.level - l))


def _dense_cases(name, depth, eps, L):
    """Specs for the dense-versus-host comparison."""
    lo, hi = (-0.5 * L, -0.5 * L, -0.5 * L), (-0.42 * L, -0.4 * L, -0.38 * L)
    whole = Box((-L, -L, -L), (L, L, L))
    pts = torch.tensor([[-0.45 * L, -0.45 * L, 0.0], [0.47 * L, 0.0, -0.46 * L]], dtype=torch.float64)
    v = torch.tensor([[-0.5 * L, -0.5 * L, -0.5 * L], [-0.2 * L, -0.5 * L, -0.5 * L],
                      [-0.5 * L, -0.2 * L, -0.5 * L]], dtype=torch.float64)
    return {
        "box_sphere": CutSpec(requests=[LevelRequest(Box(lo, hi), depth - 1),
                                        LevelRequest(Sphere((0.45 * L,) * 3, 0.04 * L), depth)], epsilon=eps),
        "points": CutSpec(requests=[LevelRequest(PointSet(pts), depth)], epsilon=eps),
        "points_dilate": CutSpec(requests=[LevelRequest(PointSet(pts[:1]), depth - 1, dilate=0.05 * L)],
                                 epsilon=eps),
        "patch": CutSpec(requests=[LevelRequest(SurfacePatch(v, torch.tensor([[0, 1, 2]])), depth)], epsilon=eps),
        "mask": CutSpec(requests=[LevelRequest(CellMask(torch.tensor([0, 511]), 3), depth - 1)], epsilon=eps),
        "defaults": CutSpec(default_inside=2, default_outside=2, epsilon=eps),
        "defaults_mixed": CutSpec(default_inside=3, default_outside=1, epsilon=eps),
        "max_inside": CutSpec(requests=[LevelRequest(whole, 3, mode="max", on="inside")], epsilon=eps),
        "min_beats_max": CutSpec(requests=[LevelRequest(whole, 4, mode="max", on="outside"),
                                           LevelRequest(Sphere((0.45 * L,) * 3, 0.01 * L), depth - 1,
                                                        on="outside")], epsilon=eps),
        "on_band": CutSpec(requests=[LevelRequest(Box(lo, (0.0, 0.0, 0.0)), depth, on="band")], epsilon=eps),
        "on_cross": CutSpec(requests=[LevelRequest(whole, depth - 2, on="cross")], epsilon=eps),
        "mask_max": CutSpec(requests=[LevelRequest(CellMask(torch.tensor([3, 4, 200]), 3), 3, mode="max",
                                                   on="outside")], epsilon=eps),
        "eta": CutSpec(eta_tol=0.0),
        "eta_mid": CutSpec(eta_tol=1e-3, default_inside=2, epsilon=eps),
        "no_topology": CutSpec(default_inside=1, default_outside=1, keep_topology=False, epsilon=eps),
        "trim": CutSpec(default_inside=3, epsilon=eps, trim=TrimSpec(eps)),
        "clip": CutSpec(default_outside=2, epsilon=eps, clip_bbox=((-0.3 * L,) * 3, (0.3 * L,) * 3)),
    }


_CUT_FIELDS = ("node_keys", "elements", "elem_level", "elem_code", "edge_hanging", "face_hanging", "node_sdf",
               "keep_elem")


def _assert_same_cut(a, b, what):
    for f in _CUT_FIELDS:
        x, y = getattr(a, f), getattr(b, f)
        if x is None or y is None:
            assert x is None and y is None, (what, f)
            continue
        assert x.dtype == y.dtype and torch.equal(x, y), (what, f)


def _dense_vs_host(names, depth, device, monkeypatch):
    n = 0
    for name in names:
        eps = _eps(name, depth)
        L = C1A._octree_input(name, depth)[2]
        for case, spec in _dense_cases(name, depth, eps, L).items():
            hier = _hier(name, depth, device=device)
            hier_h = _hier(name, depth, device=device)
            assert OC.dense_supported(hier, spec)
            try:
                host_err = None
                with monkeypatch.context() as m:
                    m.setattr(OC, "dense_supported", lambda *a: False)
                    host = build_cut(hier_h, spec)
            except (ValueError, MissingCellsError) as e:
                host_err = e
            if host_err is not None:
                with pytest.raises(type(host_err)):
                    build_cut(hier, spec)
                continue
            calls = []
            real = OC._dense_leaves
            with monkeypatch.context() as m:
                m.setattr(OC, "_dense_leaves", lambda h, s: calls.append(1) or real(h, s))
                dense = build_cut(hier, spec)
            assert calls, (name, case)
            _assert_same_cut(dense, host, (name, case))
            n += 1
    return n


def test_dense_builder_equals_host_loops(monkeypatch):
    """``build_cut``'s split sets by the Warp kernels on dense masks give the
    host loops' cut bit for bit, for every kind of request, class filter,
    default, eta and topology rule, with clipping and trimming; a spec the
    host rejects is rejected (band coarsening), and a cut that grows the
    hierarchy takes the host loops (the same cut)."""
    n = _dense_vs_host(["sphere", "bunny", "torus"], 6, "cpu", monkeypatch)
    assert n >= 30
    # growth: the kernels report it and the host loops grow the hierarchy
    depth = 7
    L = C1A._octree_input("sphere", depth)[2]
    spec = CutSpec(requests=[LevelRequest(Sphere((0.0, 0.0, 0.0), 0.01 * L), 6, on="inside")],
                   epsilon=_eps("sphere", depth))
    hier = _hier("sphere", depth)
    out = []
    real = OC._dense_leaves
    monkeypatch.setattr(OC, "_dense_leaves", lambda h, s: out.append(real(h, s)) or out[-1])
    grown = build_cut(hier, spec)
    assert out == [None]
    monkeypatch.undo()
    with monkeypatch.context() as m:
        m.setattr(OC, "dense_supported", lambda *a: False)
        host = build_cut(_hier("sphere", depth), spec)
    _assert_same_cut(grown, host, "growth")
    # the request-level checks of the host path
    with pytest.raises(ValueError, match="finer than the depth"):
        build_cut(_hier("sphere", 6), CutSpec(requests=[LevelRequest(Box((0,) * 3, (1,) * 3), 7)],
                                             epsilon=_eps("sphere", 6)))


@pytest.mark.gpu
@pytest.mark.skipif(not os.environ.get("MF_RUN_GPU"), reason="GPU: set MF_RUN_GPU=1 and use the GPU gate")
def test_dense_builder_equals_host_loops_gpu(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    assert _dense_vs_host(["sphere", "bunny"], 7, "cuda", monkeypatch) >= 20


# ---------------------------------------------------------------------------
# Deltas
# ---------------------------------------------------------------------------
def test_cut_delta_and_update_cut():
    depth = 6
    hier = _hier("bunny", depth)
    old = build_cut(hier)
    L = old.frame.domain_length
    spec = CutSpec(requests=[LevelRequest(Box((-0.5 * L,) * 3, (-0.35 * L,) * 3), 6)], epsilon=_eps("bunny", depth))
    new, d = update_cut(old, hier, spec)
    fresh = build_cut(hier, spec)
    C1A._assert_identical(_arrays(new), _arrays(fresh))
    assert not d.unchanged and 0 < d.churn() < 0.2
    # maps are consistent with the keys
    m = d.elem_new2old >= 0
    assert torch.equal(new.leaf_keys[m], old.leaf_keys[d.elem_new2old[m]])
    m = d.node_old2new >= 0
    assert torch.equal(old.node_keys[m], new.node_keys[d.node_old2new[m]])
    assert torch.equal(torch.nonzero(d.elem_new2old < 0).squeeze(1), d.added)
    # dirty leaves: the added ones and every leaf touching one
    assert set(d.added.tolist()) <= set(d.dirty_leaves.tolist())
    touched = torch.zeros(new.n_nodes, dtype=torch.bool)
    touched[new.elements[d.added].reshape(-1)] = True
    assert torch.equal(torch.nonzero(touched[new.elements].any(1)).squeeze(1), d.dirty_leaves)
    same = cut_delta(old, old)
    assert same.unchanged and same.dirty_leaves.numel() == 0


# ---------------------------------------------------------------------------
# Timing (GPU)
# ---------------------------------------------------------------------------
def _gpu_time(fn, reps=7):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.skipif(not os.environ.get("MF_RUN_GPU"), reason="timing: set MF_RUN_GPU=1 and use the GPU gate")
def test_timing_depth8():
    """Median over the six geometries of the median build time at depth 8:
    legacy request <= 20 ms (plan C1c); a region cut is reported."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    legacy, region = [], []
    for name in GEOMETRIES:
        eps = _eps(name, 8)
        hier = _hier(name, 8, device="cuda", epsilon=eps)
        legacy.append(_gpu_time(lambda: build_cut(hier)))
        spec = CutSpec(default_inside=3, default_outside=3, epsilon=eps)
        region.append(_gpu_time(lambda: build_cut(hier, spec)))
    print(f"legacy ms {[round(1e3 * t, 2) for t in legacy]}; region ms {[round(1e3 * t, 2) for t in region]}")
    assert statistics.median(legacy) <= 0.020


def _remesh_shape_opt(tmp_path, tag, request):
    """A remeshing ShapeOptTrimmed (beam, depth 4 / init 2, CPU) after one
    solve and one outer remesh."""
    import trimesh
    import warp as wp
    from core.shape_opt import ShapeOptTrimmed

    lo, hi = (-1.0, -0.5, -0.5), (1.0, 0.5, 0.5)
    box = trimesh.creation.box(extents=(1.5, 0.5, 0.5)).subdivide().subdivide()
    h = 0.125
    ov = {
        "device": "cpu",
        "remeshing": True,
        "remesh_octree_depth": 4,
        "remesh_init_octree_depth": 2,
        "remeshing_trimesh": {"mesh": box, "mesh_center": (0.0, 0.0, 0.0), "h_target": h,
                              "clip_bbox": (lo, hi)},
        "phase_field_epsilon": 0.5 * h,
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
        "optimizer": "gd",
        "output_per_step": 0,
        "output_root": str(tmp_path / tag),
        "dirichlet_bcs_dict": {lambda x, y, z: torch.isclose(x, torch.full_like(x, -0.75)): 0.0},
        "neumann_bcs_dict": {lambda x, y, z: torch.isclose(x, torch.full_like(x, 0.75)): (0.0, -0.001, 0.0)},
    }
    if request is not None:
        ov["octree_cut_request"] = request
    s = ShapeOptTrimmed("configs.config_nitsche_example", override_params=ov)
    s.step()
    sdf = wp.to_torch(s.e.dof_values)
    x = s._prev_octree_nodes.to(sdf.device, torch.float64)
    sdf += (0.02 * torch.sin(3.0 * x[:, 0])).to(sdf.dtype)
    s._post_optimizer_step(0)
    return s


class _SpyCutSpec(CutSpec):
    """The legacy request, counting the producers that apply it."""

    calls = 0

    def apply_to(self, octree, **kw):
        type(self).calls += 1
        return super().apply_to(octree, **kw)


def test_shape_opt_remesh_with_cut_request(tmp_path):
    """ShapeOptTrimmed passes ``octree_cut_request`` to both outer-octree
    builders (the initial one and the per-iteration remesh); the legacy
    request gives today's meshes, and the inner solver does not get it."""
    a = _remesh_shape_opt(tmp_path, "none", None)
    _SpyCutSpec.calls = 0
    b = _remesh_shape_opt(tmp_path, "legacy", _SpyCutSpec())
    assert _SpyCutSpec.calls == 2
    assert torch.equal(a._prev_octree_nodes, b._prev_octree_nodes)
    assert torch.equal(a._prev_octree_elements, b._prev_octree_elements)
    assert "octree_cut_request" not in b._inner_override
