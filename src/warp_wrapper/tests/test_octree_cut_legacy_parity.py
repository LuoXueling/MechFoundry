"""Stage C1a: the keyed leaf mesher reproduces the dense-table sdf2octree.

For six geometries (sphere, box, torus, bunny, beam, cylinder, as in Probe A)
at depths 5-8, the octree inputs ``(grid_sdf, existing_anchors)`` come from
today's CPU extractor (``trimesh_to_sdf``).  Three paths must agree bit for
bit, dtypes included:

* ``_legacy_sdf2octree``: a frozen copy of sdf2octree as it was before C1a
  (dense ``(2^D+1)^3`` int64 lookup table);
* ``sdf2octree`` from ``triposg_wrapper/utils.py`` (now keyed);
* ``leaves_to_mesh`` + ``OctreeCut.positions("f32")``.

Since C1d, node positions are the float64 lattice positions rounded once to
float32 (``LatticeFrame.positions``) instead of the frozen copy's float32
expression; ``_modern`` swaps them into the reference after checking that the
two differ by at most two float32 ulps of the cube's half-side.  Everything else is compared with the
frozen copy unchanged.

The file also tests the legacy adapter (frame inference, producer frames,
physical scaling, clipped and trimmed meshes), ``clamp_cut`` (against the
legacy mesher run on the clamped level array) and ``locate``.

CPU only.  Depth-8 cases are marked ``slow`` and skipped unless selected
with ``-m slow`` or ``MF_RUN_SLOW=1``.

    conda activate mechfoundry-warp117
    cd src/warp_wrapper
    CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_octree_cut_legacy_parity.py -q
    CUDA_VISIBLE_DEVICES="" MF_RUN_SLOW=1 python -m pytest tests/test_octree_cut_legacy_parity.py -q
"""

import functools
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent  # src/warp_wrapper
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.octree_cut import (  # noqa: E402
    OctreeCut,
    check_cut_invariants,
    clamp_cut,
    leaves_from_dense,
    leaves_to_mesh,
    locate,
)
from core.octree_keys import LatticeFrame, node_key  # noqa: E402

PROJECT_SRC = ROOT_DIR.parent  # src/
REPO_ROOT = PROJECT_SRC.parent
GEOMETRIES = ("sphere", "box", "torus", "bunny", "beam", "cylinder")
INIT_DEPTH = 4


# ---------------------------------------------------------------------------
# Frozen reference: sdf2octree as of commit 4210f78 (dense lookup table).
# ---------------------------------------------------------------------------
def _legacy_sdf2octree(cell_tensor, sdf_tensor, domain_length=1.0):
    device = cell_tensor.device
    active_mask = cell_tensor > 0
    anchors = torch.nonzero(active_mask)
    levels = cell_tensor[active_mask]
    depth = int(np.log2(cell_tensor.shape[0]))
    scales = 2 ** (depth - levels)
    offsets = torch.tensor(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        device=device,
        dtype=torch.long,
    )
    scaled_offsets = offsets.unsqueeze(0) * scales.view(-1, 1, 1)
    element_corners = anchors.unsqueeze(1) + scaled_offsets
    flat_corners = element_corners.reshape(-1, 3)
    unique_grid_coords, inverse_indices = torch.unique(flat_corners, dim=0, return_inverse=True)
    elements = inverse_indices.reshape(-1, 8)
    spacing = domain_length / (2**depth)
    nodes = unique_grid_coords.float() * spacing - domain_length / 2
    i, j, k = unique_grid_coords[:, 0], unique_grid_coords[:, 1], unique_grid_coords[:, 2]
    node_sdf = sdf_tensor[i, j, k]
    grid_size = 2**depth + 1
    node_lookup = torch.full((grid_size, grid_size, grid_size), -1, device=device, dtype=torch.long)
    node_lookup[i, j, k] = torch.arange(len(unique_grid_coords), device=device)
    hex_edges = torch.tensor(
        [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]],
        device=device,
        dtype=torch.long,
    )
    ep1 = element_corners[:, hex_edges[:, 0], :]
    ep2 = element_corners[:, hex_edges[:, 1], :]
    mid_sum = ep1 + ep2
    is_even = (mid_sum % 2 == 0).all(dim=-1)
    edge_mids = (mid_sum // 2).clamp(0, 2**depth)
    flat_em = edge_mids.reshape(-1, 3)
    mid_nidx = node_lookup[flat_em[:, 0], flat_em[:, 1], flat_em[:, 2]].reshape(-1, 12)
    flat_ep1 = ep1.reshape(-1, 3)
    flat_ep2 = ep2.reshape(-1, 3)
    ep1_nidx = node_lookup[flat_ep1[:, 0], flat_ep1[:, 1], flat_ep1[:, 2]].reshape(-1, 12)
    ep2_nidx = node_lookup[flat_ep2[:, 0], flat_ep2[:, 1], flat_ep2[:, 2]].reshape(-1, 12)
    edge_hang_mask = is_even & (mid_nidx >= 0)
    if edge_hang_mask.any():
        hang_idx = mid_nidx[edge_hang_mask]
        nbrs = torch.stack([ep1_nidx[edge_hang_mask], ep2_nidx[edge_hang_mask]], dim=1)
        nbrs, _ = nbrs.sort(dim=1)
        edge_hanging = torch.unique(torch.cat([hang_idx.unsqueeze(1), nbrs], dim=1), dim=0)
    else:
        edge_hanging = torch.empty((0, 3), device=device, dtype=torch.long)
    hex_faces = torch.tensor(
        [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]],
        device=device,
        dtype=torch.long,
    )
    fc = element_corners[:, hex_faces.reshape(-1), :].reshape(-1, 6, 4, 3)
    fc_sum = fc.sum(dim=2)
    is_div4 = (fc_sum % 4 == 0).all(dim=-1)
    face_ctrs = (fc_sum // 4).clamp(0, 2**depth)
    flat_fc = face_ctrs.reshape(-1, 3)
    fc_nidx = node_lookup[flat_fc[:, 0], flat_fc[:, 1], flat_fc[:, 2]].reshape(-1, 6)
    flat_fcc = fc.reshape(-1, 3)
    fcc_nidx = node_lookup[flat_fcc[:, 0], flat_fcc[:, 1], flat_fcc[:, 2]].reshape(-1, 6, 4)
    face_hang_mask = is_div4 & (fc_nidx >= 0)
    if face_hang_mask.any():
        fh_nbrs, _ = fcc_nidx[face_hang_mask].sort(dim=1)
        face_hanging = torch.unique(
            torch.cat([fc_nidx[face_hang_mask].unsqueeze(1), fh_nbrs], dim=1), dim=0
        )
    else:
        face_hanging = torch.empty((0, 5), device=device, dtype=torch.long)
    return nodes, node_sdf, elements, edge_hanging, face_hanging


# ---------------------------------------------------------------------------
# Loading project modules (same convention as test_nitsche.py)
# ---------------------------------------------------------------------------
def _load_source_module(name, path, strip_relative=False, inject=None):
    source = path.read_text()
    if strip_relative:
        source = "\n".join(
            "pass  # skipped relative import" if line.strip().startswith("from .") else line
            for line in source.split("\n")
        )
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    if inject:
        mod.__dict__.update(inject)
    exec(compile(source, str(path), "exec"), mod.__dict__)
    return mod


@functools.lru_cache(maxsize=None)
def _modules():
    he = _load_source_module("_c1a_he", PROJECT_SRC / "triposg_wrapper" / "hierarchical_extraction.py")
    utils = _load_source_module(
        "_c1a_utils", PROJECT_SRC / "triposg_wrapper" / "utils.py", strip_relative=True
    )
    ts = _load_source_module(
        "_c1a_trimesh_sdf",
        PROJECT_SRC / "triposg_wrapper" / "trimesh_sdf.py",
        strip_relative=True,
        inject={"hierarchical_extraction": he.hierarchical_extraction},
    )
    return utils, ts


def _bunny():
    import trimesh

    pymeshlab = pytest.importorskip("pymeshlab")
    src = REPO_ROOT / "examples/analysis/bunny_nitsche/assets/bunny10k_textured.obj"
    if not src.exists():
        pytest.skip("bunny asset missing")
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(os.fspath(src))
    ms.meshing_remove_duplicate_vertices()
    try:
        ms.meshing_repair_non_manifold_edges()
    except Exception:
        pass
    ms.meshing_close_holes(maxholesize=100000, selfintersection=False)
    pm = ms.current_mesh()
    m = trimesh.Trimesh(vertices=pm.vertex_matrix(), faces=pm.face_matrix(), process=False)
    trimesh.repair.fix_normals(m)
    v = m.vertices.copy()[:, [0, 2, 1]]
    v -= 0.5 * (v.min(0) + v.max(0))
    v *= 1.0 / np.max(v.max(0) - v.min(0))
    m2 = trimesh.Trimesh(vertices=v, faces=m.faces, process=False)
    m2 = m2.subdivide_loop(iterations=2)
    trimesh.smoothing.filter_taubin(m2, lamb=0.5, nu=-0.53, iterations=12)
    lo, hi = m2.bounds
    return m2, 0.5 * 1.16 * float(np.max(hi - lo))  # bunny_nitsche's cube half-side


@functools.lru_cache(maxsize=None)
def _mesh(name):
    import trimesh

    if name == "sphere":
        return trimesh.creation.icosphere(subdivisions=4, radius=0.5), 1.0
    if name == "box":
        return trimesh.creation.box(extents=(1.5, 0.5, 0.5)), 1.0
    if name == "torus":
        return trimesh.creation.torus(
            major_radius=0.5, minor_radius=0.2, major_sections=96, minor_sections=48
        ), 1.0
    if name == "bunny":
        return _bunny()
    if name == "beam":
        return trimesh.creation.box(extents=[1.75, 0.4375, 0.4375]), 1.0
    if name == "cylinder":
        m = trimesh.creation.cylinder(radius=1.0, height=1.0, sections=96)
        m.apply_scale(0.6)
        return m, 1.0
    raise ValueError(name)


@functools.lru_cache(maxsize=None)
def _octree_input(name, depth):
    """(grid_sdf, existing_anchors, domain_length) from today's CPU extractor."""
    _, ts = _modules()
    mesh, half = _mesh(name)
    grid_sdf, anchors = ts.trimesh_to_sdf(
        mesh, (-half, -half, -half, half, half, half), INIT_DEPTH, depth, "cpu"
    )
    return grid_sdf, anchors, 2.0 * half


def _modern(want, L, depth):
    """The frozen reference with C1d's node positions (checked to be within
    two float32 ulps of L/2 of the replaced expression)."""
    fr = LatticeFrame.centered_cube(L, depth)
    ijk, _ = fr.ijk_from_positions(want[0])
    new = fr.positions(ijk).float()
    ulp = torch.finfo(torch.float32).eps * new.double().abs().clamp(min=L / 2)
    assert bool(((new.double() - want[0].double()).abs() <= 2 * ulp).all())
    return (new,) + tuple(want[1:])


def _cut(name, depth):
    grid_sdf, anchors, L = _octree_input(name, depth)
    codes, levels = leaves_from_dense(anchors)
    return leaves_to_mesh(codes, levels, depth, LatticeFrame.centered_cube(L, depth), grid_sdf)


def _assert_identical(got, want, labels=("nodes", "node_sdf", "elements", "edge_hanging", "face_hanging")):
    for lab, a, b in zip(labels, got, want):
        assert a.dtype == b.dtype, f"{lab}: dtype {a.dtype} != {b.dtype}"
        assert a.shape == b.shape, f"{lab}: shape {tuple(a.shape)} != {tuple(b.shape)}"
        assert torch.equal(a, b), f"{lab}: values differ"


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


PARITY_CASES = [(g, d) for g in GEOMETRIES for d in (5, 6, 7)] + [_slow(g, 8) for g in GEOMETRIES]


# ---------------------------------------------------------------------------
# Parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name,depth", PARITY_CASES)
def test_parity_with_legacy_sdf2octree(name, depth):
    utils, _ = _modules()
    grid_sdf, anchors, L = _octree_input(name, depth)
    want = _modern(_legacy_sdf2octree(anchors, grid_sdf, L), L, depth)

    # sdf2octree itself (keyed implementation)
    _assert_identical(utils.sdf2octree(anchors, grid_sdf, L), want)

    # leaves_to_mesh from Morton-coded leaves, legacy float32 positions
    cut = _cut(name, depth)
    got = (cut.positions("f32"), cut.node_sdf, cut.elements, cut.edge_hanging, cut.face_hanging)
    _assert_identical(got, want)
    assert cut.elem_level.dtype == torch.int8
    assert torch.equal(cut.elem_level.long(), anchors[anchors > 0].long())

    # the same leaves in a shuffled order give the same mesh
    perm = torch.randperm(cut.n_elems, generator=torch.Generator().manual_seed(depth))
    cut2 = leaves_to_mesh(cut.elem_code[perm], cut.elem_level[perm], depth, cut.frame, grid_sdf)
    _assert_identical(
        (cut2.node_keys, cut2.elements, cut2.edge_hanging, cut2.face_hanging),
        (cut.node_keys, cut.elements, cut.edge_hanging, cut.face_hanging),
        labels=("node_keys", "elements", "edge_hanging", "face_hanging"),
    )

    rep = check_cut_invariants(cut)
    assert rep.ok, rep.summary()


def test_no_dense_lookup_table():
    """No (2^D+1)^3 tensor is allocated by the keyed paths; the legacy one is
    caught by the same recorder (positive control)."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class _Sizes(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.numels = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for t in out if isinstance(out, (tuple, list)) else (out,):
                if isinstance(t, torch.Tensor):
                    self.numels.append(t.numel())
            return out

    depth = 6
    grid_sdf, anchors, L = _octree_input("sphere", depth)
    dense = (2**depth + 1) ** 3
    utils, _ = _modules()

    rec = _Sizes()
    with rec:
        _legacy_sdf2octree(anchors, grid_sdf, L)
    assert dense in rec.numels

    for fn in (
        lambda: utils.sdf2octree(anchors, grid_sdf, L),
        lambda: leaves_to_mesh(*leaves_from_dense(anchors), depth, None, grid_sdf),
    ):
        rec = _Sizes()
        with rec:
            fn()
        assert dense not in rec.numels
        assert max(rec.numels) < dense


# ---------------------------------------------------------------------------
# Legacy adapter
# ---------------------------------------------------------------------------
def _compact(d, keep_elem):
    """Remove elements and compact nodes in ascending order, as clipping and
    trimming do; keep hanging rows whose nodes all survive."""
    el = d["elements"][keep_elem]
    used = torch.unique(el)
    remap = torch.full((d["nodes"].shape[0],), -1, dtype=torch.long)
    remap[used] = torch.arange(used.numel())
    out = {"nodes": d["nodes"][used], "elements": remap[el], "sdf": d["sdf"][used]}
    for k in ("edge_hanging", "face_hanging"):
        if k in d:
            r = remap[d[k]]
            out[k] = r[(r >= 0).all(dim=1)]
    return out, used


@pytest.mark.parametrize("name", GEOMETRIES)
def test_legacy_adapter(name):
    depth = 6
    cut = _cut(name, depth)
    _, _, L = _octree_input(name, depth)
    d = cut.to_octree_dict()

    def same_ids(c, ref_keys, ref_levels, ref_codes):
        assert torch.equal(c.node_keys, ref_keys)
        assert torch.equal(c.elem_level, ref_levels)
        assert torch.equal(c.elem_code, ref_codes)

    # inferred frame (sdf2octree output alone)
    c = OctreeCut.from_octree_dict(d)
    assert c.frame_source == "inferred" and c.depth == depth
    same_ids(c, cut.node_keys, cut.elem_level, cut.elem_code)
    assert torch.equal(c.edge_hanging, cut.edge_hanging) and torch.equal(c.face_hanging, cut.face_hanging)
    assert torch.allclose(c.positions("f64"), cut.positions("f64"), rtol=0, atol=1e-6)

    # producer frame (trimesh_to_octree records octree_depth and domain_length)
    dp = dict(d, octree_depth=depth, domain_length=L)
    c = OctreeCut.from_octree_dict(dp)
    assert c.frame_source == "producer" and c.frame == cut.frame
    same_ids(c, cut.node_keys, cut.elem_level, cut.elem_code)
    assert torch.equal(c.positions("f32"), d["nodes"])

    # nodes scaled to physical space: the stale producer frame is rejected
    sc = torch.tensor([1.75, 0.4375, 0.9], dtype=torch.float64)
    gm = torch.tensor([-0.4, -0.1, -0.25], dtype=torch.float64)
    dphys = dict(dp, nodes=(d["nodes"].double() - gm) * sc)
    c = OctreeCut.from_octree_dict(dphys)
    assert c.frame_source == "inferred"
    same_ids(c, cut.node_keys, cut.elem_level, cut.elem_code)
    c = OctreeCut.from_octree_dict(dphys, frame=cut.frame.scaled(sc, gm))
    assert c.frame_source == "given"
    same_ids(c, cut.node_keys, cut.elem_level, cut.elem_code)
    with pytest.raises(ValueError):  # a wrong explicit frame raises
        OctreeCut.from_octree_dict(dphys, frame=cut.frame)

    # clipped to a box that is not aligned with the coarse cells
    anc = cut.elem_anchor
    n = 1 << depth
    box = (anc >= torch.tensor([n // 4 + 2, 0, 3])).all(1) & (anc < torch.tensor([n, 3 * n // 4, n])).all(1)
    dc, used = _compact(d, box)
    c = OctreeCut.from_octree_dict(dc, frame=cut.frame)
    same_ids(c, cut.node_keys[used], cut.elem_level[box], cut.elem_code[box])
    c = OctreeCut.from_octree_dict(dc)
    assert torch.equal(c.elem_level - (c.depth - depth), cut.elem_level[box])
    # an inferred frame of a clipped mesh is unique only up to a shift by a
    # multiple of the coarsest leaf size
    shift = c.node_ijk - cut.node_ijk[used] * (1 << (c.depth - depth))
    assert (shift == shift[0]).all()
    coarsest = 1 << (depth - int(cut.elem_level[box].min()))
    assert bool((shift[0] % coarsest == 0).all())

    # trimmed (exterior elements removed, as _trim_exterior_elements does)
    sdf_e = d["sdf"].float()[d["elements"]]
    inside = (sdf_e < 0).any(dim=1)
    dt, used = _compact(d, inside)
    c = OctreeCut.from_octree_dict(dt, frame=cut.frame)
    same_ids(c, cut.node_keys[used], cut.elem_level[inside], cut.elem_code[inside])
    rep = check_cut_invariants(c, require_coverage=False)
    assert rep.ok, rep.summary()
    assert not check_cut_invariants(c).coverage_ok

    # to_octree_dict extras; the reference survives deepcopy as itself
    import copy

    dk = cut.to_octree_dict(include_keys=True, sdf_key="node_sdf")
    assert dk["octree_cut"].cut is cut and copy.deepcopy(dk)["octree_cut"] is dk["octree_cut"]
    assert torch.equal(dk["node_keys"], cut.node_keys) and "sdf" not in dk


def test_adapter_rejects_inconsistent_meshes():
    cut = _cut("sphere", 5)
    d = cut.to_octree_dict()
    bad = dict(d, nodes=d["nodes"].flip(0))  # not in key order
    with pytest.raises(ValueError):
        OctreeCut.from_octree_dict(bad, frame=cut.frame)
    # a non-cubic element: no origin passes
    nodes = d["nodes"].clone()
    nodes[cut.elements[0, 6], 0] += 0.5 * cut.frame.spacing[0]
    with pytest.raises(ValueError):
        OctreeCut.from_octree_dict(dict(d, nodes=nodes))


# ---------------------------------------------------------------------------
# Clamp
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name,depth", [(g, 6) for g in GEOMETRIES] + [("bunny", 7), _slow("bunny", 8)])
def test_clamp_matches_legacy_on_clamped_level_array(name, depth):
    grid_sdf, anchors, L = _octree_input(name, depth)
    cut = _cut(name, depth)
    nz = torch.nonzero(anchors > 0)
    lv = anchors[anchors > 0].long()
    prev = cut
    for level in range(depth - 1, INIT_DEPTH - 1, -1):
        cc = clamp_cut(cut, level)
        # reference: legacy mesher on the dense level array of the clamped leaves
        s = 1 << (depth - level)
        fine = lv > level
        a = torch.where(fine.unsqueeze(1), (nz // s) * s, nz)
        dense = torch.zeros_like(anchors)
        dense[a[:, 0], a[:, 1], a[:, 2]] = torch.minimum(lv, torch.tensor(level)).to(anchors.dtype)
        want = _modern(_legacy_sdf2octree(dense, grid_sdf, L), L, depth)
        got = (cc.positions("f32"), cc.node_sdf, cc.elements, cc.edge_hanging, cc.face_hanging)
        _assert_identical(got, want)
        assert int(cc.elem_level.max()) <= level
        rep = check_cut_invariants(cc)
        assert rep.ok, f"level {level}: {rep.summary()}"
        # clamping is a semigroup: clamp(clamp(c, l+1), l) == clamp(c, l)
        c2 = clamp_cut(prev, level)
        assert torch.equal(c2.node_keys, cc.node_keys) and torch.equal(c2.elements, cc.elements)
        prev = cc


def test_clamp_keep_mask():
    cut = _cut("sphere", 6)
    keep = (cut.node_sdf.float()[cut.elements] < 0).any(dim=1)
    cut.keep_elem = keep
    cc = clamp_cut(cut, 5)
    # a coarse cell is active iff one of its descendants is active
    kids = locate(cc, cut.frame.positions(cut.elem_anchor) + 0.5 * torch.tensor(cut.frame.spacing, dtype=torch.float64))[0]
    want = torch.zeros(cc.n_elems, dtype=torch.bool)
    want[kids[keep]] = True
    assert torch.equal(cc.keep_elem, want)


# ---------------------------------------------------------------------------
# Locate
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["bunny", "torus"])
def test_locate(name):
    depth = 5
    cut = _cut(name, depth)
    fr = cut.frame
    g = torch.Generator().manual_seed(3)
    half = 0.5 * fr.domain_length
    pts = (torch.rand(20000, 3, generator=g, dtype=torch.float64) * 2 - 1) * half
    idx, ref = locate(cut, pts)
    assert (idx >= 0).all()
    pos = cut.positions("f64")
    lo, hi = pos[cut.elements[:, 0]], pos[cut.elements[:, 6]]
    # brute force: the unique element whose half-open box holds the point
    inside = ((pts[:, None, :] >= lo[None]) & (pts[:, None, :] < hi[None])).all(-1)
    assert (inside.sum(1) == 1).all()
    assert torch.equal(idx, inside.float().argmax(1))
    assert float(ref.min()) >= 0 and float(ref.max()) < 1
    rec = lo[idx] + ref * (hi[idx] - lo[idx])
    assert float((rec - pts).abs().max()) < 1e-12

    # every node is located in an element whose closed box holds it (a
    # hanging node lands in the coarse element it hangs on); points outside
    # the cube are not located
    idx_n, ref_n = locate(cut, pos)
    assert (idx_n >= 0).all()
    assert float(ref_n.min()) >= 0 and float(ref_n.max()) <= 1
    slaves = torch.cat([cut.edge_hanging[:, 0], cut.face_hanging[:, 0]])
    corner = cut.elements[idx_n].eq(torch.arange(cut.n_nodes)[:, None]).any(1)
    assert corner[~torch.isin(torch.arange(cut.n_nodes), slaves)].all()
    out = torch.tensor([[2 * half, 0, 0], [0, -1.01 * half, 0]], dtype=torch.float64)
    assert (locate(cut, out)[0] == -1).all()
    # lattice coordinates give the same answer
    idx_l, _ = locate(cut, fr.to_lattice(pts), coords="lattice")
    assert torch.equal(idx_l, idx)

    # holes of a trimmed cut return -1
    keep = (cut.node_sdf.float()[cut.elements] < 0).any(dim=1)
    dt, _ = _compact(cut.to_octree_dict(), keep)
    ct = OctreeCut.from_octree_dict(dt, frame=fr)
    it, _ = locate(ct, pts)
    assert torch.equal(it >= 0, keep[idx])
    kept_ids = torch.nonzero(keep).squeeze(1)
    assert torch.equal(kept_ids[it[it >= 0]], idx[it >= 0])


def test_node_keys_are_frame_keys():
    cut = _cut("beam", 5)
    ijk, _ = cut.frame.ijk_from_positions(cut.positions("f32"))
    assert torch.equal(node_key(ijk, 5), cut.node_keys)
