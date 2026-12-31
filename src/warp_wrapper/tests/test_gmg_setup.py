"""Stage gmgsetup: the vectorized GMG topology set-up equals the loop version.

The per-direction and per-corner Python loops of ``GMGHierarchy.setup_topology``
(``_neighbor_finer``, ``_parents_touching_finer`` and the corner loops of the
two prolongation builders) were replaced by batched torch probes and Warp
kernels, and the family ``unique`` over ``(level, code)`` rows by a ``unique``
over one packed key.  This is a refactor: the hierarchy must be bit identical.  The loop
versions are kept below as references, and every check compares a hierarchy
built with them (patched into ``core.gmg``) against the production one:
levels (cuts, masks, coarsening rule), the scalar transfer chains, ``P`` and
``R`` (pattern and values, both precisions), the coarse patterns and, where a
matrix is at hand, the Galerkin coarse operators.

Meshes: the GMG unit-test boxes (uniform, graded toward a face, edge and
corner), randomly graded and shell-graded cuts that need family merges, and
the same trimmed to a ball (partial families, which exercise
``_parents_touching_finer``).  CPU only by default.  The shape-optimization
bench meshes (inner meshes dumped by C6c, depths 6-8) run on the GPU when
``MF_GMG_SETUP_MESHES`` names them (a glob) and ``MF_RUN_GPU=1``:

    conda activate mechfoundry-warp117
    cd src/warp_wrapper
    python -m pytest tests/test_gmg_setup.py -q
    MF_RUN_GPU=1 MF_GMG_SETUP_MESHES='/path/meshes/it*.pt' python -m pytest tests/test_gmg_setup.py -q -k bench
"""

import contextlib
import glob
import os
import sys
from pathlib import Path

import pytest
import torch
import warp as wp

TESTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = TESTS_DIR.parent
for p in (str(ROOT_DIR), str(TESTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

wp.config.log_level = wp.LOG_WARNING

import core.gmg as gm  # noqa: E402
from core.gmg import (  # noqa: E402
    GMGHierarchy,
    GMGOptions,
    _coalesce,
    _compact_active,
    _compose_with,
    bsr_to_torch,
    coarse_pattern,
    slave_expansion,
)
from core.octree_cut import (  # noqa: E402
    LatticeFrame,
    OctreeCut,
    SortedKeySet,
    leaves_to_mesh,
    morton_decode,
    morton_encode,
    node_key,
)
from gmg_box_problem import _box_cells, _refine, balance_leaves, box_cut, box_leaves, box_system  # noqa: E402

DEV = "cpu"


# ---------------------------------------------------------------------------
# Reference: the loop implementations of dev f518603 (verbatim but for the
# names and docstrings)
# ---------------------------------------------------------------------------


def ref_parity_prolongation_triplets(fine: OctreeCut, coarse: OctreeCut, fine_level: int):
    """Reference: ``core.gmg.parity_prolongation_triplets`` at dev f518603."""
    D = fine.depth
    s = D - int(fine_level)
    if s < 0:
        raise ValueError("fine_level deeper than the cut")
    ijk = fine.node_ijk
    if s > 0 and bool((ijk & ((1 << s) - 1)).any()):
        raise ValueError(f"fine cut has nodes off the level-{fine_level} lattice")
    u = ijk >> s
    odd = u & 1
    lo = u >> 1
    k = odd.sum(1)
    w = torch.pow(0.5, k.to(torch.float64))
    rows, cols, ws = [], [], []
    keyset = coarse.node_keyset
    for b in range(8):
        off = torch.tensor([(b >> 2) & 1, (b >> 1) & 1, b & 1], device=ijk.device)
        valid = ((off.unsqueeze(0) - odd) <= 0).all(dim=1)
        fi = torch.nonzero(valid).squeeze(1)
        v = lo[fi] + off.unsqueeze(0)
        idx = keyset.find(node_key(v << (s + 1), D))
        if bool((idx < 0).any()):
            raise ValueError(
                "a parity corner is not a coarse node; the coarse cut must be the clamp "
                "of the fine cut one level up"
            )
        rows.append(fi)
        cols.append(idx)
        ws.append(w[fi])
    rows, cols, ws = torch.cat(rows), torch.cat(cols), torch.cat(ws)
    _, er, ec, ew = slave_expansion(coarse)
    rows, cols, ws = _compose_with(rows, cols, ws, er, ec, ew, coarse.n_nodes)
    return _coalesce(rows, cols, ws, coarse.n_nodes)


def ref_neighbor_finer(cut: OctreeCut) -> torch.Tensor:
    """Reference: ``core.gmg._neighbor_finer`` at dev f518603."""
    D = cut.depth
    lv = cut.elem_level.long()
    a = cut.elem_anchor
    s = cut.elem_scale.unsqueeze(1)
    zs_all = cut.elem_zstart
    order = cut.zorder
    zs = zs_all[order]
    N = 1 << D
    bad = torch.zeros(cut.n_elems, dtype=torch.bool, device=a.device)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dy == dz == 0:
                    continue
                d = torch.tensor([dx, dy, dz], device=a.device)
                p = torch.where(d < 0, a - 1, torch.where(d > 0, a + s, a))
                ok = ((p >= 0) & (p < N)).all(dim=1)
                q = morton_encode(p.clamp(0, N - 1), D)
                pos = torch.searchsorted(zs, q, right=True) - 1
                nb = order[pos.clamp(min=0)]
                found = ok & (pos >= 0) & (q < zs_all[nb] + (torch.ones_like(q) << (3 * (D - lv[nb]))))
                bad |= found & (lv[nb] > lv)
    return bad


def ref_parents_touching_finer(cut: OctreeCut, plev: torch.Tensor, pcode: torch.Tensor) -> torch.Tensor:
    """Reference: ``core.gmg._parents_touching_finer`` at dev f518603."""
    D = cut.depth
    dev = plev.device
    lv = cut.elem_level.long()
    a = cut.elem_anchor
    s = cut.elem_scale.unsqueeze(1)
    N = 1 << D
    key_c = (plev.long() << (3 * D + 2)) | pcode.long()
    key_sorted, perm = torch.sort(key_c)
    blocked = torch.zeros(plev.numel(), dtype=torch.bool, device=dev)
    for k in torch.unique(plev).tolist():
        sel = lv >= k + 2
        if not bool(sel.any()):
            continue
        ak, sk = a[sel], s[sel]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == dy == dz == 0:
                        continue
                    d = torch.tensor([dx, dy, dz], device=dev)
                    p = torch.where(d < 0, ak - 1, torch.where(d > 0, ak + sk, ak))
                    ok = ((p >= 0) & (p < N)).all(dim=1)
                    q = morton_encode(p[ok], D) >> (3 * (D - k))
                    keys = (torch.full_like(q, k) << (3 * D + 2)) | q
                    pos = torch.searchsorted(key_sorted, keys).clamp(max=key_sorted.numel() - 1)
                    hit = key_sorted[pos] == keys
                    blocked[perm[pos[hit]]] = True
    return blocked


def ref_coarsen_families(cut: OctreeCut):
    """Reference: ``core.gmg.coarsen_families`` at dev f518603."""
    D = cut.depth
    lv = cut.elem_level.long()
    code = cut.elem_code
    has_parent = lv >= 1
    plev = lv - 1
    pcode = code >> 3
    pair = torch.stack([plev, pcode], dim=1)[has_parent]
    uniq, inv, counts = torch.unique(pair, dim=0, return_inverse=True, return_counts=True)
    ul, uc = uniq[:, 0], uniq[:, 1]
    zs_sorted = cut.elem_zstart[cut.zorder]
    pz = uc << (3 * (D - ul))
    span = torch.ones_like(pz) << (3 * (D - ul))
    lo = torch.searchsorted(zs_sorted, pz)
    hi = torch.searchsorted(zs_sorted, pz + span)
    complete = (hi - lo) == counts
    bad = ref_neighbor_finer(cut)[has_parent].to(torch.int64)
    fam_bad = torch.zeros(uniq.shape[0], dtype=torch.int64, device=code.device).index_add_(0, inv, bad)
    merge = complete & (fam_bad == 0)
    # Families with missing children (trimmed or compacted cuts): the parent
    # also covers the missing children's cells, whose neighbours the per-leaf
    # probe above never sees.  Block a parent of level k that touches any leaf
    # of level >= k + 2.
    partial = merge & (counts < 8)
    if bool(partial.any()):
        blocked = ref_parents_touching_finer(cut, ul[partial], uc[partial])
        idx = torch.nonzero(partial).squeeze(1)
        merge[idx[blocked]] = False
    if not bool(merge.any()):
        return None, None
    leaf_idx = torch.nonzero(has_parent).squeeze(1)
    merged_leaf = torch.zeros(cut.n_elems, dtype=torch.bool, device=code.device)
    merged_leaf[leaf_idx[merge[inv]]] = True
    codes = torch.cat([code[~merged_leaf], uc[merge]])
    levels = torch.cat([lv[~merged_leaf], ul[merge]])
    new = leaves_to_mesh(codes, levels, D, cut.frame)
    if cut.keep_elem is not None:
        ka = torch.zeros(uniq.shape[0], dtype=torch.int8, device=code.device)
        ka.scatter_reduce_(0, inv, cut.keep_elem[has_parent].to(torch.int8), reduce="amax")
        keep_all = torch.cat([cut.keep_elem[~merged_leaf], ka[merge].bool()])
        src_key = node_key(morton_decode(codes) * (torch.ones_like(levels) << (D - levels)).unsqueeze(1), D)
        new_key = node_key(new.elem_anchor, D)
        new.keep_elem = keep_all[SortedKeySet(src_key).find(new_key)]
        new = _compact_active(new)
    new.frame_source = cut.frame_source
    return new, (uc[merge], ul[merge])


def ref_coarse_pattern(cut: OctreeCut):
    """Reference: ``core.gmg.coarse_pattern`` before the element master sets
    (the 64 pairs of every element composed with the slave expansion)."""
    n = cut.n_nodes
    el = cut.elements.long()
    a = el.unsqueeze(2).expand(-1, 8, 8).reshape(-1)
    b = el.unsqueeze(1).expand(-1, 8, 8).reshape(-1)
    key = torch.unique(a * n + b)
    a, b = key // n, key % n
    _, er, ec, ew = slave_expansion(cut)
    one = torch.ones(a.numel(), dtype=torch.float64, device=a.device)
    a, b, w = _compose_with(a, b, one, er, ec, ew, n)
    b, a, w = _compose_with(b, a, w, er, ec, ew, n)
    ar = torch.arange(n, device=a.device)
    key = torch.unique(torch.cat([a * n + b, ar * n + ar]))
    return key // n, key % n


def _first_occurrence(x: torch.Tensor):
    """Unique values of ``x`` and the index of their first occurrence."""
    u, inv = torch.unique(x, return_inverse=True)
    idx = torch.arange(x.numel(), device=x.device)
    first = torch.full((u.numel(),), x.numel(), dtype=torch.long, device=x.device)
    first.scatter_reduce_(0, inv, idx, reduce="amin")
    return u, first


def ref_family_prolongation_triplets(fine: OctreeCut, coarse: OctreeCut, parents):
    """Reference: ``core.gmg.family_prolongation_triplets`` at dev f518603."""
    D = fine.depth
    pcode, plev = parents
    ijk = fine.node_ijk
    cidx = coarse.node_keyset.find(fine.node_keys)
    rows, cols, ws = [torch.nonzero(cidx >= 0).squeeze(1)], [cidx[cidx >= 0]], []
    ws.append(torch.ones(rows[0].numel(), dtype=torch.float64, device=ijk.device))
    # fine nodes inside merged parents: one parent per node (any is consistent)
    pscale = torch.ones_like(plev) << (D - plev)
    panchor = morton_decode(pcode) * pscale.unsqueeze(1)
    lvl = fine.elem_level.long()
    # merged parents keyed by the zstart of their first finest descendant
    # (unique: two merged parents are never nested)
    parent_set = SortedKeySet(pcode << (3 * (D - plev)))
    pos = parent_set.find((fine.elem_code >> 3) << (3 * (D - lvl + 1)))
    # disambiguate by level: a match must also have plev == lvl - 1
    in_merged = pos >= 0
    in_merged &= torch.where(in_merged, plev[pos.clamp(min=0)] == lvl - 1, in_merged)
    e = torch.nonzero(in_merged).squeeze(1)
    node = fine.elements[e].reshape(-1)
    par = pos[e].repeat_interleave(8)
    need = cidx[node] < 0
    node, par = node[need], par[need]
    node_u, first = _first_occurrence(node)
    par = par[first]
    A = panchor[par]
    S = pscale[par].unsqueeze(1)
    t2 = (ijk[node_u] - A) * 2 // S  # 0, 1 or 2 (half-steps)
    if bool(((ijk[node_u] - A) * 2 % S).any()):
        raise ValueError("fine node is not on the half lattice of its merged parent")
    for b in range(8):
        off = torch.tensor([(b >> 2) & 1, (b >> 1) & 1, b & 1], device=ijk.device)
        # weight per axis: corner 0 -> (2 - t2)/2, corner 1 -> t2/2
        wax = torch.where(off.unsqueeze(0) == 1, t2, 2 - t2).to(torch.float64) / 2.0
        w = wax.prod(dim=1)
        ok = w > 0
        key = node_key(A[ok] + off.unsqueeze(0) * S[ok], D)
        idx = coarse.node_keyset.find(key)
        if bool((idx < 0).any()):
            raise ValueError("a merged parent corner is not a coarse node")
        rows.append(node_u[ok])
        cols.append(idx)
        ws.append(w[ok])
    rows, cols, ws = torch.cat(rows), torch.cat(cols), torch.cat(ws)
    _, er, ec, ew = slave_expansion(coarse)
    rows, cols, ws = _compose_with(rows, cols, ws, er, ec, ew, coarse.n_nodes)
    return _coalesce(rows, cols, ws, coarse.n_nodes)


_REFERENCE = {
    "parity_prolongation_triplets": ref_parity_prolongation_triplets,
    "_neighbor_finer": ref_neighbor_finer,
    "_parents_touching_finer": ref_parents_touching_finer,
    "coarsen_families": ref_coarsen_families,
    "family_prolongation_triplets": ref_family_prolongation_triplets,
    "coarse_pattern": ref_coarse_pattern,
}


@contextlib.contextmanager
def reference_setup():
    """Patch the loop implementations into ``core.gmg`` (``GMGHierarchy``
    looks them up there)."""
    saved = {k: getattr(gm, k) for k in _REFERENCE}
    try:
        for k, f in _REFERENCE.items():
            setattr(gm, k, f)
        yield
    finally:
        for k, f in saved.items():
            setattr(gm, k, f)


def build_pair(cut, free, device, K=None, **opts):
    """``(production, reference)`` hierarchies on the same cut."""
    out = []
    for ctx in (contextlib.nullcontext(), reference_setup()):
        with ctx:
            h = GMGHierarchy(GMGOptions(**opts), device=device)
            h.setup_topology(cut, free)
            if K is not None:
                h.update_values(K)
        out.append(h)
    return out


def _eq(a, b, what):
    if a is None or b is None:
        assert a is None and b is None, what
        return
    assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b), what


def _bsr_eq(A, B, what):
    assert (A.nrow, A.ncol, A.block_shape) == (B.nrow, B.ncol, B.block_shape), what
    for x, y, n in zip(bsr_to_torch(A), bsr_to_torch(B), ("rows", "cols", "values")):
        _eq(x, y, f"{what} {n}")


_CUT_FIELDS = ("node_keys", "elements", "elem_level", "elem_code", "zorder", "edge_hanging", "face_hanging",
               "keep_elem")


def assert_same_hierarchy(h, r, precisions=("f64", "f32")):
    """Bit-identical levels, transfer chains, ``P``/``R`` and coarse patterns
    (and coarse operators when both hierarchies hold values)."""
    assert len(h.levels) == len(r.levels), ([lv.n for lv in h.levels], [lv.n for lv in r.levels])
    for i, (a, b) in enumerate(zip(h.levels, r.levels)):
        assert (a.level, a.n, a.n_free, a.coarsened_by, a.skipped) == (b.level, b.n, b.n_free, b.coarsened_by,
                                                                         b.skipped), i
        _eq(a.free, b.free, f"level {i} free")
        for f in _CUT_FIELDS:
            _eq(getattr(a.cut, f), getattr(b.cut, f), f"level {i} cut.{f}")
        if i + 1 < len(h.levels):
            assert len(a._chain) == len(b._chain), i
            for j, (sa, sb) in enumerate(zip(a._chain, b._chain)):
                assert sa[3:] == sb[3:], (i, j)
                for x, y, n in zip(sa[:3], sb[:3], ("rows", "cols", "weights")):
                    _eq(x, y, f"level {i} chain {j} {n}")
        if i > 0:
            for x, y, n in zip(coarse_pattern(a.cut), ref_coarse_pattern(b.cut), ("rows", "cols")):
                _eq(x, y, f"level {i} coarse pattern {n}")
    if h._values_ready and r._values_ready:
        for i, (a, b) in enumerate(zip(h.levels, r.levels)):
            _bsr_eq(a.A, b.A, f"level {i} A")
            if a.P is not None:
                _bsr_eq(a.P, b.P, f"level {i} P")
                _bsr_eq(a.R, b.R, f"level {i} R")
    for prec in precisions:
        h.build_transfers(prec)
        r.build_transfers(prec)
        for i, (a, b) in enumerate(zip(h.levels[:-1], r.levels[:-1])):
            _bsr_eq(a.P, b.P, f"{prec} level {i} P")
            _bsr_eq(a.R, b.R, f"{prec} level {i} R")
        for i, (a, b) in enumerate(zip(h.levels, r.levels)):
            _eq(a.free, b.free, f"{prec} level {i} free after transfers")


def assert_same_probes(cut):
    """The probe functions on a cut and on every family-merge step below it.
    Returns ``(#leaves with a finer neighbour, #blocked parents)`` summed."""
    n_bad = n_blocked = 0
    while cut is not None and int(cut.elem_level.max()) > 0:
        bad = gm._neighbor_finer(cut)
        _eq(bad, ref_neighbor_finer(cut), "_neighbor_finer")
        n_bad += int(bad.sum())
        # every parent cell of the cut as a candidate (not only the partial
        # families coarsen_families asks about)
        lv = cut.elem_level.long()
        has = lv >= 1
        pk = torch.unique(((lv - 1) << 40 | (cut.elem_code >> 3))[has])
        plev, pcode = pk >> 40, pk & ((1 << 40) - 1)
        blocked = gm._parents_touching_finer(cut, plev, pcode)
        _eq(blocked, ref_parents_touching_finer(cut, plev, pcode), "_parents_touching_finer")
        n_blocked += int(blocked.sum())
        new, parents = gm.coarsen_families(cut)
        ref_new, ref_parents = ref_coarsen_families(cut)
        if new is None:
            assert ref_new is None
            break
        for f in _CUT_FIELDS:
            _eq(getattr(new, f), getattr(ref_new, f), f"coarsen_families cut.{f}")
        for x, y in zip(parents, ref_parents):
            _eq(x, y, "coarsen_families parents")
        ref_rows = ref_family_prolongation_triplets(cut, new, parents)
        for x, y in zip(gm.family_prolongation_triplets(cut, new, parents), ref_rows):
            _eq(x, y, "family_prolongation_triplets")
        for x, y in zip(gm.family_prolongation_triplets(cut, new), ref_rows):
            _eq(x, y, "family_prolongation_triplets without parents")
        for x, y in zip(gm.coarse_pattern(new), ref_coarse_pattern(new)):
            _eq(x, y, "coarse_pattern")
        cut = new
    return n_bad, n_blocked


# ---------------------------------------------------------------------------
# Meshes
# ---------------------------------------------------------------------------


BOX_CASES = {
    "uniform_d4": dict(depth=4),
    "beam_d5": dict(depth=5, extent=(1.0, 0.25, 0.25)),
    "face_d5": dict(depth=5, base_level=2, toward="face", width=2.0),
    "edge_d5": dict(depth=5, base_level=2, toward="edge", width=2.0),
    "corner_d6": dict(depth=6, base_level=2, toward="corner", width=2.0),
    "corner_weak_d6": dict(depth=6, base_level=4, toward="corner", width=4.0),
}


def _random_leaves(depth, base_level, frac, seed):
    """Uniform at ``base_level``, each leaf refined with probability ``frac``
    per level, then balanced: grading in every direction."""
    g = torch.Generator().manual_seed(seed)
    codes, levels = _box_cells(base_level, (1.0, 1.0, 1.0), DEV)
    for lvl in range(base_level, depth):
        mask = (levels == lvl) & (torch.rand(codes.shape, generator=g) < frac)
        codes, levels = _refine(codes, levels, mask)
    return balance_leaves(codes, levels, depth)


def _shell_leaves(depth, base_level, radius=0.3, width=1.5):
    """Refined toward a sphere surface, like the SDF-driven cuts."""
    codes, levels = _box_cells(base_level, (1.0, 1.0, 1.0), DEV)
    n = 1 << depth
    for lvl in range(base_level, depth):
        scale = torch.ones_like(levels) << (depth - levels)
        ctr = (morton_decode(codes) * scale.unsqueeze(1)).to(torch.float64) + 0.5 * scale.unsqueeze(1)
        dist = ((ctr / n - 0.5).norm(dim=1) - radius).abs() * n
        mask = (levels == lvl) & (dist < width * scale)
        codes, levels = _refine(codes, levels, mask)
    return balance_leaves(codes, levels, depth)


def _trim(codes, levels, depth, radius=0.45):
    """Keep only leaves whose centre is inside a ball (as ``trim_exterior``)."""
    scale = torch.ones_like(levels) << (depth - levels)
    ctr = (morton_decode(codes) * scale.unsqueeze(1)).to(torch.float64) + 0.5 * scale.unsqueeze(1)
    keep = (ctr / (1 << depth) - 0.5).norm(dim=1) < radius
    return codes[keep], levels[keep]


def _mesh(codes, levels, depth):
    return leaves_to_mesh(codes, levels, depth, LatticeFrame.centered_cube(1.0, depth))


GRADED_CASES = {
    "random_d5": lambda: (_random_leaves(5, 2, 0.35, 0), 5),
    "random_d6": lambda: (_random_leaves(6, 3, 0.2, 1), 6),
    "shell_d6": lambda: (_shell_leaves(6, 2), 6),
    "trim_face_d5": lambda: (_trim(*box_leaves(5, base_level=2, toward="face", width=2.0, device=DEV), 5), 5),
    "trim_random_d5": lambda: (_trim(*_random_leaves(5, 2, 0.35, 2), 5), 5),
    "trim_shell_d6": lambda: (_trim(*_shell_leaves(6, 2), 6, radius=0.36), 6),
}


@pytest.fixture(scope="module")
def cuts():
    out = {k: box_cut(device=DEV, **v) for k, v in BOX_CASES.items()}
    for k, f in GRADED_CASES.items():
        (codes, levels), depth = f()
        out[k] = _mesh(codes, levels, depth)
    return out


@pytest.fixture(scope="module")
def systems(cuts):
    return {k: box_system(c, device=DEV, fixed_face="xmin") for k, c in cuts.items()}


ALL_CASES = list(BOX_CASES) + list(GRADED_CASES)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_probes_match_reference(cuts):
    n_bad = n_blocked = 0
    for name in ALL_CASES:
        b, k = assert_same_probes(cuts[name])
        n_bad += b
        n_blocked += k
    # both probes take both values somewhere, so the comparison is not vacuous
    assert n_bad > 0 and n_blocked > 0, (n_bad, n_blocked)


def torch_interp_rows(cut, u):
    """The torch construction of ``transfer.interp_rows``'s rows (located
    points): ``_locate_closed``, ``_trilinear_triplets``, ``_fold_slaves``,
    ``_coalesced_group``."""
    from core.transfer import _coalesced_group, _fold_slaves, _locate_closed, _slave_table, _trilinear_triplets

    elem, ref = _locate_closed(cut, u)
    found = torch.nonzero(elem >= 0).squeeze(1)
    r, c, w = _trilinear_triplets(cut, found, elem[found], ref[found])
    r, c, w = _fold_slaves(r, c, w, _slave_table(cut))
    return elem, _coalesced_group(r, c, w, cut.n_nodes)


def test_interp_rows_match_torch_rows(cuts):
    """``transfer.interp_rows`` (one Warp thread per point) gives the torch
    rows bit for bit at nodes, edge and face midpoints and cell centres of
    the finest lattice (dyadic points, also on hanging edges and faces and
    in trimmed holes), and at random dyadic points."""
    from core.transfer import interp_rows

    g = torch.Generator().manual_seed(5)
    n_hang = 0
    for name in ALL_CASES:
        cut = cuts[name]
        N = 1 << cut.depth
        pts = [cut.node_ijk.to(torch.float64)]
        a = cut.elem_anchor.to(torch.float64)
        s = cut.elem_scale.to(torch.float64).unsqueeze(1)
        for f in ((0.5, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.5, 0.5), (0.25, 0.75, 0.0)):
            pts.append(a + s * torch.tensor(f, dtype=torch.float64))
        pts.append(torch.randint(0, 4 * N + 1, (500, 3), generator=g).to(torch.float64) / 4.0)
        u = torch.cat(pts)
        rows = interp_rows(cut, u)
        elem, (r, c, w) = torch_interp_rows(cut, u)
        _eq(rows.elem, elem, f"{name} elem")
        indptr, cols, ws = rows.to_csr()
        rr = torch.repeat_interleave(torch.arange(u.shape[0]), indptr[1:] - indptr[:-1])
        _eq(rr, r, f"{name} rows")
        _eq(cols, c, f"{name} cols")
        _eq(ws, w, f"{name} weights")
        assert int(rows.err.item()) == 0
        n_hang += int(cut.edge_hanging.shape[0] + cut.face_hanging.shape[0])
    assert n_hang > 0


def test_rows_scatter_and_slave_mask_match_torch(cuts):
    """``InterpRows.to_csr`` (one kernel) gives the rows of a boolean mask
    over the padded slots and, with ``rows=True``, each entry's row;
    ``slave_mask`` is ``slave_expansion``'s mask (its triplets repeat each
    slave once per master)."""
    from core.transfer import ROW_W, interp_rows

    for name in ALL_CASES:
        cut = cuts[name]
        rows = interp_rows(cut, cut.node_ijk.to(torch.float64))
        mask = torch.arange(ROW_W).unsqueeze(0) < rows.cnt.unsqueeze(1)
        cnt = rows.cnt.long()
        for n_nnz in (None, int(cnt.sum())):
            indptr, rr, cols, ws = rows.to_csr(n_nnz, rows=True)
            _eq(indptr[1:], torch.cumsum(cnt, 0), f"{name} indptr")
            _eq(cols, rows.cols[mask], f"{name} cols")
            _eq(ws, rows.w[mask], f"{name} weights")
            _eq(rr, torch.repeat_interleave(torch.arange(cnt.numel()), cnt), f"{name} rows")
            _eq(rows.to_csr(n_nnz)[1], cols, f"{name} cols without rows")
        is_s, masters = gm.slave_mask(cut)
        s, r, c, w = slave_expansion(cut)
        _eq(is_s, s, f"{name} slave mask")
        eh, fh = cut.edge_hanging.long(), cut.face_hanging.long()
        n_keep = cut.n_nodes - eh.shape[0] - fh.shape[0]
        _eq(r[n_keep:], torch.cat([eh[:, 0].repeat_interleave(2), fh[:, 0].repeat_interleave(4)]), f"{name} slave rows")
        _eq(c[n_keep:], masters, f"{name} masters")


def test_parity_prolongation_matches_reference(cuts):
    from core.octree_cut import clamp_cut

    for name in ALL_CASES:
        F = cuts[name]
        lmax = int(F.elem_level.max())
        while lmax > 0:
            G = _compact_active(clamp_cut(F, lmax - 1))
            for x, y in zip(gm.parity_prolongation_triplets(F, G, lmax), ref_parity_prolongation_triplets(F, G, lmax)):
                _eq(x, y, f"{name} parity level {lmax}")
            F, lmax = G, lmax - 1


@pytest.mark.parametrize("name", ALL_CASES)
@pytest.mark.parametrize("coarsening", ["family", "clamp"])
def test_hierarchy_matches_reference(cuts, systems, name, coarsening):
    s = systems[name]
    h, r = build_pair(cuts[name], s["free"], DEV, K=s["K"], coarsening=coarsening, coarse_max_dofs=30)
    assert len(h.levels) >= 3
    if coarsening == "family":
        assert any(lev.coarsened_by == "family" for lev in h.levels[1:])
    assert_same_hierarchy(h, r)


@pytest.mark.parametrize("name", ["corner_weak_d6", "trim_shell_d6", "random_d6"])
def test_hierarchy_with_skipped_levels_matches_reference(cuts, systems, name):
    s = systems[name]
    h, r = build_pair(cuts[name], s["free"], DEV, coarse_max_dofs=30, skip_weak_ratio=0.6)
    assert_same_hierarchy(h, r, precisions=("f64",))


def _bench_meshes():
    pat = os.environ.get("MF_GMG_SETUP_MESHES")
    return sorted(glob.glob(pat)) if pat else []


@pytest.mark.skipif(not (os.environ.get("MF_RUN_GPU") and _bench_meshes()),
                    reason="bench meshes: set MF_RUN_GPU=1 and MF_GMG_SETUP_MESHES, use the GPU gate")
def test_bench_meshes_match_reference_gpu():
    """Inner meshes of the shape-optimization benchmarks (C6c dumps: the
    mesh dictionary plus ``_free_mask``), default GMG options."""
    for path in _bench_meshes():
        d = torch.load(path, weights_only=False)
        free = d.pop("_free_mask").cuda()
        cut = OctreeCut.from_octree_dict({k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in d.items()})
        assert_same_probes(cut)
        h, r = build_pair(cut, free, "cuda:0")
        assert_same_hierarchy(h, r)
        print(path, cut.n_elems, [lev.n for lev in h.levels])
