"""Keyed transfer of nodal fields between nearly identical octrees (stage C2).

``TransferOp`` moves any nodal field (displacement, velocity, an adjoint, a
phase field, a stack of them) from an old octree cut to a new one by a
precomputed sparse matrix ``P`` (``V_new x V_old``, CSR).  Its rows are built
from integer node keys and Morton codes, never from position comparisons:

1. **Copy** at nodes whose key exists in both cuts (one weight 1.0, so the
   value is copied bit for bit).  At merges every surviving node is shared, so
   this row type is also the *injection* of a merge.
2. **Interpolate** every other new node in the old cut: find the old leaf
   whose closure contains it (one Morton ``searchsorted`` per candidate cell)
   and write its trilinear weights.  At splits the new nodes lie on old cells,
   so any field that is trilinear on each old cell (the old finite-element
   field itself) is reproduced exactly.  Weights that land on old hanging
   slaves are folded into their masters, so the row sees only the old free
   values and gives the same result from either side of a coarse/fine face.
3. **Fill** new nodes outside the old mesh (old holes, regions trimmed before)
   with the row of the nearest assigned node (today's rule), or, with
   ``fill="extrapolate"``, with the nearest old leaf's trilinear field
   evaluated outside the leaf (exact for affine fields; see ``build``).  A
   neighbour average over the new mesh's elements was tried and dropped: it
   was not reliably better as a warm start (on two growing-domain cases in
   a local warm-start check its first Newton
   residual was 1.2% lower and 40% higher than the nearest copy's).
4. **Constrain**: rows of the new cut's hanging slaves are replaced by the
   weighted sum of their masters' rows, so ``P @ x`` satisfies the new
   hanging constraints for every ``x`` (``constrain=True``).

Because it is linear, ``apply_T`` moves gradients back (``P^T g``).  Both cuts
must live on one lattice frame; ``TransferOp.from_meshes`` builds them from
today's mesh dictionaries with the C1a legacy adapter and a shared frame.

``PointSampler`` / ``sample_points`` is the point version (save-time sampling
of surface vertices, field carry-over to arbitrary points).

``interp_rows`` builds the same interpolation rows in Warp, one thread per
point (the GMG family prolongations use it).  Nothing runs on import.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import warnings

import torch
import warp as wp

from .octree_cut import (
    LatticeFrame,
    OctreeCut,
    SortedKeySet,
    _compact1by2_w,
    _infer_frame,
    _morton_w,
    morton_decode,
    morton_encode,
    node_key,
)

__all__ = [
    "TransferOp",
    "field_mesh",
    "transfer_to_field",
    "PointSampler",
    "sample_points",
    "nearest_leaves",
    "cut_from_mesh",
    "cut_and_order",
    "common_cuts",
    "hanging_from_affine_constraints",
    "ROW_W",
    "InterpRows",
    "interp_rows",
]

# VTK hex corner order: corner c sits at offset (CX[c], CY[c], CZ[c]).
_CX = (0, 1, 1, 0, 0, 1, 1, 0)
_CY = (0, 0, 1, 1, 0, 0, 1, 1)
_CZ = (0, 0, 0, 0, 1, 1, 1, 1)


# ---------------------------------------------------------------------------
# Small sparse helpers (COO triplets -> canonical CSR)
# ---------------------------------------------------------------------------


def _coalesced_group(rows, cols, w, n_cols):
    """Triplets sorted by row with duplicates summed (a group for ``_assemble``)."""
    if rows.numel() == 0:
        return rows, cols, w
    lin = rows * n_cols + cols
    lin, order = torch.sort(lin)
    w = w[order]
    uniq, inv = torch.unique_consecutive(lin, return_inverse=True)
    if uniq.numel() != lin.numel():
        ws = torch.zeros(uniq.numel(), dtype=w.dtype, device=w.device)
        ws.index_add_(0, inv, w)
        w = ws
    rows = uniq // n_cols
    cols = uniq - rows * n_cols
    keep = w != 0
    if not bool(keep.all()):
        rows, cols, w = rows[keep], cols[keep], w[keep]
    return rows, cols, w


def _assemble(n_rows, groups):
    """CSR from groups of triplets, each sorted by row, with disjoint rows.

    Entries are placed directly (no global sort): position = row start plus
    the entry's rank within its row in its group.  O(nnz).
    """
    groups = [g for g in groups if g[0].numel()]
    if not groups:
        return (torch.zeros(n_rows + 1, dtype=torch.long), torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.float64))
    dev = groups[0][0].device
    counts = torch.zeros(n_rows, dtype=torch.long, device=dev)
    for g in groups:
        counts += torch.bincount(g[0], minlength=n_rows)
    indptr = torch.zeros(n_rows + 1, dtype=torch.long, device=dev)
    indptr[1:] = torch.cumsum(counts, 0)
    nnz = int(indptr[-1])
    cols = torch.empty(nnz, dtype=torch.long, device=dev)
    w = torch.empty(nnz, dtype=torch.float64, device=dev)
    for g in groups:
        r, c, ww = g[:3]
        rank = g[3] if len(g) > 3 else torch.arange(r.numel(), device=dev) - torch.searchsorted(r, r)
        pos = indptr[r] + rank
        cols[pos] = c
        w[pos] = ww
    return indptr, cols, w


def _coalesce(rows, cols, w, n_rows, n_cols):
    """Canonical CSR ``(indptr, cols, w)`` of arbitrary triplets."""
    return _assemble(n_rows, [_coalesced_group(rows, cols, w, n_cols)])


def _restrict_groups(groups, row_mask):
    """Groups without the rows where ``row_mask`` is False."""
    out = []
    for g in groups:
        k = row_mask[g[0]]
        out.append(tuple(t[k] for t in g) if not bool(k.all()) else g)
    return out


class _Expander:
    """Expands ``sum a * P[j, :]`` over the rows built so far.

    Group 0 holds the copied rows (one entry each, ``new2old``); those are
    resolved by a gather.  The other groups are small, so only they are
    assembled into a CSR.
    """

    def __init__(self, groups, new2old, n_rows):
        self.new2old = new2old
        self.csr = _assemble(n_rows, groups[1:]) if len(groups) > 1 else None

    def __call__(self, r, j, a):
        cj = self.new2old[j]
        cp = cj >= 0
        rr, cc, ww = [r[cp]], [cj[cp]], [a[cp]]
        if self.csr is not None and not bool(cp.all()):
            er, ec, ew = _expand_rows(r[~cp], j[~cp], a[~cp], *self.csr)
            rr.append(er)
            cc.append(ec)
            ww.append(ew)
        return torch.cat(rr), torch.cat(cc), torch.cat(ww)


def _expand_rows(r, j, a, indptr, cols, w):
    """Triplets of ``sum_pairs a * P[j, :]`` placed in rows ``r``.

    ``(r, j, a)`` are pair lists; ``P`` is CSR ``(indptr, cols, w)``.
    """
    start = indptr[j]
    cnt = indptr[j + 1] - start
    tot = int(cnt.sum())
    if tot == 0:
        e = torch.empty(0, dtype=torch.long, device=r.device)
        return e, e, torch.empty(0, dtype=w.dtype, device=r.device)
    rep = torch.repeat_interleave(torch.arange(r.numel(), device=r.device), cnt)
    first = torch.cumsum(cnt, 0) - cnt
    k = torch.arange(tot, device=r.device) - first[rep] + start[rep]
    return r[rep], cols[k], a[rep] * w[k]


def _csr_matrix(indptr, cols, w, size, dtype, device):
    """A torch CSR tensor (torch flags CSR as beta; the warning is noise)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
        return torch.sparse_csr_tensor(
            indptr.to(device), cols.to(device), w.to(device=device, dtype=dtype), size=size
        )


def _csr_rows(indptr):
    n = indptr.numel() - 1
    return torch.repeat_interleave(torch.arange(n, device=indptr.device), indptr[1:] - indptr[:-1])


# ---------------------------------------------------------------------------
# Per-cut derived arrays (cuts are immutable by convention, so they are cached
# on the instance; the next transfer reuses the previous new cut as its old)
# ---------------------------------------------------------------------------


def _cached(cut: OctreeCut, name: str, fn):
    cache = cut.__dict__.setdefault("_transfer_cache", {})
    if name not in cache:
        cache[name] = fn()
    return cache[name]


def _zs_sorted(cut: OctreeCut):
    return _cached(cut, "zs", lambda: (cut.elem_zstart, cut.elem_zstart[cut.zorder]))


# ---------------------------------------------------------------------------
# Hanging tables
# ---------------------------------------------------------------------------


def _slave_table(cut: OctreeCut):
    return _cached(cut, "slave_table", lambda: _build_slave_table(cut))


def _build_slave_table(cut: OctreeCut):
    """``(slave_row[V] int64 or -1, masters[H, 4], weights[H, 4] float64)``.

    Edge rows (2 masters, weight 1/2) are padded with weight 0.  ``None`` if
    the cut has no hanging rows.
    """
    eh, fh = cut.edge_hanging, cut.face_hanging
    dev = cut.device
    if eh.shape[0] + fh.shape[0] == 0:
        return None
    eh = eh.to(dev).long()
    fh = fh.to(dev).long()
    slaves = torch.cat([eh[:, 0], fh[:, 0]])
    m_e = torch.cat([eh[:, 1:], eh[:, 1:]], dim=1)
    w_e = torch.zeros((eh.shape[0], 4), dtype=torch.float64, device=dev)
    w_e[:, :2] = 0.5  # (not a host list copied to the device: no stream wait)
    w_f = torch.full((fh.shape[0], 4), 0.25, dtype=torch.float64, device=dev)
    masters = torch.cat([m_e, fh[:, 1:]])
    weights = torch.cat([w_e, w_f])
    slave_row = torch.full((cut.n_nodes,), -1, dtype=torch.long, device=dev)
    slave_row[slaves] = torch.arange(slaves.numel(), device=dev)
    return slave_row, masters, weights


def _fold_slaves(rows, cols, w, table, max_passes=4):
    """Replace entries on slave columns by their masters (chains resolved up
    to ``max_passes`` deep; masters are never slaves on a valid cut)."""
    if table is None:
        return rows, cols, w
    slave_row, masters, weights = table
    for _ in range(max_passes):
        hit = slave_row[cols]
        on_slave = hit >= 0
        if not bool(on_slave.any()):
            break
        h = hit[on_slave]
        r4 = rows[on_slave].unsqueeze(1).expand(-1, 4).reshape(-1)
        c4 = masters[h].reshape(-1)
        w4 = (w[on_slave].unsqueeze(1) * weights[h]).reshape(-1)
        nz = w4 != 0
        rows = torch.cat([rows[~on_slave], r4[nz]])
        cols = torch.cat([cols[~on_slave], c4[nz]])
        w = torch.cat([w[~on_slave], w4[nz]])
    return rows, cols, w


def hanging_from_affine_constraints(affine_constraints, device=None):
    """``(edge_hanging [He, 3], face_hanging [Hf, 5])`` from a field's
    ``affine_constraints`` list of ``(slaves, masters, weight)``."""
    eh, fh = [], []
    for slaves, masters, _w in affine_constraints or ():
        s = torch.as_tensor(slaves).long().reshape(-1, 1)
        m = torch.as_tensor(masters).long()
        if s.shape[0] == 0:
            continue
        dev = device if device is not None else s.device
        row = torch.cat([s, m], dim=1).to(dev)
        (eh if m.shape[1] == 2 else fh).append(row)
    dev = device
    if dev is None:
        for t in eh + fh:
            dev = t.device
            break
    e = torch.cat(eh) if eh else torch.empty((0, 3), dtype=torch.long, device=dev)
    f = torch.cat(fh) if fh else torch.empty((0, 5), dtype=torch.long, device=dev)
    return e, f


# ---------------------------------------------------------------------------
# Lattices and location
# ---------------------------------------------------------------------------


def _frames_compatible(a: OctreeCut, b: OctreeCut, tol_cells=1e-3, rtol=1e-5):
    """Whether two cuts share one lattice (up to a depth refinement): equal
    origins within ``tol_cells`` of the finer spacing, and spacings whose
    ratio is ``2**(depth_b - depth_a)``."""
    if a.frame is None or b.frame is None:
        return a.frame is None and b.frame is None and a.depth == b.depth
    if a.frame == b.frame:
        return True
    fa, fb = a.frame, b.frame
    scale = 2.0 ** (b.depth - a.depth)  # spacing_a / spacing_b
    for ax in range(3):
        h = min(fa.spacing[ax], fb.spacing[ax])
        if abs(fa.origin[ax] - fb.origin[ax]) > tol_cells * h:
            return False
        if abs(fa.spacing[ax] - scale * fb.spacing[ax]) > rtol * fa.spacing[ax]:
            return False
    return True


def _locate_closed(cut: OctreeCut, u: torch.Tensor):
    """Active leaf whose closure contains each lattice point ``u [P, 3]``.

    ``u`` is in the cut's finest-lattice units (float64, exact for dyadic
    points).  A point on a face, edge or corner of several leaves tries the
    up to 8 adjacent finest cells (upper side first, as ``locate`` does) and
    takes the first active leaf, so a point on the rim of a hole still finds
    its element.  Returns ``(elem [P] or -1, ref [P, 3] in [0, 1])``.
    """
    D = cut.depth
    N = 1 << D
    P = u.shape[0]
    dev = u.device
    elem = torch.full((P,), -1, dtype=torch.long, device=dev)
    if P == 0 or cut.n_elems == 0:
        return elem, torch.zeros((P, 3), dtype=torch.float64, device=dev)
    inside = ((u >= 0) & (u <= N)).all(dim=1)
    fl = torch.floor(u)
    lo_alt = torch.ceil(u) - 1.0  # == floor(u) unless u is an integer
    zs, zs_sorted = _zs_sorted(cut)
    lv_all = cut.elem_level.long()
    keep = cut.keep_elem

    def probe(uu_fl, uu_alt, offs):
        """Leaf (or -1) for each point and offset; offs is [K, 3] bool."""
        cell = torch.where(offs.unsqueeze(0), uu_alt.unsqueeze(1), uu_fl.unsqueeze(1))  # [n, K, 3]
        ok = ((cell >= 0) & (cell <= N - 1)).all(dim=-1)
        q = morton_encode(cell.clamp(0, N - 1).long(), D)
        pos = torch.searchsorted(zs_sorted, q.reshape(-1), right=True).reshape(q.shape) - 1
        cand = cut.zorder[pos.clamp(min=0)]
        span = torch.ones_like(q) << (3 * (D - lv_all[cand]))
        hit = ok & (pos >= 0) & (q < zs[cand] + span)
        if keep is not None:
            hit &= keep[cand].bool()
        return torch.where(hit, cand, torch.full_like(cand, -1))

    all_offs = torch.tensor([[(o >> 2) & 1, (o >> 1) & 1, o & 1] for o in range(8)],
                            device=dev, dtype=torch.bool)
    # the upper-side cell first (what ``locate`` returns), for every point
    elem = probe(fl, lo_alt, all_offs[:1])[:, 0]
    elem = torch.where(inside, elem, torch.full_like(elem, -1))
    # points on a face/edge/corner whose upper cell is a hole: the other 7
    # cells at once, first hit wins (a single host sync)
    rest = torch.nonzero(inside & (elem < 0) & (fl == u).any(dim=1)).squeeze(1)
    if rest.numel():
        e7 = probe(fl[rest], lo_alt[rest], all_offs[1:])
        has = (e7 >= 0).any(dim=1)
        first = torch.argmax((e7 >= 0).to(torch.int8), dim=1)
        pick = e7.gather(1, first.unsqueeze(1)).squeeze(1)
        elem[rest] = torch.where(has, pick, elem[rest])
    found = elem >= 0
    ref = torch.zeros((P, 3), dtype=torch.float64, device=dev)
    if bool(found.any()):
        e = elem[found]
        lv = lv_all[e]
        scale = (torch.ones_like(lv) << (D - lv)).to(torch.float64).unsqueeze(1)
        anchor = (morton_decode(cut.elem_code[e]) << (D - lv).unsqueeze(1)).to(torch.float64)
        ref[found] = ((u[found] - anchor) / scale).clamp(0.0, 1.0)
    return elem, ref


def _trilinear_triplets(cut: OctreeCut, rows, elem, ref):
    """Triplets ``(row, old node, weight)`` of the trilinear basis at ``ref``
    in element ``elem``; exact zeros are dropped."""
    dev = ref.device
    cx = torch.tensor(_CX, device=dev, dtype=torch.float64)
    cy = torch.tensor(_CY, device=dev, dtype=torch.float64)
    cz = torch.tensor(_CZ, device=dev, dtype=torch.float64)
    x, y, z = ref[:, 0:1], ref[:, 1:2], ref[:, 2:3]
    wx = torch.where(cx > 0, x, 1.0 - x)
    wy = torch.where(cy > 0, y, 1.0 - y)
    wz = torch.where(cz > 0, z, 1.0 - z)
    w = (wx * wy * wz).reshape(-1)
    r = rows.unsqueeze(1).expand(-1, 8).reshape(-1)
    c = cut.elements[elem].long().reshape(-1)
    nz = w != 0
    return r[nz], c[nz], w[nz]


def _lattice_of(cut: OctreeCut, ijk: torch.Tensor, depth: int) -> torch.Tensor:
    """Coordinates ``ijk`` of a depth-``depth`` lattice in ``cut``'s lattice
    (float64; exact, since the ratio is a power of two)."""
    shift = cut.depth - depth
    u = ijk.to(torch.float64)
    return u * float(2.0**shift)


def _keys_at(cut: OctreeCut, depth: int) -> torch.Tensor:
    """``cut``'s node keys expressed on a (finer or equal) depth lattice."""
    if depth == cut.depth:
        return cut.node_keys
    return node_key(cut.node_ijk << (depth - cut.depth), depth)


# ---------------------------------------------------------------------------
# TransferOp
# ---------------------------------------------------------------------------


@dataclass
class TransferOp:
    """Sparse transfer ``x_new = P @ x_old`` between two octree cuts.

    Attributes:
        n_old, n_new: node counts.
        indptr, cols, w: canonical CSR of ``P`` (int64, int64, float64);
            at most 8 entries per interpolated row, 1 per copied row; hanging
            and filled (nearest-copy) rows are sums of those.
        matched: bool ``[V_new]``, node key present in the old cut.
        new2old: int64 ``[V_new]`` old index of matched nodes, else -1.
        counts: ``{"matched", "interpolated", "nearest",
            "constrained", "unassigned"}``.
    """

    n_old: int
    n_new: int
    indptr: torch.Tensor
    cols: torch.Tensor
    w: torch.Tensor
    matched: torch.Tensor
    new2old: torch.Tensor
    counts: dict = field(default_factory=dict)
    _mats: dict = field(default_factory=dict, repr=False, compare=False)
    _matsT: dict = field(default_factory=dict, repr=False, compare=False)

    # -- construction --------------------------------------------------------
    @classmethod
    def build(
        cls,
        old: OctreeCut,
        new: OctreeCut,
        constrain: bool = True,
        fold_old_slaves: bool = True,
        fill: str = "nearest",
    ) -> "TransferOp":
        """Build the operator from two cuts on one lattice frame.

        Args:
            old, new: the cuts; their frames must agree (a depth refinement
                with the same origin is allowed).
            constrain: replace new hanging-slave rows by their masters' rows,
                so the result satisfies the new hanging constraints.
            fold_old_slaves: move interpolation weights on old slaves onto
                their masters.
            fill: rule for new nodes outside the old mesh (step 3).
                ``"nearest"`` (default): copy the nearest assigned node's
                row.  Rows stay convex, so the result keeps the old range.
                ``"extrapolate"``: evaluate the nearest old leaf's trilinear
                field at the node, outside the leaf (rows sum to one but are
                not convex).  It reproduces any affine field, so a rigid
                motion or a uniform strain carries over exactly, where a copy
                shifts the node by the field's change over the gap.  Use it
                for the state of a moving body (re-cut meshes: a copy of a
                spinning sphere's u inverted elements).  Keep
                ``"nearest"`` for warm starts of a solve on a grown domain
                and for bounded fields: when the domain grows by a leaf or
                more across a free surface, the old solution's boundary layer
                does not continue into the new region, and extrapolating it
                gave larger warm-start errors and up to 3 more Newton
                iterations (a local warm-start check); on the
                shape-optimization goldens, where growth is mostly under a
                leaf, the two give the same Newton counts (P1x change
                report).
        """
        if fill not in ("nearest", "extrapolate"):
            raise ValueError(f"fill must be 'nearest' or 'extrapolate', got {fill!r}")
        if not _frames_compatible(old, new):
            raise ValueError(
                "TransferOp: the cuts are on different lattice frames; build them "
                "in one frame (TransferOp.from_meshes / common_cuts do this)"
            )
        dev = new.device
        old = _to(old, dev)
        V_old, V_new = old.n_nodes, new.n_nodes

        # 1. copy at shared keys
        if old.depth == new.depth:
            new2old = old.node_keyset.find(new.node_keys)
        else:
            Dc = max(old.depth, new.depth)
            new2old = SortedKeySet(_keys_at(old, Dc), assume_sorted=True).find(_keys_at(new, Dc))
        if old.keep_elem is not None:
            # nodes used only by inactive elements are not part of the old mesh
            live = torch.zeros(V_old, dtype=torch.bool, device=dev)
            live[old.elements[old.keep_elem.bool()].reshape(-1).long()] = True
            new2old = torch.where(live[new2old.clamp(min=0)], new2old, torch.full_like(new2old, -1))
        matched = new2old >= 0
        tab = _slave_table(new) if constrain else None
        # copied rows; new slaves get their rows in step 4 instead
        copy_rows = matched if tab is None else matched & (tab[0] < 0)
        m_idx = torch.nonzero(copy_rows).squeeze(1)
        zero = torch.zeros(m_idx.numel(), dtype=torch.long, device=dev)
        groups = [(m_idx, new2old[m_idx], torch.ones(m_idx.numel(), dtype=torch.float64, device=dev), zero)]

        # 2. interpolate the rest in the old cut
        um = torch.nonzero(~matched).squeeze(1)
        n_interp = 0
        assigned = matched.clone()
        if um.numel():
            elem, ref = _locate_closed(old, _lattice_of(old, new.node_ijk[um], new.depth))
            hit = elem >= 0
            n_interp = int(hit.sum())
            if n_interp:
                r, c, w = _trilinear_triplets(old, um[hit], elem[hit], ref[hit])
                if fold_old_slaves:
                    r, c, w = _fold_slaves(r, c, w, _slave_table(old))
                groups.append(_coalesced_group(r, c, w, V_old))
                assigned[um[hit]] = True

        # 3. fill nodes outside the old mesh: nearest assigned row, or the
        #    nearest old leaf's field extrapolated
        n_near = 0
        if not bool(assigned.all()):
            if fill == "extrapolate":
                ua = torch.nonzero(~assigned).squeeze(1)
                uu = _lattice_of(old, new.node_ijk[ua], new.depth)
                e = nearest_leaves(old, uu)
                ok = e >= 0
                if bool(ok.any()):
                    ua, uu, e = ua[ok], uu[ok], e[ok]
                    lv = old.elem_level[e].long()
                    sc = (torch.ones_like(lv) << (old.depth - lv)).to(torch.float64).unsqueeze(1)
                    anchor = (morton_decode(old.elem_code[e]) << (old.depth - lv).unsqueeze(1)).to(torch.float64)
                    r, c, w = _trilinear_triplets(old, ua, e, (uu - anchor) / sc)
                    if fold_old_slaves:
                        r, c, w = _fold_slaves(r, c, w, _slave_table(old))
                    groups.append(_coalesced_group(r, c, w, V_old))
                    assigned[ua] = True
                    n_near = int(ua.numel())
            if not bool(assigned.all()):
                groups, assigned, n_more = _nearest_fill(new, groups, new2old, assigned, V_old)
                n_near += n_more
        n_unassigned = int((~assigned).sum())

        # 4. new hanging constraints
        n_con = 0
        if tab is not None:
            groups, n_con = _constrain_rows(new, groups, tab, new2old, V_new, V_old)
        indptr, cc, ww = _assemble(V_new, groups)

        counts = {
            "matched": int(matched.sum()),
            "interpolated": n_interp,
            "nearest": n_near,
            "constrained": n_con,
            "unassigned": n_unassigned,
        }
        return cls(V_old, V_new, indptr, cc, ww, matched, new2old, counts)

    @classmethod
    def from_meshes(
        cls,
        old_mesh: dict,
        new_mesh: dict,
        frame: Optional[LatticeFrame] = None,
        old_cut: Optional[OctreeCut] = None,
        **build_kwargs,
    ):
        """Build from today's mesh dictionaries through the legacy adapter.

        Returns ``(op, old_cut, new_cut)``; pass ``old_cut`` back next time
        (the previous ``new_cut``) to skip re-adapting the old mesh.
        """
        oc, nc = common_cuts(old_mesh, new_mesh, frame=frame, old_cut=old_cut)
        return cls.build(oc, nc, **build_kwargs), oc, nc

    # -- application ---------------------------------------------------------
    def _mat(self, dtype, device, transpose=False):
        cache = self._matsT if transpose else self._mats
        key = (dtype, str(device))
        m = cache.get(key)
        if m is None:
            if not transpose:
                m = _csr_matrix(self.indptr, self.cols, self.w, (self.n_new, self.n_old), dtype, device)
            else:
                rows = _csr_rows(self.indptr)
                ip, c, w = _coalesce(self.cols, rows, self.w, self.n_old, self.n_new)
                m = _csr_matrix(ip, c, w, (self.n_old, self.n_new), dtype, device)
            cache[key] = m
        return m

    def apply(self, x_old: torch.Tensor) -> torch.Tensor:
        """``P @ x_old`` for ``x_old`` of shape ``[V_old]`` or ``[V_old, k]``;
        the result has ``x_old``'s dtype and device."""
        return self._spmm(x_old, self.n_old, transpose=False)

    def apply_T(self, g_new: torch.Tensor) -> torch.Tensor:
        """``P^T @ g_new``: moves a gradient on the new nodes back to the old."""
        return self._spmm(g_new, self.n_new, transpose=True)

    def apply_many(self, *fields: torch.Tensor):
        """Transfer several fields in one product (e.g. ``u, v, a``)."""
        if not fields:
            return ()
        flat = [f.reshape(f.shape[0], -1) for f in fields]
        out = self.apply(torch.cat(flat, dim=1))
        res, o = [], 0
        for f, fl in zip(fields, flat):
            k = fl.shape[1]
            res.append(out[:, o : o + k].reshape((self.n_new,) + tuple(f.shape[1:])))
            o += k
        return tuple(res)

    def _spmm(self, x, n_in, transpose):
        if x.shape[0] != n_in:
            raise ValueError(f"field has {x.shape[0]} rows, operator expects {n_in}")
        squeeze = x.dim() == 1
        x2 = x.unsqueeze(1) if squeeze else x.reshape(n_in, -1)
        dt = x2.dtype
        if not dt.is_floating_point:
            raise TypeError("TransferOp.apply needs a floating-point field")
        m = self._mat(dt, x2.device, transpose)
        out = (m @ x2.contiguous())
        out = out.reshape((out.shape[0],) + (() if squeeze else tuple(x.shape[1:])))
        return out

    # -- diagnostics ---------------------------------------------------------
    @property
    def nnz(self) -> int:
        return int(self.cols.numel())

    def max_row_nnz(self) -> int:
        return int((self.indptr[1:] - self.indptr[:-1]).max()) if self.n_new else 0

    def summary(self) -> str:
        c = self.counts
        return (
            f"{c.get('matched', 0)} matched, {c.get('interpolated', 0)} interpolated, "
            f"{c.get('nearest', 0)} nearest, "
            f"{c.get('constrained', 0)} hanging rows"
        )


def _to(cut: OctreeCut, device) -> OctreeCut:
    """``cut`` itself if it is on ``device``, else a shallow copy there."""
    if cut.device == torch.device(device):
        return cut
    return OctreeCut(
        depth=cut.depth,
        frame=cut.frame,
        node_keys=cut.node_keys.to(device),
        elements=cut.elements.to(device),
        elem_level=cut.elem_level.to(device),
        elem_code=cut.elem_code.to(device),
        zorder=cut.zorder.to(device),
        edge_hanging=cut.edge_hanging.to(device),
        face_hanging=cut.face_hanging.to(device),
        node_sdf=None if cut.node_sdf is None else cut.node_sdf.to(device),
        keep_elem=None if cut.keep_elem is None else cut.keep_elem.to(device),
        frame_source=cut.frame_source,
    )


# ---------------------------------------------------------------------------
# Fill and constraint passes
# ---------------------------------------------------------------------------


def _nearest_fill(new: OctreeCut, groups, new2old, assigned, n_cols, chunk_elems=1 << 24):
    """Copy the row of the nearest assigned node (today's rule for holes)."""
    a_idx = torch.nonzero(assigned).squeeze(1)
    u_idx = torch.nonzero(~assigned).squeeze(1)
    if a_idx.numel() == 0 or u_idx.numel() == 0:
        return groups, assigned, 0
    pos = new.node_ijk.to(torch.float64)
    if new.frame is not None:
        pos = pos * torch.tensor(new.frame.spacing, dtype=torch.float64, device=pos.device)
    pa = pos[a_idx]
    nearest = torch.empty(u_idx.numel(), dtype=torch.long, device=pos.device)
    step = max(1, chunk_elems // max(1, a_idx.numel()))
    for s in range(0, u_idx.numel(), step):
        d = torch.cdist(pos[u_idx[s : s + step]], pa)
        nearest[s : s + step] = a_idx[d.argmin(dim=1)]
    one = torch.ones(u_idx.numel(), dtype=torch.float64, device=pos.device)
    nr, nc, nw = _Expander(groups, new2old, new.n_nodes)(u_idx, nearest, one)
    groups = groups + [_coalesced_group(nr, nc, nw, n_cols)]
    return groups, torch.ones_like(assigned), int(u_idx.numel())


def _constrain_rows(new: OctreeCut, groups, table, new2old, n_rows, n_cols, max_passes=4):
    """Rows of the new hanging slaves: the weighted sum of their masters' rows.

    ``groups[0]`` (copied rows) already excludes slaves; the other groups are
    restricted to non-slaves here.  Slaves whose masters are all copied
    non-slave nodes (most of them) get their row directly, with fixed width 2
    (edge) or 4 (face): the masters' old indices, distinct by construction.
    The others are expanded from the rows built so far.  If a master is
    itself a slave (an invalid cut), the expansion is repeated so that chains
    up to ``max_passes`` deep resolve.
    """
    slave_row = table[0]
    is_slave = slave_row >= 0
    dev = slave_row.device
    out = [groups[0]] + _restrict_groups(groups[1:], ~is_slave)
    rest_r, rest_j, rest_a = [], [], []
    for rows, wt in ((new.edge_hanging, 0.5), (new.face_hanging, 0.25)):
        if rows.shape[0] == 0:
            continue
        rows = rows.to(dev).long()
        sl, ms = rows[:, 0], rows[:, 1:]
        k = ms.shape[1]
        cm = new2old[ms]
        simple = ((cm >= 0) & ~is_slave[ms]).all(dim=1)
        if bool(simple.all()):
            r_s, c_s = sl, cm
        else:
            r_s, c_s = sl[simple], cm[simple]
            hard = ~simple
            rest_r.append(sl[hard].repeat_interleave(k))
            rest_j.append(ms[hard].reshape(-1))
            rest_a.append(torch.full((int(hard.sum()) * k,), wt, dtype=torch.float64, device=dev))
        n = r_s.numel()
        out.append((
            r_s.repeat_interleave(k),
            c_s.reshape(-1),
            torch.full((n * k,), wt, dtype=torch.float64, device=dev),
            torch.arange(k, device=dev).repeat(n),
        ))
    if rest_r:
        r, j, a = torch.cat(rest_r), torch.cat(rest_j), torch.cat(rest_a)
        order = torch.argsort(r, stable=True)
        r, j, a = r[order], j[order], a[order]
        if not bool(is_slave[j].any()):
            nr, nc, nw = _Expander(groups, new2old, n_rows)(r, j, a)
            out.append(_coalesced_group(nr, nc, nw, n_cols))
        else:
            # a master that is a slave (invalid cut): resolve the chain by
            # passes, each taking the slave masters' rows of the last pass
            n2o = torch.where(is_slave, torch.full_like(new2old, -1), new2old)
            g2 = None
            for _ in range(max_passes):
                nr, nc, nw = _Expander(out + ([g2] if g2 is not None else []), n2o, n_rows)(r, j, a)
                g2 = _coalesced_group(nr, nc, nw, n_cols)
            out.append(g2)
    return out, int(is_slave.sum())


# ---------------------------------------------------------------------------
# Legacy dictionaries -> cuts on one frame
# ---------------------------------------------------------------------------


def _mesh_dict(mesh):
    if isinstance(mesh, OctreeCut):
        return mesh
    d = dict(mesh)
    for k in ("edge_hanging", "face_hanging"):
        if d.get(k) is not None and len(d[k]) == 0:
            d[k] = None
    return d


def cut_from_mesh(mesh: dict, frame: Optional[LatticeFrame] = None) -> OctreeCut:
    """``OctreeCut.from_octree_dict`` with empty hanging tables accepted."""
    d = _mesh_dict(mesh)
    if isinstance(d, OctreeCut):
        return d
    return OctreeCut.from_octree_dict(d, frame=frame)


def cut_and_order(mesh: dict, frame: Optional[LatticeFrame] = None):
    """Like ``cut_from_mesh``, but also accepts nodes that are not in key
    order (meshes read back from files).  Returns ``(cut, perm)`` where
    ``perm[i]`` is the given index of cut node ``i`` (``None`` if the order
    was already the key order)."""
    try:
        return cut_from_mesh(mesh, frame), None
    except ValueError as exc:
        if "ascending key order" not in str(exc):
            raise
    nodes = torch.as_tensor(mesh["nodes"])
    elements = torch.as_tensor(mesh["elements"]).long().to(nodes.device)
    fr = frame if frame is not None else _infer_frame(nodes, elements)
    ijk, _ = fr.ijk_from_positions(nodes)
    perm = torch.argsort(node_key(ijk, fr.depth))
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel(), device=perm.device)
    d = {"nodes": nodes[perm], "elements": inv[elements]}
    for k in ("edge_hanging", "face_hanging"):
        if mesh.get(k) is not None and len(mesh[k]):
            d[k] = inv[torch.as_tensor(mesh[k]).long().to(perm.device)]
    return cut_from_mesh(d, fr), perm


def _joint_frame(old: dict, new: dict) -> LatticeFrame:
    """One frame that fits both node sets (spacing from the finer mesh,
    origin aligned with every leaf of both)."""
    on = torch.as_tensor(old["nodes"])
    nn = torch.as_tensor(new["nodes"]).to(on.device)
    oe = torch.as_tensor(old["elements"]).long().to(on.device)
    ne = torch.as_tensor(new["elements"]).long().to(on.device) + on.shape[0]
    return _infer_frame(torch.cat([on, nn]), torch.cat([oe, ne]))


def common_cuts(old_mesh, new_mesh, frame: Optional[LatticeFrame] = None,
                old_cut: Optional[OctreeCut] = None):
    """Cuts of two mesh dictionaries on one frame.

    The frame is ``frame`` if given; else the old cut's frame (``old_cut`` or
    adapted from ``old_mesh``) when it fits the new mesh; else one frame
    inferred from both meshes together.
    """
    if frame is not None:
        oc = old_cut if (old_cut is not None and old_cut.frame == frame) else cut_from_mesh(old_mesh, frame)
        return oc, cut_from_mesh(new_mesh, frame)
    oc = old_cut if old_cut is not None else cut_from_mesh(old_mesh)
    try:
        nc = cut_from_mesh(new_mesh, oc.frame)
        return oc, nc
    except ValueError:
        pass
    fr = _joint_frame(old_mesh, new_mesh)
    return cut_from_mesh(old_mesh, fr), cut_from_mesh(new_mesh, fr)


# ---------------------------------------------------------------------------
# Solver fields (thin hooks for AbstractField / ShapeOpt)
# ---------------------------------------------------------------------------

_FRAME_HINTS = ("frame", "octree_depth", "domain_length")


def field_mesh(fld) -> dict:
    """Snapshot of a solver field's current octree mesh, for a later transfer.

    Holds references (the solver replaces these tensors on a rebuild, it does
    not modify them), the hanging rows from ``affine_constraints``, the
    producer's frame entries if the mesh dictionary has them, and the field's
    cut of this mesh if an earlier transfer built it.
    """
    nodes = fld._prev_octree_nodes
    eh, fh = hanging_from_affine_constraints(getattr(fld, "affine_constraints", ()), nodes.device)
    d = {"nodes": nodes, "elements": fld._prev_octree_elements, "edge_hanging": eh, "face_hanging": fh}
    src = fld.params.get("octree_mesh") if hasattr(fld, "params") else None
    for k in _FRAME_HINTS:
        if src is not None and src.get(k) is not None:
            d[k] = src[k]
    cache = getattr(fld, "_transfer_cut", None)
    if cache is not None and cache[0] is nodes:
        d["cut"] = cache[1]
    return d


def transfer_to_field(fld, old_mesh: dict, old_values: torch.Tensor, **build_kwargs):
    """Move ``old_values`` from ``old_mesh`` (a ``field_mesh`` snapshot) onto
    the field's current mesh.  Returns ``(new_values, op)``; the caller
    re-applies Dirichlet values (the hanging constraints already hold).

    The new cut is cached on the field, so the next transfer reuses it as
    its old cut instead of adapting the mesh again.
    """
    new_mesh = field_mesh(fld)
    oc, nc = common_cuts(old_mesh, new_mesh, old_cut=old_mesh.get("cut"))
    op = TransferOp.build(oc, nc, **build_kwargs)
    fld._transfer_cut = (new_mesh["nodes"], nc)
    return op.apply(old_values.to(nc.device)), op


# ---------------------------------------------------------------------------
# Nearest leaf of points outside every active leaf
# ---------------------------------------------------------------------------

# Probe radii (finest cells) of the local search; beyond the last, every leaf
# is tested.
_NEAREST_RADII = (1, 2, 4)


def _leaf_at_cells(cut: OctreeCut, cells: torch.Tensor) -> torch.Tensor:
    """Active leaf containing each finest cell ``cells [..., 3]`` (int64), or
    -1 (outside the cube, in a hole, or in a trimmed leaf)."""
    D = cut.depth
    N = 1 << D
    ok = ((cells >= 0) & (cells <= N - 1)).all(dim=-1)
    q = morton_encode(cells.clamp(0, N - 1), D)
    zs, zs_sorted = _zs_sorted(cut)
    pos = torch.searchsorted(zs_sorted, q.reshape(-1), right=True).reshape(q.shape) - 1
    cand = cut.zorder[pos.clamp(min=0)]
    span = torch.ones_like(q) << (3 * (D - cut.elem_level.long()[cand]))
    hit = ok & (pos >= 0) & (q < zs[cand] + span)
    if cut.keep_elem is not None:
        hit &= cut.keep_elem[cand].bool()
    return torch.where(hit, cand, torch.full_like(cand, -1))


def _box_dist2(q: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """Squared distance from points ``q`` to boxes ``[lo, hi]`` (broadcast)."""
    return (torch.clamp(lo - q, min=0) + torch.clamp(q - hi, min=0)).square().sum(-1)


def nearest_leaves(cut: OctreeCut, u: torch.Tensor, chunk_elems: int = 1 << 24) -> torch.Tensor:
    """Nearest active leaf of each lattice point ``u [P, 3]`` (float64,
    finest-lattice units): the smallest box distance, ties to the lowest
    element index, so the result equals testing every leaf.

    The leaves are found by probing the finest cells around each point
    (``_NEAREST_RADII``: half-widths 1, 2, 4 cells).  A probe of half-width
    ``r`` meets every leaf closer than ``r`` (the cells ``floor(u) - r ..
    floor(u) + r`` cover the ball of radius ``r``), so a point whose best
    distance is below ``r`` is settled; the others go to the next radius, and
    points farther than 4 cells from every leaf to the full test.  Cost: 27
    Morton look-ups per point near the mesh (the marching-cubes vertices of
    a clipped or trimmed surface lie within 1e-3 cell of a leaf), instead of
    O(points x leaves).  Returns int64 ``[P]`` (-1 only if no leaf is active).
    """
    P = u.shape[0]
    dev = u.device
    out = torch.full((P,), -1, dtype=torch.long, device=dev)
    if P == 0 or cut.n_elems == 0:
        return out
    lo_all = cut.elem_anchor.to(torch.float64)
    sc_all = cut.elem_scale.to(torch.float64)
    big = torch.iinfo(torch.long).max
    fl = torch.floor(u).long()
    todo = torch.arange(P, device=dev)
    for r in _NEAREST_RADII:
        if todo.numel() == 0:
            break
        rng = torch.arange(-r, r + 1, device=dev)
        offs = torch.stack(torch.meshgrid(rng, rng, rng, indexing="ij"), dim=-1).reshape(-1, 3)
        step = max(1, chunk_elems // (8 * offs.shape[0]))
        left = []
        for s in range(0, todo.numel(), step):
            idx = todo[s : s + step]
            cand = _leaf_at_cells(cut, fl[idx].unsqueeze(1) + offs)  # [n, K]
            valid = cand >= 0
            c = cand.clamp(min=0)
            lo = lo_all[c]
            hi = lo + sc_all[c].unsqueeze(-1)
            d = _box_dist2(u[idx].unsqueeze(1), lo, hi)
            d = torch.where(valid, d, torch.full_like(d, float("inf")))
            dmin = d.min(dim=1).values
            e = torch.where(valid & (d == dmin.unsqueeze(1)), cand, torch.full_like(cand, big)).min(dim=1).values
            # settled: every leaf at the best distance lies inside the probe
            ok = dmin < (r * r) * (1.0 - 1e-9)
            out[idx[ok]] = e[ok]
            left.append(idx[~ok])
        todo = torch.cat(left)
    if todo.numel():
        act = torch.arange(cut.n_elems, device=dev)
        if cut.keep_elem is not None:
            act = act[cut.keep_elem.bool()]
        if act.numel() == 0:
            return out
        lo, hi = lo_all[act], lo_all[act] + sc_all[act].unsqueeze(1)
        step = max(1, chunk_elems // max(1, act.numel()))
        for s in range(0, todo.numel(), step):
            idx = todo[s : s + step]
            d = _box_dist2(u[idx].unsqueeze(1), lo.unsqueeze(0), hi.unsqueeze(0))
            out[idx] = act[d.argmin(dim=1)]
    return out


# ---------------------------------------------------------------------------
# Point sampling
# ---------------------------------------------------------------------------


@dataclass
class PointSampler:
    """Sparse evaluation ``values = S @ field`` of a cut's nodal field at
    fixed points (at most 8 entries per row after folding hanging slaves).

    Points outside every active leaf are evaluated in the nearest leaf at the
    closest point of its box (``n_outside`` counts them), as
    ``octree_hex_interpolate`` did with the nearest leaf centre.  The nearest
    leaf comes from ``nearest_leaves`` (a local probe, same result as testing
    every leaf).
    """

    n_nodes: int
    n_points: int
    indptr: torch.Tensor
    cols: torch.Tensor
    w: torch.Tensor
    n_outside: int = 0
    _mats: dict = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def build(cls, cut: OctreeCut, points: torch.Tensor, coords: str = "frame",
              fold_slaves: bool = True, chunk_elems: int = 1 << 24) -> "PointSampler":
        dev = cut.device
        pts = torch.as_tensor(points).to(dev)
        if coords == "frame":
            u = cut.frame.to_lattice(pts)
        elif coords == "lattice":
            u = pts.to(torch.float64)
        else:
            raise ValueError(f"unknown coords {coords!r}")
        P = u.shape[0]
        elem, ref = _locate_closed(cut, u)
        miss = torch.nonzero(elem < 0).squeeze(1)
        if miss.numel() and cut.n_elems:
            elem[miss] = nearest_leaves(cut, u[miss], chunk_elems=chunk_elems)
            m = miss[elem[miss] >= 0]
            e = elem[m]
            lv = cut.elem_level.long()[e]
            scale = (torch.ones_like(lv) << (cut.depth - lv)).to(torch.float64).unsqueeze(1)
            anchor = cut.elem_anchor[e].to(torch.float64)
            ref[m] = ((u[m] - anchor) / scale).clamp(0.0, 1.0)
        rows = torch.arange(P, device=dev)
        ok = elem >= 0
        r, c, w = _trilinear_triplets(cut, rows[ok], elem[ok], ref[ok])
        if fold_slaves:
            r, c, w = _fold_slaves(r, c, w, _slave_table(cut))
        indptr, c, w = _coalesce(r, c, w, P, cut.n_nodes)
        return cls(cut.n_nodes, P, indptr, c, w, int(miss.numel()))

    def apply(self, field_values: torch.Tensor) -> torch.Tensor:
        x = field_values
        squeeze = x.dim() == 1
        x2 = x.unsqueeze(1) if squeeze else x.reshape(self.n_nodes, -1)
        key = (x2.dtype, str(x2.device))
        m = self._mats.get(key)
        if m is None:
            m = _csr_matrix(self.indptr, self.cols, self.w, (self.n_points, self.n_nodes),
                            x2.dtype, x2.device)
            self._mats[key] = m
        out = m @ x2.contiguous()
        return out.squeeze(1) if squeeze else out.reshape((self.n_points,) + tuple(x.shape[1:]))


def sample_points(cut: OctreeCut, field_values: torch.Tensor, points: torch.Tensor,
                  coords: str = "frame") -> torch.Tensor:
    """Values of the cut's nodal field (``[V]`` or ``[V, k]``) at ``points``."""
    return PointSampler.build(cut, points, coords=coords).apply(field_values)


# ---------------------------------------------------------------------------
# Interpolation rows in Warp
# ---------------------------------------------------------------------------
#
# One thread per point builds the row the torch path builds with
# ``_locate_closed``, ``_trilinear_triplets``, ``_fold_slaves`` and
# ``_coalesced_group``: the trilinear weights of the leaf whose closure holds
# the point, weights on hanging slaves moved onto their masters, duplicates
# summed, exact zeros dropped, columns ascending.  Rows live in a padded
# layout ``cols / w [P, ROW_W]`` with ``cnt [P]`` entries each (8 corners x 4
# masters at most).  Duplicates are summed in the order they are generated
# (corner order, then master order); at lattice points every weight is a
# dyadic rational, so any order gives the same bits as the torch path.

ROW_W = 32


@wp.func
def _ub64(a: wp.array(dtype=wp.int64), lo: int, hi: int, q: wp.int64) -> int:
    l = int(lo)
    h = int(hi)
    while l < h:
        mid = (l + h) >> 1
        if a[mid] <= q:
            l = mid + 1
        else:
            h = mid
    return l


@wp.func
def _cell_leaf(cx: wp.int64, cy: wp.int64, cz: wp.int64, D: int, M: int, zs_sorted: wp.array(dtype=wp.int64),
               zorder: wp.array(dtype=wp.int64), zs: wp.array(dtype=wp.int64), lvl: wp.array(dtype=wp.int32),
               has_keep: int, keep: wp.array(dtype=wp.uint8)) -> int:
    """Active leaf holding the finest cell ``(cx, cy, cz)``, or -1."""
    top = (wp.int64(1) << wp.int64(D)) - wp.int64(1)
    if cx < wp.int64(0) or cy < wp.int64(0) or cz < wp.int64(0) or cx > top or cy > top or cz > top:
        return -1
    q = _morton_w(cx, cy, cz)
    pos = _ub64(zs_sorted, 0, M, q) - 1
    if pos < 0:
        return -1
    cand = int(zorder[pos])
    if q >= zs[cand] + (wp.int64(1) << wp.int64(3 * (D - lvl[cand]))):
        return -1
    if has_keep != 0:
        if keep[cand] == wp.uint8(0):
            return -1
    return cand


@wp.func
def _locate_point(u: wp.vec3d, D: int, M: int, zs_sorted: wp.array(dtype=wp.int64), zorder: wp.array(dtype=wp.int64),
                  zs: wp.array(dtype=wp.int64), lvl: wp.array(dtype=wp.int32), has_keep: int,
                  keep: wp.array(dtype=wp.uint8)) -> int:
    """``_locate_closed`` for one point: the upper-side cell first, then, on a
    face, edge or corner, the other 7 adjacent cells in order."""
    N = wp.float64(wp.int64(1) << wp.int64(D))
    z = wp.float64(0.0)
    if u[0] < z or u[1] < z or u[2] < z or u[0] > N or u[1] > N or u[2] > N:
        return -1
    fx = wp.floor(u[0])
    fy = wp.floor(u[1])
    fz = wp.floor(u[2])
    e = _cell_leaf(wp.int64(fx), wp.int64(fy), wp.int64(fz), D, M, zs_sorted, zorder, zs, lvl, has_keep, keep)
    if e >= 0:
        return e
    if fx == u[0] or fy == u[1] or fz == u[2]:
        ax = wp.int64(wp.ceil(u[0])) - wp.int64(1)
        ay = wp.int64(wp.ceil(u[1])) - wp.int64(1)
        az = wp.int64(wp.ceil(u[2])) - wp.int64(1)
        for o in range(1, 8):
            cx = wp.int64(fx)
            cy = wp.int64(fy)
            cz = wp.int64(fz)
            if (o >> 2) & 1 == 1:
                cx = ax
            if (o >> 1) & 1 == 1:
                cy = ay
            if o & 1 == 1:
                cz = az
            e2 = _cell_leaf(cx, cy, cz, D, M, zs_sorted, zorder, zs, lvl, has_keep, keep)
            if e2 >= 0:
                return e2
    return -1


@wp.func
def _row_add(cols: wp.array2d(dtype=wp.int64), ws: wp.array2d(dtype=wp.float64), t: int, n: int, c: wp.int64,
             w: wp.float64) -> int:
    """Insert ``(c, w)`` into row ``t`` (``n`` entries, columns ascending);
    an existing column adds ``w``."""
    p = n
    for i in range(n):
        if p == n and cols[t, i] >= c:
            p = i
    if p < n:
        if cols[t, p] == c:
            ws[t, p] = ws[t, p] + w
            return n
    k = n
    while k > p:
        cols[t, k] = cols[t, k - 1]
        ws[t, k] = ws[t, k - 1]
        k -= 1
    cols[t, p] = c
    ws[t, p] = w
    return n + 1


@wp.kernel(enable_backward=False)
def _k_interp_rows(
    D: int, M: int, zs_sorted: wp.array(dtype=wp.int64), zorder: wp.array(dtype=wp.int64),
    zs: wp.array(dtype=wp.int64), lvl: wp.array(dtype=wp.int32), code: wp.array(dtype=wp.int64),
    el: wp.array2d(dtype=wp.int64), has_keep: int, keep: wp.array(dtype=wp.uint8), has_s: int,
    srow: wp.array(dtype=wp.int64), smast: wp.array2d(dtype=wp.int64), sw: wp.array2d(dtype=wp.float64),
    u: wp.array(dtype=wp.vec3d), elem_in: wp.array(dtype=wp.int64), clamp_given: int,
    cols: wp.array2d(dtype=wp.int64), ws: wp.array2d(dtype=wp.float64), cnt: wp.array(dtype=wp.int32),
    elem_out: wp.array(dtype=wp.int64), err: wp.array(dtype=wp.int32),
):
    """Row of point ``t``: ``elem_in[t]`` -2 locates the point (reference
    coordinates clamped to the leaf), >= 0 takes that leaf (clamped when
    ``clamp_given``, else extrapolated), -1 skips the point (its outputs are
    not written)."""
    t = wp.tid()
    e = int(elem_in[t])
    if e == -1:
        return
    clampit = clamp_given
    if e == -2:
        e = _locate_point(u[t], D, M, zs_sorted, zorder, zs, lvl, has_keep, keep)
        clampit = 1
    elem_out[t] = wp.int64(e)
    if e < 0:
        cnt[t] = 0
        return
    lv = lvl[e]
    sc = wp.float64(wp.int64(1) << wp.int64(D - lv))
    cc = code[e]
    p = u[t]
    rx = (p[0] - wp.float64(_compact1by2_w(cc >> wp.int64(2)) << wp.int64(D - lv))) / sc
    ry = (p[1] - wp.float64(_compact1by2_w(cc >> wp.int64(1)) << wp.int64(D - lv))) / sc
    rz = (p[2] - wp.float64(_compact1by2_w(cc) << wp.int64(D - lv))) / sc
    one = wp.float64(1.0)
    if clampit == 1:
        rx = wp.clamp(rx, wp.float64(0.0), one)
        ry = wp.clamp(ry, wp.float64(0.0), one)
        rz = wp.clamp(rz, wp.float64(0.0), one)
    n = int(0)
    for k in range(8):
        # VTK corner order (_CX, _CY, _CZ)
        wx = one - rx
        if ((k ^ (k >> 1)) & 1) == 1:
            wx = rx
        wy = one - ry
        if ((k >> 1) & 1) == 1:
            wy = ry
        wz = one - rz
        if (k >> 2) == 1:
            wz = rz
        w = wx * wy * wz
        if w != wp.float64(0.0):
            c = el[e, k]
            h = int(-1)
            if has_s != 0:
                h = int(srow[c])
            if h >= 0:
                for j in range(4):
                    ww = w * sw[h, j]
                    if ww != wp.float64(0.0):
                        m = smast[h, j]
                        if srow[m] >= wp.int64(0):
                            err[0] = 1  # a master that is a slave (invalid cut)
                        n = _row_add(cols, ws, t, n, m, ww)
            else:
                n = _row_add(cols, ws, t, n, c, w)
    k2 = int(0)
    for i in range(n):
        if ws[t, i] != wp.float64(0.0):
            cols[t, k2] = cols[t, i]
            ws[t, k2] = ws[t, i]
            k2 += 1
    cnt[t] = k2


def _nz(t):
    """A tensor with at least one element (Warp gets a valid pointer)."""
    return t if t.numel() else torch.zeros((1,) + tuple(t.shape[1:]), dtype=t.dtype, device=t.device)


def _w(t, dtype):
    """Kernel argument for a torch tensor: Warp's native array descriptor
    (``wp.launch`` takes it as it is), a fraction of ``wp.from_torch``'s host
    time; ``wp.from_torch`` under Warp's deterministic mode, whose launcher
    needs arrays.  Vector dtypes fold the last axis.  The descriptor keeps
    the tensor alive until the launch has been issued."""
    if wp.config.deterministic is not wp.DeterministicMode.NOT_GUARANTEED:
        return wp.from_torch(t, dtype=dtype)
    from warp._src.types import array_t

    shape = tuple(t.shape)
    es = t.element_size()
    strides = tuple(int(x) * es for x in t.stride())
    if hasattr(dtype, "_shape_"):
        shape, strides = shape[:-1], strides[:-1]
    d = array_t(t.data_ptr(), 0, len(shape), shape, strides)
    d._owner = t
    return d


def _cut_arrays(cut: OctreeCut):
    """Kernel arguments of a cut for ``_k_interp_rows`` (cached on the cut)."""
    def make():
        zs, zs_sorted = _zs_sorted(cut)
        keep = cut.keep_elem
        tab = _slave_table(cut)
        dev = cut.device
        if tab is None:
            srow = torch.full((max(cut.n_nodes, 1),), -1, dtype=torch.long, device=dev)
            smast = torch.zeros((1, 4), dtype=torch.long, device=dev)
            sw = torch.zeros((1, 4), dtype=torch.float64, device=dev)
        else:
            srow, smast, sw = tab
            srow, smast, sw = _nz(srow.contiguous()), smast.contiguous(), sw.contiguous()
        t = dict(
            zs_sorted=zs_sorted.contiguous(), zorder=cut.zorder.contiguous(), zs=zs.contiguous(),
            lvl=cut.elem_level.to(torch.int32).contiguous(), code=cut.elem_code.contiguous(),
            el=cut.elements.long().contiguous(),
            keep=(keep.to(torch.uint8).contiguous() if keep is not None
                  else torch.zeros(1, dtype=torch.uint8, device=dev)),
            srow=srow, smast=smast, sw=sw, has_s=int(tab is not None), has_keep=int(keep is not None))
        t["args"] = [
            cut.depth, cut.n_elems, _w(_nz(t["zs_sorted"]), wp.int64), _w(_nz(t["zorder"]), wp.int64),
            _w(_nz(t["zs"]), wp.int64), _w(_nz(t["lvl"]), wp.int32), _w(_nz(t["code"]), wp.int64),
            _w(_nz(t["el"]), wp.int64), t["has_keep"], _w(t["keep"], wp.uint8), t["has_s"],
            _w(t["srow"], wp.int64), _w(t["smast"], wp.int64), _w(t["sw"], wp.float64)]
        return t
    return _cached(cut, "warp_rows", make)


@wp.kernel(enable_backward=False)
def _k_rows_scatter(
    indptr: wp.array(dtype=wp.int64), cols: wp.array2d(dtype=wp.int64), w: wp.array2d(dtype=wp.float64),
    nnz: wp.int64, with_rows: int, out_r: wp.array(dtype=wp.int64), out_c: wp.array(dtype=wp.int64),
    out_w: wp.array(dtype=wp.float64),
):
    # Row p's entries (its first indptr[p + 1] - indptr[p] slots) at indptr[p]:
    # the row-major order of a boolean mask over the padded slots.
    p = wp.tid()
    a = indptr[p]
    n = indptr[p + 1] - a
    for j in range(int(n)):
        d = a + wp.int64(j)
        if d < nnz:
            out_c[d] = cols[p, j]
            out_w[d] = w[p, j]
            if with_rows != 0:
                out_r[d] = wp.int64(p)


@dataclass
class InterpRows:
    """Rows of ``interp_rows`` (padded layout, see the section comment)."""

    elem: torch.Tensor  # int64 [P], -1: no row
    cols: torch.Tensor  # int64 [P, ROW_W]
    w: torch.Tensor  # float64 [P, ROW_W]
    cnt: torch.Tensor  # int32 [P]
    err: torch.Tensor  # int32 [1], 1: a hanging master is a slave

    def to_csr(self, n_nnz: Optional[int] = None, rows: bool = False):
        """``(indptr, cols, w)``: the rows as a CSR (one host read unless
        ``n_nnz``, the entry count ``cnt.sum()``, is given).  ``rows=True`` also returns each entry's row
        (``(indptr, rows, cols, w)``).  The entries are gathered by one
        kernel in the order of a boolean mask over the padded slots (no host
        read for the mask)."""
        cnt = self.cnt.to(torch.int64)
        P = cnt.numel()
        dev = cnt.device
        indptr = torch.zeros(P + 1, dtype=torch.int64, device=dev)
        indptr[1:] = torch.cumsum(cnt, 0)
        nnz = int(indptr[-1]) if n_nnz is None else n_nnz
        total = nnz
        oc = torch.empty(total, dtype=torch.int64, device=dev)
        ow = torch.empty(total, dtype=torch.float64, device=dev)
        orow = torch.empty(total if rows else 0, dtype=torch.int64, device=dev)
        if P and total:
            wdev = wp.device_from_torch(dev)
            stream = wp.stream_from_torch(torch.cuda.current_stream(dev)) if wdev.is_cuda else None
            wp.launch(_k_rows_scatter, dim=P, device=wdev, stream=stream, inputs=[
                _w(indptr, wp.int64), _w(self.cols.contiguous(), wp.int64), _w(self.w.contiguous(), wp.float64),
                wp.int64(total), int(rows), _w(_nz(orow), wp.int64), _w(oc, wp.int64), _w(ow, wp.float64)])
        if rows:
            return indptr, orow, oc, ow
        return indptr, oc, ow


def interp_rows(cut: OctreeCut, u: torch.Tensor) -> InterpRows:
    """Interpolation rows of the points ``u [P, 3]`` (float64, the cut's
    finest-lattice units) in ``cut``: the leaf whose closure holds the point
    (``_locate_closed``), the trilinear weights, hanging slaves folded into
    their masters (``_fold_slaves``), duplicates merged (``_coalesce``).
    Points in no active leaf get no row (``elem`` -1).  No host read."""
    dev = cut.device
    wdev = wp.device_from_torch(dev)
    u = u.to(device=dev, dtype=torch.float64).contiguous()
    P = u.shape[0]
    cols = torch.empty((max(P, 1), ROW_W), dtype=torch.int64, device=dev)
    ws = torch.empty((max(P, 1), ROW_W), dtype=torch.float64, device=dev)
    cnt = torch.zeros(max(P, 1), dtype=torch.int32, device=dev)
    elem = torch.full((max(P, 1),), -1, dtype=torch.int64, device=dev)
    err = torch.zeros(1, dtype=torch.int32, device=dev)
    if P and cut.n_elems:
        e_in = torch.full((P,), -2, dtype=torch.int64, device=dev)
        stream = wp.stream_from_torch(torch.cuda.current_stream(dev)) if wdev.is_cuda else None
        wp.launch(_k_interp_rows, dim=P, device=wdev, stream=stream, inputs=_cut_arrays(cut)["args"] + [
            _w(u, wp.vec3d), _w(e_in, wp.int64), 1, _w(cols, wp.int64), _w(ws, wp.float64), _w(cnt, wp.int32),
            _w(elem, wp.int64), _w(err, wp.int32)])
    return InterpRows(elem[:P], cols[:P], ws[:P], cnt[:P], err)

