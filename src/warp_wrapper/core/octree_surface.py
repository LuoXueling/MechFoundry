"""Filled lattice, marching-cubes surface and hole check (stages C4a, C4b).

The surface that selectors resolve against, and the SDF grid they ray-march,
both come from one filled lattice: the finest lattice of the octree mesh's
bounding box.  Before C4a, every lattice point that was not a mesh node kept
the "outside" fill value, so the interior lattice points of coarse interior
leaves made small closed surfaces inside the body (false inner shells).

**The fill rule.**  One value per lattice point:

* a mesh node takes its own SDF value;
* any other point inside a leaf takes the trilinear value of that leaf, from
  its eight corner values; a point on a face, edge or corner shared by leaves
  of different sizes takes the value of the finest of them;
* a point in no leaf (trimmed or clipped away) takes the "outside" value;
* one layer of "outside" points pads the lattice on all six sides, so a body
  that touches the clip box or the domain is closed there.

"Outside" is ``OUTSIDE_FACTOR`` (10^3) times the bounding-box span (it was 1x
before C4a), so the cap that the pad adds lies on the clip plane to within
10^-3 of a cell.

Trimmed leaves have positive SDF at every corner, so "outside" agrees with
them.  Non-finite node values are treated as "outside".

**Why the surface is closed.**  Marching cubes on a full lattice with one value
per point is closed if (1) the case table resolves ambiguous faces the same
way from both sides, (2) a value of exactly 0 always counts on the same side
and no triangle is dropped, and (3) the surface does not reach the edge of
the lattice.  ``wp.MarchingCubes`` uses one predicate ``v >= threshold`` for
cell cases and edge vertices (so 0 is "outside" everywhere) and indexes
vertices by lattice edge, keeping zero-area triangles; ``tests/test_octree_
surface.py`` checks (1) on random fields.  The pad gives (3).

**Sparse extraction (C4b).**  ``sparse_lattice_surface`` runs marching cubes
on the filled lattice over the cells that can cross only (see its docstring
for why the others cannot), with ``wp.MarchingCubes``' tables and vertex
arithmetic: its output equals ``wp.MarchingCubes`` on ``fill_dense_lattice``
bit for bit, vertex order included, without any array of the lattice's size.
``filled_lattice_surface`` (the Nitsche selector surface) and
``extract_finest_surface`` (an ``OctreeCut``) use it.  The dense lattice is
still the selectors' SDF grid; ``FilledLattice`` builds it on first access.

**Thin features.**  Inside a coarse leaf the values are trilinear, so a
feature thinner than the leaf is lost (the surface stays closed).
``coarse_crossings`` reports the leaves coarser than the finest level that the
filled lattice crosses (the sparse path reports the same counts);
``lost_crossings`` compares with a reference SDF.

``fill_lattice_values`` evaluates the same rule at arbitrary lattice points of
an ``OctreeCut`` (``locate`` from C1a).  ``fill_dense_lattice`` enumerates each
leaf's lattice points directly, which costs one pass over the lattice.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
import warp as wp

__all__ = [
    "FilledLattice",
    "SurfaceTopology",
    "lattice_indices",
    "fill_dense_lattice",
    "fill_lattice_values",
    "sparse_lattice_surface",
    "SparseSurface",
    "surface_boundary_edges",
    "surface_components",
    "surface_topology",
    "coarse_crossings",
    "lost_crossings",
    "filled_lattice_surface",
    "extract_finest_surface",
    "SurfaceMesh",
]

# The "outside" value, in units of the bounding-box span.  Large, so that a
# cap closed by the pad lies on the clip plane: its marching-cubes vertex sits
# |s| / (outside + |s|) of a cell beyond the last node, below 1e-3 cell.  Only
# signs and these vertex positions read it (the selectors' ray marcher stops
# at the first sign change; its "no hit" value is 1e30).
OUTSIDE_FACTOR = 1.0e3

# Points evaluated per chunk in the leaf-by-leaf fill (float64 values, int64
# indices and weights: about 50 bytes each, so about 100 MB per chunk).
_CHUNK_POINTS = 1 << 21


# ---------------------------------------------------------------------------
# Fill rule
# ---------------------------------------------------------------------------


def _trilinear(cv: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Trilinear value from VTK-ordered corner values.

    ``cv``: ``[..., 8]`` corner values (VTK hex order); ``w``: ``[..., 3]``
    local coordinates in ``[0, 1]``.  Nested lerps along x, then y, then z: on
    a face (a coordinate exactly 0 or 1) the result depends only on that
    face's corners and is bitwise the same from both leaves that share it.
    """
    x, y, z = w[..., 0], w[..., 1], w[..., 2]
    ox, oy, oz = 1.0 - x, 1.0 - y, 1.0 - z
    c00 = cv[..., 0] * ox + cv[..., 1] * x  # y=0, z=0
    c10 = cv[..., 3] * ox + cv[..., 2] * x  # y=1, z=0
    c01 = cv[..., 4] * ox + cv[..., 5] * x  # y=0, z=1
    c11 = cv[..., 7] * ox + cv[..., 6] * x  # y=1, z=1
    c0 = c00 * oy + c10 * y
    c1 = c01 * oy + c11 * y
    return c0 * oz + c1 * z


def lattice_indices(nodes: torch.Tensor, lo: torch.Tensor, h: torch.Tensor, npa) -> torch.Tensor:
    """Bounding-box lattice index ``[V, 3]`` of each node.

    The same rounding as the pre-C4a scatter (float32 ``(x - lo) / h``,
    rounded and clamped to the lattice).
    """
    idx = ((nodes - lo.unsqueeze(0)) / h.unsqueeze(0).clamp(min=1e-10)).round().long()
    idx_max = torch.tensor([int(n) - 1 for n in npa], dtype=torch.long, device=idx.device)
    return torch.max(torch.zeros_like(idx), torch.min(idx, idx_max.unsqueeze(0)))


def _leaf_boxes(node_idx: torch.Tensor, elements: torch.Tensor):
    """Anchor (corner 0) and per-axis extent of each element on the lattice."""
    el = elements.long()
    a = node_idx[el[:, 0]]
    ext = node_idx[el[:, 6]] - a
    if el.shape[0] and not bool((ext > 0).all()):
        raise ValueError(
            "elements are not lattice-aligned boxes (corner 6 must lie above corner 0)"
        )
    return a, ext


def _box_offsets(e, device) -> torch.Tensor:
    ex, ey, ez = (int(v) for v in e)
    g = torch.stack(
        torch.meshgrid(
            torch.arange(ex + 1, device=device),
            torch.arange(ey + 1, device=device),
            torch.arange(ez + 1, device=device),
            indexing="ij",
        ),
        dim=-1,
    )
    return g.reshape(-1, 3)


def _groups_coarse_first(ext: torch.Tensor):
    """Distinct extents, largest volume first (finer leaves overwrite)."""
    if ext.shape[0] == 0:
        return []
    uniq, inv = torch.unique(ext, dim=0, return_inverse=True)
    vol = uniq.prod(dim=1)
    order = torch.argsort(vol, descending=True, stable=True)
    return [(uniq[g], torch.nonzero(inv == g).squeeze(1)) for g in order.tolist()]


def fill_dense_lattice(
    node_idx: torch.Tensor,
    node_sdf: torch.Tensor,
    elements: torch.Tensor,
    npa,
    outside: float,
    pad: int = 1,
) -> torch.Tensor:
    """The filled lattice ``[nx + 2 pad, ny + 2 pad, nz + 2 pad]`` (float32).

    Args:
        node_idx: ``[V, 3]`` lattice index of each node (``lattice_indices``).
        node_sdf: ``[V]`` nodal SDF.
        elements: ``[M, 8]`` hex connectivity, VTK corner order.
        npa: lattice points per axis, without the pad.
        outside: the value of points in no leaf and of the pad (positive).
        pad: layers of ``outside`` around the lattice.
    """
    if not outside > 0.0:
        raise ValueError("the outside value must be positive")
    dev = node_sdf.device
    shape = tuple(int(n) + 2 * pad for n in npa)
    vals = torch.full(shape, float(outside), dtype=torch.float32, device=dev)
    sdf = node_sdf.to(torch.float32)
    sdf = torch.where(torch.isfinite(sdf), sdf, torch.full_like(sdf, float(outside)))
    sdf64 = sdf.to(torch.float64)
    idx = node_idx.long().to(dev)
    el = elements.long().to(dev)
    a, ext = _leaf_boxes(idx, el)
    for e, members in _groups_coarse_first(ext):
        if bool((e == 1).all()):
            continue  # unit leaves have no lattice points besides their nodes
        off = _box_offsets(e, dev)
        w = off.to(torch.float64) / e.to(torch.float64)
        per = max(1, _CHUNK_POINTS // off.shape[0])
        for s in range(0, members.numel(), per):
            m = members[s:s + per]
            cv = sdf64[el[m]]  # [G, 8]
            v = _trilinear(cv[:, None, :], w[None, :, :])  # [G, P]
            p = a[m][:, None, :] + off[None, :, :] + pad
            vals[p[..., 0].reshape(-1), p[..., 1].reshape(-1), p[..., 2].reshape(-1)] = (
                v.reshape(-1).to(torch.float32)
            )
    pi = idx + pad
    vals[pi[:, 0], pi[:, 1], pi[:, 2]] = sdf
    return vals


def fill_lattice_values(cut, ijk: torch.Tensor, outside: float) -> torch.Tensor:
    """The fill rule at lattice points ``ijk [P, 3]`` of an ``OctreeCut``.

    ``ijk`` are integer finest-lattice coordinates in the cut's frame (they may
    lie outside the cube).  Nodes take ``cut.node_sdf``; other points take the
    trilinear value of the finest leaf among those touching them; points in
    no (kept) leaf take ``outside``.  Returns float32 ``[P]``.
    """
    from .octree_cut import locate, node_key

    if cut.node_sdf is None:
        raise ValueError("the cut carries no node SDF")
    dev = cut.device
    ijk = ijk.long().to(dev)
    P = ijk.shape[0]
    N = 1 << cut.depth
    sdf = cut.node_sdf.to(torch.float32)
    sdf = torch.where(torch.isfinite(sdf), sdf, torch.full_like(sdf, float(outside)))
    out = torch.full((P,), float(outside), dtype=torch.float32, device=dev)
    if P == 0:
        return out

    best_lv = torch.full((P,), -1, dtype=torch.long, device=dev)
    best_el = torch.full((P,), -1, dtype=torch.long, device=dev)
    lv_all = cut.elem_level.long()
    keep = cut.keep_elem
    u = ijk.to(torch.float64)
    for dx in (-0.5, 0.5):
        for dy in (-0.5, 0.5):
            for dz in (-0.5, 0.5):
                c = u + torch.tensor([dx, dy, dz], dtype=torch.float64, device=dev)
                inside = ((c > 0) & (c < N)).all(dim=1)
                e, _ = locate(cut, c, coords="lattice")
                e = torch.where(inside, e, torch.full_like(e, -1))
                if keep is not None:
                    e = torch.where(e >= 0, torch.where(keep[e.clamp(min=0)], e, -1), e)
                lv = torch.where(e >= 0, lv_all[e.clamp(min=0)], torch.full_like(e, -1))
                better = lv > best_lv
                best_lv = torch.where(better, lv, best_lv)
                best_el = torch.where(better, e, best_el)

    has = best_el >= 0
    if bool(has.any()):
        el = best_el[has]
        scale = (torch.ones_like(el) << (cut.depth - lv_all[el])).to(torch.float64)
        anchor = cut.elem_anchor[el].to(torch.float64)
        w = (u[has] - anchor) / scale.unsqueeze(1)
        cv = sdf.to(torch.float64)[cut.elements[el].long()]
        out[has] = _trilinear(cv, w).to(torch.float32)

    in_cube = ((ijk >= 0) & (ijk <= N)).all(dim=1)
    if bool(in_cube.any()):
        q = torch.nonzero(in_cube).squeeze(1)
        nid = cut.node_keyset.find(node_key(ijk[q], cut.depth))
        hit = nid >= 0
        out[q[hit]] = sdf[nid[hit]]
    return out


# ---------------------------------------------------------------------------
# Sparse marching cubes on surface cells (stage C4b)
# ---------------------------------------------------------------------------

# VTK hex corner order; it is also ``wp.MarchingCubes``' corner order (corner
# k is bit k of the case code): x = ((k + 1) >> 1) & 1, y = (k >> 1) & 1,
# z = k >> 2.
_CORNERS = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))

_MC_TABLES: dict = {}


def _mc_tables(device):
    """``wp.MarchingCubes``' own tables on ``device`` (torch and Warp views).

    They are imported, not copied, so that the sparse surface is triangulated
    exactly as the dense one (the equivalence tests compare the two).
    """
    key = str(device)
    t = _MC_TABLES.get(key)
    if t is None:
        from warp._src import marching_cubes as wmc

        if tuple(tuple(c) for c in wmc.MC_CUBE_CORNER_OFFSETS) != _CORNERS:
            raise RuntimeError("wp.MarchingCubes changed its corner order")
        t = {
            "range": torch.tensor(wmc.MC_CASE_TO_TRI_RANGE, dtype=torch.int32, device=device),
            "local": torch.tensor(wmc.MC_TRI_LOCAL_INDICES, dtype=torch.int32, device=device),
            "edge": torch.tensor(wmc._MC_EDGE_OFFSETS, dtype=torch.int32, device=device).reshape(-1),
        }
        t["wp"] = {k: wp.from_torch(v, dtype=wp.int32) for k, v in t.items()}
        _MC_TABLES[key] = t
    return t


@wp.func
def _morton(g: wp.vec3i, depth: int) -> wp.int64:
    """``octree_cut.morton_encode``: bit b of x, y, z goes to 3b+2, 3b+1, 3b."""
    code = wp.int64(0)
    for b in range(depth):
        code = code | (wp.int64((g[0] >> b) & 1) << wp.int64(3 * b + 2))
        code = code | (wp.int64((g[1] >> b) & 1) << wp.int64(3 * b + 1))
        code = code | (wp.int64((g[2] >> b) & 1) << wp.int64(3 * b))
    return code


@wp.func
def _locate(
    c: wp.vec3i,
    zs: wp.array(dtype=wp.int64),
    vol: wp.array(dtype=wp.int64),
    order: wp.array(dtype=wp.int32),
    shift: wp.vec3i,
    depth: int,
) -> int:
    """Leaf holding the lattice cell with lower corner ``c``, or -1."""
    g = c + shift
    n = 1 << depth
    if g[0] < 0 or g[1] < 0 or g[2] < 0 or g[0] >= n or g[1] >= n or g[2] >= n:
        return -1
    q = _morton(g, depth)
    lo = int(0)
    hi = zs.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if zs[mid] <= q:
            lo = mid + 1
        else:
            hi = mid
    pos = lo - 1
    if pos < 0:
        return -1
    if q < zs[pos] + vol[pos]:
        return order[pos]
    return -1


@wp.func
def _octant(b: int) -> wp.vec3i:
    return wp.vec3i((b & 1) - 1, ((b >> 1) & 1) - 1, (b >> 2) - 1)


@wp.kernel(enable_backward=False)
def _node_octants_kernel(
    node_ijk: wp.array(dtype=wp.vec3i),
    node_val: wp.array(dtype=wp.float32),
    mask: wp.array(dtype=wp.int32),
    zs: wp.array(dtype=wp.int64),
    vol: wp.array(dtype=wp.int64),
    order: wp.array(dtype=wp.int32),
    shift: wp.vec3i,
    depth: int,
    exposed: wp.array(dtype=wp.int32),
    lmin: wp.array(dtype=wp.float32),
    lmax: wp.array(dtype=wp.float32),
    lexp: wp.array(dtype=wp.int32),
):
    """For each node, the cells around it that no leaf has as a corner cell:
    a leaf it hangs on (its value joins the leaf's sign range) or no leaf
    (the node is exposed; the leaves it hangs on are marked)."""
    i = wp.tid()
    m = mask[i]
    if m == 255:
        return
    p = node_ijk[i]
    v = node_val[i]
    e = int(0)
    for b in range(8):
        if ((m >> b) & 1) == 0:
            lf = _locate(p + _octant(b), zs, vol, order, shift, depth)
            if lf < 0:
                e = 1
            else:
                wp.atomic_min(lmin, lf, v)
                wp.atomic_max(lmax, lf, v)
    exposed[i] = e
    if e == 1:
        for b in range(8):
            if ((m >> b) & 1) == 0:
                lf = _locate(p + _octant(b), zs, vol, order, shift, depth)
                if lf >= 0:
                    lexp[lf] = 1


@wp.kernel(enable_backward=False)
def _emit_cells_kernel(
    anchor: wp.array(dtype=wp.vec3i),
    ext: wp.array(dtype=wp.int32),
    mixed: wp.array(dtype=wp.int32),
    end: wp.array(dtype=wp.int64),
    zs: wp.array(dtype=wp.int64),
    vol: wp.array(dtype=wp.int64),
    order: wp.array(dtype=wp.int32),
    shift: wp.vec3i,
    depth: int,
    pad: int,
    cd1: wp.int64,
    cd2: wp.int64,
    out: wp.array(dtype=wp.int64),
):
    """One candidate slot (padded C-order cell index; -1 = none).  A leaf's
    slots are all its cells if its closed-box nodes have mixed signs, then
    its one-cell shell if that is searched (a shell cell inside a leaf gives
    -1).  ``end`` is the inclusive sum of the slot counts."""
    i = wp.int64(wp.tid())
    lo = int(0)
    hi = end.shape[0]
    while lo < hi:  # first leaf with end > i
        mid = (lo + hi) // 2
        if end[mid] <= i:
            lo = mid + 1
        else:
            hi = mid
    l = lo
    e = ext[l]
    a = anchor[l]
    e64 = wp.int64(e)
    e3 = e64 * e64 * e64
    j = i - (end[l - 1] if l > 0 else wp.int64(0))
    c = wp.vec3i(0, 0, 0)
    inside = bool(False)
    if mixed[l] != 0:
        if j < e3:
            c = a + wp.vec3i(int(j // (e64 * e64)), int((j // e64) % e64), int(j % e64))
            inside = True
        else:
            j = j - e3
    if not inside:
        # shell of the cube [-1, e]^3 around [0, e)^3: the two caps z = -1
        # and z = e, then for each z in [0, e) the ring of the square
        L = e64 + wp.int64(2)
        cap = L * L
        x = int(0)
        y = int(0)
        z = int(0)
        if j < wp.int64(2) * cap:
            z = wp.where(j < cap, -1, e)
            r = j % cap
            x = int(r // L) - 1
            y = int(r % L) - 1
        else:
            r = j - wp.int64(2) * cap
            ring = wp.int64(4) * (e64 + wp.int64(1))
            z = int(r // ring)
            t = int(r % ring)
            n = e + 2
            if t < n:
                x = t - 1
                y = -1
            elif t < 2 * n:
                x = t - n - 1
                y = e
            elif t < 2 * n + e:
                x = -1
                y = t - 2 * n
            else:
                x = e
                y = t - 2 * n - e
        c = a + wp.vec3i(x, y, z)
        if _locate(c, zs, vol, order, shift, depth) >= 0:
            out[i] = wp.int64(-1)
            return
    out[i] = (wp.int64(c[0] + pad) * cd1 + wp.int64(c[1] + pad)) * cd2 + wp.int64(c[2] + pad)


@wp.kernel(enable_backward=False)
def _corner_keys_kernel(
    cid: wp.array(dtype=wp.int64),
    cd1: wp.int64,
    cd2: wp.int64,
    d1: wp.int64,
    d2: wp.int64,
    out: wp.array(dtype=wp.int64),
):
    """Padded C-order point index of the 8 corners (VTK order) of each cell."""
    c = wp.tid()
    q = cid[c]
    cx = q // (cd1 * cd2)
    cy = (q // cd2) % cd1
    cz = q % cd2
    for k in range(8):
        x = cx + wp.int64(((k + 1) >> 1) & 1)
        y = cy + wp.int64((k >> 1) & 1)
        z = cz + wp.int64(k >> 2)
        out[c * 8 + k] = (x * d1 + y) * d2 + z


@wp.kernel(enable_backward=False)
def _point_values_kernel(
    pkey: wp.array(dtype=wp.int64),
    nkey: wp.array(dtype=wp.int64),
    norder: wp.array(dtype=wp.int32),
    node_val: wp.array(dtype=wp.float32),
    ext: wp.array(dtype=wp.int32),
    zs: wp.array(dtype=wp.int64),
    vol: wp.array(dtype=wp.int64),
    order: wp.array(dtype=wp.int32),
    shift: wp.vec3i,
    depth: int,
    pad: int,
    d1: wp.int64,
    d2: wp.int64,
    outside: wp.float32,
    val: wp.array(dtype=wp.float32),
    leaf: wp.array(dtype=wp.int32),
):
    """A node's value, else the finest leaf touching the point (its value is
    interpolated afterwards, in torch, with the dense fill's arithmetic),
    else "outside"."""
    i = wp.tid()
    q = pkey[i]
    lo = int(0)
    hi = nkey.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if nkey[mid] < q:
            lo = mid + 1
        else:
            hi = mid
    leaf[i] = -1
    if lo < nkey.shape[0]:
        if nkey[lo] == q:
            val[i] = node_val[norder[lo]]
            return
    p = wp.vec3i(int(q // (d1 * d2)) - pad, int((q // d2) % d1) - pad, int(q % d2) - pad)
    best = int(-1)
    best_e = int(2147483647)
    for b in range(8):
        lf = _locate(p + _octant(b), zs, vol, order, shift, depth)
        if lf >= 0:
            if ext[lf] < best_e:
                best = lf
                best_e = ext[lf]
    val[i] = outside
    leaf[i] = best


@wp.kernel(enable_backward=False)
def _cases_kernel(
    pinv: wp.array(dtype=wp.int64),
    pval: wp.array(dtype=wp.float32),
    tri_range: wp.array(dtype=wp.int32),
    cases: wp.array(dtype=wp.int32),
    ntri: wp.array(dtype=wp.int64),
):
    """Marching-cubes case (``v >= 0`` sets bit k) and triangle count."""
    c = wp.tid()
    code = int(0)
    for k in range(8):
        if pval[int(pinv[c * 8 + k])] >= 0.0:
            code = code | (1 << k)
    cases[c] = code
    ntri[c] = wp.int64((tri_range[code + 1] - tri_range[code]) // 3)


@wp.kernel(enable_backward=False)
def _triangles_kernel(
    cid: wp.array(dtype=wp.int64),
    cases: wp.array(dtype=wp.int32),
    ntri: wp.array(dtype=wp.int64),
    start: wp.array(dtype=wp.int64),
    tri_range: wp.array(dtype=wp.int32),
    tri_local: wp.array(dtype=wp.int32),
    edge_off: wp.array(dtype=wp.int32),
    cd1: wp.int64,
    cd2: wp.int64,
    d1: wp.int64,
    d2: wp.int64,
    out: wp.array(dtype=wp.int64),
):
    """Lattice edge (``point * 3 + axis``) of each triangle corner, in
    ``wp.MarchingCubes``' table order."""
    c = wp.tid()
    n = ntri[c]
    if n == wp.int64(0):
        return
    q = cid[c]
    cx = q // (cd1 * cd2)
    cy = (q // cd2) % cd1
    cz = q % cd2
    r0 = int(tri_range[cases[c]])
    s = start[c]
    nt = int(n)
    for t in range(nt):
        for j in range(3):
            le = int(tri_local[r0 + 3 * int(t) + int(j)])
            x = cx + wp.int64(edge_off[4 * le + 0])
            y = cy + wp.int64(edge_off[4 * le + 1])
            z = cz + wp.int64(edge_off[4 * le + 2])
            out[(s + wp.int64(t)) * wp.int64(3) + wp.int64(j)] = ((x * d1 + y) * d2 + z) * wp.int64(3) + wp.int64(edge_off[4 * le + 3])


@wp.func
def _find_sorted(keys: wp.array(dtype=wp.int64), q: wp.int64) -> int:
    lo = int(0)
    hi = keys.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if keys[mid] < q:
            lo = mid + 1
        else:
            hi = mid
    return lo


@wp.kernel(enable_backward=False)
def _edge_vertices_kernel(
    ekey: wp.array(dtype=wp.int64),
    pkey: wp.array(dtype=wp.int64),
    pval: wp.array(dtype=wp.float32),
    d1: wp.int64,
    d2: wp.int64,
    threshold: wp.float32,
    domain_bounds_lower_corner: wp.vec3,
    grid_pos_delta: wp.vec3,
    verts_pos_out: wp.array(dtype=wp.vec3),
):
    """Vertex on a lattice edge with ``wp.MarchingCubes``' arithmetic
    (``extract_vertices_kernel``), so that positions agree bit for bit."""
    tid = wp.tid()
    q = ekey[tid]
    lo_key = q // wp.int64(3)
    t_side = int(q % wp.int64(3))
    ti = int(lo_key // (d1 * d2))
    tj = int((lo_key // d2) % d1)
    tk = int(lo_key % d2)
    hi_key = lo_key + wp.where(t_side == 0, d1 * d2, wp.where(t_side == 1, d2, wp.int64(1)))
    this_val = pval[_find_sorted(pkey, lo_key)]
    opp_val = pval[_find_sorted(pkey, hi_key)]
    i_opp = ti + wp.where(t_side == 0, 1, 0)
    j_opp = tj + wp.where(t_side == 1, 1, 0)
    k_opp = tk + wp.where(t_side == 2, 1, 0)
    t_interp = (threshold - this_val) / (opp_val - this_val)
    t_interp = wp.clamp(t_interp, 0.0, 1.0)
    this_pos = domain_bounds_lower_corner + wp.vec3(
        wp.float32(ti) * grid_pos_delta.x,
        wp.float32(tj) * grid_pos_delta.y,
        wp.float32(tk) * grid_pos_delta.z,
    )
    opp_pos = domain_bounds_lower_corner + wp.vec3(
        wp.float32(i_opp) * grid_pos_delta.x,
        wp.float32(j_opp) * grid_pos_delta.y,
        wp.float32(k_opp) * grid_pos_delta.z,
    )
    verts_pos_out[tid] = wp.lerp(this_pos, opp_pos, t_interp)


@wp.func
def _corner_octant_bit(k: int) -> int:
    """Bit of the cell a leaf occupies around its corner k (VTK order): the
    cell ``node - offset_k``, octant ``o = -offset_k``, bit ``sum (o_i + 1) 2^i``."""
    x = ((k + 1) >> 1) & 1
    y = (k >> 1) & 1
    z = k >> 2
    return (1 - x) + 2 * (1 - y) + 4 * (1 - z)


@wp.kernel(enable_backward=False)
def _leaf_kernel(
    el: wp.array2d(dtype=wp.int32),
    node_ijk: wp.array(dtype=wp.vec3i),
    node_val: wp.array(dtype=wp.float32),
    anchor: wp.array(dtype=wp.vec3i),
    ext: wp.array(dtype=wp.int32),
    lmin: wp.array(dtype=wp.float32),
    lmax: wp.array(dtype=wp.float32),
    flags: wp.array(dtype=wp.int32),
    mask: wp.array(dtype=wp.int32),
    err: wp.array(dtype=wp.int32),
):
    """Each leaf's box, its corner sign range and flags (bit 0: a negative
    corner, bit 1: mixed corner signs), and the corner cells of each node."""
    l = wp.tid()
    c0 = node_ijk[el[l, 0]]
    ex = node_ijk[el[l, 6]] - c0
    e = ex[0]
    if e <= 0 or ex[1] != e or ex[2] != e or (e & (e - 1)) != 0:
        wp.atomic_max(err, 0, 1)  # not a cube of power-of-two extent
    anchor[l] = c0
    ext[l] = e
    mn = float(1.0e38)
    mx = float(-1.0e38)
    neg = int(0)
    pos = int(0)
    for k in range(8):
        n = el[l, k]
        v = node_val[n]
        mn = wp.min(mn, v)
        mx = wp.max(mx, v)
        if v < 0.0:
            neg = 1
        else:
            pos = 1
        wp.atomic_add(mask, n, 1 << _corner_octant_bit(k))
    lmin[l] = mn
    lmax[l] = mx
    flags[l] = neg + 2 * (neg * pos)


@wp.kernel(enable_backward=False)
def _morton_kernel(
    anchor: wp.array(dtype=wp.vec3i),
    ext: wp.array(dtype=wp.int32),
    shift: wp.vec3i,
    depth: int,
    zs: wp.array(dtype=wp.int64),
    vol: wp.array(dtype=wp.int64),
    err: wp.array(dtype=wp.int32),
):
    l = wp.tid()
    g = anchor[l] + shift
    e = ext[l]
    if g[0] % e != 0 or g[1] % e != 0 or g[2] % e != 0:
        wp.atomic_max(err, 0, 2)  # not aligned to its size
    zs[l] = _morton(g, depth)
    vol[l] = wp.int64(e) * wp.int64(e) * wp.int64(e)


@wp.kernel(enable_backward=False)
def _leaf_counts_kernel(
    el: wp.array2d(dtype=wp.int32),
    ext: wp.array(dtype=wp.int32),
    lmin: wp.array(dtype=wp.float32),
    lmax: wp.array(dtype=wp.float32),
    flags: wp.array(dtype=wp.int32),
    exposed: wp.array(dtype=wp.int32),
    lexp: wp.array(dtype=wp.int32),
    mixed: wp.array(dtype=wp.int32),
    shell: wp.array(dtype=wp.int32),
    cnt: wp.array(dtype=wp.int64),
    counters: wp.array(dtype=wp.int64),
):
    """Mixed closed-box signs (all cells are candidates) and shell search
    (a negative corner and an exposed node in the closed box); slot counts."""
    l = wp.tid()
    e = wp.int64(ext[l])
    e3 = e * e * e
    m = int(0)
    if lmin[l] < 0.0 and lmax[l] >= 0.0:
        m = 1
    s = int(0)
    if (flags[l] & 1) != 0:
        x = lexp[l]
        for k in range(8):
            x = x | exposed[el[l, k]]
        if x != 0:
            s = 1
    mixed[l] = m
    shell[l] = s
    c = wp.int64(0)
    if m == 1:
        c = e3
        if e > wp.int64(1):
            wp.atomic_add(counters, 0, wp.int64(1))
    if s == 1:
        sh = (e + wp.int64(2)) * (e + wp.int64(2)) * (e + wp.int64(2)) - e3
        c = c + sh
        wp.atomic_add(counters, 1, wp.int64(1))
        wp.atomic_add(counters, 2, sh)
    cnt[l] = c


@wp.kernel(enable_backward=False)
def _node_keys_kernel(node_ijk: wp.array(dtype=wp.vec3i), pad: int, d1: wp.int64, d2: wp.int64,
                      out: wp.array(dtype=wp.int64)):
    i = wp.tid()
    p = node_ijk[i]
    out[i] = (wp.int64(p[0] + pad) * d1 + wp.int64(p[1] + pad)) * d2 + wp.int64(p[2] + pad)


@wp.kernel(enable_backward=False)
def _coarse_cross_kernel(
    anchor: wp.array(dtype=wp.vec3i),
    ext: wp.array(dtype=wp.int32),
    mixed: wp.array(dtype=wp.int32),
    pkey: wp.array(dtype=wp.int64),
    pval: wp.array(dtype=wp.float32),
    pad: int,
    d1: wp.int64,
    d2: wp.int64,
    cross: wp.array(dtype=wp.int32),
):
    """Whether the filled values in a coarse candidate leaf's closed box
    cross 0 (all its lattice points are corners of candidate cells)."""
    l = wp.tid()
    e = ext[l]
    cross[l] = 0
    if mixed[l] == 0 or e == 1:
        return
    a = anchor[l]
    mn = float(1.0e38)
    mx = float(-1.0e38)
    for ix in range(e + 1):
        for iy in range(e + 1):
            for iz in range(e + 1):
                q = (wp.int64(a[0] + ix + pad) * d1 + wp.int64(a[1] + iy + pad)) * d2 + wp.int64(a[2] + iz + pad)
                v = pval[_find_sorted(pkey, q)]
                mn = wp.min(mn, v)
                mx = wp.max(mx, v)
    if mn < 0.0 and mx >= 0.0:
        cross[l] = 1


def _wp(t: torch.Tensor, dtype):
    return wp.from_torch(t.contiguous(), dtype=dtype)


@dataclass
class SparseSurface:
    """Output of ``sparse_lattice_surface``, in padded lattice index space.

    ``verts_idx [V, 3]`` float32 are ``wp.MarchingCubes`` vertex coordinates
    on the padded lattice (lattice point ``i`` at ``i + pad``); ``faces
    [F, 3]`` int32; ``edge_key [V]`` int64 is the vertex's lattice edge,
    ``point_index * 3 + axis`` with ``point_index`` the C-order index of the
    edge's lower point in the padded lattice (the order of ``wp.
    MarchingCubes``' vertices).  ``probe_idx [3]`` is the padded index of the
    node with the smallest value.  ``coarse_crossings`` is the report of
    ``coarse_crossings`` (the dense routine); ``stats`` counts the work.
    """

    verts_idx: torch.Tensor
    faces: torch.Tensor
    edge_key: torch.Tensor
    probe_idx: torch.Tensor
    padded_shape: tuple
    coarse_crossings: dict
    stats: dict


def _decode(key: torch.Tensor, dims) -> torch.Tensor:
    d1, d2 = int(dims[1]), int(dims[2])
    return torch.stack((key // (d1 * d2), (key // d2) % d1, key % d2), dim=1)


def sparse_lattice_surface(
    node_idx: torch.Tensor,
    node_sdf: torch.Tensor,
    elements: torch.Tensor,
    npa,
    outside: float,
    pad: int = 1,
) -> SparseSurface:
    """Marching cubes on the filled, padded lattice, over surface cells only.

    The result equals ``wp.MarchingCubes`` on ``fill_dense_lattice(node_idx,
    node_sdf, elements, npa, outside, pad)`` at threshold 0: the same vertices
    in the same order (bit for bit) and the same triangles.  No array of the
    lattice's size is allocated; the work is proportional to the mesh and to
    the surface.

    **Which cells can cross.**  ``>= 0`` counts as outside, as in marching
    cubes.  A lattice cell lies in one leaf or in no leaf.

    * In a finest leaf, the cell is the leaf; its corners are nodes.
    * In a coarse leaf, every corner value is a convex combination of the
      nodes in the leaf's closed box (its corners and the hanging nodes on its
      faces and edges): interior points interpolate the corners, and a
      boundary point takes the value of the finest leaf touching it, whose
      face or edge lies in the coarse leaf's face or edge (dyadic boxes nest).
      If those nodes all have one sign, so has every sub-cell corner.  This
      also holds in floating point: a lerp of non-negative numbers is ``>=
      0``, and one of negative numbers has a magnitude at least that of the
      smallest corner, so it does not round to zero in float32.
    * A cell in no leaf has "outside" values except at points on the boundary
      of the leaves.  If such a point p is negative, the finest leaf touching
      it has a negative corner (p's value interpolates its corners), and the
      cell lies in that leaf's one-cell shell.  Some node in the leaf's closed
      box then has one of its eight cells in no leaf: walking along the
      leaf's face (or edge) from the uncovered cell, the uncovered region ends
      at a corner of the leaf or at a corner of a smaller leaf beyond the
      face, which is a node of that box.  So only leaves with a negative
      corner and such an "exposed" node need their shell searched.

    Candidates are therefore every cell of the leaves whose closed-box nodes
    have mixed signs (the plan's rules (a) and (b): for a finest leaf, its
    corners), and the cells in no leaf around the leaves just described (the
    pad, and holes left by trimming or clipping).

    **Equal output.**  Values at candidate corners follow the fill rule with
    the dense fill's arithmetic (``_trilinear`` in float64 torch, rounded
    once); cells are visited in the dense order, triangles come from ``wp.
    MarchingCubes``' tables, vertices are numbered by lattice edge as there,
    and positions use its arithmetic (a Warp kernel with its expressions).

    Args: as ``fill_dense_lattice``.  The elements must be octree leaves
    (cubes of power-of-two extent, aligned); ``ValueError`` otherwise.
    Raises ``RuntimeError`` if the surface is empty.
    """
    if not outside > 0.0:
        raise ValueError("the outside value must be positive")
    if pad < 1:
        raise ValueError("the pad must be at least one layer")
    dev = node_sdf.device
    if dev.type == "cuda":  # run the kernels on torch's stream: no cross-stream races
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(dev))):
            return _sparse_surface(node_idx, node_sdf, elements, npa, outside, pad)
    return _sparse_surface(node_idx, node_sdf, elements, npa, outside, pad)


def _sparse_surface(node_idx, node_sdf, elements, npa, outside, pad):
    from .octree_cut import MAX_DEPTH

    dev = node_sdf.device
    wdev = wp.device_from_torch(dev)
    tab = _mc_tables(dev)
    dims = tuple(int(n) + 2 * pad for n in npa)  # padded points per axis
    cdims = tuple(d - 1 for d in dims)  # padded cells per axis
    d1, d2 = wp.int64(dims[1]), wp.int64(dims[2])
    cd1, cd2 = wp.int64(cdims[1]), wp.int64(cdims[2])
    i32, i64, f32 = torch.int32, torch.long, torch.float32

    def launch(kernel, n, *args):
        wp.launch(kernel, dim=n, inputs=list(args), device=wdev)

    M, V = int(elements.shape[0]), int(node_idx.shape[0])
    if M == 0:
        raise ValueError("no elements")
    el = _wp(elements.to(device=dev, dtype=i32), wp.int32).reshape((M, 8))
    idx = _wp(node_idx.to(device=dev, dtype=i32), wp.vec3i)
    vals = node_sdf.to(f32)
    vals = torch.where(torch.isfinite(vals), vals, torch.full_like(vals, float(outside)))
    vals_w = _wp(vals, wp.float32)

    # 1. Leaves: boxes, corner sign ranges, the corner cells of each node.
    anchor = torch.empty((M, 3), dtype=i32, device=dev)
    ext = torch.empty(M, dtype=i32, device=dev)
    lmin = torch.empty(M, dtype=f32, device=dev)
    lmax = torch.empty(M, dtype=f32, device=dev)
    flags = torch.empty(M, dtype=i32, device=dev)
    mask = torch.zeros(V, dtype=i32, device=dev)
    err = torch.zeros(1, dtype=i32, device=dev)
    anchor_w, ext_w, err_w = _wp(anchor, wp.vec3i), _wp(ext, wp.int32), _wp(err, wp.int32)
    launch(_leaf_kernel, M, el, idx, vals_w, anchor_w, ext_w, _wp(lmin, wp.float32), _wp(lmax, wp.float32),
           _wp(flags, wp.int32), _wp(mask, wp.int32), err_w)
    cmixed = (flags & 2) != 0  # corner signs (for the coarse-crossing report)

    # The lattice shift that aligns every leaf to its size (from a largest
    # leaf) and the Morton depth that covers the padded lattice and the cells
    # around it.
    big = torch.argmax(ext)
    head = torch.cat([err, ext[big].reshape(1), anchor[big]]).tolist()
    if head[0]:
        raise ValueError("elements are not cubes of power-of-two extent on the lattice: not an octree")
    emax = head[1]
    lo, hi = -pad - 1, max(int(n) for n in npa) + pad
    shift = []
    for v in head[2:]:
        r = (-v) % emax
        shift.append(r + max(0, -((r + lo) // emax)) * emax)  # >= -lo, = r (mod emax)
    depth = max(emax.bit_length() - 1, (hi + max(shift)).bit_length())
    if depth > MAX_DEPTH:
        raise ValueError("lattice too large for Morton codes")
    shift_w = wp.vec3i(*shift)
    zs = torch.empty(M, dtype=i64, device=dev)
    vol = torch.empty(M, dtype=i64, device=dev)
    launch(_morton_kernel, M, anchor_w, ext_w, shift_w, depth, _wp(zs, wp.int64), _wp(vol, wp.int64), err_w)
    zs, order = torch.sort(zs)
    vol = vol[order]
    order = order.to(i32)
    loc = [_wp(zs, wp.int64), _wp(vol, wp.int64), _wp(order, wp.int32), shift_w, depth]

    # 2. Cells around each node that no leaf has as a corner cell: a leaf the
    #    node hangs on (sign range) or no leaf (the node is exposed).
    exposed = torch.zeros(V, dtype=i32, device=dev)
    lexp = torch.zeros(M, dtype=i32, device=dev)
    launch(_node_octants_kernel, V, idx, vals_w, _wp(mask, wp.int32), *loc, _wp(exposed, wp.int32),
           _wp(lmin, wp.float32), _wp(lmax, wp.float32), _wp(lexp, wp.int32))

    # 3. Candidate cells.
    mixed = torch.empty(M, dtype=i32, device=dev)
    shell = torch.empty(M, dtype=i32, device=dev)
    cnt = torch.empty(M, dtype=i64, device=dev)
    counters = torch.zeros(3, dtype=i64, device=dev)  # coarse candidates, shell leaves, shell cells
    launch(_leaf_counts_kernel, M, el, ext_w, _wp(lmin, wp.float32), _wp(lmax, wp.float32), _wp(flags, wp.int32),
           _wp(exposed, wp.int32), _wp(lexp, wp.int32), _wp(mixed, wp.int32), _wp(shell, wp.int32),
           _wp(cnt, wp.int64), _wp(counters, wp.int64))
    end = torch.cumsum(cnt, 0)
    head = torch.cat([end[-1:], err.to(i64), counters]).tolist()
    if head[1]:
        raise ValueError("elements are not aligned to their size: not an octree")
    n_slots, n_coarse, n_shell, n_shell_cells = head[0], head[2], head[3], head[4]
    slots = torch.empty(n_slots, dtype=i64, device=dev)
    launch(_emit_cells_kernel, n_slots, anchor_w, ext_w, _wp(mixed, wp.int32), _wp(end, wp.int64), *loc, pad,
           cd1, cd2, _wp(slots, wp.int64))
    cid = torch.unique(slots)  # sorted: the dense order; -1 (a covered shell cell) first
    if cid.numel() and int(cid[0]) < 0:
        cid = cid[1:]
    C = int(cid.numel())
    if C == 0:
        raise RuntimeError("marching cubes produced an empty surface: the filled lattice has no zero crossing")
    cid_w = _wp(cid, wp.int64)

    # 4. Fill values at their corners.
    pkey_all = torch.empty(C * 8, dtype=i64, device=dev)
    launch(_corner_keys_kernel, C, cid_w, cd1, cd2, d1, d2, _wp(pkey_all, wp.int64))
    pkey, pinv = torch.unique(pkey_all, return_inverse=True)
    P = int(pkey.numel())
    nkey = torch.empty(V, dtype=i64, device=dev)
    launch(_node_keys_kernel, V, idx, pad, d1, d2, _wp(nkey, wp.int64))
    nkey, norder = torch.sort(nkey)
    pv = torch.empty(P, dtype=f32, device=dev)
    pleaf = torch.empty(P, dtype=i32, device=dev)
    pkey_w, pv_w = _wp(pkey, wp.int64), _wp(pv, wp.float32)
    launch(_point_values_kernel, P, pkey_w, _wp(nkey, wp.int64), _wp(norder.to(i32), wp.int32), vals_w, ext_w,
           *loc, pad, d1, d2, float(outside), pv_w, _wp(pleaf, wp.int32))
    other = torch.nonzero(pleaf >= 0).squeeze(1)
    n_interp = int(other.numel())
    if n_interp:
        lf = pleaf[other].long()
        p = _decode(pkey[other], dims) - pad
        w = (p - anchor[lf]).to(torch.float64) / ext[lf].to(torch.float64).unsqueeze(1)
        cvals = vals.to(torch.float64)[elements.to(dev)[lf].long()]
        pv[other] = _trilinear(cvals, w).to(f32)

    # 5. Marching cubes with wp.MarchingCubes' tables.
    cases = torch.empty(C, dtype=i32, device=dev)
    ntri = torch.empty(C, dtype=i64, device=dev)
    launch(_cases_kernel, C, _wp(pinv, wp.int64), pv_w, tab["wp"]["range"], _wp(cases, wp.int32),
           _wp(ntri, wp.int64))
    tend = torch.cumsum(ntri, 0)
    head = torch.cat([tend[-1:], (ntri > 0).sum().reshape(1)]).tolist()
    n_tri, n_emit = head
    ekey_all = torch.empty(n_tri * 3, dtype=i64, device=dev)
    launch(_triangles_kernel, C, cid_w, _wp(cases, wp.int32), _wp(ntri, wp.int64), _wp(tend - ntri, wp.int64),
           tab["wp"]["range"], tab["wp"]["local"], tab["wp"]["edge"], cd1, cd2, d1, d2, _wp(ekey_all, wp.int64))
    ekey, finv = torch.unique(ekey_all, return_inverse=True)
    if ekey.numel() == 0:
        raise RuntimeError("marching cubes produced an empty surface: the filled lattice has no zero crossing")
    faces = finv.reshape(-1, 3).to(i32)
    verts_idx = torch.empty((ekey.numel(), 3), dtype=f32, device=dev)
    launch(_edge_vertices_kernel, int(ekey.numel()), _wp(ekey, wp.int64), pkey_w, pv_w, d1, d2, wp.float32(0.0),
           wp.vec3(0.0, 0.0, 0.0), wp.vec3(1.0, 1.0, 1.0), _wp(verts_idx, wp.vec3))

    # The deepest node (dense: argmin over the lattice; points that are not
    # nodes interpolate node values, so the minimum is a node value).
    probe_key = int(nkey[vals[norder] == vals.min()].min())
    probe_idx = _decode(torch.tensor([probe_key], dtype=i64), dims)[0].to(dev)

    # Coarse leaves the filled lattice crosses (the dense ``coarse_crossings``;
    # only coarse candidate leaves can cross).
    cc = {"crossing": 0, "mixed_corners": 0, "hanging_only": 0, "per_extent": {}}
    if n_coarse:
        cross = torch.empty(M, dtype=i32, device=dev)
        launch(_coarse_cross_kernel, M, anchor_w, ext_w, _wp(mixed, wp.int32), pkey_w, pv_w, pad, d1, d2,
               _wp(cross, wp.int32))
        cr = cross != 0
        ev, n = torch.unique(ext[cr], return_counts=True)
        ev2, nmc = torch.unique(ext[cr & cmixed], return_counts=True)
        mc_by = dict(zip(ev2.tolist(), nmc.tolist()))
        for e_, n_ in zip(ev.tolist(), n.tolist()):
            m_ = mc_by.get(e_, 0)
            cc["per_extent"][str(e_)] = n_
            cc["crossing"] += n_
            cc["mixed_corners"] += m_
            cc["hanging_only"] += n_ - m_

    stats = {
        "candidate_cells": C,
        "emitting_cells": n_emit,
        "points": P,
        "interpolated_points": n_interp,
        "coarse_candidate_leaves": n_coarse,
        "shell_leaves": n_shell,
        "shell_cells_searched": n_shell_cells,
    }
    return SparseSurface(verts_idx, faces, ekey, probe_idx, dims, cc, stats)


# ---------------------------------------------------------------------------
# Hole check
# ---------------------------------------------------------------------------


@dataclass
class SurfaceTopology:
    """Edge and component counts of a triangle surface.

    ``boundary_edges`` are edges used by one face (holes); ``nonmanifold_
    edges`` are used by more than two; ``misoriented_edges`` are interior
    edges whose two faces traverse them in the same direction.
    ``degenerate_faces`` have zero area (only when vertices were given).
    """

    n_verts: int
    n_faces: int
    n_edges: int
    boundary_edges: int
    nonmanifold_edges: int
    misoriented_edges: int
    components: int
    degenerate_faces: int = -1
    euler_characteristic: int = 0
    notes: dict = field(default_factory=dict)

    @property
    def watertight(self) -> bool:
        return self.boundary_edges == 0 and self.nonmanifold_edges == 0

    def summary(self) -> str:
        s = (
            f"{self.n_verts}V {self.n_faces}F, components={self.components}, "
            f"boundary edges={self.boundary_edges}, non-manifold edges={self.nonmanifold_edges}"
        )
        if self.misoriented_edges:
            s += f", misoriented edges={self.misoriented_edges}"
        if self.degenerate_faces >= 0:
            s += f", zero-area faces={self.degenerate_faces}"
        return s


def _edge_counts(faces: torch.Tensor):
    f = faces.long()
    directed = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], dim=0)
    V = int(f.max().item()) + 1 if f.numel() else 0
    lo = torch.minimum(directed[:, 0], directed[:, 1])
    hi = torch.maximum(directed[:, 0], directed[:, 1])
    und = lo * V + hi
    uniq, inv, cnt = torch.unique(und, return_inverse=True, return_counts=True)
    return directed, und, uniq, inv, cnt, V


def surface_boundary_edges(faces: torch.Tensor) -> int:
    """Number of edges used by exactly one face (0 for a closed surface)."""
    if faces.shape[0] == 0:
        return 0
    *_, cnt, _ = _edge_counts(faces)
    return int((cnt == 1).sum())


def surface_components(faces: torch.Tensor) -> int:
    """Connected components by shared vertices (as ``remeshing.
    _connected_components_tri_faces``, vectorized with SciPy)."""
    if faces.shape[0] == 0:
        return 0
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    f = faces.long().cpu().numpy()
    used, inv = np.unique(f.reshape(-1), return_inverse=True)
    g = inv.reshape(-1, 3)
    rows = np.concatenate([g[:, 0], g[:, 1]])
    cols = np.concatenate([g[:, 1], g[:, 2]])
    n = used.shape[0]
    adj = coo_matrix((np.ones(rows.shape[0], dtype=np.int8), (rows, cols)), shape=(n, n))
    k, _ = connected_components(adj, directed=False)
    return int(k)


def surface_topology(faces: torch.Tensor, verts: Optional[torch.Tensor] = None) -> SurfaceTopology:
    """Boundary, non-manifold and misoriented edges, components and zero-area
    faces of a triangle surface."""
    F = int(faces.shape[0])
    if F == 0:
        return SurfaceTopology(0, 0, 0, 0, 0, 0, 0, 0 if verts is not None else -1)
    directed, und, uniq, inv, cnt, V = _edge_counts(faces)
    n_used = int(torch.unique(faces.long().reshape(-1)).numel())
    # Misoriented: an interior (count 2) edge whose two uses go the same way.
    fwd = directed[:, 0] < directed[:, 1]
    n_fwd = torch.zeros_like(cnt).index_add_(0, inv, fwd.long())
    two = cnt == 2
    mis = int((two & ((n_fwd == 2) | (n_fwd == 0))).sum())
    degenerate = -1
    if verts is not None:
        fi = faces.long()
        v = verts.to(torch.float64)
        cr = torch.linalg.cross(v[fi[:, 1]] - v[fi[:, 0]], v[fi[:, 2]] - v[fi[:, 0]])
        degenerate = int((cr.norm(dim=1) == 0).sum())
    E = int(uniq.numel())
    return SurfaceTopology(
        n_verts=n_used,
        n_faces=F,
        n_edges=E,
        boundary_edges=int((cnt == 1).sum()),
        nonmanifold_edges=int((cnt > 2).sum()),
        misoriented_edges=mis,
        components=surface_components(faces),
        degenerate_faces=degenerate,
        euler_characteristic=n_used - E + F,
    )


# ---------------------------------------------------------------------------
# Coarse crossings (thin-feature report)
# ---------------------------------------------------------------------------


def _leaf_value_range(values, a, ext, members, e, pad):
    """Min and max of ``values`` over the closed lattice box of each member leaf."""
    off = _box_offsets(e, values.device)
    per = max(1, _CHUNK_POINTS // off.shape[0])
    mins, maxs = [], []
    for s in range(0, members.numel(), per):
        m = members[s:s + per]
        p = a[m][:, None, :] + off[None, :, :] + pad
        v = values[p[..., 0], p[..., 1], p[..., 2]]
        mins.append(v.amin(dim=1))
        maxs.append(v.amax(dim=1))
    return torch.cat(mins), torch.cat(maxs)


def coarse_crossings(node_idx, node_sdf, elements, values, pad: int = 1) -> dict:
    """Leaves coarser than the finest level that the filled lattice crosses.

    A leaf "crosses" when its closed lattice box holds values on both sides of
    0 (``>= 0`` is outside, as in marching cubes).  Returns counts:
    ``crossing`` (all such leaves), ``mixed_corners`` (their corner signs
    differ; today's extractor refines these, so expect 0) and
    ``hanging_only`` (corners agree; the crossing comes from hanging nodes on
    the leaf's faces), each also ``per_extent`` (finest cells per side).
    """
    idx = node_idx.long()
    el = elements.long()
    a, ext = _leaf_boxes(idx, el)
    sdf = node_sdf.to(torch.float32)
    corner_out = sdf[el] >= 0
    mixed_c = corner_out.any(dim=1) & ~corner_out.all(dim=1)
    rep = {"crossing": 0, "mixed_corners": 0, "hanging_only": 0, "per_extent": {}}
    for e, members in _groups_coarse_first(ext):
        if bool((e == 1).all()):
            continue
        vmin, vmax = _leaf_value_range(values, a, ext, members, e, pad)
        cross = (vmin < 0) & (vmax >= 0)
        n = int(cross.sum())
        if n == 0:
            continue
        mc = int((cross & mixed_c[members]).sum())
        key = "x".join(str(int(v)) for v in e) if int(e.min()) != int(e.max()) else str(int(e[0]))
        rep["per_extent"][key] = n
        rep["crossing"] += n
        rep["mixed_corners"] += mc
        rep["hanging_only"] += n - mc
    return rep


def lost_crossings(node_idx, elements, values, reference, pad: int = 1) -> dict:
    """Coarse leaves where a reference SDF crosses 0 but the filled lattice
    does not: the features the coarse leaf loses.

    ``reference`` has the shape of ``values`` (same lattice and pad), for
    example the true SDF sampled at every lattice point.  Returns
    ``{"reference_crossing": n, "lost": n, "per_extent": {...}}`` over leaves
    coarser than the finest level.
    """
    idx = node_idx.long()
    a, ext = _leaf_boxes(idx, elements.long())
    rep = {"reference_crossing": 0, "lost": 0, "per_extent": {}}
    for e, members in _groups_coarse_first(ext):
        if bool((e == 1).all()):
            continue
        vmin, vmax = _leaf_value_range(values, a, ext, members, e, pad)
        rmin, rmax = _leaf_value_range(reference, a, ext, members, e, pad)
        rc = (rmin < 0) & (rmax >= 0)
        lost = rc & ~((vmin < 0) & (vmax >= 0))
        rep["reference_crossing"] += int(rc.sum())
        n = int(lost.sum())
        rep["lost"] += n
        if n:
            rep["per_extent"][str(int(e.max()))] = rep["per_extent"].get(str(int(e.max())), 0) + n
    return rep


# ---------------------------------------------------------------------------
# One call for the Nitsche selector surface
# ---------------------------------------------------------------------------


class FilledLattice:
    """The filled, padded lattice and its placement in physical space.

    ``values[i, j, k]`` sits at ``origin + (i, j, k) * spacing``; ``origin`` is
    one spacing below the node bounding box (the pad).  ``values`` is built on
    first access (``fill_dense_lattice``): the surface does not need it, only
    the shape-diameter selectors' ray marcher does (it duck-types
    ``SignedDistanceGrid``).
    """

    def __init__(self, origin, spacing, pad, outside, node_idx, node_sdf, elements, npa):
        self.origin = origin
        self.spacing = spacing
        self.pad = pad
        self.outside = outside
        self.node_idx = node_idx
        self._node_sdf = node_sdf
        self._elements = elements
        self._npa = tuple(int(n) for n in npa)
        self._values = None

    @property
    def shape(self) -> tuple:
        return tuple(n + 2 * self.pad for n in self._npa)

    @property
    def built(self) -> bool:
        return self._values is not None

    @property
    def values(self) -> torch.Tensor:
        if self._values is None:
            self._values = fill_dense_lattice(
                self.node_idx, self._node_sdf, self._elements, self._npa, self.outside, pad=self.pad
            )
        return self._values


def filled_lattice_surface(
    nodes: torch.Tensor,
    node_sdf: torch.Tensor,
    elements: torch.Tensor,
    npa,
    lo: torch.Tensor,
    span: torch.Tensor,
    log: Optional[Callable[[str], None]] = None,
    pad: int = 1,
):
    """The marching-cubes surface of the filled, padded lattice of the node
    bounding box (``sparse_lattice_surface``: surface cells only), and its
    hole check.

    Args:
        nodes: ``[V, 3]`` physical node positions.
        node_sdf: ``[V]`` nodal SDF.
        elements: ``[M, 8]`` hex connectivity (VTK order).
        npa: lattice points per axis of the bounding box.
        lo, span: bounding-box corner and extent (float32, as the solver keeps them).

    Returns ``(lattice, verts [V, 3] float32, faces [F, 3] int32, probe [3],
    topology)``; ``lattice.values`` is built only when read.  Logs one line
    with the hole check and the coarse crossings, and warns if the surface
    has boundary edges.
    """
    dev = node_sdf.device
    lo = lo.to(dtype=torch.float32, device=dev)
    span = span.to(dtype=torch.float32, device=dev)
    npa_t = torch.tensor([int(n) for n in npa], dtype=torch.float32, device=dev)
    h = span / (npa_t - 1).clamp(min=1)
    idx = lattice_indices(nodes.to(dev), lo, h, npa)
    outside = OUTSIDE_FACTOR * float(span.max())
    sp = sparse_lattice_surface(idx, node_sdf, elements, npa, outside, pad=pad)
    h64 = span.to(torch.float64) / (npa_t.to(torch.float64) - 1).clamp(min=1)
    o64 = lo.to(torch.float64) - pad * h64
    verts = (o64.unsqueeze(0) + sp.verts_idx.to(torch.float64) * h64.unsqueeze(0)).to(torch.float32)
    probe = (o64 + sp.probe_idx.to(torch.float64) * h64).to(torch.float32)
    faces = sp.faces
    topo = surface_topology(faces)
    cc = sp.coarse_crossings
    topo.notes["coarse_crossings"] = cc
    topo.notes["sparse"] = sp.stats
    if log is not None:
        log(
            f"  MC surface (filled lattice {sp.padded_shape}, {sp.stats['candidate_cells']} "
            f"surface cells): {topo.summary()}; coarse leaves crossed: {cc['crossing']} "
            f"(hanging-node only {cc['hanging_only']}, mixed corners {cc['mixed_corners']})"
        )
    if topo.boundary_edges or topo.nonmanifold_edges:
        warnings.warn(
            f"MC surface is not closed: {topo.boundary_edges} boundary edge(s), "
            f"{topo.nonmanifold_edges} non-manifold edge(s)",
            stacklevel=2,
        )
    sdf_snapshot = node_sdf.detach().clone()  # the lazy lattice must see today's values
    lattice = FilledLattice(lo - pad * h, h, pad, outside, idx, sdf_snapshot, elements, npa)
    return lattice, verts, faces, probe, topo


# ---------------------------------------------------------------------------
# The finest surface of an OctreeCut
# ---------------------------------------------------------------------------


@dataclass
class SurfaceMesh:
    """The finest marching-cubes surface of an ``OctreeCut``.

    ``verts [V, 3]`` float64 positions in the cut's frame; ``faces [F, 3]``
    int32; ``vert_edge_key [V]`` int64, the finest lattice edge of each
    vertex: ``point * 3 + axis``, with ``point`` the C-order index of the
    edge's lower end in the cube lattice padded by one point on each side
    (``(2^D + 3)^3`` points; identical edges get identical keys in any cut of
    the same depth).  ``verts_lattice [V, 3]`` float64 are the same vertices
    in the cut's finest-lattice units, as marching cubes computed them (its
    float32 coordinates minus the pad, held exactly), for locating them in a
    cut without undoing the frame map: ``verts`` is ``frame.origin +
    verts_lattice * spacing`` (None in a ``SurfaceMesh`` built without
    them).
    """

    verts: torch.Tensor
    faces: torch.Tensor
    vert_edge_key: torch.Tensor
    topology: SurfaceTopology
    verts_lattice: Optional[torch.Tensor] = None


def extract_finest_surface(cut, outside: Optional[float] = None, hier=None) -> SurfaceMesh:
    """``sparse_lattice_surface`` on the kept leaves of ``cut`` and its
    ``node_sdf``, in the cut's cube lattice, with the hole check.

    ``outside`` defaults to ``OUTSIDE_FACTOR`` times the cube's side.  ``hier``
    is unused (the cut alone has the leaves); it is kept for the API of the
    plan.
    """
    if cut.node_sdf is None:
        raise ValueError("the cut carries no node SDF")
    el = cut.elements.long()
    if cut.keep_elem is not None:
        el = el[cut.keep_elem]
    used, inv = torch.unique(el.reshape(-1), return_inverse=True)
    el = inv.reshape(-1, 8)
    ijk = cut.node_ijk[used]
    sdf = cut.node_sdf[used]
    N = 1 << cut.depth
    sp_h = torch.tensor(cut.frame.spacing, dtype=torch.float64, device=cut.device)
    if outside is None:
        outside = OUTSIDE_FACTOR * N * float(sp_h.max())
    sp = sparse_lattice_surface(ijk, sdf, el, (N + 1,) * 3, outside, pad=1)
    org = torch.tensor(cut.frame.origin, dtype=torch.float64, device=cut.device)
    lat = sp.verts_idx.to(torch.float64) - 1.0
    verts = org + lat * sp_h
    topo = surface_topology(sp.faces, verts)
    topo.notes["coarse_crossings"] = sp.coarse_crossings
    topo.notes["sparse"] = sp.stats
    return SurfaceMesh(verts, sp.faces, sp.edge_key, topo, lat)
