"""Element rules of the diffuse Nitsche method on octree meshes.

Pure torch functions of the nodal SDF, the element connectivity and the element
sizes: no Warp kernels and no solver state.  ``NitscheNeoHookean`` calls them,
and the tests run them offline on an octree alone (tests/test_nitsche_fixes.py).

Notation.  ``eps`` is the phase-field width and phi = (1 - tanh(s / eps)) / 2.
``T(thr) = eps * atanh(1 - 2 thr)`` is the |s| at which phi reaches ``thr``
(``T(1e-3) = 3.453 eps``).
"""

import math

import torch

PHI_BAND = 1.0e-3  # phi in (PHI_BAND, 1 - PHI_BAND) is the diffuse band
SUBCELL_BAND_FACTOR = 0.5  # a sub-cell splits if a corner has |s| < 0.5 eps


def band_halfwidth(eps, phi_threshold=PHI_BAND):
    """|s| at which phi = (1 - tanh(s / eps)) / 2 falls to ``phi_threshold``."""
    return float(eps) * math.atanh(1.0 - 2.0 * float(phi_threshold))


def element_sizes(nodes, elements, h_fine=None):
    """Level above the finest leaf, edge and diagonal of each element.

    Octree cells are cubes with edges ``h_fine * 2**k``.  The edge is read off
    the corner extent and snapped to that ladder, so a finest element gets
    exactly ``h_fine`` and no float noise from its corner coordinates.

    Returns ``(level, h_e, diag_e, h_fine)``: ``level`` int64 (0 = finest),
    ``h_e`` and ``diag_e`` float64.
    """
    corners = nodes[elements.long()].to(torch.float64)  # (n, 8, 3)
    ext = (corners.max(dim=1).values - corners.min(dim=1).values).max(dim=1).values
    if h_fine is None:
        h_fine = float(ext.min()) if ext.numel() else 1.0
    h_fine = float(h_fine)
    level = torch.round(torch.log2(ext.clamp_min(1e-30) / h_fine)).to(torch.int64)
    level = level.clamp_min(0)
    h_e = h_fine * torch.pow(2.0, level.to(torch.float64))
    return level, h_e, math.sqrt(3.0) * h_e, h_fine


# The 12 edges of a hex in Warp corner order (corner k at offset _HEX_OFF[k]).
HEX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
LIPSCHITZ_ROUNDING = 1.0e-6  # L_hat up to 1 + this counts as a distance function
LIPSCHITZ_SAFETY = 1.2  # L = 1.2 L_hat for an SDF that is not a distance (estimate)
# Since C1d the SDF is queried at float32 lattice points (cast_query_points)
# and stored in float32, so a node value carries a few float32 roundings
# (query coordinates, value, physical scaling): 2^-22 relative, four half-ulps.
# Measured on the bunny at depth 7 (trimesh source): raw band-edge slopes reach
# 1.0000021, net slopes 0.99999 with 2^-24 and 0.99996 with 2^-22.  The float16
# allowance used before C1d (2^-11) took up to 2^-10 (sqrt(3)|x| + |s|) / h off
# every slope, about 0.02 at depth 7 and 0.08 at depth 9, which hid SDFs a few
# percent steeper than a distance.  A source that is still float16 inside (an
# fp16 TripoSG decoder) only makes L_hat larger, i.e. the margins conservative.
SDF_QUERY_REL_PRECISION = 2.0**-22


def sdf_lipschitz_estimate(nodes, sdf, elements, rel_precision=SDF_QUERY_REL_PRECISION):
    """``L_hat``: the largest |ds| / |dx| over the edges of ``elements``, net of
    the rounding of the stored SDF.

    Called with the band elements of a mesh.  Each node value may be off by
    ``delta = rel_precision * (sqrt(3) |x|_inf + |s|)`` (query coordinates and
    value rounded to float32), so an edge's slope is taken as
    ``max(0, |ds| - delta_a - delta_b) / |dx|``.  A true distance function then
    gives ``L_hat <= 1``.  It is a sampled lower bound of the Lipschitz
    constant, not a guarantee.
    """
    if elements.numel() == 0:
        return 0.0
    e = elements.long()
    a = torch.tensor([i for i, _ in HEX_EDGES], device=e.device)
    b = torch.tensor([j for _, j in HEX_EDGES], device=e.device)
    na, nb = e[:, a].reshape(-1), e[:, b].reshape(-1)
    x = nodes.to(torch.float64)
    s = sdf.to(torch.float64)
    delta = float(rel_precision) * (
        math.sqrt(3.0) * x.abs().max(dim=1).values + s.abs()
    )
    ds = ((s[na] - s[nb]).abs() - delta[na] - delta[nb]).clamp_min(0.0)
    dx = (x[na] - x[nb]).norm(dim=1)
    return float((ds / dx.clamp_min(1e-30)).max())


def lipschitz_constant(l_hat):
    """The L of the margins: 1 for a distance function, else ``1.2 L_hat``."""
    if l_hat <= 1.0 + LIPSCHITZ_ROUNDING:
        return 1.0
    return LIPSCHITZ_SAFETY * float(l_hat)


def element_margin(diag_e, lipschitz):
    """``m_e = L diag_e / 2``: every point of a leaf lies within half its diagonal
    of one of its corners, so ``|s(x)| >= min corner |s| - m_e`` inside it."""
    return 0.5 * float(lipschitz) * diag_e


def detect_boundary(phi_e, sdf_e, margin_e=None, eps=None):
    """Surface (diffuse-band) elements, which get Nitsche terms and band quadrature.

    An element is a surface element if its corner signs differ, or if some
    corner lies in the band (``PHI_BAND < phi < 1 - PHI_BAND``, i.e.
    ``min |s| < T``).  Where the SDF is sampled inside the element (sub-cell
    quadrature), it is also one if ``min |s| < T + margin_e``.

    On the Gauss path (``margin_e=None``) phi at each quadrature point comes
    from the trilinear interpolant of the corner SDF, whose extremes lie at the
    corners and which has a zero inside iff the corner signs differ, so this
    rule is exact for any SDF.  Probe C: at eps = h/8 the bunny at depth 7 had
    232 finest elements with mixed signs and no band corner, which got plain
    Gauss quadrature and no Nitsche terms.

    Args:
        phi_e, sdf_e: (n, 8) corner phi and SDF.
        margin_e: (n,) margin, or None on the Gauss path.
        eps: phase-field width (needed with ``margin_e``).
    """
    in_band = ((phi_e > PHI_BAND) & (phi_e < 1.0 - PHI_BAND)).any(dim=1)
    mixed = (sdf_e > 0).any(dim=1) & (sdf_e < 0).any(dim=1)
    surface = in_band | mixed
    if margin_e is not None:
        min_abs = sdf_e.abs().min(dim=1).values.to(torch.float64)
        surface = surface | (min_abs < band_halfwidth(eps) + margin_e.to(min_abs.device))
    return surface


def trim_keep_mask(phi_e, sdf_e=None, phi_threshold=PHI_BAND, margin_e=None, eps=None):
    """Elements kept by exterior trimming.

    Kept if the largest corner phi is at least ``phi_threshold``, i.e. the
    smallest corner SDF is below ``T(phi_threshold)``.  On the Gauss path
    (``margin_e=None``) that is exact, because the interpolated SDF is smallest
    at a corner.  Where the SDF is sampled inside the element (sub-cell
    quadrature) an element is also kept if its smallest corner SDF is below
    ``T(phi_threshold) + margin_e``, so a leaf whose interior the material or the
    band reaches is never removed.
    """
    keep = phi_e.max(dim=1).values >= phi_threshold
    if margin_e is not None:
        min_s = sdf_e.min(dim=1).values.to(torch.float64)
        keep = keep | (min_s < band_halfwidth(eps, phi_threshold) + margin_e.to(min_s.device))
    return keep


_LEVEL_RTOL = 1.0e-4  # a size ratio within 1e-4 of a power of two counts as it


def subcell_depth(h_e, eps):
    """Per-element sub-cell depth ``r_e = floor(log2(h_e / eps)) + 1``, at least 1.

    Leaves of an element at depth ``r_e`` have edges in ``(eps / 2, eps]``,
    whatever the element's level.  A ratio within 1e-4 of a power of two counts
    as that power, so a dyadic ``eps = h / 2`` does not depend on how the
    coordinates round.

    Args:
        h_e: (n,) element edges (tensor).
    """
    ratio = (h_e.to(torch.float64) / float(eps)) * (1.0 + _LEVEL_RTOL)
    depth = torch.floor(torch.log2(ratio.clamp_min(1.0))).to(torch.int64) + 1
    return depth.clamp_min(1)


def subcell_needs_split(corner_sdf, eps, half_diag, lipschitz=1.0):
    """A cell (element or sub-cell) splits if its corner signs differ or a corner
    has ``|s| < 0.5 eps + L r``, with ``r`` the cell's half-diagonal.

    Every point of the cell lies within ``r`` of a corner, so with the margin a
    cell that the 0.5 eps neighbourhood of the surface reaches is always split,
    whatever its size; the corner-only test (``|s| < 0.5 eps``) left coarse
    cells that contain the band unsplit.  Applies to every cell, because
    sub-cells always sample the SDF inside the element.

    Args:
        corner_sdf: (n, 8) SDF at the cell corners.
        half_diag: (n,) half-diagonal of each cell.
        lipschitz: L of the SDF (1 for a distance function).
    """
    thresh = SUBCELL_BAND_FACTOR * float(eps) + float(lipschitz) * half_diag.to(
        corner_sdf.device, torch.float64
    )
    has_band = corner_sdf.abs().min(dim=1).values.to(torch.float64) < thresh
    mixed = (corner_sdf > 0).any(dim=1) & (corner_sdf < 0).any(dim=1)
    return has_band | mixed


def beta_h(h_min):
    """Element size used by the beta fallback, heuristic, regularisation and floor."""
    return h_min


# ---------------------------------------------------------------------------
# Sub-cell quadrature cells (fix 4)
# ---------------------------------------------------------------------------
_HEX_OFF = (
    (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
    (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
)
SUBCELL_BATCH_CELLS = 1 << 22  # estimated cells per refinement batch


def _trilinear(corner_phys, ref):
    """Trilinear map of (N, 3) reference coords in [0,1]^3 through (N, 8, 3) corners."""
    xi, eta, zeta = ref[:, 0:1], ref[:, 1:2], ref[:, 2:3]
    N = torch.stack(
        [
            (1 - xi) * (1 - eta) * (1 - zeta),
            xi * (1 - eta) * (1 - zeta),
            xi * eta * (1 - zeta),
            (1 - xi) * eta * (1 - zeta),
            (1 - xi) * (1 - eta) * zeta,
            xi * (1 - eta) * zeta,
            xi * eta * zeta,
            (1 - xi) * eta * zeta,
        ],
        dim=1,
    ).squeeze(-1)
    return (N.unsqueeze(-1) * corner_phys).sum(dim=1)


class SubcellValues:
    """SDF values at sub-cell nodes, shared between elements by lattice key.

    A sub-node of element e at local grid point p (units of h_e / 2**R) sits on
    a global lattice of spacing h_fine / 2**Rf.  Its key is that lattice point,
    so a node shared by neighbouring elements is queried once.  Element corners
    always take the element's own nodal SDF, as before; only interior and face
    sub-nodes come from the query.  Storage is a sorted key array and a value
    array, in place of the dense (2**R + 1)**3 cache per element.
    """

    def __init__(self, nodes, elements, parents, corner_sdf, depth, level, h_fine,
                 max_depth, query_fn):
        dev = corner_sdf.device
        self.nodes, self.elements, self.parents = nodes, elements, parents
        self.corner_sdf = corner_sdf
        self.query_fn = query_fn
        self.R = int(max_depth)
        self.max_grid = 1 << self.R
        rf = int((depth - level).clamp_min(0).max()) if depth.numel() else 0
        self.shift_down = (self.R - depth).to(dev)  # p -> element lattice at r_e
        self.shift_up = (level + rf - depth).clamp_min(0).to(dev)
        corners = nodes[elements[parents].long()].to(torch.float64)
        origin = nodes.to(torch.float64).min(dim=0).values
        self.anchor = torch.round(
            (corners.min(dim=1).values - origin) / float(h_fine)
        ).to(torch.int64) << rf
        n_axis = int(torch.round((nodes.to(torch.float64).max(dim=0).values - origin).max()
                                 / float(h_fine)).item()) + 1
        self.M = (n_axis << rf) + 1
        assert self.M ** 3 < (1 << 62), "sub-cell lattice too fine for int64 keys"
        lut = torch.full((8,), -1, dtype=torch.long)
        for k, (x, y, z) in enumerate(_HEX_OFF):
            lut[x + 2 * y + 4 * z] = k
        self.lut = lut.to(dev)
        self.keys = torch.zeros(0, dtype=torch.int64, device=dev)
        self.vals = torch.zeros(0, dtype=torch.float32, device=dev)
        self.n_queries = 0

    def _key(self, par, p):
        g = self.anchor[par] + ((p >> self.shift_down[par, None]) << self.shift_up[par, None])
        return (g[:, 0] * self.M + g[:, 1]) * self.M + g[:, 2]

    def _is_corner(self, p):
        return ((p == 0) | (p == self.max_grid)).all(dim=-1)

    def lookup(self, par, p):
        """SDF at local grid points ``p`` (N, 3) of compact elements ``par`` (N,)."""
        out = torch.empty(par.shape[0], dtype=torch.float32, device=par.device)
        c = self._is_corner(p)
        if bool(c.any()):
            bits = p[c] // self.max_grid
            k = self.lut[bits[:, 0] + 2 * bits[:, 1] + 4 * bits[:, 2]]
            out[c] = self.corner_sdf[par[c], k]
        nc = ~c
        if bool(nc.any()):
            key = self._key(par[nc], p[nc])
            idx = torch.searchsorted(self.keys, key)
            out[nc] = self.vals[idx]
        return out

    def ensure(self, par, p):
        """Query the SDF at the non-corner points not yet known."""
        nc = ~self._is_corner(p)
        if not bool(nc.any()):
            return
        par, p = par[nc], p[nc]
        key = self._key(par, p)
        if self.keys.numel():
            idx = torch.searchsorted(self.keys, key).clamp(max=self.keys.numel() - 1)
            missing = self.keys[idx] != key
            par, p, key = par[missing], p[missing], key[missing]
        if key.numel() == 0:
            return
        new_keys, inv = torch.unique(key, sorted=True, return_inverse=True)
        first = torch.full((new_keys.numel(),), key.numel(), dtype=torch.long,
                           device=key.device)
        first.scatter_reduce_(0, inv, torch.arange(key.numel(), device=key.device),
                              reduce="amin")
        rp, rpar = p[first], par[first]
        ref = rp.to(torch.float32) / self.max_grid
        corner_phys = self.nodes[self.elements[self.parents[rpar]].long()]
        phys = _trilinear(corner_phys, ref)
        new_vals = self.query_fn(phys).to(torch.float32)
        self.n_queries += int(new_keys.numel())
        all_keys = torch.cat([self.keys, new_keys])
        order = torch.argsort(all_keys)
        self.keys = all_keys[order]
        self.vals = torch.cat([self.vals, new_vals])[order]


def build_subcells(nodes, elements, parents, corner_sdf, depth, level, h_e, h_fine,
                   eps, lipschitz, query_fn, batch_cells=SUBCELL_BATCH_CELLS):
    """Recursive sub-cell refinement of the refined surface elements.

    A cell of element e at depth d < r_e splits if ``subcell_needs_split``
    holds.  Elements are processed in contiguous batches whose estimated cell
    count (8 * 4**r_e, a surface-crossing count) stays under ``batch_cells``,
    so the transient arrays are bounded; sub-node values are shared across
    batches and elements (``SubcellValues``).

    Args:
        nodes, elements: the mesh.
        parents: (n,) global element index of each refined element.
        corner_sdf: (n, 8) nodal SDF at its corners.
        depth: (n,) int64 sub-cell depth r_e.  level: (n,) int64 level offset.
        h_e: (n,) element edge.  h_fine: finest leaf edge.
        query_fn: (N, 3) float32 physical points -> (N,) SDF.

    Returns a dict with, in element-local grid units of ``1 / 2**R``
    (R = max depth): ``leaf_lo`` (L, 3), ``leaf_span`` (L,), ``leaf_parent``
    (L,) compact element index, ``leaf_conn`` (L, 8) into the per-element
    sub-nodes ``node_parent`` / ``node_p`` (U, 3) / ``node_sdf`` (U,), sorted by
    (element, p) as before; plus ``R``, ``n_queries`` and ``n_shared_nodes``.
    """
    dev = corner_sdf.device
    n = int(parents.numel())
    R = int(depth.max()) if n else 0
    max_grid = 1 << R
    gs = max_grid + 1
    hex_off = torch.tensor(_HEX_OFF, dtype=torch.long, device=dev)
    values = SubcellValues(nodes, elements, parents, corner_sdf, depth, level, h_fine,
                           R, query_fn)
    half_diag_unit = 0.5 * math.sqrt(3.0)
    depth_d = depth.to(dev)
    h_d = h_e.to(dev, torch.float64)

    # Contiguous batches by estimated cell count.
    est = 8 * torch.pow(4.0, depth_d.to(torch.float64))
    csum = torch.cumsum(est, 0)
    bounds = [0]
    while bounds[-1] < n:
        base = float(csum[bounds[-1] - 1]) if bounds[-1] > 0 else 0.0
        nxt = int(torch.searchsorted(csum, torch.tensor(base + batch_cells,
                                                        dtype=csum.dtype, device=dev)))
        bounds.append(min(n, max(nxt, bounds[-1] + 1)))

    leaf_lo_l, leaf_span_l, leaf_par_l = [], [], []
    node_par_l, node_p_l, node_sdf_l, conn_l = [], [], [], []
    node_offset = 0
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        cur_lo = torch.zeros(b1 - b0, 3, dtype=torch.long, device=dev)
        cur_par = torch.arange(b0, b1, dtype=torch.long, device=dev)
        b_lo, b_span, b_par = [], [], []
        for d in range(int(depth_d[b0:b1].max())):
            if cur_lo.shape[0] == 0:
                break
            span = max_grid >> d
            corner_pos = cur_lo.unsqueeze(1) + hex_off.unsqueeze(0) * span
            csdf = values.lookup(
                cur_par.repeat_interleave(8), corner_pos.reshape(-1, 3)
            ).reshape(-1, 8)
            half_diag = half_diag_unit * h_d[cur_par] * (span / max_grid)
            split = subcell_needs_split(csdf, eps, half_diag, lipschitz) & (
                depth_d[cur_par] > d
            )
            keep = ~split
            if bool(keep.any()):
                b_lo.append(cur_lo[keep])
                b_span.append(torch.full((int(keep.sum()),), span, dtype=torch.long,
                                         device=dev))
                b_par.append(cur_par[keep])
            if not bool(split.any()):
                cur_lo = cur_lo[:0]
                break
            half = span >> 1
            ch_lo = (cur_lo[split].unsqueeze(1) + hex_off.unsqueeze(0) * half).reshape(-1, 3)
            ch_par = cur_par[split].repeat_interleave(8)
            ch_corners = (ch_lo.unsqueeze(1) + hex_off.unsqueeze(0) * half).reshape(-1, 3)
            values.ensure(ch_par.repeat_interleave(8), ch_corners)
            cur_lo, cur_par = ch_lo, ch_par
        if cur_lo.shape[0] > 0:  # cells that reached their element's depth
            b_lo.append(cur_lo)
            b_span.append(max_grid >> depth_d[cur_par])
            b_par.append(cur_par)
        if not b_lo:
            continue
        lo = torch.cat(b_lo)
        sp = torch.cat(b_span)
        par = torch.cat(b_par)
        corners = lo.unsqueeze(1) + hex_off.unsqueeze(0) * sp.view(-1, 1, 1)
        flat = (par.unsqueeze(1) * gs + corners[:, :, 0]) * gs
        flat = (flat + corners[:, :, 1]) * gs + corners[:, :, 2]
        uk, inv = torch.unique(flat.reshape(-1), sorted=True, return_inverse=True)
        u_par = uk // (gs * gs * gs)
        rem = uk % (gs * gs * gs)
        u_p = torch.stack([rem // (gs * gs), (rem // gs) % gs, rem % gs], dim=1)
        node_par_l.append(u_par)
        node_p_l.append(u_p)
        node_sdf_l.append(values.lookup(u_par, u_p))
        conn_l.append(inv.reshape(-1, 8) + node_offset)
        node_offset += int(uk.numel())
        leaf_lo_l.append(lo)
        leaf_span_l.append(sp)
        leaf_par_l.append(par)

    def cat(lst, shape, dtype):
        return torch.cat(lst) if lst else torch.zeros(shape, dtype=dtype, device=dev)

    return {
        "R": R,
        "leaf_lo": cat(leaf_lo_l, (0, 3), torch.long),
        "leaf_span": cat(leaf_span_l, (0,), torch.long),
        "leaf_parent": cat(leaf_par_l, (0,), torch.long),
        "leaf_conn": cat(conn_l, (0, 8), torch.long),
        "node_parent": cat(node_par_l, (0,), torch.long),
        "node_p": cat(node_p_l, (0, 3), torch.long),
        "node_sdf": cat(node_sdf_l, (0,), torch.float32),
        "n_queries": values.n_queries,
        "n_shared_nodes": int(values.keys.numel()),
    }


# ---------------------------------------------------------------------------
# Chunk cap for fem.integrate (illegal memory access, Probe B)
# ---------------------------------------------------------------------------
INT32_MAX = (1 << 31) - 1
# Warp's dispatch assembly (fem.integrate with a LocalTestField) writes each
# QP's element contributions to a temporary of shape
# (test_value_dofs, trial_value_dofs, n_qp, test_taylor * trial_taylor).  Warp
# stores array byte strides as int32 (native/array.h, array_t::strides), so the
# leading stride, trial_value_dofs * n_qp * taylor^2 * itemsize, must stay
# below 2^31.  For the 3-D Q1 vector fields here a Taylor block is the value
# plus the 3 gradient components (4), so taylor^2 = 16.  The sphere at depth 6
# with sub-cells had one chunk of 3 056 elements x 4 096 QPs: stride
# 3 * 12 517 376 * 16 * 4 = 2 403 336 192 bytes, stored as -1 891 631 104, and
# the tangent kernel wrote outside the buffer.
DISPATCH_VALUE_DOFS = 3
DISPATCH_TAYLOR_SQ = 16


def max_qp_per_dispatch(itemsize, value_dofs=DISPATCH_VALUE_DOFS,
                        taylor_sq=DISPATCH_TAYLOR_SQ, headroom=2):
    """Largest QP count per fem.integrate call whose dispatch temporary keeps
    every byte stride below 2^31, with a factor ``headroom`` to spare.

    f32: 5 592 405 QPs; f64: 2 796 202 QPs.
    """
    return INT32_MAX // (value_dofs * taylor_sq * int(itemsize) * headroom)


def split_chunk(indices, qp_per_cell, max_qp):
    """Split a chunk's element indices so each piece has at most ``max_qp`` QPs."""
    per = max(1, int(max_qp) // int(qp_per_cell))
    return [indices[i:i + per] for i in range(0, int(indices.numel()), per)]
