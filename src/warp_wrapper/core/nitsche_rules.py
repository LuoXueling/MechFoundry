"""Diffuse-Nitsche rules: element rules, the eigenvalue penalty and the energy.

Three parts, in this order: the element rules of the diffuse Nitsche method
(torch), the eigenvalue Nitsche penalty beta (one Warp kernel), and the total
potential energy whose gradient is the residual (warp.fem integrands).

Element rules of the diffuse Nitsche method on octree meshes
------------------------------------------------------------
Pure torch functions of the nodal SDF, the element connectivity and the element
sizes: no Warp kernels and no solver state.  ``NitscheNeoHookean`` calls them,
and the tests run them offline on an octree alone (tests/test_nitsche_rules.py).

Notation.  ``eps`` is the phase-field width and phi = (1 - tanh(s / eps)) / 2.
``T(thr) = eps * atanh(1 - 2 thr)`` is the |s| at which phi reaches ``thr``
(``T(1e-3) = 3.453 eps``).

Eigenvalue Nitsche penalty beta: one Warp thread per boundary element
---------------------------------------------------------------------
For each boundary element e the penalty is the largest generalized eigenvalue

    beta_e = lambda_max(A_e, B_e),   A_e x = lambda B_e x,

of two 24x24 matrices integrated over the element's quadrature points:

* A_e (LHS): squared traction, sum_q w_l T_q T_q^T with
  T[(n,d), i] = mu a_n delta_di + mu n_d g_n,i + lambda_eff g_n,d n_i,
  w_l = w detJ |grad phi| [active] [phi > phi_threshold];
* B_e (RHS): stiffness, sum_q w_r (mu delta_de g_n.g_m + mu g_n,e g_m,d
  + lambda_eff g_n,d g_m,e), w_r = w detJ phi_vol [active], regularized by
  max(|tr B_e| / 24, reg_floor_e) I.

The kernel forms both matrices in thread-local storage (packed lower
triangles) and computes only the largest eigenvalue, by a direct method with
no iteration count to tune:

1. Cholesky B_e = L L^T (B_e is SPD after regularization, cond <= 25);
2. C = L^-1 A_e L^-T in place (LAPACK dsygs2), symmetric positive
   semi-definite with the same spectrum;
3. Householder reduction of C to a symmetric tridiagonal matrix;
4. bisection with Sturm counts for the largest eigenvalue, down to adjacent
   floating-point numbers.

Steps 3-4 give the largest eigenvalue with an absolute error of a few
machine epsilons times ||C||, i.e. a relative error of the same size, for
any eigenvalue gap and at a fixed cost. Iterative methods were measured on
the real element matrices of the mug and the bunny at depth 7 (73k and 131k
boundary elements): lambda_2 / lambda_1 has a median of 0.6 but reaches
0.996, so power iteration from a fixed start needs a median of 12 but up to
1300 steps for 1e-6 (3050 for 1e-12); Lanczos with full reorthogonalization
needs 6-16 steps, but it converges to lambda_2 when the start vector is
orthogonal to the top eigenvector, which symmetric cuts make possible. A
warm start from a stored vector would only change those iteration counts, so
the direct method keeps no state between calls (beta never depends on the
previous SDF or u).

The kernel's speed is bound by thread-local memory traffic (two packed
24x24 matrices per thread), not by arithmetic: f64 and f32 differ by less
than 2x on the A6000 although its f64 rate is 1/32 of f32.

An element *fails* if the Cholesky factorization meets a pivot that is not
positive (or not finite) or the eigenvalue is not finite or negative; the
caller then retries it in float64 and finally uses the heuristic fallback,
as the batched PyTorch solver this replaces did.

Total potential energy of the diffuse-Nitsche neo-Hookean body
--------------------------------------------------------------
``NitscheNeoHookean`` solves R(u) = 0, with R assembled by
``_evaluate_residual``.  For the default symmetric Nitsche form
(``symmetry_sign = +1``), R is exactly the gradient of

    Pi(u) = sum_std  w_q W(F)                               (standard quadrature,
                                                              phi_weight baked in)
          + sum_band w_q [ phi_w W(F) - s_b phi_w b.u
                           + chi_D ( (P(F) grad_phi) . psi_D(u - u_bar)
                                     + beta/2 |grad_phi| |psi_D(u - u_bar)|^2 )
                           - chi_N  t_bar.u max(0, -grad_phi.n_face) ]
          - s_b f_body . u - s_b f_neumann . u              (cached load vectors)

with W the strain energy of ``neoHookean.py``, chi_D / chi_N the per-point
gates of the Nitsche integrand (``psi > 0.5`` and ``phi > threshold``; they
depend on phi, not on u, so Pi is smooth in u) and s_b the current load scale.
The exact Hessian of Pi is the tangent with ``skip_d2P=False``.

Derivation, term by term: D_u W(F)[v] = P:grad v; the derivative of
(P(F) grad_phi) . g, with g = psi_D(u - u_bar), gives the symmetry term
(DP(F)[grad v] grad_phi) . g and the consistency term (P(F) grad_phi) . psi_D v;
the derivative of beta/2 |g|^2 is the penalty term (psi_D is 0/1); the body,
Neumann and load terms are linear in u.  So DPi(u)[v] = R(u)[v] exactly, for
the discrete sums as well, since Pi uses the residual's own points and weights.
This holds because the symmetry term is the exact Gateaux derivative of P(F):
the nonlinear form of the textbook Nitsche energy.  beta, u_bar and t_bar do not
depend on u within a load step; the hard Dirichlet and hanging-node rows are
constraints on the domain of Pi (the constrained gradient is C^T grad Pi).

Why the tangent is hybrid.  The ``skip_d2P=True`` tangent (Gauss-Newton) drops
(D^2P[grad v, grad w] grad_phi) . g, the only Hessian term weighted by the
boundary gap g.  It is SPD for beta >= beta_min whatever the gap, but Newton
with it converges only linearly, because a diffuse Nitsche solution keeps a
small non-zero gap.  The dropped term scales like |g| / h times the volume
stiffness: the exact Hessian is SPD when the gap is small compared to h and can
be indefinite when it is a sizeable fraction of h, at the start of a load step
whose Dirichlet increment is comparable to h.  Measured on the depth-4 box with
a 0.43 h gap: Jacobi-scaled lambda_min is +4.8e-3 for Gauss-Newton and -10.2
for the exact tangent, and the exact tangent alone fails (NaN residual on the
CPU, a failed PCG solve with JAX-AMG at depth 6).  Gauss-Newton on a load
step's first update and the exact tangent afterwards (step()'s hybrid rule)
converges quadratically once exact; the d2P block costs 1-4% of the Nitsche
tangent (lighthouse and coffee mug at depth 7).

Pi uses the same quadratures, per-point arrays (phi, grad phi, beta, u_bar,
psi_D, t_bar), material floor and gates as the residual, and accumulates in
float64.  The non-symmetric (``sym_neg``) and no-symmetry (``no_sym``) forms
are not gradients of any functional, so ``total_energy`` refuses them.

The energy integrands are built on first use and cached on the field, so
importing this module compiles nothing.
"""

import contextlib
import functools
import math
from typing import Any

import torch
import warp as wp
import warp.fem as fem


# ===========================================================================
# Element rules
# ===========================================================================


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


# ===========================================================================
# Eigenvalue penalty beta
# ===========================================================================


_N = 24  # 8 nodes x 3 displacement components
_NP = _N * (_N + 1) // 2  # packed lower triangle


@functools.lru_cache(maxsize=None)
def _beta_module(scalar):
    """Kernels for one compute precision (wp.float32 or wp.float64)."""
    vecP = wp.types.vector(length=_NP, dtype=scalar)
    vec24 = wp.types.vector(length=_N, dtype=scalar)
    mat83 = wp.types.matrix(shape=(8, 3), dtype=scalar)
    mat243 = wp.types.matrix(shape=(_N, 3), dtype=scalar)
    vec3s = wp.types.vector(length=3, dtype=scalar)
    mat33s = wp.types.matrix(shape=(3, 3), dtype=scalar)

    @wp.func
    def sturm_below(d: vec24, e2: vec24, x: scalar, pivmin: scalar) -> int:
        """Number of eigenvalues of the tridiagonal (d, e) below x."""
        cnt = int(0)
        q = d[0] - x
        if wp.abs(q) < pivmin:
            q = -pivmin
        if q < scalar(0.0):
            cnt += 1
        for i in range(1, _N):
            q = d[i] - x - e2[i - 1] / q
            if wp.abs(q) < pivmin:
                q = -pivmin
            if q < scalar(0.0):
                cnt += 1
        return cnt

    @wp.func
    def pk(i: int, j: int) -> int:
        """Packed lower-triangle index of (i, j), i >= j."""
        return i * (i + 1) // 2 + j

    @wp.func
    def largest_eig_spd_pair(A: vecP, Bm: vecP) -> scalar:
        """lambda_max(A, Bm) for symmetric A and SPD Bm, packed lower triangles.

        Packed storage halves the thread-local memory traffic, which bounds
        the kernel's speed (one thread per element, matrices in local memory).
        Returns -1 if the Cholesky factorization of Bm fails.
        """
        L = Bm
        C = A
        zero = scalar(0.0)
        # 1. Cholesky Bm = L L^T in place.
        for j in range(_N):
            s = L[pk(j, j)]
            for k in range(j):
                s -= L[pk(j, k)] * L[pk(j, k)]
            if not (s > zero) or not wp.isfinite(s):
                return scalar(-1.0)
            dj = wp.sqrt(s)
            L[pk(j, j)] = dj
            for i in range(j + 1, _N):
                t = L[pk(i, j)]
                for k in range(j):
                    t -= L[pk(i, k)] * L[pk(j, k)]
                L[pk(i, j)] = t / dj
        # 2. C = L^-1 A L^-T in place (LAPACK dsygs2, itype 1, lower).
        for k in range(_N):
            bkk = L[pk(k, k)]
            akk = C[pk(k, k)] / (bkk * bkk)
            C[pk(k, k)] = akk
            ct = scalar(-0.5) * akk
            for i in range(k + 1, _N):
                C[pk(i, k)] = C[pk(i, k)] / bkk + ct * L[pk(i, k)]
            for i in range(k + 1, _N):
                ai = C[pk(i, k)]
                bi = L[pk(i, k)]
                for j in range(k + 1, i + 1):
                    C[pk(i, j)] = C[pk(i, j)] - ai * L[pk(j, k)] - bi * C[pk(j, k)]
            for i in range(k + 1, _N):
                t = C[pk(i, k)] + ct * L[pk(i, k)]
                for j in range(k + 1, i):
                    t -= L[pk(i, j)] * C[pk(j, k)]
                C[pk(i, k)] = t / L[pk(i, i)]
        cmax = zero
        for i in range(_NP):
            cmax = wp.max(cmax, wp.abs(C[i]))
        if not wp.isfinite(cmax):
            return cmax
        if cmax == zero:
            return zero
        inv_s = scalar(1.0) / cmax
        for i in range(_NP):
            C[i] = C[i] * inv_s
        # 3. Householder tridiagonalization, lower triangle.
        d = vec24()
        e = vec24()
        v = vec24()
        p = vec24()
        for k in range(_N - 2):
            d[k] = C[pk(k, k)]
            sigma = zero
            for i in range(k + 1, _N):
                sigma += C[pk(i, k)] * C[pk(i, k)]
            if sigma == zero:
                e[k] = zero
                continue
            xnorm = wp.sqrt(sigma)
            x0 = C[pk(k + 1, k)]
            alpha = xnorm
            if x0 >= zero:
                alpha = -xnorm
            e[k] = alpha
            for i in range(k + 1, _N):
                v[i] = C[pk(i, k)]
                p[i] = zero
            v[k + 1] = x0 - alpha
            bh = scalar(1.0) / (sigma + wp.abs(x0) * xnorm)  # 2 / |v|^2
            for i in range(k + 1, _N):
                vi = v[i]
                t = C[pk(i, i)] * vi
                for j in range(k + 1, i):
                    cij = C[pk(i, j)]
                    t += cij * v[j]
                    p[j] = p[j] + cij * vi
                p[i] = p[i] + t
            vp = zero
            for i in range(k + 1, _N):
                p[i] = bh * p[i]
                vp += v[i] * p[i]
            kk = scalar(0.5) * bh * vp
            for i in range(k + 1, _N):
                p[i] = p[i] - kk * v[i]
            for i in range(k + 1, _N):
                for j in range(k + 1, i + 1):
                    C[pk(i, j)] = C[pk(i, j)] - v[i] * p[j] - p[i] * v[j]
        d[_N - 2] = C[pk(_N - 2, _N - 2)]
        d[_N - 1] = C[pk(_N - 1, _N - 1)]
        e[_N - 2] = C[pk(_N - 1, _N - 2)]
        e[_N - 1] = zero
        # 4. Bisection for the largest eigenvalue.  max(d) <= lambda_max <=
        # the largest Gershgorin bound.
        e2 = vec24()
        lo = d[0]
        hi = d[0]
        emax2 = zero
        for i in range(_N):
            r = wp.abs(e[i])
            if i > 0:
                r += wp.abs(e[i - 1])
            lo = wp.max(lo, d[i])
            hi = wp.max(hi, d[i] + r)
            e2[i] = e[i] * e[i]
            emax2 = wp.max(emax2, e2[i])
        pivmin = scalar(1.0e-30) * wp.max(scalar(1.0), emax2)
        for _it in range(200):
            mid = scalar(0.5) * (lo + hi)
            if mid <= lo or mid >= hi:
                break
            if sturm_below(d, e2, mid, pivmin) == _N:
                hi = mid
            else:
                lo = mid
        return scalar(0.5) * (lo + hi) * cmax

    @wp.kernel(enable_backward=False)
    def element_beta(
        elem_list: wp.array(dtype=wp.int32),  # launch index -> chunk-local element
        out_map: wp.array(dtype=wp.int32),  # chunk-local element -> boundary index
        bdry_elems: wp.array(dtype=wp.int32),  # boundary index -> mesh element
        qp_by_mesh_elem: int,  # QP block of element: mesh index (1) or local (0)
        Q: int,
        elements: wp.array2d(dtype=Any),
        nodes: wp.array(dtype=Any),
        qp_ref: wp.array(dtype=Any),
        qp_active: wp.array(dtype=wp.int32),
        qp_w: wp.array(dtype=Any),
        qp_phi: wp.array(dtype=Any),
        qp_gphi: wp.array(dtype=Any),
        qp_gpm: wp.array(dtype=Any),
        reg_floor: wp.array(dtype=wp.float64),
        mu: scalar,
        lam: scalar,
        phi_threshold: scalar,
        sharp_vol: int,
        phi_floor: scalar,
        lam_out: wp.array(dtype=scalar),
    ):
        tid = wp.tid()
        c = elem_list[tid]
        b = out_map[c]
        el = bdry_elems[b]
        q0 = c * Q
        if qp_by_mesh_elem != 0:
            q0 = el * Q
        zero = scalar(0.0)
        one = scalar(1.0)
        X = mat83()
        for n in range(8):
            xn = nodes[int(elements[el, n])]
            for i in range(3):
                X[n, i] = scalar(xn[i])
        A = vecP()
        Bm = vecP()
        G = mat83()
        T = mat243()
        bad = int(0)
        for qq in range(Q):
            q = q0 + qq
            actf = zero
            if qp_active[q] > 0:
                actf = one
            xi = qp_ref[q]
            x = scalar(xi[0])
            y = scalar(xi[1])
            z = scalar(xi[2])
            D = mat83()  # reference gradients
            for n in range(8):
                cxn = scalar(float((n + 1) // 2 % 2))  # 0 1 1 0 0 1 1 0
                cyn = scalar(float(n // 2 % 2))  # 0 0 1 1 0 0 1 1
                czn = scalar(float(n // 4))  # 0 0 0 0 1 1 1 1
                fx = cxn * x + (one - cxn) * (one - x)
                fy = cyn * y + (one - cyn) * (one - y)
                fz = czn * z + (one - czn) * (one - z)
                D[n, 0] = (scalar(2.0) * cxn - one) * fy * fz
                D[n, 1] = fx * (scalar(2.0) * cyn - one) * fz
                D[n, 2] = fx * fy * (scalar(2.0) * czn - one)
            J = wp.transpose(X) * D  # J_ij = sum_n X[n,i] D[n,j]
            detJ = wp.determinant(J)
            JinvT = wp.transpose(wp.inverse(J))
            gq = qp_gphi[q]
            gpm = scalar(qp_gpm[q])
            phi = scalar(qp_phi[q])
            wq = scalar(qp_w[q])
            # Clamps keep NaN (as torch.clamp does), so non-finite QP data
            # fails the element as it did in the batched solver.
            sgpm = gpm
            if sgpm < scalar(1.0e-12):
                sgpm = scalar(1.0e-12)
            nh = vec3s(scalar(gq[0]) / sgpm, scalar(gq[1]) / sgpm, scalar(gq[2]) / sgpm)
            fin = wp.isfinite(nh[0]) and wp.isfinite(nh[1]) and wp.isfinite(nh[2])
            for n in range(8):
                dn = JinvT * vec3s(D[n, 0], D[n, 1], D[n, 2])
                for i in range(3):
                    G[n, i] = dn[i]
                    fin = fin and wp.isfinite(dn[i])
            phim = zero
            if phi > phi_threshold:
                phim = one
            w_l = wq * detJ * gpm * actf * phim
            if w_l < zero:
                w_l = zero
            phi_v = phi
            if sharp_vol != 0:
                phi_v = phi_floor
                if phi > scalar(0.5):
                    phi_v = one
            w_r = wq * detJ * phi_v * actf
            if w_r < zero:
                w_r = zero
            if not (fin and wp.isfinite(w_l) and wp.isfinite(w_r)):
                bad = 1
                continue
            if w_l > zero:
                for n in range(8):
                    gn = vec3s(G[n, 0], G[n, 1], G[n, 2])
                    an = wp.dot(gn, nh)
                    for dd in range(3):
                        tr = mu * nh[dd] * gn + lam * gn[dd] * nh
                        tr[dd] = tr[dd] + mu * an
                        for i in range(3):
                            T[3 * n + dd, i] = tr[i]
                for r in range(_N):
                    for s in range(r + 1):
                        A[pk(r, s)] = A[pk(r, s)] + w_l * (
                            T[r, 0] * T[s, 0] + T[r, 1] * T[s, 1] + T[r, 2] * T[s, 2]
                        )
            if w_r > zero:
                for n in range(8):
                    for m in range(n + 1):
                        gg = mu * (G[n, 0] * G[m, 0] + G[n, 1] * G[m, 1] + G[n, 2] * G[m, 2])
                        for dd in range(3):
                            emax = 3
                            if m == n:
                                emax = dd + 1
                            for ee in range(emax):
                                val = mu * G[n, ee] * G[m, dd] + lam * G[n, dd] * G[m, ee]
                                if dd == ee:
                                    val += gg
                                ix = pk(3 * n + dd, 3 * m + ee)
                                Bm[ix] = Bm[ix] + w_r * val
        trace = zero
        for i in range(_N):
            trace += Bm[pk(i, i)]
        reg = wp.max(wp.abs(trace) / scalar(24.0), scalar(reg_floor[b]))
        for i in range(_N):
            Bm[pk(i, i)] = Bm[pk(i, i)] + reg
        if bad != 0:
            lam_out[b] = scalar(wp.nan)
            return
        lam_out[b] = largest_eig_spd_pair(A, Bm)

    @wp.kernel(enable_backward=False)
    def pair_beta(
        A_in: wp.array3d(dtype=scalar),
        B_in: wp.array3d(dtype=scalar),
        lam_out: wp.array(dtype=scalar),
    ):
        """lambda_max(A_in[b], B_in[b]) of given matrices (tests, no regularization)."""
        b = wp.tid()
        A = vecP()
        Bm = vecP()
        for i in range(_N):
            for j in range(i + 1):
                A[pk(i, j)] = A_in[b, i, j]
                Bm[pk(i, j)] = B_in[b, i, j]
        lam_out[b] = largest_eig_spd_pair(A, Bm)

    return element_beta, pair_beta


def beta_kernel(scalar):
    """The per-element beta kernel for compute precision ``scalar``."""
    return _beta_module(scalar)[0]


def pair_kernel(scalar):
    """lambda_max of given (A, B) matrix pairs, for tests."""
    return _beta_module(scalar)[1]


# ===========================================================================
# Total potential energy
# ===========================================================================


# ---------------------------------------------------------------------------
# Integrand factories
# ---------------------------------------------------------------------------
def _make_volume_energy_integrand(scalar_dtype, spatial_material: bool):
    """W(F) of ``NeoHookean`` (3-D); the quadrature weights carry phi_weight."""
    _neg_two_thirds = scalar_dtype(-2.0 / 3.0)
    _half = scalar_dtype(0.5)
    _three = scalar_dtype(3.0)

    if spatial_material:

        @fem.integrand
        def volume_energy_spatial(
            s: fem.Sample, u: fem.Field, material: fem.Field,
            mu: scalar_dtype, kappa: scalar_dtype,
        ):
            props = fem.inner(material, s)
            E_qp = scalar_dtype(props[0])
            nu_qp = scalar_dtype(props[1])
            mu_qp = E_qp / (scalar_dtype(2.0) * (scalar_dtype(1.0) + nu_qp))
            kappa_qp = E_qp / (
                scalar_dtype(3.0) * (scalar_dtype(1.0) - scalar_dtype(2.0) * nu_qp)
            )
            F = wp.identity(n=3, dtype=scalar_dtype) + fem.grad(u, s)
            J = wp.determinant(F)
            lnJ = wp.log(J)
            I1 = wp.ddot(F, F)
            return _half * mu_qp * (wp.pow(J, _neg_two_thirds) * I1 - _three) + (
                _half * kappa_qp * lnJ * lnJ
            )

        return volume_energy_spatial

    @fem.integrand
    def volume_energy(
        s: fem.Sample, u: fem.Field, mu: scalar_dtype, kappa: scalar_dtype,
    ):
        F = wp.identity(n=3, dtype=scalar_dtype) + fem.grad(u, s)
        J = wp.determinant(F)
        lnJ = wp.log(J)
        I1 = wp.ddot(F, F)
        return _half * mu * (wp.pow(J, _neg_two_thirds) * I1 - _three) + (
            _half * kappa * lnJ * lnJ
        )

    return volume_energy


def _make_band_energy_integrand(
    B_vals,
    scalar_dtype,
    phi_floor: float,
    sharp_volumetric: bool,
    nitsche_phi_threshold: float,
    spatial_material: bool,
    acceleration,
):
    """Band energy whose first variation is ``_make_nitsche_stress`` (sign +1).

    Line for line the counterpart of ``NitscheNeoHookean._make_nitsche_stress``
    with ``correction=False`` and ``symmetry_sign=+1``: same per-point arrays,
    phi weight, floor, gates and body/Neumann terms.
    """
    _neg_two_thirds = scalar_dtype(-2.0 / 3.0)
    _one_third = scalar_dtype(1.0 / 3.0)
    _phi_floor = scalar_dtype(phi_floor)
    _one_minus_floor = scalar_dtype(1.0 - phi_floor)
    _half = scalar_dtype(0.5)
    _one = scalar_dtype(1.0)
    _three = scalar_dtype(3.0)
    _sharp_k = scalar_dtype(100.0)
    _sharp_vol = sharp_volumetric
    _phi_thr = scalar_dtype(nitsche_phi_threshold)
    _spatial_material = spatial_material
    vec3_t = wp.types.vector(length=3, dtype=scalar_dtype)
    body_const = wp.constant(
        vec3_t(*[float(B_vals[i]) if i < len(B_vals) else 0.0 for i in range(3)])
    )
    acceleration_const = wp.constant(
        vec3_t(
            *[
                float(acceleration[i]) if i < len(acceleration) else 0.0
                for i in range(3)
            ]
        )
    )

    @fem.integrand
    def band_energy(
        s: fem.Sample,
        u: fem.Field,
        material: fem.Field,
        mu: scalar_dtype,
        kappa: scalar_dtype,
        phi_arr: wp.array(dtype=wp.float32),
        grad_phi_arr: wp.array(dtype=wp.vec3),
        grad_phi_mag_arr: wp.array(dtype=wp.float32),
        beta_arr: wp.array(dtype=wp.float32),
        u_bar_arr: wp.array(dtype=wp.vec3),
        t_bar_arr: wp.array(dtype=wp.vec3),
        psi_D_arr: wp.array(dtype=wp.vec3),
        psi_N_arr: wp.array(dtype=wp.float32),
        n_face_arr: wp.array(dtype=wp.vec3),
        qp_active_arr: wp.array(dtype=wp.int32),
        body_load_scale: scalar_dtype,
    ):
        qp = s.qp_index
        if qp_active_arr[qp] == 0:
            return scalar_dtype(0.0)

        phi = scalar_dtype(phi_arr[qp])
        gp_raw = grad_phi_arr[qp]
        gp = vec3_t(
            scalar_dtype(gp_raw[0]), scalar_dtype(gp_raw[1]), scalar_dtype(gp_raw[2])
        )
        grad_phi_mag = scalar_dtype(grad_phi_mag_arr[qp])
        beta = scalar_dtype(beta_arr[qp])
        if _spatial_material:
            material_qp = fem.inner(material, s)
            E_qp = scalar_dtype(material_qp[0])
            nu_qp = scalar_dtype(material_qp[1])
            mu = E_qp / (scalar_dtype(2.0) * (scalar_dtype(1.0) + nu_qp))
            kappa = E_qp / (
                scalar_dtype(3.0) * (scalar_dtype(1.0) - scalar_dtype(2.0) * nu_qp)
            )

        F = wp.identity(n=3, dtype=scalar_dtype) + fem.grad(u, s)
        J = wp.determinant(F)
        lnJ = wp.log(J)
        J_m23 = wp.pow(J, _neg_two_thirds)
        I1 = wp.ddot(F, F)
        W = _half * mu * (J_m23 * I1 - _three) + _half * kappa * lnJ * lnJ

        if _sharp_vol:
            _hs = _half * (_one + wp.tanh(_sharp_k * (phi - _half)))
            phi_weight = _one_minus_floor * _hs * phi + _phi_floor
        else:
            phi_weight = _one_minus_floor * phi + _phi_floor
        u_at_qp = fem.inner(u, s)
        local_body = body_const
        if _spatial_material:
            local_body = local_body + scalar_dtype(material_qp[2]) * acceleration_const
        result = phi_weight * W - body_load_scale * phi_weight * wp.dot(
            u_at_qp, local_body
        )

        psi_D_raw = psi_D_arr[qp]
        psi_D = vec3_t(
            scalar_dtype(psi_D_raw[0]),
            scalar_dtype(psi_D_raw[1]),
            scalar_dtype(psi_D_raw[2]),
        )
        if psi_D[0] > 0.5 or psi_D[1] > 0.5 or psi_D[2] > 0.5:
            if phi > _phi_thr:
                ub_raw = u_bar_arr[qp]
                u_bar_v = vec3_t(
                    scalar_dtype(ub_raw[0]),
                    scalar_dtype(ub_raw[1]),
                    scalar_dtype(ub_raw[2]),
                )
                gap_D = wp.cw_mul(psi_D, u_at_qp - u_bar_v)
                F_inv_T = wp.transpose(wp.inverse(F))
                iso = mu * J_m23
                P = iso * F + (kappa * lnJ - iso * I1 * _one_third) * F_inv_T
                # Its variation is consistency + symmetry of the residual.
                result = result + wp.dot(P * gp, gap_D)
                result = result + _half * beta * grad_phi_mag * wp.dot(gap_D, gap_D)

        psi_N = psi_N_arr[qp]
        if psi_N > 0.5:
            if phi > _phi_thr:
                tb_raw = t_bar_arr[qp]
                t_bar_v = vec3_t(
                    scalar_dtype(tb_raw[0]),
                    scalar_dtype(tb_raw[1]),
                    scalar_dtype(tb_raw[2]),
                )
                nf_raw = n_face_arr[qp]
                nf = vec3_t(
                    scalar_dtype(nf_raw[0]),
                    scalar_dtype(nf_raw[1]),
                    scalar_dtype(nf_raw[2]),
                )
                dphi_dn = wp.max(scalar_dtype(0.0), -wp.dot(gp, nf))
                result = result - wp.dot(t_bar_v, u_at_qp) * dphi_dn

        return result

    return band_energy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _symmetry_sign(field) -> float:
    mode = field.params.get("_symmetry_sign_mode", "default")
    return {"default": 1.0, "sym_neg": -1.0, "no_sym": 0.0}.get(mode, 1.0)


def _check_supported(field):
    if field.dim != 3:
        raise NotImplementedError("total_energy: the Nitsche body is 3-D only")
    if _symmetry_sign(field) != 1.0:
        raise ValueError(
            "total_energy: only the symmetric Nitsche form (symmetry_sign=+1) is "
            "the gradient of an energy; 'sym_neg' and 'no_sym' have none "
            "(see the energy section of the nitsche_rules docstring)"
        )
    use_hidden_phi = getattr(field, "_use_phase_field_design", None)
    if use_hidden_phi is not None and use_hidden_phi():
        raise NotImplementedError("total_energy: hidden-phi designs are not supported")


def _integrands(field):
    """Build (once per field and configuration) the two energy integrands."""
    sd = field._integrand_scalar_dtype
    pf = float(field._phi_floor)
    key = (
        sd,
        pf,
        bool(field.params.get("sharp_volumetric", False)),
        float(field.params.get("nitsche_phi_threshold", pf)),
        bool(field._has_spatial_material),
        tuple(float(b) for b in field.params.get("B", (0.0,) * 3)),
        tuple(float(a) for a in field.params.get("material_acceleration", (0.0,) * 3)),
    )
    cache = getattr(field, "_energy_integrands", None)
    if cache is not None and cache[0] == key:
        return cache[1], cache[2]
    vol = _make_volume_energy_integrand(sd, key[4])
    band = _make_band_energy_integrand(
        key[5], sd, key[1], key[2], key[3], key[4], key[6]
    )
    field._energy_integrands = (key, vol, band)
    return vol, band


def _scalar_integral_into(integrand, fields, values, quadrature, out, k):
    """The scalar integral into ``out[k]`` (float64), no host read."""
    fem.integrate(
        integrand,
        fields=fields,
        values=values,
        quadrature=quadrature,
        accumulate_dtype=wp.float64,
        output=out[k : k + 1],
    )


def _with_dofs(field, u):
    """A discrete field on ``field.space`` holding the dof values ``u``."""
    if u is None:
        return field.u
    uf = field.space.make_field()
    wp.copy(dest=uf.dof_values, src=u)
    return uf


def _external_loads(field):
    """Load vectors that ``_evaluate_residual`` subtracts (times load scale)."""
    mc = field._mesh_cache
    loads = []
    if mc.get("neumann") is not None:
        loads.append(mc["neumann"])
    elif len(getattr(field, "neumann_bcs", ())) > 0:
        loads.append(field._assemble_neumann_bcs())
    has_configured_body = (
        getattr(field.params, "B", None) is not None
        and any(b != 0.0 for b in field.params.B)
    ) or (
        field._has_spatial_material
        and any(a != 0.0 for a in field.params.get("material_acceleration", ()))
    )
    body = mc.get("body")
    if body is None and has_configured_body:
        body = field._assemble_body_forces(mc["domain"], mc["test"])
    if body is not None:
        loads.append(body)
    return loads


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def energy_parts(field, out=None, u=None):
    """``total_energy``'s parts on the device, without a host read.

    Writes the volume integral, each Nitsche band part (chunk), then u·f of
    each external load f into the float64 array ``out`` (a new array if
    ``out`` is None or too short).  Returns ``combine``: ``combine(values)``,
    given the host values of those entries, is Pi summed exactly as
    ``total_energy`` sums it (the same float64 operations in the same order);
    ``combine.out`` is the array written and ``combine.count`` the number of
    entries.  A caller that needs several device scalars at once (a line
    search: the energy, the other terms of its merit, a slope) launches them
    all and reads them together: one host sync instead of one per scalar.
    """
    _check_supported(field)
    vol, band = _integrands(field)
    uf = _with_dofs(field, u)
    sd = field._integrand_scalar_dtype
    mat = getattr(field, "material_field", field.e)
    if getattr(field, "_nitsche_chunks", None):
        parts = [(field._nitsche_values(c), c.quadrature) for c in field._nitsche_chunks]
    else:
        parts = [(field._nitsche_values(), field._correction_quadrature)]
    loads = _external_loads(field)
    nb, nl = len(parts), len(loads)
    if out is None or out.shape[0] < 1 + nb + nl:
        out = wp.zeros(1 + nb + nl, dtype=wp.float64, device=field.device)
    elif out.dtype != wp.float64:
        raise ValueError("energy_parts: out must be a float64 array")

    # Standard path: phi_weight is baked into the quadrature weights.
    std_fields = {"u": uf}
    if field._has_spatial_material:
        std_fields["material"] = field.material_field
    _scalar_integral_into(
        vol,
        std_fields,
        {"mu": sd(field.mu), "kappa": sd(field.kappa)},
        field._default_quadrature(),
        out,
        0,
    )
    # Nitsche band, per chunk or flat, with the residual's own arrays.
    for k, (values, quadrature) in enumerate(parts):
        _scalar_integral_into(band, {"u": uf, "material": mat}, values, quadrature, out, 1 + k)
    if loads:
        # on Warp's stream, which the integrals above and the caller's read use: under a
        # caller's own torch stream these writes would otherwise be unordered with the read
        dev = wp.get_device(field.device)
        ctx = torch.cuda.stream(wp.stream_to_torch(wp.get_stream(dev))) if dev.is_cuda else contextlib.nullcontext()
        with ctx:
            ot = wp.to_torch(out)
            tu = wp.to_torch(uf.dof_values).double().reshape(-1)
            for k, load in enumerate(loads):
                ot[1 + nb + k] = (wp.to_torch(load).double().reshape(-1) * tu).sum()
    scale = float(field.current_load_scale)

    def combine(values):
        energy = float(values[0])
        for k in range(nb):
            energy += float(values[1 + k])
        for k in range(nl):
            energy -= scale * float(values[1 + nb + k])
        return energy

    combine.out = out
    combine.count = 1 + nb + nl
    return combine


def total_energy(field, u=None) -> float:
    """Potential energy Pi(u) whose gradient is ``field``'s raw residual.

    Args:
        field: a built ``NitscheNeoHookean`` (symmetric Nitsche, frozen beta).
        u: optional dof array (same dtype and length as ``field.u.dof_values``);
           defaults to the current ``field.u``.

    Returns:
        Pi as a Python float, accumulated in float64.  It is evaluated at the
        field's current Nitsche data (u_bar and t_bar as scaled by the last
        ``_scale_nitsche_bc_fields``) and at ``field.current_load_scale``, the
        state that ``_evaluate_residual`` uses.  Hard (projected) Dirichlet and
        hanging-node constraints are not part of Pi; they restrict its domain.
        The parts (``energy_parts``) are read back in one transfer.
    """
    combine = energy_parts(field, None, u)
    return combine(combine.out.numpy())


def residual(field, u=None):
    """Raw residual R = dPi/du (before condensation and projection)."""
    if u is not None:
        saved = wp.clone(field.u.dof_values)
        wp.copy(dest=field.u.dof_values, src=u)
    try:
        mc = field._mesh_cache
        if getattr(field, "_current_preprocessed_e", None) is None:
            field._current_preprocessed_e = field.e
        from .abstract_field import lazy_entry

        return field._evaluate_residual(
            mc["domain"], mc["test"], lazy_entry(mc, "boundary"), lazy_entry(mc, "bd_test"),
            neumann_load=mc["neumann"], body_force=mc["body"],
        )
    finally:
        if u is not None:
            wp.copy(dest=field.u.dof_values, src=saved)


def tangent(field, u=None, exact: bool = True):
    """Raw tangent K = dR/du as a fresh BSR (before condensation and projection).

    ``exact=True`` includes the d2P block of the symmetry term, so K is the
    Hessian of ``total_energy``; ``exact=False`` drops it (``skip_d2P=True``).
    The matrix uses the field's tangent accumulation type
    (float64 when ``tangent_f64``).
    """
    if u is not None:
        saved = wp.clone(field.u.dof_values)
        wp.copy(dest=field.u.dof_values, src=u)
    try:
        mc = field._mesh_cache
        if getattr(field, "_current_preprocessed_e", None) is None:
            field._current_preprocessed_e = field.e
        sd = field._integrand_scalar_dtype
        values = {"mu": sd(field.mu), "kappa": sd(field.kappa)}
        values.update(field._extra_integrate_values())
        fields = {
            "u": field.u, "du": mc["trial"], "v": mc["test"],
            "e": field._current_preprocessed_e,
        }
        if field._has_spatial_material:
            fields["material"] = field.material_field
        acc = field._tangent_accumulate_dtype()
        K = fem.integrate(
            field._tangent_integrand,
            fields=fields,
            values=values,
            quadrature=field._default_quadrature(),
            accumulate_dtype=acc,
            output_dtype=acc,
            **field._extra_integrate_kwargs(),
        )
        K = field._post_tangent_assembly(K)
        field._add_to_tangent(K, skip_d2P=not exact)
        field._add_diagonal_tangent(K)
        return K
    finally:
        if u is not None:
            wp.copy(dest=field.u.dof_values, src=saved)
