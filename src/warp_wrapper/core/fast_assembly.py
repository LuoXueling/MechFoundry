"""Values-only tangent, residual and Dirichlet projection (stages C8, C8b, B1).

The sparse pattern of the tangent K never changes on a mesh, so it is built
once per mesh, together with gather lists: for every block (r, c), r <= c, of
the matrix the solver uses (``K_extended`` with the hanging-node fill-in, or
the standard K), the (element, test corner, trial corner) triples that
contribute to it, by element index.  Every Newton iteration then only writes
numbers into that fixed pattern:

    K.values <- 0               (the condensation fill-in blocks stay zero)
    qp kernel      one thread per (element, QP): F, J, F^-1, J^(-2/3), ln J,
                   the weights and the gated Nitsche data, once per point;
    hessian kernel (skip_d2P=False only) one thread per Dirichlet-active point;
    element kernel one thread per (element, corner pair a <= b): the element's
                   3x3 block summed over its 8 points, into a buffer;
    gather kernel  one thread per block r <= c of K: the element blocks summed
                   in a fixed order, written to (r, c) and, transposed, to
                   (c, r).

No atomics are used, so K is reproducible bit for bit from run to run and
exactly symmetric.

There are no COO triplets, no sort, no temporary Nitsche matrix, no
``bsr_axpy`` union and no ``scatter_to_extended``.

The block is the closed form of ``sum_JL x_J dP_iJ/dF_kL y_L`` for the
production neo-Hookean P (``neoHookean.py`` ``tangent``), contracted with
two gradients.  It reproduces, term by term:

* the volume integrand ``ddot(dP[grad du], grad v)`` with the phi-baked
  standard quadrature weights (``NitscheNeoHookean._build_standard_quadrature``);
* the Nitsche integrand ``nitsche_tangent`` with the production options
  (``correction=False``, symmetry sign +1, ``sharp_volumetric=False``, no
  spatial material): ``phi_weight`` times the volume term, consistency,
  symmetry and the penalty ``beta |grad phi| N_a N_b diag(psi_D)``, gated by
  ``qp_active``, ``psi_D > 0.5`` and ``phi > nitsche_phi_threshold``; with
  ``skip_d2P=False`` (a per-call switch) also the d2P term, through the 9x9
  F-Hessian of ``(P(F) grad phi) . psi_D (.) (u - u_bar)`` at each
  Dirichlet-active point, which a third kernel computes for those points only.  beta, phi, grad phi, psi_D and the QP
  weights are read from the same per-QP arrays the integrand reads.

Precision follows the integrands: the kinematics run in the integrand scalar
type (float64 under ``use_mixed_precision``); the contraction and the sum over
the 8 points run in float64 whenever the kinematics or K are float64; each
element block is rounded to K's scalar type, and the sum over elements runs
in the contraction type before the last rounding.  The tangent
of the supported configuration is symmetric, so only blocks with row <= column
are evaluated.

Configurations outside the ones above fall back to ``fem.integrate``
(:func:`values_only_tangent` returns ``None`` and logs one line per field and
reason).

:func:`project_system_matrix_values_only` replaces
``fem.project_system_matrix`` on the fixed pattern: for a block-diagonal
projector P, ``K_rc <- (I - P_r) K_rc (I - P_c) + delta_rc P_r``.  With the
0/1 diagonal blocks of ``build_bc_projector`` every product is exact, so the
result is bit-identical to ``fem.project_system_matrix``.

Zero-block pruning.  ``fem.integrate`` builds K from COO triplets and, by
default, drops blocks that are exactly zero, which would shift the pattern
under a scatter map built on an earlier iteration.  The pattern built here
comes from the element connectivity, never from values, so it cannot lose a
block; the fallback path passes ``prune_numerical_zeros=False`` for the same
reason (see ``AbstractField.step``).

:class:`ValuesOnlyResidual` (stage C8b) does the same for the Newton
residual of the same supported configurations: the volume integrand
``P : grad v`` and the Nitsche integrand ``nitsche_stress`` (consistency,
symmetry, penalty, Neumann and the band body load), evaluated once per point
and gathered per node in a fixed order, with no atomics.  Its pattern is the
node-to-(element, corner) incidence of the connectivity.  It replaces the
two ``fem.integrate`` calls of ``_evaluate_residual`` / ``_add_to_residual``
when no tape is recording; a tape pass, and every configuration
:func:`unsupported_residual_reason` rejects, keeps ``fem.integrate``.  It
agrees with ``fem.integrate`` to round-off (the per-point sums are grouped
differently), not bit for bit.

P1 tetrahedra (stage B1).  The plain ``NeoHookean`` field on a degree-1
``fem.Tetmesh`` (the body-fitted ``TetNeoHookean`` of
``experiments/bodyfitted_vs_nitsche``) takes the same route
(:func:`p1_unsupported_reason` says when): the pattern is built once per mesh
from the tet connectivity (10 corner pairs a <= b per element), and per
iteration one thread per element computes grad u, F, J, F^-1 once and writes
its 10 blocks ``vol * ddot(dP[grad N_b], grad N_a)`` (the shared
:func:`_nh_block_func`) or its 4 corner forces ``vol * P grad N_a``; the
gathers are the hex ones.  On a P1 tet the integrand is constant per element,
so the element volume replaces the quadrature rule.  K and R agree with
``fem.integrate`` to round-off: the float64 residual to ~1e-16; the float32
tangent to float32 rounding (``fem.integrate`` accumulates it in float32, this
path in float64 with one rounding per element block and one per matrix block).
The external loads (the per-side traction table, body force) are assembled
once at set-up and added by ``_evaluate_residual`` after either path.  P2 tets
and every other configuration fall back to ``fem.integrate``.

This module is imported lazily from ``step()`` and ``_evaluate_residual``.
Its kernels are generated on first use and live in their own modules.
"""

import time

import numpy as np
import torch
import warp as wp
import warp.fem as fem
from warp.sparse import bsr_get_diag, bsr_set_from_triplets, bsr_zeros

# Warp Hexmesh corner order (matches nitsche_field._HEX_CORNERS).
_CORNERS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ]
)


class PatternError(RuntimeError):
    """The values-only pattern cannot be used for this mesh or matrix."""


# ---------------------------------------------------------------------------
# Reference tables
# ---------------------------------------------------------------------------


def reference_tables(points):
    """Q1 values ``N[q, a]`` and reference gradients ``dN[q, a, :]``.

    *points* are the quadrature's own reference points (8, 3), evaluated in
    float64 from whatever precision the quadrature stores them in.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    nq = pts.shape[0]
    N = np.zeros((nq, 8))
    dN = np.zeros((nq, 8, 3))
    for q in range(nq):
        xi = pts[q]
        for a in range(8):
            f = [xi[d] if _CORNERS[a, d] else 1.0 - xi[d] for d in range(3)]
            s = [1.0 if _CORNERS[a, d] else -1.0 for d in range(3)]
            N[q, a] = f[0] * f[1] * f[2]
            dN[q, a] = [s[0] * f[1] * f[2], f[0] * s[1] * f[2], f[0] * f[1] * s[2]]
    return N, dN


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------

_TANGENT_KERNELS = {}
_QP_STRUCTS = {}


def _qp_struct(cd):
    """Per-QP buffer record, one struct type per contraction dtype.

    Warp identifies structs by their layout, so two kernel sets with the same
    contraction dtype must share one Python struct object.
    """
    if cd not in _QP_STRUCTS:
        vec3c = wp.types.vector(length=3, dtype=cd)
        mat33c = wp.types.matrix(shape=(3, 3), dtype=cd)

        @wp.struct
        class QPData:
            F: mat33c
            FiT: mat33c
            muJ23: cd
            lnJ: cd
            I1_3: cd
            w_vol: cd
            w_nit: cd
            pen: cd
            gp: vec3c
            psiD: vec3c

        _QP_STRUCTS[cd] = QPData
    return _QP_STRUCTS[cd]


_NH_BLOCK_FUNCS = {}


def _nh_block_func(cd):
    """The neo-Hookean tangent block, shared by the hex (Nitsche) and P1 tet kernels.

    ``nh_block(F, F^-T, mu J^(-2/3), ln J, I1/3, kappa, x, y)`` is
    sum_{J,L} x_J (dP_iJ / dF_kL) y_L for the production neo-Hookean P
    (``neoHookean.py`` ``tangent``):

        mu J^(-2/3) [-2/3 (A x) (x) (F^-T y) + (x.y) I - 2/3 (F^-T x) (x) (F y)
                     + I1/3 (F^-T y) (x) (F^-T x)]
        + kappa [(F^-T x) (x) (F^-T y) - ln J (F^-T y) (x) (F^-T x)],

    with A = F - I1/3 F^-T, in the contraction type *cd*.
    """
    if cd in _NH_BLOCK_FUNCS:
        return _NH_BLOCK_FUNCS[cd]
    vec3c = wp.types.vector(length=3, dtype=cd)
    mat33c = wp.types.matrix(shape=(3, 3), dtype=cd)
    _m23c = cd(-2.0 / 3.0)

    @wp.func
    def nh_block(F: mat33c, FiT: mat33c, muJ23: cd, lnJ: cd, I1_3: cd, kappa: cd, x: vec3c, y: vec3c):
        cx = FiT * x
        cy = FiT * y
        A = F - I1_3 * FiT
        iso = (
            _m23c * wp.outer(A * x, cy)
            + wp.dot(x, y) * wp.identity(n=3, dtype=cd)
            + _m23c * wp.outer(cx, F * y)
            + I1_3 * wp.outer(cy, cx)
        )
        vol = wp.outer(cx, cy) - lnJ * wp.outer(cy, cx)
        return muJ23 * iso + kappa * vol

    _NH_BLOCK_FUNCS[cd] = nh_block
    return nh_block


def _tangent_kernels(sd, od):
    """Kernels for kinematics dtype *sd* and K scalar type *od*.

    The QP buffer and the contraction run in float64 whenever either the
    kinematics or K is float64, as fem.integrate evaluates the whole integrand
    (contraction included) in the integrand's scalar type.  Under mixed
    precision (float64 kinematics, float32 K) a float32 contraction measured
    9.5e-8 against fem.integrate in Probe E, but cost one extra Newton
    iteration on a depth-8 benchmark case (claw-hammer, rel 1e-6); the
    float64 contraction did not.
    """
    key = (sd, od)
    if key in _TANGENT_KERNELS:
        return _TANGENT_KERNELS[key]
    cd = wp.float64 if (sd == wp.float64 or od == wp.float64) else wp.float32
    vec3s = wp.types.vector(length=3, dtype=sd)
    mat33s = wp.types.matrix(shape=(3, 3), dtype=sd)
    mat33o = wp.types.matrix(shape=(3, 3), dtype=od)
    vec3c = wp.types.vector(length=3, dtype=cd)
    mat33c = wp.types.matrix(shape=(3, 3), dtype=cd)
    _m23c = cd(-2.0 / 3.0)
    _zeroc = cd(0.0)
    _m23 = sd(-2.0 / 3.0)
    _third = sd(1.0 / 3.0)
    _zero = sd(0.0)
    _half = sd(0.5)
    _thirdc = cd(1.0 / 3.0)
    _twoc = cd(2.0)
    _onec = cd(1.0)
    _halfc = cd(0.5)
    QPData = _qp_struct(cd)

    @wp.func
    def to_c33(m: mat33s):
        return mat33c(
            cd(m[0, 0]), cd(m[0, 1]), cd(m[0, 2]),
            cd(m[1, 0]), cd(m[1, 1]), cd(m[1, 2]),
            cd(m[2, 0]), cd(m[2, 1]), cd(m[2, 2]),
        )

    @wp.func
    def to_c3(v: vec3s):
        return vec3c(cd(v[0]), cd(v[1]), cd(v[2]))

    nh_block = _nh_block_func(cd)

    @wp.func
    def bvol(d: QPData, kappa: cd, x: vec3c, y: vec3c):
        return nh_block(d.F, d.FiT, d.muJ23, d.lnJ, d.I1_3, kappa, x, y)

    @wp.func
    def d2p_dot(d: QPData, kappa: cd, H1: mat33c, H2: mat33c, gp: vec3c, g: vec3c):
        # (d2P/dF2[H1, H2] grad phi) . g, term by term as nitsche_tangent's
        # skip_d2P_flag == 0 branch (H1 = trial gradient, H2 = test gradient).
        FiT = d.FiT
        A = d.F - d.I1_3 * FiT
        tr1 = wp.ddot(FiT, H1)
        tr2 = wp.ddot(FiT, H2)
        dI1_1 = _twoc * wp.ddot(d.F, H1)
        dI1_2 = _twoc * wp.ddot(d.F, H2)
        G1 = -(FiT * wp.transpose(H1) * FiT)
        G2 = -(FiT * wp.transpose(H2) * FiT)
        dA_1 = H1 - (dI1_1 * _thirdc) * FiT - d.I1_3 * G1
        dA_2 = H2 - (dI1_2 * _thirdc) * FiT - d.I1_3 * G2
        B1 = FiT * wp.transpose(H1)
        B2 = FiT * wp.transpose(H2)
        dG1_dH2 = (B2 * B1 + B1 * B2) * FiT
        G2_H1 = wp.ddot(G2, H1)
        H2_H1 = wp.ddot(H2, H1)
        d2P = d.muJ23 * (
            _m23c * (_m23c * tr1 * tr2 * A + G2_H1 * A + tr1 * dA_2 + tr2 * dA_1)
            + _m23c * H2_H1 * FiT
            - _thirdc * dI1_1 * G2
            - _thirdc * dI1_2 * G1
            - d.I1_3 * dG1_dH2
        )
        d2P = d2P + kappa * (G2_H1 * FiT + tr1 * G2 + tr2 * G1 + d.lnJ * dG1_dH2)
        return wp.dot(d2P * gp, g)

    @wp.func
    def unit33(p: int):
        m = mat33c()
        m[p // 3, p - 3 * (p // 3)] = _onec
        return m

    @wp.func
    def elem_jacobian(pos: wp.array(dtype=vec3s), conn: wp.array2d(dtype=int), e: int):
        # Affine (octree) cells: the Jacobian is constant over the element.
        p0 = pos[conn[e, 0]]
        e0 = pos[conn[e, 1]] - p0
        e1 = pos[conn[e, 3]] - p0
        e2 = pos[conn[e, 4]] - p0
        return mat33s(e0[0], e1[0], e2[0], e0[1], e1[1], e2[1], e0[2], e1[2], e2[2])

    @wp.kernel(enable_backward=False, module="unique")
    def qp_kernel(
        conn: wp.array2d(dtype=int),
        pos: wp.array(dtype=vec3s),
        u: wp.array(dtype=vec3s),
        is_bnd: wp.array(dtype=wp.int32),
        w_std: wp.array2d(dtype=sd),
        w_cor: wp.array2d(dtype=sd),
        phi_arr: wp.array(dtype=wp.float32),
        gphi_arr: wp.array(dtype=wp.vec3),
        gmag_arr: wp.array(dtype=wp.float32),
        beta_arr: wp.array(dtype=wp.float32),
        psiD_arr: wp.array(dtype=wp.vec3),
        active_arr: wp.array(dtype=wp.int32),
        dN: wp.array2d(dtype=vec3s),
        mu: sd,
        phi_floor: sd,
        one_minus_floor: sd,
        phi_thr: sd,
        skip_d2p: int,
        out: wp.array(dtype=QPData),
        dmask: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        e = i // 8
        q = i - 8 * e
        Jm = elem_jacobian(pos, conn, e)
        detJ = wp.determinant(Jm)
        JiT = wp.transpose(wp.inverse(Jm))
        gu = mat33s()
        for b in range(8):
            gu += wp.outer(u[conn[e, b]], JiT * dN[q, b])
        F = wp.identity(n=3, dtype=sd) + gu
        J = wp.determinant(F)
        FiT = wp.transpose(wp.inverse(F))
        d = QPData()
        d.F = to_c33(F)
        d.FiT = to_c33(FiT)
        d.muJ23 = cd(mu * wp.pow(J, _m23))
        d.lnJ = cd(wp.log(J))
        d.I1_3 = cd(wp.ddot(F, F) * _third)
        w_vol = w_std[e, q] * detJ
        w_nit = _zero
        pen = _zero
        gp = vec3s()
        psiD = vec3s()
        if is_bnd[e] != 0:
            k = 8 * e + q
            if active_arr[k] != 0:
                wn = w_cor[e, q] * detJ
                phi = sd(phi_arr[k])
                w_vol += wn * (one_minus_floor * phi + phi_floor)
                pr = psiD_arr[k]
                psiD = vec3s(sd(pr[0]), sd(pr[1]), sd(pr[2]))
                if psiD[0] > _half or psiD[1] > _half or psiD[2] > _half:
                    if phi > phi_thr:
                        w_nit = wn
                        pen = sd(beta_arr[k]) * sd(gmag_arr[k]) * wn
                        g = gphi_arr[k]
                        gp = vec3s(sd(g[0]), sd(g[1]), sd(g[2]))
                    else:
                        psiD = vec3s()
                else:
                    psiD = vec3s()
        d.w_vol = cd(w_vol)
        d.w_nit = cd(w_nit)
        d.pen = cd(pen)
        d.gp = to_c3(gp)
        d.psiD = to_c3(psiD)
        out[i] = d
        if skip_d2p == 0 and w_nit != _zero:
            dmask[i] = 1
        else:
            dmask[i] = 0

    @wp.kernel(enable_backward=False, module="unique")
    def hessian_kernel(
        qidx: wp.array(dtype=wp.int32),
        conn: wp.array2d(dtype=int),
        u: wp.array(dtype=vec3s),
        ubar_arr: wp.array(dtype=wp.vec3),
        Ns: wp.array2d(dtype=sd),
        qpd: wp.array(dtype=QPData),
        kappa: cd,
        Hb: wp.array2d(dtype=cd),
    ):
        # Dirichlet-active band points only (skip_d2P=False): the 9x9 F-Hessian
        # H[(i,J),(k,L)] of Phi(F) = (P(F) grad phi) . g with
        # g = psi_D (.) (u_q - u_bar_q), stored row (i,J) = 3i+J, column 3k+L.
        # It is symmetric (a true Hessian), so 45 of the 81 entries are evaluated.
        j = wp.tid()
        i = int(qidx[j])
        e = i // 8
        q = i - 8 * e
        uq = vec3s()
        for b in range(8):
            uq += Ns[q, b] * u[conn[e, b]]
        ub = ubar_arr[i]
        dlt = uq - vec3s(sd(ub[0]), sd(ub[1]), sd(ub[2]))
        d = qpd[i]
        g = wp.cw_mul(d.psiD, to_c3(dlt))
        for r in range(9):
            Er = unit33(r)
            for c in range(r, 9):
                h = d2p_dot(d, kappa, unit33(c), Er, d.gp, g)
                Hb[j, 9 * r + c] = h
                Hb[j, 9 * c + r] = h

    @wp.func
    def element_block(
        e: int,
        a: int,
        b: int,
        conn: wp.array2d(dtype=int),
        pos: wp.array(dtype=vec3s),
        qpd: wp.array(dtype=QPData),
        dN: wp.array2d(dtype=vec3c),
        Nv: wp.array2d(dtype=cd),
        kappa: cd,
        sym_sign: cd,
        skip_d2p: int,
        hidx: wp.array(dtype=wp.int32),
        Hb: wp.array2d(dtype=cd),
    ):
        # Element e's contribution to the block (row conn[e,a], col conn[e,b]),
        # summed over its 8 points.
        JiT = to_c33(wp.transpose(wp.inverse(elem_jacobian(pos, conn, e))))
        blk = mat33c()
        for q in range(8):
            d = qpd[8 * e + q]
            ga = JiT * dN[q, a]
            gb = JiT * dN[q, b]
            blk += d.w_vol * bvol(d, kappa, ga, gb)
            if d.w_nit != _zeroc:
                Na = Nv[q, a]
                Nb = Nv[q, b]
                Dp = wp.diag(d.psiD)
                cons = Na * (Dp * bvol(d, kappa, d.gp, gb))
                symm = Nb * wp.transpose(Dp * bvol(d, kappa, d.gp, ga))
                blk += d.w_nit * (cons + sym_sign * symm)
                blk += (d.pen * Na * Nb) * Dp
                if skip_d2p == 0:
                    # d2P term: sum_JL H[(i,J),(k,L)] ga_J gb_L.
                    h = hidx[8 * e + q]
                    if h >= 0:
                        hb = mat33c()
                        for ii in range(3):
                            for kk in range(3):
                                acc = _zeroc
                                for jj in range(3):
                                    for ll in range(3):
                                        acc += Hb[h, 9 * (3 * ii + jj) + 3 * kk + ll] * ga[jj] * gb[ll]
                                hb[ii, kk] = acc
                        blk += (d.w_nit * sym_sign) * hb
        return blk

    @wp.kernel(enable_backward=False, module="unique")
    def element_kernel(
        conn: wp.array2d(dtype=int),
        pos: wp.array(dtype=vec3s),
        qpd: wp.array(dtype=QPData),
        dN: wp.array2d(dtype=vec3c),
        Nv: wp.array2d(dtype=cd),
        pair_a: wp.array(dtype=wp.int32),
        pair_b: wp.array(dtype=wp.int32),
        kappa: cd,
        sym_sign: cd,
        skip_d2p: int,
        hidx: wp.array(dtype=wp.int32),
        Hb: wp.array2d(dtype=cd),
        Eb: wp.array(dtype=mat33o),
    ):
        # One thread per element and corner pair a <= b (36 per element):
        # the element's block for (conn[e,a], conn[e,b]).  The supported
        # tangent is symmetric (hyperelastic dP/dF has major symmetry; the
        # symmetric-Nitsche consistency and symmetry terms are each other's
        # transposes; the penalty is diagonal; the d2P term is a Hessian), so
        # the (b, a) block is the transpose and is not evaluated.
        t = wp.tid()
        e = t // 36
        p = t - 36 * e
        blk = element_block(
            e, pair_a[p], pair_b[p], conn, pos, qpd, dN, Nv, kappa, sym_sign, skip_d2p, hidx, Hb
        )
        Eb[t] = mat33o(
            od(blk[0, 0]), od(blk[0, 1]), od(blk[0, 2]),
            od(blk[1, 0]), od(blk[1, 1]), od(blk[1, 2]),
            od(blk[2, 0]), od(blk[2, 1]), od(blk[2, 2]),
        )

    @wp.func
    def to_c33o(m: mat33o):
        return mat33c(
            cd(m[0, 0]), cd(m[0, 1]), cd(m[0, 2]),
            cd(m[1, 0]), cd(m[1, 1]), cd(m[1, 2]),
            cd(m[2, 0]), cd(m[2, 1]), cd(m[2, 2]),
        )

    @wp.kernel(enable_backward=False, module="unique")
    def gather_kernel(
        owners: wp.array(dtype=wp.int32),
        mirror: wp.array(dtype=wp.int32),
        cstart: wp.array(dtype=wp.int32),
        contrib: wp.array(dtype=wp.int32),
        Eb: wp.array(dtype=mat33o),
        Kv: wp.array(dtype=mat33o),
    ):
        # One thread per block (r, c), r <= c, of K that some element touches:
        # it sums the element blocks in a fixed order (element index), in the
        # contraction type, and writes the block and, for r < c, its transpose
        # into (c, r).  No atomics, so K is reproducible bit for bit and
        # exactly symmetric.  contrib holds 2 * (36 e + pair) + (1 if the
        # element's corner pair is stored as (b, a), i.e. transposed).
        j = wp.tid()
        slot = owners[j]
        blk = mat33c()
        for k in range(cstart[slot], cstart[slot + 1]):
            cid = contrib[k]
            eb = to_c33o(Eb[cid // 2])
            if cid - 2 * (cid // 2) == 1:
                eb = wp.transpose(eb)
            blk += eb
        m = mirror[j]
        if m == slot:
            # A diagonal block is symmetric in exact arithmetic; make it so in
            # floating point too.
            blk = _halfc * (blk + wp.transpose(blk))
        ob = mat33o(
            od(blk[0, 0]), od(blk[0, 1]), od(blk[0, 2]),
            od(blk[1, 0]), od(blk[1, 1]), od(blk[1, 2]),
            od(blk[2, 0]), od(blk[2, 1]), od(blk[2, 2]),
        )
        Kv[slot] = ob
        if m != slot:
            Kv[m] = wp.transpose(ob)

    _TANGENT_KERNELS[key] = (QPData, qp_kernel, hessian_kernel, element_kernel, gather_kernel)
    return _TANGENT_KERNELS[key]


_RESIDUAL_KERNELS = {}
_RQP_STRUCTS = {}


def _rqp_struct(cd):
    """Per-QP record of the values-only residual (one struct type per dtype).

    ``M`` is the QP's coefficient of the reference gradient, ``h`` that of the
    shape value: corner a of the element receives ``M dN_a + N_a h``.
    """
    if cd not in _RQP_STRUCTS:
        vec3c = wp.types.vector(length=3, dtype=cd)
        mat33c = wp.types.matrix(shape=(3, 3), dtype=cd)

        @wp.struct
        class RQPData:
            M: mat33c
            h: vec3c

        _RQP_STRUCTS[cd] = RQPData
    return _RQP_STRUCTS[cd]


def _residual_kernels(sd, od):
    """Residual kernels for kinematics dtype *sd* and R's scalar type *od*.

    As for the tangent, the per-QP records and the sums run in float64
    whenever the kinematics or R are float64 (``fem.integrate`` accumulates
    the residual in the integrand's scalar type); single-precision runs stay
    in float32 throughout, as ``fem.integrate`` does.
    """
    key = (sd, od)
    if key in _RESIDUAL_KERNELS:
        return _RESIDUAL_KERNELS[key]
    cd = wp.float64 if (sd == wp.float64 or od == wp.float64) else wp.float32
    vec3s = wp.types.vector(length=3, dtype=sd)
    mat33s = wp.types.matrix(shape=(3, 3), dtype=sd)
    vec3c = wp.types.vector(length=3, dtype=cd)
    mat33c = wp.types.matrix(shape=(3, 3), dtype=cd)
    vec3o = wp.types.vector(length=3, dtype=od)
    _m23 = sd(-2.0 / 3.0)
    _third = sd(1.0 / 3.0)
    _two = sd(2.0)
    _zero = sd(0.0)
    _half = sd(0.5)
    _halff = wp.float32(0.5)
    RQPData = _rqp_struct(cd)

    @wp.func
    def to_c33(m: mat33s):
        return mat33c(
            cd(m[0, 0]), cd(m[0, 1]), cd(m[0, 2]),
            cd(m[1, 0]), cd(m[1, 1]), cd(m[1, 2]),
            cd(m[2, 0]), cd(m[2, 1]), cd(m[2, 2]),
        )

    @wp.func
    def to_c3(v: vec3s):
        return vec3c(cd(v[0]), cd(v[1]), cd(v[2]))

    @wp.func
    def elem_jacobian(pos: wp.array(dtype=vec3s), conn: wp.array2d(dtype=int), e: int):
        # Affine (octree) cells: the Jacobian is constant over the element.
        p0 = pos[conn[e, 0]]
        e0 = pos[conn[e, 1]] - p0
        e1 = pos[conn[e, 3]] - p0
        e2 = pos[conn[e, 4]] - p0
        return mat33s(e0[0], e1[0], e2[0], e0[1], e1[1], e2[1], e0[2], e1[2], e2[2])

    @wp.func
    def to_s3(v: wp.vec3):
        return vec3s(sd(v[0]), sd(v[1]), sd(v[2]))

    @wp.kernel(enable_backward=False, module="unique")
    def rqp_kernel(
        conn: wp.array2d(dtype=int),
        pos: wp.array(dtype=vec3s),
        u: wp.array(dtype=vec3s),
        is_bnd: wp.array(dtype=wp.int32),
        w_std: wp.array2d(dtype=sd),
        w_cor: wp.array2d(dtype=sd),
        phi_arr: wp.array(dtype=wp.float32),
        gphi_arr: wp.array(dtype=wp.vec3),
        gmag_arr: wp.array(dtype=wp.float32),
        beta_arr: wp.array(dtype=wp.float32),
        ubar_arr: wp.array(dtype=wp.vec3),
        tbar_arr: wp.array(dtype=wp.vec3),
        psiD_arr: wp.array(dtype=wp.vec3),
        psiN_arr: wp.array(dtype=wp.float32),
        nface_arr: wp.array(dtype=wp.vec3),
        active_arr: wp.array(dtype=wp.int32),
        dN: wp.array2d(dtype=vec3s),
        Ns: wp.array2d(dtype=sd),
        mu: sd,
        kappa: sd,
        phi_floor: sd,
        one_minus_floor: sd,
        phi_thr: sd,
        sym_sign: sd,
        body: vec3s,
        body_scale: sd,
        out: wp.array(dtype=RQPData),
    ):
        # One thread per (element, QP): the volume integrand
        # ``P : grad v`` (neoHookean.py ``stress``) with the phi-baked
        # standard weight, plus, at active band points, the Nitsche integrand
        # ``nitsche_stress`` (production options) with the correction weight,
        # written as the coefficients of grad N_a and N_a.
        i = wp.tid()
        e = i // 8
        q = i - 8 * e
        Jm = elem_jacobian(pos, conn, e)
        detJ = wp.determinant(Jm)
        JiT = wp.transpose(wp.inverse(Jm))
        gu = mat33s()
        for b in range(8):
            gu += wp.outer(u[conn[e, b]], JiT * dN[q, b])
        F = wp.identity(n=3, dtype=sd) + gu
        J = wp.determinant(F)
        FiT = wp.transpose(wp.inverse(F))
        I1 = wp.ddot(F, F)
        iso = mu * wp.pow(J, _m23)
        lnJ = wp.log(J)
        P = iso * F + (kappa * lnJ - iso * I1 * _third) * FiT
        w_vol = w_std[e, q] * detJ
        G = mat33s()  # symmetry-term coefficient of grad v
        h = vec3s()  # coefficient of v
        if is_bnd[e] != 0:
            if active_arr[i] != 0:
                wn = w_cor[e, q] * detJ
                phi = sd(phi_arr[i])
                pw = one_minus_floor * phi + phi_floor
                w_vol += wn * pw
                h = -(wn * body_scale * pw) * body
                gp = to_s3(gphi_arr[i])
                psiD = to_s3(psiD_arr[i])
                if psiD[0] > _half or psiD[1] > _half or psiD[2] > _half:
                    if phi > phi_thr:
                        uq = vec3s()
                        for b in range(8):
                            uq += Ns[q, b] * u[conn[e, b]]
                        g = wp.cw_mul(psiD, uq - to_s3(ubar_arr[i]))
                        # Consistency (P grad phi) . (psi_D v) and penalty
                        # beta |grad phi| (psi_D (u - u_bar)) . (psi_D v).
                        pen = sd(beta_arr[i]) * sd(gmag_arr[i])
                        h += wn * (wp.cw_mul(psiD, P * gp) + pen * wp.cw_mul(psiD, g))
                        # Symmetry (dP[grad v] grad phi) . g = grad v : dP[g (x) grad phi]
                        # (major symmetry of the hyperelastic dP/dF), with dP[H]
                        # the directional derivative of the integrand's P.
                        H = wp.outer(g, gp)
                        tr = wp.ddot(FiT, H)
                        J_m23 = wp.pow(J, _m23)
                        dJ23 = _m23 * J_m23 * tr
                        dI1 = _two * wp.ddot(F, H)
                        dFiT = -(FiT * wp.transpose(H) * FiT)
                        third_I1 = I1 * _third
                        A = F - third_I1 * FiT
                        dA = H - (dI1 * _third) * FiT - third_I1 * dFiT
                        dP = mu * (dJ23 * A + J_m23 * dA) + kappa * (tr * FiT + lnJ * dFiT)
                        G = (wn * sym_sign) * dP
                if psiN_arr[i] > _halff:
                    if phi > phi_thr:
                        # Neumann: -(t_bar . v) max(0, -grad phi . n_face).
                        dphidn = wp.max(_zero, -wp.dot(gp, to_s3(nface_arr[i])))
                        h -= (wn * dphidn) * to_s3(tbar_arr[i])
        d = RQPData()
        d.M = to_c33((w_vol * P + G) * JiT)
        d.h = to_c3(h)
        out[i] = d

    @wp.kernel(enable_backward=False, module="unique")
    def relement_kernel(
        qpd: wp.array(dtype=RQPData),
        dN: wp.array2d(dtype=vec3c),
        Nv: wp.array2d(dtype=cd),
        Eb: wp.array(dtype=vec3c),
    ):
        # One thread per (element, corner): the corner's force summed over
        # the element's 8 points, in the contraction type.
        t = wp.tid()
        e = t // 8
        a = t - 8 * e
        r = vec3c()
        for q in range(8):
            d = qpd[8 * e + q]
            r += d.M * dN[q, a] + Nv[q, a] * d.h
        Eb[t] = r

    @wp.kernel(enable_backward=False, module="unique")
    def rgather_kernel(
        nstart: wp.array(dtype=wp.int32),
        inc: wp.array(dtype=wp.int32),
        Eb: wp.array(dtype=vec3c),
        R: wp.array(dtype=vec3o),
    ):
        # One thread per node: its element corners summed in a fixed order
        # (element index), so R is reproducible bit for bit (no atomics).
        n = wp.tid()
        r = vec3c()
        for k in range(nstart[n], nstart[n + 1]):
            r += Eb[inc[k]]
        R[n] = vec3o(od(r[0]), od(r[1]), od(r[2]))

    _RESIDUAL_KERNELS[key] = (rqp_kernel, relement_kernel, rgather_kernel)
    return _RESIDUAL_KERNELS[key]


_P1_KERNELS = {}

# Upper-triangular corner pairs (a <= b) of a tet, np.triu_indices(4) order.
_P1_PAIRS = np.triu_indices(4)


def _p1_kernels(sd, od):
    """P1 tetrahedron kernels for kinematics dtype *sd* and K / R scalar type *od*.

    On a P1 tet the shape gradients are constant, so grad u, F, P and dP/dF
    are constant per element and the element integral is the element volume
    times the integrand, whatever rule ``_default_quadrature`` names.  One
    thread per element computes the kinematics once and writes its 10 tangent
    blocks (corner pairs a <= b), or its 4 corner forces.  Precision as for
    the hex kernels: the contraction runs in float64 whenever the kinematics
    or K are float64, and each element block is rounded once to K's type.
    The per-block / per-node gathers are the hex ones (they do not depend on
    the element type).
    """
    key = (sd, od)
    if key in _P1_KERNELS:
        return _P1_KERNELS[key]
    cd = wp.float64 if (sd == wp.float64 or od == wp.float64) else wp.float32
    vec3s = wp.types.vector(length=3, dtype=sd)
    mat33s = wp.types.matrix(shape=(3, 3), dtype=sd)
    mat43s = wp.types.matrix(shape=(4, 3), dtype=sd)
    vec3c = wp.types.vector(length=3, dtype=cd)
    mat33c = wp.types.matrix(shape=(3, 3), dtype=cd)
    mat33o = wp.types.matrix(shape=(3, 3), dtype=od)
    _m23 = sd(-2.0 / 3.0)
    _third = sd(1.0 / 3.0)
    _sixth = sd(1.0 / 6.0)
    _one = sd(1.0)
    nh_block = _nh_block_func(cd)

    @wp.func
    def to_c33(m: mat33s):
        return mat33c(
            cd(m[0, 0]), cd(m[0, 1]), cd(m[0, 2]),
            cd(m[1, 0]), cd(m[1, 1]), cd(m[1, 2]),
            cd(m[2, 0]), cd(m[2, 1]), cd(m[2, 2]),
        )

    @wp.func
    def to_c3(v: vec3s):
        return vec3c(cd(v[0]), cd(v[1]), cd(v[2]))

    @wp.func
    def tet_gradients(pos: wp.array(dtype=vec3s), conn: wp.array2d(dtype=int), e: int):
        # Rows: grad N_a = J^-T dN_a with Warp's P1 reference basis
        # N_0 = 1 - x - y - z, N_1 = x, N_2 = y, N_3 = z (Tetmesh.cell_position)
        # and J = [p1 - p0, p2 - p0, p3 - p0] (cell_deformation_gradient).
        p0 = pos[conn[e, 0]]
        e0 = pos[conn[e, 1]] - p0
        e1 = pos[conn[e, 2]] - p0
        e2 = pos[conn[e, 3]] - p0
        Jm = mat33s(e0[0], e1[0], e2[0], e0[1], e1[1], e2[1], e0[2], e1[2], e2[2])
        JiT = wp.transpose(wp.inverse(Jm))
        g1 = JiT * vec3s(_one, sd(0.0), sd(0.0))
        g2 = JiT * vec3s(sd(0.0), _one, sd(0.0))
        g3 = JiT * vec3s(sd(0.0), sd(0.0), _one)
        g0 = JiT * vec3s(-_one, -_one, -_one)
        G = mat43s()
        G[0] = g0
        G[1] = g1
        G[2] = g2
        G[3] = g3
        return G

    @wp.func
    def tet_volume(pos: wp.array(dtype=vec3s), conn: wp.array2d(dtype=int), e: int):
        # fem.measure (|det J|) times the reference volume 1/6.
        p0 = pos[conn[e, 0]]
        e0 = pos[conn[e, 1]] - p0
        e1 = pos[conn[e, 2]] - p0
        e2 = pos[conn[e, 3]] - p0
        Jm = mat33s(e0[0], e1[0], e2[0], e0[1], e1[1], e2[1], e0[2], e1[2], e2[2])
        return wp.abs(wp.determinant(Jm)) * _sixth

    @wp.func
    def deformation(u: wp.array(dtype=vec3s), conn: wp.array2d(dtype=int), e: int, G: mat43s):
        gu = mat33s()
        for b in range(4):
            gu += wp.outer(u[conn[e, b]], G[b])
        return wp.identity(n=3, dtype=sd) + gu

    @wp.kernel(enable_backward=False, module="unique")
    def p1_tangent_kernel(
        conn: wp.array2d(dtype=int),
        pos: wp.array(dtype=vec3s),
        u: wp.array(dtype=vec3s),
        pair_a: wp.array(dtype=wp.int32),
        pair_b: wp.array(dtype=wp.int32),
        mu: sd,
        kappa: cd,
        Eb: wp.array(dtype=mat33o),
    ):
        # One thread per element: the tangent integrand ``ddot(dP[grad du],
        # grad v)`` (neoHookean.py ``tangent``) for its 10 corner pairs a <= b,
        # times the element volume; (b, a) is the transpose (major symmetry of
        # the hyperelastic dP/dF).
        e = wp.tid()
        G = tet_gradients(pos, conn, e)
        F = deformation(u, conn, e, G)
        J = wp.determinant(F)
        FiT = to_c33(wp.transpose(wp.inverse(F)))
        Fc = to_c33(F)
        muJ23 = cd(mu * wp.pow(J, _m23))
        lnJ = cd(wp.log(J))
        I1_3 = cd(wp.ddot(F, F) * _third)
        w = cd(tet_volume(pos, conn, e))
        for p in range(10):
            ga = to_c3(G[pair_a[p]])
            gb = to_c3(G[pair_b[p]])
            blk = w * nh_block(Fc, FiT, muJ23, lnJ, I1_3, kappa, ga, gb)
            Eb[10 * e + p] = mat33o(
                od(blk[0, 0]), od(blk[0, 1]), od(blk[0, 2]),
                od(blk[1, 0]), od(blk[1, 1]), od(blk[1, 2]),
                od(blk[2, 0]), od(blk[2, 1]), od(blk[2, 2]),
            )

    @wp.kernel(enable_backward=False, module="unique")
    def p1_residual_kernel(
        conn: wp.array2d(dtype=int),
        pos: wp.array(dtype=vec3s),
        u: wp.array(dtype=vec3s),
        mu: sd,
        kappa: sd,
        Eb: wp.array(dtype=vec3c),
    ):
        # One thread per element: the stress integrand ``P : grad v``
        # (neoHookean.py ``stress``) times the element volume, per corner.
        e = wp.tid()
        G = tet_gradients(pos, conn, e)
        F = deformation(u, conn, e, G)
        J = wp.determinant(F)
        FiT = wp.transpose(wp.inverse(F))
        I1 = wp.ddot(F, F)
        iso = mu * wp.pow(J, _m23)
        P = iso * F + (kappa * wp.log(J) - iso * I1 * _third) * FiT
        wP = tet_volume(pos, conn, e) * P
        for a in range(4):
            Eb[4 * e + a] = to_c3(wP * G[a])

    gather_kernel = _tangent_kernels(sd, od)[4]
    rgather_kernel = _residual_kernels(sd, od)[2]
    _P1_KERNELS[key] = (p1_tangent_kernel, gather_kernel, p1_residual_kernel, rgather_kernel)
    return _P1_KERNELS[key]


_PROJECTION_KERNELS = {}


def _projection_kernels(od):
    if od in _PROJECTION_KERNELS:
        return _PROJECTION_KERNELS[od]
    m33 = wp.types.matrix(shape=(3, 3), dtype=od)
    _z = od(0.0)

    @wp.kernel(enable_backward=False, module="unique")
    def flag_kernel(pdiag: wp.array(dtype=m33), flag: wp.array(dtype=wp.int32)):
        r = wp.tid()
        p = pdiag[r]
        f = int(0)
        for i in range(3):
            for j in range(3):
                if p[i, j] != _z:
                    f = 1
        flag[r] = f

    @wp.kernel(enable_backward=False, module="unique")
    def project_kernel(
        block_row: wp.array(dtype=int),
        cols: wp.array(dtype=int),
        flag: wp.array(dtype=wp.int32),
        pdiag: wp.array(dtype=m33),
        Kv: wp.array(dtype=m33),
    ):
        b = wp.tid()
        r = block_row[b]
        if r < 0:
            return
        c = cols[b]
        if flag[r] == 0 and flag[c] == 0:
            return
        Ir = wp.identity(n=3, dtype=od) - pdiag[r]
        Ic = wp.identity(n=3, dtype=od) - pdiag[c]
        out = Ir * Kv[b] * Ic
        if r == c:
            out = out + pdiag[r]
        Kv[b] = out

    _PROJECTION_KERNELS[od] = (flag_kernel, project_kernel)
    return _PROJECTION_KERNELS[od]


# ---------------------------------------------------------------------------
# Pattern
# ---------------------------------------------------------------------------


def _block_keys(K):
    """Sorted int64 keys ``row * ncol + col`` of the active blocks of a compact BSR."""
    nnz = K.nnz_sync()
    off = wp.to_torch(K.offsets).to(torch.int64)
    n = K.nrow
    rows = torch.repeat_interleave(
        torch.arange(n, device=off.device, dtype=torch.int64), off[1 : n + 1] - off[:n]
    )
    cols = wp.to_torch(K.columns)[: rows.shape[0]].to(torch.int64)
    return rows * int(K.ncol) + cols, int(rows.shape[0]), nnz


def element_pattern(conn, n_nodes, block_type, device):
    """Standard tangent pattern: every (test, trial) corner pair of every element.

    Built from the connectivity only (any number of corners per element: 8
    for a hex, 4 for a P1 tet), so no block can be pruned.  The values are
    zero.  It equals the pattern ``fem.integrate`` produces over all cells
    when no block is pruned.
    """
    conn_t = wp.to_torch(conn).to(torch.int32)
    m = int(conn_t.shape[1])
    rows = conn_t[:, :, None].expand(-1, m, m).reshape(-1).contiguous()
    cols = conn_t[:, None, :].expand(-1, m, m).reshape(-1).contiguous()
    K = bsr_zeros(n_nodes, n_nodes, block_type, device=device)
    bsr_set_from_triplets(
        K,
        wp.from_torch(rows, dtype=wp.int32),
        wp.from_torch(cols, dtype=wp.int32),
        values=None,
    )
    K.values.zero_()
    del rows, cols
    return K


def _gather_lists(conn, K):
    """Per-mesh gather lists of the values-only tangent on K's pattern.

    Every (element e, test corner a, trial corner b) contributes to exactly one
    block of K, (conn[e,a], conn[e,b]).  Only blocks with row <= column are
    assembled; the others are their transposes.  With m corners per element
    (8 for a hex, 4 for a P1 tet) and P = m (m + 1) / 2 corner pairs a <= b,
    returns int32 tensors:

    * ``owners``: the blocks with row <= column that some element touches;
    * ``mirror``: for each owner, the index of its transposed block;
    * ``cstart`` (nnz + 1) and ``contrib``: for block s, its element blocks
      in ``contrib[cstart[s]:cstart[s+1]]``, by element, each encoded as
      ``2 * (P e + pair) + transposed`` with ``pair`` the index of
      (min(a, b), max(a, b)) in ``np.triu_indices(m)`` order.
    """
    keys, n_active, _ = _block_keys(K)
    conn_t = wp.to_torch(conn).to(torch.int64)
    m = int(conn_t.shape[1])
    npair = m * (m + 1) // 2
    ncol = int(K.ncol)
    rows = conn_t[:, :, None].expand(-1, m, m).reshape(-1)
    cols = conn_t[:, None, :].expand(-1, m, m).reshape(-1)
    upper = rows <= cols
    lin = torch.nonzero(upper).squeeze(1)  # m^2 e + m a + b, ascending
    q = rows[lin] * ncol + cols[lin]
    del rows, cols, upper
    # Element block buffer index: P e + pair(min(a,b), max(a,b)), times 2,
    # plus 1 when a > b (the stored block is the transpose).
    pidx = torch.full((m, m), -1, dtype=torch.int64, device=lin.device)
    iu = torch.triu_indices(m, m, device=lin.device)
    pidx[iu[0], iu[1]] = torch.arange(npair, device=lin.device)
    pidx = torch.maximum(pidx, pidx.T)
    e = lin // (m * m)
    ab = lin - (m * m) * e
    a_, b_ = ab // m, ab - m * (ab // m)
    cid = 2 * (npair * e + pidx[a_, b_]) + (a_ > b_).to(torch.int64)
    del e, ab, a_, b_, lin
    idx = torch.searchsorted(keys, q)
    idx.clamp_(max=max(n_active - 1, 0))
    if n_active == 0 or not bool((keys[idx] == q).all().item()):
        raise PatternError("an element block is missing from the tangent pattern")
    order = torch.argsort(idx, stable=True)
    contrib = cid[order].to(torch.int32).contiguous()
    counts = torch.bincount(idx, minlength=n_active)
    cstart = torch.zeros(n_active + 1, dtype=torch.int64, device=idx.device)
    cstart[1:] = torch.cumsum(counts, 0)
    owners = torch.nonzero(counts).squeeze(1)
    okeys = keys[owners]
    mkeys = (okeys % ncol) * ncol + okeys // ncol
    mirror = torch.searchsorted(keys, mkeys)
    mirror.clamp_(max=n_active - 1)
    if not bool((keys[mirror] == mkeys).all().item()):
        raise PatternError("the tangent pattern is not structurally symmetric")
    out = (
        owners.to(torch.int32).contiguous(),
        mirror.to(torch.int32).contiguous(),
        cstart.to(torch.int32).contiguous(),
        contrib,
    )
    del keys, q, idx, order, counts, okeys, mkeys, cid
    return out


def _check_affine_cells(geo, conn):
    """Raise unless every cell is a parallelepiped (constant Jacobian)."""
    pos = wp.to_torch(geo.positions).to(torch.float64)
    c = wp.to_torch(conn).long()
    p = pos[c]  # (E, 8, 3)
    p0 = p[:, 0]
    e0 = p[:, 1] - p0
    e1 = p[:, 3] - p0
    e2 = p[:, 4] - p0
    corners = torch.as_tensor(_CORNERS, dtype=torch.float64, device=p.device)
    pred = (
        p0[:, None, :]
        + corners[None, :, 0:1] * e0[:, None, :]
        + corners[None, :, 1:2] * e1[:, None, :]
        + corners[None, :, 2:3] * e2[:, None, :]
    )
    h = torch.linalg.norm(torch.stack([e0, e1, e2], 1), dim=2).max(dim=1).values
    dev = (pred - p).abs().amax(dim=(1, 2))
    tol = 1e-5 if geo.positions.dtype == wp.vec3 else 1e-10
    if bool((dev > tol * h.clamp(min=1e-30)).any().item()):
        raise PatternError("non-affine cells (the kernel assumes a constant Jacobian)")


def cell_connectivity(geo):
    """The element-to-node array of a Hexmesh (8 corners) or Tetmesh (4 vertices).

    For the degree-1 spaces the values-only paths support, node a of element
    e is this array's entry (e, a).
    """
    if isinstance(geo, fem.Hexmesh):
        return geo.hex_vertex_indices
    if isinstance(geo, fem.Tetmesh):
        return geo.tet_vertex_indices
    raise PatternError(f"no cell connectivity for {type(geo).__name__}")


def _target_matrix(mc):
    if mc["has_cond"] and mc["extended_differs"] and mc["K_extended"] is not None:
        return mc["K_extended"]
    return mc["K"]


class TangentPattern:
    """Per-mesh state of the values-only tangent.

    Holds the element connectivity, the matrix the solver uses (``target``:
    ``K_extended`` when the hanging-node fill-in differs, else the standard
    K) and the slot map into it.  Built once per mesh by
    :meth:`from_mesh_cache` and stored in ``_mesh_cache["tangent_pattern"]``;
    ``_init_solver_cache`` resets it together with K, K_extended and the
    scatter mapping, and a remesh replaces the whole mesh cache.
    """

    def __init__(self, geo, conn, target, lists, setup_s):
        self.geo = geo
        self.conn = conn
        self.n_elem = int(conn.shape[0])
        self.target = target
        self._lists_t = lists  # keeps the torch storage alive
        self.owners, self.mirror, self.cstart, self.contrib = (
            wp.from_torch(t, dtype=wp.int32) for t in lists
        )
        self.n_owners = int(lists[0].shape[0])
        self.setup_s = setup_s

    @classmethod
    def from_mesh_cache(cls, field):
        """Build the pattern for *field*'s current mesh and store it in its mesh cache.

        When the cache has no K yet (first Newton iteration on a mesh), the
        standard pattern is built from the connectivity and extended for the
        hanging-node condensation here, so that no ``fem.integrate`` call is
        needed.  Otherwise the existing K / K_extended are reused.
        """
        mc = field._mesh_cache
        t0 = time.perf_counter()
        geo = field.geo
        conn = cell_connectivity(geo)
        if isinstance(geo, fem.Hexmesh):
            _check_affine_cells(geo, conn)
        if mc["K"] is None:
            od = field._tangent_accumulate_dtype()
            block_type = wp.mat33d if od == wp.float64 else wp.mat33
            K = element_pattern(conn, field.space.node_count(), block_type, field.device)
            mc["K"] = K
            if mc["has_cond"]:
                from .condensation import extend_bsr_pattern

                (
                    mc["K_extended"],
                    mc["scatter_mapping"],
                    mc["actual_nnz_std"],
                ) = extend_bsr_pattern(K, field._constraint_groups, block_type, field.device)
                mc["extended_differs"] = mc["scatter_mapping"] is not None
        elif mc["has_cond"] and mc["K_extended"] is None:
            raise PatternError("K exists without its extended pattern")
        target = _target_matrix(mc)
        lists = _gather_lists(conn, target)
        pat = cls(geo, conn, target, lists, time.perf_counter() - t0)
        mc["tangent_pattern"] = pat
        return pat

    def matches(self, field):
        mc = field._mesh_cache
        return self.geo is field.geo and self.target is _target_matrix(mc)

    @staticmethod
    def invalidate(mesh_cache):
        """Drop the per-mesh values-only state from *mesh_cache*."""
        mesh_cache["tangent_pattern"] = None
        mesh_cache["values_only_tangent"] = None


# ---------------------------------------------------------------------------
# Support check
# ---------------------------------------------------------------------------


def unsupported_reason(field):
    """``None`` when the values-only tangent reproduces *field*'s tangent, else why not.

    Two configurations are supported: the Nitsche hex field (below) and the
    plain neo-Hookean field on P1 tetrahedra (:func:`p1_unsupported_reason`).
    """
    from .abstract_field import AbstractField
    from .neoHookean import NeoHookean
    from .nitsche_field import NitscheNeoHookean

    if not isinstance(field, NitscheNeoHookean):
        return p1_unsupported_reason(field)
    cls = type(field)
    for name, owner in (
        ("_make_tangent_integrand", NeoHookean),
        ("_make_nitsche_tangent", NitscheNeoHookean),
        ("_add_to_tangent", NitscheNeoHookean),
        ("_default_quadrature", NitscheNeoHookean),
        ("_tangent_accumulate_dtype", NitscheNeoHookean),
        ("_post_tangent_assembly", NitscheNeoHookean),
        ("_extra_integrate_values", AbstractField),
        ("_extra_integrate_kwargs", AbstractField),
    ):
        if getattr(cls, name) is not getattr(owner, name):
            return f"{cls.__name__} overrides {name}"
    return _configuration_reason(field)


def _configuration_reason(field):
    """The Nitsche options and quadrature both values-only paths support."""
    if field.dim != 3 or int(field.params.get("elem_order", 1)) != 1:
        return "only 3-D trilinear elements"
    if not isinstance(field.geo, fem.Hexmesh):
        return "geometry is not a Hexmesh"
    if field._has_spatial_material:
        return "spatial material"
    mode = field.params.get("_symmetry_sign_mode", "default")
    if {"default": 1.0, "sym_neg": -1.0, "no_sym": 0.0}.get(mode, 1.0) != 1.0:
        return f"symmetry mode {mode}"
    if bool(field.params.get("sharp_volumetric", False)):
        return "sharp_volumetric"
    if getattr(field, "_nitsche_chunks", None) or getattr(field, "_boundary_only_qps", False):
        return "sub-cell quadrature chunks"
    n_elem = int(field.geo.cell_count())
    if getattr(field, "_qp_per_cell", 8) != 8 or getattr(field, "_n_qp_elements", n_elem) != n_elem:
        return "sub-cell quadrature"
    if getattr(field, "_standard_quadrature", None) is None or not hasattr(
        field, "_correction_quadrature"
    ):
        return "Nitsche quadrature not built"
    return None


# The plain neo-Hookean integrands the P1 paths reproduce (by qualified name, so
# a subclass that installs other ones, e.g. TopoOpt's SIMP integrands, falls
# back to fem.integrate).
_P1_INTEGRANDS = (
    ("_stress_integrand", "NeoHookean._make_stress_integrand.<locals>.stress"),
    ("_tangent_integrand", "NeoHookean._make_tangent_integrand.<locals>.tangent"),
)


def p1_unsupported_reason(field):
    """``None`` when the P1 tet paths reproduce *field*'s tangent and residual, else why not.

    Supported: a ``NeoHookean`` (not Nitsche) on a degree-1 ``fem.Tetmesh``
    in 3-D with a uniform material, whose integrands, residual and tangent
    hooks are the base class's.  ``_default_quadrature`` may be overridden
    (the body-fitted ``TetNeoHookean`` pins order 2) as long as it returns
    ``None`` or a ``RegularQuadrature``: on a P1 tet grad u, F, P and dP/dF
    are constant per element, so every rule that integrates constants gives
    the element volume times the integrand.  ``_tangent_accumulate_dtype``
    only sets K's scalar type and may be overridden as well.  The external
    loads (the cached Neumann and body-force vectors) are added by
    ``_evaluate_residual`` after either path.
    """
    from .abstract_field import AbstractField
    from .neoHookean import NeoHookean
    from .nitsche_field import NitscheNeoHookean

    cls = type(field)
    if not isinstance(field, NeoHookean) or isinstance(field, NitscheNeoHookean):
        return f"material {cls.__name__}"
    geo = getattr(field, "geo", None)
    if not isinstance(geo, fem.Tetmesh):
        return f"{cls.__name__} on {type(geo).__name__}: only P1 tetrahedra and Nitsche hexahedra"
    if field.dim != 3 or int(field.params.get("elem_order", 1)) != 1:
        return f"{cls.__name__}: only 3-D P1 tetrahedra (elem_order {field.params.get('elem_order', 1)})"
    if field.space.node_count() != geo.vertex_count():
        return f"{cls.__name__}: the space's nodes are not the mesh vertices"
    if field._has_spatial_material:
        return "spatial material"
    for name, owner in (
        ("_make_stress_integrand", NeoHookean),
        ("_make_tangent_integrand", NeoHookean),
        ("_evaluate_residual", AbstractField),
        ("_add_to_residual", AbstractField),
        ("_add_to_tangent", AbstractField),
        ("_post_tangent_assembly", AbstractField),
        ("_extra_integrate_values", AbstractField),
        ("_extra_integrate_kwargs", AbstractField),
    ):
        if getattr(cls, name) is not getattr(owner, name):
            return f"{cls.__name__} overrides {name}"
    for attr, qualname in _P1_INTEGRANDS:
        integrand = getattr(field, attr, None)
        func = getattr(integrand, "func", None)
        if getattr(func, "__qualname__", None) != qualname:
            return f"{attr} is {getattr(integrand, 'name', integrand)}"
    quadrature = field._default_quadrature()
    if quadrature is not None and not isinstance(quadrature, fem.RegularQuadrature):
        return f"quadrature {type(quadrature).__name__}"
    return None


def _is_p1(field):
    from .nitsche_field import NitscheNeoHookean

    return not isinstance(field, NitscheNeoHookean)


def _log_once(field, msg):
    seen = field.__dict__.setdefault("_values_only_logged", set())
    if msg not in seen:
        seen.add(msg)
        field.log(msg)


# ---------------------------------------------------------------------------
# Quadrature tables shared by the values-only tangent and residual
# ---------------------------------------------------------------------------


class _QuadratureTables:
    """Reference tables of the field's own quadrature points.

    Subclasses set ``n_elem``, ``sd`` (kinematics dtype) and ``cd``
    (contraction dtype).  Per-QP inputs (quadrature weights, phi, grad phi,
    beta, psi_D, active flags, the boundary-element mask) are read from the
    field on every call, so a rebuild of the Nitsche state on the same mesh
    (``_rebuild_nitsche_state``) is picked up; only what is derived from them
    (reference tables, the int32 mask) is cached, keyed on the identity of
    the quadrature objects and the mask.
    """

    _qp_key = None

    def _quadrature_state(self, field):
        sq = field._standard_quadrature
        cq = field._correction_quadrature
        mask = field._boundary_elem_mask
        key = (id(sq), id(cq), id(mask))
        if key == self._qp_key:
            return
        n_elem = self.n_elem
        sp_wp, sw_wp = sq._points, sq._weights
        cp_wp, cw_wp = field._correction_points_wp, field._correction_weights_wp
        for arr in (sp_wp, sw_wp, cp_wp, cw_wp):
            if arr.shape[0] != n_elem or arr.shape[1] != 8:
                raise PatternError("quadrature arrays are not (elements, 8)")
        sp = wp.to_torch(sp_wp).to(torch.float64)
        cp = wp.to_torch(cp_wp).to(torch.float64)
        if not (
            torch.equal(sp, sp[:1].expand_as(sp))
            and torch.equal(cp, cp[:1].expand_as(cp))
            and torch.equal(sp[0], cp[0])
        ):
            raise PatternError("quadrature points differ between elements or quadratures")
        dev = sp.device
        N, dN = reference_tables(sp[0].cpu().numpy())
        tdc = torch.float64 if self.cd == wp.float64 else torch.float32
        tds = torch.float64 if self.sd == wp.float64 else torch.float32
        vec3c = wp.types.vector(length=3, dtype=self.cd)
        vec3s = wp.types.vector(length=3, dtype=self.sd)
        self._Nv_t = torch.tensor(N, dtype=tdc, device=dev).contiguous()
        self._dN_t = torch.tensor(dN, dtype=tdc, device=dev).contiguous()
        self._dNs_t = torch.tensor(dN, dtype=tds, device=dev).contiguous()
        self._Ns_t = torch.tensor(N, dtype=tds, device=dev).contiguous()
        self.Ns = wp.from_torch(self._Ns_t, dtype=self.sd)
        self.Nv = wp.from_torch(self._Nv_t, dtype=self.cd)
        self.dN = wp.from_torch(self._dN_t, dtype=vec3c)
        self.dN_s = wp.from_torch(self._dNs_t, dtype=vec3s)
        self._is_bnd_t = mask.to(torch.int32).contiguous()
        self.is_bnd = wp.from_torch(self._is_bnd_t, dtype=wp.int32)
        # Keep the keyed objects alive so their ids stay unique.
        self._qp_refs = (sq, cq, mask)
        self._qp_key = key


# ---------------------------------------------------------------------------
# Values-only tangent
# ---------------------------------------------------------------------------


class ValuesOnlyTangent(_QuadratureTables):
    """Per-iteration values-only assembly into ``pattern.target``.

    Per-QP inputs are read from the field on every call
    (see :class:`_QuadratureTables`).
    """

    def __init__(self, field, pattern):
        self.pattern = pattern
        self.n_elem = pattern.n_elem
        self.sd = field._integrand_scalar_dtype
        self.od = pattern.target.scalar_type
        (
            self.QPData,
            self.qp_kernel,
            self.hessian_kernel,
            self.element_kernel,
            self.gather_kernel,
        ) = _tangent_kernels(self.sd, self.od)
        self.cd = wp.float64 if wp.float64 in (self.sd, self.od) else wp.float32
        iu = np.triu_indices(8)
        self._pair_a = wp.array(iu[0].astype(np.int32), dtype=wp.int32, device=field.device)
        self._pair_b = wp.array(iu[1].astype(np.int32), dtype=wp.int32, device=field.device)
        # Element blocks (36 per element, K's scalar type), summed per K block
        # in a fixed order by the gather kernel.
        self.Eb = wp.empty(pattern.n_elem * 36, dtype=pattern.target.values.dtype, device=field.device)
        self.qpbuf = wp.empty(pattern.n_elem * 8, dtype=self.QPData, device=field.device)
        # skip_d2P=False state: flags of the Dirichlet-active points, their
        # index into the compact Hessian buffer (-1 elsewhere), the buffer.
        self.dmask = wp.zeros(pattern.n_elem * 8, dtype=wp.int32, device=field.device)
        self.hidx = wp.full(pattern.n_elem * 8, -1, dtype=wp.int32, device=field.device)
        self.Hb = wp.zeros((1, 81), dtype=self.cd, device=field.device)
        self._qp_key = None

    def _hessian(self, field):
        """Fill hidx / Hb for the Dirichlet-active points (skip_d2P=False)."""
        dm = wp.to_torch(self.dmask)
        idx = torch.nonzero(dm).squeeze(1).to(torch.int32)
        n_d = int(idx.shape[0])
        hidx = wp.to_torch(self.hidx)
        hidx.fill_(-1)
        if n_d == 0:
            return
        hidx[idx.long()] = torch.arange(n_d, dtype=torch.int32, device=hidx.device)
        if self.Hb.shape[0] < n_d:
            self.Hb = wp.empty((n_d, 81), dtype=self.cd, device=field.device)
        self._qidx_t = idx.contiguous()
        wp.launch(
            self.hessian_kernel,
            dim=n_d,
            inputs=[
                wp.from_torch(self._qidx_t, dtype=wp.int32),
                self.pattern.conn,
                field.u.dof_values,
                field._u_bar_qp,
                self.Ns,
                self.qpbuf,
                self.cd(field.kappa),
                self.Hb,
            ],
            device=field.device,
        )

    def assemble(self, field, skip_d2P=None):
        """Zero ``pattern.target`` and write this iteration's tangent into it.

        *skip_d2P* selects the Nitsche d2P term per call.  ``None`` takes
        the flag step() chose for this iteration (``field._tangent_skip_d2P``,
        C9's hybrid rule), as ``NitscheNeoHookean._add_to_tangent`` does.
        With ``False`` the tangent is the exact Hessian of the Nitsche energy.
        """
        if skip_d2P is None:
            skip_d2P = getattr(field, "_tangent_skip_d2P", False)
        skip = 1 if skip_d2P else 0
        self._quadrature_state(field)
        sd, od = self.sd, self.od
        pat = self.pattern
        K = pat.target
        pf = float(field._phi_floor)
        thr = float(field.params.get("nitsche_phi_threshold", pf))
        K.values.zero_()
        wp.launch(
            self.qp_kernel,
            dim=pat.n_elem * 8,
            inputs=[
                pat.conn,
                field.geo.positions,
                field.u.dof_values,
                self.is_bnd,
                field._standard_quadrature._weights,
                field._correction_weights_wp,
                field._phi_qp,
                field._grad_phi_qp,
                field._grad_phi_mag_qp,
                field._beta_qp,
                field._psi_D_qp,
                field._qp_active_wp,
                self.dN_s,
                sd(field.mu),
                sd(pf),
                sd(1.0 - pf),
                sd(thr),
                skip,
                self.qpbuf,
                self.dmask,
            ],
            device=field.device,
        )
        if not skip:
            self._hessian(field)
        wp.launch(
            self.element_kernel,
            dim=pat.n_elem * 36,
            inputs=[
                pat.conn,
                field.geo.positions,
                self.qpbuf,
                self.dN,
                self.Nv,
                self._pair_a,
                self._pair_b,
                self.cd(field.kappa),
                self.cd(1.0),
                skip,
                self.hidx,
                self.Hb,
                self.Eb,
            ],
            device=field.device,
        )
        wp.launch(
            self.gather_kernel,
            dim=pat.n_owners,
            inputs=[pat.owners, pat.mirror, pat.cstart, pat.contrib, self.Eb, K.values],
            device=field.device,
        )
        return K


def values_only_tangent(field):
    """Return the values-only assembler for *field*'s current mesh, or ``None``.

    ``None`` means: use ``fem.integrate`` (one log line per field and reason).
    The pattern is built on the first call on a mesh and kept in
    ``field._mesh_cache``.
    """
    mc = field._mesh_cache
    reason = unsupported_reason(field)
    if reason is None:
        reason = mc.get("tangent_pattern_error")
    if reason is not None:
        _log_once(field, f"Values-only tangent not used ({reason}); assembling with fem.integrate")
        return None
    try:
        pat = mc.get("tangent_pattern")
        if pat is None or not pat.matches(field):
            pat = TangentPattern.from_mesh_cache(field)
            mc["values_only_tangent"] = None
        vot = mc.get("values_only_tangent")
        cls = P1ValuesOnlyTangent if _is_p1(field) else ValuesOnlyTangent
        if vot is None or vot.pattern is not pat or type(vot) is not cls:
            vot = cls(field, pat)
            mc["values_only_tangent"] = vot
        vot._quadrature_state(field)
    except PatternError as exc:
        mc["tangent_pattern_error"] = str(exc)
        TangentPattern.invalidate(mc)
        _log_once(field, f"Values-only tangent not used ({exc}); assembling with fem.integrate")
        return None
    return vot


# ---------------------------------------------------------------------------
# Values-only residual
# ---------------------------------------------------------------------------

# The integrands the values-only residual reproduces (by qualified name, so a
# subclass that installs another one, e.g. ShapeOpt's hidden-phi residual,
# falls back to fem.integrate).
_STRESS_INTEGRAND = "NeoHookean._make_stress_integrand.<locals>.stress"
_NITSCHE_STRESS_INTEGRAND = "NitscheNeoHookean._make_nitsche_stress.<locals>.nitsche_stress"


def unsupported_residual_reason(field):
    """``None`` when the values-only residual reproduces *field*'s residual, else why not.

    The residual is ``_evaluate_residual``: the volume ``fem.integrate`` of
    ``_stress_integrand`` with the phi-baked standard quadrature, the cached
    Neumann and body loads, and ``_add_to_residual`` (the Nitsche integrand
    over the band).  Nodal terms added through ``_add_nodal_residual`` (e.g.
    a lumped-mass inertia) are added after either path and do not matter.
    """
    from .abstract_field import AbstractField
    from .neoHookean import NeoHookean
    from .nitsche_field import NitscheNeoHookean

    if not isinstance(field, NitscheNeoHookean):
        return p1_unsupported_reason(field)
    cls = type(field)
    for name, owner in (
        ("_evaluate_residual", AbstractField),
        ("_make_stress_integrand", NeoHookean),
        ("_make_nitsche_stress", NitscheNeoHookean),
        ("_add_to_residual", NitscheNeoHookean),
        ("_nitsche_values", NitscheNeoHookean),
        ("_default_quadrature", NitscheNeoHookean),
        ("_extra_integrate_values", AbstractField),
        ("_extra_integrate_kwargs", AbstractField),
    ):
        if getattr(cls, name) is not getattr(owner, name):
            return f"{cls.__name__} overrides {name}"
    for attr, qualname in (
        ("_stress_integrand", _STRESS_INTEGRAND),
        ("_boundary_stress_integrand", _NITSCHE_STRESS_INTEGRAND),
    ):
        integrand = getattr(field, attr, None)
        func = getattr(integrand, "func", None)
        if getattr(func, "__qualname__", None) != qualname:
            return f"{attr} is {getattr(integrand, 'name', integrand)}"
    if getattr(field, "_nitsche_stress_B", None) is None:
        return "Nitsche body load unknown"
    return _configuration_reason(field)


def _node_incidence(conn, n_nodes):
    """Per node, its (element, corner) incidences sorted by element.

    Returns int32 tensors ``nstart`` (n_nodes + 1) and ``inc``: node n's
    incidences are ``inc[nstart[n]:nstart[n+1]]``, each ``m e + corner`` for
    m corners per element, ascending (so by element index).
    """
    flat = wp.to_torch(conn).to(torch.int64).reshape(-1)
    if flat.numel() and (int(flat.min()) < 0 or int(flat.max()) >= n_nodes):
        raise PatternError("connectivity refers to nodes outside the space")
    order = torch.argsort(flat, stable=True)  # by node, then m e + corner
    counts = torch.bincount(flat, minlength=n_nodes)
    nstart = torch.zeros(n_nodes + 1, dtype=torch.int64, device=flat.device)
    nstart[1:] = torch.cumsum(counts, 0)
    return nstart.to(torch.int32).contiguous(), order.to(torch.int32).contiguous()


class ValuesOnlyResidual(_QuadratureTables):
    """Values-only internal residual for one mesh (``_mesh_cache["values_only_residual"]``).

    Per mesh it holds the connectivity and, for every node, the list of its
    (element, corner) incidences sorted by element (``nstart`` / ``inc``,
    ``inc`` = 8 e + corner).  Each evaluation then runs three kernels:

        qp kernel      one thread per (element, QP): F, P and the weights
                       once per point; at active band points also the Nitsche
                       consistency, symmetry, penalty, Neumann and body terms.
                       It stores the coefficients M (of the reference shape
                       gradient) and h (of the shape value);
        element kernel one thread per (element, corner): M dN_a + N_a h
                       summed over the element's 8 points;
        gather kernel  one thread per node: its corners summed in element
                       order, rounded once to R's type.

    No atomics, so R is reproducible bit for bit.  The volume and Nitsche
    terms are summed per point instead of in two ``fem.integrate`` passes,
    and the symmetry term is contracted once per point as
    ``grad v : dP[g (x) grad phi]`` (the major symmetry of dP/dF) instead of
    once per test derivative, so R agrees with ``fem.integrate`` to
    round-off, not bit for bit.
    """

    def __init__(self, field):
        geo = field.geo
        conn = geo.hex_vertex_indices
        _check_affine_cells(geo, conn)
        t0 = time.perf_counter()
        self.geo = geo
        self.conn = conn
        self.n_elem = int(conn.shape[0])
        self.n_nodes = int(field.space.node_count())
        self.sd = field._integrand_scalar_dtype
        self.od = wp.float64 if field.use_mixed_precision else wp.float32
        self.cd = wp.float64 if wp.float64 in (self.sd, self.od) else wp.float32
        self.rqp_kernel, self.relement_kernel, self.rgather_kernel = _residual_kernels(
            self.sd, self.od
        )
        self.vec3o = wp.types.vector(length=3, dtype=self.od)
        self._nstart_t, self._inc_t = _node_incidence(conn, self.n_nodes)
        self.inc = wp.from_torch(self._inc_t, dtype=wp.int32)
        self.nstart = wp.from_torch(self._nstart_t, dtype=wp.int32)
        RQPData = _rqp_struct(self.cd)
        vec3c = wp.types.vector(length=3, dtype=self.cd)
        self.qpbuf = wp.empty(self.n_elem * 8, dtype=RQPData, device=field.device)
        self.Eb = wp.empty(self.n_elem * 8, dtype=vec3c, device=field.device)
        self.setup_s = time.perf_counter() - t0

    def matches(self, field):
        return (
            self.geo is field.geo
            and self.conn is field.geo.hex_vertex_indices
            and self.n_nodes == field.space.node_count()
            and self.sd == field._integrand_scalar_dtype
        )

    def assemble(self, field):
        """A new array holding the internal residual (volume + Nitsche) at ``field.u``.

        It is what ``fem.integrate(_stress_integrand)`` followed by
        ``_add_to_residual`` gives, before the cached Neumann and body loads.
        """
        self._quadrature_state(field)
        sd = self.sd
        dev = field.device
        pf = float(field._phi_floor)
        thr = float(field.params.get("nitsche_phi_threshold", pf))
        B = tuple(float(b) for b in field._nitsche_stress_B) + (0.0, 0.0, 0.0)
        vec3s = wp.types.vector(length=3, dtype=sd)
        wp.launch(
            self.rqp_kernel,
            dim=self.n_elem * 8,
            inputs=[
                self.conn,
                field.geo.positions,
                field.u.dof_values,
                self.is_bnd,
                field._standard_quadrature._weights,
                field._correction_weights_wp,
                field._phi_qp,
                field._grad_phi_qp,
                field._grad_phi_mag_qp,
                field._beta_qp,
                field._u_bar_qp,
                field._t_bar_qp,
                field._psi_D_qp,
                field._psi_N_qp,
                field._n_face_qp,
                field._qp_active_wp,
                self.dN_s,
                self.Ns,
                sd(field.mu),
                sd(field.kappa),
                sd(pf),
                sd(1.0 - pf),
                sd(thr),
                sd(1.0),
                vec3s(B[0], B[1], B[2]),
                sd(field.current_load_scale),
                self.qpbuf,
            ],
            device=dev,
        )
        wp.launch(
            self.relement_kernel,
            dim=self.n_elem * 8,
            inputs=[self.qpbuf, self.dN, self.Nv, self.Eb],
            device=dev,
        )
        R = wp.empty(self.n_nodes, dtype=self.vec3o, device=dev)
        wp.launch(
            self.rgather_kernel,
            dim=self.n_nodes,
            inputs=[self.nstart, self.inc, self.Eb, R],
            device=dev,
        )
        return R


class P1ValuesOnlyTangent:
    """Values-only tangent of a plain neo-Hookean field on P1 tetrahedra.

    Per iteration: ``K.values <- 0``, one thread per element writes its 10
    corner-pair blocks (``_p1_kernels``), and the hex gather kernel sums them
    per block of ``pattern.target`` in a fixed order (element index) and
    mirrors the transpose.  No atomics, so K is reproducible bit for bit and
    exactly symmetric.
    """

    def __init__(self, field, pattern):
        self.pattern = pattern
        self.sd = field._integrand_scalar_dtype
        self.od = pattern.target.scalar_type
        self.cd = wp.float64 if wp.float64 in (self.sd, self.od) else wp.float32
        self.tangent_kernel, self.gather_kernel, _, _ = _p1_kernels(self.sd, self.od)
        dev = field.device
        self._pair_a = wp.array(_P1_PAIRS[0].astype(np.int32), dtype=wp.int32, device=dev)
        self._pair_b = wp.array(_P1_PAIRS[1].astype(np.int32), dtype=wp.int32, device=dev)
        self.Eb = wp.empty(pattern.n_elem * 10, dtype=pattern.target.values.dtype, device=dev)

    def _quadrature_state(self, field):
        """Nothing per quadrature: the P1 integrand is constant per element."""

    def assemble(self, field, skip_d2P=None):
        """Zero ``pattern.target`` and write this iteration's tangent into it.

        *skip_d2P* is accepted for the call signature of the Nitsche
        assembler; there is no d2P term here.
        """
        pat = self.pattern
        K = pat.target
        dev = field.device
        K.values.zero_()
        wp.launch(
            self.tangent_kernel,
            dim=pat.n_elem,
            inputs=[
                pat.conn,
                field.geo.positions,
                field.u.dof_values,
                self._pair_a,
                self._pair_b,
                self.sd(field.mu),
                self.cd(field.kappa),
                self.Eb,
            ],
            device=dev,
        )
        wp.launch(
            self.gather_kernel,
            dim=pat.n_owners,
            inputs=[pat.owners, pat.mirror, pat.cstart, pat.contrib, self.Eb, K.values],
            device=dev,
        )
        return K


class P1ValuesOnlyResidual:
    """Values-only internal residual of a plain neo-Hookean field on P1 tetrahedra.

    One thread per element writes ``vol P grad N_a`` for its 4 corners; the
    hex per-node gather sums them in element order and rounds once to R's
    type.  No atomics, so R is reproducible bit for bit.  It agrees with
    ``fem.integrate`` to round-off (the volume is |det J| / 6 instead of the
    sum of the rule's weights times |det J|).
    """

    def __init__(self, field):
        geo = field.geo
        t0 = time.perf_counter()
        self.geo = geo
        self.conn = cell_connectivity(geo)
        self.n_elem = int(self.conn.shape[0])
        self.n_nodes = int(field.space.node_count())
        self.sd = field._integrand_scalar_dtype
        self.od = wp.float64 if field.use_mixed_precision else wp.float32
        self.cd = wp.float64 if wp.float64 in (self.sd, self.od) else wp.float32
        _, _, self.residual_kernel, self.rgather_kernel = _p1_kernels(self.sd, self.od)
        self.vec3o = wp.types.vector(length=3, dtype=self.od)
        self._nstart_t, self._inc_t = _node_incidence(self.conn, self.n_nodes)
        self.inc = wp.from_torch(self._inc_t, dtype=wp.int32)
        self.nstart = wp.from_torch(self._nstart_t, dtype=wp.int32)
        vec3c = wp.types.vector(length=3, dtype=self.cd)
        self.Eb = wp.empty(self.n_elem * 4, dtype=vec3c, device=field.device)
        self.setup_s = time.perf_counter() - t0

    def matches(self, field):
        return (
            self.geo is field.geo
            and self.conn is field.geo.tet_vertex_indices
            and self.n_nodes == field.space.node_count()
            and self.sd == field._integrand_scalar_dtype
        )

    def _quadrature_state(self, field):
        """Nothing per quadrature: the P1 integrand is constant per element."""

    def assemble(self, field):
        """A new array holding the internal residual at ``field.u``, before the
        cached Neumann and body loads (what ``fem.integrate(_stress_integrand)``
        gives)."""
        dev = field.device
        sd = self.sd
        wp.launch(
            self.residual_kernel,
            dim=self.n_elem,
            inputs=[
                self.conn,
                field.geo.positions,
                field.u.dof_values,
                sd(field.mu),
                sd(field.kappa),
                self.Eb,
            ],
            device=dev,
        )
        R = wp.empty(self.n_nodes, dtype=self.vec3o, device=dev)
        wp.launch(
            self.rgather_kernel,
            dim=self.n_nodes,
            inputs=[self.nstart, self.inc, self.Eb, R],
            device=dev,
        )
        return R


def values_only_residual(field):
    """Return the values-only residual for *field*'s current mesh, or ``None``.

    ``None`` means: use ``fem.integrate`` (one log line per field and reason).
    The per-mesh state is built on the first call on a mesh and kept in
    ``field._mesh_cache``; a remesh replaces the cache and ``matches`` catches
    a new geometry on a kept one.
    """
    mc = field._mesh_cache
    reason = unsupported_residual_reason(field)
    if reason is None:
        reason = mc.get("residual_state_error")
    if reason is not None:
        _log_once(field, f"Values-only residual not used ({reason}); assembling with fem.integrate")
        return None
    try:
        vor = mc.get("values_only_residual")
        cls = P1ValuesOnlyResidual if _is_p1(field) else ValuesOnlyResidual
        if vor is None or type(vor) is not cls or not vor.matches(field):
            mc["values_only_residual"] = None
            vor = cls(field)
            mc["values_only_residual"] = vor
        vor._quadrature_state(field)
    except PatternError as exc:
        mc["residual_state_error"] = str(exc)
        mc["values_only_residual"] = None
        _log_once(field, f"Values-only residual not used ({exc}); assembling with fem.integrate")
        return None
    return vor


# ---------------------------------------------------------------------------
# Values-only Dirichlet projection
# ---------------------------------------------------------------------------


def _projection_check(K, P):
    """``None`` if the per-block formula equals ``fem.project_system_matrix(K, P)``."""
    if K.nrow != P.nrow or K.ncol != P.ncol or K.nrow != K.ncol:
        return "shape mismatch"
    if K.block_shape != (3, 3) or P.block_shape != (3, 3):
        return "block shape is not 3x3"
    if K.scalar_type != P.scalar_type:
        return "scalar type mismatch"
    if K.row_counts is not None or P.row_counts is not None:
        return "padded BSR"
    # P must be block diagonal.
    p_nnz = P.nnz_sync()
    if p_nnz > 0:
        prow = wp.to_torch(P.uncompress_rows())[:p_nnz].to(torch.int64)
        pcol = wp.to_torch(P.columns)[:p_nnz].to(torch.int64)
        if not bool((prow == pcol).all().item()):
            return "projector is not block diagonal"
    # Every constrained row needs a diagonal block in K (the projection adds P_r there).
    nnz = K.nnz_sync()
    rows = wp.to_torch(K.uncompress_rows())[:nnz].to(torch.int64)
    cols = wp.to_torch(K.columns)[:nnz].to(torch.int64)
    has_diag = torch.zeros(K.nrow, dtype=torch.bool, device=rows.device)
    has_diag[rows[rows == cols]] = True
    pdiag = wp.to_torch(bsr_get_diag(P)).reshape(P.nrow, -1)
    constrained = (pdiag != 0).any(dim=1)
    if bool((constrained & ~has_diag).any().item()):
        return "a constrained row has no diagonal block"
    return None


def project_system_matrix_values_only(K, P, cache):
    """``K <- (I - P) K (I - P) + P`` in place on K's existing pattern.

    Replaces ``fem.project_system_matrix(K, P)``; bit-identical to it for the
    0/1 block-diagonal projectors of ``build_bc_projector``.  *cache* is a
    dict (the mesh cache) that keeps the buffers and the one-off structural
    check.  Falls back to ``fem.project_system_matrix`` when the check fails.
    """
    key = (
        id(K), K.offsets.ptr, K.columns.ptr, K.nnz,
        id(P), P.offsets.ptr, P.columns.ptr, P.nnz,
    )
    st = cache.get("projection_state")
    if st is None or st["key"] != key:
        reason = _projection_check(K, P)
        st = {"key": key, "reason": reason, "refs": (K, P)}
        cache["projection_state"] = st
    if st["reason"] is not None:
        fem.project_system_matrix(K, P)
        return K
    od = K.scalar_type
    flag_kernel, project_kernel = _projection_kernels(od)
    n = K.nrow
    nnz = K.nnz
    dev = K.device
    if st.get("block_row") is None or st["block_row"].shape[0] < nnz:
        st["block_row"] = wp.empty(nnz, dtype=int, device=dev)
    if st.get("pdiag") is None:
        st["pdiag"] = wp.empty(n, dtype=K.values.dtype, device=dev)
        st["flag"] = wp.empty(n, dtype=wp.int32, device=dev)
    K.uncompress_rows(out=st["block_row"])
    bsr_get_diag(P, out=st["pdiag"])
    wp.launch(flag_kernel, dim=n, inputs=[st["pdiag"], st["flag"]], device=dev)
    wp.launch(
        project_kernel,
        dim=nnz,
        inputs=[st["block_row"], K.columns, st["flag"], st["pdiag"], K.values],
        device=dev,
    )
    return K


# ===========================================================================
# Small kernels for AbstractField.step()
# ===========================================================================
# Small kernels for ``AbstractField.step()``'s per-step and per-iteration work.
#
# They live outside ``abstract_field.py`` and ``utils.py`` (plan rule: new
# kernels go into new modules) so that adding them leaves those modules' kernel
# caches valid.  Like the rest of this module, they are imported lazily, inside
# ``step()``.

from typing import Any  # noqa: E402


@wp.kernel(enable_backward=False)
def _scale_bc_values_f64(
    full: wp.array(dtype=wp.float64),
    scale: wp.float64,
    out: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    out[i] = full[i] * scale


@wp.kernel(enable_backward=False)
def _scale_bc_values_f32(
    full: wp.array(dtype=wp.float64),
    scale: wp.float64,
    out: wp.array(dtype=wp.float32),
):
    # The product in float64, then one rounding: what the former
    # ``(full * scale).to(torch.float32)`` computed, bit for bit.
    i = wp.tid()
    out[i] = wp.float32(full[i] * scale)


def scale_bc_values(full_flat, scale, out_flat, device):
    """out = full * scale on Warp's stream, with float64 ``full``.

    ``full_flat`` and ``out_flat`` are flat scalar views (n_nodes * dim).
    Writing in place on Warp's own stream orders the update after every
    kernel that read the previous values, which a torch write would not.
    """
    kernel = _scale_bc_values_f64 if out_flat.dtype == wp.float64 else _scale_bc_values_f32
    wp.launch(
        kernel,
        dim=out_flat.shape[0],
        inputs=[full_flat, wp.float64(scale), out_flat],
        device=device,
    )


@wp.kernel(enable_backward=False)
def _masked_dot(
    a: wp.array(dtype=Any),
    b: wp.array(dtype=Any),
    mask: wp.array(dtype=Any),
    result: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    wp.atomic_add(result, 0, wp.float64(wp.dot(wp.cw_mul(a[i], mask[i]), b[i])))


def masked_dot(a, b, mask, device, result_buf=None):
    """sum_i (a_i * mask_i) . b_i in float64, as a Python float (one transfer).

    ``a``, ``b`` and ``mask`` share one vector dtype.  The atomic sum is not
    bit-reproducible; the callers use only its sign or compare it with a
    tolerance.
    """
    if result_buf is None:
        result_buf = wp.zeros(1, dtype=wp.float64, device=device)
    else:
        result_buf.zero_()
    wp.launch(_masked_dot, dim=a.shape[0], inputs=[a, b, mask, result_buf], device=device)
    return float(result_buf.numpy()[0])
