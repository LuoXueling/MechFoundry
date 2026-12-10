"""Eigenvalue Nitsche penalty beta: one Warp thread per boundary element.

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
"""

import functools
from typing import Any

import warp as wp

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
