"""Stage C5a: geometric multigrid core on boxes (core/gmg.py).

Linear elasticity (E = 1, ν = 0.3) on uniform and graded octree boxes with
hanging nodes, fixed on one face.  Checks:

* the parity prolongation equals the coarse trilinear basis evaluated at the
  fine nodes (dense reference through ``locate``), reproduces affine fields
  (rigid motions included) exactly and satisfies the hanging constraints;
* ``A_c`` equals the dense ``Pᵀ A P`` (plus identity on fixed components),
  and on full-cube cuts equals the matrix re-assembled on the clamped cut;
* the V-cycle is symmetric (10⁻¹⁰ in double) and PCG needs ≤ 20 iterations
  to 10⁻⁸;
* weak levels of a strongly graded cut are skipped.

CPU only by default.  The depth sweep 5–8 runs on the GPU and is skipped
unless ``MF_RUN_GPU=1`` (start it through the GPU gate):

    conda activate mechfoundry-warp117
    cd src/warp_wrapper
    CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_gmg.py -q
    MF_RUN_GPU=1 python -m pytest tests/test_gmg.py -q -k depth_sweep
"""

import os
import sys
from pathlib import Path

import pytest
import torch
import warp as wp
from warp.sparse import bsr_mv

TESTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = TESTS_DIR.parent
for p in (str(ROOT_DIR), str(TESTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

wp.config.log_level = wp.LOG_WARNING

from core.gmg import (  # noqa: E402
    GMGHierarchy,
    GMGOptions,
    _bsr_dense,
    coarsen_families,
    family_prolongation_triplets,
    parity_prolongation_triplets,
    slave_expansion,
    solve_gmg,
)
from core.octree_cut import check_cut_invariants, clamp_cut, locate  # noqa: E402
from gmg_box_problem import box_cut, box_system  # noqa: E402

DEV = "cpu"

CASES = {
    "uniform_d4": dict(depth=4),
    "beam_d5": dict(depth=5, extent=(1.0, 0.25, 0.25)),
    "face_d5": dict(depth=5, base_level=2, toward="face", width=2.0),
    "edge_d5": dict(depth=5, base_level=2, toward="edge", width=2.0),
    "corner_d6": dict(depth=6, base_level=2, toward="corner", width=2.0),
    "corner_weak_d6": dict(depth=6, base_level=4, toward="corner", width=4.0),
}


@pytest.fixture(scope="module")
def cuts():
    return {k: box_cut(device=DEV, **v) for k, v in CASES.items()}


def _hierarchy(sysd, **opts):
    o = dict(coarse_max_dofs=200)
    o.update(opts)
    h = GMGHierarchy(GMGOptions(**o), device=DEV)
    h.setup_topology(sysd["cut"], sysd["free"])
    h.update_values(sysd["K"])
    return h


def _dense_basis_prolongation(fine, coarse):
    """Coarse conforming basis evaluated at fine nodes (brute force)."""
    u = fine.node_ijk.to(torch.float64)
    elem, ref = locate(coarse, u, coords="lattice")
    miss = elem < 0
    if bool(miss.any()):
        # nodes on the upper boundary of a compacted cut: nudge inwards
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    if not bool(miss.any()):
                        break
                    du = 1e-7 * torch.tensor([sx, sy, sz], dtype=torch.float64)
                    e2, r2 = locate(coarse, u[miss] + du, coords="lattice")
                    idx = torch.nonzero(miss).squeeze(1)
                    ok = e2 >= 0
                    elem[idx[ok]] = e2[ok]
                    ref[idx[ok]] = r2[ok]
                    miss = elem < 0
    assert not bool(miss.any())
    # exact local coordinates of the (un-nudged) nodes in the found cells
    ref = (u - coarse.elem_anchor[elem].to(torch.float64)) / coarse.elem_scale[elem].to(torch.float64).unsqueeze(1)
    c = torch.tensor(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], dtype=torch.float64
    )
    t = ref.clamp(0, 1).unsqueeze(1)  # [nF, 1, 3]
    w = (c * t + (1 - c) * (1 - t)).prod(dim=2)  # [nF, 8]
    corners = coarse.elements[elem]  # [nF, 8]
    Pg = torch.zeros(fine.n_nodes, coarse.n_nodes, dtype=torch.float64)
    Pg.index_put_((torch.arange(fine.n_nodes).unsqueeze(1).expand(-1, 8), corners), w, accumulate=True)
    _, er, ec, ew = slave_expansion(coarse)
    C = torch.zeros(coarse.n_nodes, coarse.n_nodes, dtype=torch.float64)
    C.index_put_((er, ec), ew, accumulate=True)
    return Pg @ C


@pytest.mark.parametrize("name", list(CASES))
def test_parity_prolongation_equals_basis_evaluation(cuts, name):
    cut = cuts[name]
    lmax = int(cut.elem_level.max())
    fine = cut
    for L in range(lmax - 1, max(lmax - 4, -1), -1):
        coarse = clamp_cut(cut, L)
        r, c, w = parity_prolongation_triplets(fine, coarse, L + 1)
        P = torch.zeros(fine.n_nodes, coarse.n_nodes, dtype=torch.float64)
        P[r, c] = w
        Pref = _dense_basis_prolongation(fine, coarse)
        # rows of fine slaves are not used (zeroed by the free mask)
        is_slave_f, _, _, _ = slave_expansion(fine)
        diff = (P - Pref)[~is_slave_f].abs().max().item()
        assert diff < 1e-14, (name, L, diff)
        fine = coarse


@pytest.mark.parametrize("name", list(CASES))
def test_family_coarsening_balance_and_prolongation(cuts, name):
    """Family merges keep vertex balance, and their interpolation equals the
    coarse basis evaluated at the fine nodes.  On uniform cuts a family step
    is a clamp step."""
    fine = cuts[name]
    for _ in range(3):
        coarse, parents = coarsen_families(fine)
        if coarse is None:
            break
        rep = check_cut_invariants(coarse, require_coverage=False)
        assert rep.ok and rep.balance_violations == 0, rep.summary()
        if int(fine.elem_level.min()) == int(fine.elem_level.max()):
            ref = clamp_cut(fine, int(fine.elem_level.max()) - 1)
            assert torch.equal(ref.node_keys, coarse.node_keys)
        r, c, w = family_prolongation_triplets(fine, coarse, parents)
        P = torch.zeros(fine.n_nodes, coarse.n_nodes, dtype=torch.float64)
        P[r, c] = w
        Pref = _dense_basis_prolongation(fine, coarse)
        is_slave_f, _, _, _ = slave_expansion(fine)
        diff = (P - Pref)[~is_slave_f].abs().max().item()
        assert diff < 1e-14, (name, diff)
        fine = coarse


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("skip", [None, 0.6])
@pytest.mark.parametrize("coarsening", ["clamp", "family"])
def test_prolongation_reproduces_affine_fields(cuts, name, skip, coarsening):
    """Every transfer (composed ones too) maps a coarse affine field, incl.
    rotations, to the same affine field on fine masters, and the hanging
    constraints then give it on fine slaves as well."""
    cut = cuts[name]
    s = box_system(cut, device=DEV, fixed_face=None)
    h = GMGHierarchy(GMGOptions(coarse_max_dofs=200, skip_weak_ratio=skip, coarsening=coarsening), device=DEV)
    h.setup_topology(cut, s["free"]).build_transfers("f64")
    g = torch.Generator().manual_seed(7)
    for i in range(len(h.levels) - 1):
        f, c = h.levels[i], h.levels[i + 1]
        for mode in range(7):
            a = torch.zeros(3, dtype=torch.float64)
            B = torch.zeros(3, 3, dtype=torch.float64)
            if mode < 3:
                a[mode] = 1.0  # translations
            elif mode < 6:
                k = mode - 3  # rotations about axis k
                i1, i2 = (k + 1) % 3, (k + 2) % 3
                B[i1, i2], B[i2, i1] = -1.0, 1.0
            else:
                a = torch.randn(3, generator=g, dtype=torch.float64)
                B = torch.randn(3, 3, generator=g, dtype=torch.float64)
            xc = c.cut.node_ijk.to(torch.float64) / (1 << cut.depth)
            xf = f.cut.node_ijk.to(torch.float64) / (1 << cut.depth)
            uc = (xc @ B.T + a) * c.free
            ucw = wp.from_torch(uc.contiguous(), dtype=wp.vec3d)
            ufw = wp.zeros(f.n, dtype=wp.vec3d, device=DEV)
            bsr_mv(f.P, ucw, ufw, alpha=1.0, beta=0.0)
            uf = wp.to_torch(ufw)
            exact = xf @ B.T + a
            assert (uf - exact)[f.free].abs().max().item() < 1e-13
            # hanging constraints: expand fine masters to slaves
            is_slave, er, ec, ew = slave_expansion(f.cut)
            full = torch.zeros_like(uf).index_add_(0, er, uf[ec] * ew.unsqueeze(1))
            if bool(is_slave.any()):
                assert (full - exact)[is_slave].abs().max().item() < 1e-13


@pytest.mark.parametrize("name", ["uniform_d4", "face_d5", "corner_d6", "beam_d5", "corner_weak_d6"])
@pytest.mark.parametrize("skip,coarsening", [(None, "clamp"), (0.6, "clamp"), (None, "family")])
def test_rap_equals_dense_reference(cuts, name, skip, coarsening):
    s = box_system(cuts[name], device=DEV, fixed_face="x1")
    h = _hierarchy(s, skip_weak_ratio=skip, coarsening=coarsening)
    for i in range(len(h.levels) - 1):
        f, c = h.levels[i], h.levels[i + 1]
        A = _bsr_dense(f.A)
        P = _bsr_dense(f.P)
        ref = P.T @ A @ P + torch.diag((~c.free).reshape(-1).to(torch.float64))
        Ac = _bsr_dense(c.A)
        err = (Ac - ref).abs().max().item() / ref.abs().max().item()
        assert err < 1e-13, (name, i, err)
        assert (Ac - Ac.T).abs().max().item() == 0.0
        # identity rows (and only identity) on fixed coarse components
        fixed = (~c.free).reshape(-1)
        assert torch.equal(Ac[fixed], torch.eye(Ac.shape[0], dtype=torch.float64)[fixed])


@pytest.mark.parametrize("name", ["uniform_d4", "face_d5", "corner_d6"])
@pytest.mark.parametrize("coarsening", ["clamp", "family"])
def test_rap_exact_with_couplings_across_elements(cuts, name, coarsening):
    """Blocks outside the element pattern (as a contact Hessian Eᵀ H E
    coupling vertices of two leaves adds to K) reach every coarse level:
    A_c = Pᵀ A P exactly, and the V-cycle stays SPD.  Before, the coarse
    pattern was the element pattern only and the masked product dropped
    their Galerkin images (A_c off, even indefinite)."""
    from core.gmg import bsr_from_torch, bsr_to_torch

    s = box_system(cuts[name], device=DEV, fixed_face="x1")
    K = s["K"]
    n = K.nrow
    rows, cols, vals = bsr_to_torch(K)
    free_node = s["free"].all(dim=1)
    idx = torch.nonzero(free_node).squeeze(1)
    g = torch.Generator().manual_seed(7)
    a = idx[torch.randint(len(idx), (40,), generator=g)]
    b = idx[torch.randint(len(idx), (40,), generator=g)]
    keep = a != b
    a, b = a[keep], b[keep]
    stiff = 10.0 * vals.abs().max()
    nrm = torch.nn.functional.normalize(torch.randn(len(a), 3, generator=g, dtype=torch.float64), dim=1)
    S = stiff * nrm[:, :, None] * nrm[:, None, :]  # PSD springs between far nodes
    er = torch.cat([rows, a, b, a, b])
    ec = torch.cat([cols, a, b, b, a])
    ev = torch.cat([vals, S, S, -S, -S])
    K2 = bsr_from_torch(n, n, er, ec, ev, K.values.dtype, DEV)
    base = set((rows * n + cols).tolist())
    assert any(int(x) not in base for x in (a * n + b)), "no coupling outside the element pattern"
    h = _hierarchy(dict(s, K=K2), coarsening=coarsening)
    extra = 0
    for i in range(len(h.levels) - 1):
        f, c = h.levels[i], h.levels[i + 1]
        A, P = _bsr_dense(f.A), _bsr_dense(f.P)
        ref = P.T @ A @ P + torch.diag((~c.free).reshape(-1).to(torch.float64))
        err = (_bsr_dense(c.A) - ref).abs().max().item() / ref.abs().max().item()
        assert err < 1e-13, (name, i, err)
        extra += c.galerkin_extra
    assert extra > 0
    gen = torch.Generator().manual_seed(3)
    free = s["free"].to(torch.float64)
    for _ in range(3):
        u = torch.randn(n, 3, generator=gen, dtype=torch.float64) * free
        v = torch.randn(n, 3, generator=gen, dtype=torch.float64) * free
        Vu = _apply_v(h, wp.from_torch(u.contiguous(), dtype=wp.vec3d))
        Vv = _apply_v(h, wp.from_torch(v.contiguous(), dtype=wp.vec3d))
        assert (u * Vu).sum().item() > 0
        assert abs((Vu * v).sum().item() - (u * Vv).sum().item()) < 1e-10 * (Vu.norm() * v.norm()).item()


@pytest.mark.parametrize("name", ["uniform_d4", "face_d5", "edge_d5", "corner_weak_d6"])
@pytest.mark.parametrize("coarsening", ["clamp", "family"])
def test_galerkin_equals_rediscretization(cuts, name, coarsening):
    """On full-cube cuts the nested spaces make R A P the stiffness matrix of
    the coarse cut (fixed face and hanging nodes included)."""
    cut = cuts[name]
    s = box_system(cut, device=DEV, fixed_face="x0")
    h = _hierarchy(s, skip_weak_ratio=None, coarsening=coarsening)
    for i in range(1, len(h.levels)):
        c = h.levels[i]
        sc = box_system(c.cut, device=DEV, fixed_face="x0")
        assert torch.equal(sc["free"], c.free)
        ref = _bsr_dense(sc["K"])
        err = (_bsr_dense(c.A) - ref).abs().max().item() / ref.abs().max().item()
        assert err < 1e-13, (name, i, err)


def _apply_v(h, u):
    out = wp.zeros_like(u)
    h.vcycle(u, out)
    return wp.to_torch(out).to(torch.float64)


@pytest.mark.parametrize("name", ["uniform_d4", "face_d5", "corner_d6"])
@pytest.mark.parametrize("prec", ["f64", "f32"])
def test_vcycle_symmetric_and_positive(cuts, name, prec):
    s = box_system(cuts[name], device=DEV, precision=prec, fixed_face="x1")
    h = _hierarchy(s)
    g = torch.Generator().manual_seed(3)
    tdt = torch.float64 if prec == "f64" else torch.float32
    vec = wp.vec3d if prec == "f64" else wp.vec3f
    free = s["free"].to(torch.float64)
    worst = 0.0
    for _ in range(3):
        u = torch.randn(h.levels[0].n, 3, generator=g, dtype=torch.float64) * free
        v = torch.randn(h.levels[0].n, 3, generator=g, dtype=torch.float64) * free
        Vu = _apply_v(h, wp.from_torch(u.to(tdt).contiguous(), dtype=vec))
        Vv = _apply_v(h, wp.from_torch(v.to(tdt).contiguous(), dtype=vec))
        a, b = (Vu * v).sum().item(), (u * Vv).sum().item()
        worst = max(worst, abs(a - b) / (Vu.norm() * v.norm()).item())
        assert (u * Vu).sum().item() > 0
    assert worst < (1e-10 if prec == "f64" else 1e-5), worst


@pytest.mark.parametrize("name", list(CASES))
def test_pcg_iterations_double(cuts, name):
    s = box_system(cuts[name], device=DEV, fixed_face="x0" if "face" not in name else "x1")
    h = _hierarchy(s)
    x, its, res = solve_gmg(s["K"], s["b"], h, tol=1e-8, maxiter=100)
    assert res < 2e-8 and its <= 20, (name, its, res)


def test_pcg_single_precision_and_fcg(cuts):
    s = box_system(cuts["face_d5"], device=DEV, precision="f32", fixed_face="x1")
    h = _hierarchy(s)
    for krylov in ("cg", "fcg"):
        x, its, res = solve_gmg(s["K"], s["b"], h, tol=1e-5, maxiter=100, krylov=krylov)
        assert res < 2e-5 and its <= 15, (krylov, its, res)


def test_f32_hierarchy_under_f64_krylov(cuts):
    s = box_system(cuts["uniform_d4"], device=DEV, precision="f64")
    h = _hierarchy(s, precision="f32")
    x, its, res = solve_gmg(s["K"], s["b"], h, tol=1e-8, maxiter=100, krylov="fcg")
    assert res < 2e-8 and its <= 25, (its, res)


def _rz_rel(h, K, b, x, rz0):
    """r·M⁻¹r / rz0 of the true residual r = b − K x (one V-cycle)."""
    r = wp.clone(b)
    bsr_mv(K, x, r, alpha=-1.0, beta=1.0)
    z = wp.zeros_like(r)
    h.vcycle(r, z)
    return float(wp.utils.array_inner(r, z)) / rz0


@pytest.mark.parametrize("prec,krylov", [("f64", "cg"), ("f64", "fcg"), ("f32", "cg")])
def test_pcg_rz_stop(cuts, prec, krylov):
    """``stop="rz"`` (libuipc's test, rᵀz ≤ tol r₀ᵀz₀): the iterate it returns
    passes the test and the one before does not; CG's iterates are the
    residual test's bit for bit (the same updates, only the test differs);
    ``GMGOptions(stop="rz")`` gives the same as the argument."""
    s = box_system(cuts["corner_d6"], device=DEV, precision=prec, fixed_face="x1")
    h = _hierarchy(s)
    K, b = s["K"], s["b"]
    tol = 1e-4
    z0 = wp.zeros_like(b)
    h.vcycle(b, z0)
    rz0 = float(wp.utils.array_inner(b, z0))
    info = {}
    x, its, res = solve_gmg(K, b, h, tol=tol, maxiter=100, krylov=krylov, stop="rz", info=info)
    assert info["converged"] and info["stop"] == "rz" and info["rz_rel"] <= tol, info
    assert 2 <= its <= 15, its
    slack = 1e-3 if prec == "f64" else 1e-1  # recursive vs true residual
    assert _rz_rel(h, K, b, x, rz0) <= tol * (1 + slack)
    info1 = {}
    x1, its1, _ = solve_gmg(K, b, h, tol=tol, maxiter=its - 1, krylov=krylov, stop="rz", info=info1)
    assert its1 == its - 1 and not info1["converged"] and info1["rz_rel"] > tol, info1
    assert _rz_rel(h, K, b, x1, rz0) > tol * (1 - slack)
    # iterates: the residual test's after the same number of iterations
    xr, itsr, _ = solve_gmg(K, b, h, tol=1e-30, maxiter=its, krylov=krylov)
    assert itsr == its
    if krylov == "cg":
        assert torch.equal(wp.to_torch(x), wp.to_torch(xr))
    else:
        assert torch.allclose(wp.to_torch(x), wp.to_torch(xr), rtol=1e-12, atol=1e-14)
    h2 = _hierarchy(s, stop="rz", krylov=krylov)
    x2, its2, _ = solve_gmg(K, b, h2, tol=tol, maxiter=100)
    assert its2 == its and torch.equal(wp.to_torch(x2), wp.to_torch(x))
    with pytest.raises(ValueError):
        GMGOptions(stop="energy")


@pytest.mark.parametrize("krylov", ["cg", "fcg"])
def test_pcg_rz_stop_warm_start_far_from_solution(cuts, krylov):
    """A warm start far from the solution (x₀ = −10 x*, ‖b − K x₀‖ = 11 ‖b‖):
    the "rz" test's reference is at most the zero start's r₀ᵀz₀ = bᵀM⁻¹b, as
    libuipc (which starts from 0), so the result is as accurate as the zero
    start's.  Relative to the warm residual's r₀ᵀz₀ (121× bᵀM⁻¹b) the test
    would pass at an iterate ~100× less accurate.  A warm start near the
    solution keeps its own, smaller reference (more accurate than the zero
    start's result)."""
    s = box_system(cuts["corner_d6"], device=DEV, fixed_face="x1")
    h = _hierarchy(s)
    K, b = s["K"], s["b"]
    tol = 1e-4
    z0 = wp.zeros_like(b)
    h.vcycle(b, z0)
    rzb = float(wp.utils.array_inner(b, z0))
    xs, _, _ = solve_gmg(K, b, h, tol=1e-12, maxiter=200, krylov=krylov)
    x0 = wp.from_torch(-10.0 * wp.to_torch(xs), dtype=b.dtype)
    info = {}
    x, its, res = solve_gmg(K, b, h, tol=tol, maxiter=100, krylov=krylov, stop="rz", x0=x0, info=info)
    assert info["converged"] and info["rz_rel"] <= tol, info
    assert _rz_rel(h, K, b, x, rzb) <= tol * (1 + 1e-3)
    _, its_zero, res_zero = solve_gmg(K, b, h, tol=tol, maxiter=100, krylov=krylov, stop="rz")
    assert its >= its_zero and res <= 2 * res_zero, (its, its_zero, res, res_zero)
    # the warm residual's reference would accept ~121× more r·z
    rz_warm0 = _rz_rel(h, K, b, x0, 1.0)
    assert rz_warm0 > 100 * rzb
    x_near = wp.from_torch(0.999 * wp.to_torch(xs), dtype=b.dtype)
    rz_near0 = _rz_rel(h, K, b, x_near, 1.0)
    assert rz_near0 < 1e-3 * rzb
    info = {}
    xn, its_near, res_near = solve_gmg(K, b, h, tol=tol, maxiter=100, krylov=krylov, stop="rz", x0=x_near, info=info)
    assert info["converged"] and _rz_rel(h, K, b, xn, rz_near0) <= tol * (1 + 1e-2)
    assert res_near < 0.1 * res_zero, (its_near, its_zero, res_near, res_zero)


@pytest.mark.parametrize("krylov", ["cg", "fcg"])
def test_pcg_rz_cap(cuts, krylov):
    """``rz_cap``: the "rz" test also asks ‖r‖ ≤ rz_cap ‖b‖.  A nearly
    incompressible box (ν = 0.499) under gravity: rᵀz alone passes at
    ‖r‖ > ‖b‖; with the cap CG goes on (the same iterates, CG's bit for bit)
    until ‖r‖ ≤ 0.5 ‖b‖; a cap already met changes nothing;
    ``GMGOptions(rz_cap=...)`` is the default of the argument."""
    s = box_system(cuts["uniform_d4"], nu=0.499, device=DEV, fixed_face="x1", rhs="gravity")
    h = _hierarchy(s)
    K, b = s["K"], s["b"]
    info0, info1 = {}, {}
    x0, its0, res0 = solve_gmg(K, b, h, tol=1e-4, maxiter=100, krylov=krylov, stop="rz", info=info0)
    assert info0["converged"] and res0 > 1.0 and info0["rz_cap"] is None, (its0, res0)
    x1, its1, res1 = solve_gmg(K, b, h, tol=1e-4, maxiter=100, krylov=krylov, stop="rz", rz_cap=0.5, info=info1)
    assert info1["converged"] and info1["recursive_rel"] <= 0.5 and its1 > its0, (its0, its1, info1)
    assert res1 <= 0.5 * (1 + 1e-6) and info1["rz_rel"] <= 1e-4 and info1["rz_cap"] == 0.5
    xr, itsr, _ = solve_gmg(K, b, h, tol=1e-30, maxiter=its1, krylov=krylov)
    assert itsr == its1
    if krylov == "cg":
        assert torch.equal(wp.to_torch(x1), wp.to_torch(xr))
    _, its2, _ = solve_gmg(K, b, h, tol=1e-4, maxiter=its1 - 1, krylov=krylov, stop="rz", rz_cap=0.5, info=info1)
    assert its2 == its1 - 1 and not info1["converged"]
    x3, its3, _ = solve_gmg(K, b, h, tol=1e-4, maxiter=100, krylov=krylov, stop="rz", rz_cap=10.0)
    assert its3 == its0 and torch.equal(wp.to_torch(x3), wp.to_torch(x0))
    h2 = _hierarchy(s, stop="rz", rz_cap=0.5, krylov=krylov)
    x4, its4, _ = solve_gmg(K, b, h2, tol=1e-4, maxiter=100)
    assert its4 == its1 and torch.equal(wp.to_torch(x4), wp.to_torch(x1))
    with pytest.raises(ValueError):
        GMGOptions(rz_cap=0.0)


def test_glue_solve_rz_stop(cuts):
    """The glue (``gmg.solve``) with ``gmg_options={"stop": "rz"}``: tol
    defaults to 1e-4 on rᵀz, the history records the test; a stale light
    update that does not converge within maxiter is refreshed and retried as
    under the residual test."""
    import core.gmg as gm

    s = box_system(cuts["corner_d6"], device=DEV, fixed_face="x1")
    h = _hierarchy(s, stop="rz")

    def cache_of(h, maxiter=200):
        return dict(field_ref=lambda: None, hierarchy=h, options={"stop": "rz"}, tol=None, maxiter=maxiter,
                    fallback="amgx", refresh_every=8, disabled=None, update_count=1, K_outer=None,
                    timings={}, last={}, history=[])

    cache = cache_of(h)
    x = gm.solve(s["K"], s["b"], cache)
    last = cache["last"]
    assert x is not None and last["converged"] and last["stop"] == "rz", last
    assert last["target_rel"] == 1e-4 and last["rz_rel"] <= 1e-4
    _, its_res, _ = solve_gmg(s["K"], s["b"], h, tol=1e-6, maxiter=200, relative_to_initial=True, stop="residual")
    assert last["iterations"] < its_res, (last["iterations"], its_res)
    # light-update retry: a light update whose solve does not converge
    full_its = last["iterations"]
    cache = cache_of(h, maxiter=max(full_its - 1, 1))
    cache["last_light"] = True
    calls = []
    upd = gm.update
    try:
        gm.update = lambda c, K, **kw: calls.append(kw) or upd(c, K, **kw)
        assert gm.solve(s["K"], s["b"], cache) is None  # still short of maxiter after the refresh
    finally:
        gm.update = upd
    assert cache["light_retries"] == 1 and calls == [dict(full=True)], (cache.get("light_retries"), calls)


def test_warp_cg_with_preconditioner(cuts):
    from warp.optim.linear import aslinearoperator, cg

    s = box_system(cuts["face_d5"], device=DEV, fixed_face="x1")
    h = _hierarchy(s)
    x = wp.zeros_like(s["b"])
    its, res, atol = cg(
        aslinearoperator(s["K"]), s["b"], x, tol=1e-8, maxiter=100, M=h.as_preconditioner(), use_cuda_graph=False
    )
    assert int(its) <= 20


def test_weak_coarsening_and_its_fixes(cuts):
    """Clamping a corner-graded cut removes few unknowns per level (the
    methodology's weak coarsening): ratios above 0.9 and a high operator
    complexity.  Fix 1 (skip weak levels) and fix 2 (family merges) both
    bring the complexity down; family merges keep strong per-level ratios."""
    s = box_system(cuts["corner_weak_d6"], device=DEV, fixed_face="x1")
    h_all = _hierarchy(s, skip_weak_ratio=None, coarsening="clamp", coarse_max_dofs=1000)
    h_skip = _hierarchy(s, skip_weak_ratio=0.6, coarsening="clamp", coarse_max_dofs=1000)
    h_fam = _hierarchy(s, skip_weak_ratio=None, coarsening="family", coarse_max_dofs=1000)
    st_all, st_skip, st_fam = h_all.stats(), h_skip.stats(), h_fam.stats()
    assert min(st_all["free_ratios"][:2]) > 0.9  # levels above the base level
    assert st_all["operator_complexity"] > 2.5
    assert max(st_skip["free_ratios"][:-1] or [0]) <= 0.6
    assert max(st_fam["free_ratios"]) < 0.35
    assert st_skip["operator_complexity"] < 1.3 and st_fam["operator_complexity"] < 1.3
    its = {}
    for key, h in (("all", h_all), ("skip", h_skip), ("family", h_fam)):
        _, its[key], res = solve_gmg(s["K"], s["b"], h, tol=1e-8)
        assert its[key] <= 20 and res < 2e-8
    assert its["family"] <= its["all"] + 1


def test_update_values_reuses_symbolic(cuts):
    s = box_system(cuts["face_d5"], device=DEV, fixed_face="x1")
    h = _hierarchy(s)
    Ac1 = _bsr_dense(h.levels[1].A).clone()
    # scale K: coarse operators scale, patterns are reused
    from warp.sparse import bsr_scale

    bsr_scale(s["K"], 2.0)
    key = h._symbolic_key
    h.update_values(s["K"])
    assert h._symbolic_key == key
    c = h.levels[1]
    fixed = (~c.free).reshape(-1)
    Ac2 = _bsr_dense(c.A)
    expect = 2.0 * Ac1
    expect[fixed, fixed] = 1.0
    assert (Ac2 - expect).abs().max().item() < 1e-12


# ---------------------------------------------------------------------------
# GPU depth sweep (acceptance: <= 20 iterations, <= 15% growth from d5 to d8)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not os.environ.get("MF_RUN_GPU"), reason="GPU sweep: set MF_RUN_GPU=1 and use the GPU gate")
def test_depth_sweep_uniform_beam_gpu():
    dev = "cuda:0"
    its = {}
    for depth in (5, 6, 7, 8):
        cut = box_cut(depth=depth, extent=(1.0, 0.25, 0.25), device="cuda:0")
        s = box_system(cut, device=dev)
        h = GMGHierarchy(GMGOptions(), device=dev)
        h.setup_topology(cut, s["free"])
        h.update_values(s["K"])
        _, it, res = solve_gmg(s["K"], s["b"], h, tol=1e-8)
        assert res < 2e-8
        its[depth] = it
        del s, h
    assert max(its.values()) <= 20, its
    assert its[8] <= 1.15 * its[5], its


@pytest.mark.skipif(not os.environ.get("MF_RUN_GPU"), reason="GPU: set MF_RUN_GPU=1 and use the GPU gate")
@pytest.mark.parametrize("coarse", ["factor", "inverse"])
def test_vcycle_graph_writes_no_freed_torch_memory_gpu(coarse):
    """The captured V-cycle writes only memory its hierarchy owns.

    ``coarse="factor"``: the coarse solve with the Cholesky factor (coarse
    levels above ``COARSE_INVERSE_MAX``), eager between two captured halves;
    ``"inverse"``: the explicit inverse inside one captured cycle.

    The coarse solve is torch's cholesky_solve, which allocates column-major
    copies of the factor and the right-hand side.  Captured into the V-cycle's
    CUDA graph, every replay rewrote those copies at addresses torch had freed
    after the capture: into tensors allocated there later, or, once
    ``torch.cuda.empty_cache`` (an octree build) had returned the blocks to
    the driver, into unmapped memory, the illegal address that killed two
    coupled bodies stepped alternately.  Here the freed blocks are refilled
    with sentinels between two V-cycles, then released, and a second hierarchy
    alternates with the first; every V-cycle must stay what it was."""
    dev = "cuda:0"
    systems = []
    for fixed in ("x0", "x1"):
        cut = box_cut(depth=5, device=dev)
        s = box_system(cut, device=dev, fixed_face=fixed)
        h = GMGHierarchy(GMGOptions(coarse_max_dofs=1500), device=dev)
        if coarse == "factor":
            h.COARSE_INVERSE_MAX = 0
        h.setup_topology(cut, s["free"])
        h.update_values(s["K"])
        assert (h.levels[-1].coarse_inv_wp is not None) == (coarse == "inverse")
        systems.append((s, h))
    s, h = systems[0]
    nc = 3 * h.levels[-1].n
    assert nc * nc * 8 > 1 << 20  # the factor's copy is a large block (375 dofs: 1.1 MB)
    r = wp.clone(s["b"])
    z = wp.zeros_like(r)
    torch.cuda.synchronize()
    h.vcycle(r, z)  # captures
    wp.synchronize()
    assert h._graph not in (None, False)
    assert len(h._graph) == (1 if coarse == "inverse" else 2)
    z0 = wp.to_torch(z).clone()
    # on Warp's stream, where the coarse solve's torch work runs (torch's cache
    # hands a freed block only to the stream it was freed on)
    with h._torch_stream():
        sentinels = [torch.full((n,), 12345.0, dtype=torch.float64, device=dev) for n in (nc * nc, nc, nc * nc, nc)]
    torch.cuda.synchronize()
    h.vcycle(r, z)  # replays
    wp.synchronize()
    hit = [i for i, t in enumerate(sentinels) if bool((t != 12345.0).any())]
    assert not hit, f"the V-cycle replay wrote into torch tensors allocated after its capture: {hit}"
    assert torch.equal(wp.to_torch(z), z0)
    # torch's free blocks back to the driver (octree builds that re-cut a body call
    # empty_cache): a replay into them was the illegal address of the crash
    del sentinels
    torch.cuda.empty_cache()
    h.vcycle(r, z)
    wp.synchronize()
    assert torch.equal(wp.to_torch(z), z0)
    # two hierarchies stepped alternately, light updates in between: every
    # V-cycle equals the uncaptured one
    refs = []
    for s_i, h_i in systems:
        zr = wp.zeros_like(s_i["b"])
        h_i.opts.cuda_graph = False
        h_i.vcycle(s_i["b"], zr)
        h_i.opts.cuda_graph = True
        refs.append(wp.to_torch(zr).clone())
    for _ in range(3):
        for (s_i, h_i), ref in zip(systems, refs):
            h_i.update_values(s_i["K"], light=True)
            with h_i._torch_stream():
                junk = torch.randn(nc * nc, dtype=torch.float64, device=dev)  # noqa: F841 (reuses freed blocks)
            zi = wp.zeros_like(s_i["b"])
            h_i.vcycle(s_i["b"], zi)
            wp.synchronize()
            err = (wp.to_torch(zi) - ref).abs().max().item() / ref.abs().max().item()
            assert err < 1e-12, err


# ---------------------------------------------------------------------------
# Stage C5b: trimmed cuts, fixed rows, Lanczos warm start
# ---------------------------------------------------------------------------


def _trimmed_cut(depth=5, base_level=2):
    """A graded box trimmed to a ball, like ``trim_exterior``: only the leaves
    whose centre lies inside the ball are meshed (the cut does not cover the
    cube, so clamped levels carry ``keep_elem`` and get compacted)."""
    from core.octree_cut import LatticeFrame, leaves_to_mesh
    from core.octree_cut import morton_decode
    from gmg_box_problem import box_leaves

    codes, levels = box_leaves(depth, base_level=base_level, toward="face", width=2.0, device=DEV)
    scale = torch.ones_like(levels) << (depth - levels)
    ctr = (morton_decode(codes) * scale.unsqueeze(1)).to(torch.float64) + 0.5 * scale.unsqueeze(1)
    ctr = ctr / (1 << depth) - torch.tensor([0.5, 0.5, 0.5], dtype=torch.float64)
    keep = ctr.norm(dim=1) < 0.45
    return leaves_to_mesh(codes[keep], levels[keep], depth, LatticeFrame.centered_cube(1.0, depth))


@pytest.mark.parametrize("coarsening", ["clamp", "family"])
def test_trimmed_cut_levels_and_pcg(coarsening):
    cut = _trimmed_cut()
    s = box_system(cut, device=DEV, fixed_face="xmin")
    h = _hierarchy(s, coarsening=coarsening, coarse_max_dofs=150)
    assert len(h.levels) >= 3
    for lev in h.levels[1:]:
        rep = check_cut_invariants(lev.cut, require_coverage=False)
        assert rep.ok and not rep.balance_violations, rep.summary()
        # compacted: every coarse element is active
        assert lev.cut.keep_elem is None or bool(lev.cut.keep_elem.all())
    # affine fields on every compacted level map to the same affine field
    for i in range(len(h.levels) - 1):
        f, c = h.levels[i], h.levels[i + 1]
        B = torch.randn(3, 3, generator=torch.Generator().manual_seed(i), dtype=torch.float64)
        xc = c.cut.node_ijk.to(torch.float64) / (1 << cut.depth)
        xf = f.cut.node_ijk.to(torch.float64) / (1 << cut.depth)
        ufw = wp.zeros(f.n, dtype=wp.vec3d, device=DEV)
        bsr_mv(f.P, wp.from_torch(((xc @ B.T) * c.free).contiguous(), dtype=wp.vec3d), ufw, alpha=1.0, beta=0.0)
        uf = wp.to_torch(ufw)
        # fine free nodes whose coarse interpolation nodes are all free
        ok = f.free & (wp.to_torch(_rowsum_free(f.P, c.free)) > 1 - 1e-12)
        assert (uf - xf @ B.T)[ok].abs().max().item() < 1e-12
    x, its, res = solve_gmg(s["K"], s["b"], h, tol=1e-8, maxiter=100)
    assert res < 2e-8 and its <= 25, (its, res)


def _rowsum_free(P, free_c):
    out = wp.zeros(P.nrow, dtype=wp.vec3d, device=DEV)
    bsr_mv(P, wp.from_torch(free_c.to(torch.float64).contiguous(), dtype=wp.vec3d), out, alpha=1.0, beta=0.0)
    return out


def test_fixed_rows_get_identity_preconditioner(cuts):
    """A right-hand side on fixed (identity) rows, as the adjoint gives on
    hanging slaves, is solved exactly there instead of stalling PCG."""
    s = box_system(cuts["face_d5"], device=DEV, fixed_face="x1")
    h = _hierarchy(s)
    bt = wp.to_torch(s["b"]).clone()
    fixed = ~s["free"]
    bt[fixed] = 1.0
    b = wp.from_torch(bt.contiguous(), dtype=wp.vec3d)
    x, its, res = solve_gmg(s["K"], b, h, tol=1e-8, maxiter=100)
    assert res < 2e-8 and its <= 20, (its, res)
    assert torch.allclose(wp.to_torch(x)[fixed], bt[fixed])


def test_lanczos_warm_start(cuts):
    """Later updates start Lanczos from the previous Ritz vector: fewer steps,
    same λmax (to a few percent) and the same PCG iterations."""
    s = box_system(cuts["corner_d6"], device=DEV, fixed_face="x1")
    h = _hierarchy(s, lanczos_warm_steps=3)
    lam_cold = [lev.lam for lev in h.levels[:-1]]
    _, its_cold, _ = solve_gmg(s["K"], s["b"], h, tol=1e-8)
    assert all(lev.ritz is not None for lev in h.levels[:-1])
    h.update_values(s["K"])
    lam_warm = [lev.lam for lev in h.levels[:-1]]
    for a, b in zip(lam_cold, lam_warm):
        assert abs(a - b) / a < 0.03, (lam_cold, lam_warm)
    _, its_warm, res = solve_gmg(s["K"], s["b"], h, tol=1e-8)
    assert res < 2e-8 and abs(its_warm - its_cold) <= 1



def _lanczos_host_loop(h, lev, diag=None, steps=None):
    """GMG's CG-Lanczos as it was before its scalars moved to the device: two
    host reads a step, α and β formed on the host (the reference of
    ``test_lanczos_device_scalars_match_the_host_loop``)."""
    import math

    import numpy as np

    import core.gmg as gm

    scalar, vec, mat, tdt = gm._types(h._precision)
    o, dev = h.opts, h.device
    warm = steps is None and o.lanczos_warm_steps > 0 and lev.ritz is not None and diag is not None
    if steps is None:
        steps = o.lanczos_warm_steps if warm else o.lanczos_steps
    steps = max(1, min(steps, 3 * lev.n))
    keep = o.lanczos_warm_steps > 0 and diag is not None
    if warm:
        g = torch.Generator(device="cpu").manual_seed(o.seed + 7919 + lev.level)
        rnd = torch.randn(lev.n, 3, generator=g, dtype=torch.float64).to(h.torch_device)
        rnd = rnd * lev.free.reshape(lev.n, 3).to(rnd)
        rt = lev.ritz.to(torch.float64)
        mix = rt / rt.norm().clamp_min(1e-300) + rnd / rnd.norm().clamp_min(1e-300)
        y = wp.from_torch(mix.to(tdt).contiguous(), dtype=vec)
        r = wp.empty_like(y)
        wp.launch(gm._k_blockmv, dim=lev.n, inputs=[r, diag, y], device=dev)
    else:
        g = torch.Generator(device="cpu").manual_seed(o.seed + lev.level)
        r0 = torch.randn(lev.n, 3, generator=g, dtype=torch.float64).to(h.torch_device)
        r = wp.from_torch(r0.to(tdt).contiguous(), dtype=vec)
    z, p, q = wp.zeros_like(r), wp.zeros_like(r), wp.zeros_like(r)
    one = scalar(1.0)
    wp.launch(gm._k_cheb_first, dim=lev.n, inputs=[r, lev.dinv, z, q, one, 0], device=dev)
    wp.copy(p, z)
    rz = float(wp.utils.array_inner(r, z))
    alphas, betas, zs, rzs = [], [], [], []
    for k in range(steps):
        if keep:
            zs.append(wp.to_torch(z).clone())
            rzs.append(rz)
        bsr_mv(lev.A, p, q, alpha=1.0, beta=0.0)
        pq = float(wp.utils.array_inner(p, q))
        if not (pq > 0.0) or not (rz > 0.0):
            if keep:
                zs.pop()
                rzs.pop()
            break
        a = rz / pq
        alphas.append(a)
        wp.launch(gm._k_axpy, dim=lev.n, inputs=[r, q, scalar(-a)], device=dev)
        wp.launch(gm._k_cheb_first, dim=lev.n, inputs=[r, lev.dinv, z, q, one, 0], device=dev)
        rz_n = float(wp.utils.array_inner(r, z))
        bta = rz_n / rz
        betas.append(bta)
        rz = rz_n
        if rz <= 0.0:
            break
        wp.launch(gm._k_pcg_dir, dim=lev.n, inputs=[p, z, scalar(bta)], device=dev)
    m = len(alphas)
    T = np.zeros((m, m))
    for k in range(m):
        T[k, k] = 1.0 / alphas[k] + (betas[k - 1] / alphas[k - 1] if k > 0 else 0.0)
        if k + 1 < m:
            T[k, k + 1] = T[k + 1, k] = math.sqrt(max(betas[k], 0.0)) / alphas[k]
    ev, evec = np.linalg.eigh(T)
    ritz = None
    if keep:
        yt = torch.zeros(lev.n, 3, dtype=torch.float32, device=h.torch_device)
        for k in range(min(m, len(zs))):
            yt.add_(zs[k].reshape(lev.n, 3).to(torch.float32), alpha=float((-1.0) ** k * evec[k, -1] / math.sqrt(rzs[k])))
        nrm = float(yt.norm())
        ritz = yt / nrm
    return float(ev.max()), ritz


def _check_lanczos_device_scalars(cut, dev, prec):
    from warp.sparse import bsr_get_diag

    s = box_system(cut, device=dev, fixed_face="x1")
    h = GMGHierarchy(GMGOptions(coarse_max_dofs=200, precision=prec), device=dev)
    h.setup_topology(s["cut"], s["free"])
    h.update_values(s["K"])
    for lev in h.levels[:-1]:
        diag = bsr_get_diag(lev.A)
        for steps in (None, 10, 2):
            ritz0 = lev.ritz.clone()
            lam = h._lanczos_lambda_max(lev, diag, steps=steps)
            ritz = lev.ritz
            lev.ritz = ritz0
            lam_ref, ritz_ref = _lanczos_host_loop(h, lev, diag, steps=steps)
            assert lam == lam_ref, (prec, lev.level, steps, lam, lam_ref)
            assert torch.equal(ritz, ritz_ref), (prec, lev.level, steps)
            lev.ritz = ritz
    lev = h.levels[0]
    wp.to_torch(lev.A.values).neg_()
    with pytest.raises(RuntimeError, match="non-positive curvature"):
        h._lanczos_lambda_max(lev, None, steps=5)


@pytest.mark.parametrize("prec", ["f64", "f32"])
def test_lanczos_device_scalars_match_the_host_loop(cuts, prec):
    """The Lanczos estimate keeps its scalars on the device (one read-back per
    estimate): the same λmax and Ritz vector, bit for bit, as the loop that
    read r·z and p·Kp back every step, cold and warm, float64 and float32
    (the float32 quotients formed on the device equal the host's float64
    quotients rounded to float32).  A matrix that is not SPD still raises."""
    _check_lanczos_device_scalars(cuts["corner_d6"], DEV, prec)


@pytest.mark.skipif(not os.environ.get("MF_RUN_GPU"), reason="GPU: set MF_RUN_GPU=1 and use the GPU gate")
@pytest.mark.parametrize("prec", ["f64", "f32"])
def test_lanczos_device_scalars_match_the_host_loop_gpu(prec):
    dev = "cuda:0"
    _check_lanczos_device_scalars(box_cut(depth=6, base_level=2, toward="corner", width=2.0, device=dev), dev, prec)

@pytest.mark.skipif(not os.environ.get("MF_RUN_GPU"), reason="GPU: set MF_RUN_GPU=1 and use the GPU gate")
@pytest.mark.parametrize("prec", ["f64", "f32"])
def test_lanczos_recorded_launches_match_the_plain_loop_gpu(prec):
    """On a GPU the Lanczos loop replays recorded launches (Warp's bsr_mv
    kernel, the native inner products into slots of the scalar buffer, the
    indexed axpy and direction kernels): the same λmax and Ritz vector, bit
    for bit, as the loop of wp.launch / bsr_mv / array_inner calls."""
    from warp.sparse import bsr_get_diag

    dev = "cuda:0"
    cut = box_cut(depth=6, base_level=2, toward="corner", width=2.0, device=dev)
    s = box_system(cut, device=dev, fixed_face="x1")
    h = GMGHierarchy(GMGOptions(coarse_max_dofs=200, precision=prec), device=dev)
    h.setup_topology(s["cut"], s["free"])
    h.update_values(s["K"])
    used = []
    orig = GMGHierarchy._lanczos_launches

    def spy(self, *a):
        r = orig(self, *a)
        used.append(r is not None)
        return r

    for lev in h.levels[:-1]:
        diag = bsr_get_diag(lev.A)
        for steps in (None, 10, 3):
            ritz0 = lev.ritz.clone()
            h._lanczos_launches = lambda *a: None
            lam_ref = h._lanczos_lambda_max(lev, diag, steps=steps)
            ritz_ref = lev.ritz
            del h._lanczos_launches
            lev.ritz = ritz0
            h._lanczos_launches = spy.__get__(h)
            lam = h._lanczos_lambda_max(lev, diag, steps=steps)
            del h._lanczos_launches
            assert lam == lam_ref, (prec, lev.level, steps, lam, lam_ref)
            assert torch.equal(lev.ritz, ritz_ref), (prec, lev.level, steps)
    assert used and all(used)


def _with_contact_block(s, elem, k=1e3):
    """K + k (w wᵀ ⊗ n nᵀ) on the corners of one element: a contact vertex
    inside it pressed along n (Eᵀ H E of a vertex-plane pair), the top mode
    of D⁻¹A (λ ≈ 8 against elasticity's few)."""
    from core.gmg import bsr_from_torch, bsr_to_torch

    K = s["K"]
    n = K.nrow
    rows, cols, vals = bsr_to_torch(K)
    nodes = s["cut"].elements[elem].long()
    free = s["free"].all(dim=1)[nodes]
    nodes = nodes[free]
    w = torch.full((nodes.numel(),), 1.0 / nodes.numel(), dtype=torch.float64)
    nn = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    blk = k * vals.abs().max() * nn[:, None] * nn[None, :] * nodes.numel() ** 2
    a = nodes[:, None].expand(-1, nodes.numel()).reshape(-1)
    b = nodes[None, :].expand(nodes.numel(), -1).reshape(-1)
    ww = (w[:, None] * w[None, :]).reshape(-1)
    K2 = bsr_from_torch(n, n, torch.cat([rows, a]), torch.cat([cols, b]),
                        torch.cat([vals, ww[:, None, None] * blk]), K.values.dtype, DEV)
    return dict(s, K=K2)


def test_lanczos_warm_start_finds_a_moved_contact_mode(cuts):
    """A contact that moves (a body leaves one contact and lands elsewhere)
    moves the top mode of D⁻¹A, which is localised at the contact.  A warm
    Lanczos run started from the old Ritz vector alone explores only its
    neighbourhood and returned the old, smaller λmax (the V-cycle then lost
    definiteness: "V-cycle not positive definite; re-estimating λmax").  The
    warm start now mixes the Ritz vector with a fixed random vector."""
    s = box_system(cuts["uniform_d4"], device=DEV, fixed_face="x1")
    ne = int(s["cut"].elements.shape[0])
    sA = _with_contact_block(s, 0)
    sB = _with_contact_block(s, ne - 1)
    h = _hierarchy(sA)
    h.update_values(sA["K"])  # a warm update on A: its Ritz vector sits on A's corners
    h.update_values(sB["K"])  # warm, from A's Ritz vector
    lam_warm = h.levels[0].lam
    ref = GMGHierarchy(GMGOptions(coarse_max_dofs=200, lanczos_steps=60), device=DEV)
    ref.setup_topology(sB["cut"], sB["free"])
    ref.update_values(sB["K"])
    lam_ref = ref.levels[0].lam
    print(f"lambda_max warm {lam_warm:.3f}, converged {lam_ref:.3f}")
    assert lam_warm * h.opts.cheb_hi_factor >= lam_ref, (lam_warm, lam_ref)
    _, its, res = solve_gmg(sB["K"], sB["b"], h, tol=1e-8)
    assert res < 2e-8


def test_light_update_keeps_lambda_and_coarse_factor(cuts):
    """C5c: a light update recomputes the Galerkin operators and block inverses
    but keeps λmax and the coarse factor; on a slightly changed K, PCG still
    converges in about the same number of iterations."""
    from warp.sparse import bsr_scale

    s = box_system(cuts["corner_d6"], device=DEV, fixed_face="x1")
    h = _hierarchy(s)
    _, its0, _ = solve_gmg(s["K"], s["b"], h, tol=1e-8)
    lam = [lev.lam for lev in h.levels[:-1]]
    L = h.levels[-1].minv
    bsr_scale(s["K"], 1.1)
    h.update_values(s["K"], light=True)
    assert h._timings["light"]
    assert [lev.lam for lev in h.levels[:-1]] == lam and h.levels[-1].minv is L
    _, its1, res = solve_gmg(s["K"], s["b"], h, tol=1e-8)
    assert res < 2e-8 and its1 <= its0 + 2, (its0, its1)
    h.update_values(s["K"])  # full
    assert not h._timings["light"] and h.levels[-1].minv is not L


def test_indefinite_vcycle_reestimates_lambda(cuts):
    """λmax of D⁻¹A underestimated beyond cheb_hi_factor (a short Lanczos run
    stopping well below it): the V-cycle is indefinite on an SPD K and PCG
    raises IndefinitePreconditioner.  The glue's solve re-estimates λmax with
    a cold, longer Lanczos run and converges, instead of falling back."""
    import core.gmg as gm

    s = box_system(cuts["corner_d6"], device=DEV, fixed_face="x1")
    h = _hierarchy(s)
    lam = [lev.lam for lev in h.levels[:-1]]
    # Chebyshev intervals far below λmax: a Lanczos estimate of half of it
    h._lanczos_lambda_max = lambda lev, diag=None, steps=None: 0.5 * lev.lam
    for lev in h.levels[:-1]:
        h._setup_smoother(lev)
    del h._lanczos_lambda_max
    h._graph = None
    with pytest.raises(gm.IndefinitePreconditioner):
        solve_gmg(s["K"], s["b"], h, tol=1e-8)
    cache = dict(field_ref=lambda: None, hierarchy=h, options={}, tol=1e-8, maxiter=200,
                 fallback="amgx", refresh_every=8, disabled=None, update_count=1, K_outer=None,
                 timings={}, last={}, history=[])
    x = gm.solve(s["K"], s["b"], cache)
    assert x is not None and not cache["last"].get("failed"), cache["last"]
    assert cache["last"]["converged"] and cache["last"]["true_rel"] < 2e-8
    for a, b in zip(lam, [lev.lam for lev in h.levels[:-1]]):
        assert b >= 0.97 * a, (lam, [lev.lam for lev in h.levels[:-1]])


def test_failed_lambda_reestimate_fails_one_solve_only(cuts):
    """An indefinite K: the V-cycle is indefinite and the λmax re-estimate
    fails too (non-positive curvature in Lanczos).  That solve falls back with
    the original IndefinitePreconditioner logged (the evidence the
    float64-tangent retry looks for), and the mesh keeps GMG: no float64
    hierarchy retry, not disabled, the next update a full one."""
    import re

    import core.gmg as gm

    s = box_system(cuts["corner_d6"], device=DEV, fixed_face="x1")
    h = _hierarchy(s)
    h._lanczos_lambda_max = lambda lev, diag=None, steps=None: 0.5 * lev.lam
    for lev in h.levels[:-1]:
        h._setup_smoother(lev)
    del h._lanczos_lambda_max
    h._graph = None
    upd = h.update_values

    def failing_update(K, light=False, lanczos_steps=None):
        if lanczos_steps is not None:
            raise RuntimeError("GMG level 0: non-positive curvature in Lanczos (matrix not SPD)")
        return upd(K, light=light, lanczos_steps=lanczos_steps)

    h.update_values = failing_update
    log = []

    class _Field:
        def log(self, msg):
            log.append(msg)

    field = _Field()
    cache = dict(field_ref=lambda: field, hierarchy=h, options={}, tol=1e-8, maxiter=200,
                 fallback="amgx", refresh_every=8, disabled=None, update_count=1, K_outer=None,
                 timings={}, last={}, history=[])
    precision = h.opts.precision
    assert gm.solve(s["K"], s["b"], cache) is None
    assert not cache["disabled"] and cache["force_full"]
    assert h.opts.precision == precision and "precision" not in cache["options"]
    # models.GMG_INDEFINITE (src/agents_wrapper/fem_workflow/models.py)
    evidence = re.compile(r"\[GMG\] (?:solve failed|disabled on this mesh) \(.*?"
                          r"(?:not positive (?:semi-)?definite|non-positive diagonal)")
    assert any(evidence.search(m) for m in log), log


def _glue_cache(h, options, log=None, **kw):
    class _Field:
        def log(self, msg):
            if log is not None:
                log.append(msg)

    field = _Field()
    c = dict(field_ref=lambda: field, hierarchy=h, options=dict(options), tol=1e-8, maxiter=200,
             fallback="amgx", refresh_every=8, disabled=None, update_count=1, K_outer=None,
             timings={}, last={}, history=[])
    c.update(kw)
    return c


@pytest.mark.parametrize("explicit", [True, False])
def test_f32_build_failure_retries_f64(cuts, explicit):
    """A float32 hierarchy whose update fails is rebuilt in float64, also
    when float32 was asked for explicitly (``precision="f32"`` under a float64
    K); before, only a hierarchy following a float32 K was, and an explicit
    request disabled GMG on the mesh (the solves went to AMGX)."""
    import core.gmg as gm

    s = box_system(cuts["corner_d6"], device=DEV, precision="f64" if explicit else "f32", fixed_face="x1")
    opts = {"precision": "f32"} if explicit else {}
    h = _hierarchy(s, **opts)
    assert h._precision == "f32"
    upd = h.update_values

    def failing_in_f32(K, light=False, lanczos_steps=None):
        if h._precision == "f32" and (h.opts.precision or "f32") == "f32":
            raise RuntimeError("GMG coarse matrix (level 2) is not positive semi-definite")
        return upd(K, light=light, lanczos_steps=lanczos_steps)

    h.update_values = failing_in_f32
    log = []
    cache = _glue_cache(h, opts, log)
    assert gm.update(cache, s["K"])
    assert not cache["disabled"] and h._precision == "f64" and cache["options"]["precision"] == "f64"
    assert cache.get("f32_fallbacks", 0) == (1 if explicit else 0)
    assert any("retrying in float64" in m for m in log), log
    x = gm.solve(s["K"], s["b"], cache)
    assert x is not None and cache["last"]["converged"]


def _break_f32_smoother(h):
    """Every float32 update of ``h`` leaves Chebyshev intervals at half of
    λmax (an indefinite V-cycle on an SPD K, as a short Lanczos run falling far
    short would), the λmax re-estimate included; float64 updates are left
    alone."""
    upd = h.update_values

    def update_values(K, light=False, lanczos_steps=None):
        upd(K, light=light, lanczos_steps=lanczos_steps)
        if h._precision == "f32":
            h._lanczos_lambda_max = lambda lev, diag=None, steps=None: 0.5 * lev.lam
            for lev in h.levels[:-1]:
                h._setup_smoother(lev)
            del h._lanczos_lambda_max
            h._graph = None
        return h

    h.update_values = update_values


@pytest.mark.parametrize("explicit", [True, False])
def test_f32_solve_failure_rebuilds_f64(cuts, explicit):
    """A solve that fails with an explicitly requested float32 hierarchy (here
    an indefinite V-cycle that the λmax re-estimate does not cure) has the
    hierarchy rebuilt in float64 and solved again, instead of the fallback
    backend; the mesh stays float64.  A float32 hierarchy that only follows a
    float32 K keeps the old behaviour (the solve returns None)."""
    import core.gmg as gm

    s = box_system(cuts["corner_d6"], device=DEV, precision="f64" if explicit else "f32", fixed_face="x1")
    opts = {"precision": "f32"} if explicit else {}
    h = _hierarchy(s, **opts)
    _break_f32_smoother(h)
    h.update_values(s["K"])
    with pytest.raises(gm.IndefinitePreconditioner):
        solve_gmg(s["K"], s["b"], h, tol=1e-8)
    log = []
    cache = _glue_cache(h, opts, log, tol=1e-8 if explicit else 5e-6)
    x = gm.solve(s["K"], s["b"], cache)
    if not explicit:
        assert x is None and h._precision == "f32" and not cache.get("f32_fallbacks")
        assert any("using 'amgx'" in m for m in log), log
        return
    assert x is not None and cache["last"]["converged"] and cache["last"]["true_rel"] < 2e-8, cache["last"]
    assert h._precision == "f64" and cache["options"]["precision"] == "f64" and cache["f32_fallbacks"] == 1
    assert any("rebuilding it in float64" in m for m in log), log
    assert not any("using 'amgx'" in m for m in log), log
    # the next solves stay on the float64 hierarchy
    x2 = gm.solve(s["K"], s["b"], cache)
    assert x2 is not None and h._precision == "f64" and cache["f32_fallbacks"] == 1


@pytest.mark.parametrize("explicit", [True, False])
def test_f32_refresh_after_external_failure_rebuilds_f64(cuts, explicit):
    """A refresh with cold λmax estimates asked for from outside
    (``update(lanczos_steps=)``, the retry of a caller's own Krylov loop around
    ``vcycle`` after a failure) rebuilds an explicitly requested float32
    hierarchy in float64; the solve's own λmax re-estimate (``raise_errors``)
    and a hierarchy following a float32 K keep their precision."""
    import core.gmg as gm

    s = box_system(cuts["corner_d6"], device=DEV, precision="f64" if explicit else "f32", fixed_face="x1")
    opts = {"precision": "f32"} if explicit else {}
    h = _hierarchy(s, **opts)
    log = []
    cache = _glue_cache(h, opts, log)
    assert gm.update(cache, s["K"], full=True, lanczos_steps=40, raise_errors=True)
    assert h._precision == "f32" and not cache.get("f32_fallbacks")
    assert gm.update(cache, s["K"], full=True)
    assert h._precision == "f32"
    assert gm.update(cache, s["K"], full=True, lanczos_steps=40)
    if not explicit:
        assert h._precision == "f32" and not cache.get("f32_fallbacks")
        return
    assert h._precision == "f64" and cache["options"]["precision"] == "f64" and cache["f32_fallbacks"] == 1
    assert any("refresh after a failed solve" in m for m in log), log
    z = wp.zeros_like(s["b"])
    h.vcycle(s["b"], z)
    assert float(wp.utils.array_inner(s["b"], z)) > 0


def test_f32_requested_solve_converging_is_unchanged(cuts):
    """With ``precision="f32"`` and no failure, ``gmg.solve`` returns what the
    float32 hierarchy gives (no float64 rebuild)."""
    import core.gmg as gm

    s = box_system(cuts["corner_d6"], device=DEV, precision="f64", fixed_face="x1")
    h = _hierarchy(s, precision="f32")
    cache = _glue_cache(h, {"precision": "f32"})
    x = gm.solve(s["K"], s["b"], cache)
    x_ref, its, _ = solve_gmg(s["K"], s["b"], h, tol=1e-8, relative_to_initial=True)
    assert x is not None and h._precision == "f32" and not cache.get("f32_fallbacks")
    assert cache["last"]["iterations"] == its and torch.equal(wp.to_torch(x), wp.to_torch(x_ref))


@pytest.mark.skipif(not os.environ.get("MF_RUN_GPU"), reason="GPU: set MF_RUN_GPU=1 and use the GPU gate")
@pytest.mark.parametrize("prec", ["f64", "f32"])
def test_coarse_inverse_matches_factor_gpu(cuts, prec):
    """The coarsest level by its explicit inverse: the coarse correction equals
    the Cholesky solve's up to rounding, PCG needs the same iterations, and
    the solution agrees to the solve's tolerance."""
    dev = "cuda:0"
    cut = box_cut(depth=6, base_level=2, toward="corner", width=2.0, device=dev)
    s = box_system(cut, device=dev, precision=prec, fixed_face="x1")
    out = {}
    for coarse in ("factor", "inverse"):
        h = GMGHierarchy(GMGOptions(coarse_max_dofs=300), device=dev)  # 5 levels, 375 coarse unknowns
        if coarse == "factor":
            h.COARSE_INVERSE_MAX = 0
        h.setup_topology(cut, s["free"])
        h.update_values(s["K"])
        lev = h.levels[-1]
        assert (lev.coarse_inv_wp is not None) == (coarse == "inverse"), lev.coarse_cond
        lev.b_flat.copy_(torch.linspace(-1.0, 1.0, lev.b_flat.numel(), device=lev.b_flat.device))
        h._coarse_solve(lev)
        torch.cuda.synchronize()
        y = lev.x_flat.to(torch.float64).clone()
        tol = 1e-8 if prec == "f64" else 1e-5
        x, its, res = solve_gmg(s["K"], s["b"], h, tol=tol, maxiter=100)
        out[coarse] = (y, wp.to_torch(x).to(torch.float64).clone(), its, res, h.stats()["levels"][-1])
    (y0, x0, i0, r0, _), (y1, x1, i1, r1, st) = out["factor"], out["inverse"]
    assert st["coarse_inverse"] and st["coarse_cond_scaled_1"] < 1e10
    assert float((y1 - y0).norm() / y0.norm()) < (1e-12 if prec == "f64" else 1e-6)
    assert abs(i1 - i0) <= 1, (i0, i1)
    assert float((x1 - x0).norm() / x0.norm()) < (1e-7 if prec == "f64" else 1e-4)


@pytest.mark.skipif(not os.environ.get("MF_RUN_GPU"), reason="GPU: set MF_RUN_GPU=1 and use the GPU gate")
def test_coarse_inverse_falls_back_when_ill_conditioned_gpu(cuts):
    """Above COARSE_INVERSE_COND_MAX the coarse solve keeps the factor (and the
    V-cycle its two captured halves)."""
    dev = "cuda:0"
    cut = box_cut(depth=5, device=dev)
    s = box_system(cut, device=dev, fixed_face="x0")
    h = GMGHierarchy(GMGOptions(coarse_max_dofs=1500), device=dev)
    h.COARSE_INVERSE_COND_MAX = 1.0
    h.setup_topology(cut, s["free"])
    h.update_values(s["K"])
    lev = h.levels[-1]
    assert lev.coarse_inv_wp is None and lev.coarse_cond > 1.0
    x, its, res = solve_gmg(s["K"], s["b"], h, tol=1e-8, maxiter=100)
    assert res < 2e-8 and len(h._graph) == 2


@pytest.mark.skipif(not os.environ.get("MF_RUN_GPU"), reason="GPU: set MF_RUN_GPU=1 and use the GPU gate")
@pytest.mark.parametrize("prec", ["f64", "f32"])
def test_pcg_iteration_graph_is_bit_identical_gpu(cuts, prec):
    """PCG with each iteration's launches between V-cycles replayed from a
    CUDA graph gives the op-by-op loop's iterates bit for bit: the same x,
    iteration count, residual history and true residual, also from x0 and
    when stopped by maxiter.  The graphs are captured at the second solve with
    the same K, replayed after, kept over a full update (a new V-cycle graph)
    and over the coarse solve by the Cholesky factor (V-cycle in halves)."""
    import core.gmg as gm

    dev = "cuda:0"
    cut = box_cut(depth=6, base_level=2, toward="edge", width=2.0, device=dev)
    s = box_system(cut, device=dev, precision=prec, fixed_face="x1")
    h = GMGHierarchy(GMGOptions(), device=dev)
    h.setup_topology(cut, s["free"])
    h.update_values(s["K"])
    assert h._coarse_in_graph()
    tol = 1e-8 if prec == "f64" else 1e-5
    tdt = torch.float64 if prec == "f64" else torch.float32
    x0 = wp.from_torch((0.01 * torch.ones(h.levels[0].n, 3, dtype=tdt, device=dev)
                        * s["free"].to(dev).to(tdt)).contiguous(), dtype=s["b"].dtype)

    def run(graph, **kw):
        h._pcg_graph_off = not graph
        hist, info = [], {}
        kw.setdefault("tol", tol)
        x, its, res = solve_gmg(s["K"], s["b"], h, maxiter=kw.pop("maxiter", 100), history=hist, info=info, **kw)
        return wp.to_torch(x).clone(), its, res, hist, info

    got = run(True)  # first solve with this K: op by op
    assert h._pcg_graph is None and "pcg_graph_captures" not in h._timings
    for kw in ({}, dict(x0=x0, relative_to_initial=True), dict(tol=1e-30, maxiter=3)):
        ref = run(False, **dict(kw))
        for _ in range(2):
            got = run(True, **dict(kw))
            assert isinstance(h._pcg_graph, gm._PCGGraph), h._timings.get("pcg_graph_error")
            assert torch.equal(got[0], ref[0])
            assert got[1:5] == ref[1:5]
    assert ref[1] == 3
    assert h._timings["pcg_graph_captures"] == 1  # replayed
    h.update_values(s["K"])  # full update: a new V-cycle graph, the same K arrays
    h.COARSE_INVERSE_MAX = 0
    h.update_values(s["K"])  # coarse solve by the factor: the V-cycle in two halves
    ref = run(False)
    got = run(True)
    assert not h._coarse_in_graph() and len(h._graph) == 2
    assert h._timings["pcg_graph_captures"] == 1
    assert torch.equal(got[0], ref[0]) and got[1:5] == ref[1:5]


def test_pcg_loop_rz_zero_first_rz_is_a_breakdown():
    """A first r·z of exactly 0 with r ≠ 0 passes |r·z| ≤ tol·0 on the device,
    but is a preconditioner breakdown (``IndefinitePreconditioner``, as the
    residual test raises), not a converged solve or a division by zero."""
    import core.gmg as gm

    st = wp.array([0.0, 1.0, 1.0, 1.0], dtype=wp.float64, device="cpu")  # r·z, p·Kp, r·r, passed
    with pytest.raises(gm.IndefinitePreconditioner):
        gm._pcg_loop_rz(lambda first: None, st, 10, 1.0, 1.0, None)
    st = wp.array([-1e-3, 1.0, 1.0, 0.0], dtype=wp.float64, device="cpu")
    with pytest.raises(gm.IndefinitePreconditioner):
        gm._pcg_loop_rz(lambda first: None, st, 10, 1.0, 1.0, None)


@pytest.mark.skipif(not os.environ.get("MF_RUN_GPU"), reason="GPU: set MF_RUN_GPU=1 and use the GPU gate")
@pytest.mark.parametrize("prec", ["f64", "f32"])
def test_pcg_rz_graph_is_bit_identical_gpu(cuts, prec):
    """``stop="rz"`` on the PCG graph gives the op-by-op loop's iterates bit for
    bit (also from x0 and when stopped by maxiter); switching the test on one
    hierarchy recaptures, and the residual test's results are unchanged by a
    solve with the other test in between."""
    import core.gmg as gm

    dev = "cuda:0"
    cut = box_cut(depth=6, base_level=2, toward="edge", width=2.0, device=dev)
    s = box_system(cut, device=dev, precision=prec, fixed_face="x1")
    h = GMGHierarchy(GMGOptions(), device=dev)
    h.setup_topology(cut, s["free"])
    h.update_values(s["K"])
    tdt = torch.float64 if prec == "f64" else torch.float32
    x0 = wp.from_torch((0.01 * torch.ones(h.levels[0].n, 3, dtype=tdt, device=dev)
                        * s["free"].to(dev).to(tdt)).contiguous(), dtype=s["b"].dtype)

    def run(graph, stop, **kw):
        h._pcg_graph_off = not graph
        hist, info = [], {}
        kw.setdefault("tol", 1e-4 if stop == "rz" else (1e-8 if prec == "f64" else 1e-5))
        x, its, res = solve_gmg(s["K"], s["b"], h, maxiter=kw.pop("maxiter", 100), history=hist, info=info,
                                stop=stop, **kw)
        return wp.to_torch(x).clone(), its, res, hist, info

    res_ref = run(False, "residual")
    run(True, "rz")  # first solve with this K and test: op by op
    assert h._pcg_graph is None
    for kw in ({}, dict(x0=x0), dict(rz_cap=1e-3), dict(x0=x0, rz_cap=1e-3), dict(tol=2.0, rz_cap=1e-3),
               dict(tol=1e-30, maxiter=3)):
        ref = run(False, "rz", **dict(kw))
        for _ in range(2):
            got = run(True, "rz", **dict(kw))
            assert isinstance(h._pcg_graph, gm._PCGGraph) and h._pcg_graph.key[-1] == "rz"
            assert torch.equal(got[0], ref[0])
            assert got[1:5] == ref[1:5]
        if not kw:
            assert ref[4]["converged"] and ref[4]["rz_rel"] <= 1e-4 and ref[1] >= 2
            its_rz = ref[1]
        if kw == dict(rz_cap=1e-3):  # the cap bites: more iterations, ‖r‖ under it
            assert ref[4]["converged"] and ref[4]["recursive_rel"] <= 1e-3 and ref[1] > its_rz, (ref[1], its_rz)
        if kw == dict(tol=2.0, rz_cap=1e-3):  # r·z passes at once, the cap on the initial r·r does not
            assert ref[4]["converged"] and ref[4]["recursive_rel"] <= 1e-3 and ref[1] >= 1, ref[1]
    assert ref[1] == 3 and not ref[4]["converged"]
    caps = h._timings["pcg_graph_captures"]
    got = run(True, "residual")  # back to the residual test: another capture, the same results
    got = run(True, "residual")
    assert h._timings["pcg_graph_captures"] == caps + 1 and h._pcg_graph.key[-1] != "rz"
    assert torch.equal(got[0], res_ref[0]) and got[1:5] == res_ref[1:5]


@pytest.mark.skipif(not os.environ.get("MF_RUN_GPU"), reason="GPU: set MF_RUN_GPU=1 and use the GPU gate")
@pytest.mark.parametrize("prec", ["f64", "f32"])
def test_bsr_mv_rows_equals_one_row_kernel_gpu(prec):
    """``_k_bsr_mv_rows`` (several block rows per thread block, ``GMGHierarchy._mv``
    on large levels) gives the products of ``_k_bsr_mv_lanes`` (one row per
    thread block of ``_MV_LANES``) bit for bit: rows of 0 to 40 blocks, a row
    count not a multiple of ``_MV_ROWS``, with and without ``row_counts``, and
    ``alpha``, ``beta`` (0 included) as GMG uses them."""
    import core.gmg as gm

    dev = "cuda:0"
    scalar, vec, mat, tdt = gm._types(prec)
    g = torch.Generator(device="cpu").manual_seed(3)
    n = 2 * gm._MV_ROWS_MIN + 5
    counts = torch.randint(0, 41, (n,), generator=g)
    counts[:7] = torch.tensor([0, 1, 7, 8, 9, 16, 40])
    rows = torch.repeat_interleave(torch.arange(n), counts)
    cols = torch.randint(0, n, (rows.numel(),), generator=g)
    vals = torch.randn(rows.numel(), 3, 3, generator=g, dtype=torch.float64)
    A = gm.bsr_from_torch(n, n, rows.to(dev), cols.to(dev), vals.to(tdt).to(dev), mat, dev)
    x = wp.from_torch(torch.randn(n, 3, generator=g, dtype=torch.float64).to(tdt).to(dev).contiguous(), dtype=vec)
    y0 = torch.randn(n, 3, generator=g, dtype=torch.float64).to(tdt).to(dev)
    L, R = gm._MV_LANES, int(gm._MV_ROWS)
    for use_rc in (False, True):  # row_counts: the full rows again, through the other branch
        for alpha, beta in ((1.0, 0.0), (-1.0, 1.0), (0.7, -0.3)):
            outs = []
            for kern in ("lanes", "rows"):
                y = wp.from_torch(y0.clone().contiguous(), dtype=vec)
                rcs = None
                if use_rc:
                    rcs = wp.from_torch((wp.to_torch(A.offsets)[1:] - wp.to_torch(A.offsets)[:-1]).contiguous())
                if kern == "lanes":
                    wp.launch(gm._k_bsr_mv_lanes, dim=(n, L), inputs=[A.offsets, rcs, A.columns, A.values, x,
                              scalar(alpha), scalar(beta), L], outputs=[y], block_dim=L, device=dev)
                else:
                    wp.launch(gm._k_bsr_mv_rows, dim=((n + R - 1) // R, R * L), inputs=[A.offsets, rcs, A.columns,
                              A.values, x, scalar(alpha), scalar(beta), n], outputs=[y], block_dim=R * L, device=dev)
                outs.append(wp.to_torch(y).clone())
            assert torch.equal(outs[0], outs[1]), (prec, use_rc, alpha, beta)
    # through GMGHierarchy._mv (the dispatch by row count)
    h = GMGHierarchy(GMGOptions(), device=dev)
    y = wp.from_torch(y0.clone().contiguous(), dtype=vec)
    h._mv(A, x, y, -1.0, 1.0)
    yl = wp.from_torch(y0.clone().contiguous(), dtype=vec)
    wp.launch(gm._k_bsr_mv_lanes, dim=(n, L), inputs=[A.offsets, A.row_counts, A.columns, A.values, x,
              scalar(-1.0), scalar(1.0), L], outputs=[yl], block_dim=L, device=dev)
    assert torch.equal(wp.to_torch(y), wp.to_torch(yl))


@pytest.mark.skipif(not os.environ.get("MF_RUN_GPU"), reason="GPU: set MF_RUN_GPU=1 and use the GPU gate")
@pytest.mark.parametrize("prec", ["f64", "f32"])
def test_bsr_mv_through_launch_cache_equals_bsr_mv_gpu(prec):
    """``_bsr_mv`` (Warp's ``bsr_mv`` launch, ``_bsr_mv_spec``, through
    ``launch_cache``) gives ``bsr_mv``'s products bit for bit: short rows (Warp's
    one-row kernel) and long rows (its tiled kernel), square and rectangular
    matrices, ``alpha``/``beta`` as GMG uses them, repeated calls on the same
    and on other vectors (replays), and aliased vectors (``bsr_mv`` itself)."""
    import core.gmg as gm

    dev = "cuda:0"
    scalar, vec, mat, tdt = gm._types(prec)
    g = torch.Generator(device="cpu").manual_seed(5)
    for n, m, per_row in ((300, 300, 4), (60, 25, 3), (40, 400, 120)):
        rows = torch.arange(n).repeat_interleave(per_row)
        cols = torch.randint(0, m, (rows.numel(),), generator=g)
        vals = torch.randn(rows.numel(), 3, 3, generator=g, dtype=torch.float64).to(tdt)
        A = gm.bsr_from_torch(n, m, rows.to(dev), cols.to(dev), vals.to(dev), mat, dev)
        tiled = A.nnz * A.block_size > 2 * 64 * A.shape[0]
        assert tiled == (per_row == 120)
        xs = [wp.from_torch(torch.randn(m, 3, generator=g, dtype=torch.float64).to(tdt).to(dev).contiguous(),
                            dtype=vec) for _ in range(2)]
        y0 = torch.randn(n, 3, generator=g, dtype=torch.float64).to(tdt).to(dev)
        for _ in range(2):
            for x in xs:
                for alpha, beta in ((1.0, 0.0), (-1.0, 1.0), (0.7, -0.3)):
                    ys = []
                    for f in (gm._bsr_mv, bsr_mv):
                        y = wp.from_torch(y0.clone().contiguous(), dtype=vec)
                        f(A, x, y, alpha=alpha, beta=beta)
                        ys.append(wp.to_torch(y).clone())
                    assert torch.equal(ys[0], ys[1]), (prec, n, m, alpha, beta)
    # aliased vectors: bsr_mv itself (its work buffer)
    A = gm.bsr_from_torch(n, n, rows.to(dev) % n, cols.to(dev) % n, vals.to(dev), mat, dev)
    v0 = torch.randn(n, 3, generator=g, dtype=torch.float64).to(tdt).to(dev)
    outs = []
    for f in (gm._bsr_mv, bsr_mv):
        v = wp.from_torch(v0.clone().contiguous(), dtype=vec)
        f(A, v, v, alpha=-1.0, beta=1.0)
        outs.append(wp.to_torch(v).clone())
    assert torch.equal(outs[0], outs[1])


def _check_mm_masked(h):
    """``GMGHierarchy._mm_masked`` from the product plans against
    ``bsr_mm(..., topology="masked")`` on every Galerkin product of ``h``: the
    same values bit for bit."""
    from warp.sparse import bsr_copy, bsr_mm

    from core.gmg import bsr_to_torch

    h._mm_plans()
    n_own = 0
    for f, c in zip(h.levels[:-1], h.levels[1:]):
        for k, (x, y, z) in enumerate(((f.A, f.P, f.AP), (f.R, f.AP, c.A))):
            plan = f.mm_plans[k]
            assert (plan is not None) == h._own_mm(x, y, z)
            ref = bsr_copy(z)
            bsr_mm(x, y, ref, topology="masked")
            got = bsr_copy(z)
            wp.to_torch(got.values).fill_(float("nan"))  # every block is written
            h._mm_masked(x, y, got, plan)
            n = z.nnz
            assert torch.equal(wp.to_torch(got.values)[:n], wp.to_torch(ref.values)[:n])
            if plan is not None:
                n_own += 1
                # the plan lists exactly the structural products of each block, in x's storage order
                xr, xc, _ = (t.cpu() for t in bsr_to_torch(x))
                yr, yc, _ = (t.cpu() for t in bsr_to_torch(y))
                zr, zc, _ = (t.cpu() for t in bsr_to_torch(z))
                off = wp.to_torch(plan.offsets).cpu()
                pr = wp.to_torch(plan.pairs).cpu()[:plan.n_pairs]
                assert int(off[-1]) == plan.n_pairs and torch.all(off[1:] >= off[:-1])
                if plan.n_pairs:
                    blk = torch.repeat_interleave(torch.arange(n), off[1:] - off[:-1])
                    xb, yb = pr[:, 0].long(), pr[:, 1].long()
                    assert torch.equal(xr[xb], zr[blk]) and torch.equal(yc[yb], zc[blk])
                    assert torch.equal(xc[xb], yr[yb])
                    same = blk[1:] == blk[:-1]
                    assert bool((xb[1:][same] > xb[:-1][same]).all())
                    # and all of them: the count of x blocks of z's row whose y row has z's column
                    ykey = set((yr * y.ncol + yc).tolist())
                    cnt = torch.zeros(n, dtype=torch.long)
                    xrow = [[] for _ in range(x.nrow)]
                    for b, (r_, c_) in enumerate(zip(xr.tolist(), xc.tolist())):
                        xrow[r_].append(c_)
                    if n <= 20000:
                        for b in range(n):
                            col = int(zc[b])
                            cnt[b] = sum(1 for kk in xrow[int(zr[b])] if kk * y.ncol + col in ykey)
                        assert torch.equal(cnt, (off[1:] - off[:-1]).long())
    assert h.mm_plan_bytes() > 0 or n_own == 0
    return n_own


def test_mm_plans_rebuilt_only_for_new_patterns(cuts):
    """The plans are built once per pattern: values-only updates keep them; a
    new fine matrix object (a symbolic phase: new patterns) rebuilds them."""
    from warp.sparse import bsr_copy

    s = box_system(cuts["corner_d6"], device=DEV, precision="f64", fixed_face="x1")
    h = _hierarchy(s)
    plans = [list(f.mm_plans) for f in h.levels[:-1]]
    assert all(p is not None for pp in plans for p in pp)
    h.update_values(s["K"], light=True)
    h.update_values(s["K"])
    assert all(a is b for pp, f in zip(plans, h.levels[:-1]) for a, b in zip(pp, f.mm_plans))
    h.update_values(bsr_copy(s["K"]))
    assert all(a is not b for pp, f in zip(plans, h.levels[:-1]) for a, b in zip(pp, f.mm_plans))
    assert _check_mm_masked(h) > 0


@pytest.mark.parametrize("prec", ["f64", "f32"])
def test_mm_masked_equals_bsr_mm(cuts, prec):
    s = box_system(cuts["corner_d6"], device=DEV, precision=prec, fixed_face="x1")
    assert _check_mm_masked(_hierarchy(s)) > 0


@pytest.mark.skipif(not os.environ.get("MF_RUN_GPU"), reason="GPU: set MF_RUN_GPU=1 and use the GPU gate")
@pytest.mark.parametrize("prec", ["f64", "f32"])
def test_mm_masked_equals_bsr_mm_gpu(prec):
    dev = "cuda:0"
    cut = box_cut(depth=6, base_level=2, toward="corner", width=2.0, device=dev)
    s = box_system(cut, device=dev, precision=prec, fixed_face="x1")
    h = GMGHierarchy(GMGOptions(coarse_max_dofs=200), device=dev)
    h.setup_topology(cut, s["free"])
    h.update_values(s["K"])
    assert _check_mm_masked(h) > 0  # some products large enough for the own kernel


# -- a float32 hierarchy under a float64 K (``precision="f32"``) on the block-row kernels ------------------

_GPU = pytest.mark.skipif(not os.environ.get("MF_RUN_GPU"), reason="GPU: set MF_RUN_GPU=1 and use the GPU gate")
_DEVS = ["cpu", pytest.param("cuda:0", marks=_GPU)]


def _f32_under_f64(dev, **opts):
    """A float64 K with an explicitly requested float32 hierarchy on it (corner_d6, x1 fixed) and its glue cache."""
    cut = box_cut(device=dev, **CASES["corner_d6"])
    s = box_system(cut, device=dev, precision="f64", fixed_face="x1")
    o = dict(coarse_max_dofs=200, precision="f32")
    o.update(opts)
    h = GMGHierarchy(GMGOptions(**o), device=dev)
    h.setup_topology(cut, s["free"])
    h.update_values(s["K"])
    assert h._precision == "f32" and h.levels[0].A.scalar_type == wp.float32
    log = []
    return s, h, _glue_cache(h, {"precision": "f32"}, log), log


@pytest.mark.parametrize("dev", _DEVS)
def test_f32_coarse_factorization_failure_retries_f64(dev):
    """A float32 coarse matrix that is not positive semi-definite, found by the
    coarse factorization's status read (``_coarse_finish``) after the
    factorization was queued without a read (``_coarse_start``; on a GPU on
    the side stream, overlapping the smoother set-up), has the requested
    float32 hierarchy rebuilt in float64 (not GMG disabled)."""
    import contextlib

    import core.gmg as gm

    s, h, cache, log = _f32_under_f64(dev)
    start = h._coarse_start

    def coarse_start(lev):
        Ad, L, info, inv, side = start(lev)
        if h._precision == "f32":  # an indefinite coarse matrix, factored on the same stream
            with torch.cuda.stream(side) if side is not None else contextlib.nullcontext():
                Ad = -Ad
                L, info = torch.linalg.cholesky_ex(Ad)
        return Ad, L, info, inv, side

    h._coarse_start = coarse_start
    assert gm.update(cache, s["K"], full=True)
    assert not cache["disabled"] and h._precision == "f64" and cache["f32_fallbacks"] == 1, log
    assert any("non-positive diagonal" in m and "retrying in float64" in m for m in log), log
    x = gm.solve(s["K"], s["b"], cache)
    assert x is not None and cache["last"]["converged"] and h._precision == "f64"


@pytest.mark.parametrize("dev", _DEVS)
def test_f32_non_finite_block_inverse_rebuilds_f64(dev):
    """A float32 block-Jacobi inverse that is not finite (``_k_invert_blocks`` /
    ``_k_invert_diag_blocks`` read nothing back; a singular block gives NaN)
    after a light update: the PCG breakdown leads to a full update, whose
    Lanczos estimate fails in float32, and the requested float32 hierarchy is
    rebuilt in float64; the solve converges there (not the fallback backend)."""
    import core.gmg as gm

    s, h, cache, log = _f32_under_f64(dev)
    x = gm.solve(s["K"], s["b"], cache)
    assert x is not None and h._precision == "f32" and not cache.get("f32_fallbacks")
    inv = h._invert_blocks
    _, _, mat, _ = gm._types("f32")
    nan = mat(*([float("nan")] * 9))

    def invert_blocks(diag, out):
        inv(diag, out)
        if h._precision == "f32":
            k = out.shape[0] // 2
            out[k:k + 1].fill_(nan)

    h._invert_blocks = invert_blocks
    h.update_values(s["K"], light=True)
    assert h._timings["light"]
    cache["last_light"] = True
    x = gm.solve(s["K"], s["b"], cache)
    assert x is not None and cache["last"]["converged"] and cache["last"]["true_rel"] < 2e-8, cache["last"]
    assert h._precision == "f64" and cache["f32_fallbacks"] == 1, log
    assert not any("using 'amgx'" in m for m in log), log


@pytest.mark.parametrize("dev", _DEVS)
@pytest.mark.parametrize("prec", ["f64", "f32"])
def test_invert_blocks_kernels(dev, prec):
    """The block-Jacobi inverse kernels at both precisions: ``_k_invert_blocks``
    (a block array) and ``_k_invert_diag_blocks`` (a BSR matrix's diagonal)
    give the same blocks bit for bit; they are the float64 inverses of the
    shifted blocks rounded to the level's precision; a zero block gives zero."""
    import core.gmg as gm
    from warp.sparse import bsr_get_diag

    scalar, vec, mat, tdt = gm._types(prec)
    g = torch.Generator(device="cpu").manual_seed(5)
    n = 700
    a = torch.randn(n, 3, 3, generator=g, dtype=torch.float64)
    d = a @ a.transpose(1, 2) + 0.1 * torch.eye(3, dtype=torch.float64)
    d[3] = 0.0  # a zero block
    rows = torch.arange(n).repeat_interleave(2)
    cols = torch.stack([torch.arange(n), (torch.arange(n) + 1) % n], 1).reshape(-1)
    vals = torch.stack([d, torch.randn(n, 3, 3, generator=g, dtype=torch.float64)], 1).reshape(-1, 3, 3)
    A = gm.bsr_from_torch(n, n, rows.to(dev), cols.to(dev), vals.to(tdt).to(dev), mat, dev)
    shift = 1e-6 if prec == "f32" else 1e-12
    h = GMGHierarchy(GMGOptions(jacobi_shift=shift), device=dev)
    h._precision = prec
    out1, out2 = wp.empty(n, dtype=mat, device=dev), wp.empty(n, dtype=mat, device=dev)
    h._invert_blocks(bsr_get_diag(A), out1)
    h._invert_blocks(A, out2)
    t1, t2 = wp.to_torch(out1).cpu(), wp.to_torch(out2).cpu()
    assert torch.equal(t1, t2) and bool((t1[3] == 0).all())
    keep = torch.ones(n, dtype=torch.bool)
    keep[3] = False
    dd = d.to(tdt).to(torch.float64)[keep]
    tr = dd.diagonal(dim1=1, dim2=2).sum(-1) / 3.0
    ref = torch.linalg.inv(dd + (shift * tr)[:, None, None] * torch.eye(3, dtype=torch.float64))
    err = float(((t1[keep].to(torch.float64) - ref).abs().amax((1, 2)) / ref.abs().amax((1, 2))).max())
    assert err < (2e-7 if prec == "f32" else 1e-9), err


@pytest.mark.parametrize("dev", _DEVS)
@pytest.mark.parametrize("prec", ["f64", "f32"])
def test_restriction_by_block_row_kernels(dev, prec):
    """The V-cycle's restriction (``_down``) through ``GMGHierarchy._mv`` (the
    block-row kernels: ``_k_bsr_mv_rows`` from ``_MV_ROWS_MIN`` coarse rows on a
    GPU, else ``_k_bsr_mv_lanes``) equals Warp's ``bsr_mv`` with R up to
    rounding, in a float64 hierarchy and in a requested float32 one under a
    float64 K; the V-cycle stays symmetric."""
    import core.gmg as gm

    cut = box_cut(depth=5, device=dev)  # uniform: 4,913 nodes on level 1 (the rows kernel on a GPU)
    s = box_system(cut, device=dev, precision="f64", fixed_face="x0")
    h = GMGHierarchy(GMGOptions(coarse_max_dofs=200, precision=prec), device=dev)
    h.setup_topology(cut, s["free"])
    h.update_values(s["K"])
    scalar, vec, mat, tdt = gm._types(prec)
    g = torch.Generator(device="cpu").manual_seed(11)
    rows_kernel = False
    for lev in h.levels[:-1]:
        R = lev.R
        assert R.scalar_type == scalar and R.nrow < R.ncol
        r = wp.from_torch(torch.randn(R.ncol, 3, generator=g, dtype=torch.float64).to(tdt).to(dev).contiguous(),
                          dtype=vec)
        y_ref = wp.zeros(R.nrow, dtype=vec, device=dev)
        y = wp.from_torch(torch.full((R.nrow, 3), float("nan"), dtype=tdt, device=dev), dtype=vec)
        bsr_mv(R, r, y_ref, alpha=1.0, beta=0.0)
        h._mv(R, r, y, 1.0, 0.0)  # beta = 0: y is overwritten (NaN before)
        a, b = wp.to_torch(y).to(torch.float64), wp.to_torch(y_ref).to(torch.float64)
        err = float((a - b).abs().max() / b.abs().max())
        assert err < (1e-6 if prec == "f32" else 1e-14), (lev.level, err)
        rows_kernel |= wp.get_device(dev).is_cuda and R.nrow >= gm._MV_ROWS_MIN
    assert rows_kernel or not wp.get_device(dev).is_cuda
    # the V-cycle with it: symmetric to the hierarchy's rounding
    x = wp.from_torch(torch.randn(h.levels[0].n, 3, generator=g, dtype=torch.float64).to(dev)
                      * s["free"].to(dev).to(torch.float64), dtype=wp.vec3d)
    y2 = wp.from_torch(torch.randn(h.levels[0].n, 3, generator=g, dtype=torch.float64).to(dev)
                       * s["free"].to(dev).to(torch.float64), dtype=wp.vec3d)
    mx, my = wp.zeros_like(x), wp.zeros_like(y2)
    h.vcycle(x, mx)
    h.vcycle(y2, my)
    inner = wp.utils.array_inner
    sym = abs(float(inner(y2, mx)) - float(inner(x, my))) / float(inner(x, mx))
    assert sym < (1e-5 if prec == "f32" else 1e-10) and float(inner(x, mx)) > 0, sym


@_GPU
def test_f32_under_f64_on_the_gpu_kernels():
    """A requested float32 hierarchy under a float64 K on the GPU, on every
    new GPU path: the multi-row block-row kernel (level 0 ≥ ``_MV_ROWS_MIN`` rows),
    the masked Galerkin kernel (bit for bit Warp's ``bsr_mm``), the coarse
    inverse (factored on the side stream, two triangular products in the
    V-cycle's graph) and the float64 block inverses: all levels float32, PCG
    under float64 to 1e-8 within 25 % of the float64 hierarchy's iterations
    plus one, a light update reusing everything."""
    import core.gmg as gm

    dev = "cuda:0"
    cut = box_cut(depth=6, base_level=2, toward="corner", width=2.0, device=dev)
    s = box_system(cut, device=dev, precision="f64", fixed_face="x1")
    its = {}
    for prec in ("f64", "f32"):
        h = GMGHierarchy(GMGOptions(coarse_max_dofs=200, precision=prec), device=dev)
        h.setup_topology(cut, s["free"])
        h.update_values(s["K"])
        scalar = gm._types(prec)[0]
        assert all(lev.A.scalar_type == scalar for lev in h.levels)
        assert h.levels[0].n >= gm._MV_ROWS_MIN and h._coarse_in_graph()
        assert _check_mm_masked(h) > 0
        x, its[prec], res = solve_gmg(s["K"], s["b"], h, tol=1e-8, maxiter=200)
        assert res < 2e-8, (prec, res)
        h.update_values(s["K"], light=True)
        assert h._timings["light"]
        x2, its2, res2 = solve_gmg(s["K"], s["b"], h, tol=1e-8, maxiter=200)
        assert its2 == its[prec] and res2 < 2e-8
    assert its["f32"] <= 1.25 * its["f64"] + 1, its


# -- host-lean constructions: the matrices Warp's routines build, bit for bit ------------------------


def _bsr_state(M, values=True):
    nnz = M.nnz_sync()
    off = wp.to_torch(M.offsets)[: M.nrow + 1].cpu()
    st = [M.nrow, M.ncol, nnz, M.values.dtype, M.row_counts is None, off, wp.to_torch(M.columns)[:nnz].cpu()]
    if values:
        st.append(wp.to_torch(M.values)[:nnz].cpu())
    return st


def _same_state(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        if isinstance(x, torch.Tensor):
            assert x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)
            if x.is_floating_point():
                assert torch.equal(torch.signbit(x), torch.signbit(y))
        else:
            assert x == y


def _box_hierarchy(dev, name, prec="f64", **opts):
    cut = box_cut(device=dev, **CASES[name])
    s = box_system(cut, device=dev, precision=prec, fixed_face="x1")
    o = dict(coarse_max_dofs=200)
    o.update(opts)
    h = GMGHierarchy(GMGOptions(**o), device=dev)
    h.setup_topology(s["cut"], s["free"])
    h.update_values(s["K"])
    return h


@pytest.mark.parametrize("dev", _DEVS)
@pytest.mark.parametrize("name,skip", [("uniform_d4", None), ("corner_d6", None), ("corner_weak_d6", 0.6)])
def test_compact_transfers_equal_warp(dev, name, skip):
    """``_build_transfers``' compact P and R (one-step chains) are what
    ``bsr_set_from_triplets`` and ``bsr_transposed`` make of the chain."""
    from warp.sparse import bsr_mm, bsr_transposed

    from core.gmg import _types, bsr_from_torch

    h = _box_hierarchy(dev, name, skip_weak_ratio=skip)
    scalar, vec, mat, tdt = _types(h._precision)
    for lev in h.levels[:-1]:
        P = None
        for fr, fc, wv, nf, nc in lev._chain:
            step = bsr_from_torch(nf, nc, fr, fc, torch.diag_embed(wv.to(tdt)), mat, h.device)
            P = step if P is None else bsr_mm(P, step)
        _same_state(_bsr_state(lev.P), _bsr_state(P))
        _same_state(_bsr_state(lev.R), _bsr_state(bsr_transposed(P)))


def _structural_count(x, y):
    from core.gmg import bsr_to_torch

    xr, xc, _ = bsr_to_torch(x)
    yr, yc, _ = bsr_to_torch(y)
    keys = set()
    yrow = {}
    for r_, c_ in zip(yr.tolist(), yc.tolist()):
        yrow.setdefault(r_, []).append(c_)
    for r_, k in zip(xr.tolist(), xc.tolist()):
        keys.update(r_ * y.ncol + c_ for c_ in yrow.get(k, ()))
    return len(keys)


@pytest.mark.parametrize("dev", _DEVS)
@pytest.mark.parametrize("prec", ["f64", "f32"])
def test_product_pattern_equals_bsr_mm(dev, prec):
    """``bsr_product_pattern`` is ``bsr_mm``'s pattern and block type, rows
    that ``bsr_mm`` fills over their whole column range included (more
    product terms than columns in the range), with zero values."""
    from warp.sparse import bsr_mm

    from core.gmg import bsr_product_pattern

    h = _box_hierarchy(dev, "uniform_d4", prec)
    wider = 0
    for f, c in zip(h.levels[:-1], h.levels[1:]):
        for x, y in ((f.A, f.P), (f.R, f.AP), (f.P, c.A)):
            ref, new = bsr_mm(x, y), bsr_product_pattern(x, y)
            _same_state(_bsr_state(new, values=False), _bsr_state(ref, values=False))
            assert not bool(wp.to_torch(new.values).any())
            if dev == "cpu" and x is f.A:
                wider += ref.nnz_sync() > _structural_count(x, y)
    assert dev != "cpu" or wider > 0  # the whole-range rows occur


@pytest.mark.parametrize("dev", _DEVS)
@pytest.mark.parametrize("prec", ["f64", "f32"])
def test_bsr_dense_equals_index_put(dev, prec):
    """``_bsr_dense`` (one Warp thread per block row) equals the blocks
    added into a zero matrix by ``index_put_(accumulate=True)``."""
    from core.gmg import bsr_to_torch

    h = _box_hierarchy(dev, "corner_d6", prec)
    for M in (h.levels[-1].A, h.levels[-2].P):
        rows, cols, vals = bsr_to_torch(M)
        br, bc = M.block_shape
        D = torch.zeros(M.nrow, M.ncol, br, bc, dtype=torch.float64, device=vals.device)
        D.index_put_((rows, cols), vals.to(torch.float64).reshape(-1, br, bc), accumulate=True)
        ref = D.permute(0, 2, 1, 3).reshape(M.nrow * br, M.ncol * bc)
        new = _bsr_dense(M)
        assert new.shape == ref.shape and torch.equal(new, ref) and torch.equal(torch.signbit(new), torch.signbit(ref))


# ---------------------------------------------------------------------------
# Symbolic phase: the compact coarse pattern, the masked float32 cast of K
# ---------------------------------------------------------------------------


def _pattern(A):
    from core.gmg import bsr_to_torch as _b2t

    r, c, _ = _b2t(A)
    return r.cpu(), c.cpu()


def _symbolic_state(h):
    out = []
    for c in h.levels[1:]:
        r, cc = _pattern(c.A)
        out.append((r, cc, wp.to_torch(c.diag_idx).cpu().clone(), wp.to_torch(c.tpos).cpu().clone(),
                    wp.to_torch(c.A.values)[: c.A.nnz].cpu().clone()))
    return out


def test_compact_coarse_pattern_equals_triplets(cuts, monkeypatch):
    # The coarse pattern built from its sorted keys (bsr_from_compact) gives the
    # hierarchy bsr_set_from_triplets gives from the same keys: patterns, the
    # diagonal and transposed block positions, the coarse values bit for bit.
    import core.gmg as gmg

    s = box_system(cuts["corner_d6"], device=DEV, fixed_face="x1")
    fast = _symbolic_state(_hierarchy(s))
    assert len(fast) >= 2

    used = []
    compact = gmg.bsr_from_compact

    def by_triplets(nrow, ncol, offsets, cols, vals, block_type, device):
        if vals is not None:  # the transfers' compact arrays: not a pattern
            return compact(nrow, ncol, offsets, cols, vals, block_type, device)
        used.append(nrow == ncol)  # square: a coarse operator; else an A P pattern
        counts = (offsets[1:] - offsets[:-1]).long()
        rows = torch.repeat_interleave(torch.arange(nrow, device=offsets.device), counts)
        return gmg.bsr_from_torch(nrow, ncol, rows, cols, None, block_type, device)

    monkeypatch.setattr(gmg, "bsr_from_compact", by_triplets)
    ref = _symbolic_state(_hierarchy(s))
    assert sum(used) == len(fast)  # every coarse level took the patched path
    assert len(ref) == len(fast)
    for u, v in zip(fast, ref):
        for x, y in zip(u, v):
            assert x.shape == y.shape and torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


def test_masked_f32_cast_of_k_equals_a_fresh_copy(cuts, monkeypatch):
    # A float32 hierarchy under a float64 K: when K's pattern is unchanged the
    # cast is assigned on the kept pattern; its values equal a fresh cast copy.
    import core.gmg as gmg
    from warp.sparse import bsr_copy, bsr_scale

    s = box_system(cuts["uniform_d4"], device=DEV, precision="f64")
    h = _hierarchy(s, precision="f32")
    A0 = h.levels[0].A
    bsr_scale(s["K"], 1.75)
    topo = []
    assign = gmg.bsr_assign
    monkeypatch.setattr(gmg, "bsr_assign", lambda **kw: (topo.append(kw.get("topology")), assign(**kw))[1])
    h.update_values(s["K"])
    assert topo == ["masked"]
    assert h.levels[0].A is A0  # kept, values assigned in place
    ref = bsr_copy(s["K"], scalar_type=wp.float32)
    ra, ca = _pattern(A0)
    rr, cr = _pattern(ref)
    assert torch.equal(ra, rr) and torch.equal(ca, cr)
    a = wp.to_torch(A0.values)[: A0.nnz].contiguous().view(torch.uint8)
    b = wp.to_torch(ref.values)[: ref.nnz].contiguous().view(torch.uint8)
    assert torch.equal(a, b)


def test_slaves_from_groups_takes_any_index_shape():
    # (slaves, masters, weight) tuples with [k, 1] slaves, as is_slave[s] = True took them
    from core.gmg import _slaves_from_groups

    got = _slaves_from_groups([(torch.tensor([[1], [4]]), None, None), (torch.tensor([6]), None, None)], 8, "cpu")
    assert got.tolist() == [False, True, False, False, True, False, True, False]
