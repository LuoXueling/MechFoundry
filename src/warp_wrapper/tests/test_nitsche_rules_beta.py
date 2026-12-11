"""Tests of the eigenvalue Nitsche penalty kernel (core/nitsche_rules.py).

* The largest generalized eigenvalue of given (A, B) pairs matches a dense
  f64 eigen-solve: random SPD B with PSD A of every rank (0..24), clustered
  and repeated top eigenvalues, regularized (production-like) B; f32 and f64.
* Semi-definite and failure cases: A = 0 gives exactly 0; a singular,
  indefinite or NaN B fails (negative or NaN result).
* On real boundary elements (Gauss path, flat QP arrays; sub-cell path,
  chunked QP arrays) the kernel matches a PyTorch reference that assembles
  the two 24x24 matrices from the same QP data and solves densely in f64.
* A failing element falls back to the heuristic value and is counted.
* beta does not depend on u; the retired update_beta_per_newton option is
  dropped from params with one log line.
* beta needs O(n_boundary) device memory, independent of the QP count.

Run with:
    conda activate mechfoundry-warp117
    cd src/warp_wrapper && python -m pytest tests/test_nitsche_rules_beta.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = ROOT_DIR.parent.parent
for _p in (str(ROOT_DIR), str(REPO_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import warp as wp  # noqa: E402

wp.init()

from core import nitsche_rules as nb  # noqa: E402
from core import nitsche_rules as nf  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
DEV = "cuda:0" if HAS_CUDA else "cpu"

try:
    import trimesh  # noqa: F401
    from src.triposg_wrapper import trimesh_sdf

    HAS_TRIMESH = True
except Exception:  # pragma: no cover
    HAS_TRIMESH = False

CONFIG = "configs.config_nitsche_example"
_OVERRIDES = dict(
    relative_tol=1e-5, absolute_tol=1e-6, max_iter=30, linear_solver="cg",
    cg_backend_assembled="amgx", ew_enabled=False, line_search_enabled=False,
    load_steps=1, async_io=False, output_per_step=0,
)


# ---------------------------------------------------------------------------
# Matrix pairs
# ---------------------------------------------------------------------------


def _dense_lmax(A, B):
    """lambda_max(A, B) by Cholesky + dense symmetric eigen-solve, f64."""
    A = torch.as_tensor(A, dtype=torch.float64)
    B = torch.as_tensor(B, dtype=torch.float64)
    L = torch.linalg.cholesky(B)
    C = torch.linalg.solve_triangular(L, A, upper=False)
    C = torch.linalg.solve_triangular(L, C.mT, upper=False).mT
    return torch.linalg.eigvalsh(0.5 * (C + C.mT))[:, -1].numpy()


def _pair_lmax(A, B, scalar, device=DEV):
    npd = np.float64 if scalar == wp.float64 else np.float32
    a = wp.array(np.ascontiguousarray(A, dtype=npd), dtype=scalar, device=device)
    b = wp.array(np.ascontiguousarray(B, dtype=npd), dtype=scalar, device=device)
    out = wp.zeros(A.shape[0], dtype=scalar, device=device)
    wp.launch(nb.pair_kernel(scalar), dim=A.shape[0], inputs=[a, b, out], device=device)
    return out.numpy().astype(np.float64)


def _random_pairs(n, seed=0, regularize=False):
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, 24, 24))
    B = M @ M.transpose(0, 2, 1) + 0.1 * np.eye(24)
    if regularize:  # the kernel's production regularization: + tr(B)/24 I
        B = B + np.trace(B, axis1=1, axis2=2)[:, None, None] / 24.0 * np.eye(24)
    A = np.zeros((n, 24, 24))
    for i in range(n):
        r = i % 25  # every rank 0..24
        T = rng.standard_normal((24, r)) * 10.0 ** rng.uniform(-3, 3)
        A[i] = T @ T.T
        if i % 5 == 4:  # clustered / repeated top eigenvalues
            Qm, _ = np.linalg.qr(rng.standard_normal((24, 24)))
            ev = np.sort(rng.uniform(0.0, 1.0, 24))
            ev[-3:] = 1.0 + np.array([0.0, 1e-12 * (i % 2), 1e-6])
            A[i] = (Qm * ev) @ Qm.T
    return A, B


@pytest.mark.parametrize("scalar", [wp.float64, wp.float32])
@pytest.mark.parametrize("regularize", [False, True])
def test_pair_kernel_matches_dense_eigensolve(scalar, regularize):
    A, B = _random_pairs(300, seed=1 + int(regularize), regularize=regularize)
    ref = _dense_lmax(A, B)
    got = _pair_lmax(A, B, scalar)
    zero = ref == 0.0
    assert zero.sum() == 12  # the rank-0 cases
    assert np.all(got[zero] == 0.0)
    rel = np.abs(got - ref)[~zero] / np.abs(ref[~zero])
    if scalar == wp.float64:
        tol = 1e-12
    else:
        # cond(B) reaches ~1e3 without regularization; torch's own f32 solve
        # is off by 2.3e-5 there.  Regularized B (cond <= 26): ~1e-6.
        tol = 5e-6 if regularize else 1e-4
    assert rel.max() < tol, rel.max()


@pytest.mark.parametrize("scalar", [wp.float64, wp.float32])
def test_pair_kernel_semidefinite_and_failures(scalar):
    rng = np.random.default_rng(3)
    M = rng.standard_normal((4, 24, 24))
    B = M @ M.transpose(0, 2, 1) + np.eye(24)
    A = np.zeros((4, 24, 24))
    v = rng.standard_normal(24)
    A[1] = np.outer(v, v)  # rank 1: lambda = v^T B^-1 v
    A[2] = np.outer(v, v)
    A[3] = np.outer(v, v)
    B[2] = np.diag(np.r_[np.ones(23), 0.0])  # singular
    B[3] = np.diag(np.r_[np.ones(23), -1.0])  # indefinite
    got = _pair_lmax(A, B, scalar)
    assert got[0] == 0.0
    ref1 = float(v @ np.linalg.solve(B[1], v))
    assert abs(got[1] - ref1) <= (1e-12 if scalar == wp.float64 else 1e-5) * ref1
    assert got[2] < 0.0 and got[3] < 0.0  # Cholesky failure
    B[1, 5, 5] = np.nan
    got = _pair_lmax(A, B, scalar)
    assert not (got[1] >= 0.0)


# ---------------------------------------------------------------------------
# Real elements
# ---------------------------------------------------------------------------


def _reference_matrices(s):
    """The regularized LHS/RHS of every boundary element, (B, 24, 24) f64 each,
    from the solver's QP data: the batched PyTorch formulation the kernel
    replaced, in f64."""
    mu = float(s.mu)
    lam = float(s.kappa) - 2.0 * mu / 3.0
    npt = float(s.params.get("nitsche_phi_threshold", s.params.get("phi_floor", 1e-4)))
    bidx = s._boundary_elem_indices.long()
    B = bidx.numel()
    _, h_e, _, _ = nf.element_sizes(
        s._prev_octree_nodes, s._prev_octree_elements[bidx], h_fine=s._min_element_size
    )
    reg_floor = (lam + 2.0 * mu) * nf.beta_h(h_e).to(s.device).double() * 1e-6
    t = lambda a: (wp.to_torch(a) if isinstance(a, wp.array) else a).double()  # noqa: E731
    if getattr(s, "_nitsche_chunks", None):
        groups = [(c.boundary_local_indices.long(), c.qp_per_cell,
                   torch.arange(c.n_elements, device=s.device), c.qp_parent_ref,
                   c.qp_active_wp, c.qp_weights_flat, c.phi_qp, c.grad_phi_qp,
                   c.grad_phi_mag_qp) for c in s._nitsche_chunks]
    else:
        loc = torch.arange(B, device=s.device) if s._boundary_only_qps else bidx
        groups = [(torch.arange(B, device=s.device), s._qp_per_cell, loc,
                   s._qp_parent_ref_wp, s._qp_active_wp, s._qp_weights_flat_wp,
                   s._phi_qp, s._grad_phi_qp, s._grad_phi_mag_qp)]
    LHS = torch.zeros(B, 24, 24, dtype=torch.float64)
    RHS = torch.zeros(B, 24, 24, dtype=torch.float64)
    cx = torch.tensor([0, 1, 1, 0, 0, 1, 1, 0.0], dtype=torch.float64, device=s.device)
    cy = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1.0], dtype=torch.float64, device=s.device)
    cz = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1.0], dtype=torch.float64, device=s.device)
    I3 = torch.eye(3, dtype=torch.float64, device=s.device)
    for oidx, Q, loc, ref, act, w, phi, gphi, gpm in groups:
        qf = (loc[:, None] * Q + torch.arange(Q, device=s.device)[None]).reshape(-1)
        n = oidx.numel()
        r = t(ref).reshape(-1, 3)[qf].reshape(n, Q, 1, 3)
        a_ = (t(act).reshape(-1)[qf].reshape(n, Q) > 0).double()
        w_ = t(w).reshape(-1)[qf].reshape(n, Q)
        ph = t(phi).reshape(-1)[qf].reshape(n, Q)
        gp = t(gphi).reshape(-1, 3)[qf].reshape(n, Q, 3)
        gm = t(gpm).reshape(-1)[qf].reshape(n, Q)
        X = s._prev_octree_nodes.double()[s._prev_octree_elements[bidx[oidx]].long()]
        fx = cx * r[..., 0] + (1 - cx) * (1 - r[..., 0])
        fy = cy * r[..., 1] + (1 - cy) * (1 - r[..., 1])
        fz = cz * r[..., 2] + (1 - cz) * (1 - r[..., 2])
        D = torch.stack([(2 * cx - 1) * fy * fz, fx * (2 * cy - 1) * fz,
                         fx * fy * (2 * cz - 1)], dim=-1)  # (n, Q, 8, 3)
        J = torch.einsum("bni,bqnj->bqij", X, D)
        G = torch.einsum("bqij,bqnj->bqni", torch.linalg.inv(J).mT, D)
        detJ = torch.linalg.det(J)
        nh = gp / gm.clamp(min=1e-12)[..., None]
        wl = (w_ * detJ * gm * a_ * (ph > npt).double()).clamp(min=0)
        wr = (w_ * detJ * ph * a_).clamp(min=0)
        an = torch.einsum("bqni,bqi->bqn", G, nh)
        T = (mu * an[..., None, None] * I3 + mu * nh[:, :, None, :, None] * G[:, :, :, None, :]
             + lam * G[..., None] * nh[:, :, None, None, :])  # (b, q, n, d, i)
        lhs = torch.einsum("bq,bqndi,bqmei->bndme", wl, T, T).reshape(n, 24, 24)
        S = torch.einsum("bq,bqni,bqmi->bnm", wr, G, G)
        rhs = (mu * S[:, :, None, :, None] * I3[None, None, :, None, :]
               + mu * torch.einsum("bq,bqne,bqmd->bndme", wr, G, G)
               + lam * torch.einsum("bq,bqnd,bqme->bndme", wr, G, G)).reshape(n, 24, 24)
        tr = rhs.diagonal(dim1=1, dim2=2).sum(1)
        reg = torch.maximum(tr.abs() / 24.0, reg_floor[oidx])
        rhs = rhs + reg[:, None, None] * torch.eye(24, dtype=torch.float64, device=s.device)
        LHS[oidx.cpu()] = lhs.cpu()
        RHS[oidx.cpu()] = rhs.cpu()
    return LHS, RHS


def _reference_lambda(s):
    return torch.as_tensor(_dense_lmax(*_reference_matrices(s)))


def _kernel_lambda(s, scalar):
    mu = float(s.mu)
    lam = float(s.kappa) - 2.0 * mu / 3.0
    bidx = s._boundary_elem_indices.long()
    _, h_e, _, _ = nf.element_sizes(
        s._prev_octree_nodes, s._prev_octree_elements[bidx], h_fine=s._min_element_size
    )
    reg_floor = ((lam + 2.0 * mu) * nf.beta_h(h_e).to(s.device) * 1e-6).double().contiguous()
    return s._eigenvalue_beta_kernel(scalar, reg_floor, mu, lam).double().cpu()


def _sphere_solver(tmp, subcell, f64):
    import trimesh as tm
    from core.nitsche_field import NitscheNeoHookean

    mesh = tm.creation.icosphere(subdivisions=3, radius=0.5)
    oc = trimesh_sdf.trimesh_to_octree(mesh, bounds=(-1,) * 3 + (1,) * 3, init_octree_depth=3,
                                       octree_depth=4, domain_length=2.0, device="cuda")
    params = {
        "output_root": tmp, "octree_mesh": oc, "phase_field_epsilon": 0.25 * 2.0 / 16,
        "dirichlet_bcs_dict": {(lambda x, y, z: z < -0.4): 0.0},
        "neumann_bcs_dict": {(lambda x, y, z: z > 0.4): (0.0, 0.0, -0.02)},
        "use_mixed_precision": f64, "trim_exterior": True,
        **_OVERRIDES,
    }
    if subcell:
        params["geometric_func"] = trimesh_sdf.make_trimesh_geometric_func(mesh, device="cuda")
        params["_force_chunked"] = True
    return NitscheNeoHookean(CONFIG, override_params=params)


@gpu
@pytest.mark.skipif(not HAS_TRIMESH, reason="trimesh not available")
@pytest.mark.parametrize("subcell", [False, True])
@pytest.mark.parametrize("f64", [False, True])
def test_kernel_matches_reference_on_real_elements(tmp_path, subcell, f64):
    s = _sphere_solver(str(tmp_path), subcell, f64)
    assert bool(getattr(s, "_nitsche_chunks", None)) == subcell
    ref = _reference_lambda(s)
    assert ref.numel() > 100 and (ref > 0).sum() > 50
    scale = ref.abs().clamp_min(1e-300)
    got64 = _kernel_lambda(s, wp.float64)
    assert ((got64 - ref).abs() / scale).max() < 1e-10
    assert torch.equal(got64 == 0, ref == 0)
    got32 = _kernel_lambda(s, wp.float32)
    assert ((got32 - ref).abs() / scale).max() < 1e-4
    # What the solver stored: the precision it runs in, then safety factor and floor.
    sf = float(s.params.get("beta_safety_factor", 5.0))
    stored = s._beta_element[s._boundary_elem_indices.long()].double().cpu()
    lam_run = got64 if f64 else got32
    assert torch.all(stored >= sf * lam_run.float().double() * (1 - 1e-6))


@gpu
@pytest.mark.skipif(not HAS_TRIMESH, reason="trimesh not available")
def test_failed_element_retries_then_falls_back(tmp_path, monkeypatch):
    """A NaN in an element's QP data fails it in f32 and in the f64 retry; it
    then gets the heuristic value, and the count is logged."""
    s = _sphere_solver(str(tmp_path), False, False)
    calls = []
    orig = type(s)._eigenvalue_beta_kernel

    def spy(self, scalar, *a, **k):
        calls.append((scalar, k.get("only")))
        return orig(self, scalar, *a, **k)

    monkeypatch.setattr(type(s), "_eigenvalue_beta_kernel", spy)
    logs = []
    monkeypatch.setattr(s, "log", lambda m, *a, **k: logs.append(str(m)))
    bidx = s._boundary_elem_indices.long()
    k = 7
    gpm = wp.to_torch(s._grad_phi_mag_qp)
    Q = s._qp_per_cell
    q0 = (k if s._boundary_only_qps else int(bidx[k])) * Q
    gpm[q0 + 2] = float("nan")
    s._compute_stabilization_beta()
    assert [c[0] for c in calls] == [wp.float32, wp.float64]
    assert int(calls[1][1].sum()) == 1 and bool(calls[1][1][k])
    assert any(m.strip().startswith("1/") and "heuristic beta_fallback" in m for m in logs)
    _, h_e, _, _ = nf.element_sizes(
        s._prev_octree_nodes, s._prev_octree_elements[bidx], h_fine=s._min_element_size
    )
    stiff = float(s.kappa) + 4.0 * float(s.mu) / 3.0
    fb = 20.0 * stiff / float(nf.beta_h(h_e)[k]) * float(s.params.get("beta_safety_factor", 5.0))
    assert abs(float(s._beta_element[bidx[k]]) - fb) <= 1e-5 * fb


@gpu
@pytest.mark.skipif(not HAS_TRIMESH, reason="trimesh not available")
def test_beta_does_not_depend_on_u(tmp_path):
    s = _sphere_solver(str(tmp_path), False, True)
    b0 = s._beta_element.clone()
    s.u.dof_values.fill_(0.01)
    s._compute_stabilization_beta()
    assert torch.equal(s._beta_element, b0)


def test_retired_update_beta_per_newton_is_ignored(monkeypatch):
    """A saved config that still sets the retired option builds; the key is
    dropped from params and logged once per process."""
    from core import abstract_field as af
    from core.utils import dotdict

    monkeypatch.setattr(af, "_retired_params_logged", set())
    lines = []
    for _ in range(2):
        p = dotdict(update_beta_per_newton=True, E=1.0)
        af._drop_retired_params(p, lines.append)
        assert "update_beta_per_newton" not in p and p.E == 1.0
    assert len(lines) == 1 and "update_beta_per_newton" in lines[0]


@gpu
@pytest.mark.skipif(not HAS_TRIMESH, reason="trimesh not available")
def test_beta_memory_is_per_element(tmp_path):
    """beta allocates O(n_boundary) device memory, whatever the QP count (the
    batched solver needed ~600 numbers per QP and a memory budget)."""
    s = _sphere_solver(str(tmp_path), True, True)
    torch.cuda.synchronize()
    a0 = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    s._compute_stabilization_beta()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - a0
    B = s._boundary_elem_indices.numel()
    beta_qp = sum(c.n_elements * c.qp_per_cell for c in s._nitsche_chunks) * 4
    n_qp = sum(c.n_elements * c.qp_per_cell for c in s._nitsche_chunks)
    assert n_qp > 20 * B  # sub-cell QPs: the old working set would dominate
    assert peak <= 2 * beta_qp + 256 * B + 2**20, (peak, B, beta_qp)
