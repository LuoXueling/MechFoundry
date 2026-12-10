"""Finite-difference checks of the Nitsche total energy and the exact tangent.

Runs on the Warp "cpu" device in double precision (``use_mixed_precision``,
``tangent_f64``) on small hanging-node octrees, at a non-zero displacement:

* energy -> residual: central differences of ``total_energy`` along d match
  R.d with an O(t^2) error;
* residual -> tangent: central differences of R match K.d for the exact
  tangent (skip_d2P=False); the skip_d2P=True tangent misses the d2P block;
* K is symmetric.

The derivation is summarised in the energy section of the ``core/nitsche_rules.py``
docstring.

Run with:
    conda activate mechfoundry-warp117 && cd src/warp_wrapper
    pytest tests/test_nitsche_rules_energy.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import warp as wp

WRAPPER_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = WRAPPER_ROOT.parent.parent
for _path in (str(WRAPPER_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from tests.test_octree_mesh import sdf2octree  # noqa: E402
from src.triposg_wrapper.hierarchical_extraction import (  # noqa: E402
    hierarchical_extraction,
)

scipy_sparse = pytest.importorskip("scipy.sparse")

wp.init()


def _sphere(p):
    return (p.norm(dim=-1, keepdim=True) - 0.5).float()


def _box(p):
    q = p.abs() - torch.tensor([0.5, 0.3, 0.3], dtype=p.dtype)
    return (
        q.clamp(min=0).norm(dim=-1, keepdim=True)
        + q.max(dim=-1, keepdim=True).values.clamp(max=0)
    ).float()


def _octree(sdf, depth, init_depth):
    h = 2.0 / 2**depth
    grid, anchors = hierarchical_extraction(
        geometric_func=sdf,
        init_octree_depth=init_depth,
        octree_depth=depth,
        device="cpu",
        sdf_truncation=2.5 * h,
    )
    nodes, _, elements, edge_h, face_h = sdf2octree(anchors, grid, 2.0)
    mesh = {
        "nodes": nodes,
        "elements": elements,
        "sdf": sdf(torch.as_tensor(nodes, dtype=torch.float32)).squeeze(-1),
    }
    if edge_h is not None and len(edge_h):
        mesh["edge_hanging"] = edge_h
    if face_h is not None and len(face_h):
        mesh["face_hanging"] = face_h
    return mesh, h


def _field(tmp, shape, depth=4, init_depth=2, **extra):
    from core.nitsche_field import NitscheNeoHookean

    sdf = _sphere if shape == "sphere" else _box
    mesh, h = _octree(sdf, depth, init_depth)
    if shape == "sphere":
        dirichlet = {lambda x, y, z: x < -0.3: 0.0}
        neumann = {lambda x, y, z: x > 0.3: (0.0, -0.05, 0.0)}
    else:
        right = lambda x, y, z: torch.isclose(x, torch.full_like(x, 0.5))  # noqa: E731
        dirichlet = {
            lambda x, y, z: torch.isclose(x, torch.full_like(x, -0.5)): 0.0,
            right: ([0], 0.05),
            lambda x, y, z: right(x, y, z) & (y > -10.0): ([1], 0.02),
        }
        neumann = {}
    params = dict(
        output_root=str(tmp),
        device="cpu",
        octree_mesh=mesh,
        phase_field_epsilon=0.5 * h,
        dirichlet_bcs_dict=dirichlet,
        neumann_bcs_dict=neumann,
        use_mixed_precision=True,
        tangent_f64=True,
        cg_backend_assembled="native",
        async_io=False,
        output_per_step=0,
    )
    params.update(extra)
    s = NitscheNeoHookean("configs.config_nitsche_example", override_params=params)
    s.current_load_scale = 1.0
    s._scale_nitsche_bc_fields()
    s._current_preprocessed_e = s.e
    return s


def _state(s, seed=0, amp=0.05):
    """A smooth non-zero displacement plus noise, and a unit direction."""
    X = s._node_positions_torch().double().cpu()
    g = torch.Generator().manual_seed(seed)
    u0 = amp * torch.stack(
        [
            torch.sin(2 * X[:, 1]) * X[:, 0],
            0.5 * X[:, 0] * X[:, 2] + 0.3 * X[:, 1] ** 2,
            torch.cos(X[:, 0]) * X[:, 2],
        ],
        1,
    )
    u0 += 1e-3 * amp * torch.randn(X.shape[0], 3, generator=g, dtype=torch.float64)
    d = torch.randn(X.shape[0], 3, generator=g, dtype=torch.float64)
    d /= d.norm()

    def at(t):
        return wp.from_torch((u0 + t * d).contiguous(), dtype=s.dtype)

    return at, d


def _scipy(K):
    off = K.offsets.numpy()
    nnz = int(off[-1])
    return scipy_sparse.bsr_matrix(
        (K.values.numpy()[:nnz], K.columns.numpy()[:nnz], off),
        shape=(3 * K.nrow, 3 * K.ncol),
    ).tocsr()


def _residual(ne, s, u):
    return wp.to_torch(ne.residual(s, u)).double().cpu()


@pytest.mark.parametrize("shape", ["sphere", "box"])
def test_energy_gradient_is_residual(tmp_path, shape):
    from core import nitsche_rules as ne

    s = _field(tmp_path, shape)
    at, d = _state(s)
    Rd = float((_residual(ne, s, at(0.0)) * d).sum())

    def err(t):
        fd = (ne.total_energy(s, at(t)) - ne.total_energy(s, at(-t))) / (2 * t)
        return abs(fd - Rd) / abs(Rd)

    e2, e3, e4 = err(1e-2), err(1e-3), err(1e-4)
    # O(t^2): a decade in t gives two decades in error until round-off.
    assert 50.0 < e2 / e3 < 200.0, (e2, e3)
    assert e4 < 1e-7, e4


@pytest.mark.parametrize("shape", ["sphere", "box"])
def test_exact_tangent_is_residual_derivative(tmp_path, shape):
    from core import nitsche_rules as ne

    s = _field(tmp_path, shape)
    at, d = _state(s)
    t = 1e-4
    fd = (_residual(ne, s, at(t)) - _residual(ne, s, at(-t))) / (2 * t)
    dn = d.numpy().reshape(-1)

    K = _scipy(ne.tangent(s, at(0.0), exact=True))
    Kd = torch.from_numpy(K @ dn).reshape(-1, 3)
    assert float((fd - Kd).norm() / fd.norm()) < 1e-8

    # Symmetric: K is the Hessian of total_energy.
    assert scipy_sparse.linalg.norm(K - K.T) < 1e-12 * scipy_sparse.linalg.norm(K)

    # skip_d2P=True drops the d2P block, so it is not dR/du at u != u_bar.
    K_skip = _scipy(ne.tangent(s, at(0.0), exact=False))
    Kd_skip = torch.from_numpy(K_skip @ dn).reshape(-1, 3)
    assert float((fd - Kd_skip).norm() / fd.norm()) > 1e-3


def test_chunked_subcell_quadrature(tmp_path, monkeypatch):
    """Sub-cell Nitsche chunks and a body force, through the same checks."""
    from core import nitsche_rules as ne

    # The sub-cell builder sizes its buffers from free VRAM; on the CPU device
    # report a fixed budget (the path is forced anyway).
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device=None: (8 << 30, 16 << 30)
    )
    s = _field(
        tmp_path,
        "box",
        geometric_func=lambda x: _box(torch.as_tensor(x)).squeeze(-1),
        _force_chunked=True,
        B=(0.0, -1.0, 0.0),
    )
    assert s._nitsche_chunks
    at, d = _state(s)
    t = 1e-4
    R0 = _residual(ne, s, at(0.0))
    fd_E = (ne.total_energy(s, at(t)) - ne.total_energy(s, at(-t))) / (2 * t)
    Rd = float((R0 * d).sum())
    assert abs(fd_E - Rd) < 1e-7 * abs(Rd)

    fd_R = (_residual(ne, s, at(t)) - _residual(ne, s, at(-t))) / (2 * t)
    K = _scipy(ne.tangent(s, at(0.0), exact=True))
    Kd = torch.from_numpy(K @ d.numpy().reshape(-1)).reshape(-1, 3)
    assert float((fd_R - Kd).norm() / fd_R.norm()) < 1e-8


def test_non_symmetric_forms_have_no_energy(tmp_path):
    from core import nitsche_rules as ne

    s = _field(tmp_path, "box", _symmetry_sign_mode="sym_neg")
    with pytest.raises(ValueError, match="symmetric"):
        ne.total_energy(s)
    # The plain energy evaluates on the default form at u = 0 with no load.
    s2 = _field(tmp_path, "sphere")
    zero = wp.zeros_like(s2.u.dof_values)
    s2.current_load_scale = 0.0
    s2._scale_nitsche_bc_fields()
    assert ne.total_energy(s2, zero) == pytest.approx(0.0, abs=1e-14)
