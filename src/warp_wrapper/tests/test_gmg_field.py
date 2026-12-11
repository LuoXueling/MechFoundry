"""cg_backend_assembled="gmg" in the Newton loop and the adjoint (stage C5b).

CPU only (Warp "cpu" device, double precision), on the diffuse-Nitsche sphere
of ``test_nitsche_rules_energy.py`` at depth 4, trimmed and untrimmed:

* the forward solution equals the native-CG solution, GMG actually ran and
  did not fall back;
* the adjoint (tape pass, hierarchy handed to the adjoint explicitly) gives
  the same adjoint solution as native CG.

Run with:
    conda activate mechfoundry-warp117 && cd src/warp_wrapper
    CUDA_VISIBLE_DEVICES="" pytest tests/test_gmg_field.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import warp as wp

WRAPPER_ROOT = Path(__file__).resolve().parent.parent
if str(WRAPPER_ROOT) not in sys.path:
    sys.path.insert(0, str(WRAPPER_ROOT))

from tests.test_nitsche_rules_energy import _field  # noqa: E402

wp.init()

_SOLVE = dict(relative_tol=1e-5, absolute_tol=1e-14, max_iter=20, ew_enabled=False, load_steps=1)
# (native CG stops on an absolute 1e-8 residual, so Newton stalls near 3e-6 here)


@wp.kernel
def _dot_vec3d(u: wp.array(dtype=wp.vec3d), w: wp.array(dtype=wp.vec3d), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    wp.atomic_add(out, 0, wp.dot(u[i], w[i]))


def _solve(tmp, backend, trim, tape=False, shape="sphere"):
    s = _field(tmp, shape, depth=4, init_depth=2, cg_backend_assembled=backend,
               trim_exterior=trim, gmg_options={"coarse_max_dofs": 200}, **_SOLVE)
    if not tape:
        s.forward()
        return s, None
    # A plain NitscheNeoHookean keeps e = 1; the tape pass reads e as the
    # SDF, so copy the SDF in first (as ShapeOpt holds it).
    e = wp.to_torch(s.e.dof_values)
    e.copy_(s._sdf_nodal.to(e.dtype).reshape(e.shape))
    s.e.dof_values.requires_grad = True
    t = wp.Tape()
    s.step(tape=t)
    n = s.space.node_count()
    g = torch.Generator().manual_seed(0)
    w = wp.from_torch(torch.randn(n, 3, generator=g, dtype=torch.float64), dtype=wp.vec3d)
    loss = wp.zeros(1, dtype=wp.float64, requires_grad=True, device=s.device)
    with t:
        wp.launch(_dot_vec3d, dim=n, inputs=[s.u.dof_values, w], outputs=[loss], device=s.device)
    t.backward(loss=loss)
    return s, wp.to_torch(s.e.dof_values.grad).detach().clone()


def _gmg_used(s):
    c = s._mesh_cache.get("gmg_cache")
    assert c is not None and c["disabled"] is None, c and c["disabled"]
    assert c["history"] and all(h.get("converged") for h in c["history"]), c["history"]
    return c


@pytest.mark.parametrize("trim", [False, True])
def test_forward_matches_native(tmp_path, trim):
    s_n, _ = _solve(tmp_path / "n", "native", trim)
    s_g, _ = _solve(tmp_path / "g", "gmg", trim)
    c = _gmg_used(s_g)
    assert len(c["hierarchy"].levels) >= 2
    u_n, u_g = s_n.u.dof_values.numpy(), s_g.u.dof_values.numpy()
    assert np.abs(u_g - u_n).max() <= 1e-6 * np.abs(u_n).max()
    assert abs(s_g.newton_iterations - s_n.newton_iterations) <= 1


def test_adjoint_solution_matches_native(tmp_path, monkeypatch):
    """The adjoint solve (the last linear solve of a taped step) with GMG
    equals native CG's, on the trimmed sphere, with no fallback."""
    import core.abstract_field as af

    orig = af.solve_linear_system
    out = {}

    def spy(K, b, **kw):
        x = orig(K, b, **kw)
        out["last"] = (x.numpy().copy(), b.numpy().copy())
        return x

    monkeypatch.setattr(af, "solve_linear_system", spy)
    _solve(tmp_path / "n", "native", True, tape=True)
    lam_n, b_n = out["last"]
    s_g, _ = _solve(tmp_path / "g", "gmg", True, tape=True)
    lam_g, b_g = out["last"]
    c = _gmg_used(s_g)
    # the adjoint loaded the tape pass's tangent and solved with GMG
    assert c.get("adjoint_values_of") == c.get("values_of") == c["update_count"]
    assert np.abs(b_g).max() > 0 and np.abs(b_g - b_n).max() <= 1e-6 * np.abs(b_n).max()
    assert np.abs(lam_g - lam_n).max() <= 1e-4 * np.abs(lam_n).max()
