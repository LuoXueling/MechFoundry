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


def test_fallback_cache_is_lazy_and_does_not_hold_the_mesh_cache(tmp_path):
    """The GMG cache's fallback solve cache is chosen when the fallback first
    runs (choosing imports JAX), by a function that holds the two solve caches
    but not the mesh cache: the mesh cache holds the GMG cache, so a reference
    back would keep a replaced mesh alive until Python's full collection."""
    s, _ = _solve(tmp_path, "gmg", False)
    mc = s._mesh_cache
    fb = _gmg_used(s)["fallback_cache"]
    assert callable(fb)  # GMG never fell back: not resolved
    held = [c.cell_contents for c in fb.__closure__ or ()]
    assert all(x is not mc for x in held)
    assert any(x is mc["step_solve_cache"] for x in held)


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


def _keyed_sphere(depth=4, init_depth=2):
    """The sphere of ``_field`` as a keyed dictionary: ``CutSpec.legacy()``
    applied to the extractor's output, so it carries ``octree_cut``."""
    from core.octree_cut import CutSpec, LatticeFrame
    from core.octree_hierarchy import hierarchical_extraction
    from tests.test_nitsche_rules_energy import _sphere

    h = 2.0 / 2**depth
    grid, anchors = hierarchical_extraction(
        geometric_func=_sphere, init_octree_depth=init_depth, octree_depth=depth, device="cpu",
        sdf_truncation=2.5 * h,
    )
    src = {"grid_sdf": grid, "existing_anchors": anchors, "frame": LatticeFrame.centered_cube(2.0, depth).to_dict()}
    return CutSpec.legacy().apply_to(src, position_mode="f32", sdf_key="sdf"), h


@pytest.mark.parametrize("trim", [False, True])
def test_gmg_uses_the_mesh_dictionarys_cut(tmp_path, trim, monkeypatch):
    """A mesh dictionary that carries its own cut (``octree_cut``, kept
    through trimming) gives GMG its set-up cut; the solve equals the one
    on the same mesh with the cut recovered from the positions."""
    import core.gmg as gmg_mod
    from core.nitsche_field import NitscheNeoHookean
    from core.octree_cut import OctreeCut, referenced_cut

    seen = []

    def spy(d):
        c = referenced_cut(d)
        seen.append(c)
        return c

    monkeypatch.setattr(gmg_mod, "referenced_cut", spy)
    keyed, h = _keyed_sphere()
    plain = {k: v for k, v in keyed.items() if k != "octree_cut"}
    out = []
    for i, mesh in enumerate((keyed, plain)):
        params = dict(
            output_root=str(tmp_path / str(i)), device="cpu", octree_mesh=mesh, phase_field_epsilon=0.5 * h,
            dirichlet_bcs_dict={lambda x, y, z: x < -0.3: 0.0},
            neumann_bcs_dict={lambda x, y, z: x > 0.3: (0.0, -0.05, 0.0)},
            use_mixed_precision=True, tangent_f64=True, cg_backend_assembled="gmg", async_io=False,
            output_per_step=0, trim_exterior=trim, gmg_options={"coarse_max_dofs": 200}, **_SOLVE,
        )
        s = NitscheNeoHookean("configs.config_nitsche_example", override_params=params)
        s.forward()
        _gmg_used(s)
        out.append(s.u.dof_values.numpy().copy())
        if i == 0:
            om = s.params.octree_mesh
            ref = referenced_cut(om)
            assert ref is not None and ref.n_nodes == s.space.node_count()
            rec = OctreeCut.from_octree_dict(om)
            for k in ("node_keys", "elements", "elem_level", "elem_code", "edge_hanging", "face_hanging"):
                assert torch.equal(getattr(ref, k).long().cpu(), getattr(rec, k).long().cpu()), k
    assert seen and seen[0] is not None and seen[-1] is None
    assert np.array_equal(out[0], out[1])
