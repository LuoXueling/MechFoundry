"""Values-only Newton residual (core/fast_assembly.py ``ValuesOnlyResidual``, stage C8b).

The values-only residual evaluates the volume and Nitsche integrands once per
quadrature point in its own kernels, so these tests pin it to the
``fem.integrate`` path it replaces (still the fallback):

* vector parity against ``fem.integrate`` on hanging-node octree meshes at a
  non-zero displacement, with Dirichlet (non-zero u_bar), Neumann and body
  loads, in single and mixed precision, on the GPU and on the CPU;
* two evaluations agree bit for bit (no atomics);
* a per-node term added through ``_add_nodal_residual`` keeps the
  values-only path;
* a forward solve takes the same Newton iterations to the same answer;
* tape passes and unsupported configurations fall back to ``fem.integrate``.

The tangent's own parity and finite-difference tests
(test_values_only_assembly.py) now difference this residual.

Run with:
    conda activate mechfoundry-warp117
    cd src/warp_wrapper && python -m pytest tests/test_values_only_residual.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import warp as wp

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tests.test_nitsche import HAS_TRIMESH  # noqa: E402
from tests.test_octree_mesh import make_uniform_hex_mesh  # noqa: E402

wp.init()

CONFIG = "configs.config_nitsche_example"
HAS_CUDA = wp.get_cuda_device_count() > 0

# Agreement with fem.integrate, relative L2 over all DOFs at a generic u.
# The two paths group the per-point sums differently (one pass over volume +
# Nitsche, the symmetry term contracted once per point), so they agree to the
# rounding of the scalar type, not bit for bit.
TOL_F64 = 1e-12
TOL_F32 = 2e-6

pytestmark = pytest.mark.skipif(not HAS_TRIMESH, reason="trimesh not available")

DEVICES = [
    pytest.param("cuda", marks=pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")),
    "cpu",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _sphere_octree(device, depth=5):
    import trimesh

    from tests.test_nitsche import trimesh_sdf

    mesh = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    gen = trimesh_sdf.trimesh_to_octree(
        mesh,
        bounds=(-1.0, -1.0, -1.0, 1.0, 1.0, 1.0),
        init_octree_depth=3,
        octree_depth=depth,
        domain_length=2.0,
        device="cuda" if HAS_CUDA else "cpu",
    )
    oct_ = {
        "nodes": gen["nodes"].to(torch.float32).to(device),
        "elements": gen["elements"].long().to(device),
        "sdf": gen["node_sdf"].to(torch.float32).to(device),
        "domain_length": 2.0,
    }
    for k in ("edge_hanging", "face_hanging"):
        if k in gen:
            oct_[k] = gen[k].to(device)
    assert len(oct_.get("edge_hanging", [])) + len(oct_.get("face_hanging", [])) > 0
    return oct_


_OCTREES = {}


def _octree(device):
    if device not in _OCTREES:
        _OCTREES[device] = _sphere_octree(device)
    return _OCTREES[device]


def _solver(tmp, device, **extra):
    from core.nitsche_field import NitscheNeoHookean

    params = {
        "output_root": str(tmp),
        "device": device,
        "octree_mesh": _octree(device),
        "phase_field_epsilon": 0.5 * 2.0 / 2**5,
        "trim_exterior": True,
        "dirichlet_bcs_dict": {lambda x, y, z: x < -0.35: (0.002, 0.0, -0.001)},
        "neumann_bcs_dict": {lambda x, y, z: x > 0.35: (0.0, 0.0, -0.02)},
        "B": (0.0, -0.3, 0.1),
        "relative_tol": 1e-6,
        "absolute_tol": 1e-12,
        "max_iter": 20,
        "linear_solver": "cg",
        "cg_backend_assembled": "native",
        "ew_enabled": False,
        "line_search_enabled": False,
        "load_steps": 1,
        "output_per_step": 0,
        "use_mixed_precision": False,
        "tangent_f64": False,
    }
    params.update(extra)
    s = NitscheNeoHookean(CONFIG, override_params=params)
    s._current_preprocessed_e = s.e
    return s


def _set_smooth_u(s, amp=0.02):
    x = s._mesh_cache["points"].to(torch.float64)
    u = torch.stack(
        [
            torch.sin(3.0 * x[:, 1] + 0.3),
            torch.cos(2.0 * x[:, 2] - 0.2) * x[:, 0],
            torch.sin(2.5 * x[:, 0]) + 0.5 * x[:, 1] * x[:, 2],
        ],
        dim=1,
    )
    t = torch.float64 if s.use_mixed_precision else torch.float32
    wp.copy(
        s.u.dof_values,
        wp.from_torch((amp * u).to(t).contiguous(), dtype=s.u.dof_values.dtype),
    )


def _residual(s, values_only):
    """``_evaluate_residual`` at the current u, values-only or fem.integrate."""
    import core.fast_assembly as fa

    mc = s._mesh_cache
    orig = fa.values_only_residual
    if not values_only:
        fa.values_only_residual = lambda field: None
    try:
        R = s._evaluate_residual(
            mc["domain"], mc["test"], mc["boundary"], mc["bd_test"],
            neumann_load=mc.get("neumann"), body_force=mc.get("body"),
        )
    finally:
        fa.values_only_residual = orig
    if values_only:
        assert mc.get("values_only_residual") is not None, getattr(s, "_values_only_logged", None)
    return wp.to_torch(R).clone().to(torch.float64)


def _rel(a, b):
    return float(torch.linalg.norm(a - b) / torch.linalg.norm(b))


@pytest.fixture
def tmp(tmp_path):
    return tmp_path


# ---------------------------------------------------------------------------
# Parity with fem.integrate
# ---------------------------------------------------------------------------
class TestResidualParity:
    CASES = [
        pytest.param({}, TOL_F32, id="f32"),
        pytest.param({"use_mixed_precision": True}, TOL_F64, id="mixed"),
        pytest.param({"use_mixed_precision": True, "tangent_f64": True}, TOL_F64, id="f64_tangent"),
        pytest.param({"trim_exterior": False}, TOL_F32, id="f32_untrimmed"),
        pytest.param({"use_mixed_precision": True, "trim_exterior": False}, TOL_F64,
                     id="mixed_untrimmed"),
    ]

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("extra, tol", CASES)
    def test_matches_fem_integrate(self, tmp, device, extra, tol):
        s = _solver(tmp, device, **extra)
        assert s._mesh_cache["has_cond"]
        _set_smooth_u(s)
        a = _residual(s, True)
        b = _residual(s, False)
        rel = _rel(a, b)
        print(f"[{device}] residual parity {extra}: {rel:.2e}")
        assert rel <= tol

    @pytest.mark.parametrize("device", DEVICES)
    def test_each_term_matches(self, tmp, device):
        """Each Nitsche term on its own (the others off), in mixed precision:
        a sign or weight error in one term cannot hide behind the others."""
        cases = {
            "volume only": dict(dirichlet_bcs_dict={}, neumann_bcs_dict={}, B=(0.0, 0.0, 0.0)),
            "dirichlet": dict(neumann_bcs_dict={}, B=(0.0, 0.0, 0.0)),
            "neumann": dict(dirichlet_bcs_dict={}, B=(0.0, 0.0, 0.0)),
            "body": dict(dirichlet_bcs_dict={}, neumann_bcs_dict={}),
        }
        for name, extra in cases.items():
            s = _solver(tmp / name.replace(" ", "_"), device, use_mixed_precision=True, **extra)
            _set_smooth_u(s)
            rel = _rel(_residual(s, True), _residual(s, False))
            print(f"[{device}] {name}: {rel:.2e}")
            assert rel <= TOL_F64, name

    @pytest.mark.parametrize("device", DEVICES)
    def test_load_scale(self, tmp, device):
        """u_bar, t_bar and the band body load follow current_load_scale."""
        s = _solver(tmp, device, use_mixed_precision=True)
        s.current_load_scale = 0.37
        s._scale_dirichlet_bc_values(s.current_load_scale)
        s._scale_nitsche_bc_fields()
        _set_smooth_u(s)
        assert _rel(_residual(s, True), _residual(s, False)) <= TOL_F64

    @pytest.mark.parametrize("extra", [{}, {"use_mixed_precision": True}], ids=["f32", "mixed"])
    def test_reproducible(self, tmp, extra):
        """No atomics: two evaluations agree bit for bit."""
        device = "cuda" if HAS_CUDA else "cpu"
        s = _solver(tmp, device, **extra)
        _set_smooth_u(s)
        assert torch.equal(_residual(s, True), _residual(s, True))


# ---------------------------------------------------------------------------
# Newton
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
def test_forward_same_newton_and_answer(tmp, device, monkeypatch):
    """A mixed-precision forward solve: same Newton count, same u to round-off."""
    import core.fast_assembly as fa

    calls = []
    orig = fa.ValuesOnlyResidual.assemble

    def counting(self, field):
        calls.append(1)
        return orig(self, field)

    monkeypatch.setattr(fa.ValuesOnlyResidual, "assemble", counting)
    # Tight Newton and Krylov tolerances, so both solves end at the same
    # discrete solution to round-off rather than anywhere inside rel 1e-6.
    tight = dict(use_mixed_precision=True, tangent_f64=True, relative_tol=1e-11,
                 absolute_tol=1e-14, ew_enabled=True)
    vo = _solver(tmp / "vo", device, **tight)
    vo.forward()
    assert len(calls) >= len(vo.residual_history)
    monkeypatch.setattr(fa, "values_only_residual", lambda field: None)
    ref = _solver(tmp / "ref", device, **tight)
    ref.forward()
    u_vo = wp.to_torch(vo.u.dof_values).to(torch.float64)
    u_ref = wp.to_torch(ref.u.dof_values).to(torch.float64)
    rel = float((u_vo - u_ref).abs().max() / u_ref.abs().max())
    print(f"[{device}] forward: Newton {vo.newton_iterations} vs {ref.newton_iterations}, "
          f"u rel Linf {rel:.2e}")
    assert vo.newton_iterations == ref.newton_iterations
    assert rel <= 1e-10


# ---------------------------------------------------------------------------
# Nodal terms (_add_nodal_residual)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
def test_nodal_residual_hook_keeps_values_only(tmp, device):
    """A subclass's per-node term (e.g. a lumped mass) goes through
    ``_add_nodal_residual`` on both paths and keeps the values-only residual."""
    from core.fast_assembly import unsupported_residual_reason

    s = _solver(tmp, device, use_mixed_precision=True)
    _set_smooth_u(s)
    base = _residual(s, True)
    k = 0.7
    u0 = wp.to_torch(s.u.dof_values).to(torch.float64).clone()

    def nodal(R):
        Rt = wp.to_torch(R)
        Rt += (k * wp.to_torch(s.u.dof_values)).to(Rt.dtype)

    s._add_nodal_residual = nodal
    assert unsupported_residual_reason(s) is None
    a = _residual(s, True)
    r = _residual(s, False)
    assert _rel(a, r) <= TOL_F64
    assert _rel(a - base, k * u0) <= TOL_F64


# ---------------------------------------------------------------------------
# Fallback
# ---------------------------------------------------------------------------
class TestFallback:
    def test_tape_pass_uses_fem_integrate(self, tmp, monkeypatch):
        """A taped solve: values-only on the Newton iterations, fem.integrate on
        the tape pass (its kernels are what the adjoint differentiates)."""
        import core.fast_assembly as fa

        device = "cuda" if HAS_CUDA else "cpu"
        s = _solver(tmp, device, relative_tol=1e-3)
        calls = []
        orig = fa.ValuesOnlyResidual.assemble

        def counting(self, field):
            calls.append(field._mesh_cache is s._mesh_cache)
            return orig(self, field)

        monkeypatch.setattr(fa.ValuesOnlyResidual, "assemble", counting)
        integrate_on_tape = []
        orig_add = type(s)._add_to_residual

        def add(self, R, tape=None):
            integrate_on_tape.append(tape is not None)
            return orig_add(self, R, tape=tape)

        # type(s) is NitscheNeoHookean itself, so the override check still passes.
        monkeypatch.setattr(type(s), "_add_to_residual", add)
        # A plain NitscheNeoHookean keeps e = 1; the tape pass reads e as the
        # SDF (and refuses otherwise), so copy the SDF in first, as ShapeOpt holds it.
        e = wp.to_torch(s.e.dof_values)
        e.copy_(s._sdf_nodal.to(e.dtype).reshape(e.shape))
        tape = wp.Tape()
        s.forward(tape=tape)
        assert len(calls) == len(s.residual_history)
        assert integrate_on_tape == [True]

    @pytest.mark.parametrize(
        "extra, reason",
        [
            ({"_symmetry_sign_mode": "sym_neg"}, "symmetry mode"),
            ({"sharp_volumetric": True}, "sharp_volumetric"),
        ],
    )
    def test_unsupported_nitsche_options(self, tmp, extra, reason):
        from core.fast_assembly import values_only_residual

        device = "cuda" if HAS_CUDA else "cpu"
        s = _solver(tmp, device, **extra)
        assert values_only_residual(s) is None
        assert any("residual" in m and reason in m for m in s._values_only_logged)
        assert s._mesh_cache.get("values_only_residual") is None

    def test_replaced_stress_integrand(self, tmp):
        """A subclass that installs its own residual integrand (ShapeOpt's
        hidden-phi residual does) keeps fem.integrate."""
        from core.fast_assembly import unsupported_residual_reason
        from core.shape_opt import _make_hidden_phi_residual_integrand

        device = "cuda" if HAS_CUDA else "cpu"
        s = _solver(tmp, device)
        assert unsupported_residual_reason(s) is None
        s._stress_integrand = _make_hidden_phi_residual_integrand(3, scalar_dtype=wp.float32)
        assert "_stress_integrand" in unsupported_residual_reason(s)

    def test_residual_override(self, tmp):
        from core.fast_assembly import unsupported_residual_reason
        from core.nitsche_field import NitscheNeoHookean

        class Extra(NitscheNeoHookean):
            def _add_to_residual(self, R, tape=None):
                super()._add_to_residual(R, tape=tape)

        s = _solver(tmp, "cuda" if HAS_CUDA else "cpu")
        s.__class__ = Extra
        assert "overrides _add_to_residual" in unsupported_residual_reason(s)

    def test_other_material(self, tmp):
        from core.fast_assembly import values_only_residual
        from core.neoHookean import OctreeNeoHookean

        nodes, elements = make_uniform_hex_mesh(4, 4, 4, [0, 0, 0], [1, 1, 1])
        s = OctreeNeoHookean(
            CONFIG,
            override_params={
                "output_root": str(tmp),
                "device": "cpu",
                "cg_backend_assembled": "native",
                "octree_mesh": {"nodes": nodes, "elements": elements},
                "dirichlet_bcs_dict": {
                    lambda x, y, z: torch.isclose(x, torch.zeros_like(x)): 0.0
                },
                "neumann_bcs_dict": {},
            },
        )
        assert values_only_residual(s) is None
        assert any("OctreeNeoHookean" in m for m in s._values_only_logged)


# ---------------------------------------------------------------------------
# Per-mesh state
# ---------------------------------------------------------------------------
def test_state_rebuilt_after_remesh(tmp):
    device = "cuda" if HAS_CUDA else "cpu"
    s = _solver(tmp, device, use_mixed_precision=True)
    _set_smooth_u(s)
    _residual(s, True)
    st1 = s._mesh_cache["values_only_residual"]
    s.params["octree_mesh"] = _sphere_octree(device, depth=6)
    s.params["phase_field_epsilon"] = 0.5 * 2.0 / 2**6
    s.params["dirichlet_bcs_dict"] = s._original_dirichlet_bcs_dict
    s.params["neumann_bcs_dict"] = s._original_neumann_bcs_dict
    s._build_mesh_state()
    s._current_preprocessed_e = s.e
    assert s._mesh_cache.get("values_only_residual") is None
    _set_smooth_u(s)
    rel = _rel(_residual(s, True), _residual(s, False))
    st2 = s._mesh_cache["values_only_residual"]
    assert st2 is not st1 and st2.n_elem == s.geo.cell_count() != st1.n_elem
    assert rel <= TOL_F64


def test_affine_cell_check_runs_once_per_mesh(monkeypatch):
    """The tangent pattern and the residual both check that the cells are
    parallelepipeds; the check runs once per mesh (geometry, connectivity
    and positions arrays) and still rejects a non-affine mesh."""
    import warp.fem as fem

    import core.fast_assembly as fa
    from tests.test_octree_mesh import make_uniform_hex_mesh

    def hexmesh(nodes, elements):
        return fem.Hexmesh(hex_vertex_indices=wp.array(elements, dtype=wp.int32, device="cpu"),
                           positions=wp.array(nodes, dtype=wp.vec3d, device="cpu"))

    nodes, elements = make_uniform_hex_mesh(2, 2, 2, [0.0, 0.0, 0.0], [1.0, 0.6, 0.4])
    geo = hexmesh(nodes, elements)
    conn = fa.cell_connectivity(geo)
    reads = []
    to_torch = fa.wp.to_torch
    monkeypatch.setattr(fa.wp, "to_torch", lambda a, *k, **kw: (reads.append(a), to_torch(a, *k, **kw))[1])
    fa._check_affine_cells(geo, conn)
    n_first = len(reads)
    fa._check_affine_cells(geo, conn)
    assert n_first > 0 and len(reads) == n_first
    bent = nodes.copy()
    bent[13] += (0.05, 0.0, 0.0)  # the centre node: its eight cells are no longer affine
    geo_b = hexmesh(bent, elements)
    with pytest.raises(fa.PatternError):
        fa._check_affine_cells(geo_b, fa.cell_connectivity(geo_b))
