"""Values-only tangent assembly and Dirichlet projection (core/fast_assembly.py, stage C8).

The values-only tangent duplicates the Warp integrands in closed form, so these
tests pin it to them:

* matrix parity against ``fem.integrate`` (still the fallback path) on
  hanging-node octree meshes at a non-zero displacement, before and after
  condensation + projection, in single, mixed and float64-tangent precision;
* the values-only projection is bit-identical to ``fem.project_system_matrix``;
* K is the derivative of the residual: a central difference of R matches K d;
* unsupported configurations fall back to ``fem.integrate`` and say so;
* the per-mesh pattern is rebuilt after a remesh and reset with K.

Run with:
    conda activate mechfoundry-warp117
    cd src/warp_wrapper && python -m pytest tests/test_values_only_assembly.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import warp as wp
import warp.fem as fem
from warp.sparse import bsr_axpy, bsr_copy, bsr_mv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tests.test_nitsche import HAS_TRIMESH  # noqa: E402

if HAS_TRIMESH:
    import trimesh

    from tests.test_nitsche import trimesh_sdf

wp.init()

CONFIG = "configs.config_nitsche_example"

pytestmark = [
    pytest.mark.skipif(not HAS_TRIMESH, reason="trimesh not available"),
    pytest.mark.skipif(not wp.is_cuda_available(), reason="needs CUDA"),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _sphere_octree(init_depth=3, depth=5, radius=0.5, need_hanging=True):
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=radius)
    gen = trimesh_sdf.trimesh_to_octree(
        mesh,
        bounds=(-1.0, -1.0, -1.0, 1.0, 1.0, 1.0),
        init_octree_depth=init_depth,
        octree_depth=depth,
        domain_length=2.0,
        device="cuda",
    )
    oct_ = {
        "nodes": gen["nodes"].to(torch.float32).cuda(),
        "elements": gen["elements"].long().cuda(),
        "sdf": gen["node_sdf"].to(torch.float32).cuda(),
        "domain_length": 2.0,
    }
    for k in ("edge_hanging", "face_hanging"):
        if k in gen:
            oct_[k] = gen[k].cuda()
    if need_hanging:
        assert len(oct_.get("edge_hanging", [])) + len(oct_.get("face_hanging", [])) > 0
    return oct_


def _solver(tmp, octree, skip_d2P=True, **extra):
    """A NitscheNeoHookean on *octree*; *skip_d2P* sets ``_tangent_skip_d2P``,
    the per-iteration choice that step() makes (C9) and that the direct
    assembly calls below read."""
    from core.nitsche_field import NitscheNeoHookean

    params = {
        "output_root": tmp,
        "octree_mesh": octree,
        "phase_field_epsilon": 0.5 * 2.0 / 2**5,
        "trim_exterior": True,
        "dirichlet_bcs_dict": {lambda x, y, z: x < -0.35: 0.0},
        "neumann_bcs_dict": {lambda x, y, z: x > 0.35: (0.0, 0.0, -0.02)},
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
    # step() sets this; the direct assembly calls below need it too.
    s._current_preprocessed_e = s.e
    s._tangent_skip_d2P = bool(skip_d2P)
    return s


def _set_smooth_u(s, amp=0.02, zero_elems=None):
    """u = amp * smooth field; zero at the nodes of *zero_elems* if given."""
    x = s._mesh_cache["points"].to(torch.float64)
    u = torch.stack(
        [
            torch.sin(3.0 * x[:, 1] + 0.3),
            torch.cos(2.0 * x[:, 2] - 0.2) * x[:, 0],
            torch.sin(2.5 * x[:, 0]) + 0.5 * x[:, 1] * x[:, 2],
        ],
        dim=1,
    )
    u = amp * u
    if zero_elems is not None:
        nodes = s._prev_octree_elements[zero_elems].long().reshape(-1)
        u[nodes] = 0.0
    t = torch.float64 if s.use_mixed_precision else torch.float32
    wp.copy(s.u.dof_values, wp.from_torch(u.to(t).contiguous(), dtype=s.u.dof_values.dtype))


def _reference_tangent(s):
    """Today's assembly: volume ``fem.integrate`` + Nitsche ``_add_to_tangent`` (std pattern)."""
    mc = s._mesh_cache
    sd = s._integrand_scalar_dtype
    acc = s._tangent_accumulate_dtype()
    K = fem.integrate(
        s._tangent_integrand,
        fields={"u": s.u, "du": mc["trial"], "v": mc["test"], "e": s.e},
        values={"mu": sd(s.mu), "kappa": sd(s.kappa)},
        accumulate_dtype=acc,
        output_dtype=acc,
        quadrature=s._default_quadrature(),
        bsr_options={"prune_numerical_zeros": False},
    )
    s._add_to_tangent(K)
    return K


def _values_only(s):
    from core.fast_assembly import values_only_tangent

    vot = values_only_tangent(s)
    assert vot is not None, getattr(s, "_values_only_logged", None)
    return vot.assemble(s)


def _to_extended(K_std, K_ext):
    """Copy of K_ext's pattern holding K_std's values (fill-in zero)."""
    from core.condensation import _build_scatter_mapping, scatter_to_extended

    out = bsr_copy(K_ext)
    if K_ext is K_std:
        return bsr_copy(K_std)
    mapping, nnz = _build_scatter_mapping(K_std, out)
    scatter_to_extended(K_std, out, mapping, nnz, out.device)
    return out


def _keys_and_values(K):
    nnz = K.nnz_sync()
    off = wp.to_torch(K.offsets).to(torch.int64)
    rows = torch.repeat_interleave(
        torch.arange(K.nrow, device=off.device), off[1 : K.nrow + 1] - off[: K.nrow]
    )
    cols = wp.to_torch(K.columns)[: rows.shape[0]].to(torch.int64)
    vals = wp.to_torch(K.values)[: rows.shape[0]].to(torch.float64)
    return rows * K.ncol + cols, vals


def _rel_diff(A, B):
    ka, va = _keys_and_values(A)
    kb, vb = _keys_and_values(B)
    assert torch.equal(ka, kb), "patterns differ"
    return float(torch.linalg.norm(va - vb) / torch.linalg.norm(vb))


def _condense_project(s, K):
    from core.condensation import condense_bsr_inplace
    from core.fast_assembly import project_system_matrix_values_only

    K = bsr_copy(K)
    if s._mesh_cache["has_cond"]:
        condense_bsr_inplace(K, s._constraint_groups, s.device)
    fem.normalize_dirichlet_projector(s.bd_matrix)
    project_system_matrix_values_only(K, s.bd_matrix, {})
    return K


def _parity(s):
    """(before, after) relative Frobenius differences, values-only vs fem.integrate."""
    _set_smooth_u(s)
    K_vo = bsr_copy(_values_only(s))
    K_ref = _to_extended(_reference_tangent(s), s._mesh_cache["tangent_pattern"].target)
    before = _rel_diff(K_vo, K_ref)
    after = _rel_diff(_condense_project(s, K_vo), _condense_project(s, K_ref))
    return before, after


@pytest.fixture(scope="module")
def octree():
    return _sphere_octree()


@pytest.fixture
def tmp(tmp_path):
    return str(tmp_path)


# ---------------------------------------------------------------------------
# Matrix parity
# ---------------------------------------------------------------------------
class TestTangentParity:
    """Both skip_d2P values: True the Gauss-Newton tangent, False the exact Hessian.

    The skip_d2P=False cases use a non-zero Dirichlet value, so that the d2P
    term's g = psi_D (.) (u - u_bar) has a non-zero u_bar.
    """

    D2P = [
        pytest.param({}, id="skip_d2P"),
        pytest.param(
            {"skip_d2P": False, "dirichlet_bcs_dict": {lambda x, y, z: x < -0.35: (0.002, 0.0, -0.001)}},
            id="exact_d2P",
        ),
    ]

    @pytest.mark.parametrize("d2p", D2P)
    def test_single_precision(self, tmp, octree, d2p):
        s = _solver(tmp, octree, **d2p)
        assert s._mesh_cache["has_cond"]
        before, after = _parity(s)
        print(f"f32 parity {d2p.get('skip_d2P', True)}: before {before:.2e}, after {after:.2e}")
        assert before <= 2e-6
        assert after <= 1e-6

    @pytest.mark.parametrize("d2p", D2P)
    def test_mixed_precision(self, tmp, octree, d2p):
        s = _solver(tmp, octree, use_mixed_precision=True, **d2p)
        before, after = _parity(s)
        print(f"mixed parity {d2p.get('skip_d2P', True)}: before {before:.2e}, after {after:.2e}")
        assert before <= 2e-6
        assert after <= 1e-6

    @pytest.mark.parametrize("d2p", D2P)
    def test_double_tangent(self, tmp, octree, d2p):
        s = _solver(tmp, octree, use_mixed_precision=True, tangent_f64=True, **d2p)
        before, after = _parity(s)
        print(f"f64 parity {d2p.get('skip_d2P', True)}: before {before:.2e}, after {after:.2e}")
        assert before <= 1e-12
        assert after <= 1e-12

    def test_skip_d2P_switches_per_call(self, tmp, octree):
        """One assembler, the flag flipped between calls (the hybrid Newton rule)."""
        from core.fast_assembly import values_only_tangent

        s = _solver(tmp, octree, use_mixed_precision=True, tangent_f64=True)
        _set_smooth_u(s)
        vot = values_only_tangent(s)
        target = s._mesh_cache["tangent_pattern"].target
        out = {}
        for skip in (False, True, False):
            K = bsr_copy(vot.assemble(s, skip_d2P=skip))
            s._tangent_skip_d2P = skip
            K_ref = _to_extended(_reference_tangent(s), target)
            out.setdefault(skip, []).append(_rel_diff(K, K_ref))
        print(f"per-call switch: {out}")
        assert max(max(v) for v in out.values()) <= 1e-12
        # the d2P term is really there
        K_exact = bsr_copy(vot.assemble(s, skip_d2P=False))
        K_gn = bsr_copy(vot.assemble(s, skip_d2P=True))
        assert _rel_diff(K_exact, K_gn) > 1e-8

    @pytest.mark.parametrize("extra", [{}, {"use_mixed_precision": True, "skip_d2P": False}],
                             ids=["f32", "mixed_exact_d2P"])
    def test_reproducible_and_symmetric(self, tmp, octree, extra):
        """No atomics: two assemblies agree bit for bit, and K equals K^T exactly."""
        s = _solver(tmp, octree, **extra)
        _set_smooth_u(s)
        A = bsr_copy(_values_only(s))
        B = bsr_copy(_values_only(s))
        ka, va = _keys_and_values(A)
        kb, vb = _keys_and_values(B)
        assert torch.equal(ka, kb) and torch.equal(va, vb)
        n = A.nrow
        rows, cols = ka // n, ka % n
        order = torch.argsort(cols * n + rows)  # position of each block's transpose
        assert torch.equal(ka[order], cols * n + rows)
        assert torch.equal(va[order], va.transpose(1, 2))

    def test_double_tangent_single_kinematics(self, tmp, octree):
        """tangent_f64 without mixed precision: f32 kinematics, f64 K.

        fem.integrate contracts each QP value in f32 and accumulates in f64;
        the values-only kernel contracts in f64, so they differ at f32 rounding.
        """
        s = _solver(tmp, octree, tangent_f64=True)
        before, after = _parity(s)
        print(f"f32-kinematics/f64-K parity: before {before:.2e}, after {after:.2e}")
        assert before <= 2e-6
        assert after <= 1e-6

    def test_untrimmed_with_box_dirichlet(self, tmp, octree):
        """Exterior (phi-floor) elements and hard Dirichlet rows on the box faces."""
        s = _solver(tmp, octree, trim_exterior=False)
        before, after = _parity(s)
        print(f"untrimmed parity: before {before:.2e}, after {after:.2e}")
        assert before <= 2e-6
        assert after <= 1e-6

    def test_pattern_matches_fem_integrate(self, tmp, octree):
        """The connectivity-built pattern equals today's (fem.integrate + extension)."""
        from core.condensation import extend_bsr_pattern

        s = _solver(tmp, octree)
        _set_smooth_u(s)
        target = _values_only(s)
        K = _reference_tangent(s)
        K_ext, _, _ = extend_bsr_pattern(K, s._constraint_groups, K.values.dtype, s.device)
        ka, _ = _keys_and_values(target)
        kb, _ = _keys_and_values(K_ext)
        assert torch.equal(ka, kb)


class TestCornerProducts:
    """The element kernel on the corner kernel's products gives element_kernel's
    blocks bit for bit: Nitsche (Dirichlet) points, the d2P term, the PSD
    correction, every precision combination."""

    @pytest.mark.parametrize(
        "extra",
        [
            pytest.param({}, id="f32"),
            pytest.param({"tangent_f64": True}, id="f32_kin_f64_K"),
            pytest.param({"use_mixed_precision": True, "tangent_f64": True}, id="f64"),
        ],
    )
    @pytest.mark.parametrize("skip_d2P", [True, False])
    @pytest.mark.parametrize("psd", [None, 0.2])
    @pytest.mark.parametrize("chunk", [None, 5], ids=["one_chunk", "chunks_of_5"])
    def test_bit_identical_to_element_kernel(self, tmp, octree, extra, skip_d2P, psd, chunk, monkeypatch):
        import core.fast_assembly as fa
        from core.fast_assembly import values_only_tangent

        if chunk is not None:  # several corner launches, the last one partial
            monkeypatch.setattr(fa, "_CORNER_CHUNK", chunk)

        params = dict(extra, trim_exterior=False)
        if not skip_d2P:
            params["dirichlet_bcs_dict"] = {lambda x, y, z: x < -0.35: (0.002, 0.0, -0.001)}
        if psd is not None:
            params["tangent_psd_phi_threshold"] = psd
        s = _solver(tmp, octree, skip_d2P=skip_d2P, **params)
        _set_smooth_u(s, amp=0.15 if psd is not None else 0.02)
        vot = values_only_tangent(s)
        vot.assemble(s)
        n = vot.pattern.n_elem
        if chunk is not None:
            assert n > chunk and n % chunk != 0, n
        if psd is None:
            psd_on, psd_buf, psd_rec = 0, vot._psd_buf_none, vot._psd_none
        else:  # the records assemble() just wrote
            psd_on, psd_buf, psd_rec = 1, vot.psd_buf, vot.psd_rec
            assert int((wp.to_torch(psd_rec) >= 0).sum()) > 0, "no corrected point"
        Eb = wp.empty_like(vot.Eb)
        wp.launch(
            vot.element_kernel,
            dim=n * 36,
            inputs=[
                vot.pattern.conn, s.geo.positions, vot.qpbuf, vot.dN, vot.Nv, vot._pair_a, vot._pair_b,
                vot.cd(s.kappa), vot.cd(1.0), 0 if not skip_d2P else 1, vot.hidx, vot.Hb, Eb,
                psd_on, psd_rec, psd_buf,
            ],
            device=s.device,
        )
        if not skip_d2P:
            assert int((wp.to_torch(vot.hidx) >= 0).sum()) > 0, "no Dirichlet-active point"
        a = wp.to_torch(vot.Eb).contiguous().view(torch.uint8)
        b = wp.to_torch(Eb).contiguous().view(torch.uint8)
        assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------
class TestProjection:
    @pytest.mark.parametrize("extra", [{}, {"use_mixed_precision": True, "tangent_f64": True}])
    def test_bit_identical(self, tmp, octree, extra):
        from core.condensation import condense_bsr_inplace
        from core.fast_assembly import project_system_matrix_values_only

        # Untrimmed: box-face Dirichlet rows as well as hanging-node slaves.
        s = _solver(tmp, octree, trim_exterior=False, **extra)
        _set_smooth_u(s)
        K = bsr_copy(_values_only(s))
        condense_bsr_inplace(K, s._constraint_groups, s.device)
        fem.normalize_dirichlet_projector(s.bd_matrix)
        A = bsr_copy(K)
        B = bsr_copy(K)
        fem.project_system_matrix(A, s.bd_matrix)
        cache = {}
        project_system_matrix_values_only(B, s.bd_matrix, cache)
        assert cache["projection_state"]["reason"] is None
        ka, va = _keys_and_values(A)
        kb, vb = _keys_and_values(B)
        assert torch.equal(ka, kb)
        assert torch.equal(va, vb)


# ---------------------------------------------------------------------------
# Consistency with the residual
# ---------------------------------------------------------------------------
class TestResidualDerivative:
    """R(u + h d) - R(u - h d) = 2 h K d, in double precision.

    With skip_d2P=False the values-only tangent is the exact Hessian of the
    Nitsche energy, so this holds at a generic state.  With skip_d2P=True it is
    a Gauss-Newton approximation that omits d2P[...] (u - u_bar)_D; that case is
    checked at a state where u = u_bar = 0 on every element carrying an active
    Dirichlet point, where the omitted term vanishes.
    """

    @staticmethod
    def _fd_rel(s, h=1e-6):
        mc = s._mesh_cache
        u0 = wp.to_torch(s.u.dof_values).clone()
        K = _values_only(s)
        gen = torch.Generator("cuda").manual_seed(0)
        d_t = torch.randn(u0.shape, dtype=torch.float64, device="cuda", generator=gen)
        d = wp.from_torch(d_t.contiguous(), dtype=wp.vec3d)
        Kd = wp.zeros_like(d)
        bsr_mv(K, d, Kd, alpha=1.0, beta=0.0)

        def R_at(v):
            wp.copy(s.u.dof_values, wp.from_torch(v.contiguous(), dtype=wp.vec3d))
            R = s._evaluate_residual(
                mc["domain"], mc["test"], mc["boundary"], mc["bd_test"],
                neumann_load=mc.get("neumann"), body_force=mc.get("body"),
            )
            return wp.to_torch(R).clone()

        fd = R_at(u0 + h * d_t) - R_at(u0 - h * d_t)
        kd = 2.0 * h * wp.to_torch(Kd)
        return float(torch.linalg.norm(fd - kd) / torch.linalg.norm(kd))

    def test_exact_tangent_generic_state(self, tmp, octree):
        s = _solver(
            tmp, octree, use_mixed_precision=True, tangent_f64=True, skip_d2P=False,
            dirichlet_bcs_dict={lambda x, y, z: x < -0.35: (0.002, 0.0, -0.001)},
        )
        _set_smooth_u(s)
        rel = self._fd_rel(s)
        print(f"FD vs K d (skip_d2P=False, generic u): {rel:.2e}")
        assert rel <= 1e-7

    def test_gauss_newton_tangent_where_exact(self, tmp, octree):
        s = _solver(tmp, octree, use_mixed_precision=True, tangent_f64=True)
        psi = s._psi_D_qp.numpy().reshape(-1, 8, 3).max(axis=2)
        phi = s._phi_qp.numpy().reshape(-1, 8)
        thr = float(s.params.get("nitsche_phi_threshold", s._phi_floor))
        bnd = s._boundary_elem_mask.cpu().numpy()
        d_elems = np.where(bnd & ((psi > 0.5) & (phi > thr)).any(axis=1))[0]
        assert d_elems.size > 0
        _set_smooth_u(s, zero_elems=torch.as_tensor(d_elems, device="cuda"))
        rel = self._fd_rel(s)
        print(f"FD vs K d (skip_d2P=True, u = 0 on Dirichlet elements): {rel:.2e}")
        assert rel <= 1e-7


# ---------------------------------------------------------------------------
# Fallback
# ---------------------------------------------------------------------------
class TestFallback:
    @pytest.mark.parametrize(
        "extra, reason, solve",
        [
            ({"_symmetry_sign_mode": "sym_neg"}, "symmetry mode", True),
            # Detection only: this small case does not solve with sharp_volumetric
            # on the fem.integrate path (NaN at iteration 1); not a values-only issue.
            ({"sharp_volumetric": True}, "sharp_volumetric", False),
        ],
    )
    def test_unsupported_nitsche_options(self, tmp, octree, extra, reason, solve):
        from core.fast_assembly import values_only_tangent

        s = _solver(tmp, octree, relative_tol=1e-3, **extra)
        assert values_only_tangent(s) is None
        assert any(reason in m for m in s._values_only_logged)
        assert s._mesh_cache["tangent_pattern"] is None
        if solve:
            s.forward()  # fem.integrate path still converges
            assert s.final_relative_residual < 1e-3

    def test_fallback_keeps_zero_blocks(self, tmp, octree, monkeypatch):
        """The fem.integrate fallback must not prune blocks that become exactly zero.

        The scatter mapping into K_extended is built on the first iteration and
        assumes K's pattern never changes.  Zeroing one interior element's
        weights after that iteration makes its body-diagonal corner blocks
        exactly zero; they must stay in the pattern.
        """
        import core.fast_assembly as fa

        monkeypatch.setattr(fa, "values_only_tangent", lambda field: None)
        s = _solver(tmp, octree, relative_tol=1e-3)
        mc = s._mesh_cache
        interior = int(torch.where(~s._boundary_elem_mask)[0][0])
        nnz_seen = []
        orig = s._pre_newton_iteration

        def hook(it):
            orig(it)
            if mc["K"] is not None:
                nnz_seen.append(mc["K"].nnz_sync())
            if it == 1:
                wp.to_torch(s._standard_quadrature._weights)[interior] = 0.0

        s._pre_newton_iteration = hook
        s.forward()
        assert len(nnz_seen) >= 2
        assert len(set(nnz_seen)) == 1, nnz_seen

    def test_other_material(self, tmp):
        from core.fast_assembly import values_only_tangent
        from core.neoHookean import OctreeNeoHookean
        from tests.test_octree_mesh import make_uniform_hex_mesh

        nodes, elements = make_uniform_hex_mesh(4, 4, 4, [0, 0, 0], [1, 1, 1])
        s = OctreeNeoHookean(
            CONFIG,
            override_params={
                "output_root": tmp,
                "octree_mesh": {"nodes": nodes, "elements": elements},
                "dirichlet_bcs_dict": {lambda x, y, z: torch.isclose(x, torch.zeros_like(x)): 0.0},
                "neumann_bcs_dict": {},
            },
        )
        assert values_only_tangent(s) is None
        assert any("OctreeNeoHookean" in m for m in s._values_only_logged)


# ---------------------------------------------------------------------------
# Pattern cache
# ---------------------------------------------------------------------------
class TestPatternCache:
    def test_rebuilt_after_remesh(self, tmp, octree):
        s = _solver(tmp, octree)
        _values_only(s)
        p1 = s._mesh_cache["tangent_pattern"]
        assert p1 is not None and p1.n_elem == s.geo.cell_count()

        # Remesh (as ShapeOpt.reinit_with_sdf does) onto a finer octree.
        s.params["octree_mesh"] = _sphere_octree(init_depth=3, depth=6)
        s.params["phase_field_epsilon"] = 0.5 * 2.0 / 2**6
        s.params["dirichlet_bcs_dict"] = s._original_dirichlet_bcs_dict
        s.params["neumann_bcs_dict"] = s._original_neumann_bcs_dict
        s._build_mesh_state()
        s._current_preprocessed_e = s.e
        assert s._mesh_cache.get("tangent_pattern") is None
        before, after = _parity(s)
        p2 = s._mesh_cache["tangent_pattern"]
        assert p2 is not p1 and p2.n_elem == s.geo.cell_count() != p1.n_elem
        assert before <= 2e-6 and after <= 1e-6

    def test_reset_with_solver_cache(self, tmp, octree):
        s = _solver(tmp, octree)
        _values_only(s)
        assert s._mesh_cache["tangent_pattern"] is not None
        s._init_solver_cache()
        assert s._mesh_cache["tangent_pattern"] is None
        assert s._mesh_cache["K"] is None
        _values_only(s)
        assert s._mesh_cache["tangent_pattern"].target is s._mesh_cache["K_extended"]

    def test_forward_and_tape_pass_use_values_only(self, tmp, octree):
        """A taped forward solve goes through the values-only path on every
        iteration, with step()'s hybrid choice (C9): Gauss-Newton on the first
        update, the exact tangent afterwards and on the tape pass."""
        import core.fast_assembly as fa

        s = _solver(tmp, octree, relative_tol=1e-3)
        calls = []
        orig = fa.ValuesOnlyTangent.assemble

        def counting(self, field, skip_d2P=None):
            calls.append(skip_d2P)
            return orig(self, field, skip_d2P=skip_d2P)

        fa.ValuesOnlyTangent.assemble = counting
        # A plain NitscheNeoHookean keeps e = 1; the tape pass reads e as the
        # SDF, so copy the SDF in first (as ShapeOpt holds it).
        e = wp.to_torch(s.e.dof_values)
        e.copy_(s._sdf_nodal.to(e.dtype).reshape(e.shape))
        try:
            tape = wp.Tape()
            s.forward(tape=tape)
        finally:
            fa.ValuesOnlyTangent.assemble = orig
        # one assembly per Newton iteration that solved, plus the tape pass
        assert len(calls) == len(s.residual_history) + s.newton_tangent_redos
        assert calls[0] is True and calls[-1] is False
        assert s._last_K is s._mesh_cache["K_extended"]


# ---------------------------------------------------------------------------
# Quadrature points
# ---------------------------------------------------------------------------
class TestGaussPoints:
    @pytest.mark.parametrize("mixed", [False, True])
    def test_points_exact_in_quadrature_precision(self, tmp, octree, mixed):
        """Residual and tangent quadratures hold the Gauss points rounded once,
        to their own precision (not through float32 in float64 runs)."""
        from core.nitsche_field import _STD_GAUSS_PTS

        s = _solver(tmp, octree, use_mixed_precision=mixed)
        t = torch.float64 if mixed else torch.float32
        exact = torch.tensor(_STD_GAUSS_PTS, dtype=torch.float64).to(t).cuda()
        for arr in (s._standard_quadrature._points, s._correction_points_wp):
            pts = wp.to_torch(arr)
            assert pts.dtype == t
            assert torch.equal(pts, exact.unsqueeze(0).expand_as(pts))


# ---------------------------------------------------------------------------
# PSD projection of the halo tangent (tangent_psd_phi_threshold)
# ---------------------------------------------------------------------------
def _psd_assemble(s, amp=0.15):
    """K's (keys, values) at a compressive smooth u, and the assembler."""
    from core.fast_assembly import values_only_tangent

    _set_smooth_u(s, amp=amp)
    vot = values_only_tangent(s)
    assert vot is not None, getattr(s, "_values_only_logged", None)
    K = vot.assemble(s)
    keys, vals = _keys_and_values(K)
    return keys, vals.clone(), K, vot


def _psd_nodes(vot, conn, rag=None):
    """Nodes of the elements that hold a point with a PSD slot."""
    e = torch.nonzero((wp.to_torch(vot.psd_slot).reshape(-1, 8) >= 0).any(dim=1)).squeeze(1)
    if rag is not None and vot._psd_rslot_t is not None and vot._psd_rslot_t.numel():
        re = wp.to_torch(rag.elem).long()[vot._psd_rslot_t.long() >= 0]
        e = torch.unique(torch.cat([e, re]))
    return torch.unique(conn[e.long()].reshape(-1).long())


def _check_psd_field(K_off, K_on, vot, conn, rag=None):
    """The body is untouched, the halo changed, K_on - K_off is PSD."""
    (ko, vo, Ko), (kn, vn, Kn) = K_off, K_on
    assert torch.equal(ko, kn)
    assert vot.psd_points > 0
    assert int((wp.to_torch(vot.psd_rec) >= 0).sum()) > 0, "no compressed halo point was indefinite"
    nodes = _psd_nodes(vot, conn, rag)
    halo = torch.zeros(Ko.nrow, dtype=torch.bool, device=ko.device)
    halo[nodes.to(ko.device)] = True
    r, c = ko // Ko.ncol, ko % Ko.ncol
    body = ~(halo[r] & halo[c])
    assert body.any()
    assert torch.equal(vo[body], vn[body]), "a block away from the halo changed"
    assert not torch.equal(vo[~body], vn[~body])
    # every point adds w_vol * (nearest PSD - dP/dF), w_vol >= 0
    if Kn.scalar_type == wp.float64:
        D = bsr_copy(Kn)
        bsr_axpy(Ko, D, alpha=-1.0, beta=1.0)
        g = torch.Generator(device="cpu").manual_seed(0)
        for _ in range(4):
            x = torch.randn(Kn.nrow, 3, generator=g, dtype=torch.float64).cuda()
            y = wp.zeros(Kn.nrow, dtype=wp.vec3d, device="cuda")
            bsr_mv(D, wp.from_torch(x, dtype=wp.vec3d), y, alpha=1.0, beta=0.0)
            q = float((x * wp.to_torch(y)).sum())
            assert q >= -1e-12 * float(torch.linalg.norm(x) * torch.linalg.norm(wp.to_torch(y)))


def check_element_mask(make, rag=False):
    """The element-mask hook's checks, for a solver factory *make(**params)*."""
    off = _psd_assemble(make())[:3]
    every = _psd_assemble(make(tangent_psd_phi_threshold="all"))[1]
    s = make()
    n = int(s._prev_octree_elements.shape[0])
    s.tangent_psd_element_mask = torch.ones(n, dtype=torch.bool, device="cuda")
    assert torch.equal(_psd_assemble(s)[1], every)
    # the elements of the halo points below 0.2 (some compressed ones are indefinite)
    t = make(tangent_psd_phi_threshold=0.2)
    vot = _psd_assemble(t)[3]
    sel = (wp.to_torch(vot.psd_slot).reshape(-1, 8) >= 0).any(dim=1)
    if rag:
        sel[wp.to_torch(vot.rag.elem).long()[vot._psd_rslot_t.long() >= 0]] = True
    state = {"mask": sel}
    s = make()
    s.tangent_psd_element_mask = lambda: state["mask"]
    on = _psd_assemble(s)
    _check_psd_field(off, on[:3], on[3], s._prev_octree_elements, rag=on[3].rag if rag else None)
    state["mask"] = torch.zeros(n, dtype=torch.bool, device="cuda")
    assert torch.equal(_psd_assemble(s)[1], off[1])


class TestPSDProjection:
    def test_point_tangent(self):
        """The projected 9x9 dP/dF is the eigenvalue-clamped one (PSD) at
        compressed F, and is not touched where dP/dF is PSD."""
        from core.fast_assembly import psd_point_tangent

        rng = np.random.default_rng(3)

        def rot():
            q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
            return q * np.sign(np.linalg.det(q))

        Fs = [rot() @ np.diag(s) @ rot().T for s in ([0.5, 0.6, 0.7], [0.3, 0.9, 1.0], [0.4, 0.4, 0.4], [1.2, 1.1, 1.05])]
        Fs += [np.eye(3) + 0.5 * rng.standard_normal((3, 3)) for _ in range(60)]
        Fs = np.array([F for F in Fs if np.linalg.det(F) > 0.05])
        mu, kappa = 3.0, 7.0
        C = psd_point_tangent(Fs, mu, kappa, project=False)
        Cp = psd_point_tangent(Fs, mu, kappa, project=True)
        n_indef = 0
        for c, cp in zip(C, Cp):
            sc = np.abs(c).max()
            assert np.abs(c - c.T).max() <= 1e-12 * sc
            w, Q = np.linalg.eigh(c)
            clamp = (Q * np.maximum(w, 0.0)) @ Q.T
            assert np.abs(cp - clamp).max() <= 1e-12 * sc
            assert np.linalg.eigvalsh(0.5 * (cp + cp.T)).min() >= -1e-12 * sc
            if w.min() < -1e-9 * sc:
                n_indef += 1
            elif w.min() > 1e-9 * sc:
                assert np.array_equal(c, cp)
        assert n_indef >= 3  # the uniformly compressed F at least

    @pytest.mark.parametrize("f64", [False, True])
    def test_off_bit_identical_and_body_unchanged(self, tmp, octree, f64):
        """None (off) and a threshold no point falls below give the same K
        bit for bit; with a threshold, only blocks of halo elements change,
        and by a PSD matrix."""
        off = _psd_assemble(_solver(tmp, octree, tangent_f64=f64))[:3]
        none = _psd_assemble(_solver(tmp, octree, tangent_f64=f64, tangent_psd_phi_threshold=0.0))
        assert none[3].psd_points == 0
        assert torch.equal(off[1], none[1])
        s = _solver(tmp, octree, tangent_f64=f64, tangent_psd_phi_threshold=0.2)
        on = _psd_assemble(s)
        _check_psd_field(off, on[:3], on[3], s._prev_octree_elements)

    def test_all_points(self, tmp, octree):
        """"all" gives every point a slot (projected Newton everywhere); K
        changes only where dP/dF is not PSD, with the same pattern."""
        off = _psd_assemble(_solver(tmp, octree, tangent_f64=True))[:3]
        s = _solver(tmp, octree, tangent_f64=True, tangent_psd_phi_threshold="all")
        on = _psd_assemble(s)
        vot = on[3]
        assert vot.psd_points == 8 * int(s._prev_octree_elements.shape[0])
        assert int((wp.to_torch(vot.psd_rec) >= 0).sum()) > 0
        assert torch.equal(off[0], on[0]) and not torch.equal(off[1], on[1])

    def test_element_mask(self, tmp, octree):
        """``tangent_psd_element_mask``: every element is "all" bit for bit;
        a subset changes only its elements' blocks, by a PSD matrix; a
        callable is read at every assembly (an empty mask is off)."""
        check_element_mask(lambda **kw: _solver(tmp, octree, tangent_f64=True, **kw))
