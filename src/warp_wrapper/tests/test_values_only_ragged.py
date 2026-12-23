"""Values-only tangent and residual on the refined-quadrature Nitsche layout
(core/fast_assembly.py ``RaggedValuesOnlyTangent`` / ``RaggedValuesOnlyResidual``).

With ``geometric_func`` and ``quad_refinement_depth`` the Nitsche integrand is
integrated on sub-cell Gauss points of their own, a ragged number per boundary
element (``_build_adaptive_quadrature_recursive``), stored flat or in chunks.
The values-only path keeps them in a per-element CSR and evaluates N and dN at
each point's reference position.  These tests pin it to ``fem.integrate``:

* tangent parity, before and after condensation + projection, in single,
  mixed and float64-tangent precision, with and without the d2P term, on the
  flat and the chunked layout;
* residual parity with Dirichlet (non-zero u_bar), Neumann and body loads;
* bit-reproducible, exactly symmetric K; K d matches a central difference of R;
* the CSR holds exactly the active slots of every segment, by element;
* a displacement patch test (affine u_bar on the whole surface) and forward
  solves with the same Newton counts as the fem.integrate path;
* the configurations it does not cover fall back with their reason.

Run with:
    conda activate mechfoundry-warp117
    cd src/warp_wrapper && python -m pytest tests/test_values_only_ragged.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import warp as wp
import warp.fem as fem
from warp.sparse import bsr_copy, bsr_mv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tests.test_nitsche import HAS_TRIMESH  # noqa: E402

if HAS_TRIMESH:
    import trimesh

    from tests.test_nitsche import trimesh_sdf
    from tests.test_values_only_assembly import (
        _condense_project,
        _keys_and_values,
        _rel_diff,
        _sphere_octree,
        _to_extended,
    )

wp.init()

CONFIG = "configs.config_nitsche_example"
RADIUS = 0.5

pytestmark = [
    pytest.mark.skipif(not HAS_TRIMESH, reason="trimesh not available"),
    pytest.mark.skipif(not wp.is_cuda_available(), reason="needs CUDA"),
]

LAYOUTS = [pytest.param(False, id="flat"), pytest.param(True, id="chunked")]
NONZERO_DIRICHLET = {lambda x, y, z: x < -0.35: (0.002, 0.0, -0.001)}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_CACHE = {}


def _octree():
    if "oct" not in _CACHE:
        _CACHE["oct"] = _sphere_octree(init_depth=3, depth=4, radius=RADIUS)
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=RADIUS)
        _CACHE["gf"] = trimesh_sdf.make_trimesh_geometric_func(mesh, device="cuda")
    return _CACHE["oct"], _CACHE["gf"]


def _solver(tmp, chunked=False, skip_d2P=True, **extra):
    """A refined-quadrature NitscheNeoHookean on a depth-4 sphere octree
    (hanging nodes), eps = h/4, two levels of sub-cells."""
    from core.nitsche_field import NitscheNeoHookean

    octree, gf = _octree()
    params = {
        "output_root": str(tmp),
        "octree_mesh": octree,
        "phase_field_epsilon": 0.25 * 2.0 / 2**4,
        "geometric_func": gf,
        "quad_refinement_depth": 2,
        "_force_chunked": bool(chunked),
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
    assert s._boundary_only_qps
    assert bool(s._nitsche_chunks) == bool(chunked)
    s._current_preprocessed_e = s.e
    s._tangent_skip_d2P = bool(skip_d2P)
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
    wp.copy(s.u.dof_values, wp.from_torch((amp * u).to(t).contiguous(), dtype=s.u.dof_values.dtype))


def _reference_tangent(s):
    """Volume ``fem.integrate`` + Nitsche ``_add_to_tangent`` (per chunk)."""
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
    from core.fast_assembly import RaggedValuesOnlyTangent, values_only_tangent

    vot = values_only_tangent(s)
    assert vot is not None, getattr(s, "_values_only_logged", None)
    assert type(vot) is RaggedValuesOnlyTangent
    return vot.assemble(s)


def _parity(s):
    _set_smooth_u(s)
    K_vo = bsr_copy(_values_only(s))
    K_ref = _to_extended(_reference_tangent(s), s._mesh_cache["tangent_pattern"].target)
    before = _rel_diff(K_vo, K_ref)
    after = _rel_diff(_condense_project(s, K_vo), _condense_project(s, K_ref))
    return before, after


def _residual(s, values_only):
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
        vor = mc.get("values_only_residual")
        assert type(vor) is fa.RaggedValuesOnlyResidual, getattr(s, "_values_only_logged", None)
    return wp.to_torch(R).clone().to(torch.float64)


def _rel(a, b):
    return float(torch.linalg.norm(a - b) / torch.linalg.norm(b))


@pytest.fixture
def tmp(tmp_path):
    return tmp_path


# ---------------------------------------------------------------------------
# The CSR
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("chunked", LAYOUTS)
def test_csr_holds_every_active_slot(tmp, chunked):
    """Every active slot of every segment appears once, under its element,
    with its own position and weight; padding is dropped."""
    from core.fast_assembly import ragged_segments

    s = _solver(tmp, chunked)
    _values_only(s)
    rag = s._mesh_cache["values_only_tangent"].rag
    segs = ragged_segments(s)
    rstart = wp.to_torch(rag.rstart).long()
    elem = wp.to_torch(rag.elem).long()
    ref = wp.to_torch(rag.ref).to(torch.float64)
    w = wp.to_torch(rag.w).to(torch.float64)
    n_active = sum(int(wp.to_torch(g.active).sum()) for g in segs)
    assert rag.n == n_active == int(rstart[-1])
    counts = rstart[1:] - rstart[:-1]
    assert torch.equal(elem, torch.repeat_interleave(torch.arange(len(counts), device=elem.device), counts))
    # Points live only in boundary elements, and every boundary element has some.
    bnd = s._boundary_elem_mask
    assert bool((counts[~bnd] == 0).all()) and bool((counts[bnd] > 0).all())
    seen = torch.zeros(rag.n, dtype=torch.int32, device=elem.device)
    for g, (src, dst) in zip(segs, rag.maps):
        pts = wp.to_torch(g.points).to(torch.float64).reshape(-1, 3)
        wts = wp.to_torch(g.weights).to(torch.float64).reshape(-1)
        k = wp.to_torch(src).long()
        p = wp.to_torch(dst).long()
        nq = g.points.shape[1]
        assert torch.equal(elem[p], g.elements[k // nq])
        assert torch.equal(ref[p], pts[k]) and torch.equal(w[p], wts[k])
        assert bool((wp.to_torch(g.active)[k] != 0).all())
        seen[p] += 1
        if not chunked:
            # The per-QP parent element the refined mode stores agrees.
            assert torch.equal(elem[p], wp.to_torch(s._qp_parent_elem_wp).long()[k])
    assert bool((seen == 1).all())
    # Sub-cell weights of a refined element sum to the reference volume.
    wsum = torch.zeros(len(counts), dtype=torch.float64, device=w.device).index_add_(0, elem, w)
    assert torch.allclose(wsum[bnd], torch.ones_like(wsum[bnd]), atol=1e-5)
    print(f"ragged points: {rag.n} in {int(bnd.sum())} elements (max {rag.max_per_elem})")


@pytest.mark.parametrize("chunked", LAYOUTS)
def test_batches_bit_identical(tmp, chunked, monkeypatch):
    """Element-range batches (bounded point records) change nothing: every
    element's points stay in one batch, in the same order, so K and R are
    bit-identical to the single-batch assembly."""
    import core.fast_assembly as fa

    extra = dict(use_mixed_precision=True, skip_d2P=False, dirichlet_bcs_dict=NONZERO_DIRICHLET,
                 B=(0.0, -0.3, 0.1))
    out = []
    for cap in (None, 3000):
        if cap is not None:
            monkeypatch.setattr(fa, "RAGGED_BATCH_POINTS", cap)
        s = _solver(tmp / str(cap), chunked, **extra)
        _set_smooth_u(s)
        K = bsr_copy(_values_only(s))
        R = _residual(s, True)
        nb = len(s._mesh_cache["values_only_tangent"].rag.batches)
        out.append((_keys_and_values(K), R, nb))
    (ka, va), Ra, na = out[0]
    (kb, vb), Rb, nb = out[1]
    print(f"batches {na} vs {nb}")
    assert na == 1 and nb > 10
    assert torch.equal(ka, kb) and torch.equal(va, vb)
    assert torch.equal(Ra, Rb)


# ---------------------------------------------------------------------------
# Tangent parity
# ---------------------------------------------------------------------------
class TestTangentParity:
    D2P = [
        pytest.param({}, id="skip_d2P"),
        pytest.param({"skip_d2P": False, "dirichlet_bcs_dict": NONZERO_DIRICHLET}, id="exact_d2P"),
    ]

    @pytest.mark.parametrize("chunked", LAYOUTS)
    @pytest.mark.parametrize("d2p", D2P)
    def test_single_precision(self, tmp, chunked, d2p):
        s = _solver(tmp, chunked, **d2p)
        assert s._mesh_cache["has_cond"]
        before, after = _parity(s)
        print(f"f32 ragged parity {chunked} {d2p.get('skip_d2P', True)}: {before:.2e} / {after:.2e}")
        assert before <= 2e-6
        assert after <= 1e-6

    @pytest.mark.parametrize("chunked", LAYOUTS)
    @pytest.mark.parametrize("d2p", D2P)
    def test_mixed_precision(self, tmp, chunked, d2p):
        s = _solver(tmp, chunked, use_mixed_precision=True, **d2p)
        before, after = _parity(s)
        print(f"mixed ragged parity {chunked} {d2p.get('skip_d2P', True)}: {before:.2e} / {after:.2e}")
        assert before <= 2e-6
        assert after <= 1e-6

    @pytest.mark.parametrize("chunked", LAYOUTS)
    @pytest.mark.parametrize("d2p", D2P)
    def test_double_tangent(self, tmp, chunked, d2p):
        s = _solver(tmp, chunked, use_mixed_precision=True, tangent_f64=True, **d2p)
        before, after = _parity(s)
        print(f"f64 ragged parity {chunked} {d2p.get('skip_d2P', True)}: {before:.2e} / {after:.2e}")
        assert before <= 1e-12
        assert after <= 1e-12

    def test_interior_depth_and_untrimmed(self, tmp):
        """quad_refinement_depth_interior (mixed sub-cell depths) and the
        exterior phi-floor elements with box-face Dirichlet rows."""
        s = _solver(
            tmp, use_mixed_precision=True, tangent_f64=True, skip_d2P=False,
            trim_exterior=False, quad_refinement_depth_interior=1,
            dirichlet_bcs_dict=NONZERO_DIRICHLET,
        )
        before, after = _parity(s)
        print(f"untrimmed / interior depth ragged parity: {before:.2e} / {after:.2e}")
        assert before <= 1e-12
        assert after <= 1e-12

    @pytest.mark.parametrize("extra", [{}, {"use_mixed_precision": True, "skip_d2P": False,
                                            "dirichlet_bcs_dict": NONZERO_DIRICHLET}],
                             ids=["f32", "mixed_exact_d2P"])
    def test_reproducible_and_symmetric(self, tmp, extra):
        s = _solver(tmp, True, **extra)
        _set_smooth_u(s)
        A = bsr_copy(_values_only(s))
        B = bsr_copy(_values_only(s))
        ka, va = _keys_and_values(A)
        kb, vb = _keys_and_values(B)
        assert torch.equal(ka, kb) and torch.equal(va, vb)
        n = A.nrow
        rows, cols = ka // n, ka % n
        order = torch.argsort(cols * n + rows)
        assert torch.equal(ka[order], cols * n + rows)
        assert torch.equal(va[order], va.transpose(1, 2))

    def test_projection_bit_identical(self, tmp):
        from core.condensation import condense_bsr_inplace
        from core.fast_assembly import project_system_matrix_values_only

        s = _solver(tmp, trim_exterior=False, use_mixed_precision=True, tangent_f64=True)
        _set_smooth_u(s)
        K = bsr_copy(_values_only(s))
        condense_bsr_inplace(K, s._constraint_groups, s.device)
        fem.normalize_dirichlet_projector(s.bd_matrix)
        A, B = bsr_copy(K), bsr_copy(K)
        fem.project_system_matrix(A, s.bd_matrix)
        cache = {}
        project_system_matrix_values_only(B, s.bd_matrix, cache)
        assert cache["projection_state"]["reason"] is None
        ka, va = _keys_and_values(A)
        kb, vb = _keys_and_values(B)
        assert torch.equal(ka, kb) and torch.equal(va, vb)

    @pytest.mark.parametrize("chunked", LAYOUTS)
    def test_tangent_is_residual_derivative(self, tmp, chunked):
        """R(u + h d) - R(u - h d) = 2 h K d with the exact (d2P) tangent,
        both from the values-only path, in double precision."""
        s = _solver(
            tmp, chunked, use_mixed_precision=True, tangent_f64=True, skip_d2P=False,
            dirichlet_bcs_dict=NONZERO_DIRICHLET,
        )
        _set_smooth_u(s)
        u0 = wp.to_torch(s.u.dof_values).clone()
        K = _values_only(s)
        gen = torch.Generator("cuda").manual_seed(0)
        d_t = torch.randn(u0.shape, dtype=torch.float64, device="cuda", generator=gen)
        Kd = wp.zeros(u0.shape[0], dtype=wp.vec3d, device="cuda")
        bsr_mv(K, wp.from_torch(d_t.contiguous(), dtype=wp.vec3d), Kd, alpha=1.0, beta=0.0)
        h = 1e-6

        def R_at(v):
            wp.copy(s.u.dof_values, wp.from_torch(v.contiguous(), dtype=wp.vec3d))
            return _residual(s, True)

        fd = R_at(u0 + h * d_t) - R_at(u0 - h * d_t)
        kd = 2.0 * h * wp.to_torch(Kd)
        rel = _rel(fd, kd)
        print(f"FD vs K d ({'chunked' if chunked else 'flat'}): {rel:.2e}")
        assert rel <= 1e-7


# ---------------------------------------------------------------------------
# Residual parity
# ---------------------------------------------------------------------------
class TestResidualParity:
    CASES = [
        pytest.param({}, 2e-6, id="f32"),
        pytest.param({"use_mixed_precision": True}, 1e-12, id="mixed"),
        pytest.param({"use_mixed_precision": True, "trim_exterior": False}, 1e-12,
                     id="mixed_untrimmed"),
    ]

    @pytest.mark.parametrize("chunked", LAYOUTS)
    @pytest.mark.parametrize("extra, tol", CASES)
    def test_matches_fem_integrate(self, tmp, chunked, extra, tol):
        s = _solver(tmp, chunked, dirichlet_bcs_dict=NONZERO_DIRICHLET, B=(0.0, -0.3, 0.1), **extra)
        _set_smooth_u(s)
        a = _residual(s, True)
        b = _residual(s, False)
        rel = _rel(a, b)
        print(f"ragged residual parity {chunked} {extra}: {rel:.2e}")
        assert rel <= tol

    def test_load_scale_and_reproducible(self, tmp):
        s = _solver(tmp, True, use_mixed_precision=True, dirichlet_bcs_dict=NONZERO_DIRICHLET,
                    B=(0.0, -0.3, 0.1))
        _set_smooth_u(s)
        s.current_load_scale = 0.37
        s._scale_nitsche_bc_fields()
        a = _residual(s, True)
        assert torch.equal(a, _residual(s, True))
        assert _rel(a, _residual(s, False)) <= 1e-12


# ---------------------------------------------------------------------------
# Solves
# ---------------------------------------------------------------------------
def _forward(tmp, values_only, monkeypatch, **extra):
    import core.fast_assembly as fa

    with monkeypatch.context() as m:
        if not values_only:
            m.setattr(fa, "values_only_tangent", lambda field: None)
            m.setattr(fa, "values_only_residual", lambda field: None)
        s = _solver(tmp, **extra)
        s.forward()
    if values_only:
        assert type(s._mesh_cache["values_only_tangent"]) is fa.RaggedValuesOnlyTangent
        assert type(s._mesh_cache["values_only_residual"]) is fa.RaggedValuesOnlyResidual
    return s, wp.to_torch(s.u.dof_values).to(torch.float64).clone()


@pytest.mark.parametrize("chunked", LAYOUTS)
def test_forward_same_newton_and_answer(tmp, chunked, monkeypatch):
    extra = dict(chunked=chunked, use_mixed_precision=True, tangent_f64=True,
                 dirichlet_bcs_dict=NONZERO_DIRICHLET, B=(0.0, -0.3, 0.1), load_steps=2)
    a, ua = _forward(tmp / "vo", True, monkeypatch, **extra)
    b, ub = _forward(tmp / "fi", False, monkeypatch, **extra)
    print(f"Newton {a.newton_iterations} vs {b.newton_iterations}, u rel {_rel(ua, ub):.2e}")
    assert a.newton_iterations == b.newton_iterations
    assert _rel(ua, ub) <= 1e-9


def test_patch_affine_dirichlet(tmp, monkeypatch):
    """Displacement patch test: u_bar = A x on the whole surface, no loads.

    u = A x solves the continuous problem (constant F, div P = 0).  The
    diffuse interface and the sub-cell quadrature leave a small error that
    both assembly paths must share: the values-only solve reproduces A x in
    the interior to that level and equals the fem.integrate solve.
    """
    A = torch.tensor([[0.004, 0.001, -0.002], [0.0, -0.003, 0.002], [0.001, 0.0, 0.003]],
                     dtype=torch.float64)
    comps = [
        (lambda i: (lambda x, y, z: A[i, 0] * x + A[i, 1] * y + A[i, 2] * z))(i) for i in range(3)
    ]
    extra = dict(
        use_mixed_precision=True, tangent_f64=True,
        dirichlet_bcs_dict={lambda x, y, z: x > -10.0: tuple(comps)},
        neumann_bcs_dict={}, relative_tol=1e-7, absolute_tol=1e-9,
    )
    a, ua = _forward(tmp / "vo", True, monkeypatch, **extra)
    b, ub = _forward(tmp / "fi", False, monkeypatch, **extra)
    x = a._mesh_cache["points"].to(torch.float64)
    exact = x @ A.to(x.device).T
    r = torch.linalg.norm(x, dim=1)
    inner = r < RADIUS - 0.15
    err = float(torch.linalg.norm(ua[inner] - exact[inner]) / torch.linalg.norm(exact[inner]))
    print(f"patch: interior rel error {err:.2e}, paths {_rel(ua, ub):.2e}, "
          f"Newton {a.newton_iterations} vs {b.newton_iterations}")
    assert a.newton_iterations == b.newton_iterations
    assert _rel(ua, ub) <= 1e-7
    assert err <= 1e-3


# ---------------------------------------------------------------------------
# Fallback
# ---------------------------------------------------------------------------
class TestFallback:
    def test_sharp_volumetric(self, tmp):
        from core.fast_assembly import values_only_residual, values_only_tangent

        s = _solver(tmp, sharp_volumetric=True)
        assert values_only_tangent(s) is None
        assert values_only_residual(s) is None
        assert any("sharp_volumetric" in m for m in s._values_only_logged)

    def test_missing_qp_data(self, tmp):
        from core.fast_assembly import unsupported_reason

        s = _solver(tmp)
        s._beta_qp = None
        assert unsupported_reason(s) == "Nitsche QP data not built"

    def test_inconsistent_layout_falls_back(self, tmp):
        """A segment whose rows do not match its elements is refused when the
        CSR is built, logged once, and fem.integrate takes over."""
        import core.fast_assembly as fa
        from core.fast_assembly import values_only_tangent

        s = _solver(tmp)
        orig = fa.ragged_segments

        def broken(field, with_elements=True):
            segs = orig(field, with_elements)
            if with_elements:
                segs[0].elements = segs[0].elements[:-1]
            return segs

        fa.ragged_segments = broken
        try:
            assert values_only_tangent(s) is None
        finally:
            fa.ragged_segments = orig
        assert any("ragged rows" in m for m in s._values_only_logged)
        assert s._mesh_cache["tangent_pattern"] is None

    def test_unknown_subcell_layout(self, tmp):
        from core.fast_assembly import unsupported_reason

        s = _solver(tmp)
        s._boundary_only_qps = False
        s._nitsche_chunks = []
        assert unsupported_reason(s) == "sub-cell quadrature"

    def test_layout_switch_rebuilds_assembler(self, tmp):
        """A Nitsche rebuild that leaves the refined layout (no sub-cells
        needed) switches the cached assembler back to the 8-point one."""
        import core.fast_assembly as fa

        s = _solver(tmp)
        _values_only(s)
        s.params["quad_refinement_depth"] = 0
        s._rebuild_nitsche_state()
        assert not s._boundary_only_qps
        vot = fa.values_only_tangent(s)
        assert type(vot) is fa.ValuesOnlyTangent
        s.params["quad_refinement_depth"] = 2
        s._rebuild_nitsche_state()
        assert type(fa.values_only_tangent(s)) is fa.RaggedValuesOnlyTangent
        before, after = _parity(s)
        assert before <= 2e-6 and after <= 1e-6


# ---------------------------------------------------------------------------
# PSD projection of the halo tangent (tangent_psd_phi_threshold)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("chunked", LAYOUTS)
def test_psd_projection(tmp, chunked):
    """Off is bit-identical to a threshold no point falls below; with one,
    only halo blocks change (ragged and Gauss points alike), by a PSD matrix."""
    from tests.test_values_only_assembly import _check_psd_field, _psd_assemble

    off = _psd_assemble(_solver(tmp, chunked, tangent_f64=True))[:3]
    none = _psd_assemble(_solver(tmp, chunked, tangent_f64=True, tangent_psd_phi_threshold=0.0))
    assert none[3].psd_points == 0
    assert torch.equal(off[1], none[1])
    s = _solver(tmp, chunked, tangent_f64=True, tangent_psd_phi_threshold=0.2)
    on = _psd_assemble(s)
    assert int((on[3]._psd_rslot_t >= 0).sum()) > 0, "no ragged point below the threshold"
    _check_psd_field(off, on[:3], on[3], s._prev_octree_elements, rag=on[3].rag)


@pytest.mark.parametrize("chunked", LAYOUTS)
def test_psd_element_mask(tmp, chunked):
    """The element-mask hook on the ragged layout (``check_element_mask``)."""
    from tests.test_values_only_assembly import check_element_mask

    check_element_mask(lambda **kw: _solver(tmp, chunked, tangent_f64=True, **kw), rag=True)
