"""Values-only tangent, residual and projection on P1 tetrahedra (core/fast_assembly.py, stage B1).

The plain neo-Hookean field on a body-fitted ``fem.Tetmesh`` (the experiment's
``TetNeoHookean``) takes the values-only paths that C8/C8b built for the
Nitsche hex field.  These tests pin them to ``fem.integrate``, which stays
the fallback:

* R and K against ``fem.integrate`` at a generic u, in mixed precision (R
  float64, K float64 by default or float32 with ``tangent_f64=False``), and in
  single precision;
* K is exactly symmetric, has ``fem.integrate``'s pattern, and is dR/du (a
  central difference of R);
* the values-only projection is bit-identical to ``fem.project_system_matrix``;
* a patch test: an affine displacement imposed on the boundary is reproduced
  inside to round-off by the nonlinear solve;
* a P1 cantilever: values-only and ``fem.integrate`` solves take the same
  Newton iterations and agree to round-off;
* the experiment's own ``TetNeoHookean`` (side traction table, clamp masks,
  order-2 quadrature) solved both ways;
* P2 tetrahedra and other unsupported configurations fall back.

Run with:
    conda activate mechfoundry-warp117
    cd src/warp_wrapper && python -m pytest tests/test_values_only_p1.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import warp as wp
import warp.fem as fem
from warp.sparse import bsr_mv

ROOT_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT_DIR.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.neoHookean import NeoHookean  # noqa: E402

wp.init()

CONFIG = "configs.config_nitsche_example"
HAS_CUDA = wp.get_cuda_device_count() > 0

DEVICES = [
    pytest.param("cuda", marks=[pytest.mark.gpu,
                                pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")]),
    "cpu",
]

# Agreement with fem.integrate (relative L2 over all entries).  R is float64 in
# mixed precision; the paths differ only in the order of the per-point sums and
# in the volume (|det J| / 6 against the rule's weights times |det J|).  K is
# float64 by default in mixed precision (NeoHookean._tangent_accumulate_dtype);
# with a float32 K fem.integrate accumulates in float32, the values-only path in
# float64 with one rounding.
TOL_F64 = 1e-13
TOL_F32 = 2e-6


# ---------------------------------------------------------------------------
# Mesh and field
# ---------------------------------------------------------------------------
def box_tets(n, lo=(0.0, 0.0, 0.0), hi=(1.0, 1.0, 1.0)):
    """Kuhn tetrahedra (6 per cube) of an n[0] x n[1] x n[2] box, positively oriented."""
    nx, ny, nz = n
    xs = [np.linspace(lo[d], hi[d], n[d] + 1) for d in range(3)]
    X = np.stack(np.meshgrid(*xs, indexing="ij"), -1).reshape(-1, 3)

    def vid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    paths = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    tets = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                for p in paths:
                    c = [0, 0, 0]
                    t = [vid(i, j, k)]
                    for d in p:
                        c[d] += 1
                        t.append(vid(i + c[0], j + c[1], k + c[2]))
                    tets.append(t)
    T = np.asarray(tets, np.int32)
    d = X[T[:, 1:]] - X[T[:, :1]]
    neg = np.linalg.det(d) < 0
    T[neg, 1], T[neg, 2] = T[neg, 2].copy(), T[neg, 1].copy()
    return X, T


def _side_traction_integrand(vec_type):
    @fem.integrand
    def side_traction(s: fem.Sample, v: fem.Field, t_side: wp.array(dtype=vec_type)):
        return wp.dot(t_side[s.element_index], v(s))

    return side_traction


class TetField(NeoHookean):
    """The plain neo-Hookean solver on a Warp ``Tetmesh`` (as the body-fitted
    experiment's ``TetNeoHookean``): mesh from ``params.tet_mesh``, order-2
    quadrature pinned, and an optional per-boundary-side traction table
    ``params.tet_side_traction`` (indexed by the geometry's side index)."""

    def _build_mesh_state(self):
        mesh = self.params["tet_mesh"]
        mixed = self.use_mixed_precision
        self._nodes_t = torch.as_tensor(mesh["nodes"], dtype=torch.float64, device=self.device)
        self._elems_t = torch.as_tensor(mesh["elements"], dtype=torch.int32, device=self.device)
        self._pos_t = (self._nodes_t if mixed else self._nodes_t.float()).contiguous()
        self.geo = fem.Tetmesh(
            tet_vertex_indices=wp.from_torch(self._elems_t.contiguous(), dtype=wp.int32),
            positions=wp.from_torch(self._pos_t, dtype=wp.vec3d if mixed else wp.vec3),
        )
        self.space = fem.make_polynomial_space(
            geo=self.geo, degree=self.params.elem_order, dtype=self.dtype
        )
        self.u = self.space.make_field()
        self.e_space = fem.make_polynomial_space(geo=self.geo, degree=1, dtype=self.design_dtype)
        self.e = self.e_space.make_field()
        self._init_e_field()
        self._build_e_fixed_mask()
        self.dirichlet_bcs = []
        self.neumann_bcs = []
        self.affine_constraints = []
        self.load_boundary_conditions()
        if self.params.get("tet_side_traction", None) is not None:
            self.neumann_bcs = [("tet_side_traction", None)]
        self.vtu_writer = None
        self._mesh_cache = {"points": self._nodes_t, "cells": self._elems_t.long()}
        self.residual_history = []
        self.relative_residual_history = []
        self.newton_iterations = 0
        self.initial_residual = None
        self.final_residual = None
        self.final_relative_residual = None
        self.line_search_alphas = []
        self.current_load_scale = 1.0
        self._init_solver_cache()

    def _default_quadrature(self):
        return fem.RegularQuadrature(self._mesh_cache["domain"], order=2)

    def _node_positions_torch(self):
        return wp.to_torch(self.space.node_positions()).to(torch.float64)

    def _assemble_neumann_bcs(self):
        scalar = wp.float64 if self.use_mixed_precision else wp.float32
        vec_type = wp.types.vector(length=3, dtype=scalar)
        table = np.asarray(self.params["tet_side_traction"], np.float64)
        t_side = wp.array(table.astype(np.float64 if scalar is wp.float64 else np.float32),
                          dtype=vec_type, device=self.device)
        mc = self._mesh_cache
        return fem.integrate(
            _side_traction_integrand(vec_type),
            fields={"v": mc["bd_test"]},
            values={"t_side": t_side},
            quadrature=fem.RegularQuadrature(mc["boundary"], order=2 * int(self.params.elem_order)),
            output_dtype=self.dtype,
        )


def side_table(geo, predicate, traction):
    """Per-boundary-side traction: *traction* on the sides whose centroid
    satisfies *predicate*, zero elsewhere (indexed by the geometry's side index)."""
    fv = geo.face_vertex_indices.numpy()
    ft = geo.face_tet_indices.numpy()
    bnd = np.nonzero(ft[:, 0] == ft[:, 1])[0]  # a boundary face has one tet
    assert len(bnd) == geo.boundary_side_count()
    X = geo.positions.numpy().astype(np.float64)
    table = np.zeros((geo.side_count(), 3))
    cent = X[fv[bnd]].mean(axis=1)
    table[bnd[predicate(cent)]] = traction
    return table


def make_field(tmp, device, n=(4, 3, 3), hi=(1.0, 1.0, 1.0), mixed=True, cls=TetField,
               traction=None, **extra):
    X, T = box_tets(n, hi=hi)
    params = {
        "output_root": str(tmp),
        "device": device,
        "dim": 3,
        "elem_order": 1,
        "tet_mesh": {"nodes": X, "elements": T},
        "dirichlet_bcs_dict": {lambda x, y, z: x < 1e-9: 0.0},
        "neumann_bcs_dict": {},
        "E": 1.0e3,
        "nu": 0.3,
        "B": (0.0, 0.0, 0.0),
        "relative_tol": 1e-10,
        "absolute_tol": 1e-30,
        "max_iter": 30,
        "linear_solver": "cg",
        "cg_backend_assembled": "native",
        "ew_enabled": False,
        "line_search_enabled": False,
        "load_steps": 1,
        "output_per_step": 0,
        "use_mixed_precision": mixed,
    }
    params.update(extra)
    if traction is not None:
        # A field without the table first, only to read the boundary sides.
        probe = cls(CONFIG, override_params={**params, "tet_side_traction": None})
        params["tet_side_traction"] = side_table(probe.geo, *traction)
        del probe
    s = cls(CONFIG, override_params=params)
    s._current_preprocessed_e = s.e
    s._tangent_skip_d2P = True
    return s


def set_smooth_u(s, amp=0.03):
    x = s._mesh_cache["points"].to(torch.float64)
    u = amp * torch.stack(
        [
            torch.sin(3.0 * x[:, 1] + 0.3) + 0.2 * x[:, 0],
            torch.cos(2.0 * x[:, 2] - 0.2) * x[:, 0],
            torch.sin(2.5 * x[:, 0]) + 0.5 * x[:, 1] * x[:, 2],
        ],
        dim=1,
    )
    t = torch.float64 if s.use_mixed_precision else torch.float32
    wp.copy(s.u.dof_values, wp.from_torch(u.to(t).contiguous(), dtype=s.u.dof_values.dtype))


# ---------------------------------------------------------------------------
# Reference (fem.integrate) and values-only assembly
# ---------------------------------------------------------------------------
def reference_residual(s):
    sd = s._integrand_scalar_dtype
    scalar = wp.float64 if s.use_mixed_precision else wp.float32
    return fem.integrate(
        s._stress_integrand,
        fields={"u": s.u, "v": s._mesh_cache["test"], "e": s.e},
        values={"mu": sd(s.mu), "kappa": sd(s.kappa)},
        quadrature=s._default_quadrature(),
        accumulate_dtype=scalar,
        output_dtype=wp.types.vector(length=3, dtype=scalar),
    )


def reference_tangent(s):
    mc = s._mesh_cache
    sd = s._integrand_scalar_dtype
    acc = s._tangent_accumulate_dtype()
    return fem.integrate(
        s._tangent_integrand,
        fields={"u": s.u, "du": mc["trial"], "v": mc["test"], "e": s.e},
        values={"mu": sd(s.mu), "kappa": sd(s.kappa)},
        accumulate_dtype=acc,
        output_dtype=acc,
        quadrature=s._default_quadrature(),
        bsr_options={"prune_numerical_zeros": False},
    )


def values_only_R(s):
    from core.fast_assembly import P1ValuesOnlyResidual, values_only_residual

    vor = values_only_residual(s)
    assert isinstance(vor, P1ValuesOnlyResidual)
    return vor.assemble(s)


def values_only_K(s):
    from core.fast_assembly import P1ValuesOnlyTangent, values_only_tangent

    vot = values_only_tangent(s)
    assert isinstance(vot, P1ValuesOnlyTangent)
    return vot.assemble(s)


def block_keys_values(K):
    nnz = K.nnz_sync()
    off = K.offsets.numpy()
    rows = np.repeat(np.arange(K.nrow), np.diff(off[: K.nrow + 1]))
    cols = K.columns.numpy()[:nnz]
    vals = K.values.numpy()[:nnz].astype(np.float64)
    return rows * K.ncol + cols, vals


def rel(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@pytest.fixture
def tmp(tmp_path):
    return tmp_path


# K's type (NeoHookean._tangent_accumulate_dtype on a Tetmesh): float64 by
# default in the float64 solve; ``tangent_f64=False`` keeps float32.
K32 = {"tangent_f64": False}
K64 = {"tangent_f64": True}


# ---------------------------------------------------------------------------
# Parity with fem.integrate
# ---------------------------------------------------------------------------
class TestParity:
    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("mixed", [True, False], ids=["mixed", "f32"])
    def test_residual(self, tmp, device, mixed):
        s = make_field(tmp, device, mixed=mixed)
        set_smooth_u(s)
        R = values_only_R(s).numpy()
        R_ref = reference_residual(s).numpy()
        r = rel(R, R_ref)
        print(f"[{device} {'mixed' if mixed else 'f32'}] R rel {r:.2e}")
        assert r <= (TOL_F64 if mixed else TOL_F32)

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize(
        "mixed, extra, tol",
        [(True, K32, TOL_F32), (True, {}, TOL_F64), (False, {}, TOL_F32), (False, K64, TOL_F32)],
        ids=["mixed-K32", "mixed-default-K64", "f32", "f32-K64"],
    )
    def test_tangent(self, tmp, device, mixed, extra, tol):
        s = make_field(tmp, device, mixed=mixed, **extra)
        expected = wp.float64 if (mixed and extra != K32) or extra == K64 else wp.float32
        assert s._tangent_accumulate_dtype() == expected
        set_smooth_u(s)
        K = values_only_K(s)
        K_ref = reference_tangent(s)
        assert K.scalar_type == K_ref.scalar_type
        keys, vals = block_keys_values(K)
        keys_ref, vals_ref = block_keys_values(K_ref)
        assert np.array_equal(keys, keys_ref)  # same pattern, no pruned block
        r = rel(vals, vals_ref)
        print(f"[{device} {extra} mixed={mixed}] K rel {r:.2e}")
        assert r <= tol
        # Exactly symmetric: block (r, c) is the transpose of (c, r).
        n = K.ncol
        rows, cols = keys // n, keys % n
        mirror = np.searchsorted(keys, cols * n + rows)
        assert np.array_equal(vals, np.transpose(vals[mirror], (0, 2, 1)))

    @pytest.mark.parametrize("device", DEVICES)
    def test_tangent_is_residual_derivative(self, tmp, device):
        s = make_field(tmp, device)  # float64 K by default
        set_smooth_u(s)
        K = values_only_K(s)
        u0 = wp.to_torch(s.u.dof_values).clone()
        g = torch.Generator().manual_seed(0)
        d = torch.randn(u0.shape, generator=g, dtype=torch.float64).to(u0.device)
        h = 1e-6
        out = []
        for sign in (1.0, -1.0):
            wp.to_torch(s.u.dof_values).copy_(u0 + sign * h * d)
            out.append(wp.to_torch(values_only_R(s)).clone())
        wp.to_torch(s.u.dof_values).copy_(u0)
        fd = (out[0] - out[1]) / (2 * h)
        Kd = wp.zeros_like(s.u.dof_values)
        bsr_mv(K, wp.from_torch(d.contiguous(), dtype=wp.vec3d), Kd)
        r = float(torch.linalg.norm(wp.to_torch(Kd) - fd) / torch.linalg.norm(fd))
        print(f"[{device}] K d vs central difference of R: {r:.2e}")
        assert r <= 1e-7

    @pytest.mark.parametrize("device", DEVICES)
    def test_projection_bit_identical(self, tmp, device):
        from core.fast_assembly import project_system_matrix_values_only
        from warp.sparse import bsr_copy

        s = make_field(tmp, device)
        set_smooth_u(s)
        K = values_only_K(s)
        K_ref = bsr_copy(K)
        fem.normalize_dirichlet_projector(s.bd_matrix)
        cache = {}
        project_system_matrix_values_only(K, s.bd_matrix, cache)
        assert cache["projection_state"]["reason"] is None  # the values-only branch ran
        fem.project_system_matrix(K_ref, s.bd_matrix)
        keys, vals = block_keys_values(K)
        keys_ref, vals_ref = block_keys_values(K_ref)
        assert np.array_equal(keys, keys_ref)
        assert np.array_equal(vals, vals_ref)


# ---------------------------------------------------------------------------
# Solves
# ---------------------------------------------------------------------------
def _count_paths(monkeypatch):
    import core.fast_assembly as fa

    calls = {"K": 0, "R": 0}
    orig_k, orig_r = fa.P1ValuesOnlyTangent.assemble, fa.P1ValuesOnlyResidual.assemble

    def k(self, field, skip_d2P=None):
        calls["K"] += 1
        return orig_k(self, field, skip_d2P)

    def r(self, field):
        calls["R"] += 1
        return orig_r(self, field)

    monkeypatch.setattr(fa.P1ValuesOnlyTangent, "assemble", k)
    monkeypatch.setattr(fa.P1ValuesOnlyResidual, "assemble", r)
    # And the volume integrands never reach fem.integrate (the Neumann load,
    # assembled once at set-up, still does).
    calls["integrate"] = []
    orig_integrate = fem.integrate

    def integrate(integrand, *a, **kw):
        calls["integrate"].append(getattr(integrand, "name", str(integrand)))
        return orig_integrate(integrand, *a, **kw)

    monkeypatch.setattr(fem, "integrate", integrate)
    return calls


def _assert_values_only(calls):
    assert calls["K"] >= 1 and calls["R"] >= 1
    volume = [n for n in calls["integrate"] if n.endswith(("__stress", "__tangent"))]
    assert not volume, volume


def _fem_integrate_only(monkeypatch):
    import core.fast_assembly as fa

    monkeypatch.setattr(fa, "values_only_tangent", lambda field: None)
    monkeypatch.setattr(fa, "values_only_residual", lambda field: None)


def _u(s):
    return wp.to_torch(s.u.dof_values).to(torch.float64).cpu().numpy()


@pytest.mark.parametrize("device", DEVICES)
def test_patch_affine_displacement(tmp, device, monkeypatch):
    """An affine u = A x on every boundary node: the nonlinear P1 solve
    reproduces it inside to round-off (constant F, so div P = 0)."""
    calls = _count_paths(monkeypatch)
    A = [[0.02, -0.01, 0.005], [0.004, -0.015, 0.01], [-0.006, 0.008, 0.012]]

    def on_bnd(x, y, z):
        lo = torch.minimum(torch.minimum(x, y), z)
        hi = torch.maximum(torch.maximum(x, y), z)
        return (lo < 1e-9) | (hi > 1.0 - 1e-9)

    value = tuple((lambda x, y, z, a=a: a[0] * x + a[1] * y + a[2] * z) for a in A)
    s = make_field(tmp, device, n=(3, 3, 3), dirichlet_bcs_dict={on_bnd: value},
                   relative_tol=1e-9, absolute_tol=1e-30)
    interior = ~on_bnd(*s._mesh_cache["points"].T)
    assert int(interior.sum()) > 0
    s.forward()
    x = s._mesh_cache["points"].to(torch.float64).cpu().numpy()
    target = x @ np.asarray(A).T
    err = np.abs(_u(s) - target).max() / np.abs(target).max()
    print(f"[{device}] patch test: {s.newton_iterations} Newton, max rel error {err:.2e}")
    _assert_values_only(calls)
    assert err <= 1e-10


@pytest.mark.parametrize("device", DEVICES)
def test_cantilever_same_newton_and_answer(tmp, device, monkeypatch):
    """A P1 cantilever (clamped at x = 0, tip traction on x = L through the side
    table): same Newton count and u to round-off as fem.integrate, and a tip
    deflection of the size beam theory gives for the stiff P1 discretization."""
    L, H = 4.0, 1.0
    t = (0.0, 0.0, -0.5)
    # Float64 K and Eisenstat-Walker Krylov tolerances, so both solves end at
    # the same discrete solution to round-off rather than anywhere inside the
    # Newton tolerance (the native CG on a float32 K floors near 1e-7).
    kw = dict(n=(16, 4, 4), hi=(L, H, H), relative_tol=1e-11, absolute_tol=1e-30,
              ew_enabled=True, traction=(lambda c: c[:, 0] > L - 1e-9, t))
    calls = _count_paths(monkeypatch)
    vo = make_field(tmp / "vo", device, **kw)
    vo.forward()
    _assert_values_only(calls)
    with monkeypatch.context() as m:
        _fem_integrate_only(m)
        ref = make_field(tmp / "ref", device, **kw)
        ref.forward()
    # The spy sees the fallback's volume integrands.
    assert any(n.endswith("__tangent") for n in calls["integrate"])
    u_vo, u_ref = _u(vo), _u(ref)
    r = float(np.abs(u_vo - u_ref).max() / np.abs(u_ref).max())
    # Euler-Bernoulli tip deflection q L^3 / (3 E I) with the end force q = t H^2.
    E, I = 1.0e3, H**4 / 12.0
    eb = abs(t[2]) * H * H * L**3 / (3.0 * E * I)
    tip = -u_vo[np.isclose(vo._mesh_cache["points"].cpu().numpy()[:, 0], L), 2].mean()
    print(f"[{device}] cantilever: Newton {vo.newton_iterations} vs {ref.newton_iterations}, "
          f"u rel Linf {r:.2e}, tip {tip:.4e} vs Euler-Bernoulli {eb:.4e}")
    assert vo.newton_iterations == ref.newton_iterations
    assert r <= 1e-9
    assert 0.5 * eb < tip < 1.1 * eb


def _experiment():
    exp = REPO_ROOT / "experiments" / "bodyfitted_vs_nitsche"
    try:
        sys.path.insert(0, str(exp))
        import compare_bodyfitted_nitsche as cbn
    except Exception as exc:  # noqa: BLE001 - optional dependencies (tetgen, trimesh, pymeshlab)
        pytest.skip(f"experiment script not importable: {exc}")
    finally:
        if str(exp) in sys.path:
            sys.path.remove(str(exp))
    return cbn


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("k64", [False, True], ids=["K32-explicit", "K64-default"])
def test_experiment_tet_neohookean(tmp, device, monkeypatch, k64):
    """The body-fitted experiment's own ``TetNeoHookean``: clamp mask, side
    traction table, body force, two load steps, order-2 quadrature, float64
    kinematics, float64 K by default (float32 with ``tangent_f64=False``) and
    the workflow config, at the experiment's Newton tolerance (rel 1e-6).
    Values-only and fem.integrate: same Newton count; u agrees to well inside
    that tolerance (K differs at float64, or float32, round-off)."""
    cbn = _experiment()
    from core.fast_assembly import p1_unsupported_reason

    X, T = box_tets((12, 3, 3), hi=(3.0, 1.0, 1.0))
    clamp = torch.as_tensor(X[:, 0] < 1e-9, device=device)

    def build(path):
        params = {
            "project_name": "tet", "output_root": str(path), "dim": 3, "elem_order": 1,
            "device": device, "tet_mesh": {"nodes": X, "elements": T},
            "dirichlet_bcs_dict": {lambda x, y, z, m=clamp: m: 0.0}, "neumann_bcs_dict": {},
            "load_steps": 2, "line_search_enabled": False, "update_damping_limit": 0.0,
            "linear_solver": "cg", "ew_enabled": False, "cg_backend_assembled": "native",
            "use_mixed_precision": True, "relative_tol": 1e-6, "absolute_tol": 1e-30,
            "max_iter": 30, "E": 2.0e3, "nu": 0.35, "B": (0.0, -0.5, 0.0),
            "tet_side_traction": None, **({} if k64 else {"tangent_f64": False}),
        }
        probe = cbn.TetNeoHookean("src.agents_wrapper.fem_workflow.config", override_params=params)
        params["tet_side_traction"] = side_table(probe.geo, lambda c: c[:, 0] > 3.0 - 1e-9,
                                                 (0.0, 0.0, -2.0))
        del probe
        return cbn.TetNeoHookean("src.agents_wrapper.fem_workflow.config", override_params=params)

    calls = _count_paths(monkeypatch)
    vo = build(tmp / "vo")
    assert p1_unsupported_reason(vo) is None
    vo.forward()
    _assert_values_only(calls)
    assert vo._mesh_cache["K"].scalar_type == (wp.float64 if k64 else wp.float32)
    with monkeypatch.context() as m:
        _fem_integrate_only(m)
        ref = build(tmp / "ref")
        ref.forward()
    r = float(np.abs(_u(vo) - _u(ref)).max() / np.abs(_u(ref)).max())
    print(f"[{device}] TetNeoHookean: Newton {vo.newton_iterations} vs {ref.newton_iterations}, "
          f"u rel Linf {r:.2e}")
    assert vo.newton_iterations == ref.newton_iterations
    assert r <= 1e-7


def test_only_p1_tets_default_to_float64_k(tmp):
    """The float64 default is the P1 tet field's: P2 tets and float32 solves keep
    float32 unless asked, and an explicit tangent_f64=False wins."""
    assert make_field(tmp / "a", "cpu", n=(2, 2, 2))._tangent_accumulate_dtype() == wp.float64
    assert make_field(tmp / "b", "cpu", n=(2, 2, 2), **K32)._tangent_accumulate_dtype() == wp.float32
    assert make_field(tmp / "c", "cpu", n=(2, 2, 2), mixed=False)._tangent_accumulate_dtype() == wp.float32
    assert make_field(tmp / "d", "cpu", n=(2, 2, 2), elem_order=2)._tangent_accumulate_dtype() == wp.float32
    assert make_field(tmp / "e", "cpu", n=(2, 2, 2), elem_order=2,
                      **K64)._tangent_accumulate_dtype() == wp.float64


# ---------------------------------------------------------------------------
# Fallback
# ---------------------------------------------------------------------------
class TestFallback:
    def test_p2_falls_back(self, tmp):
        from core.fast_assembly import values_only_residual, values_only_tangent

        s = make_field(tmp, "cpu", n=(2, 2, 2), elem_order=2)
        assert values_only_tangent(s) is None
        assert values_only_residual(s) is None
        assert any("P1" in m for m in s._values_only_logged)

    def test_p2_solve_uses_fem_integrate(self, tmp, monkeypatch):
        import core.fast_assembly as fa

        def boom(*a, **k):
            raise AssertionError("values-only kernel used on P2")

        monkeypatch.setattr(fa.P1ValuesOnlyTangent, "assemble", boom)
        monkeypatch.setattr(fa.P1ValuesOnlyResidual, "assemble", boom)
        s = make_field(tmp, "cpu", n=(4, 2, 2), hi=(2.0, 1.0, 1.0), elem_order=2,
                       relative_tol=1e-6, traction=(lambda c: c[:, 0] > 2.0 - 1e-9, (0.0, 0.0, -1.0)))
        s.forward()
        assert s.final_relative_residual <= 1e-6

    def test_overridden_hooks_fall_back(self, tmp):
        from core.fast_assembly import p1_unsupported_reason

        class Extra(TetField):
            def _add_to_tangent(self, K):
                pass

        class Quad(TetField):
            def _default_quadrature(self):
                return fem.ExplicitQuadrature(
                    self._mesh_cache["domain"],
                    points=wp.zeros((self.geo.cell_count(), 1), dtype=wp.vec3d),
                    weights=wp.zeros((self.geo.cell_count(), 1), dtype=wp.float64),
                )

        s = make_field(tmp, "cpu", n=(2, 2, 2))
        assert p1_unsupported_reason(s) is None
        s.__class__ = Extra
        assert "overrides _add_to_tangent" in p1_unsupported_reason(s)
        s.__class__ = Quad
        assert "quadrature" in p1_unsupported_reason(s)
        s.__class__ = TetField
        s._stress_integrand = s._make_stress_integrand(3, wp.float64, spatial_material=True)
        assert "_stress_integrand" in p1_unsupported_reason(s)
