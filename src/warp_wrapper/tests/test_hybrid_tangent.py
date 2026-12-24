"""The Newton loop's hooks and the hybrid Nitsche tangent (plan stage C9).

CPU only (Warp "cpu" device, native Jacobi CG, double precision), on the box of
``test_nitsche_rules_energy.py``: a clamped face and a face pulled by (0.05, 0.02),
an initial Dirichlet gap of 0.43 h at depth 4, where the exact tangent alone
fails (the energy section of the nitsche_rules docstring).

* the tangent is Gauss-Newton on each load step's first update and exact
  afterwards, and exact on the converged (tape) pass that the adjoint reuses;
* a rejected exact iteration is redone with the Gauss-Newton tangent, without
  recording or counting the iteration twice;
* the early-exit hook accepts the iterate after the last update;
* an initial guess changes where CG starts, not the solution.

Run with:
    conda activate mechfoundry-warp117 && cd src/warp_wrapper
    pytest tests/test_hybrid_tangent.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import warp as wp

WRAPPER_ROOT = Path(__file__).resolve().parent.parent
if str(WRAPPER_ROOT) not in sys.path:
    sys.path.insert(0, str(WRAPPER_ROOT))

from tests.test_nitsche_rules_energy import _field  # noqa: E402

wp.init()

_SOLVE = dict(
    relative_tol=1e-8,
    absolute_tol=1e-14,
    max_iter=20,
    ew_enabled=False,
    load_steps=1,
)


def _box(tmp, **extra):
    params = dict(_SOLVE)
    params.update(extra)
    return _field(tmp, "box", depth=4, init_depth=2, **params)


def _spy_tangent(s):
    """Record (iteration, converged pass, skip_d2P) of every Nitsche tangent,
    on either path: the values-only tangent (C8) or ``_add_to_tangent``.
    Returns ``(calls, undo)``; ``undo()`` removes the values-only spy."""
    import core.fast_assembly as fa

    calls = []

    def record():
        calls.append(
            (s.newton_iteration, s.newton_converged_pass, bool(s._tangent_skip_d2P))
        )

    orig = s._add_to_tangent

    def spy(K, skip_d2P=None):
        record()
        return orig(K, skip_d2P=skip_d2P)

    s._add_to_tangent = spy
    orig_vot = fa.values_only_tangent

    class _Spy:
        def __init__(self, vot):
            self.vot = vot

        def assemble(self, field, skip_d2P=None):
            record()
            return self.vot.assemble(field, skip_d2P=skip_d2P)

    def values_only_tangent(field):
        vot = orig_vot(field)
        return _Spy(vot) if (vot is not None and field is s) else vot

    fa.values_only_tangent = values_only_tangent
    return calls, lambda: setattr(fa, "values_only_tangent", orig_vot)


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    # The CPU field sets Warp's default device; scope it so this module-scoped
    # fixture does not leave "cpu" as the default for later test modules.
    with wp.ScopedDevice("cpu"):
        s = _box(tmp_path_factory.mktemp("ref"))
        calls, undo = _spy_tangent(s)
        try:
            s.forward()
        finally:
            undo()
    return s, calls, s.u.dof_values.numpy().copy()


def test_hybrid_rule(reference):
    s, calls, _ = reference
    # Gauss-Newton on the first update only, exact afterwards.
    assert calls[0] == (0, False, True)
    assert all(not skip for _, _, skip in calls[1:])
    assert s.newton_tangent_redos == 0
    # Exact Newton converges quadratically once the gap is small (the
    # Gauss-Newton tangent alone gave 3 / 4 updates to 1e-6 / 1e-8 here).
    assert len(s.line_search_alphas) <= 3, s.relative_residual_history
    assert s.final_relative_residual < 1e-8


def test_converged_pass_is_exact(tmp_path):
    """The tape pass (whose K the adjoint reuses) uses the exact tangent,
    also when the step converges right after its first (Gauss-Newton) update."""
    s = _box(tmp_path, relative_tol=0.5)  # converges at iteration 1
    calls, undo = _spy_tangent(s)
    # A plain NitscheNeoHookean keeps e = 1; the tape pass reads e as the
    # SDF, so copy the SDF in first (as ShapeOpt holds it).
    e = wp.to_torch(s.e.dof_values)
    e.copy_(s._sdf_nodal.to(e.dtype).reshape(e.shape))
    s.e.dof_values.requires_grad = True
    tape = wp.Tape()
    try:
        s.step(tape=tape)
    finally:
        undo()
    assert calls[0] == (0, False, True)
    assert calls[-1] == (1, True, False)


def test_redo_with_gauss_newton(tmp_path, reference):
    """A rejected exact iteration is repeated with K_GN and counted once."""
    import core.abstract_field as af

    s = _box(tmp_path)
    calls, undo = _spy_tangent(s)
    orig = af.solve_linear_system
    failed = []

    def failing(K, b, **kw):
        if not s._tangent_skip_d2P and not failed:
            failed.append(s.newton_iteration)
            raise RuntimeError("simulated PCG breakdown")
        return orig(K, b, **kw)

    af.solve_linear_system = failing
    try:
        s.forward()
    finally:
        af.solve_linear_system = orig
        undo()
    assert failed == [1]
    assert s.newton_tangent_redos == 1
    # Iteration 1 assembled twice: exact (rejected), then Gauss-Newton.
    assert calls[1:3] == [(1, False, False), (1, False, True)]
    # Each residual is recorded once, one line-search entry per update.
    assert len(s.residual_history) == len(s.line_search_alphas) + 1
    assert len(set(s.residual_history)) == len(s.residual_history)
    ref = reference[2]
    u = s.u.dof_values.numpy()
    assert np.abs(u - ref).max() <= 1e-6 * np.abs(ref).max()


def test_early_exit_reports_residual_after_last_update(tmp_path):
    s = _box(tmp_path)
    s._newton_stop_early = lambda it, r, rr: it >= 1
    s.forward()
    assert s.newton_stopped_early
    assert len(s.line_search_alphas) == 1
    # Residual before the update, then the one after it -- which is final.
    assert len(s.residual_history) == 2
    assert s.final_residual == s.residual_history[-1]
    assert s.final_residual < s.residual_history[0]


def test_initial_guess_changes_only_the_start(tmp_path, reference):
    s = _box(tmp_path)
    seen = []

    def guess(iteration):
        # A deliberately poor guess, also non-zero on constrained DOFs: those
        # entries must be masked away.
        x0 = wp.full(s.space.node_count(), value=s.dtype(1.0, -2.0, 0.5))
        seen.append(iteration)
        return x0

    s._linear_solve_initial_guess = guess
    s.forward()
    assert seen
    ref = reference[2]
    u = s.u.dof_values.numpy()
    assert np.abs(u - ref).max() <= 1e-6 * np.abs(ref).max()


def test_tape_refuses_placeholder_e(tmp_path):
    """A plain field's e is the placeholder density 1.0, not the SDF the tape
    pass reads (batch-2 fix 3): taping it raises instead of silently
    differentiating an empty body."""
    s = _box(tmp_path, relative_tol=0.5)
    s.e.dof_values.requires_grad = True
    with pytest.raises(RuntimeError, match="does not hold this field's SDF"):
        s.step(tape=wp.Tape())


def test_gpu_error_is_not_redone(tmp_path):
    """A GPU error in the linear solve of an exact iteration ends the step at
    once with the original exception: no Gauss-Newton redo, no wrapping."""
    import core.abstract_field as af

    s = _box(tmp_path)
    orig = af.solve_linear_system
    calls = []

    def failing(K, b, **kw):
        calls.append((s.newton_iteration, bool(s._tangent_skip_d2P)))
        if not s._tangent_skip_d2P:
            raise RuntimeError("CUDA error: out of memory")
        return orig(K, b, **kw)

    af.solve_linear_system = failing
    try:
        with pytest.raises(RuntimeError, match="^CUDA error: out of memory$"):
            s.forward()
    finally:
        af.solve_linear_system = orig
    # Iteration 0 (Gauss-Newton) solved; iteration 1 (exact) failed once.
    assert calls == [(0, True), (1, False)]
    assert s.newton_tangent_redos == 0
