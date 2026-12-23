"""Newton stops with "stalled at the precision floor" (batch-2 fix 2).

A relative tolerance below what a float32 residual resolves used to loop to
``max_iter`` and raise.  Now step() accepts the iterate once the residual has
not decreased for ``_PRECISION_FLOOR_WINDOW`` iterations below sqrt(eps), logs
a warning and sets ``newton_stalled_at_floor``.

CPU only:
    conda activate mechfoundry-warp117 && cd src/warp_wrapper
    CUDA_VISIBLE_DEVICES="" pytest tests/test_newton_precision_floor.py -v
"""

import sys
from pathlib import Path

import pytest
import warp as wp

WRAPPER_ROOT = Path(__file__).resolve().parent.parent
if str(WRAPPER_ROOT) not in sys.path:
    sys.path.insert(0, str(WRAPPER_ROOT))

from core.abstract_field import AbstractField  # noqa: E402
from tests.test_nitsche_rules_energy import _field  # noqa: E402

wp.init()

_R32 = wp.zeros(1, dtype=wp.vec3, device="cpu")
_R64 = wp.zeros(1, dtype=wp.vec3d, device="cpu")


@pytest.mark.parametrize(
    "hist, R, stalled",
    [
        # the f32 sphere: flat near 4.5e-5 after Newton reached it
        ([1.0, 0.22, 1.1e-4, 4.7e-5, 4.2e-5, 4.7e-5, 4.9e-5, 4.8e-5], _R32, True),
        ([1.0, 0.22, 1.1e-4, 4.7e-5, 4.2e-5, 4.7e-5, 4.9e-5], _R32, False),  # window not full
        ([1.0, 0.22, 1.1e-4, 4.7e-5, 4.2e-5, 4.7e-5, 3.7e-5, 4.8e-5], _R32, False),  # 12 % lower
        ([1.0, 0.5, 0.4, 0.45, 0.42, 0.41], _R32, False),  # stuck far above the floor
        ([1.0, 1e-3, 4e-4, 4.1e-4, 4.2e-4, 4.0e-4], _R32, False),  # above sqrt(eps32)
        ([1.0, 1e-3, 3e-4, 3.1e-4, 3.2e-4, 3.0e-4], _R32, True),
        ([1.0, 1e-3, 3e-6, 3.1e-6, 3.2e-6, 3.0e-6], _R64, False),  # float64: not at its floor
        ([1.0, 1e-6, 1e-9, 1.1e-9, 1.0e-9, 1.2e-9], _R64, True),
    ],
)
def test_criterion(hist, R, stalled):
    assert AbstractField._newton_at_precision_floor(AbstractField, hist, R) is stalled


def test_f32_sphere_stops_at_floor(tmp_path):
    """relative_tol=1e-8 on the float32 sphere: accepted at the floor with
    a warning, well before max_iter, instead of raising."""
    s = _field(tmp_path, "sphere", depth=4, init_depth=2, use_mixed_precision=False,
               tangent_f64=False, relative_tol=1e-8, absolute_tol=1e-30, max_iter=20,
               load_steps=1)
    s.forward()
    assert s.newton_stalled_at_floor
    assert s.newton_iterations < 12
    assert 1e-8 < s.final_relative_residual < 3.5e-4
    assert not s.newton_stopped_early


def test_full_step_without_line_search_never_takes_a_non_finite_state():
    """line_search_enabled=False takes the full Newton step, but one whose
    residual is not finite (an element inverted at a quadrature point) is
    halved until it is finite.  Before, the NaN state was accepted and the
    next iteration raised on its NaN residual.  A finite full step is
    unchanged."""
    import math

    from core.abstract_field import NewtonLineSearch
    from core.utils import dotdict

    class Stub:
        params = dotdict(line_search_enabled=False, line_search_min_alpha=1e-6)

    def make(limit):
        state = {"alpha": 0.0, "calls": []}

        def apply(a):
            state["alpha"] += a
            state["calls"].append(a)
            r = float("nan") if state["alpha"] > limit else 1.0 - state["alpha"]
            return r, r

        def revert(a):
            state["alpha"] -= a

        ls = NewtonLineSearch(residual_norm=1.0, relative_residual=1.0, abs_tol=0.0, residual_norm_0=1.0,
                              R=None, du=None, apply=apply, revert=revert, move=None, evaluate=None)
        return ls, state

    ls, st = make(limit=0.1)  # the full step and the next three halvings are not finite
    ok, res, rel, a = AbstractField._line_search(Stub(), ls)
    assert ok and a == 0.0625 and st["alpha"] == 0.0625 and math.isfinite(res)
    assert st["calls"] == [1.0, 0.5, 0.25, 0.125, 0.0625]
    ls, st = make(limit=2.0)  # finite full step: taken as before
    assert AbstractField._line_search(Stub(), ls) == (True, 0.0, 0.0, 1.0) and st["calls"] == [1.0]
    ls, st = make(limit=-1.0)  # never finite: the search fails with u where it started
    ok, res, rel, a = AbstractField._line_search(Stub(), ls)
    assert not ok and a == 0.0 and st["alpha"] == 0.0 and res == 1.0
