"""GPU errors inside GMG are raised, not taken for GMG failures.

``gmg.update`` disables GMG on a mesh after a failure (a Lanczos breakdown, a
coarse matrix that is not positive definite, after one float64 retry of a
float32 hierarchy) and ``gmg.solve`` returns None after a failed solve, so the
solve is redone with the fallback backend.  Out of device memory, a CUDA error
or a failed Warp allocation is not such a failure: the fallback runs on the
same device.  These tests raise each kind inside a stub hierarchy and check
that it propagates and that GMG stays enabled, and that a genuine failure
still falls back as before.  CPU only, no mesh.

    cd src/warp_wrapper && pytest tests/test_gmg_gpu_errors.py -q
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import warp as wp

WRAPPER_ROOT = Path(__file__).resolve().parent.parent
if str(WRAPPER_ROOT) not in sys.path:
    sys.path.insert(0, str(WRAPPER_ROOT))

from core import gmg  # noqa: E402

wp.init()


def _gpu_errors():
    errs = [
        torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 4.65 GiB"),
        RuntimeError("CUDA error: an illegal memory access was encountered"),
        RuntimeError("Failed to allocate 1073741824 bytes on device 'cuda:0'"),
        RuntimeError("CUDA error detected: 2"),  # wp.config.verify_cuda
        RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`"),
    ]
    if hasattr(torch, "AcceleratorError"):
        errs.append(torch.AcceleratorError("CUDA error: an illegal memory access was encountered"))
    return errs


GPU_ERRORS = _gpu_errors()
GMG_FAILURES = [
    RuntimeError("Lanczos breakdown at step 3"),
    torch.linalg.LinAlgError("linalg.cholesky: The factorization could not be completed "
                             "because the input is not positive-definite"),
    gmg.IndefinitePreconditioner("V-cycle not positive definite"),
    ValueError("octree cut has 10 nodes, K has 12 block rows"),
]


class _Hierarchy:
    """Stands in for ``GMGHierarchy``: ``update_values`` raises ``err``."""

    def __init__(self, err, precision="f64"):
        self.err = err
        self._precision = precision
        self.opts = SimpleNamespace(precision=None, lanczos_steps=12, stop="residual", rz_cap=None)
        self._values_ready = True
        self._timings = {}
        self.calls = 0

    def update_values(self, K, light=False, lanczos_steps=None):
        self.calls += 1
        if self.err is not None:
            raise self.err


def _cache(h):
    return {"field_ref": lambda: None, "hierarchy": h, "options": {}, "tol": None, "maxiter": None,
            "fallback": "amgx", "refresh_every": 8, "disabled": None, "update_count": 0,
            "K_outer": None, "timings": {}, "last": {}, "history": [], "light_retries": 0}


@pytest.mark.parametrize("err", GPU_ERRORS, ids=lambda e: type(e).__name__ + ":" + str(e)[:24])
def test_is_gpu_error(err):
    assert gmg.is_gpu_error(err)


@pytest.mark.parametrize("err", GMG_FAILURES, ids=lambda e: type(e).__name__)
def test_gmg_failures_are_not_gpu_errors(err):
    assert not gmg.is_gpu_error(err)


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("err", GPU_ERRORS, ids=lambda e: type(e).__name__ + ":" + str(e)[:24])
def test_update_raises_gpu_errors(err, precision):
    h = _Hierarchy(err, precision)
    cache = _cache(h)
    with pytest.raises(type(err)) as info:
        gmg.update(cache, K=None)
    assert info.value is err
    assert cache["disabled"] is None  # GMG stays on for this mesh
    assert h.calls == 1 and h.opts.precision is None  # no float64 retry


@pytest.mark.parametrize("err", GMG_FAILURES, ids=lambda e: type(e).__name__)
def test_update_disables_gmg_on_a_gmg_failure(err):
    h = _Hierarchy(err, "f64")
    cache = _cache(h)
    assert gmg.update(cache, K=None) is False
    assert cache["disabled"] == f"{type(err).__name__}: {err}"
    assert h.calls == 1


def test_update_retries_a_float32_failure_in_float64_then_disables():
    h = _Hierarchy(RuntimeError("Lanczos breakdown at step 3"), "f32")
    cache = _cache(h)
    assert gmg.update(cache, K=None) is False
    assert h.calls == 2 and h.opts.precision == "f64" and cache["options"]["precision"] == "f64"
    assert cache["disabled"].startswith("RuntimeError: Lanczos breakdown")


def test_update_raise_errors_keeps_raising_gmg_failures():
    err = RuntimeError("Lanczos breakdown at step 3")
    cache = _cache(_Hierarchy(err, "f32"))
    with pytest.raises(RuntimeError):
        gmg.update(cache, K=None, raise_errors=True)
    assert cache["disabled"] is None and cache["force_full"] is True


def _solve_setup(monkeypatch, err):
    """A cache whose hierarchy is ready and a ``solve_gmg`` that raises ``err``."""
    h = _Hierarchy(None, "f64")
    cache = _cache(h)
    calls = []

    def solve_gmg(*a, **kw):
        calls.append(1)
        raise err

    monkeypatch.setattr(gmg, "solve_gmg", solve_gmg)
    K = SimpleNamespace(scalar_type=wp.float64, nrow=4)
    b = wp.zeros(4, dtype=wp.vec3d, device="cpu")
    return cache, K, b, calls


@pytest.mark.parametrize("err", GPU_ERRORS, ids=lambda e: type(e).__name__ + ":" + str(e)[:24])
def test_solve_raises_gpu_errors(monkeypatch, err):
    cache, K, b, calls = _solve_setup(monkeypatch, err)
    with pytest.raises(type(err)) as info:
        gmg.solve(K, b, cache)
    assert info.value is err and len(calls) == 1
    assert cache["disabled"] is None and not cache["history"]


@pytest.mark.parametrize("err", [RuntimeError("PCG breakdown"), gmg.IndefinitePreconditioner("not SPD")],
                         ids=lambda e: type(e).__name__)
def test_solve_falls_back_on_a_gmg_failure(monkeypatch, err):
    cache, K, b, calls = _solve_setup(monkeypatch, err)
    assert gmg.solve(K, b, cache) is None
    assert cache["last"] == {"failed": str(err)} and cache["force_full"] is True
    assert cache["disabled"] is None


def test_solve_raises_a_gpu_error_of_the_lambda_re_estimate(monkeypatch):
    # an indefinite V-cycle re-estimates λmax (update with raise_errors); a GPU
    # error there is raised rather than ending this solve with the fallback
    cache, K, b, calls = _solve_setup(monkeypatch, gmg.IndefinitePreconditioner("not SPD"))
    oom = torch.OutOfMemoryError("CUDA out of memory")
    cache["hierarchy"].err = oom
    with pytest.raises(torch.OutOfMemoryError):
        gmg.solve(K, b, cache)
    assert len(calls) == 1 and cache["disabled"] is None
