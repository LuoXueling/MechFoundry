"""Shared pytest isolation for process-global AMGX backends."""

import os
import subprocess
import sys

import pytest


_PYAMGX_CHILD = "IMPLICIT_PYAMGX_TEST_CHILD"
_PYAMGX_PREFIX = "src/warp_wrapper/tests/test_preconditioners.py::TestAMGXSolve"


def pytest_pyfunc_call(pyfuncitem):
    """Run direct pyamgx tests in a clean AMGX process.

    pyamgx and JAX-AMG both own AMGX's process-global initialization.  Either
    binding can make the other's later initialization fail or become unstable,
    so a combined suite must not exercise them in one interpreter.
    """
    if os.environ.get(_PYAMGX_CHILD) or not pyfuncitem.nodeid.startswith(
        _PYAMGX_PREFIX
    ):
        return None

    env = os.environ.copy()
    env[_PYAMGX_CHILD] = "1"
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", pyfuncitem.nodeid],
        cwd=pyfuncitem.config.rootpath,
        env=env,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        pytest.fail(
            f"isolated pyamgx test failed\nstdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
        )
    return True


# ---------------------------------------------------------------------------
# GPU marker and gate (C0)
# ---------------------------------------------------------------------------
#
# ``@pytest.mark.gpu`` marks a test that needs CUDA.  Without a visible CUDA
# device it is skipped.  The GPUs are shared, so with MF_GPU_GATE=1 the first
# gpu test of a session waits until the GPU this process will use shows no
# other compute process and at most 5 % utilisation in three samples 10 s apart
# (the plan's GPU rule).  Our own process is excluded, so the gate cannot wait
# on itself.  Existing tests are not re-marked.

_GPU_GATE_PASSED = False


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: test needs a CUDA device (GPU-gated)")


def _visible_gpu_index():
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    first = vis.split(",")[0].strip() if vis else "0"
    return first or "0"


def _gpu_busy(index):
    def q(args):
        return subprocess.run(
            ["nvidia-smi", *args], capture_output=True, text=True, timeout=30
        ).stdout
    uuid = None
    util = 0
    for line in q(["--query-gpu=index,uuid,utilization.gpu",
                   "--format=csv,noheader,nounits"]).splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and parts[0] == index:
            uuid, util = parts[1], int(parts[2])
    others = 0
    mine = {os.getpid(), os.getppid()}
    for line in q(["--query-compute-apps=gpu_uuid,pid",
                   "--format=csv,noheader"]).splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0] == uuid and int(parts[1]) not in mine:
            others += 1
    return others > 0 or util > 5


def _wait_for_idle_gpu():
    import time

    index = _visible_gpu_index()
    while True:
        busy = False
        for i in range(3):
            if _gpu_busy(index):
                busy = True
                break
            if i < 2:
                time.sleep(10)
        if not busy:
            return
        time.sleep(60)


@pytest.fixture(autouse=True)
def _gpu_gate(request):
    global _GPU_GATE_PASSED
    if request.node.get_closest_marker("gpu") is None:
        yield
        return
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    if os.environ.get("MF_GPU_GATE") == "1" and not _GPU_GATE_PASSED:
        _wait_for_idle_gpu()
        _GPU_GATE_PASSED = True
    yield


def _keep_warp_device():
    import warp as wp

    before = wp.get_device()
    yield
    if wp.get_device() != before:
        wp.set_device(before)


# Keep a test's ``wp.set_device`` (a solver built with device="cpu") from
# changing the default device of the tests that follow it.  The per-test
# restore cannot undo a module- or class-scoped fixture (it is set up before
# the per-test fixture), so the default device is also restored per module.
_restore_warp_device = pytest.fixture(autouse=True)(_keep_warp_device)
_restore_warp_device_module = pytest.fixture(autouse=True, scope="module")(
    _keep_warp_device
)
