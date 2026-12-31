"""core.launch_cache.launch against wp.launch.

Every case launches the same kernels through both and compares the outputs bit for bit, with
the arguments changed between calls in each way the cache distinguishes (arrays with another
pointer, shape or dtype, array descriptors, scalars of another value, structs, another launch
size, a generic kernel's overloads, a site cycling through several argument sets), plus the
fall-backs (a recording wp.Tape, the CPU).  The CUDA cases run
with ``MF_RUN_GPU=1`` (start them through the GPU gate):

    cd src/warp_wrapper && MF_RUN_GPU=1 pytest tests/test_launch_cache.py -q
"""

import gc
import os
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest
import warp as wp
from warp._src.types import Any
from warp._src.types import array_t

WRAPPER_ROOT = Path(__file__).resolve().parent.parent
if str(WRAPPER_ROOT) not in sys.path:
    sys.path.insert(0, str(WRAPPER_ROOT))

from core import launch_cache  # noqa: E402
from core.launch_cache import launch  # noqa: E402

wp.init()

GPU = os.environ.get("MF_RUN_GPU") == "1" and wp.is_cuda_available()
gpu = pytest.mark.skipif(not GPU, reason="GPU test (MF_RUN_GPU=1)")


@wp.struct
class Coef:
    a: wp.float64
    b: wp.vec3d


@wp.kernel
def _axpb(x: wp.array(dtype=wp.float64), s: wp.float64, k: int, c: Coef, y: wp.array(dtype=wp.float64)):
    i = wp.tid()
    y[i] = s * x[i] + wp.float64(k) + c.a * c.b[i % 3]


@wp.kernel(enable_backward=False)
def _scale_generic(x: wp.array(dtype=Any), s: Any, y: wp.array(dtype=Any)):
    i = wp.tid()
    y[i] = s * x[i]


@wp.kernel
def _square(x: wp.array(dtype=float), y: wp.array(dtype=float)):
    i = wp.tid()
    y[i] = x[i] * x[i]


def _coef(a, b):
    c = Coef()
    c.a = wp.float64(a)
    c.b = wp.vec3d(*b)
    return c


def _run_axpb(fn, dev, calls):
    out = []
    for n, s, k, c in calls:
        x = wp.array(np.linspace(0.0, 1.0, n) ** 2 + s, dtype=wp.float64, device=dev)
        y = wp.zeros(n, dtype=wp.float64, device=dev)
        for _ in range(2):
            fn(_axpb, dim=n, inputs=[x, wp.float64(s), k, c], outputs=[y], device=dev)
        out.append(y.numpy().copy())
    return out


CALLS = [
    (17, 1.5, 2, _coef(0.5, (1, 2, 3))),
    (17, 1.5, 2, _coef(0.5, (1, 2, 3))),
    (17, -2.0, 2, _coef(0.5, (1, 2, 3))),
    (33, -2.0, 7, _coef(0.25, (3, 2, 1))),
    (5, 0.0, 0, _coef(1.0, (0, 0, 1))),
]


def _same(a, b):
    assert len(a) == len(b)
    for u, v in zip(a, b):
        assert u.dtype == v.dtype and u.shape == v.shape
        assert np.array_equal(u.view(np.uint8), v.view(np.uint8))


@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda:0", marks=gpu)])
def test_changing_arguments_match_wp_launch(dev):
    launch_cache.clear()
    _same(_run_axpb(launch, dev, CALLS), _run_axpb(wp.launch, dev, CALLS))


@gpu
def test_same_arrays_reused_and_rewritten():
    # Same array objects every call, contents changed in between: the packed pointers are unchanged
    # and the kernel must read the new contents.
    launch_cache.clear()
    dev = "cuda:0"
    x = wp.zeros(64, dtype=wp.float64, device=dev)
    y = wp.zeros(64, dtype=wp.float64, device=dev)
    c = _coef(0.0, (0, 0, 0))
    for v in (1.0, 2.0, 3.0):
        x.fill_(v)
        launch(_axpb, dim=64, inputs=[x, wp.float64(2.0), 1, c, y], device=dev)
        assert np.all(y.numpy() == 2.0 * v + 1.0)


@gpu
def test_generic_kernel_overloads():
    launch_cache.clear()
    dev = "cuda:0"
    res = {}
    for fn in (launch, wp.launch):
        r = []
        for dt, s in ((wp.float32, 1.5), (wp.float64, 1.5), (wp.float32, -3.0), (wp.float64, 0.1)):
            x = wp.array(np.arange(10, dtype=np.float64) / 7.0, dtype=dt, device=dev)
            y = wp.zeros(10, dtype=dt, device=dev)
            fn(_scale_generic, dim=10, inputs=[x, dt(s), y], device=dev)
            r.append(y.numpy().copy())
        res[fn] = r
    _same(res[launch], res[wp.launch])


@gpu
def test_launch_size_and_zero_size():
    launch_cache.clear()
    dev = "cuda:0"
    x = wp.array(np.arange(32, dtype=np.float32), device=dev)
    for n in (32, 8, 0, 32):
        y = wp.zeros(32, dtype=float, device=dev)
        launch(_square, dim=n, inputs=[x, y], device=dev)
        ref = np.zeros(32, dtype=np.float32)
        ref[:n] = np.arange(n, dtype=np.float32) ** 2
        assert np.array_equal(y.numpy(), ref)


@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda:0", marks=gpu)])
def test_tape_records_through_the_fallback(dev):
    launch_cache.clear()
    x = wp.array([1.0, 2.0, 3.0], dtype=float, device=dev, requires_grad=True)
    y = wp.zeros(3, dtype=float, device=dev, requires_grad=True)
    launch(_square, dim=3, inputs=[x, y], device=dev)  # a cached slot exists before the tape
    y.zero_()
    tape = wp.Tape()
    with tape:
        launch(_square, dim=3, inputs=[x, y], device=dev)
    tape.backward(grads={y: wp.array([1.0, 1.0, 1.0], dtype=float, device=dev)})
    assert np.allclose(x.grad.numpy(), [2.0, 4.0, 6.0])


@wp.kernel
def _recip(s: wp.float64, y: wp.array(dtype=wp.float64)):
    y[wp.tid()] = wp.float64(1.0) / s


@gpu
def test_signed_zero_scalars_repacked():
    # -0.0 == 0.0 in Python: the key must still tell them apart (1/s gives +inf and -inf).
    launch_cache.clear()
    dev = "cuda:0"
    y = wp.zeros(1, dtype=wp.float64, device=dev)
    for s in (0.0, -0.0, wp.float64(0.0), wp.float64(-0.0), 0.0):
        launch(_recip, dim=1, inputs=[s, y], device=dev)
        v = float(s.value) if isinstance(s, wp.float64) else s
        assert y.numpy()[0] == (np.inf if np.copysign(1.0, v) > 0 else -np.inf)


@gpu
def test_numpy_integer_launch_sizes():
    launch_cache.clear()
    dev = "cuda:0"
    x = wp.array(np.arange(16, dtype=np.float32), device=dev)
    for n in (np.int64(16), np.int32(5), (np.int64(9),), 16):
        y = wp.zeros(16, dtype=float, device=dev)
        launch(_square, dim=n, inputs=[x, y], device=dev)
        m = int(n[0]) if isinstance(n, tuple) else int(n)
        ref = np.zeros(16, dtype=np.float32)
        ref[:m] = np.arange(m, dtype=np.float32) ** 2
        assert np.array_equal(y.numpy(), ref)


def _plain_calls(monkeypatch):
    calls = []
    plain = launch_cache._plain

    def rec(*a):
        calls.append(a[10])  # record_cmd
        return plain(*a)

    monkeypatch.setattr(launch_cache, "_plain", rec)
    return calls


def _square_site(*inputs):
    # one call site (a slot is per call site): every call below shares it
    launch(_square, dim=4, inputs=list(inputs), device="cuda:0")


@gpu
def test_another_argument_count_goes_to_wp_launch(monkeypatch):
    launch_cache.clear()
    dev = "cuda:0"
    x = wp.array(np.arange(4, dtype=np.float32), device=dev)
    y = wp.zeros(4, dtype=float, device=dev)
    for _ in range(2):
        _square_site(x, y)
    with pytest.raises(Exception) as ref:
        wp.launch(_square, dim=4, inputs=[x], device=dev)
    calls = _plain_calls(monkeypatch)
    with pytest.raises(type(ref.value)):
        _square_site(x)
    assert calls == [False]  # the recorded slot's replay refused it: plain wp.launch reported it


@gpu
def test_modified_module_records_anew(monkeypatch):
    launch_cache.clear()
    dev = "cuda:0"
    x = wp.array(np.arange(4, dtype=np.float32), device=dev)
    y = wp.zeros(4, dtype=float, device=dev)
    _square_site(x, y)
    calls = _plain_calls(monkeypatch)
    _square_site(x, y)
    assert calls == []  # replayed
    _square.module.mark_modified()  # what wp.set_module_options does
    _square_site(x, y)
    assert calls == [True]  # recorded anew through wp.launch (which reloads the module)
    _square_site(x, y)
    assert calls == [True]
    assert np.array_equal(y.numpy(), np.arange(4, dtype=np.float32) ** 2)


def _square_site_b64(*inputs):
    launch(_square, dim=4, inputs=list(inputs), device="cuda:0", block_dim=64)


@gpu
def test_modified_module_reloaded_at_another_block_dim_records_anew(monkeypatch):
    # A module modified after sites at two block sizes recorded: the first relaunch (256)
    # reloads it at 256 only; the site at 64 must still record anew, not replay its old code.
    launch_cache.clear()
    dev = "cuda:0"
    x = wp.array(np.arange(4, dtype=np.float32), device=dev)
    y = wp.zeros(4, dtype=float, device=dev)
    _square_site(x, y)
    _square_site_b64(x, y)
    calls = _plain_calls(monkeypatch)
    _square.module.mark_modified()
    _square_site(x, y)
    assert calls == [True]
    _square_site_b64(x, y)
    assert calls == [True, True]
    _square_site_b64(x, y)
    assert calls == [True, True]  # then replayed
    assert np.array_equal(y.numpy(), np.arange(4, dtype=np.float32) ** 2)


@gpu
def test_numpy_signed_zero_in_warp_scalars_repacked():
    # wp.float32(np.float64(-0.0)): the Warp scalar's value is a NumPy float; its sign is keyed too.
    launch_cache.clear()
    dev = "cuda:0"
    y = wp.zeros(1, dtype=wp.float64, device=dev)
    for v in (np.float64(0.0), np.float64(-0.0), np.float32(-0.0), np.float32(0.0), np.float64(-0.0)):
        launch(_recip, dim=1, inputs=[wp.float64(v), y], device=dev)
        assert y.numpy()[0] == (np.inf if np.copysign(1.0, float(v)) > 0 else -np.inf)


@gpu
def test_apic_capture_goes_to_wp_launch(monkeypatch):
    # Under an APIC capture a recorded launch without its fwd_args is not captured: plain wp.launch.
    from warp._src import context as wpc

    launch_cache.clear()
    dev = "cuda:0"
    x = wp.array(np.arange(4, dtype=np.float32), device=dev)
    y = wp.zeros(4, dtype=float, device=dev)
    _square_site(x, y)
    seen = []
    monkeypatch.setattr(launch_cache, "_plain", lambda *a: seen.append(a[10]))
    monkeypatch.setattr(wpc.runtime, "_apic_capture", object())
    _square_site(x, y)
    assert seen == [False]


def _square_n(x, y, n):
    # one call site with the launch size from the caller
    launch(_square, dim=n, inputs=[x, y], device="cuda:0")


def _count_packs(monkeypatch):
    from warp._src import context as wpc

    packs = []
    orig = wpc.Launch.set_param_at_index

    def rec(self, index, value, adjoint=False):
        packs.append(index)
        return orig(self, index, value, adjoint)

    monkeypatch.setattr(wpc.Launch, "set_param_at_index", rec)
    return packs


@gpu
def test_site_cycling_through_launch_sizes_replays_each(monkeypatch):
    # A site called in turn for each level of a hierarchy (another launch size each): the first
    # round resizes the one recorded launch, the second gives each level a copy of its own; from
    # the third round on each level's launch is replayed as it is (no re-packing).
    launch_cache.clear()
    dev = "cuda:0"
    ns = (8, 5, 3)
    xs = [wp.array(np.arange(n, dtype=np.float32) + 1, device=dev) for n in ns]
    ys = [wp.zeros(n, dtype=float, device=dev) for n in ns]
    calls = _plain_calls(monkeypatch)
    packs = _count_packs(monkeypatch)
    per_round = []
    for _ in range(4):
        for x, y, n in zip(xs, ys, ns):
            y.zero_()
            _square_n(x, y, n)
            assert np.array_equal(y.numpy(), (np.arange(n, dtype=np.float32) + 1) ** 2)
        per_round.append(len(packs))
        del packs[:]
    assert calls == [True]  # recorded once
    assert per_round == [2 * (len(ns) - 1)] * 2 + [0, 0]  # x and y re-packed in the first two rounds


@gpu
def test_more_launch_sizes_than_ways_keep_at_most_ways(monkeypatch):
    launch_cache.clear()
    dev = "cuda:0"
    w = launch_cache._WAYS
    ns = list(range(1, w + 3))
    xs = [wp.array(np.arange(n, dtype=np.float32) - 2.5, device=dev) for n in ns]
    ys = [wp.zeros(n, dtype=float, device=dev) for n in ns]
    calls = _plain_calls(monkeypatch)
    for _ in range(3):
        for x, y, n in zip(xs, ys, ns):
            y.zero_()
            _square_n(x, y, n)
            assert np.array_equal(y.numpy(), (np.arange(n, dtype=np.float32) - 2.5) ** 2)
    assert calls == [True]
    (st,) = launch_cache._tls.cache.values()
    assert len(st[0]) == w  # launches kept for w sizes, the last used one resized for the others


@gpu
def test_descriptor_arguments_keyed_by_bytes_and_not_kept_alive(monkeypatch):
    launch_cache.clear()
    dev = "cuda:0"

    class Owner:
        pass

    def desc(a):
        d = array_t(a.ptr, 0, a.ndim, a.shape, a.strides)
        o = Owner()
        d._owner = o  # as core.transfer's descriptors keep their tensor
        return d, weakref.ref(o)

    x = wp.zeros(6, dtype=float, device=dev)
    ys = [wp.zeros(6, dtype=float, device=dev) for _ in range(2)]
    refs = []
    packs = _count_packs(monkeypatch)
    for k, (v, y) in enumerate(((1.5, ys[0]), (2.0, ys[0]), (-3.0, ys[1]), (4.0, ys[0]))):
        x.fill_(v)
        dx, rx = desc(x)
        dy, ry = desc(y)
        _square_n(dx, dy, 6)
        refs += [rx, ry]
        del dx, dy
        assert np.all(y.numpy() == np.float32(v) * np.float32(v))
        if k == 1:
            assert packs == []  # equal bytes: replayed
    assert packs == [1, 1]  # y's descriptor (argument 1) re-packed when it changes, x's never
    gc.collect()
    assert all(r() is None for r in refs)


@gpu
def test_struct_arguments_repacked_on_replay():
    launch_cache.clear()
    dev = "cuda:0"
    x = wp.array(np.arange(9, dtype=np.float64), dtype=wp.float64, device=dev)
    y = wp.zeros(9, dtype=wp.float64, device=dev)
    for a, b in ((0.5, (1, 2, 3)), (0.5, (1, 2, 3)), (-1.0, (3, 0, 1)), (2.0, (0, 1, 0))):
        c = _coef(a, b)
        for fn in (launch, wp.launch):
            fn(_axpb, dim=9, inputs=[x, wp.float64(1.0), 0, c, y], device=dev)
            if fn is launch:
                got = y.numpy().copy()
        assert np.array_equal(got.view(np.uint8), y.numpy().view(np.uint8))


@gpu
def test_utils_array_cast_and_axpy_match_warp():
    # core.utils.array_cast / array_axpy launch Warp's own kernels (wp.utils.array_cast's and
    # warp.fem.linalg.array_axpy's) through the cache: the same results bit for bit.
    import warp.fem as fem

    from core.utils import array_axpy, array_cast

    launch_cache.clear()
    dev = "cuda:0"
    rng = np.random.default_rng(7)
    # (the last case: element shapes differ, Warp's flattening path through Warp's function)
    for src_t, dst_t, shape, n_out in ((wp.vec3d, wp.vec3f, (37, 3), 37), (wp.float32, wp.float64, (50,), 50),
                                       (wp.float64, wp.float32, (50,), 50), (wp.vec3d, wp.float64, (11, 3), 33)):
        src = wp.array(rng.standard_normal(shape) * 1e3, dtype=src_t, device=dev)
        outs = []
        for fn in (array_cast, lambda s, d: wp.utils.array_cast(in_array=s, out_array=d)):
            for _ in range(2):
                dst = wp.zeros(n_out, dtype=dst_t, device=dev)
                fn(src, dst)
            outs.append(dst.numpy().copy())
        assert np.array_equal(outs[0].view(np.uint8), outs[1].view(np.uint8))
    for dt in (wp.vec3f, wp.vec3d, wp.float64):
        x = wp.array(rng.standard_normal((40, 3) if dt != wp.float64 else 40), dtype=dt, device=dev)
        y0 = rng.standard_normal((40, 3) if dt != wp.float64 else 40)
        for alpha, beta in ((0.37, 1.0), (-0.37, 1.0), (1.0, 0.25), (1e-3, -2.0)):
            outs = []
            for fn in (array_axpy, fem.linalg.array_axpy):
                y = wp.array(y0, dtype=dt, device=dev)
                fn(x=x, y=y, alpha=alpha, beta=beta)
                outs.append(y.numpy().copy())
            assert np.array_equal(outs[0].view(np.uint8), outs[1].view(np.uint8))


@gpu
def test_utils_array_axpy_under_a_tape_records_warps_adjoint():
    from core.utils import array_axpy

    dev = "cuda:0"
    x = wp.array([1.0, 2.0, 3.0], dtype=float, device=dev, requires_grad=True)
    y = wp.array([1.0, 1.0, 1.0], dtype=float, device=dev, requires_grad=True)
    tape = wp.Tape()
    with tape:
        array_axpy(x=x, y=y, alpha=2.0, beta=1.0)
    tape.backward(grads={y: wp.array([1.0, 1.0, 1.0], dtype=float, device=dev)})
    assert np.allclose(y.numpy(), [3.0, 5.0, 7.0])
    assert np.allclose(x.grad.numpy(), [2.0, 2.0, 2.0])
