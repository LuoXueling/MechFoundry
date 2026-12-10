"""Stage C1d: float32 SDF query points and float32 SDF storage.

* ``hierarchical_extraction`` hands every SDF source float32 points that are
  the correctly rounded lattice positions (computed in float64), and stores
  the values in float32.  Probe A's largest query-position error (bunny,
  half-side 0.58) falls from 4.6% of a finest cell (float16, depth 8) to the
  float32 rounding limit, below 1e-5 of a cell.
* The trimesh SDF sources return float32.
* ``cast_query_points`` is the one cast, re-exported by ``octree_keys``.

CPU only; depth 8 is marked ``slow``.

    cd src/warp_wrapper && CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_query_precision.py -q
"""

import os
import sys
from pathlib import Path

import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
TESTS_DIR = Path(__file__).resolve().parent
for p in (ROOT_DIR, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import test_octree_cut_legacy_parity as C1A  # noqa: E402
from core.octree_keys import cast_query_points  # noqa: E402


@pytest.fixture(autouse=True)
def _skip_slow_unless_selected(request):
    if (
        request.node.get_closest_marker("slow") is not None
        and not request.config.option.markexpr
        and not os.environ.get("MF_RUN_SLOW")
    ):
        pytest.skip("slow: run with -m slow or MF_RUN_SLOW=1")


def _he():
    return C1A._load_source_module(
        "_c1d_he", C1A.PROJECT_SRC / "triposg_wrapper" / "hierarchical_extraction.py"
    )


def test_cast_query_points():
    x = torch.tensor([[0.1, -0.58, 1.005]], dtype=torch.float64)
    y = cast_query_points(x)
    assert y.dtype == torch.float32
    assert torch.equal(y, x.float())
    assert cast_query_points(x.half()).dtype == torch.float32


def test_lattice_points_are_correctly_rounded():
    he = _he()
    half = 0.58
    lo, hi = torch.tensor([-half] * 3, dtype=torch.float64), torch.tensor([half] * 3, dtype=torch.float64)
    idx = torch.randint(0, 257, (5000, 3), generator=torch.Generator().manual_seed(1))
    got = he.lattice_query_points(idx, lo, hi, 8)
    exact = lo + idx.double() * (2 * half / 256)
    assert got.dtype == torch.float32
    assert torch.equal(got, exact.float())
    err = ((got.double() - exact).abs() / (2 * half / 256)).max()
    assert float(err) < 1e-5
    # float16 (the replaced path) is off by up to several % of a cell
    err16 = ((exact.half().double() - exact).abs() / (2 * half / 256)).max()
    assert float(err16) > 0.03


@pytest.mark.parametrize("depth", [6, 7, pytest.param(8, marks=pytest.mark.slow)])
def test_extractor_query_positions_and_storage(depth):
    """Probe A's position check on the bunny (half-side 0.58)."""
    he = _he()
    _, ts = C1A._modules()
    mesh, half = C1A._mesh("bunny")
    base = ts.make_trimesh_geometric_func(mesh, device="cpu")
    seen = []

    def rec(x):
        assert x.dtype == torch.float32 and x.shape[0] == 1 and x.shape[-1] == 3
        seen.append(x.reshape(-1, 3).to(torch.float64).clone())
        out = base(x)
        assert out.dtype == torch.float32
        return out

    grid, anchors = he.hierarchical_extraction(rec, (-half, -half, -half, half, half, half), 4, depth, "cpu")
    assert grid.dtype == torch.float32 and anchors.dtype == torch.int8
    h = 2 * half / (1 << depth)
    u = (torch.cat(seen) + half) / h
    err = float((u - torch.round(u)).abs().max())
    assert err < 1e-5, f"query position error {err:.3g} cells"


def test_trimesh_sources_return_float32():
    _, ts = C1A._modules()
    mesh, _ = C1A._mesh("sphere")
    x = torch.tensor([[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]]], dtype=torch.float32)
    funcs = [ts.make_trimesh_geometric_func(mesh, device="cpu")]
    try:
        import rtree  # noqa: F401  (trimesh's CPU proximity queries need it)

        funcs.append(ts._make_cpu_geometric_func(mesh, device="cpu"))
    except ImportError:
        pass
    for f in funcs:
        v = f(x)
        assert v.dtype == torch.float32 and v.shape == (1, 2, 1)
        assert float(v[0, 0, 0]) < 0 < float(v[0, 1, 0])
        assert abs(float(v[0, 1, 0]) - 0.4) < 5e-3
