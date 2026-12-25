"""The hidden-phi void overwrite onto the background grid is deterministic.

``ShapeOptTrimmed._localized_phi_to_bg_overwrite`` interpolates the hidden phi
of each affected element onto the bg cells in its bounding box.  Elements that
touch share the cells on their common face, so a cell can get two values.  The
rule: such a cell keeps the largest SDF (the most void-like value), whatever
the order of the elements.  Two unit hexes share the face x = 0 through
separate nodes with different phi, as on a non-conforming face, so the two
values differ there.  Each element writes only the bg cells of its own box,
also when float32 rounding puts its corners just off the bg points.  CPU, no
solve, well under a second.

Run:
    conda activate mechfoundry-warp117
    cd src/warp_wrapper && pytest tests/test_pf_localized_overwrite.py -v
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.shape_opt import ShapeOptTrimmed  # noqa: E402

N = 9  # bg grid points per axis on [-1, 1]: spacing 0.25
UNIT_HEX = torch.tensor(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
     [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=torch.float64)  # VTK order


def _two_hexes(swap=False, jitter=0.0):
    """Hex A on x in [-1, 0], hex B on x in [0, 1], y and z in [-0.5, 0.5]."""
    lo = torch.tensor([-1.0, -0.5, -0.5], dtype=torch.float64)
    nodes_a = lo + UNIT_HEX
    nodes_b = lo + UNIT_HEX + torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    # A dips on its +x face (local nodes 1, 2, 5, 6); B has other values on
    # its -x face (local nodes 0, 3, 4, 7), the same points in space.
    phi_a = torch.tensor([0.9, 0.2, 0.3, 0.9, 0.9, 0.4, 0.1, 0.9], dtype=torch.float64)
    phi_b = torch.tensor([0.6, 0.9, 0.9, 0.7, 0.8, 0.9, 0.9, 0.5], dtype=torch.float64)
    # Move each corner outward from the element centre by ``jitter``.
    nodes_a = nodes_a + jitter * (2.0 * UNIT_HEX - 1.0)
    nodes_b = nodes_b + jitter * (2.0 * UNIT_HEX - 1.0)
    blocks = [(nodes_a, phi_a), (nodes_b, phi_b)]
    if swap:
        blocks = blocks[::-1]
    nodes = torch.cat([b[0] for b in blocks])
    phi = torch.cat([b[1] for b in blocks])
    elements = torch.arange(16, dtype=torch.int32).view(2, 8)
    return nodes, phi, elements


def _problem(swap=False, jitter=0.0):
    nodes, phi, elements = _two_hexes(swap, jitter)
    return SimpleNamespace(
        _sussman_grid_shape=(N, N, N),
        _prev_octree_elements=elements,
        _prev_octree_nodes=nodes.to(torch.float32).to(torch.float64),
        _hidden_phi=phi,
        _remesh_axis_scale=(1.0, 1.0, 1.0),
        _remesh_geo_min=(0.0, 0.0, 0.0),
        _epsilon=0.1,
        _design_torch_dtype=lambda: torch.float64,
    )


def _overwrite(problem, mask):
    base = torch.full((N, N, N), -1.0e30, dtype=torch.float32)
    return ShapeOptTrimmed._localized_phi_to_bg_overwrite(
        problem, base, torch.tensor(mask), "cpu")


def test_shared_cells_keep_the_largest_sdf_in_any_element_order():
    p = _problem()
    only_a = _overwrite(p, [True, False])
    only_b = _overwrite(p, [False, True])
    shared = (only_a > -1.0e30) & (only_b > -1.0e30)
    assert int(shared.sum()) == 5 * 5  # the 5 x 5 bg points of the face x = 0
    assert bool((only_a[shared] != only_b[shared]).any()), "the test needs differing values"

    both = _overwrite(p, [True, True])
    assert torch.equal(both, torch.maximum(only_a, only_b))

    swapped = _overwrite(_problem(swap=True), [True, True])
    assert torch.equal(swapped, both)


def test_one_element_writes_exactly_its_box():
    # 1e-7 is the size of float32 rounding of a coordinate near 1; it puts
    # every corner just outside its bg point.
    p = _problem(jitter=1.0e-7)
    base = torch.full((N, N, N), float("nan"), dtype=torch.float32)
    out = ShapeOptTrimmed._localized_phi_to_bg_overwrite(
        p, base, torch.tensor([True, False]), "cpu")
    touched = ~torch.isnan(out)
    # A's box: x index 0..4, y and z index 2..6 -- exactly these points.
    box = torch.zeros((N, N, N), dtype=torch.bool)
    box[0:5, 2:7, 2:7] = True
    assert torch.equal(touched, box)
    assert bool(torch.isnan(base).all()), "the input grid is not modified"
