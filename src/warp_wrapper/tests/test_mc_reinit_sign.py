"""The marching-cubes bg-grid reinit takes its sign from the grid it extracted.

``ShapeOptTrimmed._mc_reinit_bg_grid`` queries only the unsigned distance when
the BVH surface is the unmodified marching-cubes surface of the grid, and reads
the sign from the grid (``>= 0`` outside, as marching cubes classifies).  These
tests compare it with the former route, a winding-number query at every node
followed by the sentinel clamp, on analytic grids and on the trimesh bootstrap.
"""

import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.analytical_sdf import compute_nodal_sdf  # noqa: E402
from core.remeshing import cube_grid_points_normalized  # noqa: E402
from core.shape_opt import ShapeOptTrimmed  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _bare_solver(n, axis_scale=(0.7, 0.7, 0.7), geo_min=(0.1, -0.05, 0.0), bc_fix="mask"):
    """The state ``_mc_reinit_bg_grid`` reads, without a solve."""
    s = ShapeOptTrimmed.__new__(ShapeOptTrimmed)
    s.log = lambda *a, **k: None
    s._design_variable = "sdf"
    s._sdf_bc_fix_method = bc_fix
    s._remesh_device = DEVICE
    s._remesh_axis_scale = list(axis_scale)
    s._remesh_geo_min = list(geo_min)
    s._remesh_axis_scale_t = torch.tensor(axis_scale, dtype=torch.float64, device=DEVICE)
    s._remesh_geo_min_t = torch.tensor(geo_min, dtype=torch.float64, device=DEVICE)
    s._remesh_sdf_scale = float(axis_scale[0])
    s._sussman_grid_shape = (n, n, n)
    h = 2.0 * axis_scale[0] / (n - 1)
    s._sussman_grid_spacing = (h, h, h)
    return s


def _winding_reference(s, grid_sdf_phys):
    """The former route: winding-number SDF at all nodes, then the sentinel clamp."""
    n = s._sussman_grid_shape[0]
    pts = s._normalized_to_physical(
        cube_grid_points_normalized(n, device=DEVICE, dtype=torch.float64)
    ).float()
    out = compute_nodal_sdf(
        s._mc_wp_mesh, pts, s._mc_wp_negate,
        max_dist=10.0 * s._mc_bbox_diag_phys, device=DEVICE,
    )
    sentinel = out.abs() >= 9.9 * s._mc_bbox_diag_phys
    old_sign = torch.sign(grid_sdf_phys.reshape(-1))
    old_sign[old_sign == 0] = 1.0
    out = torch.where(sentinel, old_sign * s._mc_bbox_diag_phys, out)
    return out.reshape(s._sussman_grid_shape)


def _norm_coords(n):
    c = torch.linspace(-1.0, 1.0, n, dtype=torch.float64, device=DEVICE)
    return torch.meshgrid(c, c, c, indexing="ij")


def _torus(n, R=0.5, r=0.2):
    x, y, z = _norm_coords(n)
    q = torch.sqrt(x**2 + y**2) - R
    return torch.sqrt(q**2 + z**2) - r


def _hollow_box(n):
    """Box shell with a cavity; with n = 33 its faces lie on lattice planes, so
    many nodes are exactly 0 (the marching-cubes tie case)."""
    x, y, z = _norm_coords(n)
    m = torch.maximum(torch.maximum(x.abs(), y.abs()), z.abs())
    return torch.maximum(m - 0.75, 0.25 - m)


def _two_spheres(n):
    """Two separate components, one nested pair (sphere in a spherical cavity)."""
    x, y, z = _norm_coords(n)
    a = torch.sqrt((x + 0.45) ** 2 + y**2 + z**2)
    shell = torch.maximum(a - 0.4, 0.25 - a)
    core = a - 0.12
    b = torch.sqrt((x - 0.5) ** 2 + (y - 0.1) ** 2 + z**2) - 0.3
    return torch.minimum(torch.minimum(shell, core), b)


@pytest.mark.parametrize("name,field,n", [
    ("torus", _torus, 41),
    ("hollow_box", _hollow_box, 33),
    ("two_spheres", _two_spheres, 49),
])
def test_grid_sign_equals_winding_sign(name, field, n):
    s = _bare_solver(n)
    grid = (field(n) * s._remesh_sdf_scale).float()
    if name == "hollow_box":
        assert int((grid == 0).sum()) > 0
    cleaned = s._mc_reinit_bg_grid(grid)
    assert s._mc_surface_is_grid_mc
    ref = _winding_reference(s, grid)
    # The distance is bitwise the winding query's (same BVH traversal).
    assert torch.equal(cleaned.abs(), ref.abs())
    # The sign agrees wherever the winding number is not deciding a node that
    # lies on the surface itself (distance within float rounding of zero).
    h = s._sussman_grid_spacing[0]
    off_surface = ref.abs() > 1e-5 * h
    assert torch.equal(cleaned[off_surface], ref[off_surface])
    # Marching cubes puts a node with value 0 outside; so does the new route.
    assert bool((cleaned[grid == 0] >= 0).all())


def test_modified_surface_keeps_winding_sign():
    """A surface open at the grid boundary is capped before the BVH is built;
    it is no longer the grid's marching-cubes surface, so the winding number
    still decides the sign there (and the result is the former route's)."""
    n = 33
    s = _bare_solver(n)
    x, y, z = _norm_coords(n)
    slab = (z.abs() - 0.3) * s._remesh_sdf_scale  # reaches the grid boundary: open MC surface
    grid = slab.float()
    cleaned = s._mc_reinit_bg_grid(grid)
    assert not s._mc_surface_is_grid_mc
    assert torch.equal(cleaned, _winding_reference(s, grid))


def test_sentinel_takes_grid_side():
    """Nodes farther than 9.9 surface diagonals are clamped to the diagonal on
    their grid side, as before."""
    n = 65
    s = _bare_solver(n, axis_scale=(5.0, 5.0, 5.0), geo_min=(0.0, 0.0, 0.0))
    x, y, z = _norm_coords(n)
    tiny = (torch.sqrt(x**2 + y**2 + z**2) - 0.045) * 5.0
    grid = tiny.float()
    cleaned = s._mc_reinit_bg_grid(grid)
    ref = _winding_reference(s, grid)
    assert s._mc_surface_is_grid_mc
    d = s._mc_bbox_diag_phys
    clamped = cleaned.abs() == torch.tensor(d, dtype=torch.float32)
    assert int(clamped.sum()) > 0
    assert torch.equal(cleaned, ref)


@pytest.mark.parametrize("shape", ["torus", "capsule"])
def test_trimesh_bootstrap_matches_winding_route(shape):
    """Whole bootstrap on a trimesh input (path A): the clean grid equals the
    winding-number route applied to the same raw grid."""
    trimesh = pytest.importorskip("trimesh")
    if shape == "torus":
        mesh = trimesh.creation.torus(major_radius=0.5, minor_radius=0.18)
    else:
        mesh = trimesh.creation.capsule(height=0.8, radius=0.25)
    s = ShapeOptTrimmed.__new__(ShapeOptTrimmed)
    s.log = lambda *a, **k: None
    s._design_variable = "sdf"
    s._sdf_bc_fix_method = "mask"
    s._remesh_octree_depth = 6
    s._remesh_init_octree_depth = 4
    s._octree_cut_request = None
    h = 2.0 * 0.75 / 2**6
    params = {
        "device": DEVICE,
        "remeshing_trimesh": {"mesh": mesh, "mesh_center": (0.0, 0.0, 0.0), "h_target": h},
    }
    captured = {}
    real = ShapeOptTrimmed._mc_reinit_bg_grid

    def spy(self, grid):
        captured["raw"] = grid.clone()
        return real(self, grid)

    ShapeOptTrimmed._mc_reinit_bg_grid = spy
    try:
        s._init_remeshing_state(params)
    finally:
        ShapeOptTrimmed._mc_reinit_bg_grid = real
    assert s._mc_surface_is_grid_mc
    ref = _winding_reference(s, captured["raw"])
    clean = s._sussman_grid_sdf
    assert torch.equal(clean.abs(), ref.abs())
    off_surface = ref.abs() > 1e-5 * h
    assert torch.equal(clean[off_surface], ref[off_surface])
    assert params["octree_mesh"]["nodes"].shape[0] > 0


@pytest.mark.parametrize("band", [2.0, 6.0])
def test_exact_band_option(band):
    """sdf_reinit_exact_band: exact (bitwise) within the band, sign everywhere
    from the grid, and beyond it at least the band and within the fill's
    Lipschitz bound of the exact distance."""
    n = 41
    s = _bare_solver(n)
    grid = (_torus(n) * s._remesh_sdf_scale).float()
    exact = s._mc_reinit_bg_grid(grid)
    s._sdf_reinit_exact_band = band
    banded = s._mc_reinit_bg_grid(grid)
    h = s._sussman_grid_spacing[0]
    near = exact.abs() < band * h
    assert torch.equal(banded[near], exact[near])
    assert torch.equal(banded < 0, exact < 0)
    far = ~near
    assert bool((banded[far].abs() >= np.float32(band * h)).all())
    err = (banded[far].abs().double() - exact[far].abs().double()).abs().max()
    assert float(err) <= math.sqrt(3.0) * 4 * h * (1 + 1e-5)
