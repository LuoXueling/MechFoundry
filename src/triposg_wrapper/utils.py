import torch
from ..warp_wrapper.core.vtu_writer import VTUWriter
import numpy as np
import sys
import os
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import warp as wp
import trimesh
from ..dependency.TripoSG.scripts.inference_triposg import simplify_mesh

import torch


@torch.no_grad()
def sdf2surfacemesh(
    sdf: torch.FloatTensor,
    n_faces: int = -1,
    octree_depth: int = 9,
    bounds: Union[Tuple[float], List[float], float] = (
        -1.0,
        -1.0,
        -1.0,
        1.0,
        1.0,
        1.0,
    ),
):
    """_summary_

    Args:
        sdf (torch.FloatTensor): SDF values on a grid (2**octree_depth+1, 2**octree_depth+1, 2**octree_depth+1)
        n_faces (int, optional): Number of faces in the mesh. Defaults to -1.
        bounds (Union[Tuple[float], List[float], float], optional): Defaults to ( -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, ).

    Returns:
        trimesh.Trimesh
    """
    if isinstance(bounds, float):
        bounds = [-bounds, -bounds, -bounds, bounds, bounds, bounds]

    bbox_min = torch.tensor(bounds[0:3]).to(sdf.device)
    bbox_max = torch.tensor(bounds[3:6]).to(sdf.device)
    bbox_size = bbox_max - bbox_min

    sdf_f32 = sdf.detach().to(dtype=torch.float32, device="cuda").contiguous()
    Nx, Ny, Nz = int(sdf_f32.shape[0]), int(sdf_f32.shape[1]), int(sdf_f32.shape[2])
    max_verts = max(8 * Nx * Ny, 1 << 16)
    max_tris = max(16 * Nx * Ny, 1 << 16)
    field_wp = wp.from_torch(sdf_f32, dtype=wp.float32)
    mc = wp.MarchingCubes(
        nx=Nx,
        ny=Ny,
        nz=Nz,
        max_verts=max_verts,
        max_tris=max_tris,
        device="cuda",
    )
    mc.surface(field=field_wp, threshold=0.0)
    vertices = wp.to_torch(mc.verts).cpu().numpy().astype(np.float32)
    faces = wp.to_torch(mc.indices).cpu().numpy().reshape(-1, 3).astype(np.int32)

    # wp.MarchingCubes returns vertices in voxel-index space [0, N-1].
    # Map to physical space defined by ``bounds``.
    bbox_min_np = bbox_min.cpu().numpy().astype(np.float32)
    bbox_size_np = bbox_size.cpu().numpy().astype(np.float32)
    n_minus_1 = np.array([Nx - 1, Ny - 1, Nz - 1], dtype=np.float32)
    vertices = vertices / n_minus_1 * bbox_size_np + bbox_min_np

    mesh_v_f = (vertices.astype(np.float32), np.ascontiguousarray(faces))
    mesh = trimesh.Trimesh(
        mesh_v_f[0].astype(np.float32), np.ascontiguousarray(mesh_v_f[1])
    )

    if n_faces > 0:
        mesh = simplify_mesh(mesh, n_faces)

    torch.cuda.empty_cache()
    return mesh


def _flood_fill_deepest(mask, sdf_grid):
    """Flood-fill the component of ``mask`` holding the most-negative SDF voxel.

    Args:
        mask: (Nx, Ny, Nz) bool tensor to fill within.
        sdf_grid: (Nx, Ny, Nz) SDF tensor used to place the seed.

    Returns:
        (Nx, Ny, Nz) bool tensor: the 6-connected component of the seed.
    """
    sdf_masked = sdf_grid.clone()
    sdf_masked[~mask] = 0.0  # exclude non-mask voxels from seed search
    reached = torch.zeros_like(mask)
    reached.view(-1)[sdf_masked.view(-1).argmin()] = True

    while True:
        expanded = reached.clone()
        for dim in range(3):
            fwd = torch.roll(reached, 1, dims=dim)
            fwd.select(dim, 0).fill_(False)
            bwd = torch.roll(reached, -1, dims=dim)
            bwd.select(dim, reached.shape[dim] - 1).fill_(False)
            expanded |= fwd | bwd
        expanded &= mask
        if torch.equal(expanded, reached):
            return reached
        reached = expanded


def _label_connected_components(mask):
    """Label 6-connected components of a boolean mask.

    Each voxel converges to the largest flat index within its component,
    which serves as that component's id.  Iterative max-propagation: one
    pass labels every component at once, with no per-component loop.

    Propagation runs on the mask's bounding box, since the sweep count is
    the geodesic diameter and every sweep costs the size of the grid it
    runs on -- both shrink with the crop.

    Args:
        mask: (Nx, Ny, Nz) bool tensor.

    Returns:
        (Nx, Ny, Nz) int32 tensor of component ids, ``-1`` outside ``mask``.
    """
    empty = torch.tensor(-1, dtype=torch.int32, device=mask.device)
    occupied = torch.nonzero(mask)
    lo = occupied.amin(dim=0)
    hi = occupied.amax(dim=0) + 1
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    cropped = mask[box]

    flat_index = torch.arange(
        cropped.numel(), dtype=torch.int32, device=mask.device
    ).view(cropped.shape)
    labels = torch.where(cropped, flat_index, empty)

    while True:
        expanded = labels.clone()
        for dim in range(3):
            fwd = torch.roll(labels, 1, dims=dim)
            fwd.select(dim, 0).fill_(-1)
            bwd = torch.roll(labels, -1, dims=dim)
            bwd.select(dim, labels.shape[dim] - 1).fill_(-1)
            expanded = torch.maximum(expanded, torch.maximum(fwd, bwd))
        expanded = torch.where(cropped, expanded, empty)
        if torch.equal(expanded, labels):
            break
        labels = expanded

    full = torch.full(mask.shape, -1, dtype=torch.int32, device=mask.device)
    full[box] = labels
    return full


def _select_component(labels, mask, min_volume_ratio):
    """Pick the component to keep: largest, or center-most if warranted.

    The largest component is kept unless another component's centroid sits
    closer to the grid center *and* that component has a volume of at least
    ``min_volume_ratio`` of the largest.  This rescues the real body when
    the decoder emits a larger spurious blob near the domain boundary.

    Centroid distances use per-axis normalized coordinates, so the metric
    is independent of grid resolution and aspect ratio.

    Args:
        labels: (Nx, Ny, Nz) int32 component ids from
            ``_label_connected_components``.
        mask: (Nx, Ny, Nz) bool tensor the labels were computed on.
        min_volume_ratio: Minimum volume of the center-most component
            relative to the largest for it to be preferred.

    Returns:
        (kept_mask, swapped, stats) where ``kept_mask`` is a bool tensor,
        ``swapped`` says whether the center-most component won, and
        ``stats`` is a dict of the two candidates' volumes and centroid
        distances for logging.
    """
    comp_ids, inverse = torch.unique(labels[mask], return_inverse=True)
    volumes = torch.bincount(inverse, minlength=comp_ids.numel())

    coords = torch.nonzero(mask).to(dtype=torch.float32)
    extent = torch.tensor(
        [max(n - 1, 1) for n in mask.shape], dtype=torch.float32, device=mask.device
    )
    coords /= extent
    sums = torch.zeros(
        (comp_ids.numel(), 3), dtype=torch.float32, device=mask.device
    ).index_add_(0, inverse, coords)
    centroids = sums / volumes.unsqueeze(1).to(dtype=torch.float32)
    distances = (centroids - 0.5).norm(dim=1)

    largest = int(volumes.argmax())
    nearest = int(distances.argmin())
    swapped = nearest != largest and bool(
        volumes[nearest] >= min_volume_ratio * volumes[largest]
    )
    keep = nearest if swapped else largest

    stats = {
        "n_components": int(comp_ids.numel()),
        "largest_volume": int(volumes[largest]),
        "largest_distance": float(distances[largest]),
        "nearest_volume": int(volumes[nearest]),
        "nearest_distance": float(distances[nearest]),
    }
    return labels == comp_ids[keep], swapped, stats


def filter_largest_interior_component(
    sdf_grid,
    erosion_radius=2,
    dilation_margin=None,
    domain_length=2.0,
    min_volume_ratio=0.2,
    log=None,
):
    """Remove noisy interior regions via morphological opening + labeling.

    Uses erosion to disconnect thin noise protrusions from the main body,
    labels the connected cores, keeps one of them, and finally dilates back
    to recover the true surface plus a small margin.  All voxels outside
    the dilated core are reset to ``max(sdf)``.

    The kept core is the largest one, except when a smaller component sits
    closer to the grid center and holds at least ``min_volume_ratio`` of the
    largest one's volume -- then that center-most component wins.  This
    rescues the real body when the decoder emits a larger spurious blob near
    the domain boundary.

    Erosion/dilation use 3D max-pooling (single GPU kernel each).

    The dilation margin (extra beyond erosion recovery) defaults to
    ``ceil(min(max(sdf), 1.5 * eps) / dx)`` where ``eps = 0.5 * dx``.
    Nodes farther from the core than this are likely noise.

    Args:
        sdf_grid: (Nx, Ny, Nz) SDF tensor (any dtype/device).
        erosion_radius: Voxels to erode before labeling.  Removes
            features thinner than ``2 * erosion_radius`` voxels.
        dilation_margin: Extra voxels beyond erosion recovery.  If None,
            computed from ``min(max(sdf), 1.5 * eps) / dx``.
        domain_length: Physical size of the cubic domain (for dx).
        min_volume_ratio: Volume the center-most component must hold,
            relative to the largest, to be kept in its place.  Volumes are
            counted after erosion, which costs a thin component a larger
            share of its voxels than a bulky one.
        log: Callable used for status/diagnostic messages (e.g. a project
            logger).  Defaults to ``print`` when None.

    Returns:
        Filtered SDF tensor, same shape/dtype/device.
    """
    import math

    if log is None:
        log = print

    F = torch.nn.functional
    interior = sdf_grid < 0
    if not interior.any():
        return sdf_grid

    # Compute dilation margin from SDF range and phase field epsilon
    if dilation_margin is None:
        grid_size = sdf_grid.shape[0]
        dx = domain_length / (grid_size - 1)
        eps = 0.5 * dx
        sdf_max = sdf_grid.max().item()
        dilation_distance = min(sdf_max, 1.5 * eps)
        dilation_margin = max(1, math.ceil(dilation_distance / dx))
        # print(f"  Filter: dx={dx:.6f}, eps={eps:.6f}, sdf_max={sdf_max:.6f}, "
        #   f"dilation_margin={dilation_margin} voxels")

    # 1. Morphological erosion via -max_pool3d(-x)
    interior_5d = interior.unsqueeze(0).unsqueeze(0).float()
    ek = 2 * erosion_radius + 1
    eroded = (
        (-F.max_pool3d(-interior_5d, kernel_size=ek, stride=1, padding=erosion_radius))
        .squeeze(0)
        .squeeze(0)
        .bool()
    )

    # Fallback: if erosion empties everything, skip erosion
    if not eroded.any():
        log("  WARNING: erosion emptied interior, falling back to raw interior")
        eroded = interior

    # 2. Pick the core to keep.  Flood-filling one component as a bool mask is
    # far cheaper than labeling the whole grid as int32, and it leaves only the
    # stray components to label -- which crop to a small bounding box.  Nothing
    # left over means a single component and no choice to make.
    body = _flood_fill_deepest(eroded, sdf_grid)
    leftover = eroded & ~body
    reached = body
    if leftover.any():
        labels = _label_connected_components(leftover)
        # Any id beyond the flat-index range of ``leftover`` is free for ``body``.
        body_id = torch.tensor(eroded.numel(), dtype=torch.int32, device=eroded.device)
        labels = torch.where(body, body_id, labels)
        reached, swapped, stats = _select_component(labels, eroded, min_volume_ratio)
        if swapped:
            log(
                f"  Kept center-most component over the largest of "
                f"{stats['n_components']}: volume {stats['nearest_volume']} vs "
                f"{stats['largest_volume']}, centroid distance "
                f"{stats['nearest_distance']:.4f} vs {stats['largest_distance']:.4f}"
            )

    # 3. Dilate core back by erosion_radius + dilation_margin
    total_dilate = erosion_radius + dilation_margin
    dk = 2 * total_dilate + 1
    neighborhood = (
        F.max_pool3d(
            reached.unsqueeze(0).unsqueeze(0).float(),
            kernel_size=dk,
            stride=1,
            padding=total_dilate,
        )
        .squeeze(0)
        .squeeze(0)
        .bool()
    )

    # 4. Reset everything outside the neighborhood to max(sdf)
    far_outside = ~neighborhood
    n_noise = int((interior & ~neighborhood).sum())
    n_reset = int(far_outside.sum())

    result = sdf_grid.clone()
    sdf_max = sdf_grid.max()
    result[far_outside] = sdf_max
    log(
        f"  Filtered {n_noise} noisy interior voxels, "
        f"reset {n_reset} far-field voxels to {sdf_max.item():.6f}"
    )
    return result


def _octree_mesher():
    """Load ``octree_mesher.py`` (next to this file) once.

    Loaded by path, not by a relative import: several callers ``exec`` this
    file with every ``from .`` line removed (``trimesh_sdf._get_sdf2octree``
    and the test helpers), and they all set ``__file__``.
    """
    import importlib.util

    name = "_mechfoundry_octree_mesher"
    mod = sys.modules.get(name)
    if mod is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "octree_mesher.py")
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules[name] = mod
    return mod


def octree_frame_dict(domain_length, depth):
    """Lattice frame of ``sdf2octree(..., domain_length)`` at ``depth`` (a plain
    dict; see ``octree_mesher.centered_frame_dict``)."""
    return _octree_mesher().centered_frame_dict(domain_length, depth)


def sdf2octree(cell_tensor, sdf_tensor, domain_length=1.0):
    """
    Generates a Hex mesh directly from an explicit octree cell tracking tensor,
    including hanging node constraints for non-conforming interfaces.

    Assumes a 2:1 balanced octree.

    Nodes are numbered by integer lattice keys and hanging nodes are found by
    ``searchsorted`` over the sorted keys (``octree_mesher.mesh_leaves``), so
    no dense ``(2**depth+1)**3`` lookup table is built.  The output is
    bit-identical to the former dense-table implementation.

    Args:
        cell_tensor (Tensor): (2**depth, 2**depth, 2**depth) tensor where non-zero
                              values represent the refinement level 'm' of an element anchor.
        sdf_tensor (Tensor): (2**depth+1, 2**depth+1, 2**depth+1) tensor of nodal SDF values.
        domain_length (float): The physical size of the cubic domain.

    Returns:
        nodes (Tensor): (V, 3) float32 unique vertices in physical space, in
            lexicographic (i, j, k) lattice order: the float64 lattice
            positions rounded once (correctly rounded).
        node_sdf (Tensor): (V,) SDF values strictly for the active nodes.
        elements (Tensor): (M, 8) Hex connectivity indices (VTK corner order),
            in lexicographic anchor order.
        edge_hanging (Tensor): (H_e, 3) Edge hanging node constraints. Each row is
            [hanging_node_idx, neighbor1_idx, neighbor2_idx] where the hanging node
            sits at the midpoint of the parent edge. Neighbors are sorted.
        face_hanging (Tensor): (H_f, 5) Face hanging node constraints. Each row is
            [hanging_node_idx, n1, n2, n3, n4] where the hanging node sits at the
            center of the parent face. Neighbors are sorted.
    """
    mesher = _octree_mesher()

    # 1. Leaves: anchors in lexicographic order and their levels
    active_mask = cell_tensor > 0
    anchors = torch.nonzero(active_mask)  # Shape: (N, 3) grid indices
    levels = cell_tensor[active_mask]  # Shape: (N,) refinement levels (m)
    depth = int(np.log2(cell_tensor.shape[0]))

    # 2. Nodes, connectivity and hanging rows from sorted lattice keys
    mesh = mesher.mesh_leaves(anchors, levels, depth)
    unique_grid_coords = mesher.key_to_ijk(mesh["node_keys"], depth)

    # 3. Physical coordinates (the grid ranges from 0 to 2**depth): exact
    #    float64 positions from the lattice keys, rounded once to float32
    nodes = mesher.centered_positions(unique_grid_coords, domain_length, depth).float()

    # 4. Exact SDF values of the active nodes
    i, j, k = (
        unique_grid_coords[:, 0],
        unique_grid_coords[:, 1],
        unique_grid_coords[:, 2],
    )
    node_sdf = sdf_tensor[i, j, k]

    return nodes, node_sdf, mesh["elements"], mesh["edge_hanging"], mesh["face_hanging"]


def octree2vtu(nodes, node_sdf, elements, output_dir="octree_output"):
    """
    Exports the generated PyTorch octree mesh to ParaView VTU format
    using the custom VTUWriter class.

    Args:
        nodes (torch.Tensor): (V, 3) tensor of vertices.
        node_sdf (torch.Tensor): (V,) tensor of SDF values.
        elements (torch.Tensor): (M, 8) tensor of hexahedral connectivity.
        output_dir (str): Folder to save the .vtu and .pvd files.
    """
    print(
        f"Preparing mesh for export ({nodes.shape[0]} nodes, {elements.shape[0]} elements)..."
    )

    # 1. Safely move PyTorch tensors from CUDA to CPU NumPy arrays
    points_np = nodes.detach().cpu().numpy()
    cells_np = elements.detach().cpu().numpy()
    sdf_np = node_sdf.detach().cpu().numpy()

    # 2. Setup the VTK cell types
    # 12 is the universal VTK identifier for VTK_HEXAHEDRON
    n_elements = cells_np.shape[0]
    cell_types_np = np.full(n_elements, 12, dtype=np.uint8)

    # 3. Construct the mesh_info dictionary expected by VTUWriter
    mesh_info = {
        "dim": 3,
        "points": points_np,
        "cells": cells_np,
        "cell_types": cell_types_np,
    }

    # 4. Initialize the writer
    # Note: VTUWriter will automatically call _fix_hex_orientation()
    # ensuring your elements don't look twisted in ParaView!
    writer = VTUWriter(
        output_dir=output_dir, mesh_info=mesh_info, fix_orientation=False
    )

    # 5. Define the Nodal Fields (PointData)
    fields = {"SDF": sdf_np}

    # 6. Save the data
    # We use time=0.0 since this is a static mesh
    writer.save_timestep(time=0.0, fields=fields)

    # 7. Write the PVD collection file
    pvd_path = writer.write_pvd()

    print(f"Export successful! You can now open {pvd_path} in ParaView.")
