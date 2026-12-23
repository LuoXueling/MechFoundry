"""Octree leaf mesher, lattice keys, hanging-node invariants and cuts.

Four parts, in this order: the keyed leaf mesher (leaves to the hex mesh that
``sdf2octree`` returns), the integer lattice keys every octree structure uses,
the hanging-node invariant check of a solver mesh, and the octree cut (keyed
leaf meshes, the legacy adapter, clamp and locate, the cut builder).  Torch,
except the Warp versions of the Morton functions (``_part1by2_w``,
``_compact1by2_w``, ``_morton_w``) that kernels elsewhere use.

Leaf mesher for 2:1-balanced octrees on a cubic lattice (torch only)
--------------------------------------------------------------------
This part turns a set of octree leaves into the hex mesh that
``sdf2octree`` returns: unique nodes, VTK-ordered elements, and the edge and
face hanging-node rows.  It needs no dense lookup table.  Nodes are numbered
by an integer *node key* packed from their finest-lattice coordinates, and
hanging nodes are found by ``torch.searchsorted`` over the sorted node keys.

Lattice and keys.  A depth-``D`` octree lives on the finest lattice
``{0..N}^3`` with ``N = 2**D``.  A leaf at level ``m`` has its lowest corner (the *anchor*) at a
multiple of its size ``s = 2**(D - m)``.  The node key of a lattice point is

    key(i, j, k) = (i * (N + 1) + j) * (N + 1) + k,

so sorting by key is lexicographic ``(i, j, k)`` order, which is the order of
``torch.unique(coords, dim=0)``.  The key is linear in ``(i, j, k)``, so the key
of a corner, edge midpoint or face centre is the anchor key plus a fixed
multiple of ``s``.  Keys fit in int64 up to ``D = MAX_DEPTH``.

Integer lattice keys for octree nodes and cells (stage C1a)
-----------------------------------------------------------
Every node and cell of a depth-``D`` octree gets a stable int64 identity on
the global cube lattice ``{0..N}^3``, ``N = 2**D``:

* **Node key** ``(i*(N+1) + j)*(N+1) + k`` of the finest-lattice coordinates.
  Sorting by it is lexicographic ``(i, j, k)`` order, which is the node order
  of ``sdf2octree``.  (Implemented once, in the leaf mesher above.)
* **Morton code** of a cell at level ``l``: the bits of its level-``l``
  coordinates ``(x, y, z)`` interleaved as ``... x1 y1 z1 x0 y0 z0``.  The
  parent code is ``code >> 3``; the 8 children of a cell are its code ``<< 3``
  plus ``0..7`` in lexicographic ``(x, y, z)`` order; and all finest-level
  descendants of a cell form the contiguous range
  ``[zstart, zstart + 8**(D - l))`` with ``zstart = code << 3*(D - l)``.

``LatticeFrame`` maps lattice coordinates to positions (a per-axis origin and
spacing, so physically rescaled meshes are covered).  ``SortedKeySet`` is the
membership / index structure used everywhere instead of dense tables.

Keys support ``D <= MAX_DEPTH`` (20).

Hanging-node invariants of an octree hex mesh (``check_octree_invariants``)
---------------------------------------------------------------------------
``condense_bsr_inplace`` (condensation.py) computes CᵀKC in place in two
passes.  That is exact only if no master is itself a slave: a slave row or
column is read while master rows and columns are written, so a master that is
also a slave would be read after it had been changed (and its own masters would
never receive its share).  Nothing produced that guarantee explicitly; it
follows from the extractor's 26-neighbour 2:1 balance.  This part checks it
directly on the constraint tables the solver receives, once per mesh build:

* masters that are slaves (in either table);
* slaves that own more than one constraint row (in one table, or in both);
* 2:1 balance at shared vertices: the leaf levels of the elements that share a
  node differ by at most one.  Levels are read off each element's edge length
  relative to the finest element, so the check needs no octree keys.

Cost: a unique/intersect over the H constraint rows (O(H log H); torch on the
GPU, NumPy on the CPU) and,
per leaf level, one ``bincount`` over the 8·M element corners.  On
the bunny at depth 8 (≈300 k elements) that is a few milliseconds on the GPU;
the measured time is in the report.

The cut's own check, ``check_cut_invariants``, uses the keyed table check of
the first part instead (``check_hanging_tables``, which returns the offending
node ids in a ``CutInvariantReport``) and adds cube coverage and 26-neighbour
balance on the leaves.

Octree cuts: keyed leaf meshes, the legacy adapter, clamp and locate (stage C1a)
--------------------------------------------------------------------------------
An ``OctreeCut`` is a hex mesh whose elements are octree leaves, stored with
integer identities: sorted node keys, per-element level and Morton code.  It
is built either from a set of leaves (``leaves_to_mesh``, no dense lookup
table) or from today's mesh dictionary (``OctreeCut.from_octree_dict``), and
it converts back to that dictionary (``to_octree_dict``).

``leaves_to_mesh`` reproduces ``sdf2octree`` bit for bit: node order, element
order (VTK corners), edge and face hanging rows, SDF values and dtypes.  Both
use the leaf mesher of the first part.

Coarse levels for multigrid come from ``clamp_cut``; point location from
``locate`` (one Morton ``searchsorted``).  ``check_cut_invariants`` verifies
vertex balance, cube coverage, and that no master node is a slave.

Stage C1c adds the cut builder (second part of this file): region requests
(``LevelRequest`` with a ``Box``, ``Sphere``, ``CellMask``, ``PointSet`` or
``SurfacePatch`` region), ``CutSpec``, ``build_cut`` (a cut of a
``HierarchicalOctree``: top-down split flags, one bottom-up 26-neighbour
balance pass, the C1a leaf mesher), key-level deltas between two cuts
(``cut_delta``, ``update_cut``, ``CutDelta``) and compaction (``trim_cut``,
``clip_cut``, and ``compact_keyed_entries`` for mesh dictionaries that carry
keyed arrays).  With no request (``CutSpec.legacy()``) the cut is today's
mesh bit for bit.

Nothing here runs by default; producers call it when they get an
``octree_cut_request``.
"""

from __future__ import annotations

import dataclasses
import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
import warp as wp

__all__ = [
    # keyed leaf mesher
    "HEX_CORNERS",
    "HEX_EDGES",
    "HEX_FACES",
    "centered_frame_dict",
    "centered_positions",
    "hanging_rows",
    "mesh_leaves",
    "sdf2octree",
    "octree_frame_dict",
    "octree2vtu",
    # lattice keys
    "MAX_DEPTH",
    "node_key",
    "key_to_ijk",
    "morton_encode",
    "morton_decode",
    "zstart",
    "SortedKeySet",
    "LatticeFrame",
    "keys_from_positions",
    "CutInvariantReport",
    "check_hanging_tables",
    "cast_query_points",
    "lattice_query_points",
    # hanging-node invariants of a mesh
    "InvariantReport",
    "check_hanging_invariants",
    "check_field_mesh",
    "element_levels",
    # cuts
    "exact_node_positions",
    "OctreeCut",
    "CutRef",
    "referenced_cut",
    "leaves_to_mesh",
    "leaves_from_dense",
    "clamp_cut",
    "locate",
    "check_cut_invariants",
    # C1c
    "Box",
    "Sphere",
    "CellMask",
    "PointSet",
    "SurfacePatch",
    "LevelRequest",
    "TrimSpec",
    "CutSpec",
    "CutDelta",
    "build_cut",
    "update_cut",
    "cut_delta",
    "trim_cut",
    "clip_cut",
    "compact_keyed_entries",
    "trimmed_hanging_rows",
    "KEYED_ENTRIES",
]# ===========================================================================
# Keyed leaf mesher
# ===========================================================================


# (2**20 + 1)**3 < 2**61: node keys and level-20 Morton codes fit in int64.
MAX_DEPTH = 20

# VTK hexahedron corner order (the order sdf2octree has always used).
HEX_CORNERS = (
    (0, 0, 0),
    (1, 0, 0),
    (1, 1, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (1, 1, 1),
    (0, 1, 1),
)
# The 12 edges as pairs of local corners (same order as sdf2octree).
HEX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
# The 6 faces as quadruples of local corners (same order as sdf2octree).
HEX_FACES = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
)


def _check_depth(depth):
    depth = int(depth)
    if not 0 <= depth <= MAX_DEPTH:
        raise ValueError(f"octree depth {depth} outside [0, {MAX_DEPTH}]")
    return depth


def node_key(ijk, depth):
    """Pack finest-lattice coordinates ``ijk[..., 3]`` into int64 node keys."""
    n1 = (1 << _check_depth(depth)) + 1
    ijk = ijk.long()
    return (ijk[..., 0] * n1 + ijk[..., 1]) * n1 + ijk[..., 2]


def key_to_ijk(key, depth):
    """Inverse of :func:`node_key`: int64 keys -> ``(..., 3)`` coordinates."""
    n1 = (1 << _check_depth(depth)) + 1
    key = key.long()
    k = key % n1
    ij = key // n1
    return torch.stack((ij // n1, ij % n1, k), dim=-1)


def centered_frame_dict(domain_length, depth):
    """The lattice frame of ``sdf2octree(..., domain_length)`` as a plain dict.

    The cube ``[-L/2, L/2]^3`` with ``2**depth`` cells per side: ``origin`` is
    the position of lattice point (0, 0, 0) and ``spacing`` the finest cell
    size, per axis.  Producers store it as the mesh dictionary's ``frame``
    entry; ``LatticeFrame.from_dict`` reads it
    (``LatticeFrame.centered_cube(L, depth).to_dict()`` is the same dict).
    """
    L = float(domain_length)
    h = L / (2 ** _check_depth(depth))
    return {"origin": [-L / 2] * 3, "spacing": [h] * 3, "depth": int(depth), "domain_length": L}


def centered_positions(ijk, domain_length, depth):
    """Exact float64 positions of lattice points in the centred cube.

    ``origin + ijk * spacing`` with ``origin = -L/2`` and ``spacing = L/2**D``
    (``centered_frame_dict``), the same arithmetic as
    ``LatticeFrame.positions``.  Rounding the
    result once to float32 gives the correctly rounded float32 position.
    """
    L = float(domain_length)
    h = L / (2 ** _check_depth(depth))
    return ijk.to(torch.float64) * h + (-L / 2)


def _corner_offset_keys(depth, device):
    """Keys of the 8 unit corner offsets (key is linear, so offsets add)."""
    n1 = (1 << depth) + 1
    return torch.tensor(
        [(dx * n1 + dy) * n1 + dz for dx, dy, dz in HEX_CORNERS],
        dtype=torch.long,
        device=device,
    )


def _lookup(sorted_keys, queries):
    """Index of each query in ``sorted_keys``, or -1 when absent."""
    if sorted_keys.numel() == 0:
        return torch.full_like(queries, -1)
    pos = torch.searchsorted(sorted_keys, queries)
    pos_c = pos.clamp(max=sorted_keys.numel() - 1)
    hit = sorted_keys[pos_c] == queries
    return torch.where(hit, pos_c, torch.full_like(pos_c, -1))


def hanging_rows(node_keys, elements, anchor_key, scale, depth):
    """Edge and face hanging rows of a leaf mesh, by ``searchsorted``.

    A leaf coarser than the finest level has integer edge midpoints and face
    centres.  If one of them is a mesh node, it is a slave whose masters are
    the edge ends (edge row) or the face corners (face row).  Masters are
    sorted inside each row and the rows are deduplicated with
    ``torch.unique(dim=0)``, exactly as ``sdf2octree`` has always done.
    Finest leaves never contribute (their midpoints are not lattice points),
    so only coarse leaves are scanned.

    Args:
        node_keys: sorted unique int64 node keys ``[V]``.
        elements: int64 ``[M, 8]`` connectivity into ``node_keys`` (VTK order).
        anchor_key: int64 ``[M]`` node key of each leaf's corner 0.
        scale: int64 ``[M]`` leaf size in finest cells (``2**(D - level)``).
        depth: the finest level ``D``.

    Returns:
        ``(edge_hanging [He, 3], face_hanging [Hf, 5])`` int64 tensors.
    """
    device = elements.device
    coarse = torch.nonzero(scale > 1).squeeze(1)
    empty_e = torch.empty((0, 3), device=device, dtype=torch.long)
    empty_f = torch.empty((0, 5), device=device, dtype=torch.long)
    if coarse.numel() == 0:
        return empty_e, empty_f

    off = _corner_offset_keys(depth, device)
    ak = anchor_key[coarse].unsqueeze(1)
    half = (scale[coarse] // 2).unsqueeze(1)
    elems = elements[coarse]

    # --- edges: midpoint = anchor + (s/2) * (off_a + off_b)
    e = torch.tensor(HEX_EDGES, dtype=torch.long, device=device)
    mid_keys = ak + half * (off[e[:, 0]] + off[e[:, 1]]).unsqueeze(0)  # (C, 12)
    mid_idx = _lookup(node_keys, mid_keys)
    hit = mid_idx >= 0
    if hit.any():
        ends = elems[:, e.reshape(-1)].reshape(-1, 12, 2)[hit]  # (H, 2)
        ends, _ = ends.sort(dim=1)
        raw = torch.cat([mid_idx[hit].unsqueeze(1), ends], dim=1)
        edge_hanging = torch.unique(raw, dim=0)
    else:
        edge_hanging = empty_e

    # --- faces: centre = anchor + (s/2) * (sum of the 4 corner offsets) / 2
    f = torch.tensor(HEX_FACES, dtype=torch.long, device=device)
    ctr_keys = ak + half * (off[f].sum(dim=1) // 2).unsqueeze(0)  # (C, 6)
    ctr_idx = _lookup(node_keys, ctr_keys)
    hit = ctr_idx >= 0
    if hit.any():
        corners = elems[:, f.reshape(-1)].reshape(-1, 6, 4)[hit]  # (H, 4)
        corners, _ = corners.sort(dim=1)
        raw = torch.cat([ctr_idx[hit].unsqueeze(1), corners], dim=1)
        face_hanging = torch.unique(raw, dim=0)
    else:
        face_hanging = empty_f

    return edge_hanging, face_hanging


def mesh_leaves(anchors, levels, depth):
    """Build nodes, elements and hanging rows from a set of octree leaves.

    The leaves may be any set of disjoint, lattice-aligned cells; hanging rows
    are meaningful for 2:1-balanced sets.  Elements are returned in
    lexicographic anchor order (the order of ``torch.nonzero`` on a dense
    level array) and nodes in lexicographic coordinate order (the order of
    ``torch.unique(dim=0)``), so the result equals ``sdf2octree`` bit for bit.

    Args:
        anchors: ``[M, 3]`` integer finest-lattice coordinates of each leaf's
            lowest corner.
        levels: ``[M]`` integer leaf levels (``1 <= level <= depth``).
        depth: finest level ``D``.

    Returns:
        dict with
          ``node_keys``  int64 ``[V]`` sorted node keys,
          ``elements``   int64 ``[M, 8]`` VTK-ordered connectivity,
          ``edge_hanging`` int64 ``[He, 3]``, ``face_hanging`` int64 ``[Hf, 5]``,
          ``order``      int64 ``[M]`` input index of each output element, or
                         ``None`` when the input was already in anchor order,
          ``scale``      int64 ``[M]`` element size in finest cells (output order).
    """
    depth = _check_depth(depth)
    anchors = anchors.long()
    levels = levels.long()
    device = anchors.device
    if anchors.ndim != 2 or anchors.shape[1] != 3:
        raise ValueError(f"anchors must be [M, 3], got {tuple(anchors.shape)}")
    if levels.shape != anchors.shape[:1]:
        raise ValueError("levels must be [M] and match anchors")

    anchor_key = node_key(anchors, depth)
    order = None
    if anchor_key.numel() > 1 and not bool((anchor_key[1:] > anchor_key[:-1]).all()):
        anchor_key, order = anchor_key.sort()
        levels = levels[order]
        if not bool((anchor_key[1:] > anchor_key[:-1]).all()):
            raise ValueError("two leaves share an anchor")

    scale = torch.ones_like(levels) << (depth - levels)
    off = _corner_offset_keys(depth, device)
    corner_keys = anchor_key.unsqueeze(1) + scale.unsqueeze(1) * off.unsqueeze(0)
    node_keys, inverse = torch.unique(
        corner_keys.reshape(-1), sorted=True, return_inverse=True
    )
    del corner_keys
    elements = inverse.reshape(-1, 8)

    edge_hanging, face_hanging = hanging_rows(
        node_keys, elements, anchor_key, scale, depth
    )
    return {
        "node_keys": node_keys,
        "elements": elements,
        "edge_hanging": edge_hanging,
        "face_hanging": face_hanging,
        "order": order,
        "scale": scale,
    }


# ---------------------------------------------------------------------------
# Dense level arrays (the extractor's output) to meshes
# ---------------------------------------------------------------------------


def octree_frame_dict(domain_length, depth):
    """Lattice frame of ``sdf2octree(..., domain_length)`` at ``depth`` (a plain
    dict; see ``centered_frame_dict``)."""
    return centered_frame_dict(domain_length, depth)


def sdf2octree(cell_tensor, sdf_tensor, domain_length=1.0):
    """
    Generates a Hex mesh directly from an explicit octree cell tracking tensor,
    including hanging node constraints for non-conforming interfaces.

    Assumes a 2:1 balanced octree.

    Nodes are numbered by integer lattice keys and hanging nodes are found by
    ``searchsorted`` over the sorted keys (``mesh_leaves``), so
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
    # 1. Leaves: anchors in lexicographic order and their levels
    active_mask = cell_tensor > 0
    anchors = torch.nonzero(active_mask)  # Shape: (N, 3) grid indices
    levels = cell_tensor[active_mask]  # Shape: (N,) refinement levels (m)
    depth = int(np.log2(cell_tensor.shape[0]))

    # 2. Nodes, connectivity and hanging rows from sorted lattice keys
    mesh = mesh_leaves(anchors, levels, depth)
    unique_grid_coords = key_to_ijk(mesh["node_keys"], depth)

    # 3. Physical coordinates (the grid ranges from 0 to 2**depth): exact
    #    float64 positions from the lattice keys, rounded once to float32
    nodes = centered_positions(unique_grid_coords, domain_length, depth).float()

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
    from .vtu_writer import VTUWriter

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


# ===========================================================================
# Lattice keys
# ===========================================================================


# ---------------------------------------------------------------------------
# Morton codes
# ---------------------------------------------------------------------------

_MORTON_BITS = 21  # 3 * 21 = 63 bits; MAX_DEPTH = 20 keeps zstart < 2**60


def _part1by2(x: torch.Tensor) -> torch.Tensor:
    """Spread the low 21 bits of ``x`` so that bit b moves to bit 3b."""
    x = x & 0x1FFFFF
    x = (x | (x << 32)) & 0x1F00000000FFFF
    x = (x | (x << 16)) & 0x1F0000FF0000FF
    x = (x | (x << 8)) & 0x100F00F00F00F00F
    x = (x | (x << 4)) & 0x10C30C30C30C30C3
    x = (x | (x << 2)) & 0x1249249249249249
    return x


def _compact1by2(x: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`_part1by2`."""
    x = x & 0x1249249249249249
    x = (x ^ (x >> 2)) & 0x10C30C30C30C30C3
    x = (x ^ (x >> 4)) & 0x100F00F00F00F00F
    x = (x ^ (x >> 8)) & 0x1F0000FF0000FF
    x = (x ^ (x >> 16)) & 0x1F00000000FFFF
    x = (x ^ (x >> 32)) & 0x1FFFFF
    return x


@wp.func
def _part1by2_w(x: wp.int64):
    # _part1by2 in Warp: bit b of the low 21 bits moves to bit 3b
    x = x & wp.int64(0x1FFFFF)
    x = (x | (x << wp.int64(32))) & wp.int64(0x1F00000000FFFF)
    x = (x | (x << wp.int64(16))) & wp.int64(0x1F0000FF0000FF)
    x = (x | (x << wp.int64(8))) & wp.int64(0x100F00F00F00F00F)
    x = (x | (x << wp.int64(4))) & wp.int64(0x10C30C30C30C30C3)
    x = (x | (x << wp.int64(2))) & wp.int64(0x1249249249249249)
    return x


@wp.func
def _compact1by2_w(v: wp.int64):
    # _compact1by2 in Warp: bit 3b moves to bit b
    x = v & wp.int64(0x1249249249249249)
    x = (x ^ (x >> wp.int64(2))) & wp.int64(0x10C30C30C30C30C3)
    x = (x ^ (x >> wp.int64(4))) & wp.int64(0x100F00F00F00F00F)
    x = (x ^ (x >> wp.int64(8))) & wp.int64(0x1F0000FF0000FF)
    x = (x ^ (x >> wp.int64(16))) & wp.int64(0x1F00000000FFFF)
    x = (x ^ (x >> wp.int64(32))) & wp.int64(0x1FFFFF)
    return x


@wp.func
def _morton_w(x: wp.int64, y: wp.int64, z: wp.int64):
    # morton_encode of one cell in Warp
    return (_part1by2_w(x) << wp.int64(2)) | (_part1by2_w(y) << wp.int64(1)) | _part1by2_w(z)


def _check_level(level):
    if isinstance(level, torch.Tensor):
        if level.numel() and (int(level.min()) < 0 or int(level.max()) > MAX_DEPTH):
            raise ValueError(f"levels must lie in [0, {MAX_DEPTH}]")
    elif not 0 <= int(level) <= MAX_DEPTH:
        raise ValueError(f"level {level} outside [0, {MAX_DEPTH}]")


def morton_encode(cell_ijk: torch.Tensor, level) -> torch.Tensor:
    """Morton code of cells given by their level-``level`` coordinates.

    ``cell_ijk[..., 3]`` must lie in ``[0, 2**level)``; ``level`` is an int or a
    tensor broadcastable to ``cell_ijk[..., 0]`` (only used for validation).
    """
    _check_level(level)
    c = cell_ijk.long()
    return (_part1by2(c[..., 0]) << 2) | (_part1by2(c[..., 1]) << 1) | _part1by2(c[..., 2])


def morton_decode(code: torch.Tensor, level=None) -> torch.Tensor:
    """Level coordinates ``(..., 3)`` of Morton codes (``level`` is unused)."""
    code = code.long()
    return torch.stack(
        (_compact1by2(code >> 2), _compact1by2(code >> 1), _compact1by2(code)), dim=-1
    )


def zstart(code: torch.Tensor, level, depth: int) -> torch.Tensor:
    """Morton code of a cell's first finest-level descendant."""
    _check_level(level)
    if isinstance(level, torch.Tensor):
        return code.long() << (3 * (depth - level.long()))
    return code.long() << (3 * (depth - int(level)))


# ---------------------------------------------------------------------------
# Sorted key sets
# ---------------------------------------------------------------------------


class SortedKeySet:
    """A set of distinct int64 keys with index lookup by ``searchsorted``.

    ``find`` returns indices into the array the set was built from (its
    original order), so a set built from a mesh's node keys answers "which
    node number has this key".
    """

    def __init__(self, keys: torch.Tensor, assume_sorted: bool = False):
        keys = keys.reshape(-1).long()
        if assume_sorted or keys.numel() < 2 or bool((keys[1:] > keys[:-1]).all()):
            self.keys = keys
            self.order: Optional[torch.Tensor] = None
        else:
            self.keys, self.order = keys.sort()
        if self.keys.numel() > 1 and not bool((self.keys[1:] > self.keys[:-1]).all()):
            raise ValueError("SortedKeySet keys must be distinct")

    def __len__(self) -> int:
        return int(self.keys.numel())

    @property
    def device(self):
        return self.keys.device

    def original_keys(self) -> torch.Tensor:
        """The keys in the order they were given."""
        if self.order is None:
            return self.keys
        out = torch.empty_like(self.keys)
        out[self.order] = self.keys
        return out

    def _pos(self, q: torch.Tensor):
        q = q.long()
        n = self.keys.numel()
        if n == 0:
            return torch.zeros_like(q), torch.zeros(q.shape, dtype=torch.bool, device=q.device)
        pos = torch.searchsorted(self.keys, q).clamp(max=n - 1)
        return pos, self.keys[pos] == q

    def find(self, q: torch.Tensor) -> torch.Tensor:
        """Original index of each query key, or -1 when absent."""
        pos, hit = self._pos(q)
        idx = pos if self.order is None else self.order[pos]
        return torch.where(hit, idx, torch.full_like(idx, -1))

    def isin(self, q: torch.Tensor) -> torch.Tensor:
        return self._pos(q)[1]

    def diff(self, other: "SortedKeySet"):
        """Compare this (old) set with ``other`` (new).

        Returns ``(added, removed, old2new, new2old)``: sorted keys only in
        ``other``; sorted keys only in ``self``; for each old index the new
        index or -1; for each new index the old index or -1.
        """
        added = other.keys[~self.isin(other.keys)]
        removed = self.keys[~other.isin(self.keys)]
        old2new = other.find(self.original_keys())
        new2old = self.find(other.original_keys())
        return added, removed, old2new, new2old


# ---------------------------------------------------------------------------
# Lattice frame
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LatticeFrame:
    """Map between finest-lattice coordinates and positions.

    ``position = origin + ijk * spacing`` per axis, in float64.  ``origin`` is
    the position of lattice point (0, 0, 0), the cube corner.  ``domain_length``
    is set only for the centred cube that ``sdf2octree`` uses.  Node positions
    are these float64 values, rounded once to float32 where float32 is stored
    (``sdf2octree`` uses the same arithmetic, ``centered_positions``).
    """

    origin: tuple
    spacing: tuple
    depth: int
    domain_length: Optional[float] = None

    def __post_init__(self):
        object.__setattr__(self, "origin", tuple(float(v) for v in self.origin))
        object.__setattr__(self, "spacing", tuple(float(v) for v in self.spacing))
        object.__setattr__(self, "depth", int(self.depth))
        if len(self.origin) != 3 or len(self.spacing) != 3:
            raise ValueError("origin and spacing need 3 components")
        if not 0 <= self.depth <= MAX_DEPTH:
            raise ValueError(f"depth {self.depth} outside [0, {MAX_DEPTH}]")
        if min(self.spacing) <= 0:
            raise ValueError("spacing must be positive")

    # -- constructors ------------------------------------------------------
    @classmethod
    def centered_cube(cls, domain_length: float, depth: int) -> "LatticeFrame":
        """The frame of ``sdf2octree(..., domain_length)``: the cube
        ``[-L/2, L/2]^3`` with ``2**depth`` cells per side."""
        L = float(domain_length)
        h = L / (2**depth)
        return cls((-L / 2,) * 3, (h,) * 3, depth, L)

    @classmethod
    def from_dict(cls, d) -> "LatticeFrame":
        if isinstance(d, LatticeFrame):
            return d
        return cls(d["origin"], d["spacing"], d["depth"], d.get("domain_length"))

    def to_dict(self) -> dict:
        return {
            "origin": list(self.origin),
            "spacing": list(self.spacing),
            "depth": self.depth,
            "domain_length": self.domain_length,
        }

    def scaled(self, axis_scale: Sequence[float], geo_min: Sequence[float]) -> "LatticeFrame":
        """Frame after ``physical = (position - geo_min) * axis_scale``
        (``scale_octree_nodes_to_physical``)."""
        s = [float(v) for v in torch.as_tensor(axis_scale, dtype=torch.float64).reshape(-1).expand(3)]
        g = [float(v) for v in torch.as_tensor(geo_min, dtype=torch.float64).reshape(-1).expand(3)]
        return LatticeFrame(
            [(o - gi) * si for o, gi, si in zip(self.origin, g, s)],
            [h * si for h, si in zip(self.spacing, s)],
            self.depth,
        )

    # -- mapping -----------------------------------------------------------
    @property
    def n_cells(self) -> int:
        return 1 << self.depth

    def _vec(self, v, device):
        return torch.tensor(v, dtype=torch.float64, device=device)

    def positions(self, ijk: torch.Tensor) -> torch.Tensor:
        """Exact float64 positions of lattice coordinates ``ijk[..., 3]``."""
        dev = ijk.device
        return self._vec(self.origin, dev) + ijk.to(torch.float64) * self._vec(self.spacing, dev)

    def key_positions(self, keys: torch.Tensor) -> torch.Tensor:
        return self.positions(key_to_ijk(keys, self.depth))

    def to_lattice(self, points: torch.Tensor) -> torch.Tensor:
        """Continuous float64 lattice coordinates of positions."""
        dev = points.device
        return (points.to(torch.float64) - self._vec(self.origin, dev)) / self._vec(self.spacing, dev)

    def ijk_from_positions(self, points: torch.Tensor, tol: float = 1e-3):
        """Round positions to lattice points; return ``(ijk, max_residual)``.

        Raises ``ValueError`` if a residual exceeds ``tol`` cells or a point
        lies outside the cube.
        """
        u = self.to_lattice(points)
        ijk = torch.round(u)
        resid = float((u - ijk).abs().max()) if u.numel() else 0.0
        if resid > tol:
            raise ValueError(
                f"positions are off the lattice by {resid:.3g} cells (tolerance {tol})"
            )
        ijk = ijk.long()
        if ijk.numel() and (int(ijk.min()) < 0 or int(ijk.max()) > self.n_cells):
            raise ValueError("positions lie outside the frame's cube")
        return ijk, resid


def keys_from_positions(nodes: torch.Tensor, frame: LatticeFrame, tol: float = 1e-3) -> torch.Tensor:
    """Node keys of positions in ``frame``; checks the rounding residual."""
    ijk, _ = frame.ijk_from_positions(nodes, tol)
    return node_key(ijk, frame.depth)


# ---------------------------------------------------------------------------
# Query points
# ---------------------------------------------------------------------------


def cast_query_points(x: torch.Tensor) -> torch.Tensor:
    """Cast SDF query coordinates to the dtype every SDF source receives.

    float32.  Lattice positions are computed in float64 and rounded once
    here, so a query point is the correctly rounded lattice point (float16
    moved points by up to 4.6% of a finest cell at depth 8 when the cube's
    half-side is not a power of two; Probe A).  Every SDF query path
    (``hierarchical_extraction``, the sub-cell quadrature, the
    shape-optimization samplers) goes through this function.
    """
    return x.to(torch.float32)


def lattice_query_points(idx: torch.Tensor, bbox_min, bbox_max, level: int) -> torch.Tensor:
    """Query positions of level-``level`` lattice indices ``idx[..., 3]``:
    ``bbox_min + idx * (bbox_max - bbox_min) / 2**level`` in float64, rounded
    once to float32."""
    lo = torch.as_tensor(bbox_min, dtype=torch.float64, device=idx.device)
    hi = torch.as_tensor(bbox_max, dtype=torch.float64, device=idx.device)
    return cast_query_points(lo + idx.to(torch.float64) * ((hi - lo) / (2**level)))


# ---------------------------------------------------------------------------
# Hanging-node invariants (keyed table check, used by check_cut_invariants)
# ---------------------------------------------------------------------------


@dataclass
class CutInvariantReport:
    """Result of the hanging-node and octree rule checks.

    ``master_is_slave``: node ids that are a master in some row and a slave in
    another (condensation is wrong on such meshes).  ``multi_row_slaves``:
    slaves with more than one row in one table.  ``slaves_in_both``: slaves
    that appear in both tables.  The optional octree checks are filled by
    ``check_cut_invariants``.
    """

    master_is_slave: torch.Tensor
    multi_row_slaves: torch.Tensor
    slaves_in_both: torch.Tensor
    n_edge_rows: int = 0
    n_face_rows: int = 0
    balance_violations: Optional[int] = None
    max_level_jump: Optional[int] = None
    coverage_ok: Optional[bool] = None
    extra: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        good = (
            self.master_is_slave.numel() == 0
            and self.multi_row_slaves.numel() == 0
            and self.slaves_in_both.numel() == 0
        )
        if self.balance_violations is not None:
            good = good and self.balance_violations == 0
        if self.coverage_ok is not None:
            good = good and self.coverage_ok
        return good

    def summary(self) -> str:
        parts = [
            f"master_is_slave={self.master_is_slave.numel()}",
            f"multi_row_slaves={self.multi_row_slaves.numel()}",
            f"slaves_in_both={self.slaves_in_both.numel()}",
        ]
        if self.balance_violations is not None:
            parts.append(f"balance_violations={self.balance_violations}")
            parts.append(f"max_level_jump={self.max_level_jump}")
        if self.coverage_ok is not None:
            parts.append(f"coverage_ok={self.coverage_ok}")
        return "CutInvariantReport(" + ", ".join(parts) + ")"

    def raise_if_failed(self):
        if not self.ok:
            raise ValueError(f"octree invariants violated: {self.summary()}")


def _table_rows(t, width, device):
    if t is None:
        return torch.empty((0, width), dtype=torch.long, device=device)
    return torch.as_tensor(t, device=device).long().reshape(-1, width)


def check_hanging_tables(edge_hanging, face_hanging) -> CutInvariantReport:
    """Check that no master is a slave and every slave has exactly one row.

    Cost O(H log H) with sorted membership tests.  ``None`` or empty tables
    are allowed.
    """
    device = None
    for t in (edge_hanging, face_hanging):
        if isinstance(t, torch.Tensor):
            device = t.device
            break
    eh = _table_rows(edge_hanging, 3, device)
    fh = _table_rows(face_hanging, 5, device)
    se, sf = eh[:, 0], fh[:, 0]
    masters = torch.unique(torch.cat([eh[:, 1:].reshape(-1), fh[:, 1:].reshape(-1)]))
    slaves_all = torch.cat([se, sf])
    slaves = torch.unique(slaves_all)
    master_is_slave = masters[SortedKeySet(slaves, assume_sorted=True).isin(masters)]

    def multi(s):
        u, c = torch.unique(s, return_counts=True)
        return u[c > 1]

    multi_rows = torch.unique(torch.cat([multi(se), multi(sf)]))
    use = torch.unique(se)
    both = use[SortedKeySet(torch.unique(sf), assume_sorted=True).isin(use)]
    return CutInvariantReport(
        master_is_slave=master_is_slave,
        multi_row_slaves=multi_rows,
        slaves_in_both=both,
        n_edge_rows=int(eh.shape[0]),
        n_face_rows=int(fh.shape[0]),
    )


# ===========================================================================
# Hanging-node invariants of a solver mesh
# ===========================================================================


@dataclasses.dataclass
class InvariantReport:
    n_nodes: int = 0
    n_elements: int = 0
    n_edge_rows: int = 0
    n_face_rows: int = 0
    masters_that_are_slaves: int = 0
    slaves_with_multiple_rows: int = 0
    slaves_in_both_tables: int = 0
    max_vertex_level_jump: int = 0
    vertex_balance_violations: int = 0
    example_bad_masters: list = dataclasses.field(default_factory=list)
    example_bad_slaves: list = dataclasses.field(default_factory=list)
    example_unbalanced_nodes: list = dataclasses.field(default_factory=list)
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return (
            self.masters_that_are_slaves == 0
            and self.slaves_with_multiple_rows == 0
            and self.slaves_in_both_tables == 0
            and self.vertex_balance_violations == 0
        )

    def summary(self) -> str:
        head = "octree invariants OK" if self.ok else "octree invariants VIOLATED"
        s = (
            f"{head}: {self.n_elements} elements, {self.n_nodes} nodes, "
            f"{self.n_edge_rows} edge + {self.n_face_rows} face rows; "
            f"masters that are slaves {self.masters_that_are_slaves}, "
            f"slaves with >1 row {self.slaves_with_multiple_rows}, "
            f"slaves in both tables {self.slaves_in_both_tables}, "
            f"max vertex level jump {self.max_vertex_level_jump} "
            f"({self.vertex_balance_violations} nodes > 1); {1e3 * self.seconds:.2f} ms"
        )
        if self.example_bad_masters:
            s += f"; e.g. masters {self.example_bad_masters}"
        if self.example_bad_slaves:
            s += f"; e.g. slaves {self.example_bad_slaves}"
        if self.example_unbalanced_nodes:
            s += f"; e.g. unbalanced nodes {self.example_unbalanced_nodes}"
        return s


def _rows(table, ncols):
    if table is None:
        return None
    t = torch.as_tensor(table)
    if t.numel() == 0:
        return None
    return t.reshape(-1, ncols).long()


def element_levels(nodes, elements) -> torch.Tensor:
    """Leaf level of each hex relative to the finest one (0 = finest).

    The edge from corner 0 to corner 1 (VTK order) has length h·2^r for an
    element r levels coarser than the finest; r is recovered by rounding
    log2 of the ratio, which is exact for any float32 octree lattice.
    """
    nodes = torch.as_tensor(nodes)
    elements = torch.as_tensor(elements, device=nodes.device).long()
    e01 = nodes[elements[:, 1]] - nodes[elements[:, 0]]
    length = e01.double().norm(dim=1)
    h = length.min().clamp(min=1e-300)
    return torch.round(torch.log2(length / h)).long()


def _check_tables_numpy(rep, edge, face, n_examples):
    slaves = np.concatenate([t[:, 0] for t in (edge, face) if t is not None])
    masters = np.concatenate([t[:, 1:].reshape(-1) for t in (edge, face) if t is not None])
    uniq, counts = np.unique(slaves, return_counts=True)
    multi = uniq[counts > 1]
    rep.slaves_with_multiple_rows = int(multi.size)
    if edge is not None and face is not None:
        rep.slaves_in_both_tables = int(
            np.intersect1d(np.unique(edge[:, 0]), np.unique(face[:, 0])).size)
    bad = np.intersect1d(np.unique(masters), uniq)
    rep.masters_that_are_slaves = int(bad.size)
    rep.example_bad_masters = bad[:n_examples].tolist()
    rep.example_bad_slaves = multi[:n_examples].tolist()


def _check_tables_torch(rep, edge, face, n_examples):
    """Same counts on the GPU: |A ∩ B| = |A| + |B| - |A ∪ B| for unique sets."""
    if edge is not None and face is not None:
        face = face.to(edge.device)
    slaves = torch.cat([t[:, 0] for t in (edge, face) if t is not None])
    masters = torch.cat([t[:, 1:].reshape(-1) for t in (edge, face) if t is not None])
    uniq, counts = torch.unique(slaves, return_counts=True)
    rep.slaves_with_multiple_rows = int((counts > 1).sum())
    if edge is not None and face is not None:
        ue, uf = torch.unique(edge[:, 0]), torch.unique(face[:, 0])
        rep.slaves_in_both_tables = int(
            ue.numel() + uf.numel() - torch.unique(torch.cat([ue, uf])).numel())
    um = torch.unique(masters)
    rep.masters_that_are_slaves = int(
        um.numel() + uniq.numel() - torch.unique(torch.cat([um, uniq])).numel())
    if rep.masters_that_are_slaves or rep.slaves_with_multiple_rows:
        # Rare (a broken mesh): take the examples on the host.
        tmp = InvariantReport()
        _check_tables_numpy(
            tmp,
            edge.cpu().numpy() if edge is not None else None,
            face.cpu().numpy() if face is not None else None,
            n_examples,
        )
        rep.example_bad_masters = tmp.example_bad_masters
        rep.example_bad_slaves = tmp.example_bad_slaves


def check_hanging_invariants(
    edge_hanging=None, face_hanging=None, elements=None, nodes=None, n_examples=5
) -> InvariantReport:
    """Check the hanging-node tables (and, given elements/nodes, vertex balance).

    ``edge_hanging`` rows are ``[slave, m1, m2]``, ``face_hanging`` rows are
    ``[slave, m1, m2, m3, m4]`` (sdf2octree's format).
    """
    t0 = time.perf_counter()
    rep = InvariantReport()
    edge = _rows(edge_hanging, 3)
    face = _rows(face_hanging, 5)
    rep.n_edge_rows = int(edge.shape[0]) if edge is not None else 0
    rep.n_face_rows = int(face.shape[0]) if face is not None else 0
    tables = [t for t in (edge, face) if t is not None]
    if tables and tables[0].is_cuda:
        _check_tables_torch(rep, edge, face, n_examples)
    elif tables:
        # torch's CPU sort is slow under thread contention; NumPy is not.
        _check_tables_numpy(
            rep,
            edge.cpu().numpy() if edge is not None else None,
            face.cpu().numpy() if face is not None else None,
            n_examples,
        )

    if elements is not None and nodes is not None:
        # Vertex balance on the nodes' device.  Per leaf level, one bincount
        # marks the nodes touched by a leaf of that level; the jump at a node is
        # its highest marked level minus its lowest.  (Levels span <= depth+1
        # values, so this is a handful of O(8M) passes, with no scatter-min.)
        nodes_t = torch.as_tensor(nodes)
        elems = torch.as_tensor(elements, device=nodes_t.device).long()
        rep.n_nodes = int(nodes_t.shape[0])
        rep.n_elements = int(elems.shape[0])
        if elems.numel() > 0:
            n = nodes_t.shape[0]
            lev = element_levels(nodes_t, elems)
            lo = torch.full((n,), 1 << 30, dtype=torch.int64, device=elems.device)
            hi = torch.full((n,), -1, dtype=torch.int64, device=elems.device)
            for L in torch.unique(lev).tolist():
                touched = torch.bincount(elems[lev == L].reshape(-1), minlength=n) > 0
                lo = torch.where(touched & (lo > L), torch.full_like(lo, L), lo)
                hi = torch.where(touched, torch.full_like(hi, L), hi)
            jump = torch.where(hi >= 0, hi - lo, torch.zeros_like(hi))
            rep.max_vertex_level_jump = int(jump.max())
            badn = torch.nonzero(jump > 1).flatten()
            rep.vertex_balance_violations = int(badn.numel())
            rep.example_unbalanced_nodes = badn[:n_examples].tolist()

    rep.seconds = time.perf_counter() - t0
    return rep



def check_field_mesh(field, edge_hanging, face_hanging, elements, nodes, mode="warn"):
    """Run the check for a field's mesh build and act on ``mode``.

    ``"warn"`` logs violations through ``field.log`` and ``warnings.warn``,
    ``"raise"`` raises ``RuntimeError``, ``"off"`` does nothing.  A clean mesh
    produces no output, so the default adds nothing to a normal log.
    """
    mode = str(mode).lower()
    if mode == "off":
        return None
    if mode not in ("warn", "raise"):
        raise ValueError(
            f"check_octree_invariants must be 'warn', 'raise' or 'off', got {mode!r}"
        )
    rep = check_hanging_invariants(edge_hanging, face_hanging, elements, nodes)
    field._octree_invariant_report = rep
    if rep.ok:
        return rep
    msg = (
        f"{rep.summary()}. condense_bsr_inplace assumes no master is a slave; "
        f"CᵀKC is wrong on this mesh."
    )
    if mode == "raise":
        raise RuntimeError(msg)
    log = getattr(field, "log", None)
    if callable(log):
        log("WARNING: " + msg)
    warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return rep


# ===========================================================================
# Octree cuts
# ===========================================================================


class CutRef:
    """A reference to an ``OctreeCut`` stored inside a mesh dictionary.

    ``copy.deepcopy`` returns the reference itself, because
    ``ShapeOptTrimmed.step`` deep-copies dictionary values and the cut is
    immutable by convention.
    """

    __slots__ = ("cut",)

    def __init__(self, cut: "OctreeCut"):
        self.cut = cut

    def __deepcopy__(self, memo):
        return self

    def __copy__(self):
        return self

    def __repr__(self):
        return f"CutRef(V={self.cut.n_nodes}, M={self.cut.n_elems})"


def referenced_cut(d: dict) -> Optional["OctreeCut"]:
    """The cut held by a mesh dictionary's ``octree_cut`` entry, if it
    describes the dictionary's mesh, else None.

    It does when it is a ``CutRef`` with the dictionary's node and element
    counts, on the nodes' device, without a ``keep_elem`` mask, and the
    dictionary's ``frame`` entry is the cut's frame.  ``from_octree_dict``
    then recovers the same frame, keys, levels, codes, element order and
    hanging rows, so a caller can use this cut instead of deriving them
    again.  Its ``node_sdf`` need not be the dictionary's SDF entry.
    """
    ref = d.get("octree_cut")
    if not isinstance(ref, CutRef):
        return None
    c = ref.cut
    nodes, elements, fr = d.get("nodes"), d.get("elements"), d.get("frame")
    if nodes is None or elements is None or fr is None or c.keep_elem is not None:
        return None
    if c.n_nodes != len(nodes) or c.n_elems != len(elements):
        return None
    if isinstance(nodes, torch.Tensor) and nodes.device != c.device:
        return None
    try:
        if LatticeFrame.from_dict(fr) != c.frame:
            return None
    except (KeyError, TypeError, ValueError):
        return None
    return c


@dataclass
class OctreeCut:
    """A keyed octree leaf mesh.

    Attributes:
        depth: finest level ``D`` of the lattice.
        frame: ``LatticeFrame`` of the global cube.
        node_keys: int64 ``[V]``, strictly increasing (legacy node order).
        elements: int64 ``[M, 8]``, VTK corner order, indices into nodes.
        elem_level: int8 ``[M]``.
        elem_code: int64 ``[M]``, Morton code at the element's own level.
        zorder: int64 ``[M]``, the permutation that sorts ``elem_zstart``.
        edge_hanging: int64 ``[He, 3]``  ``[slave, m1, m2]`` (masters sorted).
        face_hanging: int64 ``[Hf, 5]``  ``[slave, m1..m4]`` (masters sorted).
        node_sdf: ``[V]`` SDF values in their source dtype, or ``None``.
        keep_elem: bool ``[M]`` mask of active elements, or ``None`` (all).
        frame_source: where the frame came from: ``"given"``, ``"dict"``,
            ``"producer"`` (``octree_depth``/``domain_length`` entries) or
            ``"inferred"``.  An inferred frame of a clipped mesh is unique
            only up to a shift by a multiple of the coarsest leaf size.
    """

    depth: int
    frame: Optional[LatticeFrame]
    node_keys: torch.Tensor
    elements: torch.Tensor
    elem_level: torch.Tensor
    elem_code: torch.Tensor
    zorder: torch.Tensor
    edge_hanging: torch.Tensor
    face_hanging: torch.Tensor
    node_sdf: Optional[torch.Tensor] = None
    keep_elem: Optional[torch.Tensor] = None
    frame_source: str = "given"
    _keyset: Optional[SortedKeySet] = field(default=None, repr=False, compare=False)

    # -- sizes and derived arrays -------------------------------------------
    @property
    def n_nodes(self) -> int:
        return int(self.node_keys.numel())

    @property
    def n_elems(self) -> int:
        return int(self.elements.shape[0])

    @property
    def device(self):
        return self.node_keys.device

    @property
    def node_ijk(self) -> torch.Tensor:
        """``[V, 3]`` finest-lattice coordinates of the nodes."""
        return key_to_ijk(self.node_keys, self.depth)

    @property
    def node_keyset(self) -> SortedKeySet:
        if self._keyset is None:
            self._keyset = SortedKeySet(self.node_keys, assume_sorted=True)
        return self._keyset

    @property
    def elem_scale(self) -> torch.Tensor:
        """``[M]`` element size in finest cells."""
        return torch.ones_like(self.elem_code) << (self.depth - self.elem_level.long())

    @property
    def elem_anchor(self) -> torch.Tensor:
        """``[M, 3]`` finest-lattice coordinates of each element's corner 0."""
        return morton_decode(self.elem_code) * self.elem_scale.unsqueeze(1)

    @property
    def leaf_keys(self) -> torch.Tensor:
        """``[M]`` int64 location codes ``(1 << 3*level) | code``: one integer
        per leaf that is unique across levels (the sentinel bit marks the
        level).  Two cuts of the same lattice share a leaf iff they share its
        location code; ``cut_delta`` diffs cuts with it."""
        return (torch.ones_like(self.elem_code) << (3 * self.elem_level.long())) | self.elem_code

    @property
    def elem_zstart(self) -> torch.Tensor:
        """``[M]`` Morton code (level D) of each element's first finest cell."""
        return self.elem_code << (3 * (self.depth - self.elem_level.long()))

    def positions(self, mode: str = "f32") -> torch.Tensor:
        """Node positions from the keys: ``"f64"`` exact (any frame) or
        ``"f32"`` the float64 values rounded once (what ``sdf2octree``
        stores)."""
        if self.frame is None:
            raise ValueError("cut has no frame")
        if mode == "f64":
            return self.frame.positions(self.node_ijk)
        if mode == "f32":
            return self.frame.positions(self.node_ijk).float()
        raise ValueError(f"unknown position mode {mode!r}")

    # -- conversion to and from today's dictionary ---------------------------
    def to_octree_dict(
        self,
        position_mode: str = "f32",
        sdf_key: str = "sdf",
        include_keys: bool = False,
        keep_empty_hanging: bool = False,
    ) -> dict:
        """Today's mesh dictionary (``nodes``, ``elements``, SDF entry, and
        ``edge_hanging`` / ``face_hanging`` when non-empty, as the producers
        write them).  With ``include_keys`` it also carries ``node_keys``,
        ``elem_level``, ``elem_code``, ``frame`` and ``octree_cut`` (a
        ``CutRef``)."""
        d = {"nodes": self.positions(position_mode), "elements": self.elements}
        if self.node_sdf is not None:
            d[sdf_key] = self.node_sdf
        if keep_empty_hanging or self.edge_hanging.shape[0] > 0:
            d["edge_hanging"] = self.edge_hanging
        if keep_empty_hanging or self.face_hanging.shape[0] > 0:
            d["face_hanging"] = self.face_hanging
        if include_keys:
            d["node_keys"] = self.node_keys
            d["elem_level"] = self.elem_level
            d["elem_code"] = self.elem_code
            d["frame"] = self.frame
            d["octree_cut"] = CutRef(self)
        return d

    @classmethod
    def from_octree_dict(
        cls,
        d: dict,
        frame: Optional[LatticeFrame] = None,
        depth: Optional[int] = None,
        tol: float = 1e-3,
    ) -> "OctreeCut":
        """Legacy adapter: recover keys, levels and the frame from a mesh dict.

        The frame is taken, in this order, from the ``frame`` argument, the
        dictionary's ``frame`` entry, or the producer's ``octree_depth`` and
        ``domain_length`` entries (``trimesh_to_octree``).  A frame from the
        dictionary that does not fit the node positions (for example after
        the nodes were scaled to physical space) is ignored.  Otherwise the
        frame is inferred: the spacing from the smallest node spacing per axis
        and the origin from the leaf anchors, which in the true frame are
        multiples of their own cell size.  ``ValueError`` if no origin passes.

        Inference assumes the mesh has at least one finest-level leaf; pass
        ``frame`` (or ``depth``) otherwise.  Element order, node order,
        hanging rows and SDF values are kept as they are.
        """
        nodes = torch.as_tensor(d["nodes"])
        elements = torch.as_tensor(d["elements"]).long().to(nodes.device)
        sdf = d.get("sdf", d.get("node_sdf"))

        candidates = []
        if frame is not None:
            candidates.append((LatticeFrame.from_dict(frame), "given", True))
        if d.get("frame") is not None:
            candidates.append((LatticeFrame.from_dict(d["frame"]), "dict", False))
        if d.get("octree_depth") is not None and d.get("domain_length") is not None:
            candidates.append(
                (LatticeFrame.centered_cube(float(d["domain_length"]), int(d["octree_depth"])),
                 "producer", False)
            )
        chosen = None
        for fr, src, strict in candidates:
            try:
                ijk, _ = fr.ijk_from_positions(nodes, tol)
                levels = _levels_from_corners(ijk, elements, fr.depth)
                chosen = (fr, src, ijk, levels)
                break
            except ValueError:
                if strict:
                    raise
        if chosen is None:
            fr = _infer_frame(nodes, elements, depth, tol)
            ijk, _ = fr.ijk_from_positions(nodes, tol)
            levels = _levels_from_corners(ijk, elements, fr.depth)
            chosen = (fr, "inferred", ijk, levels)
        fr, src, ijk, levels = chosen

        keys = node_key(ijk, fr.depth)
        if keys.numel() > 1 and not bool((keys[1:] > keys[:-1]).all()):
            raise ValueError(
                "mesh nodes are not in strictly ascending key order "
                "(duplicate nodes or a non-legacy node order)"
            )
        anchors = ijk[elements[:, 0]]
        scale = torch.ones_like(levels) << (fr.depth - levels)
        code = morton_encode(anchors // scale.unsqueeze(1), levels)

        dev = nodes.device
        eh = d.get("edge_hanging")
        fh = d.get("face_hanging")
        eh = torch.empty((0, 3), dtype=torch.long, device=dev) if eh is None else torch.as_tensor(eh).long()
        fh = torch.empty((0, 5), dtype=torch.long, device=dev) if fh is None else torch.as_tensor(fh).long()
        zs = code << (3 * (fr.depth - levels))
        return cls(
            depth=fr.depth,
            frame=fr,
            node_keys=keys,
            elements=elements,
            elem_level=levels.to(torch.int8),
            elem_code=code,
            zorder=torch.argsort(zs),
            edge_hanging=eh,
            face_hanging=fh,
            node_sdf=sdf,
            keep_elem=None,
            frame_source=src,
        )


def exact_node_positions(d: dict, tol: float = 1e-3) -> Optional[torch.Tensor]:
    """Exact float64 node positions of a mesh dictionary, from its frame.

    The frame is the dictionary's ``frame`` entry, or the centred cube of its
    ``domain_length`` entry at the depth that the smallest node spacing gives.
    It is used only if every node lies within ``tol`` finest cells of a
    lattice point of the frame's cube, and the positions are then computed
    from the lattice coordinates (``LatticeFrame.positions``).  Returns
    ``None`` when the dictionary has no fitting frame (the caller keeps the
    stored positions).
    """
    nodes = d.get("nodes")
    if nodes is None:
        return None
    nodes = torch.as_tensor(nodes)
    if nodes.ndim != 2 or nodes.shape[1] != 3 or nodes.shape[0] == 0:
        return None
    candidates = []
    if d.get("frame") is not None:
        try:
            candidates.append(LatticeFrame.from_dict(d["frame"]))
        except (KeyError, TypeError, ValueError):
            pass
    if not candidates and d.get("domain_length") is not None:
        L = float(d["domain_length"])
        x = nodes[:, 0].to(torch.float64)
        ux = torch.unique(x)
        if ux.numel() >= 2:
            hmin = float((ux[1:] - ux[:-1]).min())
            depth = int(round(math.log2(L / hmin))) if hmin > 0 else -1
            if 0 <= depth <= 20:
                candidates.append(LatticeFrame.centered_cube(L, depth))
    for fr in candidates:
        try:
            ijk, _ = fr.ijk_from_positions(nodes, tol)
        except ValueError:
            continue
        return fr.positions(ijk)
    return None


# ---------------------------------------------------------------------------
# Leaf mesher
# ---------------------------------------------------------------------------


def leaves_from_dense(cell_tensor: torch.Tensor):
    """Leaves of a dense level array (``existing_anchors``): ``(codes, levels)``,
    in ``torch.nonzero`` order."""
    depth = (int(cell_tensor.shape[0]) - 1).bit_length()
    if cell_tensor.shape != (1 << depth,) * 3:
        raise ValueError(f"cell_tensor must be (2^D)^3, got {tuple(cell_tensor.shape)}")
    mask = cell_tensor > 0
    anchors = torch.nonzero(mask)
    levels = cell_tensor[mask].long()
    scale = torch.ones_like(levels) << (depth - levels)
    return morton_encode(anchors // scale.unsqueeze(1), levels), levels


def _gather_dense(sdf_tensor, ijk):
    return sdf_tensor[ijk[:, 0], ijk[:, 1], ijk[:, 2]]


def leaves_to_mesh(
    leaf_codes: torch.Tensor,
    leaf_levels: torch.Tensor,
    depth: int,
    frame: Optional[LatticeFrame] = None,
    sdf_lookup: Union[None, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]] = None,
) -> OctreeCut:
    """Mesh any 2:1-balanced set of leaves, with no dense lookup table.

    Args:
        leaf_codes: int64 ``[M]`` Morton codes of the leaves at their levels.
        leaf_levels: integer ``[M]`` leaf levels.
        depth: finest level ``D``.
        frame: the cube frame (stored on the cut; needed for positions).
        sdf_lookup: ``None``; a dense ``(2^D+1)^3`` SDF array (gathered at the
            node coordinates exactly as ``sdf2octree`` does); or a callable
            ``f(node_ijk [V, 3]) -> [V]``.

    Elements come out in lexicographic anchor order, so for the leaves of a
    dense level array the result equals ``sdf2octree`` bit for bit.
    """
    codes = leaf_codes.long()
    levels = leaf_levels.long()
    scale = torch.ones_like(levels) << (depth - levels)
    anchors = morton_decode(codes) * scale.unsqueeze(1)
    m = mesh_leaves(anchors, levels, depth)
    order = m["order"]
    if order is not None:
        codes = codes[order]
        levels = levels[order]
    node_keys = m["node_keys"]
    sdf = None
    if sdf_lookup is not None:
        ijk = key_to_ijk(node_keys, depth)
        if isinstance(sdf_lookup, torch.Tensor):
            sdf = _gather_dense(sdf_lookup, ijk)
        else:
            sdf = sdf_lookup(ijk)
    zs = codes << (3 * (depth - levels))
    return OctreeCut(
        depth=int(depth),
        frame=frame,
        node_keys=node_keys,
        elements=m["elements"],
        elem_level=levels.to(torch.int8),
        elem_code=codes,
        zorder=torch.argsort(zs),
        edge_hanging=m["edge_hanging"],
        face_hanging=m["face_hanging"],
        node_sdf=sdf,
    )


# ---------------------------------------------------------------------------
# Legacy adapter helpers
# ---------------------------------------------------------------------------


def _levels_from_corners(ijk, elements, depth):
    """Element levels from the lattice extent between corners 0 and 6."""
    if elements.shape[0] == 0:
        return torch.empty(0, dtype=torch.long, device=ijk.device)
    a = ijk[elements[:, 0]]
    ext = ijk[elements[:, 6]] - a
    s = ext[:, 0]
    if not bool(((ext == s.unsqueeze(1)).all(dim=1) & (s > 0)).all()):
        raise ValueError("elements are not lattice-aligned cubes in this frame")
    if not bool(((s & (s - 1)) == 0).all()):
        raise ValueError("element sizes are not powers of two in this frame")
    if not bool((a % s.unsqueeze(1) == 0).all()):
        raise ValueError("leaf anchors are not multiples of their size in this frame")
    log2s = torch.round(torch.log2(s.double())).long()
    levels = depth - log2s
    if int(levels.min()) < 0:
        raise ValueError("an element is larger than the frame's cube")
    return levels


def _infer_frame(nodes, elements, depth=None, tol=1e-3) -> LatticeFrame:
    x = nodes.to(torch.float64)
    lo = x.min(dim=0).values
    hi = x.max(dim=0).values
    h = torch.empty(3, dtype=torch.float64, device=x.device)
    for ax in range(3):
        ux = torch.unique(x[:, ax])
        if ux.numel() < 2:
            raise ValueError("cannot infer the lattice spacing from a flat mesh")
        h[ax] = (ux[1:] - ux[:-1]).min()
    # refine the spacing from the full span (reduces float32 rounding)
    idx_max = torch.round((hi - lo) / h)
    h = (hi - lo) / idx_max
    u = (x - lo) / h
    idx = torch.round(u)
    resid = float((u - idx).abs().max())
    if resid > tol:
        raise ValueError(f"nodes do not lie on a lattice (residual {resid:.3g} cells)")
    idx = idx.long()
    a = idx[elements[:, 0]]
    ext = idx[elements[:, 6]] - a
    s = ext[:, 0]
    if not bool(((ext == s.unsqueeze(1)).all(dim=1) & (s > 0)).all()):
        raise ValueError("elements are not lattice-aligned cubes")
    if not bool(((s & (s - 1)) == 0).all()):
        raise ValueError("element sizes are not powers of two of the smallest spacing")
    big = int(torch.argmax(s))
    S = int(s[big])
    t = (-a[big]) % S  # origin shift (in cells) per axis, unique modulo S
    if not bool(((a + t) % s.unsqueeze(1) == 0).all()):
        raise ValueError(
            "no lattice origin makes every leaf anchor a multiple of its own size; "
            "pass the frame explicitly"
        )
    need = int((idx.max(dim=0).values + t).max())
    if depth is None:
        depth = max(need, S, 1).bit_length() - 1
        if (1 << depth) < max(need, S):
            depth += 1
    elif (1 << int(depth)) < need:
        raise ValueError(f"mesh does not fit a depth-{depth} cube")
    origin = lo - t.to(torch.float64) * h
    return LatticeFrame(origin.tolist(), h.tolist(), int(depth))


# ---------------------------------------------------------------------------
# Clamp and locate
# ---------------------------------------------------------------------------


def clamp_cut(cut: OctreeCut, level: int) -> OctreeCut:
    """Replace every leaf finer than ``level`` by its level-``level`` ancestor.

    Clamping is 1-Lipschitz on leaf levels, so a vertex-balanced cut stays
    vertex-balanced.  A clamped cell is active (``keep_elem``) if any of its
    descendants is active.  Node SDF values are copied by key from ``cut``
    (every clamped node is a node of a full cut); nodes that a compacted
    (trimmed or clipped) cut lacks get NaN.
    """
    level = int(level)
    lv = cut.elem_level.long()
    if cut.n_elems == 0 or level >= int(lv.max()):
        return cut  # nothing to coarsen: the cut itself
    if level < 0:
        raise ValueError("level must be >= 0")
    D = cut.depth
    fine = lv > level
    code = cut.elem_code
    anc = code[fine] >> (3 * (lv[fine] - level))
    anc_u, inv = torch.unique(anc, return_inverse=True)
    codes = torch.cat([code[~fine], anc_u])
    levels = torch.cat([lv[~fine], torch.full_like(anc_u, level)])
    if cut.keep_elem is not None:
        kf = cut.keep_elem[fine].to(torch.int8)
        ka = torch.zeros(anc_u.shape, dtype=torch.int8, device=code.device)
        ka.scatter_reduce_(0, inv, kf, reduce="amax")
        keep_all = torch.cat([cut.keep_elem[~fine], ka.bool()])
    new = leaves_to_mesh(codes, levels, D, cut.frame)
    # leaves_to_mesh sorts by anchor key; recover the permutation for keep_elem
    if cut.keep_elem is not None:
        src_key = node_key(morton_decode(codes) * (torch.ones_like(levels) << (D - levels)).unsqueeze(1), D)
        new_key = node_key(new.elem_anchor, D)
        new.keep_elem = keep_all[SortedKeySet(src_key).find(new_key)]
    if cut.node_sdf is not None:
        idx = cut.node_keyset.find(new.node_keys)
        vals = cut.node_sdf[idx.clamp(min=0)]
        if bool((idx < 0).any()):
            vals = vals.clone()
            vals[idx < 0] = float("nan")
        new.node_sdf = vals
    new.frame_source = cut.frame_source
    return new


def locate(cut: OctreeCut, points: torch.Tensor, coords: str = "frame"):
    """Leaf containing each point, by one Morton ``searchsorted``.

    Args:
        points: ``[P, 3]`` positions in the cut's frame (``coords="frame"``)
            or continuous finest-lattice coordinates (``coords="lattice"``).

    Returns:
        ``(elem_idx [P] int64, ref_coords [P, 3] float64)``.  ``elem_idx`` is
        -1 for points outside the cube or in a hole of the cut.  ``ref_coords``
        are the local coordinates in ``[0, 1]^3`` (VTK corner 0 at the origin).
        Points on a shared face go to the cell on their upper side, except at
        the cube's upper boundary.
    """
    if coords == "frame":
        u = cut.frame.to_lattice(points)
    elif coords == "lattice":
        u = points.to(torch.float64)
    else:
        raise ValueError(f"unknown coords {coords!r}")
    D = cut.depth
    N = 1 << D
    if cut.n_elems == 0:
        return torch.full(u.shape[:1], -1, dtype=torch.long, device=u.device), torch.zeros_like(u)
    inside = ((u >= 0) & (u <= N)).all(dim=1)
    cell = torch.floor(u).clamp(0, N - 1).long()
    q = morton_encode(cell, D)
    zs = cut.elem_zstart
    zs_sorted = zs[cut.zorder]
    pos = torch.searchsorted(zs_sorted, q, right=True) - 1
    cand = cut.zorder[pos.clamp(min=0)]
    lv = cut.elem_level.long()[cand]
    span = torch.ones_like(q) << (3 * (D - lv))
    hit = inside & (pos >= 0) & (q < zs[cand] + span)
    idx = torch.where(hit, cand, torch.full_like(cand, -1))
    scale = (torch.ones_like(lv) << (D - lv)).to(torch.float64).unsqueeze(1)
    anchor = (morton_decode(cut.elem_code[cand]) << (D - lv).unsqueeze(1)).to(torch.float64)
    ref = (u - anchor) / scale
    return idx, ref


# ---------------------------------------------------------------------------
# Invariants
# ---------------------------------------------------------------------------


def check_cut_invariants(cut: OctreeCut, require_coverage: bool = True) -> CutInvariantReport:
    """Vertex balance, coverage of the cube, and no master is a slave.

    Vertex balance: for every leaf and each of its 26 directions, the leaf
    covering the adjacent finest cell (corner, edge or face neighbour) must be
    at most one level coarser.  Probing only coarser neighbours is enough,
    because a too-fine neighbour sees this leaf as too coarse.  Holes of a
    compacted cut are skipped.  ``max_level_jump`` is the largest jump found
    among the leaves that could violate (those two or more levels finer than
    the coarsest leaf), 0 if there are none.  Coverage: the leaves' Morton ranges tile
    ``[0, 8^D)`` without gaps or overlaps (set ``require_coverage=False`` for
    trimmed or clipped cuts, where only overlap is checked).
    """
    rep = check_hanging_tables(cut.edge_hanging, cut.face_hanging)
    D = cut.depth
    M = cut.n_elems
    if M == 0:
        rep.balance_violations, rep.max_level_jump, rep.coverage_ok = 0, 0, not require_coverage
        return rep
    lv = cut.elem_level.long()
    zs = cut.elem_zstart[cut.zorder]
    span = torch.ones_like(zs) << (3 * (D - lv[cut.zorder]))
    ends = zs + span
    overlap_free = bool((zs[1:] >= ends[:-1]).all()) if M > 1 else True
    if require_coverage:
        gapless = bool((zs[1:] == ends[:-1]).all()) if M > 1 else True
        cover = overlap_free and gapless and int(zs[0]) == 0 and int(ends[-1]) == (1 << (3 * D))
    else:
        cover = overlap_free
    rep.coverage_ok = cover

    # vertex balance: only leaves at least 2 levels finer than the coarsest
    # leaf can see a too-coarse neighbour
    N = 1 << D
    cand = torch.nonzero(lv >= int(lv.min()) + 2).squeeze(1)
    viol = 0
    worst = 0
    if cand.numel():
        a = cut.elem_anchor[cand]
        s = cut.elem_scale[cand].unsqueeze(1)
        lc = lv[cand]
        zorder = cut.zorder
        zs_all = cut.elem_zstart
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == dy == dz == 0:
                        continue
                    d = torch.tensor([dx, dy, dz], device=a.device)
                    p = torch.where(d < 0, a - 1, torch.where(d > 0, a + s, a))
                    ok = ((p >= 0) & (p < N)).all(dim=1)
                    if not bool(ok.any()):
                        continue
                    q = morton_encode(p[ok], D)
                    pos = torch.searchsorted(zs, q, right=True) - 1
                    nb = zorder[pos.clamp(min=0)]
                    nl = lv[nb]
                    found = (pos >= 0) & (q < zs_all[nb] + (torch.ones_like(q) << (3 * (D - nl))))
                    jump = (lc[ok] - nl)[found]
                    if jump.numel():
                        viol += int((jump > 1).sum())
                        worst = max(worst, int(jump.max()))
    rep.balance_violations = viol
    rep.max_level_jump = worst
    return rep


# ===========================================================================
# Stage C1c: region requests, the cut builder, deltas and compaction
# ===========================================================================
#
# A cut is described by its split sets: for every level l the sorted Morton
# codes of the cells that are split.  The root is present; the children of a
# split cell are present; a present cell that is not split is a leaf.
# ``build_cut`` computes the split sets top-down from the request, makes them
# 26-neighbour (vertex) 2:1 balanced in one bottom-up pass, grows the
# hierarchy where the cut is finer than the extractor's envelope, and meshes
# the leaves with ``leaves_to_mesh``.

# hierarchy class bits (same values as octree_hierarchy; that module is
# imported lazily by the functions that need a hierarchy)
_IN, _OUT, _BAND, _CROSS, _SUBSIGN = 1, 2, 4, 8, 16

_ON = ("any", "band", "cross", "inside", "outside")

# mesh-dictionary entries that hold keyed arrays (``to_octree_dict(include_keys=True)``)
KEYED_ENTRIES = ("node_keys", "elem_level", "elem_code", "octree_cut")


# ---------------------------------------------------------------------------
# Regions (positions in the cut's frame, the frame of the mesh nodes)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Box:
    """Axis-aligned box ``[lo, hi]`` in frame coordinates (closed)."""

    lo: Sequence[float]
    hi: Sequence[float]


@dataclass(frozen=True)
class Sphere:
    """Closed ball in frame coordinates."""

    center: Sequence[float]
    radius: float


@dataclass(frozen=True, eq=False)
class CellMask:
    """Explicit cells: Morton ``codes`` at ``level``.  A cell meets the mask
    if it overlaps one of the cells (shares volume)."""

    codes: torch.Tensor
    level: int


@dataclass(frozen=True, eq=False)
class PointSet:
    """Points ``[P, 3]`` in frame coordinates; a cell meets the set if it
    contains a point (closed cells, so a point on a face meets both sides),
    or, with ``dilate``, if a point lies within ``dilate`` of it."""

    points: torch.Tensor


@dataclass(frozen=True, eq=False)
class SurfacePatch:
    """A piece of surface: ``vertices [P, 3]`` (frame coordinates) and
    optional triangles ``faces [F, 3]``.  Triangles are sampled finer than
    half the request's cell size, and the samples are dilated by the sample
    spacing, so every cell a triangle crosses is met.  Resolve a selector on
    the legacy cut first and pass its surface here (plan C1c, risks)."""

    vertices: torch.Tensor
    faces: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class LevelRequest:
    """Ask for a leaf level in a region.

    ``mode="min"``: every leaf that meets the region (and passes ``on``) is
    at level ``level`` or finer.  ``mode="max"``: every leaf that meets it is
    at level ``level`` or coarser.  ``on`` restricts the request to cells of
    one class (classes of ``build_cut``): ``"any"``, ``"band"`` (cells whose
    legacy subtree holds a band or crossing leaf), ``"cross"`` (the surface
    passes through the cell: CROSS or SUBSIGN), ``"inside"`` / ``"outside"``
    (all corners inside / outside and not band).  ``dilate`` grows the region
    by a distance in frame units (Euclidean).  When requests conflict, a
    ``"min"`` wins over a ``"max"``.
    """

    region: object
    level: int
    mode: str = "min"
    on: str = "any"
    dilate: float = 0.0

    def __post_init__(self):
        if self.mode not in ("min", "max"):
            raise ValueError(f"LevelRequest.mode must be 'min' or 'max', got {self.mode!r}")
        if self.on not in _ON:
            raise ValueError(f"LevelRequest.on must be one of {_ON}, got {self.on!r}")
        if int(self.level) < 0:
            raise ValueError("LevelRequest.level must be >= 0")
        if self.mode == "min" and int(self.level) < 1:
            raise ValueError("a 'min' request needs level >= 1")
        if float(self.dilate) < 0:
            raise ValueError("LevelRequest.dilate must be >= 0")
        if not isinstance(self.region, (Box, Sphere, CellMask, PointSet, SurfacePatch)):
            raise TypeError(f"unsupported region type {type(self.region).__name__}")
        if isinstance(self.region, CellMask) and float(self.dilate) > 0:
            raise ValueError("a CellMask region cannot be dilated")

    @property
    def test_level(self) -> int:
        """The level at which the region is tested: ``level - 1`` for
        ``"min"`` (those cells must split), ``level`` for ``"max"`` (those
        cells must not split)."""
        return int(self.level) - 1 if self.mode == "min" else int(self.level)


@dataclass(frozen=True)
class TrimSpec:
    """Exterior trimming applied to the cut (``trim_cut``): an element is
    kept if its largest corner phi ``= (1 - tanh(s / epsilon)) / 2`` is at
    least ``phi_threshold`` (``nitsche_rules.trim_keep_mask``, Gauss path)."""

    epsilon: float
    phi_threshold: float = 1e-3


@dataclass
class CutSpec:
    """What ``build_cut`` builds.

    Attributes:
        requests: ``LevelRequest`` list.
        default_inside, default_outside, default_band: target leaf level of
            cells of that class (``build_cut``'s classes), or ``None`` to keep
            the legacy (extractor) refinement for that class.  An integer
            makes the class's cells split exactly while their level is below
            it (coarser or finer than the legacy cut).
        eta_tol: also split hierarchy cells whose detail indicator ``eta``
            exceeds it (``None``: off).
        keep_topology: always split cells flagged SUBSIGN (their corners
            agree in sign but a descendant crosses), so thin walls and small
            holes cannot vanish.
        clip_bbox: optional ``(lo, hi)``; elements whose centroid lies
            outside are dropped (``clip_cut``).
        trim: optional ``TrimSpec`` applied last (``trim_cut``).
        epsilon: phase-field width for the BAND class.  Needed when the spec
            can coarsen (a ``"max"`` request, or ``default_inside`` /
            ``default_outside`` set); otherwise the hierarchy's own
            ``epsilon`` is used.

    A spec that would make any band or crossing leaf coarser than in the
    legacy cut is rejected with ``ValueError``.

    ``CutSpec()`` and ``CutSpec.legacy()`` are the legacy request: the cut is
    today's mesh, bit for bit.
    """

    requests: List[LevelRequest] = field(default_factory=list)
    default_inside: Optional[int] = None
    default_outside: Optional[int] = None
    default_band: Optional[int] = None
    eta_tol: Optional[float] = None
    keep_topology: bool = True
    clip_bbox: Optional[tuple] = None
    trim: Optional[TrimSpec] = None
    epsilon: Optional[float] = None

    @classmethod
    def legacy(cls) -> "CutSpec":
        return cls()

    def is_legacy_leaves(self) -> bool:
        """True if the spec selects exactly the hierarchy's leaves."""
        return (
            not self.requests
            and self.default_inside is None
            and self.default_outside is None
            and self.default_band is None
            and self.eta_tol is None
        )

    def can_coarsen(self) -> bool:
        return (
            self.default_inside is not None
            or self.default_outside is not None
            or self.default_band is not None
            or any(r.mode == "max" for r in self.requests)
        )

    def apply_to(
        self,
        octree: dict,
        *,
        base_level: Optional[int] = None,
        position_mode: Optional[str] = None,
        sdf_key: Optional[str] = None,
        sdf_dtype: Optional[torch.dtype] = None,
        frame=None,
    ) -> dict:
        """Mesh a producer's dictionary as a cut of its hierarchy.

        ``octree`` must hold ``grid_sdf``, ``existing_anchors`` and ``frame``
        (or pass ``frame``).  Builds ``HierarchicalOctree.from_legacy`` and
        ``build_cut(hier, self)`` and returns the producer's dictionary with
        the mesh entries replaced by the cut's (``to_octree_dict`` with keyed
        arrays; node positions ``position_mode``, SDF under ``sdf_key`` cast
        to ``sdf_dtype``, each defaulting to what ``octree`` holds).  The other entries (``grid_sdf``, ``existing_anchors``,
        ``frame``, ...) are kept: shape optimization reads them.

        Producers call it when they get an ``octree_cut_request``; it is a
        method, so producers that hold the class need no other import.
        """
        from .octree_hierarchy import HierarchicalOctree

        fr = frame if frame is not None else octree.get("frame")
        if fr is None:
            raise ValueError("apply_to needs the dictionary's lattice frame")
        hier = HierarchicalOctree.from_legacy(
            octree["grid_sdf"], octree["existing_anchors"], fr, base_level=base_level,
            epsilon=self.epsilon,
        )
        cut = build_cut(hier, self)
        if sdf_key is None:
            sdf_key = "node_sdf" if ("node_sdf" in octree and "sdf" not in octree) else "sdf"
        if position_mode is None:
            nodes = octree.get("nodes")
            position_mode = "f64" if (nodes is not None and nodes.dtype == torch.float64) else "f32"
        out = {
            k: v
            for k, v in octree.items()
            if k not in ("nodes", "elements", "sdf", "node_sdf", "edge_hanging", "face_hanging") + KEYED_ENTRIES
        }
        d = cut.to_octree_dict(position_mode=position_mode, sdf_key=sdf_key, include_keys=True)
        if sdf_dtype is None and octree.get(sdf_key) is not None:
            sdf_dtype = octree[sdf_key].dtype
        if sdf_dtype is not None and d.get(sdf_key) is not None:
            d[sdf_key] = d[sdf_key].to(sdf_dtype)
        out.update(d)
        out["frame"] = octree["frame"] if octree.get("frame") is not None else LatticeFrame.from_dict(fr).to_dict()
        return out


# ---------------------------------------------------------------------------
# Region tests
# ---------------------------------------------------------------------------


def _prefix_hit(sorted_codes: torch.Tensor, q: torch.Tensor, k: int) -> torch.Tensor:
    """Whether some code in ``sorted_codes`` (level l+k) descends from ``q``
    (level l)."""
    n = sorted_codes.numel()
    if n == 0:
        return torch.zeros(q.shape, dtype=torch.bool, device=q.device)
    pos = torch.searchsorted(sorted_codes, q << (3 * k)).clamp(max=n - 1)
    return (sorted_codes[pos] >> (3 * k)) == q


class _RegionTest:
    """A request's region, prepared for one cut build: ``meets(codes, l)``
    for cells at levels ``l <= test_level``."""

    def __init__(self, req: LevelRequest, frame: LatticeFrame, depth: int, device):
        self.req = req
        self.frame = frame
        self.depth = depth
        self.level = req.test_level
        self.device = device
        self.sp = torch.tensor(frame.spacing, dtype=torch.float64, device=device)
        self.dilate = float(req.dilate)
        reg = req.region
        self.kind = None
        self.codes = None
        if isinstance(reg, Box):
            lo = frame.to_lattice(torch.as_tensor(reg.lo, dtype=torch.float64, device=device).reshape(1, 3))[0]
            hi = frame.to_lattice(torch.as_tensor(reg.hi, dtype=torch.float64, device=device).reshape(1, 3))[0]
            self.kind, self.lo, self.hi, self.radius = "box", torch.minimum(lo, hi), torch.maximum(lo, hi), 0.0
        elif isinstance(reg, Sphere):
            c = frame.to_lattice(torch.as_tensor(reg.center, dtype=torch.float64, device=device).reshape(1, 3))[0]
            self.kind, self.lo, self.hi, self.radius = "box", c, c, float(reg.radius)
        elif isinstance(reg, CellMask):
            self.kind = "mask"
            self.mask_level = int(reg.level)
            self.codes = torch.unique(torch.as_tensor(reg.codes, device=device).long())
        else:
            pts, extra = self._points(reg)
            self.kind = "set"
            self.codes = self._point_cells(pts, self.dilate + extra)

    def _points(self, reg):
        if isinstance(reg, PointSet):
            return torch.as_tensor(reg.points, dtype=torch.float64, device=self.device).reshape(-1, 3), 0.0
        v = torch.as_tensor(reg.vertices, dtype=torch.float64, device=self.device).reshape(-1, 3)
        if reg.faces is None or len(reg.faces) == 0:
            return v, 0.0
        f = torch.as_tensor(reg.faces, device=self.device).long().reshape(-1, 3)
        tri = v[f]  # [F, 3, 3]
        s_lat = float(1 << (self.depth - max(self.level, 0)))
        e = torch.stack([tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 1], tri[:, 0] - tri[:, 2]], 1)
        e_lat = (e / self.sp).norm(dim=-1).max()
        n = int(min(max(math.ceil(float(e_lat) / (0.5 * s_lat)), 1), 64))
        ab = [(a, b) for a in range(n + 1) for b in range(n + 1 - a)]
        w = torch.tensor([(a / n, b / n, 1.0 - (a + b) / n) for a, b in ab], dtype=torch.float64, device=self.device)
        pts = torch.einsum("wk,fkd->fwd", w, tri).reshape(-1, 3)
        spacing = float((e.norm(dim=-1).max())) / n
        return torch.cat([v, pts]), spacing

    def _point_cells(self, pts, dilate):
        """Sorted level-``self.level`` codes of cells within ``dilate`` of a point."""
        L = max(self.level, 0)
        s = float(1 << (self.depth - L))
        n = 1 << L
        if pts.numel() == 0:
            return torch.empty(0, dtype=torch.long, device=self.device)
        u = self.frame.to_lattice(pts)
        r = dilate / self.sp
        a = (torch.ceil((u - r) / s) - 1).clamp(0, n - 1).long()
        b = torch.floor((u + r) / s).clamp(0, n - 1).long()
        k = int((b - a + 1).max())
        off = torch.stack(
            torch.meshgrid(*(torch.arange(k, device=self.device),) * 3, indexing="ij"), -1
        ).reshape(-1, 3)
        out = []
        chunk = max(1, (1 << 22) // off.shape[0])
        for i in range(0, pts.shape[0], chunk):
            c = a[i : i + chunk].unsqueeze(1) + off.unsqueeze(0)  # [p, k^3, 3]
            ok = (c <= b[i : i + chunk].unsqueeze(1)).all(-1)
            lo = c.to(torch.float64) * s
            gap = torch.clamp(torch.maximum(lo - u[i : i + chunk].unsqueeze(1), u[i : i + chunk].unsqueeze(1) - (lo + s)), min=0)
            ok &= (gap * self.sp).norm(dim=-1) <= dilate * (1 + 1e-12) + 1e-300
            out.append(morton_encode(c[ok], L))
        return torch.unique(torch.cat(out))

    def meets(self, codes: torch.Tensor, l: int) -> torch.Tensor:
        if self.kind == "box":
            s = float(1 << (self.depth - l))
            lo = morton_decode(codes).to(torch.float64) * s
            gap = torch.clamp(torch.maximum(self.lo - (lo + s), lo - self.hi), min=0)
            d = (gap * self.sp).norm(dim=-1)
            return d <= (self.radius + self.dilate) * (1 + 1e-12)
        if self.kind == "mask":
            ml = self.mask_level
            if l <= ml:
                return _prefix_hit(self.codes, codes, ml - l)
            anc = codes >> (3 * (l - ml))
            return SortedKeySet(self.codes, assume_sorted=True).isin(anc)
        return _prefix_hit(self.codes, codes, self.level - l)


# ---------------------------------------------------------------------------
# Hierarchy view used by the builder
# ---------------------------------------------------------------------------


def _protected(hier) -> Dict[int, torch.Tensor]:
    """Per level, aligned with ``hier.level(l)``: the cell is BAND, CROSS or
    SUBSIGN, or its hierarchy subtree holds a leaf that is.  Coarsening such
    a cell would make a band leaf coarser than in the legacy cut."""
    key = (id(hier.levels), hier.epsilon, tuple(int(lev.n) for lev in hier.levels.values()))
    cached = getattr(hier, "_c1c_protected", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    D, B = hier.depth, hier.base_level
    bits = _BAND | _CROSS | _SUBSIGN
    prot: Dict[int, torch.Tensor] = {}
    below = None
    for l in range(D, -1, -1):
        lev = hier.level(l)
        p = (lev.cls & bits) > 0
        if below is not None and below.numel():
            split = lev.child0 >= 0
            if l >= B:
                p[split] |= below.view(-1, 8).any(dim=1)
            else:
                p |= below.view(-1, 8).any(dim=1)
        prot[l] = p
        below = p
    hier._c1c_protected = (key, prot)
    return prot


def _cell_info(hier, prot, codes, l, inherited_cls):
    """``(exists, hier_split, cls, protected, eta)`` of present cells."""
    lev = hier.level(l) if l <= hier.base_level else hier.levels.get(l)
    n = codes.numel()
    dev = codes.device
    if lev is None or lev.n == 0:
        return (
            torch.zeros(n, dtype=torch.bool, device=dev),
            torch.zeros(n, dtype=torch.bool, device=dev),
            inherited_cls,
            torch.zeros(n, dtype=torch.bool, device=dev),
            torch.full((n,), float("nan"), dtype=torch.float32, device=dev),
        )
    if l <= hier.base_level:
        idx = codes
        exists = torch.ones(n, dtype=torch.bool, device=dev)
    else:
        idx = hier.find_cells(codes, l)
        exists = idx >= 0
        idx = idx.clamp(min=0)
    hsplit = (lev.child0[idx] >= 0) & exists
    cls = torch.where(exists, lev.cls[idx], inherited_cls)
    p = prot[l][idx] & exists
    eta = torch.where(exists, lev.eta[idx], torch.full_like(lev.eta[idx], float("nan")))
    return exists, hsplit, cls, p, eta


def _children(codes: torch.Tensor) -> torch.Tensor:
    return ((codes.unsqueeze(1) << 3) | torch.arange(8, device=codes.device).unsqueeze(0)).reshape(-1)


def _on_mask(on, cls, prot):
    if on == "any":
        return torch.ones_like(prot)
    if on == "band":
        return prot
    if on == "cross":
        return (cls & (_CROSS | _SUBSIGN)) > 0
    if on == "inside":
        return ((cls & _IN) > 0) & ~prot
    return ((cls & _OUT) > 0) & ~prot


# ---------------------------------------------------------------------------
# The builder
# ---------------------------------------------------------------------------


def _split_sets(hier, spec: CutSpec) -> Dict[int, torch.Tensor]:
    """Top-down split sets of ``spec`` (before balancing)."""
    D = hier.depth
    dev = hier.device
    for r in spec.requests:
        if int(r.level) > D:
            raise ValueError(f"request level {r.level} is finer than the depth {D}")
    for name in ("default_inside", "default_outside", "default_band"):
        v = getattr(spec, name)
        if v is not None and not 0 <= int(v) <= D:
            raise ValueError(f"{name}={v} outside [0, {D}]")
    prot = _protected(hier)
    tests = [_RegionTest(r, hier.frame, D, dev) for r in spec.requests]
    mins = [(t, r) for t, r in zip(tests, spec.requests) if r.mode == "min"]
    maxs = [(t, r) for t, r in zip(tests, spec.requests) if r.mode == "max"]
    S: Dict[int, torch.Tensor] = {}
    P = torch.zeros(1, dtype=torch.long, device=dev)
    inh = torch.zeros(1, dtype=torch.uint8, device=dev)
    coarsen = spec.can_coarsen()
    bad = []  # per level, band cells the spec would leave unsplit (checked once)
    for l in range(D):
        if P.numel() == 0:
            break
        exists, legacy, cls, p, eta = _cell_info(hier, prot, P, l, inh)
        want = legacy.clone()
        band_c = p
        in_c = ((cls & _IN) > 0) & ~p
        out_c = ~band_c & ~in_c
        for cmask, d in ((band_c, spec.default_band), (in_c, spec.default_inside), (out_c, spec.default_outside)):
            if d is not None:
                want = torch.where(cmask, torch.full_like(want, l < int(d)), want)
        for t, r in maxs:
            if int(r.level) == l:
                want &= ~(t.meets(P, l) & _on_mask(r.on, cls, p))
        force = torch.zeros_like(want)
        for t, r in mins:
            if int(r.level) > l:
                force |= t.meets(P, l) & _on_mask(r.on, cls, p)
        if spec.eta_tol is not None:
            force |= exists & (eta > float(spec.eta_tol))
        if spec.keep_topology:
            force |= (cls & _SUBSIGN) > 0
        want |= force
        if coarsen:
            bad.append((p & legacy & ~want).sum())
        Sl = P[want]
        S[l] = Sl
        P = _children(Sl)
        inh = (cls[want] & (_IN | _OUT)).repeat_interleave(8)
    if bad:
        nbad = torch.stack(bad).tolist()
        if any(nbad):
            lv = [l for l, n in enumerate(nbad) if n]
            raise ValueError(
                f"the cut request would coarsen {sum(nbad)} band or crossing cells (levels {lv}).  "
                "Restrict coarsening requests with "
                "on='inside' or on='outside', or keep default_band=None."
            )
    return S


_MZ = 0x1249249249249249  # Morton bits of the z coordinate (bit 0 of each triple)


def _balance(S: Dict[int, torch.Tensor], depth: int, device) -> Dict[int, torch.Tensor]:
    """One bottom-up 26-neighbour 2:1 balance pass on split sets.

    A cut is vertex-balanced iff, for every split cell, its 26 neighbours at
    the same level are present, i.e. their parents are split.  Per axis the
    neighbours ``c - 1, c, c + 1`` of a cell have only two distinct parents,
    ``c >> 1`` and ``(c >> 1) + (1 if c is odd else -1)``, so each split cell
    asks for at most 8 parents (one of them its own, which keeps the sets
    closed).  Processing levels from fine to coarse adds them before their
    own level is processed, so one pass suffices.  The parents are formed in
    Morton space (dilated-integer increments), and only parents that are not
    split yet are merged, so a balanced input costs one sorted search per
    level.
    """
    out = dict(S)
    for l in range(depth - 1, 0, -1):
        Sl = out.get(l)
        if Sl is None or Sl.numel() == 0:
            continue
        m = l - 1
        full = (1 << (3 * m)) - 1
        p = Sl >> 3
        xs, ok = [], []
        for shift in (2, 1, 0):  # x, y, z
            M = (_MZ << shift) & full
            unit = 1 << shift
            pa = p & M
            odd = (Sl & unit) != 0
            inc = ((p | ~M) + unit) & M
            dec = (pa - unit) & M
            xs.append(torch.stack([pa, torch.where(odd, inc, dec)], 1))
            ok.append(torch.where(odd, pa != M, pa != 0))
        cand = xs[0][:, :, None, None] | xs[1][:, None, :, None] | xs[2][:, None, None, :]
        t = torch.ones_like(ok[0])
        valid = (
            torch.stack([t, ok[0]], 1)[:, :, None, None]
            & torch.stack([t, ok[1]], 1)[:, None, :, None]
            & torch.stack([t, ok[2]], 1)[:, None, None, :]
        )
        q = cand[valid]
        prev = out.get(m)
        if prev is None or prev.numel() == 0:
            out[m] = torch.unique(q)
            continue
        miss = q[~_isin_sorted(prev, q)]
        if miss.numel():
            out[m] = torch.unique(torch.cat([prev, miss]))
    return out


def _isin_sorted(sorted_keys: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    n = sorted_keys.numel()
    if n == 0:
        return torch.zeros(q.shape, dtype=torch.bool, device=q.device)
    pos = torch.searchsorted(sorted_keys, q).clamp(max=n - 1)
    return sorted_keys[pos] == q


def _grow(hier, S, policy, epsilon):
    """Split hierarchy cells that the cut splits but the extractor did not."""
    from .octree_hierarchy import MissingCellsError

    D, B = hier.depth, hier.base_level
    grown = 0
    for l in range(B, D):
        Sl = S.get(l)
        if Sl is None or Sl.numel() == 0:
            continue
        lev = hier.level(l) if l <= B else hier.levels.get(l)
        if lev is None or lev.n == 0:
            need = Sl
        else:
            idx = hier.find_cells(Sl, l)
            ok = idx >= 0
            ok[ok.clone()] = lev.child0[idx[ok]] >= 0
            need = Sl[~ok]
        if need.numel() == 0:
            continue
        if policy == "interp_far" and epsilon is None:
            raise ValueError(
                f"the cut splits {need.numel()} level-{l} cells beyond the extractor's envelope; "
                "growing them needs the phase-field epsilon (CutSpec.epsilon)"
            )
        if policy == "forbid":
            raise MissingCellsError(
                f"the cut splits {need.numel()} level-{l} cells beyond the extractor's envelope "
                "(grow='forbid')"
            )
        hier._split(need, l, policy, epsilon, None, None)
        grown += 8 * int(need.numel())
    return grown


def _leaves(S, depth, device):
    codes, levels = [], []
    P = torch.zeros(1, dtype=torch.long, device=device)
    for l in range(depth + 1):
        if P.numel() == 0:
            break
        Sl = S.get(l)
        if l == depth or Sl is None or Sl.numel() == 0:
            leaf = P
            P = torch.empty(0, dtype=torch.long, device=device)
        else:
            leaf = P[~_isin_sorted(Sl, P)]
            P = _children(Sl)
        codes.append(leaf)
        levels.append(torch.full_like(leaf, l))
    return torch.cat(codes), torch.cat(levels)


def build_cut(hier, spec: Optional[CutSpec] = None, *, grow: str = "interp_far") -> OctreeCut:
    """Build a cut of a ``HierarchicalOctree`` (stage C1c).

    Steps:
      1. Split sets from the top down.  A present cell is split if its class
         default asks for a finer level (``None``: if the extractor split
         it), unless a ``"max"`` request caps it; it is split anyway if a
         ``"min"`` request asks for a finer level, if ``eta > eta_tol``, or
         (``keep_topology``) if it is SUBSIGN.  Classes: *band* (the cell is
         BAND, CROSS or SUBSIGN, or its hierarchy subtree holds a leaf that
         is), *inside* (all corners inside, not band), *outside* (the rest).
         Cells below the extractor's envelope inherit their parent's IN/OUT
         class.
      2. Raise ``ValueError`` if a band
         cell that the extractor split would stay unsplit.
      3. One bottom-up 26-neighbour 2:1 balance pass, so no master node is a
         slave (``_balance``).
      4. Grow the hierarchy where the cut is finer than the envelope:
         ``grow="interp_far"`` (default; interior cells far from the band,
         ``ensure_level``'s policy, raises ``MissingCellsError`` elsewhere)
         or ``"forbid"``.  This mutates ``hier``.
      5. Mesh the leaves with ``leaves_to_mesh`` (SDF by key from the
         hierarchy, in its storage dtype), then ``clip_bbox`` and ``trim``.

    With the legacy spec the leaves are the hierarchy's leaves, and the cut
    equals ``sdf2octree`` on the extractor's arrays bit for bit.  A
    ``spec.epsilon`` that differs from ``hier.epsilon`` reclassifies the
    hierarchy in place.
    """
    spec = CutSpec.legacy() if spec is None else spec
    if grow not in ("interp_far", "forbid"):
        raise ValueError(f"grow must be 'interp_far' or 'forbid', got {grow!r}")
    D = hier.depth
    dev = hier.device
    eps = spec.epsilon if spec.epsilon is not None else hier.epsilon
    if spec.epsilon is not None and spec.epsilon != hier.epsilon:
        hier.classify(spec.epsilon)
    if spec.is_legacy_leaves():
        codes, levels = hier.leaves()
    else:
        if spec.can_coarsen() and eps is None:
            raise ValueError(
                "a cut request that can coarsen needs the phase-field epsilon (CutSpec.epsilon "
                "or the hierarchy's) to protect the band"
            )
        S = _balance(_split_sets(hier, spec), D, dev)
        _grow(hier, S, grow, eps)
        codes, levels = _leaves(S, D, dev)

    def sdf_lookup(ijk):
        return hier.sdf_at_keys(node_key(ijk, D))

    cut = leaves_to_mesh(codes, levels, D, hier.frame, sdf_lookup)
    if cut.node_sdf is not None and cut.node_sdf.is_floating_point() and bool(torch.isnan(cut.node_sdf).any()):
        raise RuntimeError("a cut node has no SDF value in the hierarchy")
    if spec.clip_bbox is not None:
        cut = clip_cut(cut, spec.clip_bbox[0], spec.clip_bbox[1])
    if spec.trim is not None:
        cut = trim_cut(cut, _trim_mask(cut, spec.trim))
    return cut


def _trim_mask(cut: OctreeCut, t: TrimSpec) -> torch.Tensor:
    from .nitsche_rules import trim_keep_mask

    sdf = cut.node_sdf.to(torch.float32)
    phi = (0.5 * (1.0 - torch.tanh(sdf / float(t.epsilon)))).clamp(0.0, 1.0)
    return trim_keep_mask(phi[cut.elements], sdf[cut.elements], float(t.phi_threshold))


# ---------------------------------------------------------------------------
# Deltas between cuts (for C6c)
# ---------------------------------------------------------------------------


@dataclass
class CutDelta:
    """Key-level difference between an old and a new cut of the same lattice.

    Attributes:
        added: int64 indices (new cut) of leaves not in the old cut.
        removed: int64 indices (old cut) of leaves not in the new cut.
        elem_old2new, elem_new2old: leaf index maps (-1 where absent).
        node_old2new, node_new2old: node index maps (-1 where absent).
        dirty_leaves: new-cut indices of the added leaves and of every leaf
            that shares a node with one.  In a 2:1 balanced cut two leaves
            touch iff they share a node, so these are the added leaves and
            their 26 neighbours.
        dirty_nodes: new-cut indices of the nodes of the dirty leaves.
    """

    added: torch.Tensor
    removed: torch.Tensor
    elem_old2new: torch.Tensor
    elem_new2old: torch.Tensor
    node_old2new: torch.Tensor
    node_new2old: torch.Tensor
    dirty_leaves: torch.Tensor
    dirty_nodes: torch.Tensor

    @property
    def unchanged(self) -> bool:
        return self.added.numel() == 0 and self.removed.numel() == 0

    def churn(self) -> float:
        """Fraction of new leaves not in the old cut."""
        return float(self.added.numel()) / max(int(self.elem_new2old.numel()), 1)


def cut_delta(old: OctreeCut, new: OctreeCut) -> CutDelta:
    """``CutDelta`` from the leaf location codes and node keys (sorted
    searches only; no mesh is rebuilt)."""
    if old.depth != new.depth:
        raise ValueError("cuts of different depths")
    ko, kn = SortedKeySet(old.leaf_keys), SortedKeySet(new.leaf_keys)
    e_o2n = kn.find(old.leaf_keys)
    e_n2o = ko.find(new.leaf_keys)
    no, nn = old.node_keyset, new.node_keyset
    n_o2n = nn.find(old.node_keys)
    n_n2o = no.find(new.node_keys)
    added = torch.nonzero(e_n2o < 0).squeeze(1)
    removed = torch.nonzero(e_o2n < 0).squeeze(1)
    mark = torch.zeros(new.n_nodes, dtype=torch.bool, device=new.device)
    if added.numel():
        mark[new.elements[added].reshape(-1)] = True
    dirty = torch.nonzero(mark[new.elements].any(dim=1)).squeeze(1)
    dmark = torch.zeros_like(mark)
    if dirty.numel():
        dmark[new.elements[dirty].reshape(-1)] = True
    return CutDelta(
        added=added,
        removed=removed,
        elem_old2new=e_o2n,
        elem_new2old=e_n2o,
        node_old2new=n_o2n,
        node_new2old=n_n2o,
        dirty_leaves=dirty,
        dirty_nodes=torch.nonzero(dmark).squeeze(1),
    )


def update_cut(cut: OctreeCut, hier, spec: Optional[CutSpec] = None, **kw):
    """``(new_cut, delta)``: the cut of ``hier`` for ``spec`` and its key-level
    delta to ``cut``.  The new cut is built from scratch (``build_cut``), so it
    equals a fresh build by construction; making the build itself incremental
    is stage C6c's work."""
    new = build_cut(hier, spec, **kw)
    return new, cut_delta(cut, new)


# ---------------------------------------------------------------------------
# Compaction: trim and clip
# ---------------------------------------------------------------------------


def _compact(cut: OctreeCut, keep_elem: torch.Tensor):
    """Keep the elements ``keep_elem`` and the nodes they use.  The hanging
    rows are those of the compacted mesh, from the C1a lookup.  Returns
    ``(cut, node_new2old)``.
    """
    keep_elem = torch.as_tensor(keep_elem, device=cut.device).bool()
    kept = cut.elements[keep_elem]
    active = torch.zeros(cut.n_nodes, dtype=torch.bool, device=cut.device)
    active[kept.reshape(-1)] = True
    new2old = torch.nonzero(active).squeeze(1)
    new_id = torch.full((cut.n_nodes,), -1, dtype=torch.long, device=cut.device)
    new_id[new2old] = torch.arange(new2old.numel(), device=cut.device)
    elements = new_id[kept]
    node_keys = cut.node_keys[new2old]
    level = cut.elem_level[keep_elem]
    code = cut.elem_code[keep_elem]
    scale = torch.ones_like(code) << (cut.depth - level.long())
    eh, fh = hanging_rows(node_keys, elements, node_keys[elements[:, 0]], scale, cut.depth)
    zs = code << (3 * (cut.depth - level.long()))
    out = OctreeCut(
        depth=cut.depth,
        frame=cut.frame,
        node_keys=node_keys,
        elements=elements,
        elem_level=level,
        elem_code=code,
        zorder=torch.argsort(zs),
        edge_hanging=eh,
        face_hanging=fh,
        node_sdf=None if cut.node_sdf is None else cut.node_sdf[new2old],
        keep_elem=None if cut.keep_elem is None else cut.keep_elem[keep_elem],
        frame_source=cut.frame_source,
    )
    return out, new2old


def trim_cut(cut: OctreeCut, keep_mask: torch.Tensor) -> OctreeCut:
    """Keep the elements ``keep_mask`` and compact every node- and
    element-indexed array (nodes stay in ascending key order).  The hanging
    rows are those of the trimmed mesh, recomputed with the C1a lookup: a
    node stays a slave only while a kept coarser element makes it hang."""
    return _compact(cut, keep_mask)[0]


def trimmed_hanging_rows(octree: dict, keep_elem: torch.Tensor, device=None) -> Optional[Dict[str, torch.Tensor]]:
    """Hanging rows of a mesh dictionary after trimming, recomputed.

    The rows describe the mesh of the elements ``keep_elem``: a node is a
    slave iff it is an edge midpoint or face centre of a kept element (C1a
    lookup on the kept elements and the nodes they use).  They are a subset
    of the untrimmed rows; a row whose coarse element was trimmed disappears.
    Rows are returned in the *untrimmed* node numbering as int32, for the
    tables the dictionary holds non-empty.

    Keys and element sizes come from the dictionary's ``octree_cut``
    reference when it matches the mesh, else from its ``frame`` entry when
    the nodes fit it, else from ``OctreeCut.from_octree_dict``.
    Returns ``None`` when the dictionary has no hanging rows, or when it is
    not a lattice octree mesh (the caller then keeps the rows whose nodes
    survive).
    """
    tables = [k for k in ("edge_hanging", "face_hanging") if octree.get(k) is not None and len(octree[k]) > 0]
    if not tables:
        return None
    nodes = torch.as_tensor(octree["nodes"])
    device = nodes.device if device is None else torch.device(device)
    elements = torch.as_tensor(octree["elements"]).to(device).long()
    keys = scale_all = depth = None
    ref = octree.get("octree_cut")
    if isinstance(ref, CutRef) and ref.cut.n_nodes == nodes.shape[0] and ref.cut.n_elems == elements.shape[0]:
        c = ref.cut
        keys, depth = c.node_keys.to(device), c.depth
        scale_all = torch.ones_like(c.elem_code).to(device) << (depth - c.elem_level.to(device).long())
    elif octree.get("frame") is not None:
        # the producer's frame: keys from positions, sizes from the corner extent
        try:
            fr = LatticeFrame.from_dict(octree["frame"])
            ijk, _ = fr.ijk_from_positions(nodes.to(device))
            depth = fr.depth
            keys = node_key(ijk, depth)
            scale_all = ijk[elements[:, 6], 0] - ijk[elements[:, 0], 0]
            if keys.numel() > 1 and not bool((keys[1:] > keys[:-1]).all()):
                keys = None
        except (ValueError, KeyError, TypeError):
            keys = None
    if keys is None:
        try:
            c = OctreeCut.from_octree_dict(octree)
        except ValueError:
            return None
        keys, depth = c.node_keys.to(device), c.depth
        scale_all = torch.ones_like(c.elem_code).to(device) << (depth - c.elem_level.to(device).long())
    keep_elem = torch.as_tensor(keep_elem, device=device).bool()
    kept = elements[keep_elem]
    active = torch.zeros(keys.numel(), dtype=torch.bool, device=device)
    active[kept.reshape(-1)] = True
    old = torch.nonzero(active).squeeze(1)
    new_id = torch.full((keys.numel(),), -1, dtype=torch.long, device=device)
    new_id[old] = torch.arange(old.numel(), device=device)
    nk = keys[old]
    el = new_id[kept]
    eh, fh = hanging_rows(nk, el, nk[el[:, 0]], scale_all[keep_elem], depth)
    rows = {"edge_hanging": old[eh].to(torch.int32), "face_hanging": old[fh].to(torch.int32)}
    return {k: rows[k] for k in tables}


def clip_cut(cut: OctreeCut, bbox_lo, bbox_hi, tol: float = 1e-6) -> OctreeCut:
    """Drop elements whose centroid lies outside ``[bbox_lo, bbox_hi]``
    (frame coordinates, slack ``tol``), as ``clip_octree_to_bbox`` does, and
    compact.  The hanging rows are those of the clipped mesh, recomputed as
    ``trim_cut`` does."""
    x = cut.positions("f64")
    c = x[cut.elements].mean(dim=1)
    lo = torch.as_tensor(bbox_lo, device=x.device, dtype=x.dtype)
    hi = torch.as_tensor(bbox_hi, device=x.device, dtype=x.dtype)
    inside = ((c >= lo - tol) & (c <= hi + tol)).all(dim=-1)
    if bool(inside.all()):
        return cut
    return _compact(cut, inside)[0]


def compact_keyed_entries(out: dict, src: dict, keep_elem: torch.Tensor, node_new2old: torch.Tensor) -> dict:
    """Compact the keyed entries of a mesh dictionary after its elements
    were filtered by ``keep_elem`` and its nodes by ``node_new2old``.

    ``node_keys``, ``elem_level`` and ``elem_code`` are indexed; an
    ``octree_cut`` reference is rebuilt from the compacted dictionary (its
    elements and hanging rows), so it describes the same mesh.  Entries that
    ``src`` lacks are left alone.  Returns ``out``.
    """
    keep_elem = torch.as_tensor(keep_elem)
    node_new2old = torch.as_tensor(node_new2old).long()
    for k, idx in (("node_keys", node_new2old), ("elem_level", keep_elem), ("elem_code", keep_elem)):
        v = src.get(k)
        if v is not None:
            out[k] = v[idx.to(v.device)]
    ref = src.get("octree_cut")
    if isinstance(ref, CutRef):
        c = ref.cut
        dev = c.device
        ke = keep_elem.to(dev)
        n2o = node_new2old.to(dev)
        lvl = c.elem_level[ke]
        code = c.elem_code[ke]

        def rows(key, w):
            r = out.get(key)
            if r is None or len(r) == 0:
                return torch.empty((0, w), dtype=torch.long, device=dev)
            return torch.as_tensor(r).to(dev).long()

        out["octree_cut"] = CutRef(
            OctreeCut(
                depth=c.depth,
                frame=c.frame,
                node_keys=c.node_keys[n2o],
                elements=torch.as_tensor(out["elements"]).to(dev).long(),
                elem_level=lvl,
                elem_code=code,
                zorder=torch.argsort(code << (3 * (c.depth - lvl.long()))),
                edge_hanging=rows("edge_hanging", 3),
                face_hanging=rows("face_hanging", 5),
                node_sdf=None if c.node_sdf is None else c.node_sdf[n2o],
                keep_elem=None if c.keep_elem is None else c.keep_elem[ke],
                frame_source=c.frame_source,
            )
        )
    return out
