"""Leaf mesher for 2:1-balanced octrees on a cubic lattice (torch only).

This module turns a set of octree leaves into the hex mesh that
``sdf2octree`` returns: unique nodes, VTK-ordered elements, and the edge and
face hanging-node rows.  It needs no dense lookup table.  Nodes are numbered
by an integer *node key* packed from their finest-lattice coordinates, and
hanging nodes are found by ``torch.searchsorted`` over the sorted node keys.

Lattice and keys
----------------
A depth-``D`` octree lives on the finest lattice ``{0..N}^3`` with
``N = 2**D``.  A leaf at level ``m`` has its lowest corner (the *anchor*) at a
multiple of its size ``s = 2**(D - m)``.  The node key of a lattice point is

    key(i, j, k) = (i * (N + 1) + j) * (N + 1) + k,

so sorting by key is lexicographic ``(i, j, k)`` order, which is the order of
``torch.unique(coords, dim=0)``.  The key is linear in ``(i, j, k)``, so the key
of a corner, edge midpoint or face centre is the anchor key plus a fixed
multiple of ``s``.  Keys fit in int64 up to ``D = MAX_DEPTH``.

Dependencies: torch only.  ``triposg_wrapper/utils.py`` loads this file by
path (its relative imports are stripped when other modules ``exec`` it), and
``warp_wrapper/core/octree_cut.py`` imports it as a package module, so the
file must not use relative imports or import ``warp_wrapper``.
"""

import torch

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
    entry; ``warp_wrapper.core.octree_keys.LatticeFrame.from_dict`` reads it
    (``LatticeFrame.centered_cube(L, depth).to_dict()`` is the same dict).
    """
    L = float(domain_length)
    h = L / (2 ** _check_depth(depth))
    return {"origin": [-L / 2] * 3, "spacing": [h] * 3, "depth": int(depth), "domain_length": L}


def centered_positions(ijk, domain_length, depth):
    """Exact float64 positions of lattice points in the centred cube.

    ``origin + ijk * spacing`` with ``origin = -L/2`` and ``spacing = L/2**D``
    (``centered_frame_dict``), the same arithmetic as
    ``warp_wrapper.core.octree_keys.LatticeFrame.positions``.  Rounding the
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
