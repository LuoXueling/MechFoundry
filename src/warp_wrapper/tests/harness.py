"""Shared helpers for the C0 safety-net tests and the golden tools.

* ``load_sdf2octree`` -- triposg_wrapper's ``sdf2octree`` without importing
  TripoSG (the same source-exec trick as ``test_octree_mesh.py``);
* ``balanced_cell_tensor`` / ``octree_from_levels`` -- small 2:1-balanced (26-
  neighbour) octrees with chosen refinement, in sdf2octree's input format, so
  tests can build hanging-node meshes on the CPU in milliseconds;
* ``constraint_groups`` -- the solver's GPU constraint descriptors for a mesh,
  built by the production ``_build_affine_constraint_gpu_data``;
* ``bsr_to_dense`` / ``prolongation_dense`` -- dense references;
* ``compare_fields`` -- relative/absolute field comparison used by the tests
  and by the golden tools' ``compare_goldens.py`` (kept outside the repository).
"""

from __future__ import annotations

import types
from pathlib import Path

import numpy as np

WARP_ROOT = Path(__file__).resolve().parent.parent  # src/warp_wrapper
REPO_ROOT = WARP_ROOT.parent.parent


# ---------------------------------------------------------------------------
# Octree construction
# ---------------------------------------------------------------------------


def load_sdf2octree():
    """Return ``triposg_wrapper.utils.sdf2octree`` without its TripoSG imports."""
    utils_path = REPO_ROOT / "src" / "triposg_wrapper" / "utils.py"
    lines = []
    for line in utils_path.read_text().split("\n"):
        if line.strip().startswith("from ."):
            lines.append("pass  # relative import skipped")
        else:
            lines.append(line)
    mod = types.ModuleType("_c0_triposg_utils")
    mod.__file__ = str(utils_path)
    exec(compile("\n".join(lines), str(utils_path), "exec"), mod.__dict__)
    return mod.sdf2octree


def _level_field(depth, base_level):
    n = 2**depth
    return np.full((n, n, n), base_level, dtype=np.int64)


def _refine_leaf(F, i, j, k, depth):
    """Split the leaf covering finest cell (i, j, k) into its 8 children."""
    m = int(F[i, j, k])
    size = 2 ** (depth - m)
    a = (i // size) * size, (j // size) * size, (k // size) * size
    F[a[0] : a[0] + size, a[1] : a[1] + size, a[2] : a[2] + size] = m + 1


def _balance(F, depth, max_jump=1):
    """Refine until every pair of vertex-adjacent leaves differs by <= max_jump."""
    n = F.shape[0]
    while True:
        changed = False
        for d in np.ndindex(3, 3, 3):
            off = np.array(d) - 1
            if not off.any():
                continue
            src = [slice(max(0, o), n + min(0, o)) for o in off]
            dst = [slice(max(0, -o), n + min(0, -o)) for o in off]
            nbr = F[tuple(src)]
            me = F[tuple(dst)]
            bad = np.argwhere(nbr > me + max_jump)
            if bad.size:
                base = np.array([s.start for s in dst])
                for b in bad:
                    p = b + base
                    if F[p[0], p[1], p[2]] < depth:
                        _refine_leaf(F, p[0], p[1], p[2], depth)
                        changed = True
        if not changed:
            return F


def balanced_cell_tensor(depth, base_level, refine_points, balance=True):
    """Leaf-level tensor for sdf2octree.

    Starts from a uniform octree at ``base_level`` and refines, down to the
    finest level ``depth``, every leaf that contains one of ``refine_points``
    (given in finest-cell integer coordinates).  With ``balance`` the result
    is 2:1 balanced across vertices, as the production extractor guarantees;
    without it the octree can have 4:1 jumps (used to test the invariant check).
    """
    F = _level_field(depth, base_level)
    for p in refine_points:
        p = tuple(int(c) for c in p)
        while F[p] < depth:
            _refine_leaf(F, *p, depth)
    if balance:
        F = _balance(F, depth)
    n = 2**depth
    cell = np.zeros((n, n, n), dtype=np.int64)
    idx = np.indices((n, n, n)).reshape(3, -1).T
    lev = F.reshape(-1)
    size = 2 ** (depth - lev)
    is_anchor = (idx % size[:, None] == 0).all(axis=1)
    a = idx[is_anchor]
    cell[a[:, 0], a[:, 1], a[:, 2]] = lev[is_anchor]
    return cell


def octree_from_levels(cell, domain_length=2.0, device="cpu"):
    """Mesh dict (nodes, elements, sdf, edge/face hanging) from a cell tensor."""
    import torch

    sdf2octree = load_sdf2octree()
    n = cell.shape[0]
    cell_t = torch.as_tensor(cell, device=device)
    # A plane SDF; the tests that use it only need finite nodal values.
    g = torch.arange(n + 1, dtype=torch.float32, device=device)
    sdf = (g.view(-1, 1, 1) - n / 2).expand(n + 1, n + 1, n + 1).contiguous()
    nodes, node_sdf, elements, eh, fh = sdf2octree(cell_t, sdf, domain_length)
    return {
        "nodes": nodes,
        "elements": elements,
        "sdf": node_sdf,
        "edge_hanging": eh,
        "face_hanging": fh,
        "domain_length": domain_length,
    }


def affine_constraints(octree, device="cpu"):
    """The ``affine_constraints`` list OctreeField builds from a mesh dict."""
    import torch

    out = []
    eh, fh = octree.get("edge_hanging"), octree.get("face_hanging")
    if eh is not None and len(eh):
        e = torch.as_tensor(eh, dtype=torch.int32, device=device)
        out.append((e[:, 0], e[:, 1:], 0.5))
    if fh is not None and len(fh):
        f = torch.as_tensor(fh, dtype=torch.int32, device=device)
        out.append((f[:, 0], f[:, 1:], 0.25))
    return out


def constraint_groups(octree, device="cpu"):
    """Constraint descriptors from the production builder (no field needed)."""
    from core.abstract_field import AbstractField

    holder = types.SimpleNamespace(affine_constraints=affine_constraints(octree, device))
    AbstractField._build_affine_constraint_gpu_data(holder)
    return holder._constraint_groups, holder.affine_constraints


# ---------------------------------------------------------------------------
# Dense references
# ---------------------------------------------------------------------------


def bsr_to_dense(K):
    nrow = int(K.nrow)
    bs = int(K.block_shape[0])
    offsets = K.offsets.numpy()[: nrow + 1]
    nnz = int(offsets[-1])
    cols = K.columns.numpy()[:nnz]
    vals = K.values.numpy()[:nnz].reshape(nnz, bs, bs).astype(np.float64)
    D = np.zeros((nrow * bs, int(K.ncol) * bs))
    rows = np.repeat(np.arange(nrow), np.diff(offsets))
    for r, c, v in zip(rows, cols, vals):
        D[r * bs : (r + 1) * bs, c * bs : (c + 1) * bs] += v
    return D


def prolongation_dense(n_nodes, affine, bs=3):
    """C with u = C u_free: identity on non-slaves, weights on slave rows."""
    P = np.eye(n_nodes)
    for slaves, masters, w in affine:
        s = slaves.cpu().numpy().astype(np.int64)
        m = masters.cpu().numpy().astype(np.int64)
        P[s, s] = 0.0
        for c in range(m.shape[1]):
            np.add.at(P, (s, m[:, c]), w)
    return np.kron(P, np.eye(bs))


# ---------------------------------------------------------------------------
# Field comparison
# ---------------------------------------------------------------------------


def compare_fields(actual, reference, rtol=0.0, atol=0.0):
    """Return a dict of difference measures and ``ok`` under (rtol, atol).

    ``rel_l2`` = ||a - r||_2 / ||r||_2, ``rel_linf`` = max|a - r| / max|r|.
    ``ok`` requires equal shapes and max|a - r| <= atol + rtol * max|r|.
    """
    a = np.asarray(actual, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    if a.shape != r.shape:
        return {"ok": False, "shape_actual": list(a.shape), "shape_reference": list(r.shape)}
    d = a - r
    nr = float(np.linalg.norm(r))
    mr = float(np.max(np.abs(r))) if r.size else 0.0
    md = float(np.max(np.abs(d))) if d.size else 0.0
    out = {
        "max_abs": md,
        "rel_l2": float(np.linalg.norm(d)) / nr if nr > 0 else float(np.linalg.norm(d)),
        "rel_linf": md / mr if mr > 0 else md,
        "bit_identical": bool(np.array_equal(a, r)),
    }
    out["ok"] = bool(md <= atol + rtol * mr)
    return out
