"""Box test problems for the GMG preconditioner (stage C5a).

Builds octree cuts of a box (uniform, or graded toward a face, edge or
corner of the cube), assembles linear elasticity on them with trilinear
hexahedra, condenses the hanging nodes (``K <- Cᵀ K C``) and projects the
Dirichlet components exactly as MechFoundry does before its linear solve
(identity rows on Dirichlet components and on hanging slaves).

Used by ``tests/test_gmg.py`` and ``experiments/octree_gmg/bench_gmg_box.py``.
Elements are cubes, so every element matrix is ``h · K_ref`` with the
unit-cube matrix ``K_ref`` (2×2×2 Gauss, exact for this element).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import warp as wp
from warp._src.types import Any
from warp.sparse import BsrMatrix, bsr_mm, bsr_transposed

ROOT_DIR = Path(__file__).resolve().parent.parent  # src/warp_wrapper
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.gmg import bsr_from_torch, bsr_to_torch, slave_expansion  # noqa: E402
from core.octree_cut import OctreeCut, check_cut_invariants, leaves_to_mesh  # noqa: E402
from core.octree_keys import LatticeFrame, morton_decode, morton_encode  # noqa: E402

HEX_CORNERS = np.array(
    [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], dtype=np.float64
)


# ---------------------------------------------------------------------------
# Leaves
# ---------------------------------------------------------------------------


def _box_cells(level: int, extent, device):
    n = 1 << level
    ext = [int(round(e * n)) for e in extent]
    if any(abs(e * n - k) > 1e-9 or k < 1 for e, k in zip(extent, ext)):
        raise ValueError(f"extent {extent} is not a multiple of the level-{level} cell size")
    g = torch.stack(
        torch.meshgrid(*[torch.arange(k, device=device) for k in ext], indexing="ij"), dim=-1
    ).reshape(-1, 3)
    return morton_encode(g, level), torch.full((g.shape[0],), level, dtype=torch.long, device=device)


def _refine(codes, levels, mask):
    kids = (codes[mask].unsqueeze(1) << 3) + torch.arange(8, device=codes.device)
    kl = (levels[mask] + 1).unsqueeze(1).expand(-1, 8)
    return torch.cat([codes[~mask], kids.reshape(-1)]), torch.cat([levels[~mask], kl.reshape(-1)])


def balance_leaves(codes, levels, depth: int, max_rounds: int = 64):
    """Refine leaves until the set is 2:1 vertex balanced (26 neighbours)."""
    for _ in range(max_rounds):
        scale = torch.ones_like(levels) << (depth - levels)
        anchor = morton_decode(codes) * scale.unsqueeze(1)
        zs = codes << (3 * (depth - levels))
        order = torch.argsort(zs)
        zs_s = zs[order]
        N = 1 << depth
        mark = torch.zeros(codes.shape[0], dtype=torch.bool, device=codes.device)
        cand = torch.nonzero(levels >= int(levels.min()) + 2).squeeze(1)
        if cand.numel() == 0:
            return codes, levels
        a = anchor[cand]
        s = scale[cand].unsqueeze(1)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == dy == dz == 0:
                        continue
                    dvec = torch.tensor([dx, dy, dz], device=a.device)
                    p = torch.where(dvec < 0, a - 1, torch.where(dvec > 0, a + s, a))
                    ok = ((p >= 0) & (p < N)).all(dim=1)
                    q = morton_encode(p.clamp(0, N - 1), depth)
                    pos = torch.searchsorted(zs_s, q, right=True) - 1
                    nb = order[pos.clamp(min=0)]
                    span = torch.ones_like(q) << (3 * (depth - levels[nb]))
                    found = ok & (pos >= 0) & (q < zs[nb] + span)
                    bad = found & (levels[nb] < levels[cand] - 1)
                    mark[nb[bad]] = True
        if not bool(mark.any()):
            return codes, levels
        codes, levels = _refine(codes, levels, mark)
    raise RuntimeError("balance did not converge")


def box_leaves(depth: int, extent=(1.0, 1.0, 1.0), base_level=None, toward=None, width=1.0, device="cpu"):
    """Leaves of a box ``[0, extent]`` (fractions of the unit cube).

    Uniform at ``depth`` when ``base_level`` is ``None``.  Otherwise uniform
    at ``base_level`` and refined toward a target at the lower corner of the
    cube: ``toward="face"`` (x = 0), ``"edge"`` (x = y = 0) or ``"corner"``
    (x = y = z = 0).  A cell of size ``s`` is split while its distance to the
    target is below ``width · s``; the result is then vertex balanced.
    """
    if base_level is None:
        return _box_cells(depth, extent, device)
    codes, levels = _box_cells(base_level, extent, device)
    axes = {"face": [0], "edge": [0, 1], "corner": [0, 1, 2]}[toward]
    for lvl in range(base_level, depth):
        scale = 1 << (depth - lvl)
        anchor = morton_decode(codes) * (torch.ones_like(levels) << (depth - levels)).unsqueeze(1)
        dist = torch.sqrt((anchor[:, axes].to(torch.float64) ** 2).sum(1))
        mask = (levels == lvl) & (dist < width * scale)
        codes, levels = _refine(codes, levels, mask)
    return balance_leaves(codes, levels, depth)


def box_cut(depth: int, extent=(1.0, 1.0, 1.0), base_level=None, toward=None, width=1.0, device="cpu") -> OctreeCut:
    codes, levels = box_leaves(depth, extent, base_level, toward, width, device)
    cut = leaves_to_mesh(codes, levels, depth, LatticeFrame.centered_cube(1.0, depth))
    rep = check_cut_invariants(cut, require_coverage=False)
    if rep.balance_violations or not rep.ok:
        raise RuntimeError(f"box cut violates invariants: {rep.summary()}")
    return cut


# ---------------------------------------------------------------------------
# Elasticity
# ---------------------------------------------------------------------------


def hex_stiffness_unit(E: float = 1.0, nu: float = 0.3) -> np.ndarray:
    """24×24 stiffness of a unit-cube trilinear hexahedron (VTK corner order,
    node-major dofs), 2×2×2 Gauss."""
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    Dm = np.zeros((6, 6))
    Dm[:3, :3] = lam
    Dm[np.arange(3), np.arange(3)] += 2 * mu
    Dm[3:, 3:] = np.eye(3) * mu
    gp = [0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)]
    K = np.zeros((24, 24))
    c = HEX_CORNERS
    for x in gp:
        for y in gp:
            for z in gp:
                xi = np.array([x, y, z])
                f = c * xi + (1 - c) * (1 - xi)  # [8, 3]
                df = 2 * c - 1
                dN = np.stack(
                    [df[:, 0] * f[:, 1] * f[:, 2], f[:, 0] * df[:, 1] * f[:, 2], f[:, 0] * f[:, 1] * df[:, 2]], axis=1
                )
                B = np.zeros((6, 24))
                for a in range(8):
                    gx, gy, gz = dN[a]
                    B[0, 3 * a] = gx
                    B[1, 3 * a + 1] = gy
                    B[2, 3 * a + 2] = gz
                    B[3, 3 * a + 1], B[3, 3 * a + 2] = gz, gy
                    B[4, 3 * a], B[4, 3 * a + 2] = gz, gx
                    B[5, 3 * a], B[5, 3 * a + 1] = gy, gx
                K += B.T @ Dm @ B / 8.0
    return K


@wp.func
def _find_col(offsets: wp.array(dtype=int), columns: wp.array(dtype=int), row: int, col: int):
    lo = offsets[row]
    hi = offsets[row + 1]
    while lo < hi:
        mid = (lo + hi) // 2
        c = columns[mid]
        if c < col:
            lo = mid + 1
        elif c > col:
            hi = mid
        else:
            return mid
    return -1


@wp.kernel(enable_backward=False)
def _assemble_kernel(
    elements: wp.array2d(dtype=wp.int32),
    h: wp.array(dtype=wp.float64),
    kref: wp.array2d(dtype=wp.mat33d),
    offsets: wp.array(dtype=int),
    columns: wp.array(dtype=int),
    values: wp.array(dtype=wp.mat33d),
):
    e, a, b = wp.tid()
    r = elements[e, a]
    c = elements[e, b]
    k = _find_col(offsets, columns, r, c)
    wp.atomic_add(values, k, h[e] * kref[a, b])


@wp.kernel(enable_backward=False)
def _project_kernel(
    rows: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=int),
    free: wp.array(dtype=Any),
    values: wp.array(dtype=Any),
    ones: Any,
):
    k = wp.tid()
    r = rows[k]
    c = columns[k]
    v = wp.diag(free[r]) * values[k] * wp.diag(free[c])
    if r == c:
        v = v + wp.diag(ones - free[r])
    values[k] = v


def assemble_elasticity(cut: OctreeCut, E: float = 1.0, nu: float = 0.3, device=None) -> BsrMatrix:
    """Unconstrained f64 stiffness over all cut nodes (domain = unit cube)."""
    device = wp.get_device(device)
    tdev = wp.device_to_torch(device)
    el = cut.elements.to(tdev)
    n = cut.n_nodes
    a = el.unsqueeze(2).expand(-1, 8, 8).reshape(-1)
    b = el.unsqueeze(1).expand(-1, 8, 8).reshape(-1)
    keys = torch.unique(a * n + b)
    del a, b
    rows, cols = keys // n, keys % n
    K = bsr_from_torch(n, n, rows, cols, None, wp.mat33d, device)
    del keys, rows, cols
    kref = hex_stiffness_unit(E, nu).reshape(8, 3, 8, 3).transpose(0, 2, 1, 3).copy()
    kref_wp = wp.array(kref, dtype=wp.mat33d, device=device)
    h = (cut.elem_scale.to(tdev).to(torch.float64) / float(1 << cut.depth)).contiguous()
    K.values.zero_()
    wp.launch(
        _assemble_kernel,
        dim=(el.shape[0], 8, 8),
        inputs=[
            wp.from_torch(el.to(torch.int32).contiguous()),
            wp.from_torch(h),
            kref_wp,
            K.offsets,
            K.columns,
            K.values,
        ],
        device=device,
    )
    return K


def constraint_bsr(cut: OctreeCut, block_type, device) -> BsrMatrix:
    _, r, c, w = slave_expansion(cut)
    eye = torch.eye(3, dtype=torch.float64, device=w.device)
    vals = (w.view(-1, 1, 1) * eye).to(torch.float64 if block_type == wp.mat33d else torch.float32)
    return bsr_from_torch(cut.n_nodes, cut.n_nodes, r, c, vals, block_type, device)


def condense_and_project(K: BsrMatrix, cut: OctreeCut, free: torch.Tensor) -> BsrMatrix:
    """``Cᵀ K C`` with identity on fixed components (``free`` excludes slaves)."""
    device = K.device
    if cut.edge_hanging.shape[0] + cut.face_hanging.shape[0] > 0:
        C = constraint_bsr(cut, K.values.dtype, device)
        K = bsr_mm(bsr_transposed(C), bsr_mm(K, C))
        # slave rows are structurally empty after Cᵀ K C: add their diagonal
        # blocks, as the in-place condensation of MechFoundry keeps them
        rows, cols, vals = bsr_to_torch(K)
        ar = torch.arange(K.nrow, device=rows.device)
        K = bsr_from_torch(
            K.nrow, K.ncol, torch.cat([rows, ar]), torch.cat([cols, ar]),
            torch.cat([vals, torch.zeros(K.nrow, 3, 3, dtype=vals.dtype, device=vals.device)]),
            K.values.dtype, device,
        )
    rows, cols, _ = bsr_to_torch(K)
    tdt = torch.float64 if K.scalar_type == wp.float64 else torch.float32
    vec = wp.vec3d if K.scalar_type == wp.float64 else wp.vec3f
    fv = wp.from_torch(free.to(tdt).contiguous(), dtype=vec)
    wp.launch(
        _project_kernel,
        dim=K.nnz,
        inputs=[wp.from_torch(rows.to(torch.int32).contiguous()), K.columns, fv, K.values, vec(1.0, 1.0, 1.0)],
        device=device,
    )
    return K


def box_system(cut: OctreeCut, nu: float = 0.3, precision: str = "f64", fixed_face: str = "x0", device=None, seed=0,
               rhs: str = "random"):
    """Condensed, projected elasticity system on ``cut``, fixed on one face
    (``"x0"``: x = 0, ``"x1"``: the box's largest x, ``"xmin"``: the cut's
    smallest x, ``None``: free).

    Returns a dict with ``K`` (BsrMatrix), ``b`` (wp vec3 array), ``free``
    (torch bool [V, 3], slaves excluded), ``dirichlet`` and ``is_slave``.
    ``rhs="random"`` gives a seeded random load, ``"gravity"`` a lumped
    body force in -z.
    """
    device = wp.get_device(device)
    tdev = wp.device_to_torch(device)
    ijk = cut.node_ijk.to(tdev)
    is_slave, _, _, _ = slave_expansion(cut)
    if fixed_face == "x0":
        on = ijk[:, 0] == 0
    elif fixed_face == "x1":
        on = ijk[:, 0] == int(ijk[:, 0].max())
    elif fixed_face == "xmin":  # lowest x of a cut that need not touch x = 0
        on = ijk[:, 0] == int(ijk[:, 0].min())
    elif fixed_face is None:
        on = torch.zeros(cut.n_nodes, dtype=torch.bool, device=tdev)
    else:
        raise ValueError(fixed_face)
    dirichlet = on.unsqueeze(1).expand(-1, 3) & ~is_slave.unsqueeze(1)
    free = ~dirichlet & ~is_slave.unsqueeze(1)
    K = assemble_elasticity(cut, nu=nu, device=device)
    K = condense_and_project(K, cut, free)
    if precision == "f32":
        from warp.sparse import bsr_copy

        K = bsr_copy(K, scalar_type=wp.float32)
    tdt = torch.float64 if precision == "f64" else torch.float32
    vec = wp.vec3d if precision == "f64" else wp.vec3f
    g = torch.Generator(device="cpu").manual_seed(seed)
    if rhs == "random":
        bt = torch.randn(cut.n_nodes, 3, generator=g, dtype=torch.float64).to(tdev)
    elif rhs == "gravity":
        bt = torch.zeros(cut.n_nodes, 3, dtype=torch.float64, device=tdev)
        h = cut.elem_scale.to(tdev).to(torch.float64) / float(1 << cut.depth)
        vol = (h**3 / 8.0).unsqueeze(1).expand(-1, 8).reshape(-1)
        bt[:, 2].index_add_(0, cut.elements.to(tdev).reshape(-1), -vol)
        # condense the load onto the masters (Cᵀ f)
        _, r, c, w = slave_expansion(cut)
        bc = torch.zeros_like(bt).index_add_(0, c, bt[r] * w.unsqueeze(1))
        bt = bc
    else:
        raise ValueError(rhs)
    bt = bt * free.to(torch.float64)
    b = wp.from_torch(bt.to(tdt).contiguous(), dtype=vec)
    return {"K": K, "b": b, "free": free, "dirichlet": dirichlet, "is_slave": is_slave, "cut": cut}
