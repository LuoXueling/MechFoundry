"""Octree meshes whose diffuse band is coarser than the finest level somewhere.

Test helper for meshes the cut builder does not make (it never coarsens the
band): ``test_gmg_trimmed_chains`` uses one to test GMG on trimmed meshes whose
band is coarse.  The band level is a function of the *surface point* under
each cell (its closest-point projection), so the band is normal-homogeneous by
construction: level transitions run along the normals.

``graded_band_mesh(sdf, depth, base_level, band_level, domain_length)``:
    sdf(points [P, 3] float64) -> [P] float64, a signed distance;
    band_level(surface points [P, 3]) -> [P] int, the leaf level wanted there.
A cell at level l < band_level(p) is split while ``|s(centre)| <
r_l + width * h(band_level)``, with r_l its half diagonal; the split sets are
then 26-neighbour 2:1 balanced (the balance pass of the C1c cut builder) and
meshed with ``octree_cut.leaves_to_mesh``.
"""

from __future__ import annotations

import math

import torch

_MZ = 0x1249249249249249  # Morton bits of the z coordinate


def _isin_sorted(sorted_keys, q):
    n = sorted_keys.numel()
    if n == 0:
        return torch.zeros(q.shape, dtype=torch.bool, device=q.device)
    pos = torch.searchsorted(sorted_keys, q).clamp(max=n - 1)
    return sorted_keys[pos] == q


def _children(codes):
    return ((codes.unsqueeze(1) << 3) | torch.arange(8, device=codes.device)).reshape(-1)


def _balance(S, depth):
    """One bottom-up 26-neighbour 2:1 pass on split sets (C1c's ``_balance``)."""
    out = dict(S)
    for l in range(depth - 1, 0, -1):
        Sl = out.get(l)
        if Sl is None or Sl.numel() == 0:
            continue
        m = l - 1
        full = (1 << (3 * m)) - 1
        p = Sl >> 3
        xs, ok = [], []
        for shift in (2, 1, 0):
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


def _project(sdf, x, steps=3, fd=1e-6):
    """Closest-point projection by Newton steps on ``sdf`` (central differences)."""
    for _ in range(steps):
        s = sdf(x)
        g = torch.stack(
            [
                (sdf(x + fd * e) - sdf(x - fd * e)) / (2 * fd)
                for e in torch.eye(3, dtype=x.dtype, device=x.device)
            ],
            dim=1,
        )
        g2 = (g * g).sum(1).clamp_min(1e-24)
        x = x - (s / g2).unsqueeze(1) * g
    return x


def graded_band_mesh(sdf, depth, base_level, band_level, domain_length=2.0,
                     width=2.0, device="cpu"):
    """Leaf mesh dict (``nodes``, ``elements``, ``sdf``, hanging rows, ``frame``).

    Returns ``(octree_dict, cut)``; nodes are float32, the SDF float32.
    """
    from core.octree_cut import leaves_to_mesh
    from core.octree_keys import LatticeFrame, morton_decode

    frame = LatticeFrame.centered_cube(float(domain_length), int(depth))
    h_fine = float(domain_length) / 2 ** depth
    S = {}
    for l in range(base_level):
        n = 1 << l
        S[l] = torch.arange(n ** 3, dtype=torch.long, device=device)
    P = torch.arange((1 << base_level) ** 3, dtype=torch.long, device=device)
    for l in range(base_level, depth):
        if P.numel() == 0:
            break
        scale = 1 << (depth - l)
        anchor = morton_decode(P).to(torch.float64) * scale
        centre = frame.positions(anchor + 0.5 * scale)
        s = sdf(centre)
        h_l = h_fine * scale
        p = _project(sdf, centre)
        want = torch.as_tensor(band_level(p), device=device).long()
        h_want = h_fine * torch.pow(2.0, (depth - want).to(torch.float64))
        split = (want > l) & (s.abs() < 0.5 * math.sqrt(3.0) * h_l + width * h_want)
        S[l] = torch.sort(P[split]).values
        P = _children(S[l])
    S = _balance(S, depth)
    codes, levels = _leaves(S, depth, device)

    def lookup(ijk):
        return sdf(frame.positions(ijk.to(torch.float64))).to(torch.float32)

    cut = leaves_to_mesh(codes, levels, depth, frame, sdf_lookup=lookup)
    d = cut.to_octree_dict(position_mode="f32", sdf_key="sdf")
    d["frame"] = frame.to_dict()
    d["domain_length"] = float(domain_length)
    return d, cut


# ---------------------------------------------------------------------------
# Analytic SDFs
# ---------------------------------------------------------------------------


def box_sdf(half, rot=None):
    """Signed distance of a box ``|x_local| <= half`` with ``x_local = rot^T x``."""
    half_t = torch.as_tensor(half, dtype=torch.float64)

    def f(x):
        xl = x.to(torch.float64)
        if rot is not None:
            xl = xl @ torch.as_tensor(rot, dtype=torch.float64, device=x.device)
        q = xl.abs() - half_t.to(x.device)
        return q.clamp(min=0.0).norm(dim=1) + q.max(dim=1).values.clamp(max=0.0)

    return f


def sphere_sdf(radius, centre=(0.0, 0.0, 0.0)):
    def f(x):
        c = torch.as_tensor(centre, dtype=torch.float64, device=x.device)
        return (x.to(torch.float64) - c).norm(dim=1) - float(radius)

    return f
