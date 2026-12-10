"""Hierarchical octree built from the extractor's dense output (stage C1b).

``hierarchical_extraction`` creates cells level by level and queries every
corner of every cell it creates (Probe A), but it returns only the finest
state: a dense ``(2^D+1)^3`` SDF array ``grid_sdf`` and a dense ``(2^D)^3``
level array ``existing_anchors``.  ``HierarchicalOctree.from_legacy`` keeps
every cell the extractor created, at every level, in one sparse structure,
and reads the SDF of every cell corner from ``grid_sdf`` by key.  It makes no
new SDF queries.

Structure
---------
* ``base_level`` ``B``: the extractor's initial level.  The base lattice
  ``(2^B+1)^3`` is dense (``base_sdf``) and every base cell exists, so levels
  ``<= B`` are implicit.  ``level(l)`` builds their arrays on demand.
* per level ``l = B+1 .. D`` (``levels[l]``, a ``HierLevel``):
    - ``code``: sorted int64 Morton codes at level ``l``;
    - ``parent``: int32 index into level ``l-1`` (for ``l = B+1`` the base
      cell's Morton code, which is its index in the implicit base level);
    - ``child0``: int32 index of the first child in level ``l+1``, -1 for a
      hierarchy leaf (the 8 children are contiguous);
    - ``cls``: uint8 bit flags (``IN``, ``OUT``, ``BAND``, ``CROSS``,
      ``SUBSIGN``, ``TRUNC``; see ``classify``);
    - ``eta``: float32 detail indicator of the cell's split: the largest
      ``|s - s_interp|`` over its 27 child-lattice nodes, ``s_interp``
      trilinear from its own 8 corners, divided by the cell size ``h_l``
      (frame units).  NaN for hierarchy leaves.
* one node table for the corners of all cells at levels ``> B``: ``nkey``
  (``SortedKeySet`` of node keys), ``nsdf`` (SDF in the source dtype) and
  ``nflag`` (uint8: ``EXACT``, ``INTERP``, ``STALE``).

``frame`` is the ``LatticeFrame`` of the mesh (node positions), as in
``OctreeCut``; points passed to ``sample``/``locate_deepest`` and regions
passed to ``ensure_level`` are in that frame.  ``eta`` and the ``BAND`` test
compare SDF values with lengths in the frame's unit, which is the SDF unit
when the SDF is measured in the mesh frame (``trimesh_to_octree``, the
physical remeshing frame).

``to_dense`` rebuilds today's dense arrays for the round-trip test.  The
level array comes from the leaves.  The SDF array also holds values at
lattice points that are no cell corner: the extractor fills them by
nearest-neighbour upsampling (``_parallel_zoom``) and later overwrites the
points it queries, so they depend on when each cell was created.  With the
extraction parameters (``extraction``), ``to_dense`` re-runs the extractor's
own refinement with the hierarchy as the SDF source (every lookup must hit an
EXACT node), which reproduces ``grid_sdf`` bit for bit.  Without them it uses
a nearest-neighbour fill that is exact at every cell corner.

Torch only; no Warp kernels.  Nothing here runs by default: later stages
(C1c cuts, C3's hierarchy SDF source, C4b) build it on demand.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Union

import torch

from .octree_keys import (
    LatticeFrame,
    SortedKeySet,
    key_to_ijk,
    morton_decode,
    morton_encode,
    node_key,
)

__all__ = [
    "IN",
    "OUT",
    "BAND",
    "CROSS",
    "SUBSIGN",
    "TRUNC",
    "EXACT",
    "INTERP",
    "STALE",
    "BAND_FACTOR",
    "HierLevel",
    "HierarchicalOctree",
    "MissingCellsError",
]

# cell classes (bit flags in ``cls``)
IN = 1  # all corners inside (s <= 0)
OUT = 2  # all corners outside (s > 0)
BAND = 4  # corner signs differ or min |s| < BAND_FACTOR * eps + diagonal / 2
CROSS = 8  # corner signs differ (the extractor's sign test, s > 0)
SUBSIGN = 16  # corners agree in sign but a descendant cell crosses
TRUNC = 32  # a corner value sits at the SDF source's clamp (|s| >= 0.999 clamp)

# node flags (``nflag``)
EXACT = 1  # value queried by the extractor (or by ensure_level "query")
INTERP = 2  # value interpolated by ensure_level "interp_far"
STALE = 4  # corner that the SDF source never queried (reported by from_legacy)

# phi's band half-width in units of eps (the methodology's 3.45 eps)
BAND_FACTOR = 3.45

# VTK corner order, same as octree_mesher.HEX_CORNERS
_CORNERS = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))


class MissingCellsError(ValueError):
    """``ensure_level`` with policy ``"forbid"`` needs cells that do not exist."""


@dataclass
class HierLevel:
    """Arrays of one hierarchy level (see the module docstring)."""

    level: int
    code: torch.Tensor
    parent: torch.Tensor
    child0: torch.Tensor
    cls: torch.Tensor
    eta: torch.Tensor

    @property
    def n(self) -> int:
        return int(self.code.numel())

    @property
    def is_leaf(self) -> torch.Tensor:
        return self.child0 < 0

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.code, self.parent, self.child0, self.cls, self.eta))


def _offset_keys(offsets, depth, device):
    n1 = (1 << depth) + 1
    return torch.tensor([(a * n1 + b) * n1 + c for a, b, c in offsets], dtype=torch.long, device=device)


def _corner_keys(code, level, depth):
    """``[n, 8]`` node keys of the corners of cells ``code`` at ``level``."""
    s = 1 << (depth - level)
    anchor = node_key(morton_decode(code) * s, depth)
    off = _offset_keys(_CORNERS, depth, code.device)
    return anchor.unsqueeze(1) + s * off.unsqueeze(0)


_L27 = tuple((a, b, c) for a in range(3) for b in range(3) for c in range(3))


def _child_lattice_keys(code, level, depth):
    """``[n, 27]`` node keys of the 3x3x3 child lattice (a, b, c lexicographic)."""
    s = 1 << (depth - level)
    if s < 2:
        raise ValueError("finest cells have no child lattice")
    anchor = node_key(morton_decode(code) * s, depth)
    off = _offset_keys(_L27, depth, code.device)
    return anchor.unsqueeze(1) + (s // 2) * off.unsqueeze(0)


def _trilinear_27(corners_vtk):
    """Trilinear values on the 3x3x3 lattice from ``[n, 8]`` VTK corner values."""
    c = corners_vtk
    # corner (a, b, c) in {0,1}^3 -> grid [n, 2, 2, 2]
    g = torch.stack(
        [
            torch.stack([torch.stack([c[:, 0], c[:, 4]], 1), torch.stack([c[:, 3], c[:, 7]], 1)], 1),
            torch.stack([torch.stack([c[:, 1], c[:, 5]], 1), torch.stack([c[:, 2], c[:, 6]], 1)], 1),
        ],
        1,
    )
    for ax in (1, 2, 3):
        lo = g.narrow(ax, 0, 1)
        hi = g.narrow(ax, 1, 1)
        g = torch.cat([lo, 0.5 * (lo + hi), hi], dim=ax)
    return g.reshape(-1, 27)


def _sign_class(vals, eps_band=None, half_diag=None, clamp=None):
    """IN/OUT/CROSS(/BAND/TRUNC) bits from ``[n, 8]`` float corner values."""
    pos = (vals > 0).sum(dim=1)
    cls = torch.zeros(vals.shape[0], dtype=torch.uint8, device=vals.device)
    cls |= torch.where(pos == 0, IN, 0).to(torch.uint8)
    cls |= torch.where(pos == 8, OUT, 0).to(torch.uint8)
    cross = (pos > 0) & (pos < 8)
    cls |= torch.where(cross, CROSS, 0).to(torch.uint8)
    if eps_band is not None:
        amin = vals.abs().min(dim=1).values
        band = cross | (amin < eps_band + half_diag)
        cls |= torch.where(band, BAND, 0).to(torch.uint8)
    if clamp is not None:
        trunc = (vals.abs() >= 0.999 * float(clamp)).any(dim=1)
        cls |= torch.where(trunc, TRUNC, 0).to(torch.uint8)
    return cls


def _group_any(flags_child):
    """For a level's cells in Morton order (complete sibling groups), whether
    any sibling of each group is set."""
    return flags_child.view(-1, 8).any(dim=1)


class HierarchicalOctree:
    """Every cell the extractor created, at every level, with exact corner SDF.

    Build with ``from_legacy``.  See the module docstring for the layout.
    """

    def __init__(
        self,
        depth: int,
        base_level: int,
        frame: LatticeFrame,
        base_sdf: torch.Tensor,
        levels: Dict[int, HierLevel],
        nkey: SortedKeySet,
        nsdf: torch.Tensor,
        nflag: torch.Tensor,
        dense_dtype: torch.dtype,
        extraction: Optional[dict] = None,
        epsilon: Optional[float] = None,
        sdf_clamp: Optional[float] = None,
    ):
        self.depth = int(depth)
        self.base_level = int(base_level)
        self.frame = frame
        self.base_sdf = base_sdf
        self.levels = levels
        self.nkey = nkey
        self.nsdf = nsdf
        self.nflag = nflag
        self.dense_dtype = dense_dtype
        self.extraction = extraction
        self.epsilon = epsilon
        self.sdf_clamp = sdf_clamp
        self._implicit: Dict[int, HierLevel] = {}  # cache of level(l), l <= B

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------
    @classmethod
    def from_legacy(
        cls,
        grid_sdf: torch.Tensor,
        existing_anchors: torch.Tensor,
        frame: Optional[Union[LatticeFrame, dict]] = None,
        sdf_dtype: Optional[torch.dtype] = None,
        *,
        base_level: Optional[int] = None,
        extraction: Optional[dict] = None,
        epsilon: Optional[float] = None,
        sdf_clamp: Optional[float] = None,
        queried_keys: Optional[torch.Tensor] = None,
    ) -> "HierarchicalOctree":
        """Build the hierarchy from ``hierarchical_extraction``'s output.

        Args:
            grid_sdf: dense ``(2^D+1)^3`` SDF.
            existing_anchors: dense ``(2^D)^3`` leaf levels (0 off-anchor).
            frame: the mesh frame (``LatticeFrame`` or its dict); default the
                centred cube ``[-1, 1]^3``.
            sdf_dtype: storage dtype of ``nsdf``/``base_sdf`` (default
                ``grid_sdf.dtype``; widening is exact, so ``to_dense`` still
                round-trips).
            base_level: the extractor's initial level; default
                ``extraction["init_octree_depth"]`` or the coarsest leaf level.
            extraction: optional extraction parameters for an exact
                ``to_dense``: ``bounds``, ``sdf_truncation`` and, if used,
                ``must_query_positions``.
            epsilon: phase-field width; sets the ``BAND`` bit (``classify``).
            sdf_clamp: clamp of the SDF source (TripoSG's truncation); sets
                ``TRUNC``.
            queried_keys: optional node keys that the SDF source actually
                queried (an instrumented run).  Corners not among them are
                flagged ``STALE`` and counted in ``stale_count``.
        """
        D = (int(existing_anchors.shape[0]) - 1).bit_length()
        N = 1 << D
        if tuple(existing_anchors.shape) != (N, N, N):
            raise ValueError(f"existing_anchors must be (2^D)^3, got {tuple(existing_anchors.shape)}")
        if tuple(grid_sdf.shape) != (N + 1,) * 3:
            raise ValueError(f"grid_sdf must be (2^D+1)^3 = {(N + 1,) * 3}, got {tuple(grid_sdf.shape)}")
        device = grid_sdf.device
        existing_anchors = existing_anchors.to(device)
        if frame is None:
            frame = LatticeFrame.centered_cube(2.0, D)
        frame = LatticeFrame.from_dict(frame)
        if frame.depth != D:
            raise ValueError(f"frame depth {frame.depth} != grid depth {D}")
        dense_dtype = grid_sdf.dtype
        sdf_dtype = dense_dtype if sdf_dtype is None else sdf_dtype
        flat = grid_sdf.reshape(-1)  # flat index == node key

        # 1. leaves
        mask = existing_anchors > 0
        anchors = torch.nonzero(mask)
        lv = existing_anchors[mask].long()
        del mask
        if anchors.shape[0] == 0:
            raise ValueError("existing_anchors has no leaves")
        lmin = int(lv.min())
        if base_level is None:
            base_level = int(extraction["init_octree_depth"]) if extraction and "init_octree_depth" in extraction else lmin
        B = int(base_level)
        if B > lmin:
            raise ValueError(f"base level {B} is finer than the coarsest leaf ({lmin})")
        scale = torch.ones_like(lv) << (D - lv)
        codes = morton_encode(anchors // scale.unsqueeze(1), lv)
        akey = node_key(anchors, D)
        del anchors

        # 2. node table: corners of every leaf finer than B (every corner of
        #    an internal cell is a corner of a leaf below it), from a dense
        #    mask whose flat index is the node key, so it comes out sorted
        fine = lv > B
        node_mask = torch.zeros((N + 1) ** 3, dtype=torch.bool, device=device)
        off = _offset_keys(_CORNERS, D, device)
        ak_f, s_f = akey[fine], scale[fine]
        for c in range(8):
            node_mask[ak_f + s_f * off[c]] = True
        del ak_f, s_f
        keys = torch.nonzero(node_mask).squeeze(1)
        del node_mask
        nsdf = flat[keys].to(sdf_dtype)
        nflag = torch.full(keys.shape, EXACT, dtype=torch.uint8, device=device)
        stale = 0
        if queried_keys is not None:
            q = torch.unique(torch.as_tensor(queried_keys, device=device).long())
            hit = SortedKeySet(q, assume_sorted=True).isin(keys)
            nflag[~hit] = STALE
            stale = int((~hit).sum())
        nkey = SortedKeySet(keys, assume_sorted=True)

        base_sdf = grid_sdf[:: 1 << (D - B), :: 1 << (D - B), :: 1 << (D - B)].to(sdf_dtype).clone()

        # 3. per-level cells, from the finest level up
        lcodes: Dict[int, torch.Tensor] = {}
        below = None
        for l in range(D, B, -1):
            parts = [codes[lv == l]]
            if below is not None and below.numel():
                if below.numel() % 8:
                    raise ValueError(f"level {l + 1} has incomplete sibling groups")
                g = below.view(-1, 8)
                p = g[:, 0] >> 3
                if not bool(((g >> 3) == p.unsqueeze(1)).all()) or not bool(
                    ((g & 7) == torch.arange(8, device=device)).all()
                ):
                    raise ValueError(f"level {l + 1} has incomplete sibling groups")
                parts.append(p)
            cur, _ = torch.cat(parts).sort()
            if cur.numel() > 1 and not bool((cur[1:] > cur[:-1]).all()):
                raise ValueError(f"level {l}: a leaf is also split (inconsistent level array)")
            lcodes[l] = cur
            below = cur
        del codes, lv, scale, akey

        def corner_vals(code, l):
            return flat[_corner_keys(code, l, D)].float()

        hier = cls(D, B, frame, base_sdf, {}, nkey, nsdf, nflag, dense_dtype, extraction, epsilon, sdf_clamp)
        hier.stale_count = stale
        hier._build_levels(lcodes, corner_vals)
        return hier

    def _build_levels(self, lcodes, corner_vals):
        """Links, classes and eta for levels ``B+1..D`` from their codes."""
        D, B = self.depth, self.base_level
        device = self.base_sdf.device
        levels: Dict[int, HierLevel] = {}
        for l in range(B + 1, D + 1):
            code = lcodes[l]
            if l == B + 1:
                parent = (code >> 3).to(torch.int32)
            else:
                parent = torch.searchsorted(lcodes[l - 1], code >> 3).to(torch.int32)
            child0 = torch.full(code.shape, -1, dtype=torch.int32, device=device)
            if l < D and lcodes.get(l + 1) is not None and lcodes[l + 1].numel():
                first = lcodes[l + 1][::8]
                child0[torch.searchsorted(code, first >> 3)] = torch.arange(
                    0, lcodes[l + 1].numel(), 8, device=device, dtype=torch.int32
                )
            levels[l] = HierLevel(l, code, parent, child0, None, None)
        self.levels = levels
        self._implicit = {}
        for l in range(B + 1, D + 1):
            lev = levels[l]
            vals = corner_vals(lev.code, l)
            lev.cls = self._classes(vals, l)
            lev.eta = self._eta(lev, corner_vals)
        self._propagate_subsign()

    def _half_diag(self, l):
        h = max(self.frame.spacing) * (1 << (self.depth - l))
        return 0.5 * math.sqrt(3.0) * h

    def _classes(self, vals, l):
        eps_band = None if self.epsilon is None else BAND_FACTOR * float(self.epsilon)
        return _sign_class(vals, eps_band, self._half_diag(l), self.sdf_clamp)

    def _eta(self, lev: HierLevel, corner_vals):
        l = lev.level
        eta = torch.full(lev.code.shape, float("nan"), dtype=torch.float32, device=lev.code.device)
        split = torch.nonzero(lev.child0 >= 0).squeeze(1)
        if split.numel() == 0 or l >= self.depth:
            return eta
        eta[split] = self._eta_of(lev.code[split], l, corner_vals)
        return eta

    def _eta_of(self, code, l, corner_vals):
        D = self.depth
        h = max(self.frame.spacing) * (1 << (D - l))
        c = corner_vals(code, l)
        k27 = _child_lattice_keys(code, l, D)
        v = self.sdf_at_keys(k27.reshape(-1)).float().reshape(-1, 27)
        return ((v - _trilinear_27(c)).abs().amax(dim=1) / h).to(torch.float32)

    def _propagate_subsign(self):
        """SUBSIGN: corners agree in sign but some descendant crosses."""
        D, B = self.depth, self.base_level
        sub = None  # "some cell in the subtree crosses", for level l+1
        for l in range(D, B, -1):
            lev = self.levels[l]
            cross = (lev.cls & CROSS) > 0
            chg = cross.clone()
            if sub is not None and sub.numel():
                split = lev.child0 >= 0
                chg[split] |= _group_any(sub)
            lev.cls = (lev.cls & ~torch.tensor(SUBSIGN, dtype=torch.uint8)) | torch.where(
                chg & ~cross, SUBSIGN, 0
            ).to(torch.uint8)
            sub = chg

    # ------------------------------------------------------------------
    # sizes
    # ------------------------------------------------------------------
    @property
    def device(self):
        return self.base_sdf.device

    @property
    def n_nodes(self) -> int:
        return len(self.nkey)

    def n_cells(self, level: Optional[int] = None) -> int:
        if level is None:
            return (8**self.base_level) + sum(lev.n for lev in self.levels.values())
        if level <= self.base_level:
            return 8**level
        return self.levels[level].n if level in self.levels else 0

    def n_leaves(self) -> int:
        n = 8**self.base_level - (self.levels[self.base_level + 1].n // 8 if self.base_level + 1 in self.levels else 0)
        return n + sum(int(lev.is_leaf.sum()) for lev in self.levels.values())

    def nbytes(self) -> dict:
        """Memory of the stored arrays, in bytes."""
        def sz(t):
            return t.numel() * t.element_size()

        cells = sum(lev.nbytes() for lev in self.levels.values())
        nodes = sz(self.nkey.keys) + sz(self.nsdf) + sz(self.nflag)
        base = sz(self.base_sdf)
        return {"cells": cells, "nodes": nodes, "base": base, "total": cells + nodes + base}

    # ------------------------------------------------------------------
    # lookups
    # ------------------------------------------------------------------
    def sdf_at_keys(self, keys: torch.Tensor, return_found: bool = False):
        """SDF at node keys: the node table, else the base lattice, else NaN.

        Values are returned in the storage dtype (NaN where absent).
        """
        keys = keys.long().reshape(-1)
        D, B = self.depth, self.base_level
        idx = self.nkey.find(keys)
        out = self.nsdf[idx.clamp(min=0)].clone()
        miss = idx < 0
        found = ~miss
        if bool(miss.any()):
            ijk = key_to_ijk(keys[miss], D)
            on_base = _on_base_lattice(ijk, D, B)
            vals = torch.full(ijk.shape[:1], float("nan"), dtype=out.dtype, device=out.device)
            if bool(on_base.any()):
                b = ijk[on_base] >> (D - B)
                vals[on_base] = self.base_sdf[b[:, 0], b[:, 1], b[:, 2]].to(out.dtype)
            out[miss] = vals
            found = found.clone()
            found[miss] = on_base
        return (out, found) if return_found else out

    def node_flags_at_keys(self, keys: torch.Tensor) -> torch.Tensor:
        """``nflag`` at keys; base-lattice points are EXACT, absent keys 0."""
        keys = keys.long().reshape(-1)
        idx = self.nkey.find(keys)
        out = self.nflag[idx.clamp(min=0)].clone()
        miss = idx < 0
        if bool(miss.any()):
            on_base = _on_base_lattice(key_to_ijk(keys[miss], self.depth), self.depth, self.base_level)
            out[miss] = torch.where(on_base, EXACT, 0).to(torch.uint8)
        return out

    def level(self, l: int) -> HierLevel:
        """Arrays of level ``l``; levels ``<= B`` are built on demand (dense,
        ``8**l`` cells) and cached until the next ``classify`` or growth."""
        if l > self.base_level:
            return self.levels[l]
        if l in self._implicit:
            return self._implicit[l]
        D, B = self.depth, self.base_level
        device = self.device
        code = torch.arange(8**l, device=device, dtype=torch.long)
        parent = (code >> 3).to(torch.int32) if l > 0 else torch.full_like(code, -1, dtype=torch.int32)
        child0 = torch.full(code.shape, -1, dtype=torch.int32, device=device)
        if l < B:
            child0 = (code * 8).to(torch.int32)
        elif B + 1 in self.levels and self.levels[B + 1].n:
            first = self.levels[B + 1].code[::8]
            child0[first >> 3] = torch.arange(0, self.levels[B + 1].n, 8, device=device, dtype=torch.int32)

        def corner_vals(c, lvl):
            return self.sdf_at_keys(_corner_keys(c, lvl, D).reshape(-1)).float().reshape(-1, 8)

        vals = corner_vals(code, l)
        cls_ = self._classes(vals, l)
        lev = HierLevel(l, code, parent, child0, cls_, None)
        lev.eta = self._eta(lev, corner_vals)
        # SUBSIGN from the level below
        if l < D:
            below = self.level(l + 1) if l + 1 <= B else self.levels.get(l + 1)
            if below is not None and below.n:
                chg_b = (below.cls & (CROSS | SUBSIGN)) > 0
                cross = (cls_ & CROSS) > 0
                chg = cross.clone()
                split = child0 >= 0
                chg[split] |= _group_any(chg_b)
                lev.cls = cls_ | torch.where(chg & ~cross, SUBSIGN, 0).to(torch.uint8)
        self._implicit[l] = lev
        return lev

    def find_cells(self, code: torch.Tensor, l: int) -> torch.Tensor:
        """Index of cells ``code`` at level ``l`` (-1 when absent)."""
        code = code.long()
        if l <= self.base_level:
            ok = (code >= 0) & (code < 8**l)
            return torch.where(ok, code, torch.full_like(code, -1))
        lev = self.levels.get(l)
        if lev is None or lev.n == 0:
            return torch.full_like(code, -1)
        pos = torch.searchsorted(lev.code, code).clamp(max=lev.n - 1)
        return torch.where(lev.code[pos] == code, pos, torch.full_like(pos, -1))

    def locate_deepest(self, points: torch.Tensor, coords: str = "frame"):
        """Deepest hierarchy cell containing each point.

        A point on a finest-lattice plane (within 1e-9 cells) touches cells
        on both sides; the deepest of them is taken (ties: the upper side), so
        at a node the cell is one that has the node as a corner.

        Returns ``(level [P] int64, index [P] int64, ref [P, 3] float64)``;
        ``index`` refers to ``level(l)``'s arrays (for levels ``<= B`` it is
        the Morton code), ``ref`` are local coordinates in ``[0, 1]^3``.
        Points outside the cube get level -1, index -1.
        """
        u = self.frame.to_lattice(points) if coords == "frame" else points.to(torch.float64)
        # snap rounding noise: within 1e-9 cells of a lattice plane is on it
        r = torch.round(u)
        u = torch.where((u - r).abs() < 1e-9, r, u)
        D, B = self.depth, self.base_level
        N = 1 << D
        P = u.shape[0]
        dev = u.device
        inside = ((u >= 0) & (u <= N)).all(dim=1)
        fl = torch.floor(u)
        on_plane = (fl == u) & (u > 0) & (u < N)
        cell0 = fl.clamp(0, N - 1).long()
        level = torch.full((P,), -1, dtype=torch.long, device=dev)
        index = torch.full((P,), -1, dtype=torch.long, device=dev)
        best_q = torch.zeros(P, dtype=torch.long, device=dev)
        for o in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)):
            ov = torch.tensor(o, device=dev, dtype=torch.long)
            use = inside & (on_plane | (ov == 0)).all(dim=1)
            if not bool(use.any()):
                continue
            q = morton_encode(cell0 - ov * on_plane.long(), D)
            lv_o = torch.full((P,), B, dtype=torch.long, device=dev)
            ix_o = q >> (3 * (D - B))
            for l in range(B + 1, D + 1):
                lev = self.levels.get(l)
                if lev is None or lev.n == 0:
                    break
                idx = self.find_cells(q >> (3 * (D - l)), l)
                hit = idx >= 0
                if not bool(hit.any()):
                    break
                lv_o = torch.where(hit, torch.full_like(lv_o, l), lv_o)
                ix_o = torch.where(hit, idx, ix_o)
            better = use & (lv_o > level)
            level = torch.where(better, lv_o, level)
            index = torch.where(better, ix_o, index)
            best_q = torch.where(better, q, best_q)
        lv = level.clamp(min=0)
        s = (torch.ones_like(lv) << (D - lv)).to(torch.float64).unsqueeze(1)
        code = best_q >> (3 * (D - lv))
        anchor = (morton_decode(code) << (D - lv).unsqueeze(1)).to(torch.float64)
        ref = (u - anchor) / s
        return level, index, ref

    def _codes_at(self, level, index):
        out = torch.zeros_like(index)
        for l, lev in self.levels.items():
            m = level == l
            if bool(m.any()):
                out[m] = lev.code[index[m]]
        return out

    def sample(self, points: torch.Tensor, coords: str = "frame") -> torch.Tensor:
        """Trilinear SDF in the deepest hierarchy cell containing each point
        (float32; NaN outside the cube)."""
        level, index, ref = self.locate_deepest(points, coords)
        D, B = self.depth, self.base_level
        out = torch.full(level.shape, float("nan"), dtype=torch.float32, device=level.device)
        ok = level >= 0
        if not bool(ok.any()):
            return out
        lv, idx, r = level[ok], index[ok], ref[ok].clamp(0.0, 1.0)
        code = torch.where(lv > B, self._codes_at(lv, idx), idx)
        s = torch.ones_like(lv) << (D - lv)
        anchor = node_key(morton_decode(code) * s.unsqueeze(1), D)
        off = _offset_keys(_CORNERS, D, level.device)
        keys = anchor.unsqueeze(1) + s.unsqueeze(1) * off.unsqueeze(0)
        v = self.sdf_at_keys(keys.reshape(-1)).double().reshape(-1, 8)
        x, y, z = r[:, 0], r[:, 1], r[:, 2]
        w = torch.stack(
            [
                (1 - x) * (1 - y) * (1 - z),
                x * (1 - y) * (1 - z),
                x * y * (1 - z),
                (1 - x) * y * (1 - z),
                (1 - x) * (1 - y) * z,
                x * (1 - y) * z,
                x * y * z,
                (1 - x) * y * z,
            ],
            dim=1,
        )
        out[ok] = (w * v).sum(dim=1).float()
        return out

    # ------------------------------------------------------------------
    # classification
    # ------------------------------------------------------------------
    def classify(self, epsilon: Optional[float], sdf_clamp: Optional[float] = None) -> "HierarchicalOctree":
        """Recompute ``cls`` for a phase-field width ``epsilon``.

        Bits: ``IN``/``OUT`` all corners inside (s <= 0) / outside (s > 0);
        ``CROSS`` corner signs differ; ``BAND`` CROSS or min |s| below
        ``BAND_FACTOR * epsilon`` plus half the cell diagonal (the cell can
        meet phi's band; methodology section 5); ``SUBSIGN`` corners agree but
        a descendant crosses (thin walls); ``TRUNC`` a corner sits at the SDF
        source's clamp.  In place; returns ``self``.
        """
        self.epsilon = epsilon
        if sdf_clamp is not None:
            self.sdf_clamp = sdf_clamp
        D = self.depth
        for l, lev in self.levels.items():
            vals = self.sdf_at_keys(_corner_keys(lev.code, l, D).reshape(-1)).float().reshape(-1, 8)
            lev.cls = self._classes(vals, l)
        self._propagate_subsign()
        self._implicit = {}
        return self

    # ------------------------------------------------------------------
    # dense round trip
    # ------------------------------------------------------------------
    def leaves(self):
        """``(codes, levels)`` of the hierarchy leaves (C1a's leaf format)."""
        D, B = self.depth, self.base_level
        base = self.level(B)
        codes = [base.code[base.is_leaf]]
        lvls = [torch.full_like(codes[0], B)]
        for l, lev in self.levels.items():
            c = lev.code[lev.is_leaf]
            codes.append(c)
            lvls.append(torch.full_like(c, l))
        return torch.cat(codes), torch.cat(lvls)

    def to_dense(self):
        """Today's ``(grid_sdf, existing_anchors)``.

        ``existing_anchors`` comes from the leaves.  ``grid_sdf`` is exact at
        every cell corner; at the other lattice points it repeats the
        extractor's nearest-neighbour fill.  With ``extraction`` parameters it
        re-runs the extractor's refinement on the hierarchy (bit-identical);
        without them the fill assumes every cell was created at its own
        level's step (bit-identical whenever that holds).
        """
        anchors = self._dense_anchors()
        if self.extraction is not None:
            grid, rep_anchors = self._replay_extraction()
            if not torch.equal(rep_anchors, anchors):
                raise RuntimeError(
                    "replaying the extraction does not reproduce the hierarchy's leaves; "
                    "the extraction parameters do not match this hierarchy"
                )
            return grid, anchors
        return self._dense_fill(), anchors

    def _dense_anchors(self):
        D = self.depth
        N = 1 << D
        codes, lv = self.leaves()
        out = torch.zeros((N, N, N), dtype=torch.int8, device=self.device)
        a = morton_decode(codes) << (D - lv).unsqueeze(1)
        out[a[:, 0], a[:, 1], a[:, 2]] = lv.to(torch.int8)
        return out

    def _node_first_level(self):
        """Coarsest level at which each table node is a cell corner."""
        D, B = self.depth, self.base_level
        first = torch.full(self.nkey.keys.shape, 127, dtype=torch.int8, device=self.device)
        for l in range(D, B, -1):
            lev = self.levels[l]
            idx = self.nkey.find(_corner_keys(lev.code, l, D).reshape(-1))
            first[idx[idx >= 0]] = l
        return first

    def _dense_fill(self):
        D, B = self.depth, self.base_level
        grid = self.base_sdf.to(self.dense_dtype)
        first = self._node_first_level()
        ijk = key_to_ijk(self.nkey.keys, D)
        vals = self.nsdf.to(self.dense_dtype)
        for l in range(B + 1, D + 1):
            n = 1 << l
            idx = torch.arange(n + 1, device=grid.device) // 2
            grid = grid[idx][:, idx][:, :, idx]
            m = first == l
            p = ijk[m] >> (D - l)
            grid[p[:, 0], p[:, 1], p[:, 2]] = vals[m]
        return grid.contiguous()

    def _replay_extraction(self):
        from src.triposg_wrapper.hierarchical_extraction import hierarchical_extraction

        ex = self.extraction
        D, B = self.depth, self.base_level
        bounds = ex.get("bounds", (-1.0, -1.0, -1.0, 1.0, 1.0, 1.0))
        if isinstance(bounds, (int, float)):
            bounds = [-bounds] * 3 + [bounds] * 3
        lo = torch.tensor([float(v) for v in bounds[:3]], dtype=torch.float64, device=self.device)
        hi = torch.tensor([float(v) for v in bounds[3:6]], dtype=torch.float64, device=self.device)
        N = 1 << D
        dense_dtype = self.dense_dtype
        misses = []

        def lookup(x):
            u = (x.reshape(-1, 3).to(torch.float64) - lo) / (hi - lo) * N
            ijk = torch.round(u).long()
            keys = node_key(ijk.clamp(0, N), D)
            v, found = self.sdf_at_keys(keys, return_found=True)
            flags = self.node_flags_at_keys(keys)
            bad = ~found | ((flags & EXACT) == 0)
            if bool(bad.any()):
                misses.append(int(bad.sum()))
            return v.to(dense_dtype).reshape(1, -1, 1)

        grid, anchors = hierarchical_extraction(
            geometric_func=lookup,
            bounds=list(bounds),
            init_octree_depth=B,
            octree_depth=D,
            device=self.device,
            must_query_positions=ex.get("must_query_positions"),
            sdf_truncation=float(ex.get("sdf_truncation", 0.01)),
        )
        if misses:
            raise RuntimeError(f"replay queried {sum(misses)} nodes that the hierarchy does not hold exactly")
        return grid.to(dense_dtype), anchors

    # ------------------------------------------------------------------
    # growth beyond the extractor's envelope
    # ------------------------------------------------------------------
    def ensure_level(
        self,
        region,
        level: int,
        policy: str = "forbid",
        *,
        epsilon: Optional[float] = None,
        margin: Optional[float] = None,
        sdf_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> int:
        """Make every level-``level`` cell that meets ``region`` exist.

        ``region`` is a box ``(lo, hi)`` in frame coordinates, a ``[P, 3]``
        point tensor (frame coordinates; the cells containing the points), or
        a dict ``{"codes": LongTensor, "level": l}`` of cells (their level-
        ``level`` descendants).  Missing cells are created with their
        complete sibling groups and all their ancestors.

        Policies:
          * ``"forbid"`` (default): raise ``MissingCellsError`` if a cell is
            missing;
          * ``"interp_far"``: new nodes get the trilinear value of the split
            cell's corners, flagged ``INTERP``.  Allowed only where the split
            cell's smallest corner |s| minus its diagonal exceeds
            ``BAND_FACTOR * epsilon + margin`` (default margin: one finest
            diagonal), so phi is 0 or 1 there whatever the true SDF is
            (|s| is 1-Lipschitz); otherwise raises ``MissingCellsError``;
          * ``"query"``: new nodes are evaluated by ``sdf_fn(positions [K, 3]
            float32 in frame coordinates) -> [K]`` and flagged ``EXACT``.
            Which source may be queried is open question Q2; the caller
            decides.

        Returns the number of cells created.
        """
        if policy not in ("forbid", "interp_far", "query"):
            raise ValueError(f"unknown policy {policy!r}")
        D, B = self.depth, self.base_level
        level = int(level)
        if not 0 <= level <= D:
            raise ValueError(f"level {level} outside [0, {D}]")
        want = self._region_cells(region, level)
        if want.numel() == 0 or level <= B:
            return 0
        # walk down from the base: at each level l < level, the ancestors of
        # the wanted cells must be split
        created = 0
        for l in range(B, level):
            anc = torch.unique(want >> (3 * (level - l)))
            idx = self.find_cells(anc, l)
            if bool((idx < 0).any()):  # cannot happen: ancestors were created above
                raise RuntimeError("internal error: missing ancestor")
            lev = self.level(l)
            unsplit = anc[lev.child0[idx] < 0]
            if unsplit.numel() == 0:
                continue
            if policy == "forbid":
                raise MissingCellsError(
                    f"{unsplit.numel()} level-{l} cells would have to be split to reach level {level}"
                )
            self._split(unsplit, l, policy, epsilon, margin, sdf_fn)
            created += 8 * int(unsplit.numel())
        return created

    def _region_cells(self, region, level):
        D = self.depth
        device = self.device
        if isinstance(region, dict):
            codes = torch.as_tensor(region["codes"], device=device).long()
            rl = int(region["level"])
            if rl >= level:
                return torch.unique(codes >> (3 * (rl - level)))
            k = level - rl
            sub = torch.arange(8**k, device=device, dtype=torch.long)
            return torch.unique((codes.unsqueeze(1) << (3 * k)) | sub.unsqueeze(0)).reshape(-1)
        if isinstance(region, torch.Tensor) and region.ndim == 2 and region.shape[1] == 3:
            u = self.frame.to_lattice(region.to(device))
            n = 1 << level
            cell = torch.floor(u / (1 << (D - level))).clamp(0, n - 1).long()
            return torch.unique(morton_encode(cell, level))
        lo, hi = region
        lo = torch.as_tensor(lo, dtype=torch.float64, device=device).reshape(3)
        hi = torch.as_tensor(hi, dtype=torch.float64, device=device).reshape(3)
        s = 1 << (D - level)
        n = 1 << level
        a = torch.floor(self.frame.to_lattice(lo.unsqueeze(0))[0] / s).clamp(0, n - 1).long()
        b = torch.floor(self.frame.to_lattice(hi.unsqueeze(0))[0] / s).clamp(0, n - 1).long()
        rng = [torch.arange(int(a[i]), int(b[i]) + 1, device=device) for i in range(3)]
        g = torch.stack(torch.meshgrid(*rng, indexing="ij"), dim=-1).reshape(-1, 3)
        return torch.unique(morton_encode(g, level))

    def _split(self, codes, l, policy, epsilon, margin, sdf_fn):
        """Split hierarchy leaves ``codes`` at level ``l`` (sorted, unique)."""
        D, B = self.depth, self.base_level
        device = self.device
        corner_keys = _corner_keys(codes, l, D)
        cvals = self.sdf_at_keys(corner_keys.reshape(-1)).float().reshape(-1, 8)
        if bool(torch.isnan(cvals).any()):
            raise RuntimeError("a cell to split has a corner without an SDF value")
        k27 = _child_lattice_keys(codes, l, D)
        if policy == "interp_far":
            if epsilon is None:
                epsilon = self.epsilon
            if epsilon is None:
                raise ValueError('policy "interp_far" needs epsilon')
            h_fine = max(self.frame.spacing)
            m = math.sqrt(3.0) * h_fine if margin is None else float(margin)
            diag = 2.0 * self._half_diag(l)
            far = cvals.abs().min(dim=1).values - diag > BAND_FACTOR * float(epsilon) + m
            if not bool(far.all()):
                raise MissingCellsError(
                    f"{int((~far).sum())} level-{l} cells are too close to the surface for "
                    '"interp_far" (they need new SDF queries)'
                )
        elif sdf_fn is None:
            raise ValueError('policy "query" needs sdf_fn')
        # the table holds every corner of cells finer than B, so all 27
        # child-lattice nodes must be in it afterwards; present ones keep
        # their value, base-lattice ones take the base value (EXACT)
        kflat = k27.reshape(-1)
        add = ~self.nkey.isin(kflat)
        nk, inv = torch.unique(kflat[add], return_inverse=True)
        nv = torch.zeros(nk.shape, dtype=torch.float32, device=device)
        nf = torch.full(nk.shape, INTERP if policy == "interp_far" else EXACT, dtype=torch.uint8, device=device)
        ob = _on_base_lattice(key_to_ijk(nk, D), D, B)
        if bool(ob.any()):
            nv[ob] = self.sdf_at_keys(nk[ob]).float()
            nf[ob] = EXACT
        new = ~ob
        if bool(new.any()):
            if policy == "interp_far":
                v27 = _trilinear_27(cvals).reshape(-1)
                tmp = torch.zeros(nk.shape, dtype=torch.float32, device=device)
                tmp[inv] = v27[add]
                nv[new] = tmp[new]
            else:
                pos = self.frame.key_positions(nk[new]).to(torch.float32)
                nv[new] = torch.as_tensor(sdf_fn(pos), device=device).reshape(-1).float()
        self._insert_nodes(nk, nv.to(self.nsdf.dtype), nf)
        # new cells at level l+1; links, classes and eta are rebuilt
        children = ((codes.unsqueeze(1) << 3) | torch.arange(8, device=device).unsqueeze(0)).reshape(-1)
        lc = {ll: lev.code for ll, lev in self.levels.items()}
        old = lc.get(l + 1)
        lc[l + 1] = children if old is None else torch.cat([old, children]).sort().values

        def corner_vals(code, lvl):
            return self.sdf_at_keys(_corner_keys(code, lvl, D).reshape(-1)).float().reshape(-1, 8)

        self._build_levels(lc, corner_vals)

    def _insert_nodes(self, keys, vals, flags):
        if keys.numel() == 0:
            return
        allk = torch.cat([self.nkey.keys, keys])
        order = torch.argsort(allk)
        self.nkey = SortedKeySet(allk[order], assume_sorted=False)
        self.nsdf = torch.cat([self.nsdf, vals])[order]
        self.nflag = torch.cat([self.nflag, flags])[order]


def _on_base_lattice(ijk, depth, base_level):
    s = 1 << (depth - base_level)
    if ijk.numel() == 0:
        return torch.zeros(ijk.shape[:1], dtype=torch.bool, device=ijk.device)
    return (ijk % s == 0).all(dim=-1)
