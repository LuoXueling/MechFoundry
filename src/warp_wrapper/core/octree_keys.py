"""Integer lattice keys for octree nodes and cells (stage C1a).

Every node and cell of a depth-``D`` octree gets a stable int64 identity on
the global cube lattice ``{0..N}^3``, ``N = 2**D``:

* **Node key** ``(i*(N+1) + j)*(N+1) + k`` of the finest-lattice coordinates.
  Sorting by it is lexicographic ``(i, j, k)`` order, which is the node order
  of ``sdf2octree``.  (Implemented in ``triposg_wrapper/octree_mesher.py`` and
  re-exported here, so there is one formula.)
* **Morton code** of a cell at level ``l``: the bits of its level-``l``
  coordinates ``(x, y, z)`` interleaved as ``... x1 y1 z1 x0 y0 z0``.  The
  parent code is ``code >> 3``; the 8 children of a cell are its code ``<< 3``
  plus ``0..7`` in lexicographic ``(x, y, z)`` order; and all finest-level
  descendants of a cell form the contiguous range
  ``[zstart, zstart + 8**(D - l))`` with ``zstart = code << 3*(D - l)``.

``LatticeFrame`` maps lattice coordinates to positions (a per-axis origin and
spacing, so physically rescaled meshes are covered).  ``SortedKeySet`` is the
membership / index structure used everywhere instead of dense tables.

Torch only; no Warp kernels.  Keys support ``D <= MAX_DEPTH`` (20).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.triposg_wrapper.octree_mesher import (  # noqa: E402
    MAX_DEPTH,
    key_to_ijk,
    node_key,
)
from src.triposg_wrapper.hierarchical_extraction import cast_query_points  # noqa: E402

__all__ = [
    "MAX_DEPTH",
    "node_key",
    "key_to_ijk",
    "morton_encode",
    "morton_decode",
    "zstart",
    "SortedKeySet",
    "LatticeFrame",
    "keys_from_positions",
    "InvariantReport",
    "check_hanging_invariants",
    "cast_query_points",
]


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
    (``sdf2octree`` uses the same arithmetic, ``octree_mesher.centered_positions``).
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
# Hanging-node invariants
# ---------------------------------------------------------------------------


@dataclass
class InvariantReport:
    """Result of the hanging-node and octree rule checks.

    ``master_is_slave``: node ids that are a master in some row and a slave in
    another (condensation is wrong on such meshes).  ``multi_row_slaves``:
    slaves with more than one row in one table.  ``slaves_in_both``: slaves
    that appear in both tables.  The optional octree checks are filled by
    ``octree_cut.check_cut_invariants``.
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
        return "InvariantReport(" + ", ".join(parts) + ")"

    def raise_if_failed(self):
        if not self.ok:
            raise ValueError(f"octree invariants violated: {self.summary()}")


def _rows(t, width, device):
    if t is None:
        return torch.empty((0, width), dtype=torch.long, device=device)
    return torch.as_tensor(t, device=device).long().reshape(-1, width)


def check_hanging_invariants(edge_hanging, face_hanging) -> InvariantReport:
    """Check that no master is a slave and every slave has exactly one row.

    Cost O(H log H) with sorted membership tests.  ``None`` or empty tables
    are allowed.
    """
    device = None
    for t in (edge_hanging, face_hanging):
        if isinstance(t, torch.Tensor):
            device = t.device
            break
    eh = _rows(edge_hanging, 3, device)
    fh = _rows(face_hanging, 5, device)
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
    return InvariantReport(
        master_is_slave=master_is_slave,
        multi_row_slaves=multi_rows,
        slaves_in_both=both,
        n_edge_rows=int(eh.shape[0]),
        n_face_rows=int(fh.shape[0]),
    )
