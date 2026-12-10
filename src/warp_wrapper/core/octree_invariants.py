"""Hanging-node invariants of an octree hex mesh (``check_octree_invariants``).

``condense_bsr_inplace`` (condensation.py) computes CᵀKC in place in two
passes.  That is exact only if no master is itself a slave: a slave row or
column is read while master rows and columns are written, so a master that is
also a slave would be read after it had been changed (and its own masters would
never receive its share).  Nothing produced that guarantee explicitly; it
follows from the extractor's 26-neighbour 2:1 balance.  This module checks it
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
"""

from __future__ import annotations

import dataclasses
import time
import warnings

import numpy as np
import torch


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
