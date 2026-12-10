"""Unit tests for core/octree_keys.py (stage C1a). CPU only, fast.

Run with:
    conda activate mechfoundry-warp117
    cd src/warp_wrapper && CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_octree_keys.py -q
"""

import sys
from pathlib import Path

import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.octree_keys import (  # noqa: E402
    MAX_DEPTH,
    LatticeFrame,
    SortedKeySet,
    check_hanging_invariants,
    key_to_ijk,
    keys_from_positions,
    morton_decode,
    morton_encode,
    node_key,
    zstart,
)


def test_node_key_roundtrip_and_order():
    g = torch.Generator().manual_seed(0)
    for depth in (1, 5, 8, MAX_DEPTH):
        n = 1 << depth
        ijk = torch.randint(0, n + 1, (2000, 3), generator=g)
        ijk = torch.cat([ijk, torch.tensor([[0, 0, 0], [n, n, n]])])
        k = node_key(ijk, depth)
        assert k.dtype == torch.int64 and int(k.min()) >= 0
        assert torch.equal(key_to_ijk(k, depth), ijk)
        # sorting by key is the order of torch.unique(dim=0)
        u_rows = torch.unique(ijk, dim=0)
        u_keys = torch.unique(k)
        assert torch.equal(key_to_ijk(u_keys, depth), u_rows)


def test_node_key_rejects_too_deep():
    with pytest.raises(ValueError):
        node_key(torch.zeros(1, 3, dtype=torch.long), MAX_DEPTH + 1)


def test_morton_roundtrip_parent_children():
    g = torch.Generator().manual_seed(1)
    for level in (1, 4, 8, MAX_DEPTH):
        c = torch.randint(0, 1 << level, (3000, 3), generator=g)
        code = morton_encode(c, level)
        assert torch.equal(morton_decode(code, level), c)
        assert int(code.max()) < (1 << (3 * level))
        # parent = code >> 3 is the code of the cell at level - 1
        assert torch.equal(code >> 3, morton_encode(c // 2, level - 1))
    # children of a cell: code << 3 | 0..7 in lexicographic (x, y, z) order
    parent = torch.tensor([[3, 5, 6]])
    pc = morton_encode(parent, 3)
    kids = morton_decode((pc << 3) + torch.arange(8), 4)
    want = torch.tensor([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)]) + 2 * parent
    assert torch.equal(kids, want)


def test_zstart_ranges_are_contiguous():
    depth, level = 6, 3
    cells = torch.stack(torch.meshgrid(*[torch.arange(8)] * 3, indexing="ij"), -1).reshape(-1, 3)
    code = morton_encode(cells, level)
    zs = zstart(code, level, depth)
    # every finest descendant of each cell lies in [zs, zs + 8^(D-l))
    s = 1 << (depth - level)
    off = torch.stack(torch.meshgrid(*[torch.arange(s)] * 3, indexing="ij"), -1).reshape(-1, 3)
    fine = (cells[:, None, :] * s + off[None]).reshape(-1, 3)
    fcode = morton_encode(fine, depth).reshape(len(cells), -1)
    assert torch.equal(fcode.min(1).values, zs)
    assert torch.equal(fcode.max(1).values, zs + 8 ** (depth - level) - 1)
    # tensor levels
    assert torch.equal(zstart(code, torch.full_like(code, level), depth), zs)


def test_sorted_key_set():
    a = SortedKeySet(torch.tensor([50, 10, 90, 30]))
    assert len(a) == 4
    assert torch.equal(a.find(torch.tensor([90, 20, 10, 30, 1000])), torch.tensor([2, -1, 1, 3, -1]))
    assert torch.equal(a.isin(torch.tensor([10, 11])), torch.tensor([True, False]))
    assert torch.equal(a.original_keys(), torch.tensor([50, 10, 90, 30]))
    b = SortedKeySet(torch.tensor([30, 40, 90]))
    added, removed, old2new, new2old = a.diff(b)
    assert torch.equal(added, torch.tensor([40]))
    assert torch.equal(removed, torch.tensor([10, 50]))
    assert torch.equal(old2new, torch.tensor([-1, -1, 2, 0]))
    assert torch.equal(new2old, torch.tensor([3, -1, 2]))
    with pytest.raises(ValueError):
        SortedKeySet(torch.tensor([1, 2, 2]))
    e = SortedKeySet(torch.empty(0, dtype=torch.long))
    assert torch.equal(e.find(torch.tensor([3])), torch.tensor([-1]))


def test_lattice_frame_positions_and_keys():
    from src.triposg_wrapper.octree_mesher import centered_positions

    for L, depth in ((2.0, 6), (1.1555035626888275, 8)):
        fr = LatticeFrame.centered_cube(L, depth)
        n = 1 << depth
        ijk = torch.randint(0, n + 1, (500, 3), generator=torch.Generator().manual_seed(2))
        # one formula: sdf2octree's positions are the frame's float64 positions
        assert torch.equal(centered_positions(ijk, L, depth), fr.positions(ijk))
        f32 = fr.positions(ijk).float()  # what sdf2octree stores
        assert torch.equal(keys_from_positions(f32, fr), node_key(ijk, depth))
        # the replaced float32 expression (ijk * h - L/2, rounded three times)
        # differs from the correctly rounded value by at most two float32
        # ulps of L/2 (cancellation near the centre)
        legacy = ijk.float() * (L / (2**depth)) - L / 2
        ulp = torch.finfo(torch.float32).eps * f32.double().abs().clamp(min=L / 2)
        assert bool(((legacy.double() - f32.double()).abs() <= 2 * ulp).all())
        assert float((fr.positions(ijk) - f32.double()).abs().max()) < 1e-7
        legacy = f32
        # physical rescaling (scale_octree_nodes_to_physical)
        sc = torch.tensor([1.5, 0.25, 3.0], dtype=torch.float64)
        gm = torch.tensor([-0.3, 0.1, -1.0], dtype=torch.float64)
        phys = (legacy.double() - gm) * sc
        assert torch.equal(keys_from_positions(phys, fr.scaled(sc, gm)), node_key(ijk, depth))
        assert LatticeFrame.from_dict(fr.to_dict()) == fr
    fr = LatticeFrame.centered_cube(2.0, 4)
    with pytest.raises(ValueError):
        keys_from_positions(torch.tensor([[0.01, 0.0, 0.0]]), fr)  # off lattice
    with pytest.raises(ValueError):
        keys_from_positions(torch.tensor([[1.125, 0.0, 0.0]]), fr)  # outside the cube


def test_check_hanging_invariants():
    eh = torch.tensor([[10, 1, 2], [11, 2, 3]])
    fh = torch.tensor([[12, 1, 2, 3, 4]])
    rep = check_hanging_invariants(eh, fh)
    assert rep.ok and rep.n_edge_rows == 2 and rep.n_face_rows == 1
    # master 11 is also a slave
    bad = check_hanging_invariants(eh, torch.tensor([[12, 1, 2, 3, 11]]))
    assert not bad.ok and bad.master_is_slave.tolist() == [11]
    with pytest.raises(ValueError):
        bad.raise_if_failed()
    # slave with two rows, slave in both tables
    rep = check_hanging_invariants(torch.tensor([[10, 1, 2], [10, 3, 4]]), torch.tensor([[10, 5, 6, 7, 8]]))
    assert rep.multi_row_slaves.tolist() == [10] and rep.slaves_in_both.tolist() == [10]
    assert check_hanging_invariants(None, None).ok
