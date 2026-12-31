"""Unit tests for the lattice keys of core/octree_cut.py (stage C1a). CPU only, fast.

Run with:
    conda activate mechfoundry-warp117
    cd src/warp_wrapper && CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_octree_cut_keys.py -q
"""

import sys
from pathlib import Path

import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.octree_cut import (  # noqa: E402
    MAX_DEPTH,
    LatticeFrame,
    SortedKeySet,
    check_hanging_tables,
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
    from core.octree_cut import centered_positions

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


def test_frame_vectors_and_node_ijk_are_cached_exactly():
    """``LatticeFrame._vec`` hands out one tensor per vector and device,
    keyed by the exact bits (an origin of -0.0 keeps its sign), and
    ``OctreeCut.node_ijk`` is kept until ``node_keys`` is replaced or
    changed in place."""
    from core.octree_cut import OctreeCut

    a = LatticeFrame((-0.0, 0.0, 1.0), (0.5, 0.5, 0.5), 3)
    b = LatticeFrame((0.0, 0.0, 1.0), (0.5, 0.5, 0.5), 3)
    va, vb = a._vec(a.origin, "cpu"), b._vec(b.origin, "cpu")
    assert va is a._vec(a.origin, "cpu") and va is not vb
    assert torch.signbit(va).tolist() == [True, False, False]
    assert torch.signbit(vb).tolist() == [False, False, False]
    assert torch.equal(a.positions(torch.zeros(1, 3, dtype=torch.int64)), va.unsqueeze(0))

    depth = 3
    ijk = torch.tensor([[0, 0, 0], [8, 8, 8], [1, 2, 3]])
    z = torch.zeros(0, dtype=torch.int64)
    c = OctreeCut(depth=depth, frame=a, node_keys=node_key(ijk, depth), elements=z.reshape(0, 8),
                  elem_level=z.to(torch.int8), elem_code=z, zorder=z,
                  edge_hanging=z.reshape(0, 3), face_hanging=z.reshape(0, 5))
    first = c.node_ijk
    assert torch.equal(first, ijk) and c.node_ijk is first
    c.node_keys = node_key(ijk[:2], depth)  # replaced
    assert torch.equal(c.node_ijk, ijk[:2])
    c.node_keys[1] = node_key(ijk[2:], depth)[0]  # changed in place
    assert torch.equal(c.node_ijk, ijk[[0, 2]])


def test_check_hanging_tables():
    eh = torch.tensor([[10, 1, 2], [11, 2, 3]])
    fh = torch.tensor([[12, 1, 2, 3, 4]])
    rep = check_hanging_tables(eh, fh)
    assert rep.ok and rep.n_edge_rows == 2 and rep.n_face_rows == 1
    # master 11 is also a slave
    bad = check_hanging_tables(eh, torch.tensor([[12, 1, 2, 3, 11]]))
    assert not bad.ok and bad.master_is_slave.tolist() == [11]
    with pytest.raises(ValueError):
        bad.raise_if_failed()
    # slave with two rows, slave in both tables
    rep = check_hanging_tables(torch.tensor([[10, 1, 2], [10, 3, 4]]), torch.tensor([[10, 5, 6, 7, 8]]))
    assert rep.multi_row_slaves.tolist() == [10] and rep.slaves_in_both.tolist() == [10]
    assert check_hanging_tables(None, None).ok


def test_caches_under_inference_mode():
    """A cut made under ``torch.inference_mode`` (no version counters) still
    gives ``node_ijk`` and ``leaf_keys``; a frame vector or a device table
    first made under it stays usable by autograd afterwards."""
    from core.octree_cut import OctreeCut

    depth = 3
    ijk = torch.tensor([[0, 0, 0], [8, 8, 8], [1, 2, 3]])
    frame = LatticeFrame((0.125, -0.375, 2.0), (0.0625, 0.0625, 0.0625), depth)  # values no other test uses
    with torch.inference_mode():
        z = torch.zeros(0, dtype=torch.int64)
        code = torch.tensor([0, 1], dtype=torch.int64)
        level = torch.tensor([1, 2], dtype=torch.int8)
        c = OctreeCut(depth=depth, frame=frame, node_keys=node_key(ijk, depth), elements=z.reshape(0, 8),
                      elem_level=level, elem_code=code, zorder=z,
                      edge_hanging=z.reshape(0, 3), face_hanging=z.reshape(0, 5))
        frame.positions(ijk)  # first use of the frame's vectors
    assert torch.equal(c.node_ijk, ijk)
    assert torch.equal(c.leaf_keys, (torch.ones_like(code) << (3 * level.long())) | code)
    p = torch.tensor([[0.5, 0.25, 2.5]], dtype=torch.float64, requires_grad=True)
    frame.to_lattice(p).sum().backward()
    assert p.grad is not None


def test_device_tables_made_outside_inference_mode(monkeypatch):
    # nitsche_field's Gauss and trilinear tables (shared per device)
    import core.nitsche_field as nf

    monkeypatch.setattr(nf, "_DEVICE_CONSTANTS", {})
    with torch.inference_mode():
        g = nf._gauss_points(torch.float64, "cpu")
        t = nf._trilinear_interp("cpu")
    assert not torch.is_inference(g) and not torch.is_inference(t)
    assert nf._gauss_points(torch.float64, torch.device("cpu")) is g
