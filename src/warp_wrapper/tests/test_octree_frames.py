"""Producers record the lattice frame of their nodes (stage C1b).

``trimesh_to_octree``, ``remesh_to_octree``, ``latent2octree`` and
``build_initial_octree_from_trimesh`` write a ``frame`` entry (a plain dict:
origin, spacing, depth, domain_length), and ``scale_octree_nodes_to_physical``
maps it with the nodes, so later stages read the frame instead of inferring
it.  The entry is additive; every other entry is unchanged.

CPU only.

    cd src/warp_wrapper && CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_octree_frames.py -q
"""

import sys
import types
from pathlib import Path

import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent  # src/warp_wrapper
TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROOT_DIR.parent.parent
for p in (ROOT_DIR, TESTS_DIR, REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core.octree_cut import OctreeCut, exact_node_positions  # noqa: E402
from core.octree_keys import LatticeFrame, keys_from_positions  # noqa: E402

import test_octree_cut_legacy_parity as C1A  # noqa: E402


def _remeshing():
    """Import core.remeshing.  The release tree has no src/dependency; the
    only symbol taken from it on this path (TripoSG's simplify_mesh) is
    stubbed when it is missing."""
    try:
        import src.dependency.TripoSG.scripts.inference_triposg  # noqa: F401
    except Exception:  # noqa: BLE001
        import src  # noqa: F401

        names = ["src.dependency", "src.dependency.TripoSG", "src.dependency.TripoSG.scripts"]
        for n in names:
            m = sys.modules.get(n) or types.ModuleType(n)
            m.__path__ = []
            sys.modules[n] = m
        leaf = types.ModuleType("src.dependency.TripoSG.scripts.inference_triposg")
        leaf.simplify_mesh = lambda *a, **k: None
        sys.modules[leaf.__name__] = leaf
    from src.warp_wrapper.core import remeshing

    return remeshing


@pytest.mark.parametrize("L,depth", [(2.0, 5), (1.16, 8), (0.3, 6)])
def test_frame_dict_matches_lattice_frame(L, depth):
    utils, _ = C1A._modules()
    assert utils.octree_frame_dict(L, depth) == LatticeFrame.centered_cube(L, depth).to_dict()


def test_trimesh_to_octree_records_frame():
    _, ts = C1A._modules()
    mesh, half = C1A._mesh("torus")
    d = ts.trimesh_to_octree(mesh, (-half,) * 3 + (half,) * 3, 4, 6, 2 * half, "cpu")
    assert d["frame"] == LatticeFrame.centered_cube(2 * half, 6).to_dict()
    cut = OctreeCut.from_octree_dict(d)
    assert cut.frame_source == "dict"
    ref = OctreeCut.from_octree_dict({k: v for k, v in d.items() if k not in ("frame", "octree_depth")})
    assert torch.equal(cut.node_keys, ref.node_keys)


def test_remesh_scale_and_clip_keep_frame():
    rm = _remeshing()

    def geo(x):
        p = x.reshape(-1, 3).float()
        return (p.norm(dim=1) - 0.6).reshape(1, -1, 1)

    d = rm.remesh_to_octree(geo, 3, 6, domain_length=2.0, device="cpu", sdf_truncation=0.05)
    assert d["frame"] == LatticeFrame.centered_cube(2.0, 6).to_dict()
    axis = torch.tensor([0.7, 0.7, 0.7], dtype=torch.float64)
    gmin = torch.tensor([-0.3, 0.1, 0.25], dtype=torch.float64)
    phys = rm.scale_octree_nodes_to_physical(d, axis, gmin)
    fr = LatticeFrame.from_dict(phys["frame"])
    assert fr == LatticeFrame.centered_cube(2.0, 6).scaled(axis, gmin)
    keys = keys_from_positions(phys["nodes"], fr, tol=1e-9)
    assert torch.equal(keys, keys_from_positions(d["nodes"], LatticeFrame.from_dict(d["frame"]), tol=1e-9))
    # C1d: physical nodes are the frame's exact float64 positions
    assert phys["nodes"].dtype == torch.float64
    assert torch.equal(phys["nodes"], fr.key_positions(keys))
    lo = phys["nodes"].min(0).values + 0.2
    hi = phys["nodes"].max(0).values - 0.3
    clipped = rm.clip_octree_to_bbox(phys, lo.tolist(), hi.tolist())
    assert clipped["nodes"].shape[0] < phys["nodes"].shape[0]
    assert clipped["frame"] == phys["frame"]
    cut = OctreeCut.from_octree_dict(clipped)
    assert cut.frame_source == "dict"
    # without the entry the clipped mesh's frame is only known up to a shift
    no_frame = {k: v for k, v in clipped.items() if k != "frame"}
    assert OctreeCut.from_octree_dict(no_frame).frame_source == "inferred"


def test_exact_node_positions():
    """C1d: float64 geometry from the keys, not widened float32."""
    _, ts = C1A._modules()
    mesh, half = C1A._mesh("bunny")
    L = 2 * half
    d = ts.trimesh_to_octree(mesh, (-half,) * 3 + (half,) * 3, 4, 5, L, "cpu")
    fr = LatticeFrame.from_dict(d["frame"])
    keys = keys_from_positions(d["nodes"], fr)
    exact = exact_node_positions(d)
    assert exact.dtype == torch.float64
    assert torch.equal(exact, fr.key_positions(keys))
    # nodes store the exact positions rounded once
    assert torch.equal(exact.float(), d["nodes"])
    # widening float32 would carry its rounding error into the float64 mesh
    assert float((d["nodes"].double() - exact).abs().max()) > 0
    # the domain_length entry alone gives the same frame
    base = {"nodes": d["nodes"], "elements": d["elements"]}
    assert torch.equal(exact_node_positions(dict(base, domain_length=L)), exact)
    # no frame, or a frame that does not fit: None (the caller widens)
    assert exact_node_positions(base) is None
    moved = dict(base, frame=d["frame"], nodes=d["nodes"] + 0.3 * fr.spacing[0])
    assert exact_node_positions(moved) is None
