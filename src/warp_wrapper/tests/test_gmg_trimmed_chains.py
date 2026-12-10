"""Stage gmgd2: GMG family merges on trimmed cuts keep masters off slaves.

On a trimmed cut (holes), 26-neighbour 2:1 balance of the leaves does not
imply that no hanging master is a slave.  The chain is three leaves A, B, C
of levels k, k+1, k+2, each touching only one-level neighbours: a corner p
of B is an edge midpoint of A (p is a slave of A), and C hangs on the edge of
B through p (p is a master of C's hanging node).  On a covering cut, C's
parent contains that edge, so the leaves next to p inside it are level k+2
and touch A, which balance forbids; in a hole they are missing.

The fine trimmed meshes have no chain (they are trims or clips of balanced
covering cuts), but dev's family merge could make one: a partial family merges into
A when no leaf two levels finer touches A, and the trimmed D-2 sphere and
the rotated twist box then failed in ``slave_expansion`` ("a hanging master
is itself a slave"), so GMG fell back to AMGX.  ``coarsen_families`` now
undoes the merges that make a chain (``gmg._parents_in_chains``), the
coarse end A first; on cuts where dev's merge makes no chain the hierarchy
is unchanged (``test_gmg_setup.py``).

CPU only:

    conda activate mechfoundry-warp117
    cd src/warp_wrapper
    CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_gmg_trimmed_chains.py -q
"""

import math
import sys
from pathlib import Path

import pytest
import torch
import warp as wp

TESTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = TESTS_DIR.parent
for p in (str(ROOT_DIR), str(TESTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

wp.config.log_level = wp.LOG_WARNING

import core.gmg as gm  # noqa: E402
from core.gmg import (  # noqa: E402
    GMGHierarchy,
    GMGOptions,
    coarsen_families,
    family_prolongation_triplets,
    slave_expansion,
    solve_gmg,
)
from core.octree_cut import OctreeCut, check_cut_invariants, leaves_to_mesh  # noqa: E402
from core.octree_keys import LatticeFrame, morton_decode, morton_encode, node_key  # noqa: E402
from gmg_box_problem import _box_cells, _refine, balance_leaves, box_system  # noqa: E402

DEV = "cpu"

# The minimal chain (depth 4, reduced from the trimmed D-2 sphere at depth
# 7 by greedy leaf removal): anchors in finest cells, levels.
#   level 2 [4, 0, 12]  -> its family merges into A = level 1 [0, 0, 8]
#   level 3 [10, 2, 6]  -> its family merges into B = level 2 [8, 0, 4]
#   level 3 [10, 4, 6]  =  C (its merge is blocked by the level-4 leaf)
#   level 4 [12, 8, 3]
# A and B share the edge x = 8, z = 8; B's corner p = (8, 4, 8) is the
# midpoint of A's edge, C's corner (10, 4, 8) the midpoint of B's edge
# from p.
MIN_DEPTH = 4
MIN_ANCHORS = [[4, 0, 12], [10, 2, 6], [10, 4, 6], [12, 8, 3]]
MIN_LEVELS = [2, 3, 3, 4]


def _leaves(anchors, levels, depth):
    a = torch.tensor(anchors, dtype=torch.long)
    lv = torch.tensor(levels, dtype=torch.long)
    codes = torch.stack([morton_encode((x >> (depth - int(l))).unsqueeze(0), int(l))[0] for x, l in zip(a, lv)])
    return codes, lv


def _minimal_cut():
    codes, lv = _leaves(MIN_ANCHORS, MIN_LEVELS, MIN_DEPTH)
    return leaves_to_mesh(codes, lv, MIN_DEPTH, LatticeFrame.centered_cube(1.0, MIN_DEPTH))


def _anchors(codes, levels, depth):
    return (morton_decode(codes) << (depth - levels.long()).unsqueeze(1)).tolist()


def _dev_merge(cut):
    """``coarsen_families`` with dev's merge set (no chain check)."""
    saved = gm._parents_in_chains
    gm._parents_in_chains = lambda *a: None
    try:
        return coarsen_families(cut)
    finally:
        gm._parents_in_chains = saved


def test_minimal_mesh_is_a_trim_of_a_balanced_cover():
    """The four leaves are leaves of a 2:1-balanced covering cut, and the
    mesh they make satisfies every invariant."""
    codes, lv = _leaves(MIN_ANCHORS, MIN_LEVELS, MIN_DEPTH)
    c, l = _box_cells(1, (1.0, 1.0, 1.0), DEV)
    for _ in range(MIN_DEPTH):
        anc = torch.zeros(c.numel(), dtype=torch.bool)
        for ct, lt in zip(codes.tolist(), lv.tolist()):
            anc |= (l < lt) & ((ct >> (3 * (lt - l))) == c)
        if not bool(anc.any()):
            break
        c, l = _refine(c, l, anc)
    c, l = balance_leaves(c, l, MIN_DEPTH)
    cover = set(zip(c.tolist(), l.tolist()))
    assert set(zip(codes.tolist(), lv.tolist())) <= cover
    rep = check_cut_invariants(_minimal_cut(), require_coverage=False)
    assert rep.ok and rep.balance_violations == 0, rep


def test_dev_family_merge_makes_a_chain_on_the_minimal_mesh():
    """Dev's merge keeps vertex balance but makes p = (8, 4, 8) a master
    and a slave."""
    G, parents = _dev_merge(_minimal_cut())
    assert sorted(_anchors(parents[0], parents[1], MIN_DEPTH)) == [[0, 0, 8], [8, 0, 4], [12, 8, 2]]
    rep = check_cut_invariants(G, require_coverage=False)
    assert rep.balance_violations == 0 and rep.master_is_slave.numel() == 1, rep
    with pytest.raises(ValueError, match="hanging master is itself a slave"):
        slave_expansion(G)
    p = int(G.node_keyset.find(node_key(torch.tensor([[8, 4, 8]]), MIN_DEPTH))[0])
    eh = G.edge_hanging.long()
    assert p >= 0 and bool((eh[:, 0] == p).any()) and bool((eh[:, 1:] == p).any())


def test_family_merge_undoes_the_coarse_end_of_the_chain():
    """``coarsen_families`` keeps A's family, merges the others, and its
    prolongation is the coarse basis at the fine nodes."""
    import test_gmg as tg

    F = _minimal_cut()
    G, parents = coarsen_families(F)
    assert sorted(_anchors(parents[0], parents[1], MIN_DEPTH)) == [[8, 0, 4], [12, 8, 2]]
    rep = check_cut_invariants(G, require_coverage=False)
    assert rep.ok and rep.balance_violations == 0, rep
    r, c, w = family_prolongation_triplets(F, G, parents)
    P = torch.zeros(F.n_nodes, G.n_nodes, dtype=torch.float64)
    P[r, c] = w
    is_slave_f, _, _, _ = slave_expansion(F)
    diff = (P - tg._dense_basis_prolongation(F, G))[~is_slave_f].abs().max().item()
    assert diff < 1e-14, diff


def _rotated_twist_d5(clip=False):
    """The trimmed D-2 twist box of the I1 study (rotated 45 degrees about
    x, depth 5, band at level 3 except near the clamped and twisted faces),
    trimmed by ``trim_exterior``'s nodal rule as ``gmg_backend`` sees it.
    ``clip``: first clipped to ``x <= 0.146`` by ``clip_octree_to_bbox``
    (hanging rows recomputed since fixes3), off the coarse lattice."""
    from core.nitsche_field import NitscheNeoHookean
    from core.remeshing import clip_octree_to_bbox
    from graded_band_mesh import box_sdf, graded_band_mesh

    depth, hs, dl = 5, 0.75, 2.25
    a = math.pi / 4
    R = torch.tensor([[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]],
                     dtype=torch.float64)

    def level(p):
        zloc = (p.to(torch.float64) @ R)[:, 2]
        return torch.where(zloc.abs() > hs - 0.25, depth, depth - 2).long()

    octree, _ = graded_band_mesh(box_sdf((hs, hs, hs), rot=R.numpy()), depth, 3, level, domain_length=dl)
    if clip:
        octree = clip_octree_to_bbox(octree, torch.tensor([-dl, -dl, -dl]), torch.tensor([0.13 * dl / 2, dl, dl]))
    NitscheNeoHookean._trim_exterior_elements(octree, 0.5 * dl / 2**depth, DEV, 1e-3)
    return OctreeCut.from_octree_dict(octree)


@pytest.fixture(scope="module", params=["trim", "clip_trim"])
def twist_cut(request):
    return _rotated_twist_d5(clip=request.param == "clip_trim")


def test_trimmed_twist_d2_fails_with_dev_merge(twist_cut):
    """The study mesh that fell back to AMGX (and its clipped version):
    valid, but dev's merges make a chain on a coarse level."""
    rep = check_cut_invariants(twist_cut, require_coverage=False)
    assert rep.ok and rep.balance_violations == 0, rep
    saved = gm._parents_in_chains
    gm._parents_in_chains = lambda *a: None
    try:
        with pytest.raises(ValueError, match="hanging master is itself a slave"):
            GMGHierarchy(GMGOptions(), device=DEV).setup_topology(
                twist_cut, torch.ones(twist_cut.n_nodes, 3, dtype=torch.bool))
    finally:
        gm._parents_in_chains = saved


def test_trimmed_twist_d2_hierarchy_and_pcg(twist_cut):
    s = box_system(twist_cut, device=DEV, fixed_face="xmin")
    h = GMGHierarchy(GMGOptions(), device=DEV)
    h.setup_topology(twist_cut, s["free"])
    assert len(h.levels) >= 3 and all(lev.coarsened_by == "family" for lev in h.levels[1:])
    for lev in h.levels[1:]:
        rep = check_cut_invariants(lev.cut, require_coverage=False)
        assert rep.ok and rep.balance_violations == 0, rep.summary()
    h.update_values(s["K"])
    x, its, res = solve_gmg(s["K"], s["b"], h, tol=1e-8, maxiter=200)
    assert res < 2e-8 and its <= 60, (its, res)
