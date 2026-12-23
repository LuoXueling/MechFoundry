"""condense_bsr_inplace against a dense CᵀKC on hanging-node octrees.

``condense_bsr_inplace`` (core/condensation.py) redistributes slave rows and
columns onto their masters in two in-place passes over the BSR values.  It had
no test.  Here K is assembled on small 2:1-balanced octrees with edge and face
hanging nodes, extended with the production ``extend_bsr_pattern`` /
``scatter_to_extended`` when the condensation needs blocks K lacks, condensed in
place, and compared with Cᵀ K C computed densely in float64 from the same K.

Only the rows and columns of non-slave nodes are compared: slave rows and
columns keep stale values after condensation and are removed by the Dirichlet
projection that follows it in ``AbstractField.step`` (slaves are in the BC
mask).  Acceptance (page, phase P0): 1e-12 relative in double, 1e-5 in single.

Two kinds of K: random symmetric element matrices (every entry generic, so a
wrong weight or a missed block cannot cancel), and Warp FEM's own assembly of
an elasticity bilinear form on the octree ``Hexmesh`` (the real pattern and
block layout ``step`` sees).  Runs on the CPU device; with CUDA, also on the GPU
(atomic additions in another order).
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch  # noqa: E402
import warp as wp  # noqa: E402
import warp.fem as fem  # noqa: E402

import core  # noqa: E402,F401  (wp.init and module load)
from core.condensation import (  # noqa: E402
    condense_bsr_inplace,
    extend_bsr_pattern,
    scatter_to_extended,
)
from tests import harness  # noqa: E402


@fem.integrand
def _elastic_form(s: fem.Sample, u: fem.Field, v: fem.Field):
    return wp.ddot(fem.D(u, s), fem.D(v, s)) + fem.div(u, s) * fem.div(v, s)


# (depth, base level, refine points in finest-cell coordinates)
MESHES = {
    # one corner refined twice: edge and face slaves on two levels
    "corner_d3": (3, 1, [(0, 0, 0)]),
    # an interior cluster plus a far corner: slaves on faces from both sides
    "two_sites_d4": (4, 2, [(7, 8, 7), (15, 15, 0)]),
}

TOL = {"f64": 1e-12, "f32": 1e-5}


def _devices():
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append(pytest.param("cuda", marks=pytest.mark.gpu))
    return devs


def _octree(name, device):
    depth, base, pts = MESHES[name]
    cell = harness.balanced_cell_tensor(depth, base, pts)
    return harness.octree_from_levels(cell, device=device)


def _random_K(octree, scalar, device, seed=0):
    """Sum of random symmetric 24x24 element matrices, as BSR (3x3 blocks)."""
    from warp.sparse import bsr_set_from_triplets, bsr_zeros

    rng = np.random.default_rng(seed)
    elems = octree["elements"].cpu().numpy().astype(np.int64)
    n = int(octree["nodes"].shape[0])
    M = elems.shape[0]
    A = rng.standard_normal((M, 24, 24))
    Ke = A + A.transpose(0, 2, 1)
    blocks = Ke.reshape(M, 8, 3, 8, 3).transpose(0, 1, 3, 2, 4).reshape(-1, 3, 3)
    rows = np.repeat(elems, 8, axis=1).reshape(-1)
    cols = np.tile(elems, (1, 8)).reshape(-1)
    np_dtype = np.float64 if scalar == wp.float64 else np.float32
    block_type = wp.types.matrix(shape=(3, 3), dtype=scalar)
    K = bsr_zeros(n, n, block_type, device=device)
    bsr_set_from_triplets(
        K,
        wp.array(rows.astype(np.int32), dtype=wp.int32, device=device),
        wp.array(cols.astype(np.int32), dtype=wp.int32, device=device),
        wp.array(blocks.astype(np_dtype), dtype=block_type, device=device),
    )
    return K


def _fem_K(octree, scalar, device):
    """Warp FEM assembly of an elasticity form on the octree Hexmesh."""
    vec = wp.vec3d if scalar == wp.float64 else wp.vec3
    tdtype = torch.float64 if scalar == wp.float64 else torch.float32
    with wp.ScopedDevice(device):
        nodes = octree["nodes"].to(dtype=tdtype, device=device).contiguous()
        elems = octree["elements"].to(dtype=torch.int32, device=device).contiguous()
        geo = fem.Hexmesh(
            hex_vertex_indices=wp.from_torch(elems, dtype=wp.int32),
            positions=wp.from_torch(nodes, dtype=vec),
        )
        space = fem.make_polynomial_space(geo, degree=1, dtype=vec)
        domain = fem.Cells(geometry=geo)
        u = fem.make_trial(space=space, domain=domain)
        v = fem.make_test(space=space, domain=domain)
        return fem.integrate(
            _elastic_form, fields={"u": u, "v": v}, output_dtype=scalar
        )


def _condensed_vs_dense(octree, K, device):
    groups, affine = harness.constraint_groups(octree, device=device)
    assert groups, "mesh has no hanging nodes"
    n = int(octree["nodes"].shape[0])
    dense_K = harness.bsr_to_dense(K)
    P = harness.prolongation_dense(n, affine)
    ref = P.T @ dense_K @ P

    K_ext, mapping, nnz_std = extend_bsr_pattern(K, groups, K.values.dtype, device)
    if mapping is not None:
        scatter_to_extended(K, K_ext, mapping, nnz_std, device)
    condense_bsr_inplace(K_ext, groups, device)
    got = harness.bsr_to_dense(K_ext)

    slaves = np.unique(np.concatenate([s.cpu().numpy() for s, _, _ in affine]))
    keep_nodes = np.setdiff1d(np.arange(n), slaves)
    keep = (keep_nodes[:, None] * 3 + np.arange(3)).reshape(-1)
    diff = np.abs(got[np.ix_(keep, keep)] - ref[np.ix_(keep, keep)]).max()
    scale = np.abs(ref[np.ix_(keep, keep)]).max()
    return diff / scale, mapping is not None, len(slaves)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("precision", ["f64", "f32"])
@pytest.mark.parametrize("mesh", sorted(MESHES))
@pytest.mark.parametrize("kind", ["random", "fem"])
def test_condense_matches_dense(kind, mesh, precision, device):
    scalar = wp.float64 if precision == "f64" else wp.float32
    octree = _octree(mesh, device)
    assert len(octree["edge_hanging"]) > 0 and len(octree["face_hanging"]) > 0
    if kind == "random":
        K = _random_K(octree, scalar, device)
    else:
        K = _fem_K(octree, scalar, device)
    rel, extended, n_slaves = _condensed_vs_dense(octree, K, device)
    assert n_slaves > 0
    assert rel <= TOL[precision], (
        f"{kind}/{mesh}/{precision}/{device}: max rel error {rel:.3e} "
        f"(extended pattern: {extended})"
    )


def test_extended_pattern_is_exercised():
    """At least one mesh needs blocks beyond K's pattern (extend_bsr_pattern)."""
    octree = _octree("two_sites_d4", "cpu")
    K = _random_K(octree, wp.float64, "cpu")
    _, extended, _ = _condensed_vs_dense(octree, K, "cpu")
    assert extended


def test_master_slave_mesh_breaks_inplace_condensation():
    """Why the invariant check exists: with masters that are slaves (a 4:1
    jump, which the extractor never builds) the in-place result is wrong."""
    cell = harness.balanced_cell_tensor(4, 1, [(7, 7, 7)], balance=False)
    octree = harness.octree_from_levels(cell)
    K = _random_K(octree, wp.float64, "cpu")
    rel, _, _ = _condensed_vs_dense(octree, K, "cpu")
    assert rel > 1e-3


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("mesh", sorted(MESHES))
def test_extended_pattern_from_element_sets_equals_search(mesh, device):
    """With ``conn`` (K holds every corner pair of every element, as the
    values-only set-up's ``element_pattern``), ``extend_bsr_pattern`` builds
    the extended pattern from each element's corners and the masters of its
    slave corners.  It equals the search for missing entries bit for bit:
    pattern, scatter map and scattered values."""
    from core.gmg import bsr_to_torch

    octree = _octree(mesh, device)
    groups, _ = harness.constraint_groups(octree, device=device)
    conn = wp.from_torch(octree["elements"].to(dtype=torch.int32, device=device).contiguous(), dtype=wp.int32)
    K = _random_K(octree, wp.float64, device)
    Ks, ms, ns = extend_bsr_pattern(K, groups, K.values.dtype, device)
    Kc, mc, nc = extend_bsr_pattern(K, groups, K.values.dtype, device, conn=conn)
    assert (ms is None) == (mc is None) and ns == nc
    assert ms is not None or mesh != "two_sites_d4"
    if ms is not None:
        assert torch.equal(wp.to_torch(ms), wp.to_torch(mc))
        for a, b in zip(bsr_to_torch(Ks), bsr_to_torch(Kc)):
            assert torch.equal(a, b)
