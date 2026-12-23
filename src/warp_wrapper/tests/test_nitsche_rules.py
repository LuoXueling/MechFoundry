"""Tests of the diffuse-Nitsche element rules (core/nitsche_rules.py).

CPU tests (no GPU):
  * Probe C offline: bunny at depth 7, eps = h/8.  Today's phi-band detection
    missed 232 finest elements that the surface crosses with no corner in the
    band; the new rule finds all of them, checked against the SDF sampled
    inside every candidate element.
  * The Gauss-path rule is exact for the trilinear corner interpolant.
  * The key-shared sub-cell builder reproduces the old dense-cache loop.
  * The fem.integrate chunk cap keeps Warp's int32 byte strides valid.
  * Lipschitz estimate, margins and per-element depth.

GPU tests:
  * Patch test: an affine displacement imposed on a tilted planar surface that
    crosses fine and coarse leaves (hanging faces) is reproduced inside.
  * Gauss path with all surface cells finest at the default eps: the rules are
    today's, and the displacement matches the value recorded on main.
  * Capped chunks give the same solution as uncapped ones.

Run with:
    conda activate mechfoundry-warp117
    cd src/warp_wrapper && python -m pytest tests/test_nitsche_rules.py -v
"""

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = ROOT_DIR.parent.parent
for _p in (str(ROOT_DIR), str(REPO_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import warp as wp  # noqa: E402

wp.init()

from core import nitsche_rules as nf  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")

try:
    import trimesh  # noqa: F401
    from src.triposg_wrapper import trimesh_sdf

    HAS_TRIMESH = True
except Exception:  # pragma: no cover
    HAS_TRIMESH = False


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
BUNNY_OBJ = REPO_DIR / "examples/analysis/bunny_nitsche/assets/bunny10k_textured.obj"


@pytest.fixture(scope="session")
def bunny_mesh(tmp_path_factory):
    """The bunny of examples/analysis/bunny_nitsche/prepare.py and its cube half-side.

    Same steps as prepare.py (and Probe C): close holes, up = z, centre, unit
    scale, Loop subdivision, Taubin smoothing; half-side 0.58 x extent.
    """
    pymeshlab = pytest.importorskip("pymeshlab")
    import trimesh as tm

    stl = tmp_path_factory.mktemp("bunny") / "bunny.stl"
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(os.fspath(BUNNY_OBJ))
    ms.meshing_remove_duplicate_vertices()
    try:
        ms.meshing_repair_non_manifold_edges()
    except Exception:
        pass
    ms.meshing_close_holes(maxholesize=100000, selfintersection=False)
    pm = ms.current_mesh()
    m = tm.Trimesh(vertices=pm.vertex_matrix(), faces=pm.face_matrix(), process=False)
    tm.repair.fix_normals(m)
    v = m.vertices.copy()[:, [0, 2, 1]]
    v -= 0.5 * (v.min(0) + v.max(0))
    v *= 1.0 / np.max(v.max(0) - v.min(0))
    m2 = tm.Trimesh(vertices=v, faces=m.faces, process=False)
    try:
        m2 = m2.subdivide_loop(iterations=2)
    except Exception:
        m2 = m2.subdivide().subdivide()
    tm.smoothing.filter_taubin(m2, lamb=0.5, nu=-0.53, iterations=12)
    m2.export(os.fspath(stl))
    bunny = tm.load(os.fspath(stl), force="mesh")
    lo, hi = bunny.bounds
    return bunny, 0.5 * 1.16 * float(np.max(hi - lo))


def _sample_elements(gf, nodes, elems, idx, T, n=5, batch=20000):
    """Probe C's truth: the SDF on an n^3 lattice inside each element.

    Returns (crosses, touches_band): a robust surface crossing (sign change and
    a sample within half a sample-cell diagonal of 0, which rejects isolated
    sign-flip artefacts of the mesh SDF) and some sample with |s| < T.
    """
    t = torch.linspace(0.0, 1.0, n)
    g = torch.stack(torch.meshgrid(t, t, t, indexing="ij"), -1).reshape(-1, 3)
    cross = torch.zeros(len(idx), dtype=torch.bool)
    band = torch.zeros(len(idx), dtype=torch.bool)
    for i in range(0, len(idx), batch):
        j = idx[i : i + batch]
        c = nodes[elems[j]]
        lo = c.min(1).values
        ext = c.max(1).values - lo
        pts = (lo[:, None, :] + g[None] * ext[:, None, :]).reshape(-1, 3).float()
        s = gf(pts.contiguous().unsqueeze(0)).squeeze(0).squeeze(-1).float()
        s = s.reshape(len(j), -1)
        tol = (0.5 * 3**0.5 / (n - 1)) * ext.max(1).values[:, None] * 1.01
        cross[i : i + batch] = (s > 0).any(1) & (s < 0).any(1) & (s.abs() <= tol).any(1)
        band[i : i + batch] = (s.abs() < T).any(1)
    return cross, band


# ---------------------------------------------------------------------------
# Probe C offline (CPU)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not HAS_TRIMESH, reason="trimesh not available")
def test_probe_c_bunny_d7_eps_h8_no_lost_interface(bunny_mesh):
    """Bunny, depth 7, eps = h/8: no element with mixed corner signs is lost.

    Probe C found 232 finest elements that the old phi-band test missed (214
    after C1d's float32 SDF queries); the new rule adds exactly those on the Gauss path, and no truly crossing
    element (SDF sampled inside) escapes it.  With sub-cells, the margin
    m_e = diag_e/2 (a distance function: L = 1) also finds every element whose
    interior the band reaches.
    """
    mesh, half = bunny_mesh
    D = 7
    gen = trimesh_sdf.trimesh_to_octree(
        mesh, bounds=(-half,) * 3 + (half,) * 3, init_octree_depth=4,
        octree_depth=D, domain_length=2 * half, device="cpu", sdf_truncation=0.01,
    )
    nodes0 = gen["nodes"].float()
    elems0 = gen["elements"].long()
    sdf0 = gen["node_sdf"].float()
    gf = trimesh_sdf.make_trimesh_geometric_func(mesh, device="cpu")
    h = 2 * half / 2**D
    eps = h / 8
    T = nf.band_halfwidth(eps)

    phi0 = (0.5 * (1.0 - torch.tanh(sdf0 / eps))).clamp(0, 1)
    keep = nf.trim_keep_mask(phi0[elems0])
    el = elems0[keep]
    es, ph = sdf0[el], phi0[el]

    old = ((ph > 1e-3) & (ph < 1 - 1e-3)).any(1)  # today's rule, verbatim
    new = nf.detect_boundary(ph, es)
    mixed = (es > 0).any(1) & (es < 0).any(1)
    # Probe C counted 232 lost elements on the float16-queried SDF; since C1d
    # (float32 queries) the same mesh loses 214.
    n_lost = int((mixed & ~old).sum())
    assert n_lost > 150  # Probe C
    assert int((mixed & ~new).sum()) == 0
    assert bool((new >= old).all())
    assert int(new.sum()) == int(old.sum()) + n_lost

    level, h_e, diag_e, h_fine = nf.element_sizes(nodes0, el)
    assert h_fine == pytest.approx(h, rel=1e-5)
    lip = nf.lipschitz_constant(nf.sdf_lipschitz_estimate(nodes0, sdf0, el[new]))
    assert lip == 1.0  # a mesh distance function
    margin = nf.element_margin(diag_e, lip)
    new_sub = nf.detect_boundary(ph, es, margin, eps)

    # Truth on every element that could touch the band (complete superset).
    cand = torch.where(es.abs().min(1).values < T + diag_e.float() + 1e-3 * h)[0]
    cross, band = _sample_elements(gf, nodes0, el, cand, T)
    assert int((cross & ~new[cand]).sum()) == 0
    assert int((band & ~new_sub[cand]).sum()) == 0
    # The old rule misses band-touching elements; the margin finds them.
    assert int((band & ~old[cand]).sum()) > 0


def test_gauss_path_rule_exact_for_trilinear_sdf():
    """detect_boundary without margin is exact for the trilinear interpolant.

    Random corner SDFs; the band (|s| < T) of the interpolant, sampled densely
    inside each cell, is reached iff the rule says so.
    """
    g = torch.Generator().manual_seed(0)
    n = 4000
    eps = 0.1
    T = nf.band_halfwidth(eps)
    sdf = (torch.rand(n, 8, generator=g) * 2 - 1) * 1.2  # mostly beyond T = 0.345
    phi = (0.5 * (1 - torch.tanh(sdf / eps))).clamp(0, 1)
    rule = nf.detect_boundary(phi, sdf)
    m = 17
    t = torch.linspace(0, 1, m)
    X, Y, Z = torch.meshgrid(t, t, t, indexing="ij")
    X, Y, Z = X.reshape(-1), Y.reshape(-1), Z.reshape(-1)
    N = torch.stack([
        (1 - X) * (1 - Y) * (1 - Z), X * (1 - Y) * (1 - Z), X * Y * (1 - Z),
        (1 - X) * Y * (1 - Z), (1 - X) * (1 - Y) * Z, X * (1 - Y) * Z, X * Y * Z,
        (1 - X) * Y * Z,
    ], 1)
    s_in = sdf @ N.T  # (n, m^3)
    sampled = (s_in.abs() < T).any(1)
    # Sampling can only miss a band reached between samples, never invent one.
    assert bool((sampled <= rule).all())
    # Where the rule fires and sampling does not, the band is a sign change
    # thinner than the sample spacing: the zero set lies inside the cell.
    gap = rule & ~sampled
    assert bool(((sdf[gap] > 0).any(1) & (sdf[gap] < 0).any(1)).all())


# ---------------------------------------------------------------------------
# Sub-cell builder (CPU)
# ---------------------------------------------------------------------------
def _reference_subcells(nodes, elements, parents, elem_sdf, depth, h, eps, lip, query):
    """The old refinement loop with its dense (2^R + 1)^3 SDF cache per element."""
    n = len(parents)
    R = int(depth.max())
    mg = 2**R
    gs = mg + 1
    hex_off = torch.tensor(nf._HEX_OFF, dtype=torch.long)
    cache = torch.full((n, gs, gs, gs), float("nan"))
    for ci in range(8):
        gx, gy, gz = (hex_off[ci] * mg).tolist()
        cache[:, gx, gy, gz] = elem_sdf[:, ci]
    lo = torch.zeros(n, 3, dtype=torch.long)
    par = torch.arange(n)
    LL, SS, PP = [], [], []
    nq = 0
    for d in range(R):
        if lo.shape[0] == 0:
            break
        span = mg >> d
        half = span >> 1
        cp = lo[:, None] + hex_off[None] * span
        cs = cache[par[:, None].expand(-1, 8), cp[..., 0], cp[..., 1], cp[..., 2]]
        hd = 0.5 * math.sqrt(3) * h[par] * (span / mg)
        ref = nf.subcell_needs_split(cs, eps, hd, lip) & (depth[par] > d)
        k = ~ref
        LL.append(lo[k])
        SS.append(torch.full((int(k.sum()),), span))
        PP.append(par[k])
        if not ref.any():
            lo = lo[:0]
            break
        chl = (lo[ref][:, None] + hex_off[None] * half).reshape(-1, 3)
        chp = par[ref].repeat_interleave(8)
        cc = chl[:, None] + hex_off[None] * half
        fp = chp[:, None].expand(-1, 8).reshape(-1)
        fx, fy, fz = [cc[..., i].reshape(-1) for i in range(3)]
        need = torch.isnan(cache[fp, fx, fy, fz])
        if need.any():
            ue = torch.unique(torch.stack([fp[need], fx[need], fy[need], fz[need]], 1), dim=0)
            pts = nf._trilinear(nodes[elements[parents[ue[:, 0]]].long()], ue[:, 1:].float() / mg)
            cache[ue[:, 0], ue[:, 1], ue[:, 2], ue[:, 3]] = query(pts)
            nq += len(ue)
        lo, par = chl, chp
    if lo.shape[0]:
        LL.append(lo)
        SS.append(mg >> depth[par])
        PP.append(par)
    return torch.cat(LL), torch.cat(SS), torch.cat(PP), nq, cache


@pytest.mark.skipif(not HAS_TRIMESH, reason="trimesh not available")
@pytest.mark.parametrize("eps_factor", [0.5, 0.25])
def test_subcells_match_dense_cache_loop(eps_factor):
    """Key-shared sub-node values give the old loop's cells and values, with
    fewer SDF queries, on a sphere octree with coarse surface elements."""
    import trimesh as tm

    mesh = tm.creation.icosphere(subdivisions=4, radius=0.5)
    g = trimesh_sdf.trimesh_to_octree(
        mesh, bounds=(-1,) * 3 + (1,) * 3, init_octree_depth=3, octree_depth=5,
        domain_length=2.0, device="cpu", sdf_truncation=0.01,
    )
    nodes, el, sdf = g["nodes"].float(), g["elements"].long(), g["node_sdf"].float()
    query = lambda p: (p.norm(dim=1) - 0.5).float()  # noqa: E731
    level, he, diag, hf = nf.element_sizes(nodes, el)
    eps = eps_factor * hf
    phi = 0.5 * (1 - torch.tanh(sdf / eps))
    bi = torch.where(nf.detect_boundary(phi[el], sdf[el], nf.element_margin(diag, 1.0), eps))[0]
    depth = nf.subcell_depth(he[bi], eps)
    assert int(depth.max()) > int(depth.min())  # coarse surface elements present
    es = sdf[el[bi]]
    r = torch.where(nf.subcell_needs_split(es, eps, 0.5 * math.sqrt(3) * he[bi], 1.0))[0]
    parents = bi[r]
    ref = _reference_subcells(nodes, el, parents, es[r], depth[r], he[parents], eps, 1.0, query)
    new = nf.build_subcells(nodes, el, parents, es[r], depth[r], level[parents], he[parents],
                            hf, eps, 1.0, query, batch_cells=50000)

    def by_elem(lo, sp, pa):
        o = torch.argsort(pa, stable=True)
        return lo[o], sp[o], pa[o]

    for a, b in zip(by_elem(*ref[:3]), by_elem(new["leaf_lo"], new["leaf_span"], new["leaf_parent"])):
        assert torch.equal(a, b)
    up = new["node_p"]
    ref_vals = ref[4][new["node_parent"], up[:, 0], up[:, 1], up[:, 2]]
    assert not torch.isnan(ref_vals).any()
    assert torch.equal(ref_vals, new["node_sdf"])
    assert new["n_queries"] < ref[3]
    # Connectivity indexes the per-element nodes of the leaf's own element.
    assert torch.equal(new["node_parent"][new["leaf_conn"]],
                       new["leaf_parent"][:, None].expand(-1, 8))


# ---------------------------------------------------------------------------
# Chunk cap (CPU)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype,itemsize", [(wp.float32, 4), (wp.float64, 8)])
def test_dispatch_cap_keeps_int32_strides(dtype, itemsize):
    """At the cap, the dispatch temporary's descriptor strides are exact; the
    Probe B chunk (3 056 x 4 096 QPs) overflows them."""
    cap = nf.max_qp_per_dispatch(itemsize)

    def ctype_strides(n_qp):
        shape = (nf.DISPATCH_VALUE_DOFS, nf.DISPATCH_VALUE_DOFS, n_qp, nf.DISPATCH_TAYLOR_SQ)
        a = wp.array(ptr=0x10000, shape=shape, dtype=dtype, device="cpu")
        c = a.__ctype__()
        return list(a.strides), [c.strides[i] for i in range(4)]

    py, ct = ctype_strides(cap)
    assert py == ct and max(py) < 2**31
    py, ct = ctype_strides(3056 * 4096)
    assert py[0] > 2**31 and ct[0] != py[0]  # the wrap behind the crash

    pieces = nf.split_chunk(torch.arange(3056), 4096, cap)
    assert sum(len(p) for p in pieces) == 3056
    assert all(len(p) * 4096 <= cap for p in pieces)


# ---------------------------------------------------------------------------
# Lipschitz estimate, margins, depth (CPU)
# ---------------------------------------------------------------------------
def _grid(n=4, lo=-1.0, hi=1.0):
    from tests.test_octree_mesh import make_uniform_hex_mesh

    nodes, elems = make_uniform_hex_mesh(n, n, n, [lo] * 3, [hi] * 3)
    return torch.as_tensor(nodes, dtype=torch.float32), torch.as_tensor(elems).long()


def test_lipschitz_estimate_distance_vs_sigmoid():
    nodes, el = _grid(8)
    n = torch.tensor([1.0, 2.0, 2.0]) / 3.0
    dist = nodes @ n - 0.13
    l_hat = nf.sdf_lipschitz_estimate(nodes, dist, el)
    assert l_hat <= 1.0 + 1e-5
    assert nf.lipschitz_constant(l_hat) == 1.0
    # TripoSG-like: (2 sigmoid(k d) - 1) tau is steeper than a distance near 0.
    tau, k = 0.5, 8.0
    sig = (2 * torch.sigmoid(k * dist) - 1) * tau
    l_hat = nf.sdf_lipschitz_estimate(nodes, sig, el)
    assert l_hat > 1.1  # secant slopes of the 2.0 peak slope on h = 0.25 edges
    assert nf.lipschitz_constant(l_hat) == pytest.approx(1.2 * l_hat)


def test_lipschitz_estimate_flags_slightly_steep_field_on_fine_grid():
    """A field 1.6% steeper than a distance (along an edge) is flagged on the
    band of a fine float32 grid; the float16 allowance of 2^-11 used before
    C1d hid it (about 0.03 off every slope at h = 1/32 and |x| ~ 0.9)."""
    nodes, el = _grid(64)
    n = torch.tensor([0.0, 0.6, 0.8])  # edge slopes up to 0.8 per unit field slope
    dist = nodes @ n - 0.9
    band = el[dist[el].abs().min(dim=1).values < 2.0 / 32]
    assert nf.lipschitz_constant(nf.sdf_lipschitz_estimate(nodes, dist, band)) == 1.0
    steep = 1.27 * dist  # steepest edge slope 1.016
    assert nf.sdf_lipschitz_estimate(nodes, steep, band) > 1.015
    assert nf.sdf_lipschitz_estimate(nodes, steep, band, rel_precision=2.0**-11) < 1.0


def test_margin_keeps_coarse_cell_with_interior_band():
    """A cell whose corners are all beyond T but which a thin feature crosses:
    the Gauss-path rules drop it, the sub-cell rules keep it."""
    nodes, el = _grid(1, 0.0, 1.0)  # one unit cell
    centre = torch.tensor([0.5, 0.5, 0.5])
    sdf = (nodes - centre).norm(dim=1) - 0.1  # a small sphere inside: corners at 0.766
    eps = 0.05
    phi = (0.5 * (1 - torch.tanh(sdf / eps))).clamp(0, 1)
    _, _, diag, _ = nf.element_sizes(nodes, el)
    m = nf.element_margin(diag, 1.0)
    assert not bool(nf.detect_boundary(phi[el], sdf[el])[0])
    assert bool(nf.detect_boundary(phi[el], sdf[el], m, eps)[0])
    assert not bool(nf.trim_keep_mask(phi[el], sdf[el])[0])
    assert bool(nf.trim_keep_mask(phi[el], sdf[el], margin_e=m, eps=eps)[0])
    # and the sub-cell test splits it on the half-diagonal margin
    assert bool(nf.subcell_needs_split(sdf[el], eps, 0.5 * diag, 1.0)[0])


def test_subcell_depth_per_element():
    h = 0.015625
    h_e = h * torch.tensor([1.0, 2.0, 4.0, 1.0 - 3e-7])
    assert nf.subcell_depth(h_e, h / 2).tolist() == [2, 3, 4, 2]
    assert nf.subcell_depth(h_e, h / 4).tolist() == [3, 4, 5, 3]
    assert nf.subcell_depth(torch.tensor([h]), 2 * h).tolist() == [1]


def test_element_sizes_snap_to_ladder():
    nodes, el = _grid(4)
    nodes = nodes * (1 + 1e-7)  # float noise in the corner coordinates
    level, h_e, diag, hf = nf.element_sizes(nodes, el, h_fine=0.5)
    assert torch.equal(level, torch.zeros_like(level))
    assert bool((h_e == 0.5).all())


# ---------------------------------------------------------------------------
# GPU tests
# ---------------------------------------------------------------------------
CONFIG = "configs.config_nitsche_example"
_OVERRIDES = dict(
    use_mixed_precision=False,
    relative_tol=5e-4,
    absolute_tol=1e-12,
    max_iter=25,
    linear_solver="cg",
    cg_backend_assembled="jaxamg",
    ew_enabled=False,
    line_search_enabled=False,
    load_steps=1,
    output_per_step=0,
    trim_exterior=True,
)

PATCH_G = torch.tensor(
    [[1.0e-3, 2.0e-4, 0.0], [0.0, -5.0e-4, 3.0e-4], [1.0e-4, 0.0, 8.0e-4]],
    dtype=torch.float64,
)
PATCH_N = torch.tensor([1.0, 2.0, 2.0]) / 3.0


def _patch_sdf(x):
    """Box |x_i| < 0.62 cut by the tilted plane n.x = -0.3 (n = (1,2,2)/3)."""
    box = (x.abs() - 0.62).max(dim=-1).values
    plane = x @ PATCH_N.to(x.device, x.dtype) + 0.3
    return torch.maximum(box, plane)


def _patch_solver(tmp, subcells):
    """Affine u = G x imposed on the whole surface of a body whose tilted face
    crosses the fine octant and the one-level-coarser rest of the mesh."""
    from tests.test_octree_mesh import make_sdf2octree_mesh
    from core.nitsche_field import NitscheNeoHookean

    depth = 5
    nodes, el, eh, fh = make_sdf2octree_mesh(depth, refine_corner=True)
    nodes = torch.as_tensor(nodes, dtype=torch.float32).cuda()
    octree = {
        "nodes": nodes, "elements": torch.as_tensor(el).long().cuda(),
        "sdf": _patch_sdf(nodes).float(), "edge_hanging": torch.as_tensor(eh).cuda(),
        "face_hanging": torch.as_tensor(fh).cuda(), "domain_length": 2.0,
    }
    h = 2.0 / 2**depth
    ub = tuple(
        (lambda x, y, z, i=i: PATCH_G[i, 0] * x + PATCH_G[i, 1] * y + PATCH_G[i, 2] * z)
        for i in range(3)
    )
    params = {
        "output_root": tmp,
        "octree_mesh": octree,
        "phase_field_epsilon": 0.5 * h,
        "dirichlet_bcs_dict": {(lambda x, y, z: torch.ones_like(x, dtype=torch.bool)): ub},
        "neumann_bcs_dict": {},
        **_OVERRIDES,
    }
    if subcells:
        params["geometric_func"] = lambda p: _patch_sdf(p.float()).unsqueeze(-1)
    s = NitscheNeoHookean(CONFIG, override_params=params)
    s.forward()
    return s


@gpu
@pytest.mark.parametrize("subcells", [False, True])
def test_patch_affine_across_hanging_faces(tmp_path, subcells):
    """An affine displacement prescribed on a planar surface through fine and
    coarse leaves is reproduced inside the body (diffuse-Nitsche consistency:
    a constant stress integrates by parts exactly against phi)."""
    s = _patch_solver(str(tmp_path), subcells)
    level = s._elem_level if subcells else nf.element_sizes(
        s._prev_octree_nodes, s._prev_octree_elements, s._min_element_size)[0]
    surf = s._boundary_elem_indices.long()
    assert int((level[surf] > 0).sum()) > 0  # coarse surface elements present
    assert int((level[surf] == 0).sum()) > 0
    u = s.u.dof_values.numpy().reshape(-1, 3).astype(np.float64)
    x = s._prev_octree_nodes.cpu().numpy().astype(np.float64)
    inside = s._phi_nodal.cpu().numpy() > 0.5
    assert inside.sum() > 100
    ue = x @ PATCH_G.numpy().T
    err = np.abs(u[inside] - ue[inside]).max() / np.abs(ue[inside]).max()
    assert err < PATCH_TOL[subcells], err


# Max error inside the body, relative to max |G x|.  Measured: Gauss path
# 5.3e-3 on main 4210f78 and on this branch (the rules are exact there);
# sub-cells 1.36e-3 on main, 7.4e-4 here.  The bounds keep ~2x headroom and
# hold the sub-cell path to main's accuracy.
PATCH_TOL = {False: 1e-2, True: 1.5e-3}


def _uniform_sphere_solver(tmp, **extra):
    from tests.test_octree_mesh import make_uniform_hex_mesh
    from core.nitsche_field import NitscheNeoHookean

    n = 24
    nodes, el = make_uniform_hex_mesh(n, n, n, [-1, -1, -1], [1, 1, 1])
    nodes = torch.as_tensor(nodes, dtype=torch.float32)
    octree = {"nodes": nodes.cuda(), "elements": torch.as_tensor(el).long().cuda(),
              "sdf": (nodes.norm(dim=1) - 0.6).cuda(), "domain_length": 2.0}
    params = {
        "output_root": tmp, "octree_mesh": octree, "phase_field_epsilon": 0.5 * 2.0 / n,
        "dirichlet_bcs_dict": {(lambda x, y, z: z < -0.45): 0.0},
        "neumann_bcs_dict": {(lambda x, y, z: z > 0.45): (0.0, 0.0, -0.02)},
        **_OVERRIDES,
    }
    params.update(extra)
    s = NitscheNeoHookean(CONFIG, override_params=params)
    s.forward()
    return s


# The same case on main (4210f78): elements after trimming, surface elements,
# displacement norm.  Recorded by the C3 change report.
UNIFORM_SPHERE_MAIN = {"n_elems": 3720, "n_boundary": 3288, "u_norm": 0.052641965448856354}


@gpu
def test_gauss_path_all_finest_unchanged(tmp_path):
    """All surface cells finest, default eps, Gauss path: every rule reduces to
    today's (mixed-sign cells all have a band corner at eps = h/2 for a
    distance function, no margins, h_e = h_min), so counts are equal and the
    displacement matches main's to float32 rounding."""
    s = _uniform_sphere_solver(str(tmp_path))
    el = s._prev_octree_elements.long()
    phi = s._phi_nodal[el]
    old = ((phi > 1e-3) & (phi < 1 - 1e-3)).any(1)
    assert torch.equal(s._boundary_elem_mask, old)
    u = s.u.dof_values.numpy()
    ref = UNIFORM_SPHERE_MAIN
    if ref["u_norm"] is not None:
        assert int(el.shape[0]) == ref["n_elems"]
        assert int(old.sum()) == ref["n_boundary"]
        assert float(np.linalg.norm(u)) == pytest.approx(ref["u_norm"], rel=1e-5)


def _sphere_subcell_solver(tmp, **extra):
    import trimesh as tm
    from core.nitsche_field import NitscheNeoHookean

    mesh = tm.creation.icosphere(subdivisions=3, radius=0.5)
    oc = trimesh_sdf.trimesh_to_octree(mesh, bounds=(-1,) * 3 + (1,) * 3, init_octree_depth=3,
                                       octree_depth=4, domain_length=2.0, device="cuda")
    params = {
        "output_root": tmp, "octree_mesh": oc, "phase_field_epsilon": 0.25 * 2.0 / 16,
        "geometric_func": trimesh_sdf.make_trimesh_geometric_func(mesh, device="cuda"),
        "dirichlet_bcs_dict": {(lambda x, y, z: z < -0.4): 0.0},
        "neumann_bcs_dict": {(lambda x, y, z: z > 0.4): (0.0, 0.0, -0.02)},
        **_OVERRIDES,
    }
    params.update(extra)
    return NitscheNeoHookean(CONFIG, override_params=params)


@gpu
@pytest.mark.skipif(not HAS_TRIMESH, reason="trimesh not available")
def test_capped_chunks_same_solution(tmp_path):
    """Splitting chunks at the dispatch cap changes only the summation order."""
    a = _sphere_subcell_solver(str(tmp_path / "a"), _force_chunked=True)
    a.forward()
    b = _sphere_subcell_solver(str(tmp_path / "b"), _force_chunked=True,
                               _nitsche_chunk_max_qp=20000)
    b.forward()
    assert len(b._nitsche_chunks) > len(a._nitsche_chunks)
    assert all(c.n_elements * c.qp_per_cell <= max(20000, c.qp_per_cell)
               for c in b._nitsche_chunks)
    ua, ub = a.u.dof_values.numpy(), b.u.dof_values.numpy()
    assert np.linalg.norm(ua - ub) <= 1e-5 * np.linalg.norm(ua)


def _cpu_sphere_subcell_solver(tmp, **extra):
    """A small sphere with sub-cell quadrature on the CPU (no CUDA needed)."""
    from tests.test_octree_mesh import make_uniform_hex_mesh
    from core.nitsche_field import NitscheNeoHookean

    n = 8
    nodes, el = make_uniform_hex_mesh(n, n, n, [-1, -1, -1], [1, 1, 1])
    nodes = torch.as_tensor(nodes, dtype=torch.float32)

    def sdf(p):
        return p.norm(dim=-1) - 0.6

    params = {
        "output_root": tmp, "device": "cpu",
        "octree_mesh": {"nodes": nodes, "elements": torch.as_tensor(el).long(),
                        "sdf": sdf(nodes), "domain_length": 2.0},
        "phase_field_epsilon": 0.5 * 2.0 / n,
        "geometric_func": lambda p: sdf(p.float()).unsqueeze(-1),
        "dirichlet_bcs_dict": {(lambda x, y, z: z < -0.3): 0.0},
        "neumann_bcs_dict": {(lambda x, y, z: z > 0.3): (0.0, 0.0, -0.02)},
        **_OVERRIDES,
        "cg_backend_assembled": "native",
    }
    params.update(extra)
    return NitscheNeoHookean(CONFIG, override_params=params)


@pytest.mark.parametrize("force_chunked", [None, True])
def test_subcell_quadrature_on_cpu(tmp_path, force_chunked):
    """The sub-cell builder runs without CUDA (its dispatch budget queried
    free VRAM unconditionally), and a rebuild on the Gauss path drops the
    previous sub-cell chunks."""
    s = _cpu_sphere_subcell_solver(str(tmp_path), _force_chunked=force_chunked)
    assert s._boundary_elem_indices.numel() > 0
    assert s._qp_uses_child
    assert (len(s._nitsche_chunks) > 1) == bool(force_chunked)
    s.params["geometric_func"] = None
    s._rebuild_nitsche_state()
    assert s._nitsche_chunks == []
    assert not s._boundary_only_qps


def _grow_pattern(field, K, keys):
    """``K`` plus zero blocks at ``keys`` (row * ncol + col), recorded in the
    mesh cache as the extended pattern (``AbstractField._finish_tangent``)."""
    from warp.sparse import bsr_set_from_triplets, bsr_zeros

    from core.condensation import _build_scatter_mapping

    mc = field._mesh_cache
    nnz = int(K.nnz_sync())
    offs = wp.to_torch(K.offsets).long()
    rows = torch.repeat_interleave(torch.arange(K.nrow, device=offs.device), offs[1:] - offs[:-1])
    cols = wp.to_torch(K.columns)[:nnz].long()
    vals = wp.to_torch(K.values)[:nnz]
    zeros = torch.zeros((keys.numel(),) + tuple(vals.shape[1:]), dtype=vals.dtype, device=vals.device)
    K_new = bsr_zeros(K.nrow, K.ncol, K.values.dtype, device=K.values.device)
    bsr_set_from_triplets(
        K_new,
        wp.from_torch(torch.cat([rows, keys // K.ncol]).to(torch.int32).contiguous(), dtype=wp.int32),
        wp.from_torch(torch.cat([cols, keys % K.ncol]).to(torch.int32).contiguous(), dtype=wp.int32),
        wp.from_torch(torch.cat([vals, zeros]).contiguous(), dtype=K.values.dtype),
        prune_numerical_zeros=False,
    )
    mc["scatter_mapping"], mc["actual_nnz_std"] = _build_scatter_mapping(mc["K"], K_new)
    mc["K_extended"] = K_new
    mc["extended_differs"] = True
    return K_new


@pytest.mark.parametrize("values_only", [True, False])
def test_finish_tangent_hook(tmp_path, monkeypatch, values_only):
    """``_finish_tangent`` runs once per assembled Newton iteration on both
    tangent paths; returning K keeps the solve bit for bit, and a matrix on a
    larger pattern (couplings between nodes that share no element, on a mesh
    without hanging nodes) is adopted: later iterations assemble into it."""
    import core.fast_assembly as fa

    used = []
    real = fa.values_only_tangent

    def tangent(f):
        vo = real(f) if values_only else None
        used.append(vo is not None)
        return vo

    monkeypatch.setattr(fa, "values_only_tangent", tangent)

    def solve(tag, hook=None):
        s = _cpu_sphere_subcell_solver(str(tmp_path / tag), geometric_func=None)
        assert not s._mesh_cache["has_cond"]
        if hook is not None:
            s._finish_tangent = lambda K: hook(s, K)
        s.forward()
        return s

    base = solve("base")
    calls = []

    def same(s, K):
        calls.append(K)
        return K

    a = solve("same", same)
    assert len(calls) == len(a.line_search_alphas) > 0  # one per Newton update
    assert np.array_equal(a.u.dof_values.numpy(), base.u.dof_values.numpy())
    assert a.newton_iterations == base.newton_iterations

    grown = []

    def grow(s, K):
        mc = s._mesh_cache
        if not grown:
            n = K.nrow
            keys = torch.tensor([0 * n + (n - 1), (n - 1) * n + 0], device=wp.to_torch(K.values).device)
            grown.append((int(K.nnz_sync()), _grow_pattern(s, K, keys)))
            return grown[0][1]
        assert K is mc["K_extended"] is grown[0][1]
        assert int(K.nnz_sync()) == grown[0][0] + 2
        return K

    b = solve("grow", grow)
    assert grown and b._mesh_cache["K_solved"] is grown[0][1]
    assert b.newton_iterations == base.newton_iterations
    ub, u0 = b.u.dof_values.numpy(), base.u.dof_values.numpy()
    assert np.abs(ub - u0).max() <= 1e-12 * np.abs(u0).max()
    assert all(u == values_only for u in used)


def test_line_search_sees_can_redo(tmp_path):
    """``NewtonLineSearch.can_redo`` tells a custom line search whether a
    failure is recoverable: False on the first (Gauss-Newton) iteration, True
    on the exact-tangent iterations of the hybrid Nitsche tangent, where a
    failed search makes step() redo the iteration with the Gauss-Newton
    tangent."""
    s = _cpu_sphere_subcell_solver(str(tmp_path), geometric_func=None)
    seen, real = [], s._line_search

    def search(ls):
        seen.append(ls.can_redo)
        return real(ls)

    s._line_search = search
    s.forward()
    assert len(seen) >= 2
    assert seen == [False] + [True] * (len(seen) - 1)
