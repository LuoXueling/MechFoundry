"""C4a change report: today's fill against the filled lattice.

For each case, builds the octree as the C0 goldens do (``trimesh_to_octree``
on CUDA; the torus from its analytic SDF), trims it as ``NitscheNeoHookean``
does (``trim_exterior``, eps = h/2), and compares the selector surface and the
selectors' SDF grid of

* **old**: the pre-C4a code of ``_get_or_build_mc_surface_physical`` (copied
  below verbatim: nodes scattered, every other lattice point "outside", no pad);
* **new**: ``core.octree_surface.filled_lattice_surface`` (what the solver now
  calls).

Selectors resolved on both surfaces are compared by selected faces, loaded
area and, as the solver sees them, by which mesh nodes they accept.  Timing
is fill plus marching cubes.

    conda activate mechfoundry-warp117
    gpu_run.sh <gpu> c4a-report -- python experiments/octree_gmg/c4a/change_report.py \
        --out <dir>  [--depths 6 7 8] [--cases sphere torus bunny beam bunny_clip]

Writes ``<out>/c4a_change_report.json`` and prints a Markdown table.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
for p in (REPO, REPO / "src" / "warp_wrapper"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import warp as wp  # noqa: E402

from core import octree_surface as S  # noqa: E402
from core.bc_surface_segmentation import SignedDistanceGrid  # noqa: E402
from core import bc_surface_selectors as sel  # noqa: E402


# ---------------------------------------------------------------------------
# Geometry (C0 golden / probe meshes)
# ---------------------------------------------------------------------------
def _bunny():
    import pymeshlab
    import trimesh

    src = REPO / "examples/analysis/bunny_nitsche/assets/bunny10k_textured.obj"
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(os.fspath(src))
    ms.meshing_remove_duplicate_vertices()
    try:
        ms.meshing_repair_non_manifold_edges()
    except Exception:
        pass
    ms.meshing_close_holes(maxholesize=100000, selfintersection=False)
    pm = ms.current_mesh()
    m = trimesh.Trimesh(vertices=pm.vertex_matrix(), faces=pm.face_matrix(), process=False)
    trimesh.repair.fix_normals(m)
    v = m.vertices.copy()[:, [0, 2, 1]]
    v -= 0.5 * (v.min(0) + v.max(0))
    v *= 1.0 / np.max(v.max(0) - v.min(0))
    m2 = trimesh.Trimesh(vertices=v, faces=m.faces, process=False)
    m2 = m2.subdivide_loop(iterations=2)
    trimesh.smoothing.filter_taubin(m2, lamb=0.5, nu=-0.53, iterations=12)
    lo, hi = m2.bounds
    return m2, 0.5 * 1.16 * float(np.max(hi - lo))


def _mesh(name):
    import trimesh

    if name == "sphere":
        return trimesh.creation.icosphere(subdivisions=4, radius=0.5), 1.0
    if name == "beam":
        return trimesh.creation.box(extents=[1.75, 0.4375, 0.4375]), 1.0
    if name in ("bunny", "bunny_clip"):
        return _bunny()
    raise ValueError(name)


def build_octree(name, depth):
    from src.triposg_wrapper import trimesh_sdf

    if name == "torus":
        def gf(x):
            p = x.squeeze(0).float()
            q = torch.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2) - 0.5
            return (torch.sqrt(q ** 2 + p[:, 2] ** 2) - 0.2).half()[None, :, None]

        sdf2octree = trimesh_sdf._get_sdf2octree()
        grid, anchors = trimesh_sdf.hierarchical_extraction(
            geometric_func=gf, bounds=(-1, -1, -1, 1, 1, 1), init_octree_depth=4,
            octree_depth=depth, device="cuda", sdf_truncation=0.01,
        )
        nodes, sdf, el, eh, fh = sdf2octree(anchors, grid, 2.0)
        gen = {"nodes": nodes, "node_sdf": sdf, "elements": el}
        half = 1.0
    else:
        mesh, half = _mesh(name)
        gen = trimesh_sdf.trimesh_to_octree(
            mesh, bounds=(-half, -half, -half, half, half, half), init_octree_depth=4,
            octree_depth=depth, domain_length=2.0 * half, device="cuda", sdf_truncation=0.01,
        )
    nodes = gen["nodes"].float().cuda()
    el = gen["elements"].long().cuda()
    sdf = gen["node_sdf"].float().cuda()
    h = 2.0 * half / 2 ** depth
    eps = 0.5 * h
    keep = (0.5 * (1 - torch.tanh(sdf[el] / eps))).clamp(0, 1).max(dim=1).values >= 1e-3
    if name == "bunny_clip":  # a part cut by the clip box: keep z <= 0.1
        keep &= (nodes[el][..., 2] <= 0.1 * half).all(dim=1)
    el = el[keep]
    used = torch.unique(el)
    remap = torch.full((nodes.shape[0],), -1, dtype=torch.long, device="cuda")
    remap[used] = torch.arange(used.numel(), device="cuda")
    return nodes[used], remap[el], sdf[used], h, eps


def infer_npa(nodes):
    lo, hi = nodes.min(0).values, nodes.max(0).values
    out = []
    for ax in range(3):
        u = torch.unique(nodes[:, ax])
        out.append(2 if len(u) < 2 else int(torch.round((hi[ax] - lo[ax]) / (u[1:] - u[:-1]).min())) + 1)
    return tuple(out)


# ---------------------------------------------------------------------------
# Today's code (pre-C4a ``_get_or_build_mc_surface_physical``), verbatim
# ---------------------------------------------------------------------------
def old_surface(nodes, sdf, npa, lo, span):
    from core.analytical_sdf import extract_surface

    device = str(sdf.device)
    npa_t = torch.tensor(list(npa), dtype=torch.float32, device=sdf.device)
    h = span / (npa_t - 1).clamp(min=1)
    idx = ((nodes - lo.unsqueeze(0)) / h.unsqueeze(0).clamp(min=1e-10)).round().long()
    idx_max = (npa_t - 1).long()
    idx = torch.max(torch.zeros_like(idx), torch.min(idx, idx_max.unsqueeze(0)))
    flat_idx = idx[:, 0] * (npa[1] * npa[2]) + idx[:, 1] * npa[2] + idx[:, 2]
    grid_flat = torch.full((npa[0] * npa[1] * npa[2],), float(span.max()), dtype=torch.float32, device=sdf.device)
    grid_flat.scatter_reduce_(0, flat_idx, sdf, reduce="amin", include_self=True)
    grid_sdf = grid_flat.reshape(npa[0], npa[1], npa[2])
    grid = SignedDistanceGrid(values=grid_sdf, origin=lo, spacing=h)
    domain_len = float(span.max())
    verts_norm, faces, probe_norm = extract_surface(grid_sdf, domain_length=domain_len, device=device)
    center = (lo + span / 2.0).float()
    axis_scale = (span / domain_len).float()
    verts_phys = verts_norm * axis_scale.unsqueeze(0) + center.unsqueeze(0)
    return verts_phys, faces, grid


def new_surface(nodes, sdf, el, npa, lo, span):
    lat, v, f, _, topo = S.filled_lattice_surface(nodes, sdf, el, npa, lo, span)
    return v, f, SignedDistanceGrid(lat.values, lat.origin, lat.spacing), topo


def timed(fn, *a):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn(*a)
    torch.cuda.synchronize()
    return out, time.perf_counter() - t


# ---------------------------------------------------------------------------
# Selectors
# ---------------------------------------------------------------------------
def selectors(nodes):
    lo, hi = nodes.min(0).values.tolist(), nodes.max(0).values.tolist()
    c = [(a + b) / 2 for a, b in zip(lo, hi)]
    r = [(b - a) / 4 for a, b in zip(lo, hi)]
    return {
        "lowest_z_5%": lambda: sel.LowestSelector("z", 0.05),
        "highest_z_5%": lambda: sel.HighestSelector("z", 0.05),
        "center_box": lambda: sel.BoundingBoxSelector([a - b for a, b in zip(c, r)], [a + b for a, b in zip(c, r)]),
        "component_1_by_size": lambda: sel.ConnectedComponentSelector(None, 1, "size"),
        "shape_diameter_seed_top": lambda: sel.ShapeDiameterSegmentSelector(sel.HighestSelector("z", 0.02)),
    }


def resolve(make, v, f, grid, tol, nodes):
    s = make()
    with torch.no_grad():
        try:
            s.resolve(v, f, eps_expansion=tol, sdf_grid=grid)
        except Exception as exc:  # report, do not abort the case
            return {"error": f"{type(exc).__name__}: {exc}"}, None
    acc = s(nodes[:, 0], nodes[:, 1], nodes[:, 2])
    return {
        "faces": int(s._selected_face_mask.sum()),
        "loaded_area": float(s.loaded_area()),
        "accepted_nodes": int(acc.sum()),
    }, acc


def grid_change(old, new, pad=1):
    a = old.values
    b = new.values[pad:-pad, pad:-pad, pad:-pad]
    changed = a != b
    flip = (a >= 0) != (b >= 0)
    return {"lattice_points": int(a.numel()), "changed": int(changed.sum()),
            "sign_flipped": int(flip.sum()), "flipped_to_inside": int((flip & (b < 0)).sum())}


def truth_func(name):
    """The geometry's SDF on (N, 3) CUDA points, float32."""
    if name == "sphere":
        return lambda p: p.norm(dim=1) - 0.5
    if name == "torus":
        def f(p):
            q = torch.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2) - 0.5
            return torch.sqrt(q ** 2 + p[:, 2] ** 2) - 0.2
        return f
    from src.triposg_wrapper import trimesh_sdf

    gf = trimesh_sdf.make_trimesh_geometric_func(_mesh(name)[0], device="cuda")

    def g(p, chunk=2_000_000):
        return torch.cat([gf(p[i:i + chunk].float()[None]).float().reshape(-1)
                          for i in range(0, p.shape[0], chunk)])
    return g


def probe_c_crossings(nodes, el, sdf, truth, values, idx, pad, n=5, batch=50_000):
    """Probe C's count: leaves the true SDF crosses (n^3 samples per leaf) whose
    corners agree in sign, split into finest and coarse; for coarse ones,
    whether the filled lattice still crosses inside the leaf."""
    c = nodes[el]
    ext = (c.max(1).values - c.min(1).values).max(1).values
    hmin = float(ext.min())
    es = sdf[el]
    same = ((es >= 0).all(1) | (es < 0).all(1))
    cand = torch.nonzero(same & (es.abs().min(1).values < math.sqrt(3.0) * ext * 1.01)).squeeze(1)
    t = torch.linspace(0.0, 1.0, n, device=nodes.device)
    g = torch.stack(torch.meshgrid(t, t, t, indexing="ij"), -1).reshape(-1, 3)
    cross = torch.zeros(cand.numel(), dtype=torch.bool, device=nodes.device)
    for i in range(0, cand.numel(), batch):
        k = cand[i:i + batch]
        lo = c[k].min(1).values
        e = c[k].max(1).values - lo
        pts = (lo[:, None, :] + g[None] * e[:, None, :]).reshape(-1, 3)
        sv = truth(pts).reshape(k.numel(), -1)
        tol = (0.5 * 3 ** 0.5 / (n - 1)) * e.max(1).values[:, None] * 1.01
        cross[i:i + batch] = (sv > 0).any(1) & (sv < 0).any(1) & (sv.abs() <= tol).any(1)
    k = cand[cross]
    coarse = ext[k] > 1.5 * hmin
    kc = k[coarse]
    a, ext_i = S._leaf_boxes(idx, el)
    kept = 0
    for e_, members in S._groups_coarse_first(ext_i[kc]):
        vmin, vmax = S._leaf_value_range(values, a[kc], ext_i[kc], members, e_, pad)
        kept += int(((vmin < 0) & (vmax >= 0)).sum())
    return {"crossing_same_sign_corners": int(k.numel()), "finest": int((~coarse).sum()),
            "coarse": int(coarse.sum()), "coarse_still_crossed_by_filled_lattice": kept,
            "coarse_lost": int(coarse.sum()) - kept}


def run_case(name, depth):
    nodes, el, sdf, h, eps = build_octree(name, depth)
    npa = infer_npa(nodes)
    lo = nodes.min(0).values
    span = nodes.max(0).values - lo
    timed(new_surface, nodes, sdf, el, npa, lo, span)  # warm-up (kernels)
    timed(old_surface, nodes, sdf, npa, lo, span)
    (vo, fo, go), t_old = timed(old_surface, nodes, sdf, npa, lo, span)
    (vn, fn, gn, topo), t_new = timed(new_surface, nodes, sdf, el, npa, lo, span)
    to = S.surface_topology(fo, vo)
    tn = S.surface_topology(fn, vn)

    def area(v, f):
        fi = f.long()
        vv = v.double()
        return float(0.5 * torch.linalg.cross(vv[fi[:, 1]] - vv[fi[:, 0]], vv[fi[:, 2]] - vv[fi[:, 0]]).norm(dim=1).sum())

    rec = {
        "case": name, "depth": depth, "nodes": int(nodes.shape[0]), "elements": int(el.shape[0]),
        "lattice": list(npa),
        "old": {"V": to.n_verts, "F": to.n_faces, "components": to.components,
                "boundary_edges": to.boundary_edges, "area": area(vo, fo), "t_s": t_old},
        "new": {"V": tn.n_verts, "F": tn.n_faces, "components": tn.components,
                "boundary_edges": tn.boundary_edges, "nonmanifold_edges": tn.nonmanifold_edges,
                "euler": tn.euler_characteristic, "area": area(vn, fn), "t_s": t_new,
                "coarse_crossings": topo.notes["coarse_crossings"]},
        "grid": grid_change(go, gn),
        "selectors": {},
    }
    tol = max(1.5 * eps, 0.75 * h)  # NitscheNeoHookean._bc_match_tolerance at eps = h/2
    for key, make in selectors(nodes).items():
        ro, ao = resolve(make, vo, fo, go, tol, nodes)
        rn, an = resolve(make, vn, fn, gn, tol, nodes)
        d = {"old": ro, "new": rn}
        if ao is not None and an is not None:
            d["accepted_nodes_changed"] = int((ao != an).sum())
        rec["selectors"][key] = d
    base = "bunny" if name == "bunny_clip" else name
    npa_h = (span / (torch.tensor(npa, device="cuda") - 1)).float()
    idx = S.lattice_indices(nodes, lo, npa_h, npa)
    rec["probe_c"] = probe_c_crossings(nodes, el, sdf, truth_func(base), gn.values, idx, 1)
    if name in ("sphere", "torus"):  # thin-feature report against the analytic SDF
        pad = 1
        hh = span.double() / (torch.tensor(npa, device="cuda") - 1)
        g = torch.stack(torch.meshgrid(*[torch.arange(-pad, n + pad, device="cuda") for n in npa], indexing="ij"), -1)
        p = lo.double() + g.double() * hh
        if name == "sphere":
            ref = p.norm(dim=-1) - 0.5
        else:
            q = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2) - 0.5
            ref = torch.sqrt(q ** 2 + p[..., 2] ** 2) - 0.2
        idx = S.lattice_indices(nodes, lo, (span / (torch.tensor(npa, device="cuda") - 1)).float(), npa)
        rec["lost_vs_analytic"] = S.lost_crossings(idx, el, gn.values, ref.float(), pad=pad)
        del p, g, ref
    torch.cuda.empty_cache()
    return rec


def markdown(recs):
    rows = ["| case | D | old F / comp / bnd edges | new F / comp / bnd edges / χ | area old → new | grid pts changed (sign flips) | t old → new [ms] |",
            "|---|---|---|---|---|---|---|"]
    for r in recs:
        o, n, g = r["old"], r["new"], r["grid"]
        rows.append(
            f"| {r['case']} | {r['depth']} | {o['F']} / {o['components']} / {o['boundary_edges']} | "
            f"{n['F']} / {n['components']} / {n['boundary_edges']} / {n['euler']} | "
            f"{o['area']:.4f} → {n['area']:.4f} | {g['changed']} ({g['sign_flipped']}) | "
            f"{1e3 * o['t_s']:.0f} → {1e3 * n['t_s']:.0f} |"
        )
    rows += ["", "| case | D | selector | faces old → new | loaded area old → new | accepted nodes old → new (changed) |",
             "|---|---|---|---|---|---|"]
    for r in recs:
        for k, d in r["selectors"].items():
            o, n = d["old"], d["new"]
            if "error" in o or "error" in n:
                rows.append(f"| {r['case']} | {r['depth']} | {k} | {o.get('error', o.get('faces'))} → {n.get('error', n.get('faces'))} | | |")
                continue
            rows.append(
                f"| {r['case']} | {r['depth']} | {k} | {o['faces']} → {n['faces']} | "
                f"{o['loaded_area']:.4f} → {n['loaded_area']:.4f} | "
                f"{o['accepted_nodes']} → {n['accepted_nodes']} ({d.get('accepted_nodes_changed', '-')}) |"
            )
    rows += ["", "| case | D | coarse leaves crossed (hanging-only) | true crossings, same-sign corners: finest / coarse / coarse lost | lost vs analytic (lattice samples) |",
             "|---|---|---|---|---|"]
    for r in recs:
        cc, pc = r["new"]["coarse_crossings"], r.get("probe_c", {})
        lost = r.get("lost_vs_analytic", {}).get("lost", "-")
        rows.append(f"| {r['case']} | {r['depth']} | {cc['crossing']} ({cc['hanging_only']}) | "
                    f"{pc.get('finest', '-')} / {pc.get('coarse', '-')} / {pc.get('coarse_lost', '-')} | {lost} |")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--depths", type=int, nargs="+", default=[6, 7, 8])
    ap.add_argument("--cases", nargs="+", default=["sphere", "torus", "bunny", "beam", "bunny_clip"])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    wp.config.log_level = wp.LOG_ERROR
    recs = []
    for name in args.cases:
        for d in args.depths:
            try:
                r = run_case(name, d)
            except Exception as exc:  # keep the other cases
                import traceback
                traceback.print_exc()
                print(f"case {name} d{d} failed: {exc}", flush=True)
                continue
            recs.append(r)
            (args.out / "c4a_change_report.json").write_text(json.dumps(recs, indent=1))
            print(json.dumps({k: r[k] for k in ("case", "depth", "old", "new", "grid")}), flush=True)
    (args.out / "c4a_change_report.json").write_text(json.dumps(recs, indent=1))
    md = markdown(recs)
    (args.out / "c4a_change_report.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
