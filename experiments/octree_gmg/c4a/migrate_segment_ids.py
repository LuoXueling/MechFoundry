"""C4a migration: segment ids resolved against the pre-C4a selector surface.

Stage C4a replaced the fill of ``NitscheNeoHookean._get_or_build_mc_surface_physical``
(see ``core/octree_surface.py``).  The selector surface lost its false inner
shells and the selectors' SDF grid lost its false "outside" pockets, so a
shape-diameter segmentation of the solver's surface can cluster and number
its segments differently.  Ids saved against the old surface may then name
other segments.

Who is affected (see README.md in this folder):

* **Workflow sessions: nobody.**  ``run_forward`` uses ``ShapeOptTrimmed`` with
  remeshing, whose selector surface is its background-grid marching cubes
  (never the changed fill), and ids from ``segments.npz`` are resolved on the
  source surface.  ``scan`` confirms this for saved sessions.
* **Direct ``NitscheNeoHookean`` / ``ShapeOpt`` / non-remeshing
  ``ShapeOptTrimmed`` scripts** that pass ``ShapeDiameterSegmentSelector(
  segment_ids=...)`` without a ``segmentation``, or a
  ``ConnectedComponentSelector`` with ``component_index > 0`` (the old surface
  had extra components).  ``map`` re-segments both surfaces and maps the ids.

Usage::

    # list selector specs in saved workflow files that could depend on the
    # solver surface's numbering (expected: none need migration)
    python migrate_segment_ids.py scan output/fem_workflow/<session>

    # map old ids to new ones for an octree mesh (npz with nodes, elements,
    # sdf; the mesh the solver was given) -- CUDA
    python migrate_segment_ids.py map --octree mesh.npz --segment-ids 2 4 \\
        [--num-clusters 5 --smoothing 0.25 --num-rays 25 --cone-angle 120] \\
        [--epsilon E --trim] [--bc-json bc.json --output bc_migrated.json]

``map`` prints, per old id, the new id it overlaps most (area-weighted, each
old face matched to the nearest new face centroid) and the overlap fraction.
Ids whose best overlap is below ``--min-overlap`` (0.6), whose faces lie
mostly on removed inner shells, or that share a new id, are listed for review
and are not rewritten.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _solver_surface_specs(spec, path="selector"):
    """Selector specs whose meaning depends on the solver surface's numbering."""
    out = []
    kind = spec.get("type")
    params = spec.get("params") or {}
    if kind == "shape_diameter_segment" and "segment_ids" in params:
        out.append((path, kind, params["segment_ids"]))
    if kind == "connected_component" and int(params.get("component_index", 0)) > 0:
        out.append((path, kind, params["component_index"]))
    for i, child in enumerate(spec.get("children", []) or []):
        out += _solver_surface_specs(child, f"{path}.children[{i}]")
    return out


def _bc_items(doc):
    bcs = doc.get("boundary_conditions", doc)
    for role in ("dirichlet", "neumann"):
        for i, item in enumerate(bcs.get(role, []) or []):
            if isinstance(item, dict) and isinstance(item.get("selector"), dict):
                yield f"{role}[{i}]", item["selector"]


def scan(paths):
    hits = 0
    for root in paths:
        files = [root] if root.is_file() else sorted(root.rglob("*.json"))
        for f in files:
            try:
                doc = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(doc, dict):
                continue
            has_saved = bool(doc.get("segments_npz"))
            workflow_case = "shape_opt" in doc and "surface" in doc
            for where, spec in _bc_items(doc):
                for path, kind, value in _solver_surface_specs(spec):
                    hits += 1
                    if workflow_case or has_saved:
                        why = ("workflow run_forward resolves this on ShapeOptTrimmed's "
                               "background surface or on the source surface: no migration")
                    else:
                        why = "resolved by the solver: check with `map` if the solver is NitscheNeoHookean"
                    print(f"{f}: {where}.{path} {kind}={value}: {why}")
    if not hits:
        print("no selector depends on the solver surface's numbering: nothing to migrate")


def _load_octree(path, epsilon, trim):
    import numpy as np
    import torch

    z = np.load(path)
    nodes = torch.as_tensor(z["nodes"], dtype=torch.float32, device="cuda")
    el = torch.as_tensor(z["elements"], dtype=torch.long, device="cuda")
    key = "sdf" if "sdf" in z.files else "node_sdf"
    sdf = torch.as_tensor(z[key], dtype=torch.float32, device="cuda")
    if trim:
        if epsilon is None:
            raise SystemExit("--trim needs --epsilon (the run's phase_field_epsilon)")
        keep = (0.5 * (1 - torch.tanh(sdf[el] / epsilon))).clamp(0, 1).max(dim=1).values >= 1e-3
        el = el[keep]
        used = torch.unique(el)
        remap = torch.full((nodes.shape[0],), -1, dtype=torch.long, device="cuda")
        remap[used] = torch.arange(used.numel(), device="cuda")
        nodes, el, sdf = nodes[used], remap[el], sdf[used]
    return nodes, el, sdf


def _segment(v, f, grid, args):
    from core.bc_surface_segmentation import segment_surface
    from core.bc_surface_selectors import _build_adj_pairs, _compute_face_attributes

    c, n, _ = _compute_face_attributes(v, f)
    seg = segment_surface(
        v, f, c, n, _build_adj_pairs(f), num_clusters=args.num_clusters,
        smoothing=args.smoothing, num_rays=args.num_rays,
        cone_angle_deg=args.cone_angle, sdf_grid=grid,
    )
    return seg.segment_ids, c


def map_ids(args):
    import numpy as np
    import torch
    from scipy.spatial import cKDTree

    sys.path.insert(0, str(HERE))
    from change_report import infer_npa, new_surface, old_surface

    nodes, el, sdf = _load_octree(args.octree, args.epsilon, args.trim)
    npa = infer_npa(nodes)
    lo = nodes.min(0).values
    span = nodes.max(0).values - lo
    cell = float((span / (torch.tensor(npa, device="cuda") - 1)).max())
    vo, fo, go = old_surface(nodes, sdf, npa, lo, span)
    vn, fn, gn, _ = new_surface(nodes, sdf, el, npa, lo, span)
    so, co = _segment(vo, fo, go, args)
    sn, cn = _segment(vn, fn, gn, args)
    from core.bc_surface_selectors import _compute_face_attributes

    _, _, area_o = _compute_face_attributes(vo, fo)
    dist, near = cKDTree(cn.cpu().numpy()).query(co.cpu().numpy())
    matched = dist <= 2.0 * cell  # faces of removed inner shells have no partner
    so_np, sn_np, a_np = so.cpu().numpy(), sn.cpu().numpy(), area_o.cpu().numpy()

    result, review = {}, []
    for old in sorted({int(i) for i in args.segment_ids}):
        m = so_np == old
        total = float(a_np[m].sum())
        if total == 0:
            review.append({"old": old, "reason": "no such segment on the old surface"})
            continue
        mm = m & matched
        on_shells = 1.0 - float(a_np[mm].sum()) / total
        ov = np.bincount(sn_np[near[mm]], weights=a_np[mm], minlength=int(sn_np.max()) + 1)
        best = int(ov.argmax())
        frac = float(ov[best]) / total
        result[old] = {"new": best, "overlap": round(frac, 3), "on_removed_shells": round(on_shells, 3)}
        if frac < args.min_overlap or on_shells > 0.5:
            review.append({"old": old, "new": best, "overlap": round(frac, 3),
                           "reason": "weak overlap" if on_shells <= 0.5 else "mostly on removed inner shells"})
    news = [r["new"] for r in result.values()]
    for old, r in result.items():
        if news.count(r["new"]) > 1:
            review.append({"old": old, "new": r["new"], "reason": "several old ids map to this new id"})
    report = {"mapping": result, "review": review,
              "old_segments": int(so.max()) + 1, "new_segments": int(sn.max()) + 1}
    print(json.dumps(report, indent=1))

    if args.bc_json:
        ok = {o: r["new"] for o, r in result.items() if o not in {x["old"] for x in review}}
        doc = json.loads(args.bc_json.read_text(encoding="utf-8"))

        def rewrite(spec):
            p = spec.get("params") or {}
            if spec.get("type") == "shape_diameter_segment" and "segment_ids" in p:
                p["segment_ids"] = sorted({ok.get(int(i), int(i)) for i in p["segment_ids"]})
            for ch in spec.get("children", []) or []:
                rewrite(ch)

        for _, spec in _bc_items(doc):
            rewrite(spec)
        out = args.output or args.bc_json.with_name(args.bc_json.stem + "_c4a.json")
        out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        print(f"wrote {out}" + (" (ids under review left unchanged)" if review else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("scan")
    p.add_argument("paths", type=Path, nargs="+")
    p = sub.add_parser("map")
    p.add_argument("--octree", type=Path, required=True)
    p.add_argument("--segment-ids", type=int, nargs="+", required=True)
    p.add_argument("--num-clusters", type=int, default=5)
    p.add_argument("--smoothing", type=float, default=0.25)
    p.add_argument("--num-rays", type=int, default=25)
    p.add_argument("--cone-angle", type=float, default=120.0)
    p.add_argument("--epsilon", type=float)
    p.add_argument("--trim", action="store_true", help="trim as trim_exterior does (needs --epsilon)")
    p.add_argument("--min-overlap", type=float, default=0.6)
    p.add_argument("--bc-json", type=Path)
    p.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.cmd == "scan":
        scan(args.paths)
    else:
        map_ids(args)


if __name__ == "__main__":
    main()
