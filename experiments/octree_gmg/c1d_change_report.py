#!/usr/bin/env python
"""C1d change report: the extractor before and after a change (CPU).

Runs ``trimesh_to_sdf`` from two source trees (``--old`` and ``--new``, each a
checkout or an exported tree) on Probe A's six meshes and compares:

* query-point position error (largest distance from the exact lattice point,
  in finest cells), recorded from the points each tree hands the SDF source;
* topology: leaves, mesh nodes, leaves that differ, hanging rows;
* SDF at the nodes common to both meshes (largest and RMS difference, and in
  units of the finest cell size h);
* node positions of ``sdf2octree`` (largest difference, in float32 ulps of
  max(|x|, half-side) and in cells);
* extraction time.

    CUDA_VISIBLE_DEVICES="" python c1d_change_report.py --old OLD_TREE --new NEW_TREE \\
        --depths 6,7,8 --json out.json
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import time
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src" / "warp_wrapper"))
sys.path.insert(0, str(REPO / "src" / "warp_wrapper" / "tests"))


def _load(name, path, strip_relative=False, inject=None):
    src = Path(path).read_text()
    if strip_relative:
        src = "\n".join(
            "pass  # skipped relative import" if l.strip().startswith("from .") else l for l in src.split("\n")
        )
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    if inject:
        mod.__dict__.update(inject)
    exec(compile(src, str(path), "exec"), mod.__dict__)
    return mod


@functools.lru_cache(maxsize=None)
def _tree(root, tag):
    t = Path(root) / "src" / "triposg_wrapper"
    he = _load(f"_{tag}_he", t / "hierarchical_extraction.py")
    utils = _load(f"_{tag}_utils", t / "utils.py", strip_relative=True)
    ts = _load(f"_{tag}_ts", t / "trimesh_sdf.py", strip_relative=True,
               inject={"hierarchical_extraction": he.hierarchical_extraction})
    mesher = _load(f"_{tag}_mesher", t / "octree_mesher.py") if (t / "octree_mesher.py").is_file() else None
    return he, utils, ts, mesher


_MESHER = "_mechfoundry_octree_mesher"  # utils.py caches octree_mesher under this name


def _run(root, tag, mesh, half, depth):
    he, utils, ts, mesher = _tree(root, tag)
    # each tree's utils.py must find its own octree_mesher
    if mesher is not None:
        sys.modules[_MESHER] = mesher
    else:
        sys.modules.pop(_MESHER, None)
    base = ts.make_trimesh_geometric_func(mesh, device="cpu")
    seen = []

    def rec(x):
        seen.append(x.reshape(-1, 3).to(torch.float64).clone())
        return base(x)

    t = time.perf_counter()
    grid, anchors = he.hierarchical_extraction(rec, (-half,) * 3 + (half,) * 3, 4, depth, "cpu")
    dt = time.perf_counter() - t
    h = 2 * half / (1 << depth)
    u = (torch.cat(seen) + half) / h
    pos_err = float((u - torch.round(u)).abs().max())
    nodes, node_sdf, elements, eh, fh = utils.sdf2octree(anchors, grid, 2 * half)
    return dict(grid=grid, anchors=anchors, nodes=nodes, sdf=node_sdf, elements=elements, eh=eh, fh=fh,
                time=dt, pos_err=pos_err, h=h, n_queries=int(sum(s.shape[0] for s in seen)))


def compare(old_root, new_root, name, depth):
    import test_octree_cut_legacy_parity as C1A
    from core.octree_keys import LatticeFrame, keys_from_positions

    mesh, half = C1A._mesh(name)
    a = _run(old_root, "old", mesh, half, depth)
    b = _run(new_root, "new", mesh, half, depth)
    frame = LatticeFrame.centered_cube(2 * half, depth)
    ka = keys_from_positions(a["nodes"], frame)
    kb = keys_from_positions(b["nodes"], frame)
    common, ia, ib = _intersect(ka, kb)
    ds = b["sdf"].double()[ib] - a["sdf"].double()[ia]
    leaves_a = (a["anchors"] > 0).sum().item()
    leaves_b = (b["anchors"] > 0).sum().item()
    leaf_diff = int((a["anchors"] != b["anchors"]).sum())
    dpos = (b["nodes"].double()[ib] - a["nodes"].double()[ia]).abs()
    # float32 ulp of max(|x|, half-side): the scale of the absolute rounding error
    ulp = torch.finfo(torch.float32).eps * a["nodes"].double()[ia].abs().clamp(min=half)
    same_topo = (
        torch.equal(a["anchors"], b["anchors"])
        and torch.equal(a["elements"], b["elements"])
    )
    return {
        "case": f"{name}_d{depth}",
        "pos_err_cells_old": a["pos_err"], "pos_err_cells_new": b["pos_err"],
        "same_topology": bool(same_topo),
        "leaves_old": leaves_a, "leaves_new": leaves_b, "leaf_entries_differ": leaf_diff,
        "nodes_old": int(ka.numel()), "nodes_new": int(kb.numel()), "nodes_common": int(common.numel()),
        "edge_rows_old": int(a["eh"].shape[0]), "edge_rows_new": int(b["eh"].shape[0]),
        "face_rows_old": int(a["fh"].shape[0]), "face_rows_new": int(b["fh"].shape[0]),
        "sdf_dtype_old": str(a["sdf"].dtype), "sdf_dtype_new": str(b["sdf"].dtype),
        "sdf_max_abs_diff": float(ds.abs().max()), "sdf_rms_diff": float(ds.pow(2).mean().sqrt()),
        "sdf_max_abs_diff_over_h": float(ds.abs().max()) / a["h"],
        "sdf_nodes_diff_gt_1e-3": int((ds.abs() > 1e-3).sum()),
        "sdf_sign_flips": int(((b["sdf"].double()[ib] > 0) != (a["sdf"].double()[ia] > 0)).sum()),
        "node_pos_max_diff_cells": float(dpos.max()) / a["h"],
        "node_pos_max_diff_ulp": float((dpos / ulp).max()),
        "extract_s_old": a["time"], "extract_s_new": b["time"],
        "dense_sdf_MB_old": a["grid"].numel() * a["grid"].element_size() / 1e6,
        "dense_sdf_MB_new": b["grid"].numel() * b["grid"].element_size() / 1e6,
    }


def _intersect(ka, kb):
    common = ka[torch.isin(ka, kb)]
    ia = torch.searchsorted(ka, common)
    ib = torch.searchsorted(kb, common)
    return common, ia, ib


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", default=str(REPO))
    ap.add_argument("--depths", default="6,7,8")
    ap.add_argument("--geometries", default="sphere,box,torus,bunny,beam,cylinder")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    rows = []
    for name in args.geometries.split(","):
        for depth in (int(d) for d in args.depths.split(",")):
            r = compare(args.old, args.new, name, depth)
            rows.append(r)
            print(
                f"{r['case']:<12} pos err {r['pos_err_cells_old']:.2e} -> {r['pos_err_cells_new']:.2e} cells | "
                f"topo same {r['same_topology']!s:<5} leaves {r['leaves_old']}->{r['leaves_new']} "
                f"nodes {r['nodes_old']}->{r['nodes_new']} | sdf max {r['sdf_max_abs_diff']:.2e} "
                f"({r['sdf_max_abs_diff_over_h']:.2e} h) rms {r['sdf_rms_diff']:.2e} "
                f">1e-3: {r['sdf_nodes_diff_gt_1e-3']} flips: {r['sdf_sign_flips']} | "
                f"pos {r['node_pos_max_diff_ulp']:.1f} ulp | t {r['extract_s_old']:.1f}->{r['extract_s_new']:.1f} s",
                flush=True,
            )
            if args.json:
                Path(args.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
