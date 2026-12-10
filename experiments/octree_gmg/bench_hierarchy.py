#!/usr/bin/env python
"""Time and memory of HierarchicalOctree.from_legacy (stage C1b).

Two steps, so that the GPU is used only for the short timing:

  # 1. extractor inputs on the CPU (today's trimesh path, Probe A's meshes)
  CUDA_VISIBLE_DEVICES="" python bench_hierarchy.py inputs --out DIR --depths 8

  # 2. time from_legacy (median of --repeat runs after one warm-up) and
  #    report memory against the dense arrays; --device cuda for the GPU
  python bench_hierarchy.py time --inputs DIR --device cpu
  gpu_run.sh 1 c1b -- python bench_hierarchy.py time --inputs DIR --device cuda

Memory is the sum of the stored arrays (HierarchicalOctree.nbytes()); the
dense arrays are grid_sdf plus existing_anchors in their stored dtypes.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "warp_wrapper"))
sys.path.insert(0, str(REPO / "src" / "warp_wrapper" / "tests"))


def cmd_inputs(args):
    import test_octree_cut_legacy_parity as C1A

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.geometries.split(","):
        for depth in (int(d) for d in args.depths.split(",")):
            t = time.perf_counter()
            g, a, L = C1A._octree_input(name, depth)
            torch.save({"grid_sdf": g, "existing_anchors": a, "L": L, "depth": depth,
                        "init": C1A.INIT_DEPTH}, out / f"{name}_d{depth}.pt")
            print(f"{name} d{depth}: extracted in {time.perf_counter() - t:.1f} s", flush=True)


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def cmd_time(args):
    from core.octree_hierarchy import HierarchicalOctree
    from core.octree_keys import LatticeFrame

    dev = torch.device(args.device)
    rows = []
    for f in sorted(Path(args.inputs).glob("*.pt")):
        d = torch.load(f)
        g = d["grid_sdf"].to(dev)
        a = d["existing_anchors"].to(dev)
        if args.sdf_dtype == "float32":
            g = g.float()
        frame = LatticeFrame.centered_cube(d["L"], d["depth"])
        times = []
        h = None
        for i in range(args.repeat + 1):
            h = None
            _sync(dev)
            t = time.perf_counter()
            h = HierarchicalOctree.from_legacy(g, a, frame, base_level=d["init"])
            _sync(dev)
            if i:
                times.append(time.perf_counter() - t)
        nb = h.nbytes()
        dense = g.numel() * g.element_size() + a.numel() * a.element_size()
        row = {
            "case": f.stem, "device": str(dev), "sdf_dtype": str(g.dtype),
            "from_legacy_ms_median": 1e3 * statistics.median(times),
            "from_legacy_ms_min": 1e3 * min(times),
            "cells": h.n_cells(), "leaves": h.n_leaves(), "nodes": h.n_nodes,
            "hier_MB": nb["total"] / 1e6, "cells_MB": nb["cells"] / 1e6, "nodes_MB": nb["nodes"] / 1e6,
            "dense_MB": dense / 1e6, "ratio": nb["total"] / dense,
        }
        rows.append(row)
        print(f"{row['case']:<14} {row['device']:<6} {row['from_legacy_ms_median']:8.1f} ms  "
              f"cells {row['cells']:>9} nodes {row['nodes']:>9}  hier {row['hier_MB']:6.1f} MB  "
              f"dense {row['dense_MB']:6.1f} MB  ratio {100 * row['ratio']:5.1f}%", flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inputs")
    p.add_argument("--out", required=True)
    p.add_argument("--depths", default="8")
    p.add_argument("--geometries", default="sphere,box,torus,bunny,beam,cylinder")
    p = sub.add_parser("time")
    p.add_argument("--inputs", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--sdf-dtype", choices=["stored", "float32"], default="stored")
    p.add_argument("--json", default=None)
    args = ap.parse_args()
    {"inputs": cmd_inputs, "time": cmd_time}[args.cmd](args)


if __name__ == "__main__":
    main()
