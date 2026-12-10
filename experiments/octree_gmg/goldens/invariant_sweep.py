#!/usr/bin/env python
"""Hanging-node invariant sweep over many extractor meshes (C0 step 8).

Extends Probe A's check to: six primitives and the bunny at depths 5-8, the 50
benchmark surfaces (TripoSG / Hunyuan / CAD outputs of the agentic batch,
normalised to the unit cube, half-side 0.58) at depth 7, each untrimmed and
trimmed with ``NitscheNeoHookean._trim_exterior_elements`` at eps = h/2.  The
clipped and remeshed outer octrees of the shape-optimization goldens are checked
by the solver itself (check_octree_invariants="warn") during golden recording.

Runs on the CPU device (CUDA_VISIBLE_DEVICES="").  Writes one JSON line per mesh
and a summary to --out.

  CUDA_VISIBLE_DEVICES="" python invariant_sweep.py --out sweep.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BATCH = os.environ.get(
    "MF_BATCH50", "/mnt/hdd/xl2254/implicit_optimize/output/agentic_batch50_opus/")


def meshes(bunny_leaf):
    import numpy as np
    import trimesh

    yield "sphere", trimesh.creation.icosphere(subdivisions=4, radius=0.5), 1.0
    yield "box", trimesh.creation.box(extents=(1.5, 0.5, 0.5)), 1.0
    yield "torus", trimesh.creation.torus(major_radius=0.5, minor_radius=0.2,
                                          major_sections=96, minor_sections=48), 1.0
    yield "beam", trimesh.creation.box(extents=[1.75, 0.4375, 0.4375]), 1.0
    cyl = trimesh.creation.cylinder(radius=1.0, height=1.0, sections=96)
    cyl.apply_scale(0.6)
    yield "cylinder", cyl, 1.0
    if bunny_leaf and (Path(bunny_leaf) / "bunny.stl").is_file():
        half = float((Path(bunny_leaf) / "bunny_sdf.meta").read_text().splitlines()[0])
        yield "bunny", trimesh.load(Path(bunny_leaf) / "bunny.stl", force="mesh"), half


def batch_meshes():
    import numpy as np
    import trimesh

    for path in sorted(glob.glob(os.path.join(BATCH, "*/workflow/*/geometry/physical.glb"))):
        name = Path(path).parents[3].name.rsplit("-", 2)[0]
        m = trimesh.load(path, force="mesh")
        v = np.asarray(m.vertices, dtype=np.float64)
        v = v - 0.5 * (v.min(0) + v.max(0))
        v = v / float((v.max(0) - v.min(0)).max())
        yield f"batch:{name}", trimesh.Trimesh(vertices=v, faces=m.faces, process=False), 0.58


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bunny-leaf", default="/mnt/hdd/xl2254/mechfoundry-ipc/baselines/goldens/work/bunny_nitsche_leaf")
    ap.add_argument("--depths", default="5,6,7,8")
    ap.add_argument("--batch-depth", type=int, default=7)
    ap.add_argument("--no-batch", action="store_true")
    a = ap.parse_args()
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(REPO), str(REPO / "src" / "warp_wrapper")]
    import torch  # noqa: F401
    import core  # noqa: F401
    from core.nitsche_field import NitscheNeoHookean
    from core.octree_invariants import check_hanging_invariants
    from src.triposg_wrapper import trimesh_sdf

    out = open(a.out, "w")
    n_bad = n_all = 0

    def one(name, mesh, half, depth):
        nonlocal n_bad, n_all
        t = time.perf_counter()
        gen = trimesh_sdf.trimesh_to_octree(
            mesh, bounds=(-half, -half, -half, half, half, half),
            init_octree_depth=4 if depth > 4 else 3, octree_depth=depth,
            domain_length=2.0 * half, device="cpu", sdf_truncation=0.01)
        t_ext = time.perf_counter() - t
        octree = {"nodes": gen["nodes"], "elements": gen["elements"],
                  "sdf": gen["node_sdf"], "edge_hanging": gen.get("edge_hanging"),
                  "face_hanging": gen.get("face_hanging")}
        for trimmed in (False, True):
            m = dict(octree)
            if trimmed:
                NitscheNeoHookean._trim_exterior_elements(m, 0.5 * 2.0 * half / 2**depth, "cpu")
            rep = check_hanging_invariants(m.get("edge_hanging"), m.get("face_hanging"),
                                           m["elements"], m["nodes"])
            n_all += 1
            n_bad += 0 if rep.ok else 1
            row = {"mesh": name, "depth": depth, "trimmed": trimmed, "ok": rep.ok,
                   "elements": rep.n_elements, "nodes": rep.n_nodes,
                   "edge_rows": rep.n_edge_rows, "face_rows": rep.n_face_rows,
                   "masters_that_are_slaves": rep.masters_that_are_slaves,
                   "slaves_with_multiple_rows": rep.slaves_with_multiple_rows,
                   "slaves_in_both_tables": rep.slaves_in_both_tables,
                   "max_vertex_level_jump": rep.max_vertex_level_jump,
                   "check_ms_cpu": 1e3 * rep.seconds, "extract_s": t_ext}
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(json.dumps(row), flush=True)

    depths = [int(d) for d in a.depths.split(",")]
    for name, mesh, half in meshes(a.bunny_leaf):
        for d in depths:
            one(name, mesh, half, d)
    if not a.no_batch:
        for name, mesh, half in batch_meshes():
            try:
                one(name, mesh, half, a.batch_depth)
            except Exception as exc:  # noqa: BLE001
                out.write(json.dumps({"mesh": name, "error": str(exc)[:300]}) + "\n")
    summary = {"meshes_checked": n_all, "violations": n_bad}
    out.write(json.dumps({"summary": summary}) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
