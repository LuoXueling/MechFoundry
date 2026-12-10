#!/usr/bin/env python
"""Stage C2 benchmark: TransferOp build/apply against today's transfer.

Depth-8 sphere octrees from today's CPU extractor (``trimesh_to_sdf``, as in
the C1a parity tests).  The new mesh is the same sphere translated by
``--shift`` finest cells, which leaves about 5% of the new nodes unmatched at
the default.  Two scenarios:

* ``full``: untrimmed meshes covering the cube (outer shape-opt mesh);
* ``trimmed``: both meshes trimmed like ``NitscheField._trim_exterior_elements``
  (keep elements whose max phi >= 1e-3, eps = 2 h) and compacted, so new nodes
  outside the old trimmed region exercise the hole fill (inner shape-opt mesh).

Timings are medians over ``--reps`` runs after one warm-up:

* ``adapter``: legacy dictionaries -> two cuts on one frame (``common_cuts``,
  old cut reused, as ``_interpolate_displacement`` does after the first remesh);
* ``build``: ``TransferOp.build`` from the cuts;
* ``apply``: ``op.apply`` of a float32 [V_old, 3] field;
* ``legacy``: today's ``_interpolate_displacement`` phases 1-3 (frozen copy in
  tests/test_transfer.py).  Its phase 2 holds a dense (V_rem x M_old) bool and
  float array; when that does not fit, it is run in chunks of unmatched nodes
  (marked ``legacy_chunked``), which favours today's code.

    conda activate mechfoundry-warp117
    python experiments/octree_gmg/transfer/bench_transfer.py --device cpu
    gpu_run.sh 0 c2 -- python experiments/octree_gmg/transfer/bench_transfer.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import warnings
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "warp_wrapper"))
sys.path.insert(0, str(REPO / "src" / "warp_wrapper" / "tests"))

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def timed(fn, dev, reps):
    fn()
    _sync(dev)
    ts = []
    out = None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        _sync(dev)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e3, out


def sphere_cut(depth, shift_cells, cache_dir):
    from core.octree_cut import leaves_from_dense, leaves_to_mesh
    from core.octree_keys import LatticeFrame

    f = cache_dir / f"sphere_d{depth}_s{shift_cells:g}.pt"
    if f.exists():
        d = torch.load(f)
        grid_sdf, anchors = d["sdf"], d["anchors"]
    else:
        import trimesh
        from test_octree_cut_legacy_parity import _modules

        _, ts = _modules()
        h = 2.0 / (1 << depth)
        m = trimesh.creation.icosphere(subdivisions=5, radius=0.5)
        m.apply_translation([shift_cells * h, 0.37 * shift_cells * h, 0.0])
        grid_sdf, anchors = ts.trimesh_to_sdf(m, (-1, -1, -1, 1, 1, 1), 4, depth, "cpu")
        cache_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"sdf": grid_sdf, "anchors": anchors}, f)
    codes, levels = leaves_from_dense(anchors)
    return leaves_to_mesh(codes, levels, depth, LatticeFrame.centered_cube(2.0, depth), grid_sdf)


def trim_dict(cut, eps):
    from test_transfer import trimmed_dict

    sdf = cut.node_sdf.float()
    phi = (0.5 * (1.0 - torch.tanh(sdf / eps))).clamp(0, 1)
    keep = phi[cut.elements].max(dim=1).values >= 1e-3
    d, _ = trimmed_dict(cut, keep, position_mode="legacy_f32")
    return d


def run(args):
    from test_transfer import legacy_interpolate_displacement
    from core.transfer import TransferOp, common_cuts

    dev = torch.device(args.device)
    cache = Path(args.cache)
    A = sphere_cut(args.depth, 0.0, cache)
    B = sphere_cut(args.depth, args.shift, cache)
    h = 2.0 / (1 << args.depth)
    results = {"depth": args.depth, "shift_cells": args.shift, "device": str(dev),
               "torch_threads": torch.get_num_threads(), "scenarios": {}}
    for scen in args.scenarios:
        if scen == "full":
            od = A.to_octree_dict(position_mode="legacy_f32", keep_empty_hanging=True)
            nd = B.to_octree_dict(position_mode="legacy_f32", keep_empty_hanging=True)
        else:
            od, nd = trim_dict(A, 2 * h), trim_dict(B, 2 * h)
        od = {k: v.to(dev) for k, v in od.items() if isinstance(v, torch.Tensor)}
        nd = {k: v.to(dev) for k, v in nd.items() if isinstance(v, torch.Tensor)}
        oc0, _ = common_cuts(od, nd)
        t_adapt, (oc, nc) = timed(lambda: common_cuts(od, nd, old_cut=oc0), dev, args.reps)
        t_adapt_cold, _ = timed(lambda: common_cuts(od, nd), dev, max(3, args.reps // 4))
        t_build, op = timed(lambda: TransferOp.build(oc, nc), dev, args.reps)
        g = torch.Generator(device="cpu").manual_seed(0)
        x = torch.randn(oc.n_nodes, 3, generator=g).to(dev)
        t_apply, y = timed(lambda: op.apply(x), dev, args.reps)
        V_new = nc.n_nodes
        unmatched = 1.0 - op.counts["matched"] / V_new
        rec = {
            "V_old": oc.n_nodes, "V_new": V_new, "M_old": oc.n_elems, "M_new": nc.n_elems,
            "counts": op.counts, "unmatched_frac": unmatched, "nnz": op.nnz,
            "max_row_nnz": op.max_row_nnz(),
            "adapter_ms": t_adapt, "adapter_cold_ms": t_adapt_cold,
            "build_ms": t_build, "apply_ms": t_apply,
            "transfer_total_ms": t_adapt + t_build + t_apply,
        }
        if not args.skip_legacy:
            on, nn = od["nodes"], nd["nodes"]
            oe = od["elements"]

            def legacy():
                return legacy_interpolate_displacement(on, x, oe, nn)

            try:
                t_leg, y_leg = timed(legacy, dev, max(1, args.legacy_reps))
                rec["legacy_ms"] = t_leg
            except (RuntimeError, MemoryError) as exc:  # out of memory
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                rec["legacy_error"] = str(exc).splitlines()[0][:200]
                t_leg, y_leg = timed(lambda: legacy_chunked(on, x, oe, nn, args.chunk), dev,
                                     max(1, args.legacy_reps))
                rec["legacy_chunked_ms"] = t_leg
            rec["speedup_vs_legacy"] = t_leg / rec["transfer_total_ms"]
            rec["speedup_vs_legacy_build_apply"] = t_leg / (t_build + t_apply)
            m = op.matched
            rec["matched_bit_identical_to_legacy"] = bool(torch.equal(
                y[m & ~_slaves(nc)], y_leg[m & ~_slaves(nc)]))
        results["scenarios"][scen] = rec
        print(scen, json.dumps(rec, indent=1, default=float), flush=True)
    if args.sample_points:
        results["scenarios"]["sample"] = bench_sample(args, A, dev)
    return results


def bench_sample(args, cut, dev):
    """Save-time sampling: points near the sphere surface (as marching-cubes
    vertices are), today's octree_hex_interpolate against PointSampler."""
    from test_transfer import legacy_octree_hex_interpolate_chunked
    from core.transfer import PointSampler, cut_and_order

    g = torch.Generator(device="cpu").manual_seed(1)
    d = torch.randn(args.sample_points, 3, generator=g, dtype=torch.float64)
    pts = (0.5 * d / d.norm(dim=1, keepdim=True)).float().to(dev)
    nodes = cut.positions("legacy_f32").to(dev)
    elems = cut.elements.to(dev)
    x = torch.randn(cut.n_nodes, 15, generator=g, dtype=torch.float64).to(dev)

    def new():
        c, perm = cut_and_order({"nodes": nodes, "elements": elems})
        return PointSampler.build(c, pts).apply(x)

    t_new, y = timed(new, dev, args.reps)
    t_leg, y_leg = timed(lambda: legacy_octree_hex_interpolate_chunked(nodes, elems, x, pts), dev,
                         max(1, args.legacy_reps))
    rec = {"points": args.sample_points, "V": cut.n_nodes, "M": cut.n_elems, "fields": 15,
           "new_ms": t_new, "legacy_ms": t_leg, "speedup": t_leg / t_new,
           "max_abs_diff": float((y - y_leg).abs().max())}
    print("sample", json.dumps(rec, indent=1), flush=True)
    return rec


def _slaves(cut):
    s = torch.zeros(cut.n_nodes, dtype=torch.bool, device=cut.device)
    s[cut.edge_hanging[:, 0].long()] = True
    s[cut.face_hanging[:, 0].long()] = True
    return s


def legacy_chunked(on, x, oe, nn, chunk):
    """Today's algorithm with its dense phase 2 split over unmatched nodes."""
    from test_transfer import legacy_interpolate_displacement

    # phase 1 on everything, phases 2-3 on chunks: reuse the frozen function
    # on node subsets (phase 3 then only sees the chunk's assigned nodes,
    # a negligible difference for timing purposes)
    out = torch.empty(nn.shape[0], x.shape[1], dtype=x.dtype, device=x.device)
    for s in range(0, nn.shape[0], chunk):
        out[s:s + chunk] = legacy_interpolate_displacement(on, x, oe, nn[s:s + chunk])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--shift", type=float, default=0.75)
    p.add_argument("--reps", type=int, default=21)
    p.add_argument("--legacy-reps", type=int, default=3)
    p.add_argument("--chunk", type=int, default=20000)
    p.add_argument("--scenarios", nargs="*", default=["full", "trimmed"])
    p.add_argument("--skip-legacy", action="store_true")
    p.add_argument("--sample-points", type=int, default=0)
    p.add_argument("--cache", default="/tmp/mf_c2_bench_cache")
    p.add_argument("--json", default=None)
    args = p.parse_args()
    res = run(args)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
