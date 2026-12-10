#!/usr/bin/env python
"""Stage C2 change report: warm start by TransferOp against today's transfer.

A controlled forward experiment, so that shape-optimization chaos (run-to-run
noise from atomics changes the remeshed topology within two steps) does not
hide the transfer's own effect.  On the cube [-1/2, 1/2]^3 a neo-Hookean body
is clamped at z = -1/2 and given a non-affine displacement at z = +1/2, so the
solution is not trilinear.  For each pair of depth-5 sphere-band octrees
(tests/test_transfer.py fixtures: mixed refine/coarsen "A->B", split-only
"A->A_fine", merge-only "A->A_coarse"; and "A@0.1->B@0.25", "B@0.0->A@0.3":
the domain x < 0.1 (0.0) grows to x < 0.25 (0.3), so new nodes lie outside
the old mesh and are filled, where today's rule copies the nearest node):

1. solve on the old mesh;
2. load the new mesh with ``load_octree_mesh(..., interpolate=True)``, once
   with today's transfer (frozen copy of phases 1-3, then the same BC and
   constraint re-application) and once with ``TransferOp``;
3. record the first Newton residual (the warm start's), Newton iterations,
   and the converged displacements, which must agree within solver tolerance.

    gpu_run.sh 1 c2 -- python experiments/octree_gmg/transfer/warm_start_check.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src" / "warp_wrapper"))
sys.path.insert(0, str(REPO / "src" / "warp_wrapper" / "tests"))


class _LegacyOp:
    def __init__(self, n):
        self.n = n

    def summary(self):
        return f"legacy transfer ({self.n} nodes)"


def run_pair(old_kind, new_kind, mode, tmp):
    import core.transfer as T
    from core.neoHookean import OctreeNeoHookean
    from test_transfer import legacy_interpolate_displacement, make_cut, trimmed_dict

    def zfix(x, y, z):
        return torch.isclose(z, torch.full_like(z, -0.5))

    def ztop(x, y, z):
        return torch.isclose(z, torch.full_like(z, 0.5))

    bcs = {
        zfix: (lambda x, y, z: 0.0, lambda x, y, z: 0.0, lambda x, y, z: 0.0),
        ztop: (lambda x, y, z: 0.04 * torch.sin(2 * torch.pi * x) * torch.cos(torch.pi * y),
               lambda x, y, z: 0.1 * x * y,
               lambda x, y, z: -0.03 * (1 - 4 * x * x)),
    }
    def mesh(kind):
        # "<kind>@<x>": the cut restricted to elements whose centre has x < <x>
        # (a domain that grows or shrinks between the meshes, so new nodes
        # fall outside the old mesh and are filled)
        name, _, xmax = kind.partition("@")
        c = make_cut(name)
        if xmax:
            ctr = c.elem_anchor.double() + 0.5 * c.elem_scale.double().unsqueeze(1)
            keep = ctr[:, 0] / (1 << c.depth) - 0.5 < float(xmax)
            d, _ = trimmed_dict(c, keep, position_mode="legacy_f32")
        else:
            d = c.to_octree_dict(position_mode="legacy_f32", keep_empty_hanging=True)
        return {k: v.cuda() for k, v in d.items()}

    om, nm = mesh(old_kind), mesh(new_kind)
    s = OctreeNeoHookean("tests.examples.three_d_affine_shear.config", override_params={
        "output_root": tmp, "width": 1.0, "height": 1.0, "depth": 1.0,
        "dirichlet_bcs_dict": bcs, "octree_mesh": om, "relative_tol": 1e-8,
        "absolute_tol": 1e-12, "use_mixed_precision": True,
    })
    s.forward()
    orig = T.transfer_to_field
    if mode == "legacy":
        def legacy(fld, old_mesh, old_values, **kw):
            u = legacy_interpolate_displacement(old_mesh["nodes"], old_values,
                                                old_mesh["elements"], fld._prev_octree_nodes)
            return u, _LegacyOp(u.shape[0])
        T.transfer_to_field = legacy
    try:
        s.load_octree_mesh(nm["nodes"], nm["elements"], nm["edge_hanging"], nm["face_hanging"],
                           interpolate=True)
    finally:
        T.transfer_to_field = orig
    u0 = torch.as_tensor(s.get_displacement()).clone()
    s.forward()
    return {
        "r0": float(s.residual_history[0]),
        "newton": int(s.newton_iterations),
        "final_residual": float(s.final_residual),
        "u": torch.as_tensor(s.get_displacement()),
        "u0": u0,
    }


def main():
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for old, new in (("A", "B"), ("A", "A_fine"), ("A", "A_coarse"), ("B", "A"),
                         ("A@0.1", "B@0.25"), ("B@0.0", "A@0.3")):
            res = {m: run_pair(old, new, m, tmp) for m in ("legacy", "transfer")}
            L, N = res["legacy"], res["transfer"]
            scale = float(N["u"].abs().max())
            rec = {
                "r0_legacy": L["r0"], "r0_transfer": N["r0"], "r0_ratio": N["r0"] / L["r0"],
                "newton_legacy": L["newton"], "newton_transfer": N["newton"],
                "final_residual_legacy": L["final_residual"],
                "final_residual_transfer": N["final_residual"],
                "converged_u_rel_diff": float((L["u"] - N["u"]).abs().max()) / scale,
                "warm_start_u_rel_diff": float((L["u0"] - N["u0"]).abs().max()) / scale,
            }
            out[f"{old}->{new}"] = rec
            print(f"{old}->{new}", json.dumps(rec), flush=True)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
