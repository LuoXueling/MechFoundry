"""Linear-system dumps for ``debug_dump_linear_system`` (one .npz per Newton solve).

Written from ``AbstractField.step`` after condensation and the Dirichlet
projection, immediately before ``solve_linear_system``: exactly the (K, b) the
Krylov solver receives.  The stored systems feed the GMG work (C5) and offline
solver studies, so each file is self-describing:

* ``K_offsets``, ``K_columns``, ``K_values`` -- BSR arrays trimmed to nnz;
  ``K_values`` is ``(nnz, bs, bs)``.  ``K_shape`` = (nrow, ncol, bs);
* ``b`` -- ``(n, bs)`` right-hand side (masked: zero on constrained DOFs);
* ``free_mask`` -- ``(n, bs)`` 1 on free DOFs, 0 on Dirichlet and slave DOFs;
  ``dirichlet_free_mask`` excludes slaves from the constrained set;
* ``node_positions`` -- ``(n, dim)``; octree keys do not exist before C1a;
* ``element_levels`` -- leaf level relative to the finest element (octree
  meshes; empty otherwise);
* ``edge_hanging``, ``face_hanging`` -- the constraint rows, as the solver
  holds them;
* scalars: ``newton_iteration``, ``solve_index``, ``load_scale``,
  ``tape_pass`` (the post-convergence assembly the adjoint reuses),
  ``config_hash`` (sha256 of the scalar parameters), ``precision``.

File name: ``sys_{solve_index:04d}_it{iteration:03d}[_tape].npz``, where
``solve_index`` counts ``step()`` calls of this field.
"""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import torch


def config_hash(params) -> str:
    """sha256 of the JSON-serialisable scalar parameters, sorted by key."""
    flat = {}
    for k in sorted(params.keys()):
        v = params[k]
        if isinstance(v, (bool, int, float, str)) or v is None:
            flat[k] = v
        elif isinstance(v, (list, tuple)) and all(
            isinstance(x, (bool, int, float, str)) for x in v
        ):
            flat[k] = list(v)
    return hashlib.sha256(json.dumps(flat, sort_keys=True).encode()).hexdigest()


def _bsr_numpy(K):
    nrow = int(K.nrow)
    offsets = K.offsets.numpy()[: nrow + 1].copy()
    nnz = int(offsets[-1])
    columns = K.columns.numpy()[:nnz].copy()
    values = K.values.numpy()[:nnz].copy()
    bs = int(K.block_shape[0])
    values = values.reshape(nnz, bs, bs)
    return offsets, columns, values, (nrow, int(K.ncol), bs)


def dump_linear_system(field, K, b, iteration, tape_pass=False):
    if not field.params.get("debug_dump_linear_system", False):
        return None
    # One solve index per step() call: a new index starts at iteration 0.
    if iteration == 0 and not tape_pass:
        field._dump_solve_index = getattr(field, "_dump_solve_index", -1) + 1
    solve_index = max(getattr(field, "_dump_solve_index", 0), 0)
    only = field.params.get("debug_dump_iteration", None)
    if only is not None and int(only) != int(iteration):
        return None

    out_dir = field.params.get("debug_dump_dir", None) or os.path.join(
        field.path, "linear_systems"
    )
    os.makedirs(out_dir, exist_ok=True)

    offsets, columns, values, shape = _bsr_numpy(K)
    data = {
        "K_offsets": offsets,
        "K_columns": columns,
        "K_values": values,
        "K_shape": np.asarray(shape, dtype=np.int64),
        "b": b.numpy().copy(),
        "free_mask": field.free_mask_wp.numpy().copy(),
        "dirichlet_free_mask": field.dirichlet_free_mask_wp.numpy().copy(),
        "node_positions": field._node_positions_torch().detach().cpu().numpy(),
        "newton_iteration": np.int64(iteration),
        "solve_index": np.int64(solve_index),
        "load_scale": np.float64(getattr(field, "current_load_scale", 1.0)),
        "tape_pass": np.bool_(tape_pass),
        "config_hash": np.str_(config_hash(field.params)),
        "precision": np.str_("f64" if field.use_mixed_precision else "f32"),
    }
    elems = getattr(field, "_prev_octree_elements", None)
    if elems is not None and field.params.get("octree_mesh", None) is not None:
        from .octree_invariants import element_levels

        nodes = getattr(field, "_prev_octree_nodes")
        data["element_levels"] = (
            element_levels(nodes, elems).to(torch.int8).cpu().numpy()
        )
    else:
        data["element_levels"] = np.zeros(0, dtype=np.int8)
    for slaves, masters, _w in getattr(field, "affine_constraints", []):
        rows = torch.cat([slaves.reshape(-1, 1).long(), masters.long()], dim=1)
        key = "edge_hanging" if masters.shape[1] == 2 else "face_hanging"
        data[key] = rows.cpu().numpy().astype(np.int32)

    suffix = "_tape" if tape_pass else ""
    path = os.path.join(out_dir, f"sys_{solve_index:04d}_it{int(iteration):03d}{suffix}.npz")
    np.savez(path, **data)
    return path
