"""TripoSG-specific helpers: the decoded SDF grid to a (simplified) surface mesh.

The octree machinery that used to live here (``sdf2octree``, the frame helpers,
the dense-grid clean-up) is the solver's: ``core.octree_cut`` and
``core.octree_hierarchy`` in ``src/warp_wrapper``.
"""

from typing import List, Tuple, Union

import numpy as np
import torch
import trimesh
import warp as wp

from ..dependency.TripoSG.scripts.inference_triposg import simplify_mesh


@torch.no_grad()
def sdf2surfacemesh(
    sdf: torch.FloatTensor,
    n_faces: int = -1,
    octree_depth: int = 9,
    bounds: Union[Tuple[float], List[float], float] = (
        -1.0,
        -1.0,
        -1.0,
        1.0,
        1.0,
        1.0,
    ),
):
    """_summary_

    Args:
        sdf (torch.FloatTensor): SDF values on a grid (2**octree_depth+1, 2**octree_depth+1, 2**octree_depth+1)
        n_faces (int, optional): Number of faces in the mesh. Defaults to -1.
        bounds (Union[Tuple[float], List[float], float], optional): Defaults to ( -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, ).

    Returns:
        trimesh.Trimesh
    """
    if isinstance(bounds, float):
        bounds = [-bounds, -bounds, -bounds, bounds, bounds, bounds]

    bbox_min = torch.tensor(bounds[0:3]).to(sdf.device)
    bbox_max = torch.tensor(bounds[3:6]).to(sdf.device)
    bbox_size = bbox_max - bbox_min

    sdf_f32 = sdf.detach().to(dtype=torch.float32, device="cuda").contiguous()
    Nx, Ny, Nz = int(sdf_f32.shape[0]), int(sdf_f32.shape[1]), int(sdf_f32.shape[2])
    max_verts = max(8 * Nx * Ny, 1 << 16)
    max_tris = max(16 * Nx * Ny, 1 << 16)
    field_wp = wp.from_torch(sdf_f32, dtype=wp.float32)
    mc = wp.MarchingCubes(
        nx=Nx,
        ny=Ny,
        nz=Nz,
        max_verts=max_verts,
        max_tris=max_tris,
        device="cuda",
    )
    mc.surface(field=field_wp, threshold=0.0)
    vertices = wp.to_torch(mc.verts).cpu().numpy().astype(np.float32)
    faces = wp.to_torch(mc.indices).cpu().numpy().reshape(-1, 3).astype(np.int32)

    # wp.MarchingCubes returns vertices in voxel-index space [0, N-1].
    # Map to physical space defined by ``bounds``.
    bbox_min_np = bbox_min.cpu().numpy().astype(np.float32)
    bbox_size_np = bbox_size.cpu().numpy().astype(np.float32)
    n_minus_1 = np.array([Nx - 1, Ny - 1, Nz - 1], dtype=np.float32)
    vertices = vertices / n_minus_1 * bbox_size_np + bbox_min_np

    mesh_v_f = (vertices.astype(np.float32), np.ascontiguousarray(faces))
    mesh = trimesh.Trimesh(
        mesh_v_f[0].astype(np.float32), np.ascontiguousarray(mesh_v_f[1])
    )

    if n_faces > 0:
        mesh = simplify_mesh(mesh, n_faces)

    torch.cuda.empty_cache()
    return mesh
