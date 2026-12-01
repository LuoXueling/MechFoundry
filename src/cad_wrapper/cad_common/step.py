"""Tessellate imported STEP solids with one label per B-rep face."""

from pathlib import Path

from .mesh import WELD_DIGITS, face_labels_path, write_face_labels

STEP_SUFFIXES = frozenset({".step", ".stp"})


def _weld_tessellation(vertices, triangles, labels):
    import numpy as np
    import trimesh

    # Weld in a relative frame and restore the source coordinates. Each solid
    # is welded independently so separate bodies keep their own topology.
    origin = vertices.min(axis=0)
    extent = float(np.ptp(vertices, axis=0).max())
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("A STEP solid has invalid extents")
    mesh = trimesh.Trimesh((vertices - origin) / extent, triangles, process=False)
    mesh.merge_vertices(digits_vertex=WELD_DIGITS)
    keep = mesh.nondegenerate_faces()
    mesh.update_faces(keep)
    mesh.remove_unreferenced_vertices()
    mesh.vertices = mesh.vertices * extent + origin
    return mesh, labels[keep]


def _tessellate_solid(solid):
    import numpy as np
    from src.cad_wrapper.cadcoder_wrapper.sandbox import tessellate

    vertices, triangles, labels, kinds = tessellate(solid)
    if len(triangles):
        mesh, labels = _weld_tessellation(vertices, triangles, labels)
        if mesh.is_volume and len(np.unique(labels)) == len(kinds):
            return mesh, labels, kinds

    # OCCT can leave parts of trimmed analytic faces unmeshed on a valid STEP
    # solid. Mesh its equivalent spline surfaces and carry the source face
    # IDs through OCCT's conversion instead of filling gaps in the triangle mesh.
    from cadquery import Shape
    from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert

    conversion = BRepBuilderAPI_NurbsConvert(solid.wrapped, True)
    converted = Shape.cast(conversion.Shape())
    original_ids = {
        Shape.cast(conversion.ModifiedShape(face.wrapped)): index
        for index, face in enumerate(solid.Faces())
    }
    face_ids = [original_ids.get(face, -1) for face in converted.Faces()]
    if sorted(face_ids) == list(range(len(kinds))):
        vertices, triangles, labels, _ = tessellate(converted)
        if len(triangles):
            mesh, labels = _weld_tessellation(vertices, triangles, np.asarray(face_ids)[labels])
            if mesh.is_volume and len(np.unique(labels)) == len(kinds):
                return mesh, labels, kinds
    raise ValueError("A STEP solid did not tessellate into a closed, oriented volume")


def import_step_surface(source: Path, target: Path) -> Path:
    import numpy as np
    import trimesh

    try:
        from cadquery import importers
    except ImportError as exc:
        raise RuntimeError("STEP import requires CadQuery in the STEP import environment") from exc

    if source.suffix.lower() not in STEP_SUFFIXES or target.suffix.lower() != ".glb":
        raise ValueError("STEP import requires a .step or .stp source and a .glb output")
    solids = importers.importStep(str(source)).solids().vals()
    if not solids:
        raise ValueError("STEP file contains no solid bodies")

    meshes, label_arrays, surface_types = [], [], []
    for solid in solids:
        mesh, labels, kinds = _tessellate_solid(solid)
        meshes.append(mesh)
        label_arrays.append(labels + len(surface_types))
        surface_types.extend(kinds)

    target.parent.mkdir(parents=True, exist_ok=True)
    # A single GLB primitive keeps its triangle order through workflow scaling.
    trimesh.util.concatenate(meshes).export(target)
    sidecar = face_labels_path(target)
    write_face_labels(sidecar, np.concatenate(label_arrays), surface_types)
    return sidecar
