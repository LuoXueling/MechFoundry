"""``filter_non_watertight_components`` (vectorised) keeps exactly the faces the
former per-face Python walk kept."""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.remeshing import (  # noqa: E402
    _connected_components_tri_faces,
    count_non_manifold_edges,
    filter_non_watertight_components,
)


def _reference(faces_t, keep_largest=True):
    """The former implementation: components by a Python walk, the first
    largest kept, the others kept when closed and manifold."""
    if faces_t.shape[0] == 0:
        return torch.zeros(0, dtype=torch.long, device=faces_t.device)
    ccs = _connected_components_tri_faces(faces_t)
    biggest = max(ccs, key=len) if keep_largest else None
    keep_ids = []
    for cc in ccs:
        if cc is biggest:
            keep_ids.extend(cc)
            continue
        sub = faces_t[torch.tensor(cc, dtype=torch.long, device=faces_t.device)]
        if count_non_manifold_edges(sub) == 0:
            keep_ids.extend(cc)
    return torch.tensor(sorted(keep_ids), dtype=torch.long, device=faces_t.device)


def _soup(rng, trimesh, k):
    parts = []
    for _ in range(k):
        kind = int(rng.integers(3))
        if kind == 0:
            m = trimesh.creation.icosphere(subdivisions=int(rng.integers(0, 3)))
        elif kind == 1:
            m = trimesh.creation.box()
        else:
            m = trimesh.creation.torus(major_radius=0.5, minor_radius=0.2)
        if rng.random() < 0.4:  # punch a hole: an open component
            m.update_faces(np.arange(len(m.faces)) != int(rng.integers(len(m.faces))))
        parts.append(m)
    return trimesh.util.concatenate(parts)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_matches_reference_on_random_soups(device):
    trimesh = pytest.importorskip("trimesh")
    rng = np.random.default_rng(0)
    for t in range(60):
        f = torch.as_tensor(_soup(rng, trimesh, int(rng.integers(1, 7))).faces, dtype=torch.int32)
        if t % 2:
            f = f[torch.as_tensor(rng.permutation(len(f)))]
        f = f.to(device)
        for keep_largest in (True, False):
            assert torch.equal(
                filter_non_watertight_components(f, keep_largest=keep_largest),
                _reference(f, keep_largest=keep_largest),
            )


def test_equal_sizes_keep_the_first_component():
    """Of two equally large open components, the one holding face 0 is kept."""
    trimesh = pytest.importorskip("trimesh")
    a = trimesh.creation.box()
    a.update_faces(np.arange(12) != 3)
    b = a.copy()
    b.apply_translation((3.0, 0.0, 0.0))
    m = trimesh.util.concatenate([b, a])
    f = torch.as_tensor(m.faces, dtype=torch.int32)
    kept = filter_non_watertight_components(f)
    assert torch.equal(kept, torch.arange(11))
    assert torch.equal(kept, _reference(f))
    # Interleaved order: the component holding the lowest face index wins.
    order = torch.as_tensor(np.r_[11:22, 0:11])
    kept = filter_non_watertight_components(f[order])
    assert torch.equal(kept, _reference(f[order]))


def test_empty():
    f = torch.zeros((0, 3), dtype=torch.int32)
    assert filter_non_watertight_components(f).numel() == 0
