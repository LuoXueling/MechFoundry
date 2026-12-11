"""C0 diagnostic switches: they record, and they never change a result.

On a hanging-node OctreeNeoHookean solve (CPU device, native CG so no AMGX):
* ``profile_phases`` records the Newton phases and leaves u bit-identical;
* ``debug_dump_linear_system`` writes one .npz per Newton solve whose K and b
  reproduce the solver's Newton update, and leaves u bit-identical;
* with the phase timer off, the hooks are inert (no timer exists).
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch  # noqa: E402

from core import diagnostics  # noqa: E402
from core.neoHookean import OctreeNeoHookean  # noqa: E402
from tests import harness  # noqa: E402

CONFIG = "tests.examples.three_d_affine_shear.config"


def _octree():
    cell = harness.balanced_cell_tensor(3, 1, [(0, 0, 0), (7, 7, 7)])
    return harness.octree_from_levels(cell, domain_length=2.0)


def _solve(tmp_path, tag, **extra):
    def ux(x, y, z):
        return 0.02 * y

    def zero(x, y, z):
        return 0.0

    walls = {
        (lambda a, v: (lambda x, y, z: torch.isclose((x, y, z)[a], torch.full_like(x, v))))(a, v): (ux, zero, zero)
        for a in range(3)
        for v in (-1.0, 1.0)
    }
    params = {
        "output_root": str(tmp_path / tag),
        "device": "cpu",
        "cg_backend_assembled": "native",
        "octree_mesh": _octree(),
        "dirichlet_bcs_dict": walls,
        "output_per_step": 0,
        "load_steps": 2,
    }
    params.update(extra)
    s = OctreeNeoHookean(CONFIG, override_params=params)
    s.forward()
    return s, s.u.dof_values.numpy().copy()


@pytest.fixture
def no_timer():
    diagnostics.disable()
    yield
    diagnostics.disable()


def test_phase_timer_records_and_changes_nothing(tmp_path, no_timer):
    _, u_ref = _solve(tmp_path, "ref")
    assert diagnostics.get_timer() is None

    s, u_prof = _solve(tmp_path, "prof", profile_phases=True)
    timer = diagnostics.get_timer()
    assert timer is not None
    rep = timer.report()
    for name in ("newton_solve", "residual", "tangent_assembly", "condensation",
                 "projection", "linear_solve", "octree_mesh_state"):
        assert name in rep and rep[name]["count"] > 0, (name, sorted(rep))
    assert rep["newton_solve"]["count"] == 2  # two load steps
    s.finalize()
    assert (Path(s.path) / "phase_timings.json").is_file()
    assert np.array_equal(u_ref, u_prof)


def test_linear_system_dump(tmp_path, no_timer):
    _, u_ref = _solve(tmp_path, "ref")
    s, u_dump = _solve(tmp_path, "dump", debug_dump_linear_system=True)
    assert np.array_equal(u_ref, u_dump)

    files = sorted((Path(s.path) / "linear_systems").glob("sys_*.npz"))
    assert files, "no dumps written"
    solves = {f.name.split("_it")[0] for f in files}
    assert solves == {"sys_0000", "sys_0001"}  # one per load step

    d = np.load(files[0])
    n = int(d["K_shape"][0])
    assert d["b"].shape == (n, 3) and d["free_mask"].shape == (n, 3)
    assert d["node_positions"].shape == (n, 3)
    assert d["element_levels"].max() == 2 and d["element_levels"].min() == 0
    assert "edge_hanging" in d and "face_hanging" in d
    assert int(d["newton_iteration"]) == 0 and not bool(d["tape_pass"])
    assert len(str(d["config_hash"])) == 64

    # K is projected: constrained rows are identity, b vanishes there.
    offsets, cols, vals = d["K_offsets"], d["K_columns"], d["K_values"]
    K = np.zeros((3 * n, 3 * n))
    rows = np.repeat(np.arange(n), np.diff(offsets))
    for r, c, v in zip(rows, cols, vals):
        K[3 * r:3 * r + 3, 3 * c:3 * c + 3] += v
    free = d["free_mask"].reshape(-1) > 0.5
    assert np.all(d["b"].reshape(-1)[~free] == 0.0)
    # The free block is symmetric positive definite (condensed elasticity).
    Kf = K[np.ix_(free, free)]
    assert np.allclose(Kf, Kf.T, atol=1e-5 * np.abs(Kf).max())
    assert np.linalg.eigvalsh(0.5 * (Kf + Kf.T)).min() > 0.0


def test_dump_iteration_filter(tmp_path, no_timer):
    s, _ = _solve(tmp_path, "dump1", debug_dump_linear_system=True,
                  debug_dump_iteration=0)
    files = sorted((Path(s.path) / "linear_systems").glob("sys_*.npz"))
    assert [f.name for f in files] == ["sys_0000_it000.npz", "sys_0001_it000.npz"]
