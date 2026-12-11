"""config_override.pkl keeps every override it can and lists the rest.

It used to be written empty (pickle.dump failed on a lambda key of a BC dict
after the file was opened, and the error was swallowed).  Now each key is
pickled on its own; a key that cannot be stored is listed under
``__unsaved__`` with the reason, and an unpicklable one raises a warning.
The file stays one plain pickled dict, so ``pickle.load`` reads it.
"""

import os
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch  # noqa: E402

from core.abstract_field import (  # noqa: E402
    CONFIG_OVERRIDE_UNSAVED_KEY as UNSAVED,
    _write_config_override,
)


def module_level_bc(x, y, z):
    return 0.0


class _Holder:
    def geo(self, x):
        return x


def _load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def test_lambda_bc_dict_is_listed_and_the_rest_saved(tmp_path):
    p = tmp_path / "config_override.pkl"
    overrides = {
        "output_root": str(tmp_path),
        "load_steps": 3,
        "dirichlet_bcs_dict": {lambda x, y, z: x < 0.0: (0.0, 0.0, 0.0)},
        "neumann_bcs_dict": {module_level_bc: (module_level_bc, 1.0, 0.0)},
        "octree_mesh": {"nodes": torch.zeros(10, 3), "elements": np.zeros((2, 8))},
        "geometric_func": _Holder().geo,
    }
    with pytest.warns(UserWarning, match="dirichlet_bcs_dict"):
        unsaved = _write_config_override(str(p), overrides)

    d = _load(p)
    assert d["output_root"] == str(tmp_path) and d["load_steps"] == 3
    # Module-level callables pickle by reference and load back.
    (k, v), = d["neumann_bcs_dict"].items()
    assert k is module_level_bc and v[0] is module_level_bc
    # Every other key is listed with its reason; none is dropped silently.
    assert set(overrides) == (set(d) - {UNSAVED}) | set(d[UNSAVED])
    assert d[UNSAVED] == unsaved
    assert unsaved["dirichlet_bcs_dict"].startswith("not picklable")
    assert "lambda" in unsaved["dirichlet_bcs_dict"]
    assert unsaved["octree_mesh"].startswith("array data")
    assert unsaved["geometric_func"].startswith("bound method")


def test_left_out_by_design_only_logs(tmp_path):
    """Arrays and bound methods are listed and logged, without a warning."""
    p = tmp_path / "config_override.pkl"
    lines = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _write_config_override(str(p), {"octree_mesh": {"sdf": torch.ones(4)},
                                        "nx": 3}, log=lines.append)
    d = _load(p)
    assert d["nx"] == 3 and set(d[UNSAVED]) == {"octree_mesh"}
    assert len(lines) == 1 and "octree_mesh" in lines[0]


def test_all_picklable_is_a_plain_dict(tmp_path):
    """No ``__unsaved__`` key and no warning when everything is stored, so
    the file is the same plain dict as before."""
    p = tmp_path / "config_override.pkl"
    overrides = {"nx": 3, "E": 1.0e5, "bounds": (0.0, 1.0),
                 "bc": {module_level_bc: (0.0, 0.0, 0.0)}}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _write_config_override(str(p), overrides) == {}
    assert _load(p) == overrides


def test_field_writes_lambda_bcs(tmp_path):
    """The solver's own write (CPU field, lambda-keyed BC dict as in the
    tests and the workflow)."""
    from core.neoHookean import OctreeNeoHookean
    from tests import harness

    cell = harness.balanced_cell_tensor(2, 1, [(0, 0, 0)])
    octree = harness.octree_from_levels(cell, domain_length=2.0)

    def ux(x, y, z):
        return 0.01 * y

    def zero(x, y, z):
        return 0.0

    walls = {
        (lambda a, v: (lambda x, y, z: torch.isclose((x, y, z)[a], torch.full_like(x, v))))(a, v): (ux, zero, zero)
        for a in range(3)
        for v in (-1.0, 1.0)
    }
    params = {
        "output_root": str(tmp_path),
        "device": "cpu",
        "cg_backend_assembled": "native",
        "octree_mesh": octree,
        "dirichlet_bcs_dict": walls,
        "output_per_step": 0,
        "load_steps": 1,
    }
    with pytest.warns(UserWarning, match="dirichlet_bcs_dict"):
        s = OctreeNeoHookean("tests.examples.three_d_affine_shear.config",
                             override_params=params)
    d = _load(os.path.join(s.path, "config_override.pkl"))
    assert d["device"] == "cpu" and d["load_steps"] == 1
    assert set(d[UNSAVED]) == {"octree_mesh", "dirichlet_bcs_dict"}
    with open(os.path.join(s.path, "log.txt")) as f:
        assert "dirichlet_bcs_dict" in f.read()
