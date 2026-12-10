"""The solver's octree code does not need TripoSG.

``core.remeshing``, ``core.octree_cut``, ``core.octree_hierarchy`` and
``core.shape_opt`` must import in a fresh interpreter in which the TripoSG copy
(``src/dependency``) and ``src/triposg_wrapper`` cannot be imported: an import
hook refuses those packages and ``src/dependency`` is dropped from ``sys.path``.
(``latent_shape_opt`` is excluded: decoding latents needs TripoSG.)

    cd src/warp_wrapper && python -m pytest tests/test_no_triposg_dependency.py -q
"""

import os
import subprocess
import sys
from pathlib import Path

WRAPPER_ROOT = Path(__file__).resolve().parent.parent  # src/warp_wrapper

_PROBE = r"""
import importlib.abc
import sys

BLOCKED = ("src.dependency", "src.triposg_wrapper", "triposg_wrapper", "triposg", "TripoSG")


class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if any(name == b or name.startswith(b + ".") for b in BLOCKED):
            raise ImportError(f"blocked for this test: {name}")
        return None


sys.meta_path.insert(0, _Block())
sys.path[:] = [p for p in sys.path if "dependency" not in p]
sys.path.insert(0, sys.argv[1])

import core.octree_cut  # noqa: E402,F401
import core.octree_hierarchy  # noqa: E402,F401
import core.remeshing  # noqa: E402,F401
import core.shape_opt  # noqa: E402,F401
from core.octree_cut import octree_frame_dict, sdf2octree  # noqa: E402,F401
from core.octree_hierarchy import hierarchical_extraction  # noqa: E402,F401

loaded = sorted(m for m in sys.modules if any(m == b or m.startswith(b + ".") for b in BLOCKED))
assert not loaded, loaded
print("OK")
"""


def test_octree_modules_import_without_triposg():
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    r = subprocess.run(
        [sys.executable, "-c", _PROBE, str(WRAPPER_ROOT)],
        cwd=str(WRAPPER_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert r.returncode == 0 and r.stdout.strip().endswith("OK"), r.stdout[-3000:] + r.stderr[-3000:]
