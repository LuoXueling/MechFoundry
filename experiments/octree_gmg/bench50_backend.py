"""Run baselines/bench50_subset/run_baseline.py with another assembled backend.

``run_baseline.py`` has no backend switch.  This wrapper imports it, adds
``cg_backend_assembled=<MF_BENCH_BACKEND>`` (default ``"gmg"``) to every rung's
overrides, and makes the parent start its children through this file, so the
override reaches the timed solve (``MF_BENCH_BACKEND=rung`` keeps each entry's
own rung).  ``MF_BENCH_EXTRA`` adds entries outside the subset.  All other
options are run_baseline's:

    MF_REPO=<worktree> python bench50_backend.py --compare --objects claw-hammer \\
        --gpu 1 --gpu-run .../gpu_run.sh --tag c5b_gmg
"""

import os
import subprocess
import sys
from pathlib import Path

BENCH = Path(os.environ.get("MF_BENCH50_DIR", "/mnt/hdd/xl2254/mechfoundry-ipc/baselines/bench50_subset"))
sys.path.insert(0, str(BENCH))
import run_baseline as rb  # noqa: E402

backend = os.environ.get("MF_BENCH_BACKEND", "gmg")
for spec in rb.RUNGS.values():
    if backend == "rung":
        # each entry's own rung of today's AMGX ladder; rungs without a backend
        # pin "amgx" (the default is "gmg" since C5c)
        spec.setdefault("overrides", {}).setdefault("cg_backend_assembled", "amgx")
    else:
        spec.setdefault("overrides", {})["cg_backend_assembled"] = backend

# Entries outside the subset (C5c stress cases): MF_BENCH_EXTRA names a folder
# with index.json (same schema as cases/index.json) and the case files.
_extra = os.environ.get("MF_BENCH_EXTRA")
if _extra:
    import json

    _orig_load_case = rb.load_case

    def _load_case(obj, depth):
        try:
            return _orig_load_case(obj, depth)
        except KeyError:
            root = Path(_extra)
            entry = json.loads((root / "index.json").read_text())[f"{obj}_d{depth}"]
            rb.CASES = root  # the child records the case file's path and hash from here
            return entry, json.loads((root / entry["case_file"]).read_text())

    rb.load_case = _load_case

_orig_run = subprocess.run
_rb_file = str(Path(rb.__file__).resolve())


def _run(cmd, *a, **k):
    if isinstance(cmd, list):
        cmd = [str(Path(__file__).resolve()) if str(c) == _rb_file else c for c in cmd]
    return _orig_run(cmd, *a, **k)


rb.subprocess.run = _run

if __name__ == "__main__":
    rb.main()
