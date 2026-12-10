#!/usr/bin/env python
"""Compare a golden run set with the reference goldens (no GPU needed).

Three commands, matching the plan's change policy:

  noise A B --out FILE
                    measure run-to-run noise from two runs of the same code and
                    store it in FILE (required).  The refactor check's
                    tolerances come from here.  The shared <golden_dir>/noise.json
                    is refused unless --force-shared is given.
  check RUN         refactor gate: PASS only if every case reproduces the
                    reference -- topology bit for bit, fields, objective and
                    gradient histories within factor x noise (bit-identical where
                    the noise is zero), Newton and AMGX iteration totals within
                    factor x their noise.  Exit code 1 on FAIL.
  report RUN        change report for a replacement: per case the field
                    differences, Newton and AMGX iteration changes, objective and
                    gradient history differences, topology changes and timing
                    changes (wall and per phase), with the noise for scale.

RUN and REF are set directories (<golden_dir>/sets/<tag>) or tags.  REF defaults
to <golden_dir>/reference (a symlink to the current reference set).
Options: --golden-dir DIR (env MF_GOLDEN_DIR)  --ref REF  --noise FILE (read by
         check/report; default <golden_dir>/noise.json)  --factor F (default 10)
         --json OUT  --md OUT  --out FILE (noise)  --force-shared (noise)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

GOLDEN_DIR = Path(
    os.environ.get("MF_GOLDEN_DIR", "/mnt/hdd/xl2254/mechfoundry-ipc/baselines/goldens")
)


def _set_dir(gdir, name):
    p = Path(name)
    if p.is_dir():
        return p
    q = gdir / "sets" / name
    if q.is_dir():
        return q
    raise SystemExit(f"no such run set: {name}")


def _load(set_dir, case):
    d = set_dir / case
    res = d / "result.json"
    if not res.is_file():
        return None, {}
    rec = json.loads(res.read_text())
    f = d / "fields.npz"
    fields = dict(np.load(f)) if f.is_file() else {}
    return rec, fields


def _cases(*set_dirs):
    names = None
    for s in set_dirs:
        cs = {p.name for p in s.iterdir() if (p / "result.json").is_file()}
        names = cs if names is None else names & cs
    return sorted(names or [])


def _field_diff(a, r):
    a = np.asarray(a, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    if a.shape != r.shape:
        return {"shape_ref": list(r.shape), "shape_run": list(a.shape)}
    d = a - r
    nr = float(np.linalg.norm(r))
    mr = float(np.abs(r).max()) if r.size else 0.0
    md = float(np.abs(d).max()) if d.size else 0.0
    return {"bit_identical": bool(np.array_equal(a, r)), "max_abs": md,
            "rel_linf": md / mr if mr > 0 else md,
            "rel_l2": float(np.linalg.norm(d)) / nr if nr > 0 else float(np.linalg.norm(d))}


def _hist_diff(a, r):
    """Max relative difference of two scalar histories (length mismatch noted)."""
    n = min(len(a), len(r))
    if n == 0:
        return {"n_ref": len(r), "n_run": len(a), "max_rel": 0.0 if len(a) == len(r) else None}
    av = np.asarray(a[:n], dtype=np.float64)
    rv = np.asarray(r[:n], dtype=np.float64)
    rel = np.abs(av - rv) / np.maximum(np.abs(rv), 1e-300)
    return {"n_ref": len(r), "n_run": len(a), "max_rel": float(rel.max()),
            "first_rel": float(rel[0]), "last_rel": float(rel[-1]),
            "bit_identical": bool(len(a) == len(r) and np.array_equal(av, rv))}


def _topologies(rec):
    """All topology hashes a case recorded, in order, with a label."""
    out = []
    for key in ("pre_trim_topology", "topology", "outer_topology",
                "topology_final_inner", "topology_final_outer"):
        if key in rec:
            out.append((key, rec[key]))
    for i, m in enumerate(rec.get("outer_meshes", [])):
        out.append((f"outer[{i}]", m))
    for i, s in enumerate(rec.get("trimmed_steps", [])):
        out.append((f"inner_step[{i}]", s["inner_topology"]))
    return out


def _phase_totals(rec):
    return {k: v["total_s"] for k, v in (rec.get("phase_timings") or {}).items()}


def diff_case(ref, rf, run, uf):
    """Every difference measure between two results of one case."""
    out = {"error_ref": ref.get("error"), "error_run": run.get("error")}
    tr, tu = dict(_topologies(ref)), dict(_topologies(run))
    topo = {}
    for k in sorted(set(tr) | set(tu)):
        a, b = tr.get(k), tu.get(k)
        if a is None or b is None:
            topo[k] = {"present_ref": a is not None, "present_run": b is not None}
        else:
            topo[k] = {"equal": a["hash"] == b["hash"],
                       "counts_ref": {c: a[c] for c in a if c != "hash"},
                       "counts_run": {c: b[c] for c in b if c != "hash"}}
    out["topology"] = topo
    out["topology_equal"] = all(v.get("equal", False) for v in topo.values())
    out["fields"] = {k: _field_diff(uf[k], rf[k]) for k in sorted(set(rf) & set(uf))}
    out["fields_missing"] = sorted(set(rf) ^ set(uf))

    nr = [s["newton_iterations"] for s in ref.get("newton_solves", [])]
    nu = [s["newton_iterations"] for s in run.get("newton_solves", [])]
    out["newton"] = {"per_solve_ref": nr, "per_solve_run": nu,
                     "total_ref": sum(nr), "total_run": sum(nu),
                     "delta": sum(nu) - sum(nr)}
    fr = [s["residuals"][-1] for s in ref.get("newton_solves", []) if s["residuals"]]
    fu = [s["residuals"][-1] for s in run.get("newton_solves", []) if s["residuals"]]
    out["final_residuals"] = _hist_diff(fu, fr)
    lr = [s["iterations"] for s in ref.get("linear_solves", [])]
    lu = [s["iterations"] for s in run.get("linear_solves", [])]
    out["amgx"] = {"total_ref": sum(lr), "total_run": sum(lu), "delta": sum(lu) - sum(lr),
                   "solves_ref": len(lr), "solves_run": len(lu),
                   "setups_ref": ref.get("amgx_setups"), "setups_run": run.get("amgx_setups"),
                   "per_solve_ref": lr, "per_solve_run": lu}
    obr = [e["objective"] for e in ref.get("objective_evals", []) if e.get("taped")]
    obu = [e["objective"] for e in run.get("objective_evals", []) if e.get("taped")]
    out["objective"] = _hist_diff(obu, obr)
    out["objective_history"] = _hist_diff(run.get("objective_history", []),
                                          ref.get("objective_history", []))
    out["se"] = _hist_diff([e["se"] for e in run.get("objective_evals", []) if e.get("taped")],
                           [e["se"] for e in ref.get("objective_evals", []) if e.get("taped")])
    out["gradient_l2"] = _hist_diff([g["l2"] for g in run.get("gradients", [])],
                                    [g["l2"] for g in ref.get("gradients", [])])
    pr, pu = _phase_totals(ref), _phase_totals(run)
    out["timing"] = {
        "wall_ref": ref.get("wall_s"), "wall_run": run.get("wall_s"),
        "solve_wall_ref": sum(s["wall_s"] for s in ref.get("newton_solves", [])),
        "solve_wall_run": sum(s["wall_s"] for s in run.get("newton_solves", [])),
        "trimmed_steps_ref": [s["wall_s"] for s in ref.get("trimmed_steps", [])],
        "trimmed_steps_run": [s["wall_s"] for s in run.get("trimmed_steps", [])],
        "phases": {k: {"ref": pr.get(k), "run": pu.get(k)} for k in sorted(set(pr) | set(pu))},
    }
    return out


def diff_sets(ref_dir, run_dir):
    out = {}
    for case in _cases(ref_dir, run_dir):
        ref, rf = _load(ref_dir, case)
        run, uf = _load(run_dir, case)
        out[case] = diff_case(ref, rf, run, uf)
    return out


# ---------------------------------------------------------------------------
# noise
# ---------------------------------------------------------------------------


def noise_from(diff):
    """Per case: the measures the refactor check bounds, from a run-vs-run diff."""
    out = {}
    for case, d in diff.items():
        out[case] = {
            "topology_equal": d["topology_equal"],
            # Per mesh: did it reproduce?  Shape-optimization remeshes are not
            # deterministic (f32 noise in the gradient moves the next surface
            # across cell corners), so later meshes may differ run to run.
            "topology": {k: bool(v.get("equal", False)) for k, v in d["topology"].items()},
            "fields": {k: {"rel_linf": v.get("rel_linf"), "rel_l2": v.get("rel_l2"),
                           "bit_identical": v.get("bit_identical"),
                           "comparable": "shape_ref" not in v}
                       for k, v in d["fields"].items()},
            "objective_max_rel": d["objective"].get("max_rel"),
            "objective_history_max_rel": d["objective_history"].get("max_rel"),
            "gradient_l2_max_rel": d["gradient_l2"].get("max_rel"),
            "newton_total_abs_delta": abs(d["newton"]["delta"]),
            "amgx_total_abs_delta": abs(d["amgx"]["delta"]),
            "wall_ratio": (d["timing"]["wall_run"] / d["timing"]["wall_ref"]
                           if d["timing"]["wall_ref"] else None),
        }
    return out


# ---------------------------------------------------------------------------
# check (refactor gate)
# ---------------------------------------------------------------------------


def _within(value, noise, factor):
    if value is None:
        return True
    if noise is None:
        noise = 0.0
    return value <= factor * noise


def _step_index(key):
    """Iteration index of a per-step topology key (outer[i], inner_step[i])."""
    if "[" in key and key.endswith("]"):
        try:
            return int(key[key.index("[") + 1:-1])
        except ValueError:
            return None
    return None


def check(diff, noise, factor):
    verdicts = {}
    for case, d in diff.items():
        n = noise.get(case, {})
        fails = []
        if d["error_run"] and not d["error_ref"]:
            fails.append(f"run failed: {d['error_run'][:200]}")
        # A mesh must reproduce bit for bit if it reproduced between the two
        # noise runs.  In shape optimization the first remesh that differs
        # between noise runs starts a different trajectory, so from that
        # iteration on (and for the final meshes) topology is not judged.
        ntopo = n.get("topology", {})
        noisy_steps = [_step_index(k) for k, eq in ntopo.items()
                       if not eq and _step_index(k) is not None]
        first_noisy = min(noisy_steps) if noisy_steps else None
        noisy_final = any(not eq for k, eq in ntopo.items() if k.startswith("topology_final"))

        def judged(k):
            if not ntopo.get(k, True):
                return False
            i = _step_index(k)
            if first_noisy is not None and i is not None and i >= first_noisy:
                return False
            if k.startswith("topology_final") and (noisy_final or first_noisy is not None):
                return False
            return True

        bad = [k for k, v in d["topology"].items()
               if not v.get("equal", False) and judged(k)]
        if bad:
            fails.append(f"topology differs: {bad[:6]}")
        for k, v in d["fields"].items():
            nf = n.get("fields", {}).get(k) or {}
            if not nf.get("comparable", True):
                continue  # its mesh is not reproducible run to run
            if k.endswith("_final") and (first_noisy is not None or noisy_final):
                continue  # lives on a final mesh of a non-reproducible trajectory
            if "shape_ref" in v:
                fails.append(f"field {k} shape {v['shape_run']} != {v['shape_ref']}")
                continue
            nz = nf.get("rel_linf")
            if not _within(v["rel_linf"], nz, factor):
                fails.append(f"field {k} rel_linf {v['rel_linf']:.3e} > {factor} x noise {nz or 0:.3e}")
        for key, nkey in (("objective", "objective_max_rel"),
                          ("objective_history", "objective_history_max_rel"),
                          ("gradient_l2", "gradient_l2_max_rel")):
            h = d[key]
            if h.get("n_ref") != h.get("n_run"):
                fails.append(f"{key} length {h.get('n_run')} != {h.get('n_ref')}")
            elif not _within(h.get("max_rel"), n.get(nkey), factor):
                fails.append(f"{key} max rel {h['max_rel']:.3e} > {factor} x noise {n.get(nkey) or 0:.3e}")
        if not _within(abs(d["newton"]["delta"]), n.get("newton_total_abs_delta"), factor):
            fails.append(f"Newton total {d['newton']['total_run']} vs {d['newton']['total_ref']}")
        if not _within(abs(d["amgx"]["delta"]), n.get("amgx_total_abs_delta"), factor):
            fails.append(f"AMGX total {d['amgx']['total_run']} vs {d['amgx']['total_ref']}")
        verdicts[case] = {"pass": not fails, "failures": fails}
    return verdicts


# ---------------------------------------------------------------------------
# report (replacement change report)
# ---------------------------------------------------------------------------


def _fmt(x, f="{:.3e}"):
    if x is None:
        return "-"
    if isinstance(x, float) and math.isnan(x):
        return "nan"
    return f.format(x) if isinstance(x, (int, float)) else str(x)


def report_md(diff, noise, title):
    L = [f"# {title}", ""]
    L.append("## Summary")
    L.append("")
    L.append("| case | topology | max field rel_linf (noise) | Newton ref→run | AMGX ref→run | "
             "objective max rel (noise) | wall s ref→run |")
    L.append("|---|---|---|---|---|---|---|")
    for case, d in diff.items():
        n = noise.get(case, {})
        worst, wname = 0.0, None
        for k, v in d["fields"].items():
            if v.get("rel_linf") is not None and v["rel_linf"] >= worst:
                worst, wname = v["rel_linf"], k
        nz = (n.get("fields", {}).get(wname) or {}).get("rel_linf") if wname else None
        topo = "same" if d["topology_equal"] else "**changed**"
        obj = d["objective"]
        L.append(
            f"| {case} | {topo} | {_fmt(worst)} {wname or ''} ({_fmt(nz)}) | "
            f"{d['newton']['total_ref']}→{d['newton']['total_run']} | "
            f"{d['amgx']['total_ref']}→{d['amgx']['total_run']} | "
            f"{_fmt(obj.get('max_rel'))} ({_fmt(n.get('objective_max_rel'))}) | "
            f"{_fmt(d['timing']['wall_ref'], '{:.1f}')}→{_fmt(d['timing']['wall_run'], '{:.1f}')} |")
    for case, d in diff.items():
        L += ["", f"## {case}", ""]
        if d["error_ref"] or d["error_run"]:
            L.append(f"- errors: ref `{d['error_ref']}`, run `{d['error_run']}`")
        changed = [k for k, v in d["topology"].items() if not v.get("equal", False)]
        L.append(f"- topology: {'bit-identical' if not changed else 'changed at ' + ', '.join(changed[:8])}")
        for k in changed[:4]:
            v = d["topology"][k]
            L.append(f"  - {k}: {v.get('counts_ref')} → {v.get('counts_run')}")
        L.append("- fields:")
        for k, v in d["fields"].items():
            if "shape_ref" in v:
                L.append(f"  - {k}: shape {v['shape_ref']} → {v['shape_run']} (not comparable)")
            else:
                L.append(f"  - {k}: rel_linf {_fmt(v['rel_linf'])}, rel_l2 {_fmt(v['rel_l2'])}, "
                         f"max_abs {_fmt(v['max_abs'])}{', bit-identical' if v['bit_identical'] else ''}")
        nw = d["newton"]
        L.append(f"- Newton iterations: {nw['total_ref']} → {nw['total_run']} "
                 f"(per solve {nw['per_solve_ref']} → {nw['per_solve_run']})")
        am = d["amgx"]
        L.append(f"- AMGX: {am['total_ref']} → {am['total_run']} iterations over "
                 f"{am['solves_ref']} → {am['solves_run']} solves; set-ups "
                 f"{am['setups_ref']} → {am['setups_run']}")
        for key in ("objective", "objective_history", "se", "gradient_l2", "final_residuals"):
            h = d[key]
            if h.get("n_ref") or h.get("n_run"):
                L.append(f"- {key}: n {h['n_ref']} → {h['n_run']}, max rel {_fmt(h.get('max_rel'))}, "
                         f"first {_fmt(h.get('first_rel'))}, last {_fmt(h.get('last_rel'))}")
        t = d["timing"]
        L.append(f"- wall: {_fmt(t['wall_ref'], '{:.2f}')} → {_fmt(t['wall_run'], '{:.2f}')} s; "
                 f"Newton solves {_fmt(t['solve_wall_ref'], '{:.2f}')} → "
                 f"{_fmt(t['solve_wall_run'], '{:.2f}')} s")
        if t["trimmed_steps_ref"]:
            L.append(f"- ShapeOptTrimmed steps (s): {[round(x, 3) for x in t['trimmed_steps_ref']]} → "
                     f"{[round(x, 3) for x in t['trimmed_steps_run']]}")
        ph = {k: v for k, v in t["phases"].items() if v["ref"] is not None or v["run"] is not None}
        if ph:
            L.append("- phases (s, total): " + "; ".join(
                f"{k} {_fmt(v['ref'], '{:.3f}')}→{_fmt(v['run'], '{:.3f}')}" for k, v in ph.items()))
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["noise", "check", "report"])
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--golden-dir", default=str(GOLDEN_DIR))
    ap.add_argument("--ref", default=None)
    ap.add_argument("--noise", default=None)
    ap.add_argument("--factor", type=float, default=10.0)
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--out", default=None, help="noise: output file (required)")
    ap.add_argument("--force-shared", action="store_true",
                    help="noise: allow --out to be the shared <golden_dir>/noise.json")
    a = ap.parse_args()
    gdir = Path(a.golden_dir)
    noise_path = Path(a.noise) if a.noise else gdir / "noise.json"

    if a.cmd == "noise":
        if len(a.sets) != 2:
            raise SystemExit("noise needs two run sets")
        if not a.out:
            raise SystemExit("noise needs an explicit output file: --out FILE "
                             "(--noise only names the file check/report read)")
        out = Path(a.out)
        shared = {(gdir / "noise.json").resolve(), (GOLDEN_DIR / "noise.json").resolve()}
        if out.resolve() in shared and not a.force_shared:
            raise SystemExit(f"refusing to overwrite the shared {out}: it is the reference "
                             "noise of the stored goldens.  Write your own file, or pass "
                             "--force-shared if replacing it was approved.")
        A, B = (_set_dir(gdir, s) for s in a.sets)
        n = noise_from(diff_sets(A, B))
        payload = {"sets": [str(A), str(B)], "cases": n}
        out.write_text(json.dumps(payload, indent=1))
        print(json.dumps(payload, indent=1))
        return 0

    run_dir = _set_dir(gdir, a.sets[0])
    ref_dir = _set_dir(gdir, a.ref) if a.ref else (gdir / "reference").resolve()
    noise = json.loads(noise_path.read_text())["cases"] if noise_path.is_file() else {}
    diff = diff_sets(ref_dir, run_dir)
    if a.json:
        Path(a.json).write_text(json.dumps(diff, indent=1, default=float))
    if a.cmd == "check":
        v = check(diff, noise, a.factor)
        ok = all(x["pass"] for x in v.values()) and bool(v)
        lines = [f"refactor check of {run_dir} against {ref_dir} (factor {a.factor} x noise)"]
        for case, x in v.items():
            lines.append(f"  {'PASS' if x['pass'] else 'FAIL'}  {case}")
            for f in x["failures"]:
                lines.append(f"        {f}")
        lines.append("RESULT: " + ("PASS" if ok else "FAIL"))
        print("\n".join(lines))
        if a.md:
            Path(a.md).write_text("\n".join(lines) + "\n")
        return 0 if ok else 1
    md = report_md(diff, noise, f"Change report: {run_dir.name} vs {ref_dir.name}")
    print(md)
    if a.md:
        Path(a.md).write_text(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
