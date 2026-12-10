"""Tables for C5b/C5c from bench_gmg_nitsche.py results (no GPU).

    python summarize_c5b.py <results_dir>
"""

import json
import statistics
import sys
from pathlib import Path


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def f(x, nd=3):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def main(d):
    d = Path(d)
    rows, allits, conv, n = [], [], 0, 0
    first = {}
    for m in ("sphere", "beam", "bunny"):
        for p in ("f32", "f64"):
            for dep in (6, 7, 8):
                fp = d / f"{m}_d{dep}_{p}.json"
                if not fp.exists():
                    rows.append(f"| {m} d{dep} {p} | missing | | | | | | | | | |")
                    continue
                r = json.loads(fp.read_text())
                S = r["systems"]
                its = [s["gmg"].get("iterations") for s in S]
                ok = [bool(s["gmg"].get("converged")) for s in S]
                n += len(S)
                conv += sum(ok)
                allits += [i for i, o in zip(its, ok) if o]
                s0 = S[0] if S else {}
                first[(m, p, dep)] = its[0] if its else None
                upd = [s["update"].get("update_values_s") for s in S[2:]]
                sol = [s["gmg"].get("solve_s") for s in S[1:]]
                setup = s0.get("update", {}).get("setup_topology_s", 0) + \
                    s0.get("update", {}).get("update_detail", {}).get("symbolic_s", 0)
                am = s0.get("amgx") or {}
                amg = "—"
                if am:
                    amg = (f"{am['warm']['its']} / {am['cold']['s']:.2f} / {am['resetup']['s']:.2f} / "
                           f"{am['warm']['s']:.2f}")
                elif s0.get("amgx_error"):
                    amg = "error"
                extra = ""
                if p == "f64":
                    extra = f"fcg {med([s.get('gmg_fcg', {}).get('iterations') for s in S])}"
                    h = [s.get("gmg_h64", {}).get("iterations") for s in S]
                    if any(x is not None for x in h):
                        extra += f", f64-hier {med(h)}"
                rows.append(
                    f"| {m} d{dep} {p} | {s0.get('dofs', '—')} | {its} | {sum(ok)}/{len(S)} | "
                    f"{f(s0.get('operator_complexity'), 2)} | {f(setup, 2)} | {f(med(upd))} | {f(med(sol))} | "
                    f"{f(s0.get('vcycle_s'), 4)} | {amg} | {r.get('newton_iterations')} | {r.get('peak_mib')} | {extra} |")
    print("| case | DOFs | GMG PCG its per Newton system | converged | OC | setup s | update s (med) | "
          "solve s (med) | V-cycle s | AMGX its / cold / resetup / warm s | Newton | peak MiB | f64 variants |")
    print("|" + "---|" * 13)
    print("\n".join(rows))
    print()
    for m in ("sphere", "beam", "bunny"):
        for p in ("f32", "f64"):
            a, b = first.get((m, p, 6)), first.get((m, p, 8))
            if a and b:
                print(f"growth d6->d8 {m} {p}: {a} -> {b} = {b / a:.2f}x")
    if allits:
        allits.sort()
        p95 = allits[min(len(allits) - 1, int(round(0.95 * (len(allits) - 1))))]
        print(f"systems {n}, converged {conv}, median its {statistics.median(allits)}, p95 {p95}, max {allits[-1]}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
