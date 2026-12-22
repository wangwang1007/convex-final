"""Calibrate internal tolerances on seeds 0,1. Time held-out batches 10..14."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
from exp2 import common as c
from exp2.ablation.study import build, trial, reference

OUT = c.ROOT / "equal"

METHODS = ("SCQPTH", "G0", "G3", "fixed", "QPTH", "CVXPYLayers")
HOLDOUT = ("SCQPTH", "fixed", "G0-t2-rescaled", "G3-t2-rescaled")


def calibrate(n, m, name, log):
    values = []
    for exp in range(3, 13):
        tol = 10.**-exp
        layer = build(name, n, m, tol)
        errors = []
        capped = 0
        for seed in (0, 1):
            row = trial(n, m, seed, name, layer, tol, reference(n, m, seed))
            errors.append(row["worst"] if row["finite"] else float("inf"))
            capped += row["steps"] == 10000
            log.append(dict(n=n, m=m, solver=name, exp=exp, seed=seed, worst=errors[-1],
                            steps=row["steps"], finite=row["finite"], ref_kkt=row["ref_kkt"]))
        values.append((max(errors), exp))
        if max(errors) <= 1e-5 or capped == 2:
            break
    selection = []
    for target in (3, 5):
        qualifying = [pair for pair in values if pair[0] <= 10.**-target]
        worst, exp = qualifying[0] if qualifying else min(values)
        selection.append(dict(n=n, m=m, solver=name, target=target, exp=exp,
                              calibration_worst=worst, cal_pass=int(bool(qualifying))))
    print("calibrated", n, m, name, [s["exp"] for s in selection], flush=True)
    return selection


def main(sizes, factors, methods, confirm=False):
    prefix = "new_" if confirm else ""
    path = OUT / (prefix+"equal.csv")
    spath = OUT / (prefix+"selection.csv")
    lpath = OUT / (prefix+"calibration.csv")
    log = c.records(lpath)
    selection = c.records(spath)
    tests = c.records(path)
    seen = {(int(r["n"]), int(r["m"]), r["solver"]) for r in selection}
    done = {(int(r["n"]), int(r["m"]), r["solver"], int(r["exp"]), int(r["seed"])) for r in tests}
    for n in sizes:
        for factor in factors:
            m = n*factor
            for name in methods:
                if (n, m, name) not in seen:
                    selection.extend(calibrate(n, m, name, log))
                    c.save_rows(lpath, log)
                    c.save_rows(spath, selection)
                    seen.add((n, m, name))

    for n in sizes:
        for factor in factors:
            m = n*factor
            plan = {}
            for r in selection:
                if int(r["n"]) == n and int(r["m"]) == m and r["solver"] in methods:
                    plan.setdefault((r["solver"], int(r["exp"])), []).append(int(r["target"]))
            layers = {}
            for seed in (range(20, 25) if confirm else range(10, 15)):
                ref = reference(n, m, seed)
                keys = list(plan)
                k = (seed*3+factor) % len(keys)
                for pos, (name, exp) in enumerate(keys[k:]+keys[:k]):
                    if (n, m, name, exp, seed) in done:
                        continue
                    tol = 10.**-exp
                    if (name, exp) not in layers:
                        layer = build(name, n, m, tol)
                        c.measure(name, layer, c.data(n, m, 42), tol)
                        layers[(name, exp)] = layer
                    row = trial(n, m, seed, name, layers[(name, exp)], tol, ref)
                    for target in plan[(name, exp)]:
                        ok = row["finite"] and row["worst"] <= 10.**-target
                        tests.append(dict(n=n, m=m, seed=seed, solver=name, exp=exp, target=target,
                                          order=pos, passed=int(ok), **row))
                    c.save_rows(path, tests)
                print("test", n, m, seed, len(tests), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", type=int, nargs="+", default=[25, 50])
    p.add_argument("--factors", type=int, nargs="+", default=[1, 2])
    p.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    p.add_argument("--confirm", action="store_true", help="Compare selected methods on fresh seeds 20..24")
    args = p.parse_args()
    main(args.sizes, args.factors, HOLDOUT if args.confirm else args.methods, args.confirm)
