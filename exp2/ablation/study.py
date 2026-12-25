"""Matched trigger, refactorization and solver comparisons."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import time
from exp2 import common as c
from exp2.gradient.reference import metrics, reference
from exp2.adaptive.solver import BatchQP

OUT = c.ROOT / "ablation"
SETS = {
    "ablation": ("G0", "G1", "G2", "G3", "fixed", "rescaled"),
    "cross": ("SCQPTH", "G3", "QPTH", "CVXPYLayers"),
    "switch": ("G0", "G2", "G3", "switch"),
    "mechanism": ("G0", "live", "G0-rescaled", "G3", "fixed", "G3-t2", "G3-t2-rescaled"),
    "active": ("G2-t2-rescaled", "G3-t2-rescaled", "switch-t2-rescaled"),
    "holdout": ("SCQPTH", "G0", "fixed", "G0-t2-rescaled", "live-t2-rescaled",
                "G3-t2-rescaled"),
    "larger": ("SCQPTH", "fixed", "G3-t2-rescaled"),
}


def build(name, n, m, tol):
    if name in c.SOLVERS:
        return c.model(name, n, m, tol)
    if name == "rescaled":
        return BatchQP(tol, group="G3", rescale=True)
    if name == "G0-rescaled":
        return BatchQP(tol, group="G0", rescale=True)
    if name in ("G0-t2-rescaled", "live-t2-rescaled"):
        return BatchQP(tol, group=name.split("-")[0], threshold=2., rescale=True)
    if name in ("G3-t2", "G3-t2-rescaled", "G2-t2-rescaled"):
        return BatchQP(tol, group=name[:2], threshold=2., rescale=name.endswith("rescaled"))
    if name in ("switch", "switch-t2-rescaled"):
        cuts = {int(t["n"]): float(t["cutoff"]) for t in c.records(c.ROOT / "adaptive/crossover.csv")}
        return BatchQP(tol, group="switch", switch=cuts[n], threshold=10. if name=="switch" else 2.,
                       rescale=name.endswith("rescaled"))
    return BatchQP(tol, group=name)


def trial(n, m, seed, name, layer, tol, ref):
    info, x, dp, dQ = c.measure(name, layer, c.data(n, m, seed), tol)
    stats = dict(steps="", refactors="", converged="", infeasible="", primal="", dual="")
    if isinstance(layer, BatchQP):
        stats.update(layer.stats)
    return {**stats, **info, **metrics(ref, x, dp, dQ)}


def study(mode, sizes, factors, exps, seeds, minutes):
    names = SETS[mode]
    path = (c.ROOT / "cross" if mode == "cross" else OUT) / (mode+".csv")
    rows = c.records(path)
    seen = {(int(t["n"]), int(t["m"]), int(t["exp"]), int(t["seed"]), t["solver"]) for t in rows}
    start = time.monotonic()
    for n in sizes:
        for factor in factors:
            m = factor*n
            for exp in exps:
                tol = 10.**-exp
                layers = {}
                for seed in seeds:
                    # Keep the original holdout positions. Two other timing
                    # slots were outside this study and are left unmeasured.
                    slots = names + (None, None) if mode == "holdout" else names
                    k = (seed+factor+exp) % len(slots)
                    order = slots[k:]+slots[:k]
                    ref = None
                    for pos, name in enumerate(order):
                        if name is None:
                            continue
                        uid = (n, m, exp, seed, name)
                        if uid in seen:
                            continue
                        if minutes and time.monotonic()-start > 60*minutes:
                            return
                        if ref is None:
                            ref = reference(n, m, seed)
                        if name not in layers:
                            layers[name] = build(name, n, m, tol)
                            c.measure(name, layers[name], c.data(n, m, 42), tol)
                        row = dict(n=n, m=m, exp=exp, seed=seed, solver=name, order=pos)
                        row.update(trial(n, m, seed, name, layers[name], tol, ref))
                        rows.append(row)
                        seen.add(uid)
                        c.save_rows(path, rows)
                    if ref is not None:
                        print(mode, n, m, exp, seed, len(rows), round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--modes", choices=list(SETS), nargs="+", default=["ablation"])
    p.add_argument("--sizes", type=int, nargs="+", default=[25, 50, 100])
    p.add_argument("--factors", type=int, nargs="+", default=[1, 2])
    p.add_argument("--exponents", type=int, nargs="+", default=[3, 5])
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--minutes", type=float, help="Per mode")
    args = p.parse_args()
    for mode in args.modes:
        seeds = args.seeds or (range(20, 25) if mode in ("holdout", "larger") else range(10, 15))
        study(mode, args.sizes, args.factors, args.exponents, seeds, args.minutes)
