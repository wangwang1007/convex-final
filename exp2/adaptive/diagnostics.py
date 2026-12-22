"""Causal peer-replacement test and instrumented forward passes, separate from timing."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp2 import common as c
from exp2.adaptive.solver import solve, BatchQP
import argparse

OUT = c.ROOT / "adaptive"


def peers():
    rows = []
    for seed in range(10):
        n, m, tol = 25, 50, 1e-5
        tensors = c.data(n, m, seed, requires_grad=False)[:5]
        for group in ("G0", "G2"):
            for steps in (51, 101, 201):
                ref = None
                for label, idx in (("alone", [0]), ("copies", [0]*32),
                                   ("peers", list(range(32))),
                                   ("reverse", [0]+list(range(31, 0, -1)))):
                    trace = []
                    args = [t[idx] for t in tensors]
                    x, z, y, _ = solve(*args, tol, group=group, trace=trace, limit=steps, keep_going=True)
                    if ref is None:
                        ref = x[0]
                    Q, p, A, lo, hi = [t[0] for t in args]
                    primal = (A@x[0]-z[0]).abs().max().item()
                    dual = (Q@x[0]+p+A.T@y[0]).abs().max().item()
                    last = trace[-1]
                    rows.append(dict(n=n, m=m, exp=5, seed=seed, group=group, steps=steps,
                                     peers=label, batch=len(idx), rho0=trace[0]["target_old"],
                                     ratio=last["target_ratio"], crossed=last["crossed"],
                                     changed=last["changed"], rho=last["target_new"],
                                     primal=primal, dual=dual, distance=(x[0]-ref).norm().item(),
                                     x0=x[0, 0, 0].item()))
        c.save_rows(OUT / "peers.csv", rows)
    print("Peer interventions:", len(rows))


def profile(sizes):
    checks, summary = [], []
    for n in sizes:
        for m in (n, 2*n):
            for exp in (3, 5):
                for seed in range(3):
                    for group in ("G0", "G1", "G2", "G3"):
                        trace, tol = [], 10.**-exp
                        layer = BatchQP(tol, group=group, trace=trace)
                        timing = c.measure(group, layer, c.data(n, m, seed), tol)[0]
                        ids = dict(n=n, m=m, exp=exp, seed=seed, group=group)
                        checks.extend({**ids, **t} for t in trace)
                        row = {**ids, **layer.stats, **timing}
                        row.update(calls=sum(t["matrices"] > 0 for t in trace),
                                   triggers=sum(t["trigger"] for t in trace),
                                   checks=len(trace), stops=sum(t["stop_trigger"] > 0 for t in trace))
                        for key in ("crossed", "changed", "refactor_s"):
                            row[key] = sum(t[key] for t in trace)
                        row["fraction"] = row["refactor_s"]/row["total"]
                        summary.append(row)
                c.save_rows(OUT / "profile.csv", summary)
                c.save_rows(OUT / "checks.csv", checks)
                print("profile", n, m, exp, len(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=(25, 100))
    parser.add_argument("--only", choices=("peers", "profile"))
    args = parser.parse_args()
    if args.only != "profile":
        peers()
    if args.only != "peers":
        profile(args.sizes)
