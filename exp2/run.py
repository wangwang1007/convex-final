"""Reproduce Section 4.2. One checkpoint per completed batch, resumable."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exp2.common import ROOT, SIZES, SOLVERS, data, measure, model, records, save_rows
import argparse
import gc
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", type=int, nargs="+", choices=(*SIZES, 750), default=SIZES)
    p.add_argument("--solvers", nargs="+", choices=SOLVERS, default=SOLVERS)
    p.add_argument("--seeds", type=int, nargs="+", default=range(10))
    p.add_argument("--minutes", type=float)
    p.add_argument("--retry", action="store_true")
    p.add_argument("--factors", type=int, nargs="+", choices=(1, 2), default=(1, 2))
    p.add_argument("--exponents", type=int, nargs="+", choices=(3, 5), default=(3, 5))
    p.add_argument("--allow-large", action="store_true",
                   help="Enable high-memory runs for workstations with sufficient RAM")
    args = p.parse_args()
    start = time.monotonic()
    path = ROOT / "results/raw.csv"
    table = records(path)
    key = ("n", "m", "exp", "seed", "solver")
    index = {tuple(str(row[k]) for k in key): j for j, row in enumerate(table)}
    for n in args.sizes:
        layers = {}
        for factor in args.factors:
            m = factor*n
            for exp in args.exponents:
                tol = 10.**-exp
                for seed in args.seeds:
                    for name in args.solvers:
                        if name == "CVXPYLayers" and n > 500:
                            continue
                        if not args.allow_large and ((name == "QPTH" and m > 1000)
                                or (name == "CVXPYLayers" and n > 250)
                                or (name == "SCQPTH" and m > 1500)):
                            if seed == args.seeds[0]:
                                print("RAM guard", n, m, exp, name)
                            continue
                        values = (n, m, exp, seed, name)
                        uid = tuple(map(str, values))
                        j = index.get(uid)
                        if j is not None and not (args.retry and not table[j]["total"]):
                            continue
                        if args.minutes and time.monotonic()-start >= 60*args.minutes:
                            return
                        row = dict(zip(key, values))
                        try:
                            if name not in layers:
                                layers[name] = model(name, n, m, tol)
                            stats = measure(name, layers[name], data(n, m, seed), tol)[0]
                            row.update(stats)
                        except Exception as exc:
                            row.update(forward="", backward="", total="", finite=0,
                                       max_violation="", warnings=repr(exc)[:400])
                            print("FAILED", values, repr(exc), flush=True)
                        if j is None:
                            index[uid] = len(table)
                            table.append(row)
                        else:
                            table[j] = row
                        save_rows(path, table)
                        if n >= 250:
                            gc.collect()
                layers.clear()
                print(f"n={n} m={m} exp={exp} rows={len(table)} elapsed={time.monotonic()-start:.1f}s")


if __name__ == "__main__":
    main()
