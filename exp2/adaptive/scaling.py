"""Positive row rescalings leave the QP unchanged. Test both x and its derivative."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp2.common import ROOT, data, torch, measure, save_rows, records
from exp2.gradient.reference import reference, metrics
from exp2.adaptive.solver import BatchQP
import argparse

OPTIONS = {
    "G0": dict(group="G0"),
    "G3": dict(group="G3"),
    "canonical-G0": dict(group="G0", normalize_rows=True),
    "canonical-G3": dict(group="G3", normalize_rows=True),
    "none": dict(group="G3", scale="none"),
    "ruiz": dict(group="G3", scale="ruiz"),
    "paper": dict(group="G3", scale="paper"),
}


def inputs(n, m, seed, spread):
    Q, p, A, lo, hi = data(n, m, seed, requires_grad=False)[:5]
    rng = torch.Generator().manual_seed(7100+seed)
    weights = torch.logspace(-spread, spread, m, dtype=A.dtype)
    weights = torch.stack([weights[torch.randperm(m, generator=rng)] for _ in range(len(Q))])[:, :, None]
    As, ls, us = A*weights, lo*weights, hi*weights
    return (Q.requires_grad_(), p.requires_grad_(), As.requires_grad_(), ls, us, None, None), (A, lo, hi)


def main(sizes, factors, seeds, names, spreads):
    path = ROOT / "adaptive/scaling.csv"
    rows = records(path)
    seen = {(int(t["n"]), int(t["m"]), int(t["seed"]), t["solver"], int(t["spread"])) for t in rows}
    tol = 1e-5
    for n in sizes:
        for factor in factors:
            m = n*factor
            for spread in spreads:
                layers = {}
                for seed in seeds:
                    ref = reference(n, m, seed)
                    k = (seed+factor+spread) % len(names)
                    for name in names[k:]+names[:k]:
                        uid = (n, m, seed, name, spread)
                        if uid in seen:
                            continue
                        if name not in layers:
                            layers[name] = BatchQP(tol, **OPTIONS[name])
                            measure(name, layers[name], inputs(n, m, 42, spread)[0], tol)
                        qp, (A, lo, hi) = inputs(n, m, seed, spread)
                        stats, x, dp, dQ = measure(name, layers[name], qp, tol)
                        ax = A @ x
                        violation = torch.maximum(lo-ax, ax-hi).clamp_min(0).max().item()
                        rows.append(dict(n=n, m=m, seed=seed, solver=name, spread=spread,
                                         original_violation=violation, **layers[name].stats, **stats,
                                         **metrics(ref, x, dp, dQ)))
                        save_rows(path, rows)
                        seen.add(uid)
                    print(n, m, spread, seed, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[25, 50])
    parser.add_argument("--factors", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10, 15)))
    parser.add_argument("--methods", choices=list(OPTIONS), nargs="+", default=list(OPTIONS)[:4])
    parser.add_argument("--spreads", type=int, nargs="+", default=[0, 3])
    arg = parser.parse_args()
    main(arg.sizes, arg.factors, arg.seeds, arg.methods, arg.spreads)
