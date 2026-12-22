"""Measure the subset-vs-full LU crossover on calibration seeds only."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp2.common import ROOT, data, torch, save_rows, np
from exp2.adaptive.solver import refactor, scales
from time import perf_counter


def main():
    results, cuts = [], []
    for n in (25, 50, 100, 250):
        for seed in (0, 1):
            Q, _, A = data(n, 2*n, seed, requires_grad=False)[:3]
            d, e = scales(Q, A, "original")
            Q, A = d*Q*d.mT, e*(A*d.mT)
            ATA = A.mT @ A
            rho = torch.ones((32, 1, 1), dtype=Q.dtype)
            rng = torch.Generator().manual_seed(1000+seed)
            indices = torch.randperm(32, generator=rng)
            for k in [1, 2, 4, 8, 12, 16, 20, 24, 28, 32]:
                mask = torch.zeros_like(rho, dtype=torch.bool)
                mask[indices[:k]] = True
                newrho = torch.where(mask, 2*rho, rho)
                lu, piv = torch.linalg.lu_factor(Q+rho*ATA)
                for repeat in range(-2, 9):
                    row = dict(n=n, batch=32, seed=seed, changed=k, repeat=repeat)
                    order = [("all", 0.), ("subset", 1.01)]
                    for method, cutoff in (order if repeat%2 == 0 else order[::-1]):
                        start = perf_counter()
                        u, p, _ = refactor(Q, ATA, newrho, lu, piv, mask, cutoff)
                        row[method] = perf_counter()-start
                        if repeat == -1:
                            if method == "all":
                                expected = u.clone()
                            else:
                                updated = u.clone()
                    if repeat == -1:
                        torch.testing.assert_close(expected, updated, rtol=1e-8, atol=1e-8)
                    if repeat >= 0:
                        results.append(row)
        subset = [r for r in results if r["n"] == n]
        options = sorted({r["changed"] for r in subset})+[33]
        # Equal weight for each change count. Use median costs across repeats.
        def cost(cut):
            return sum(np.median([r["subset" if k < cut else "all"] for r in subset
                                  if r["changed"] == k]) for k in options[:-1])
        selected = min(options, key=cost)
        cuts.append(dict(n=n, batch=32, cutoff=selected/32, first_full=selected,
                         calibrated=cost(selected), always_full=cost(1), always_subset=cost(33)))
        print(cuts[-1], flush=True)
        save_rows(ROOT / "adaptive/crossover.csv", cuts)
        save_rows(ROOT / "adaptive/lu_cost.csv", results)


if __name__ == "__main__":
    main()
