"""Fixed-step peer swap for an explicitly specified QP, without selection on timing."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp2 import common as c
from exp2.adaptive.solver import solve


def main():
    # From the seed-0 profile: first changed index at the first event caused
    # exclusively by previously stopped members. Use the same index for every seed.
    target = 12
    rows = []
    for seed in range(10):
        tensors = c.data(25, 50, seed, requires_grad=False)[:5]
        others = [i for i in range(32) if i != target]
        for group in ("G0", "G2"):
            for steps in (200, 201, 251, 401):
                ref = None
                for label, idx in (("alone", [target]), ("copies", [target]*32),
                                   ("peers", [target]+others), ("reverse", [target]+others[::-1])):
                    trace = []
                    args = [t[idx] for t in tensors]
                    x, z, y, _ = solve(*args, 1e-5, group=group, trace=trace, limit=steps, keep_going=True)
                    if ref is None:
                        ref = x[0]
                    Q, p, A, lo, hi = [t[0] for t in args]
                    last = trace[-1]
                    rows.append(dict(seed=seed, index=target, group=group, steps=steps, peers=label,
                                     check=last["i"], ratio=last["target_ratio"], rho=last["target_new"],
                                     old=last["target_old"], stopped=last["stopped"], crossed=last["crossed"],
                                     stopped_crossed=last["stop_trigger"], changed=last["changed"],
                                     primal=(A@x[0]-z[0]).abs().max().item(),
                                     dual=(Q@x[0]+p+A.T@y[0]).abs().max().item(),
                                     distance=(x[0]-ref).norm().item(), x0=x[0, 0, 0].item()))
        c.save_rows(c.ROOT / "adaptive/intervention.csv", rows)
        print("fixed index", seed, len(rows), flush=True)


if __name__ == "__main__":
    main()
