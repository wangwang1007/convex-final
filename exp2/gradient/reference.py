"""Independent OSQP solutions, active-set KKT derivatives and central differences."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp2.common import ROOT, data, np, save_rows
from scipy import sparse, linalg
import osqp


def oracle(Q, p, A, lo, hi):
    qp = osqp.OSQP()
    qp.setup(P=sparse.csc_matrix(Q), q=p.ravel(), A=sparse.csc_matrix(A),
             l=lo.ravel(), u=hi.ravel(), eps_abs=1e-9, eps_rel=1e-9, polish=True,
             max_iter=100000, verbose=False)
    solution = qp.solve()
    if solution.info.status != "solved":
        raise RuntimeError(solution.info.status)
    x = solution.x[:, None]
    y = solution.y[:, None]
    ax = A @ x
    # A fixed point of the normal-cone projection tests slack and sign.
    kkt = max(np.abs(Q@x+p+A.T@y).max(), np.abs(ax-np.clip(ax+y, lo, hi)).max())
    if not np.isfinite(kkt) or kkt > 1e-6:
        raise RuntimeError(f"Reference KKT residual {kkt}")
    return x, y, kkt


def active_gradient(Q, A, lo, hi, x, y):
    n = len(x)
    active = np.abs(y[:, 0]) > 1e-6
    B = A[active]
    slack = np.minimum(A@x-lo, hi-A@x)[:, 0]
    if np.any(slack[~active] < 1e-7) or (len(B) and np.linalg.matrix_rank(B) != len(B)):
        return None
    block = np.block([[Q, B.T], [B, np.zeros((len(B), len(B)))]])
    rhs = np.r_[-np.ones(n), np.zeros(len(B))]
    dp = linalg.solve(block, rhs, assume_a="sym")[:n, None]
    dQ = (dp@x.T+x@dp.T)/2
    return dp, dQ


def samples(n, m, seed):
    return zip(*(t.numpy() for t in data(n, m, seed, requires_grad=False)[:5]))


def reference(n, m, seed):
    path = ROOT / ".local/refs" / f"v1_{n}_{m}_{seed}.npz"
    if path.exists():
        with np.load(path) as f:
            return dict(f)
    values = []
    for Q, p, A, lo, hi in samples(n, m, seed):
        x, y, kkt = oracle(Q, p, A, lo, hi)
        grads = active_gradient(Q, A, lo, hi, x, y)
        dp, dQ = grads if grads is not None else (np.zeros_like(p), np.zeros_like(Q))
        values.append((x, dp, dQ, grads is not None, kkt))
    ref = dict(zip(("x", "p", "Q", "valid", "kkt"), map(np.stack, zip(*values))))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **ref)
    return ref


def metrics(ref, x, dp, dQ):
    def relative(a, b):
        return np.linalg.norm(a-b) / max(1e-12, np.linalg.norm(b))
    x, dp, dQ = (t.detach().numpy() for t in (x, dp, dQ))
    # Only symmetric perturbations of the SPD matrix are meaningful.
    dQ = (dQ+dQ.transpose(0, 2, 1))/2
    mask = ref["valid"]
    if not mask.any():
        raise ValueError("No stable active sets for derivative comparison")
    return dict(x_rel=relative(x, ref["x"]),
                worst=max(relative(a, b) for a, b in zip(x, ref["x"])),
                dp_rel=relative(dp[mask], ref["p"][mask]),
                dQ_rel=relative(dQ[mask], ref["Q"][mask]),
                stable=int(mask.sum()), ref_kkt=ref["kkt"].max())


def differences():
    rng = np.random.default_rng(426)
    rows = []
    for m in (25, 50):
        for i, (Q, p, A, lo, hi) in enumerate(samples(25, m, 10)):
            if i >= 8:
                break
            x, y, kkt = oracle(Q, p, A, lo, hi)
            grads = active_gradient(Q, A, lo, hi, x, y)
            if grads is None:
                continue
            for name, grad in zip(("p", "Q"), grads):
                direction = rng.normal(size=grad.shape)
                if name == "Q":
                    direction = (direction+direction.T)/2
                direction /= np.linalg.norm(direction)
                outputs, stable = [], True
                h = 1e-5
                for sign in (-1, 1):
                    q1, p1 = Q, p
                    if name == "Q":
                        q1 = Q+sign*h*direction
                    else:
                        p1 = p+sign*h*direction
                    x1, y1, _ = oracle(q1, p1, A, lo, hi)
                    outputs.append(x1.sum())
                    stable &= np.array_equal(np.abs(y1) > 1e-6, np.abs(y) > 1e-6)
                fd = (outputs[1]-outputs[0])/(2*h)
                kkt_grad = np.sum(direction*grad)
                rows.append(dict(n=25, m=m, seed=10, index=i, variable=name, stable=int(stable),
                                 residual=kkt, fd=fd, kkt=kkt_grad, error=abs(fd-kkt_grad)))
    save_rows(ROOT / "gradient/finite_difference.csv", rows)
    good = [row["error"] for row in rows if row["stable"]]
    print("Stable FD directions", len(good), "max absolute discrepancy", max(good))
    assert len(good) >= 20 and max(good) < 1e-4


if __name__ == "__main__":
    differences()
