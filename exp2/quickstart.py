"""Smoke test and a minimal differentiable-layer example for team members."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exp2.common import data, model, measure, torch
from exp2.adaptive.solver import BatchQP
from exp2.gradient.verified import VerifiedQP


def main():
    for m in (25, 50):
        n, tol = 25, 1e-5
        for name in ("SCQPTH", "G0", "G3"):
            layer = model(name, n, m, tol) if name == "SCQPTH" else BatchQP(tol, group=name)
            info, x, dp, dQ = measure(name, layer, data(n, m, seed=10), tol)
            assert info["finite"]
            if name == "SCQPTH":
                ref = (x, dp, dQ)
            elif name == "G0":
                for test, original in zip((x, dp, dQ), ref):
                    torch.testing.assert_close(test, original, atol=1e-8, rtol=1e-7)
            print(name, n, m, "violation", info["max_violation"], getattr(layer, "stats", {}))
        Q, p, A, lo, hi = data(n, m, seed=11, batch=4)[:5]
        lo.requires_grad_()
        hi.requires_grad_()
        layer = BatchQP.local(tol)
        x = layer(Q, p, A, lo, hi)
        x.square().mean().backward()
        assert layer.stats["converged"] == 4
        assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (Q,p,A,lo,hi))
        print("Downstream loss and all input gradients OK", tuple(x.shape))
        checked=VerifiedQP()
        args=[v.detach().clone().requires_grad_() for v in (Q,p,A,lo,hi)]
        y=checked(*args)
        y.square().mean().backward()
        assert checked.stats["certified"]==4
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in args)
        print("Checked layer and five gradients OK",checked.stats)


if __name__ == "__main__":
    main()
