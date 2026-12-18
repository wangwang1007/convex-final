"""Run a small box QP batch with both differentiable layers; no result files needed."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "joint"))
from compare import JointBox, SCQPTHNet, data, scqpth_control, torch
from reference import get_ref


def relative_error(value, reference):
    return ((value.detach() - reference).norm() / reference.norm()).item()


def main():
    # Use the same problem generator and all-ones loss as Experiment 1.
    Q, p, A, lower, upper = data(50, "paper", 5)
    eps = 1e-3
    xr, _, pr, _ = get_ref((Q, p, A, lower, upper))
    xr = torch.from_numpy(xr).unsqueeze(-1)
    pr = torch.from_numpy(pr).unsqueeze(-1)
    qr = (pr @ xr.mT + xr @ pr.mT) / 2
    original = SCQPTHNet(scqpth_control(eps_abs=eps, eps_rel=eps))
    print("paper | n=50 | batch=32 | seed=5 | tol=1e-3")
    print(f"{'layer':<18} {'rel(x)':>12} {'rel(dp)':>12} {'rel(dQ)':>12} {'max PG':>12}")
    for name, layer in (
        ("SCQPTH", lambda q, b: original(q, b, A, lower, upper)),
        ("AA-KKT-SCQPTH", lambda q, b: JointBox.apply(q, b, lower, upper, eps)),
    ):
        q = Q.detach().requires_grad_()
        b = p.detach().requires_grad_()
        x = layer(q, b)
        dq, dp = torch.autograd.grad(x.sum(), (q, b))
        with torch.no_grad():
            pg = (x - (x - (Q @ x + p)).clamp(lower, upper)).abs().max().item()
        if not all(torch.isfinite(v).all() for v in (x, dq, dp)):
            raise ArithmeticError(f"Non-finite output in {name}")
        print(f"{name:<18} {relative_error(x, xr):12.3e} {relative_error(dp, pr):12.3e} "
              f"{relative_error(dq, qr):12.3e} {pg:12.3e}")


if __name__ == "__main__":
    main()
