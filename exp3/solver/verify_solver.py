"""Verification suite for general-constraint SCQPTH / AA / KKT / AA-KKT solver.

Checks:
1. Random general inequality QPs (Experiment 3 style: n=20, m=40 and n=50, m=100).
2. Portfolio-style QPs with equality (1^T x = 1) + box + sector linear constraints.
3. Exact KKT residual reduction, OSQP reference solution agreement, QPTH agreement,
   and central finite-difference gradient check for dp (Learning p).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

ROOT = Path(__file__).resolve().parent.parent
VENV_SITE = ROOT / ".venv" / "Lib" / "site-packages"
if VENV_SITE.exists() and str(VENV_SITE) not in sys.path:
    sys.path.insert(0, str(VENV_SITE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from qpth.qp import QPFunction

from solver.aa_kkt_solver import (
    GeneralSCQPTHNet,
    clarabel_solve_qp,
    kkt_residuals,
    make_control,
    scqpth_solve,
)


def osqp_solve_batch(Q, p, A, lb, ub):
    xs = []
    for j in range(Q.shape[0]):
        xs.append(
            clarabel_solve_qp(
                Q[j].detach().cpu().numpy(),
                p[j, :, 0].detach().cpu().numpy(),
                A[j].detach().cpu().numpy(),
                lb[j, :, 0].detach().cpu().numpy(),
                ub[j, :, 0].detach().cpu().numpy(),
                tol=1e-12,
            )
        )
    return torch.tensor(np.stack(xs), dtype=Q.dtype).unsqueeze(2)


def make_random_general_qp(n_batch=8, n=30, m=60, seed=42):
    rng = np.random.default_rng(seed)
    Qs, ps, As, lbs, ubs = [], [], [], [], []
    for _ in range(n_batch):
        M = rng.standard_normal((n, n)) * rng.binomial(1, 0.5, (n, n))
        Q = M.T @ M + 0.05 * np.eye(n)
        p = rng.standard_normal((n, 1))
        A = np.zeros((m, n))
        for r in range(m):
            mask = np.zeros(n)
            while mask.sum() == 0:
                mask = rng.binomial(1, 0.15, n)
            A[r] = rng.standard_normal(n) * mask
        lb = -rng.uniform(0.0, 1.0, (m, 1))
        ub = rng.uniform(0.0, 1.0, (m, 1))
        Qs.append(Q)
        ps.append(p)
        As.append(A)
        lbs.append(lb)
        ubs.append(ub)
    return tuple(torch.tensor(np.stack(arr), dtype=torch.float64) for arr in (Qs, ps, As, lbs, ubs))


def make_portfolio_qp(n_batch=8, n=25, n_sectors=5, seed=7):
    rng = np.random.default_rng(seed)
    Qs, ps, As, lbs, ubs = [], [], [], [], []
    # Constraint rows: [1^T w = 1; I w in [0, 0.15]; sector_S w in [0.0, 0.35]]
    S = np.zeros((n_sectors, n))
    for i in range(n):
        S[i % n_sectors, i] = 1.0
    A_base = np.vstack([np.ones((1, n)), np.eye(n), S])
    lb_base = np.concatenate([[1.0], np.zeros(n), np.zeros(n_sectors)])[:, None]
    ub_base = np.concatenate([[1.0], np.full(n, 0.15), np.full(n_sectors, 0.35)])[:, None]
    for _ in range(n_batch):
        F = rng.standard_normal((n, 5)) * 0.02
        cov = F @ F.T + np.diag(rng.uniform(0.0005, 0.002, n))
        Q = 2.0 * cov
        p = -rng.normal(0.001, 0.01, (n, 1))
        Qs.append(Q)
        ps.append(p)
        As.append(A_base)
        lbs.append(lb_base)
        ubs.append(ub_base)
    return tuple(torch.tensor(np.stack(arr), dtype=torch.float64) for arr in (Qs, ps, As, lbs, ubs))


def check_suite(name, Q, p, A, lb, ub, eps=1e-3):
    print(f"\n=== {name} (B={Q.shape[0]}, n={Q.shape[1]}, m={A.shape[1]}, tol={eps}) ===")
    x_ref = osqp_solve_batch(Q, p, A, lb, ub)
    configs = [
        ("SCQPTH", make_control(eps_abs=eps, eps_rel=eps, aa=False, kkt_polish=False)),
        ("AA", make_control(eps_abs=eps, eps_rel=eps, aa=True, kkt_polish=False)),
        ("KKT", make_control(eps_abs=eps, eps_rel=eps, aa=False, kkt_polish=True)),
        ("AA-KKT", make_control(eps_abs=eps, eps_rel=eps, aa=True, kkt_polish=True)),
    ]
    for cname, ctrl in configs:
        t0 = time.perf_counter()
        sol = scqpth_solve(Q, p, A, lb, ub, ctrl)
        dt = time.perf_counter() - t0
        res = kkt_residuals(Q, p, A, lb, ub, sol["x"], sol["y"])
        x_rel = (sol["x"] - x_ref).norm().item() / max(x_ref.norm().item(), 1e-12)
        acc = (
            sum(r == "accepted" for r, _ in sol["polish_status"])
            if sol["polish_status"] is not None
            else 0
        )
        print(
            f"  {cname:8s} | iter={sol['iter']:4d} | t={dt*1000:6.1f}ms | "
            f"x_rel={x_rel:.2e} | max_feas={res['feas'].max().item():.2e} | "
            f"max_kkt={res['kkt'].max().item():.2e} | polish_acc={acc}/{Q.shape[0]}"
        )

    # Also test QPTH forward + backward compatibility
    eq = (ub[0, :, 0] - lb[0, :, 0]).abs() <= 1e-12
    ineq = ~eq
    A_eq = A[:, eq, :]
    b_eq = lb[:, eq, 0]
    A_in = A[:, ineq, :]
    G = torch.cat([-A_in, A_in], dim=1)
    h = torch.cat([-lb[:, ineq, 0], ub[:, ineq, 0]], dim=1)
    qpth_layer = QPFunction(eps=eps, verbose=-1, notImprovedLim=3, maxIter=20, check_Q_spd=False)
    p_qpth = p[:, :, 0].clone().requires_grad_(True)
    if A_eq.shape[1] > 0:
        x_qpth = qpth_layer(Q, p_qpth, G, h, A_eq, b_eq).unsqueeze(2)
    else:
        empty = torch.empty(0, dtype=Q.dtype)
        x_qpth = qpth_layer(Q, p_qpth, G, h, empty, empty).unsqueeze(2)
    x_qpth_rel = (x_qpth.detach() - x_ref).norm().item() / max(x_ref.norm().item(), 1e-12)
    loss_qpth = (0.5 * (x_qpth.mT @ Q @ x_qpth) + (p * x_qpth)).sum()
    loss_qpth.backward()
    print(f"  {'QPTH':8s} | x_rel={x_qpth_rel:.2e} | dp_norm={p_qpth.grad.norm().item():.4e}")

    # Central finite-difference check on dp for AA-KKT vs SCQPTH using a random linear loss
    torch.manual_seed(0)
    u_vec = torch.randn_like(p)
    p_hat = (p + 0.1 * torch.randn_like(p)).detach().clone().requires_grad_(True)
    net = GeneralSCQPTHNet(make_control(eps_abs=1e-5, eps_rel=1e-5, aa=True, kkt_polish=True))
    x_out = net(Q, p_hat, A, lb, ub)
    (u_vec * x_out).sum().backward()
    g_auto = p_hat.grad.detach().clone()

    # Check 5 random directions via central finite differences with OSQP high-precision solve
    h_fd = 1e-6
    max_fd_err = 0.0
    for d_idx in range(5):
        v = torch.randn_like(p_hat)
        v = v / v.norm()
        xp = osqp_solve_batch(Q, p_hat.detach() + h_fd * v, A, lb, ub)
        xm = osqp_solve_batch(Q, p_hat.detach() - h_fd * v, A, lb, ub)
        fd = ((u_vec * (xp - xm)).sum().item()) / (2 * h_fd)
        an = (g_auto * v).sum().item()
        rel = abs(an - fd) / (1.0 + abs(fd))
        max_fd_err = max(max_fd_err, rel)
    print(f"  AA-KKT dp finite-diff check (5 dirs): max normalized err = {max_fd_err:.2e}")


if __name__ == "__main__":
    torch.set_num_threads(4)
    Q1, p1, A1, l1, u1 = make_random_general_qp(n_batch=8, n=30, m=60, seed=42)
    check_suite("Random General Inequality QP", Q1, p1, A1, l1, u1, eps=1e-3)
    check_suite("Random General Inequality QP", Q1, p1, A1, l1, u1, eps=1e-5)

    Q2, p2, A2, l2, u2 = make_portfolio_qp(n_batch=8, n=25, n_sectors=5, seed=7)
    check_suite("Portfolio Equality + Box + Sector QP", Q2, p2, A2, l2, u2, eps=1e-3)
    check_suite("Portfolio Equality + Box + Sector QP", Q2, p2, A2, l2, u2, eps=1e-5)
