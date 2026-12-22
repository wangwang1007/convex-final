"""Reproduction and AA-KKT extension of SCQPTH Paper Section 4.3 (Experiment 3: Learning p).

Paper setup (arXiv:2308.08232 Section 4.3):
  - n_x = 100, m in {100, 200, 500} (1n, 2n, 5n), A sparsity prob = 0.15, Q sparsity prob = 0.50
  - Feature dim = 5, p_true = x_feat @ beta_true
  - Model: nn.Linear(5, 100, dtype=float64), SGD(lr=5e-3)
  - Train set: 128 problems, mini-batch size: 32, epochs: 100, trials: 10 seeds (0..9)
  - Loss: 0.5 * z^T Q z + p_true^T z  (decision-focused QP objective)

Extensions beyond paper:
  - Compares QPTH, SCQPTH, AA-SCQPTH, KKT-SCQPTH, and AA-KKT-SCQPTH on identical paired seeds/batches
  - Evaluates both tol=1e-3 (paper) and optional tol=1e-5 (high precision)
  - Tracks ADMM iterations, KKT polishing cost/acceptance, max feasibility violation,
    and held-out test-set decision regret vs high-precision OSQP ground truth.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

# Use 1 thread on Windows PyTorch 2.7 + oneMKL to avoid multi-thread batched LU (DLASWP) corruption at n >= 200
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

EXP3_ROOT = Path(__file__).resolve().parent.parent
VENV_SITE = EXP3_ROOT / ".venv" / "Lib" / "site-packages"
if VENV_SITE.exists() and str(VENV_SITE) not in sys.path:
    sys.path.insert(0, str(VENV_SITE))
if str(EXP3_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP3_ROOT))

import numpy as np
import torch
from qpth.qp import QPFunction

from solver.aa_kkt_solver import GeneralSCQPTHNet, clarabel_solve_qp, kkt_residuals, make_control
from solver.qpth_compat import patch_qpth

patch_qpth()


def torch_uniform(*size, lower=0.0, upper=1.0, dtype=torch.float64):
    return torch.rand(*size, dtype=dtype) * (upper - lower) + lower


def generate_random_Q_torch(n_x, n_batch, prob=0.50, eps=0.01, dtype=torch.float64):
    Q = np.zeros((n_batch, n_x, n_x))
    for i in range(n_batch):
        M = np.random.normal(size=(n_x, n_x))
        M = M * np.random.binomial(1, prob, size=(n_x, n_x))
        Q[i] = M.T @ M + eps * np.eye(n_x)
    return torch.tensor(Q, dtype=dtype)


def generate_random_A_torch(n_x, m, n_batch, prob=0.15, dtype=torch.float64):
    A = np.zeros((n_batch, m, n_x))
    for i in range(n_batch):
        for r in range(m):
            a = np.random.normal(size=(1, n_x))
            b = np.zeros(1)
            while b.sum() == 0:
                b = np.random.binomial(1, prob, size=(1, n_x))
            A[i, r, :] = a * b
    return torch.tensor(A, dtype=dtype)


def create_exp3_dataset(n_x, m, n_train, n_test, n_features, prob, seed, dtype=torch.float64):
    """Exact paper data generator (scqpth_bench/experiments/utils.py + experiment_3.py)
    plus an independent held-out test split sharing the same ground-truth beta."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    Q = generate_random_Q_torch(n_x=n_x, n_batch=n_train, prob=0.50, eps=0.01, dtype=dtype)
    _p_unused = torch.randn(n_train, n_x, 1, dtype=dtype)  # preserve exact RNG stream of utils.create_qp_data
    A = generate_random_A_torch(n_x=n_x, m=m, n_batch=n_train, prob=prob, dtype=dtype)
    lb = -torch_uniform(n_train, m, 1, lower=0.0, upper=1.0, dtype=dtype)
    ub = torch_uniform(n_train, m, 1, lower=0.0, upper=1.0, dtype=dtype)
    G = torch.cat((-A, A), dim=1)
    h = torch.cat((-lb, ub), dim=1)

    x_feat = torch.normal(mean=0.0, std=1.0, size=(n_train, n_features), dtype=dtype)
    beta_true = torch.normal(mean=0.0, std=1.0, size=(n_features, n_x), dtype=dtype)
    p_true = torch.matmul(x_feat, beta_true).unsqueeze(2)

    # Save initial model state and mini-batch sequence so all methods are strictly paired
    init_model = torch.nn.Linear(n_features, n_x, dtype=dtype)
    init_state = {k: v.detach().clone() for k, v in init_model.state_dict().items()}

    # Held-out test split from separate RNG stream so it never perturbs paper's training RNG stream
    rng_test = np.random.default_rng(100_000 + seed * 1000 + m)
    Q_te_np = np.zeros((n_test, n_x, n_x))
    A_te_np = np.zeros((n_test, m, n_x))
    for i in range(n_test):
        M = rng_test.standard_normal((n_x, n_x)) * rng_test.binomial(1, 0.50, (n_x, n_x))
        Q_te_np[i] = M.T @ M + 0.01 * np.eye(n_x)
        for r in range(m):
            mask = np.zeros(n_x)
            while mask.sum() == 0:
                mask = rng_test.binomial(1, prob, n_x)
            A_te_np[i, r, :] = rng_test.standard_normal(n_x) * mask
    Q_te = torch.tensor(Q_te_np, dtype=dtype)
    A_te = torch.tensor(A_te_np, dtype=dtype)
    lb_te = torch.tensor(-rng_test.uniform(0.0, 1.0, (n_test, m, 1)), dtype=dtype)
    ub_te = torch.tensor(rng_test.uniform(0.0, 1.0, (n_test, m, 1)), dtype=dtype)
    G_te = torch.cat((-A_te, A_te), dim=1)
    h_te = torch.cat((-lb_te, ub_te), dim=1)
    x_te = torch.tensor(rng_test.standard_normal((n_test, n_features)), dtype=dtype)
    p_te = torch.matmul(x_te, beta_true).unsqueeze(2)

    return {
        "train": (Q, p_true, A, lb, ub, G, h, x_feat),
        "test": (Q_te, p_te, A_te, lb_te, ub_te, G_te, h_te, x_te),
        "beta_true": beta_true,
        "init_state": init_state,
    }


def osqp_optimal_objective(Q, p, A, lb, ub):
    """Exact optimal objective value (sum over batch) via high-precision Clarabel."""
    total_obj = 0.0
    xs = []
    for j in range(Q.shape[0]):
        Qj = Q[j].numpy()
        pj = p[j, :, 0].numpy()
        Aj = A[j].numpy()
        lj = lb[j, :, 0].numpy()
        uj = ub[j, :, 0].numpy()
        xj = clarabel_solve_qp(Qj, pj, Aj, lj, uj, tol=1e-12)
        xs.append(xj)
        total_obj += float(0.5 * xj @ Qj @ xj + pj @ xj)
    return total_obj, torch.tensor(np.stack(xs), dtype=Q.dtype).unsqueeze(2)


def build_layer(method: str, tol: float):
    if method == "QPTH":
        return QPFunction(eps=tol, verbose=-1, notImprovedLim=3, maxIter=20, check_Q_spd=False)
    if method == "SCQPTH":
        return GeneralSCQPTHNet(make_control(eps_abs=tol, eps_rel=tol, aa=False, kkt_polish=False))
    if method == "AA":
        return GeneralSCQPTHNet(make_control(eps_abs=tol, eps_rel=tol, aa=True, kkt_polish=False))
    if method == "KKT":
        return GeneralSCQPTHNet(make_control(eps_abs=tol, eps_rel=tol, aa=False, kkt_polish=True))
    if method == "AA-KKT":
        return GeneralSCQPTHNet(make_control(eps_abs=tol, eps_rel=tol, aa=True, kkt_polish=True))
    raise ValueError(f"Unknown method: {method}")


def eval_qp_loss(z, Q, p):
    return (0.5 * torch.matmul(torch.matmul(z.transpose(1, 2), Q), z).sum() + (p * z).sum())


def run_single_trial(
    dataset,
    batch_indices,
    method: str,
    tol: float,
    n_features: int,
    n_x: int,
    lr: float,
    n_epochs: int,
    opt_test_obj: float,
):
    Q, p_true, A, lb, ub, G, h, x_feat = dataset["train"]
    Q_te, p_te, A_te, lb_te, ub_te, G_te, h_te, x_te = dataset["test"]

    model = torch.nn.Linear(n_features, n_x, dtype=Q.dtype)
    model.load_state_dict({k: v.clone() for k, v in dataset["init_state"].items()})
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    layer = build_layer(method, tol)
    empty = torch.empty(0, dtype=Q.dtype)

    epoch_rows = []
    fwd_total = 0.0
    bwd_total = 0.0
    admm_total_time = 0.0
    polish_total_time = 0.0
    iter_total = 0
    polish_acc_total = 0
    polish_cnt_total = 0
    max_feas_train = 0.0

    for epoch in range(n_epochs):
        idx = batch_indices[epoch]
        p_hat = model(x_feat[idx]).unsqueeze(2)

        t0 = time.perf_counter()
        if method == "QPTH":
            z = layer(Q[idx], p_hat[:, :, 0], G[idx], h[idx, :, 0], empty, empty).unsqueeze(2)
            fwd_t = time.perf_counter() - t0
            iters = 0
            admm_t = fwd_t
            pol_t = 0.0
            feas = torch.maximum(
                torch.clamp(lb[idx] - torch.matmul(A[idx], z.detach()), min=0.0),
                torch.clamp(torch.matmul(A[idx], z.detach()) - ub[idx], min=0.0),
            ).max().item()
        else:
            z = layer(Q[idx], p_hat, A[idx], lb[idx], ub[idx])
            fwd_t = time.perf_counter() - t0
            info = layer.control["last_info"]
            iters = info["iter"]
            admm_t = info["admm_time"]
            pol_t = info["polish_time"]
            if info["polish_status"] is not None:
                polish_acc_total += sum(r == "accepted" for r, _ in info["polish_status"])
                polish_cnt_total += len(info["polish_status"])
            res = kkt_residuals(Q[idx], p_hat.detach(), A[idx], lb[idx], ub[idx], z.detach(), info["y"])
            feas = res["feas"].max().item()

        loss = eval_qp_loss(z, Q[idx], p_true[idx])
        optimizer.zero_grad()
        t1 = time.perf_counter()
        loss.backward()
        bwd_t = time.perf_counter() - t1
        optimizer.step()

        fwd_total += fwd_t
        bwd_total += bwd_t
        admm_total_time += admm_t
        polish_total_time += pol_t
        iter_total += iters
        max_feas_train = max(max_feas_train, feas)

        epoch_rows.append(
            {
                "epoch": epoch,
                "loss": float(loss.item()),
                "forward_s": fwd_t,
                "backward_s": bwd_t,
                "total_s": fwd_t + bwd_t,
                "iters": iters,
                "max_feas": feas,
            }
        )

    # Evaluate on held-out test split (using exact model predictions -> solver output)
    with torch.no_grad():
        p_hat_te = model(x_te).unsqueeze(2)
        if method == "QPTH":
            z_te = layer(Q_te, p_hat_te[:, :, 0], G_te, h_te[:, :, 0], empty, empty).unsqueeze(2)
            test_kkt = float("nan")
        else:
            z_te = layer(Q_te, p_hat_te, A_te, lb_te, ub_te)
            info_te = layer.control["last_info"]
            res_te = kkt_residuals(Q_te, p_hat_te, A_te, lb_te, ub_te, z_te, info_te["y"])
            test_kkt = float(res_te["kkt"].max().item())

        test_feas = float(
            torch.maximum(
                torch.clamp(lb_te - torch.matmul(A_te, z_te), min=0.0),
                torch.clamp(torch.matmul(A_te, z_te) - ub_te, min=0.0),
            ).max().item()
        )
        test_obj = float(eval_qp_loss(z_te, Q_te, p_te).item())
        # Also evaluate true test regret via exact OSQP on predicted p_hat_te vs true p_te
        test_regret = test_obj - opt_test_obj
        test_rel_regret = test_regret / max(abs(opt_test_obj), 1e-12)
        p_mse = float(((p_hat_te - p_te) ** 2).mean().item())

    summary = {
        "method": method,
        "forward_s": fwd_total,
        "backward_s": bwd_total,
        "total_s": fwd_total + bwd_total,
        "admm_s": admm_total_time,
        "polish_s": polish_total_time,
        "total_iters": iter_total,
        "mean_iters": iter_total / n_epochs,
        "polish_acc_rate": (polish_acc_total / polish_cnt_total) if polish_cnt_total > 0 else 0.0,
        "init_loss": epoch_rows[0]["loss"],
        "final_loss": epoch_rows[-1]["loss"],
        "mean_last10_loss": float(np.mean([r["loss"] for r in epoch_rows[-10:]])),
        "max_feas_train": max_feas_train,
        "test_obj": test_obj,
        "opt_test_obj": opt_test_obj,
        "test_regret": test_regret,
        "test_rel_regret": test_rel_regret,
        "test_feas": test_feas,
        "test_kkt": test_kkt,
        "test_p_mse": p_mse,
    }
    return summary, epoch_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-x", type=int, default=100)
    parser.add_argument("--m-list", type=int, nargs="+", default=[100, 200, 500])
    parser.add_argument("--tols", type=float, nargs="+", default=[1e-3])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--methods", type=str, nargs="+", default=["SCQPTH", "AA", "KKT", "AA-KKT", "QPTH"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--n-train", type=int, default=128)
    parser.add_argument("--n-test", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--out-dir", type=str, default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    out_dir = Path(args.out_dir)
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[{time.strftime('%H:%M:%S')}] Starting Exp3 | n={args.n_x} m={args.m_list} "
        f"tols={args.tols} seeds={args.seeds} methods={args.methods} epochs={args.epochs} threads={args.threads}",
        flush=True,
    )

    for tol in args.tols:
        tol_tag = f"{tol:.0e}".replace("-0", "-")
        for m in args.m_list:
            for seed in args.seeds:
                todo = []
                for method in args.methods:
                    sum_path = parts_dir / f"sum_m{m}_t{tol_tag}_s{seed}_{method}.csv"
                    ep_path = parts_dir / f"ep_m{m}_t{tol_tag}_s{seed}_{method}.csv"
                    if not (sum_path.exists() and ep_path.exists()):
                        todo.append((method, sum_path, ep_path))
                if not todo:
                    continue

                dataset = create_exp3_dataset(
                    n_x=args.n_x,
                    m=m,
                    n_train=args.n_train,
                    n_test=args.n_test,
                    n_features=5,
                    prob=0.15,
                    seed=seed,
                )
                # Identical mini-batch sequence across all methods for this seed
                rng_b = np.random.RandomState(seed)
                batch_indices = [
                    rng_b.randint(low=0, high=args.n_train, size=args.batch_size)
                    for _ in range(args.epochs)
                ]
                Q_te, p_te, A_te, lb_te, ub_te, _, _, _ = dataset["test"]
                opt_test_obj, _ = osqp_optimal_objective(Q_te, p_te, A_te, lb_te, ub_te)

                # Rotate order by seed to reduce thermal/CPU order bias
                order = list(todo)
                shift = seed % len(order)
                order = order[shift:] + order[:shift]

                for method, sum_path, ep_path in order:
                    t_start = time.perf_counter()
                    summary, ep_rows = run_single_trial(
                        dataset=dataset,
                        batch_indices=batch_indices,
                        method=method,
                        tol=tol,
                        n_features=5,
                        n_x=args.n_x,
                        lr=args.lr,
                        n_epochs=args.epochs,
                        opt_test_obj=opt_test_obj,
                    )
                    summary.update({"n_x": args.n_x, "m": m, "tol": tol, "seed": seed})
                    for r in ep_rows:
                        r.update({"n_x": args.n_x, "m": m, "tol": tol, "seed": seed, "method": method})

                    # Atomic writes
                    tmp_s = sum_path.with_suffix(".tmp")
                    with tmp_s.open("w", newline="", encoding="utf-8") as f:
                        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
                        w.writeheader()
                        w.writerow(summary)
                    tmp_s.replace(sum_path)

                    tmp_e = ep_path.with_suffix(".tmp")
                    with tmp_e.open("w", newline="", encoding="utf-8") as f:
                        w = csv.DictWriter(f, fieldnames=list(ep_rows[0].keys()))
                        w.writeheader()
                        w.writerows(ep_rows)
                    tmp_e.replace(ep_path)

                    wall = time.perf_counter() - t_start
                    print(
                        f"[{time.strftime('%H:%M:%S')}] m={m:3d} tol={tol_tag} s={seed} {method:7s} | "
                        f"tot={summary['total_s']:6.2f}s (fwd={summary['forward_s']:6.2f}s bwd={summary['backward_s']:5.2f}s pol={summary['polish_s']:4.2f}s) | "
                        f"it={summary['mean_iters']:5.1f} | loss={summary['final_loss']:8.2f} | "
                        f"regret={summary['test_rel_regret']:.4f} | feas={summary['test_feas']:.1e} | wall={wall:.1f}s",
                        flush=True,
                    )

    if args.no_merge:
        print(f"[{time.strftime('%H:%M:%S')}] Shard DONE (skipped merge).", flush=True)
        return
    # Merge all parts into combined CSVs
    sum_files = sorted(parts_dir.glob("sum_*.csv"))
    ep_files = sorted(parts_dir.glob("ep_*.csv"))
    if sum_files:
        rows = []
        for sf in sum_files:
            with sf.open("r", newline="", encoding="utf-8") as f:
                rows.extend(csv.DictReader(f))
        with (out_dir / "trials.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    if ep_files:
        rows = []
        for ef in ep_files:
            with ef.open("r", newline="", encoding="utf-8") as f:
                rows.extend(csv.DictReader(f))
        with (out_dir / "epochs.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"[{time.strftime('%H:%M:%S')}] DONE. Merged {len(sum_files)} trials.", flush=True)


if __name__ == "__main__":
    main()
