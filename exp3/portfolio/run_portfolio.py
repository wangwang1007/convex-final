"""Real-world application: End-to-End Decision-Focused Portfolio Optimization
using Kenneth French 49 Industry Portfolios + Fama-French factors (2008-2026).

Formulation at each rebalancing week t (general linear equality + inequality QP):
    min_w   0.5 * gamma * w^T Sigma_t w - mu_hat_t(theta)^T w
    s.t.    1^T w = 1                 (exact budget equality constraint)
            0 <= w_i <= w_max         (long-only & single-industry cap, 49 rows)
            0 <= S w <= u_sector      (8 macro-sector concentration caps)

Compares:
  - Equal-Weight (1/N)
  - GMVP (Minimum Variance Portfolio under identical constraints)
  - Two-Stage (MSE Ridge prediction of returns -> exact QP solve)
  - DFL-QPTH (Decision-Focused Learning with OptNet/QPTH interior-point layer)
  - DFL-SCQPTH (Original SCQPTH ADMM differentiable layer)
  - DFL-AA (SCQPTH + Anderson Acceleration)
  - DFL-AA-KKT (Our general-constraint AA-KKT-SCQPTH layer)
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

# Use 1 thread on Windows PyTorch 2.7 + oneMKL to avoid multi-thread batched LU corruption at n >= 200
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
import pandas as pd
import torch
import torch.nn as nn
from qpth.qp import QPFunction

from portfolio.prepare_data import DATA_DIR, SECTOR_MAP
from solver.aa_kkt_solver import GeneralSCQPTHNet, clarabel_solve_qp, kkt_residuals, make_control
from solver.qpth_compat import patch_qpth

patch_qpth()


def build_constraints(industry_cols: list[str], w_max: float = 0.12, sector_cap: float = 0.30):
    """Build A, lb, ub for:
       1^T w = 1  (row 0)
       0 <= w_i <= w_max  (rows 1..49)
       0 <= (S w)_s <= min(sector_cap, w_max * |S_s|)  (rows 50..57)
    """
    n = len(industry_cols)
    col_to_idx = {c: i for i, c in enumerate(industry_cols)}
    S_rows = []
    sec_caps = []
    for sec_name, members in SECTOR_MAP.items():
        row = np.zeros(n, dtype=np.float64)
        for m_col in members:
            row[col_to_idx[m_col]] = 1.0
        S_rows.append(row)
        sec_caps.append(min(sector_cap, w_max * len(members)))
    S = np.vstack(S_rows)  # (8, 49)

    A = np.vstack([np.ones((1, n)), np.eye(n), S])  # (58, 49)
    # Non-redundant lower bounds: sector lower bound is implied by w_i >= 0, so set to -inf
    lb = np.concatenate([[1.0], np.zeros(n), np.full(len(S_rows), -np.inf)])[:, None]
    ub = np.concatenate([[1.0], np.full(n, w_max), np.array(sec_caps)])[:, None]
    return A, lb, ub


def build_features_and_covariances(
    gamma: float = 5.0,
    cov_window_days: int = 126,
    shrinkage: float = 0.15,
):
    """Construct strictly causal (zero look-ahead) weekly features, rolling
    shrunk covariance matrices Q_t = gamma * Sigma_t, and realized next-week returns."""
    weekly = pd.read_csv(DATA_DIR / "ff49_weekly_2008_2026.csv", index_col=0, parse_dates=True)
    daily = pd.read_csv(DATA_DIR / "ff49_daily_2008_2026.csv.gz", index_col=0, parse_dates=True)

    factor_cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF", "Mom"]
    ind_cols = [c for c in weekly.columns if c not in factor_cols]
    assert len(ind_cols) == 49

    R_w = weekly[ind_cols]
    mkt_w = weekly["Mkt-RF"]
    rf_w = weekly["RF"]
    R_d = daily[ind_cols]

    # Precompute causal weekly features using returns UP TO t-1 to predict return at week t
    # Feature 0: 1-week lagged return (short-term reversal)
    f_r1 = R_w.shift(1)
    # Feature 1: 4-week cumulative return
    f_r4 = (1.0 + R_w).rolling(4).apply(np.prod, raw=True).shift(1) - 1.0
    # Feature 2: 12-week cumulative return
    f_r12 = (1.0 + R_w).rolling(12).apply(np.prod, raw=True).shift(1) - 1.0
    # Feature 3: 26-week cumulative return (medium-term momentum)
    f_r26 = (1.0 + R_w).rolling(26).apply(np.prod, raw=True).shift(1) - 1.0
    # Feature 4: 12-week realized volatility
    f_vol12 = R_w.rolling(12).std().shift(1)
    # Feature 5: 12-week risk-adjusted return (Sharpe proxy)
    f_sharpe12 = f_r12 / (f_vol12 * np.sqrt(12.0) + 1e-4)
    # Feature 6: 26-week rolling market beta
    mkt_var = mkt_w.rolling(26).var().shift(1) + 1e-8
    f_beta26 = pd.DataFrame(index=R_w.index, columns=ind_cols, dtype=np.float64)
    for c in ind_cols:
        f_beta26[c] = R_w[c].rolling(26).cov(mkt_w).shift(1) / mkt_var
    # Feature 7: 4-week cross-sectional relative strength
    f_rel4 = f_r4.sub(f_r4.mean(axis=1), axis=0)

    feat_frames = [f_r1, f_r4, f_r12, f_r26, f_vol12, f_sharpe12, f_beta26, f_rel4]
    feat_names = ["ret_1w", "ret_4w", "ret_12w", "ret_26w", "vol_12w", "sharpe_12w", "beta_26w", "rel_4w"]

    valid_dates = weekly.index[27:]  # strictly after 26-week warmup
    dates_out = []
    X_list = []
    Q_list = []
    r_list = []
    rf_list = []

    daily_dates = R_d.index
    for dt in valid_dates:
        # Strictly causal daily covariance window ending BEFORE the start of week dt
        # Week dt ends on Friday dt; its 5 trading days start ~dt - 6 days, so use daily returns <= prev week Friday
        prev_idx = weekly.index.get_loc(dt) - 1
        prev_friday = weekly.index[prev_idx]
        d_pos = daily_dates.searchsorted(prev_friday, side="right")
        if d_pos < cov_window_days:
            continue
        win = R_d.iloc[d_pos - cov_window_days : d_pos].to_numpy(dtype=np.float64)
        cov_d = np.cov(win, rowvar=False)
        cov_w = 5.0 * cov_d  # weekly covariance scale
        # Ledoit-Wolf-style diagonal shrinkage for well-conditioned SPD matrix
        diag_cov = np.diag(np.diag(cov_w))
        cov_shrunk = (1.0 - shrinkage) * cov_w + shrinkage * diag_cov + 1e-6 * np.eye(len(ind_cols))
        Q_t = gamma * cov_shrunk

        # Assemble (49, 8) feature matrix for week dt and cross-sectionally z-score
        X_t = np.stack([ff.loc[dt].to_numpy(dtype=np.float64) for ff in feat_frames], axis=1)
        if not np.isfinite(X_t).all():
            continue
        mean_cs = X_t.mean(axis=0, keepdims=True)
        std_cs = X_t.std(axis=0, keepdims=True) + 1e-8
        X_t = np.clip((X_t - mean_cs) / std_cs, -3.0, 3.0)

        dates_out.append(dt)
        X_list.append(X_t)
        Q_list.append(Q_t)
        r_list.append(R_w.loc[dt].to_numpy(dtype=np.float64))
        rf_list.append(float(rf_w.loc[dt]))

    return {
        "dates": pd.DatetimeIndex(dates_out),
        "ind_cols": ind_cols,
        "feat_names": feat_names,
        "X": np.stack(X_list),      # (T, 49, 8)
        "Q": np.stack(Q_list),      # (T, 49, 49)
        "r": np.stack(r_list),      # (T, 49)
        "rf": np.array(rf_list),    # (T,)
    }


def osqp_solve_portfolio(Q_arr, p_arr, A_np, lb_np, ub_np):
    """Exact high-precision Clarabel reference solver for baselines and oracle utility."""
    T, n, _ = Q_arr.shape
    W = np.zeros((T, n), dtype=np.float64)
    for t in range(T):
        W[t] = clarabel_solve_qp(Q_arr[t], p_arr[t], A_np, lb_np, ub_np, tol=1e-12)
    return W


class SharedFactorPredictor(nn.Module):
    """Shared cross-sectional return predictor: mu_hat_{t,i} = w^T x_{t,i} + b.
    Predicts expected return mu_hat (so QP linear term is p_hat = -mu_hat).
    Using a compact shared factor model avoids overfitting on financial time series."""

    def __init__(self, n_features: int, init_scale: float = 1e-3):
        super().__init__()
        self.linear = nn.Linear(n_features, 1, dtype=torch.float64)
        with torch.no_grad():
            self.linear.weight.mul_(init_scale)
            self.linear.bias.zero_()

    def forward(self, X):
        # X: (B, n_assets, n_features) -> mu_hat: (B, n_assets, 1)
        return self.linear(X)


def portfolio_metrics(W: np.ndarray, Q: np.ndarray, r: np.ndarray, rf: np.ndarray, A_np, lb_np, ub_np, oracle_util: np.ndarray):
    """Compute financial out-of-sample metrics + optimization feasibility metrics."""
    # Realized portfolio weekly return
    port_r = np.sum(W * r, axis=1)
    excess_r = port_r - rf
    ann_ret = float(np.prod(1.0 + port_r) ** (52.0 / len(port_r)) - 1.0)
    ann_vol = float(np.std(port_r, ddof=1) * np.sqrt(52.0))
    sharpe = float((np.mean(excess_r) / (np.std(excess_r, ddof=1) + 1e-12)) * np.sqrt(52.0))

    wealth = np.cumprod(1.0 + port_r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    drawdown = (wealth - peak) / peak
    max_dd = float(np.min(drawdown))

    # Weekly turnover: sum |w_t - w_{t-1}|
    turnover = float(np.mean(np.sum(np.abs(np.diff(W, axis=0)), axis=1)))

    # Markowitz QP objective evaluated with realized return r_t: 0.5 w^T Q_t w - r_t^T w
    quad = np.einsum("ti,tij,tj->t", W, Q, W)
    realized_obj = 0.5 * quad - port_r
    mean_obj = float(np.mean(realized_obj))
    mean_regret = float(np.mean(realized_obj - oracle_util))

    # Constraint violations
    Aw = W @ A_np.T  # (T, m)
    budget_err = np.abs(Aw[:, 0] - 1.0)
    feas_viol = np.maximum(np.maximum(lb_np[:, 0] - Aw, 0.0), np.maximum(Aw - ub_np[:, 0], 0.0)).max(axis=1)

    return {
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "cum_return": float(wealth[-1] - 1.0),
        "avg_turnover": turnover,
        "mean_qp_obj": mean_obj,
        "mean_regret": mean_regret,
        "max_budget_err": float(np.max(budget_err)),
        "mean_budget_err": float(np.mean(budget_err)),
        "max_feas_viol": float(np.max(feas_viol)),
    }, port_r, wealth


def build_qp_layer(method: str, tol: float):
    if method == "DFL-QPTH":
        return QPFunction(eps=tol, verbose=-1, notImprovedLim=3, maxIter=20, check_Q_spd=False)
    # Compact strictly feasible portfolio polytope: strict eps_infeas=1e-7 avoids transient false infeasibility
    common = dict(eps_abs=tol, eps_rel=tol, eps_infeas=1e-7, max_iters=2000, kkt_max_rounds=8)
    if method == "DFL-SCQPTH":
        return GeneralSCQPTHNet(make_control(aa=False, kkt_polish=False, **common))
    if method == "DFL-AA":
        return GeneralSCQPTHNet(make_control(aa=True, kkt_polish=False, **common))
    if method == "DFL-KKT":
        return GeneralSCQPTHNet(make_control(aa=False, kkt_polish=True, **common))
    if method == "DFL-AA-KKT":
        return GeneralSCQPTHNet(make_control(aa=True, kkt_polish=True, **common))
    raise ValueError(f"Unknown method: {method}")


def solve_layer(layer, method: str, Q_b, p_b, A_b, lb_b, ub_b, G_b, h_b, Aeq_b, beq_b):
    if method == "DFL-QPTH":
        w = layer(Q_b, p_b[:, :, 0], G_b, h_b[:, :, 0], Aeq_b, beq_b[:, :, 0]).unsqueeze(2)
        return w, None
    w = layer(Q_b, p_b, A_b, lb_b, ub_b)
    return w, layer.control["last_info"]


def train_dfl(
    method: str,
    tol: float,
    seed: int,
    X_tr, Q_tr, r_tr,
    X_va, Q_va, r_va,
    X_te, Q_te,
    A_np, lb_np, ub_np,
    n_epochs: int = 30,
    batch_size: int = 32,
    lr: float = 5e-3,
    weight_decay: float = 1e-4,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    T_tr, n_assets, n_feat = X_tr.shape
    T_va = X_va.shape[0]
    T_te = X_te.shape[0]

    model = SharedFactorPredictor(n_feat, init_scale=1e-3)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    layer = build_qp_layer(method, tol)

    A_t = torch.tensor(A_np, dtype=torch.float64)
    lb_t = torch.tensor(lb_np, dtype=torch.float64)
    ub_t = torch.tensor(ub_np, dtype=torch.float64)

    # Split equality (row 0) vs finite inequalities for QPTH (box 0<=w<=w_max and sector S w <= cap)
    Aeq_base = A_t[0:1, :]
    beq_base = lb_t[0:1, :]
    in_mask = torch.arange(A_t.shape[0]) > 0
    lb_fin = in_mask & torch.isfinite(lb_t[:, 0])
    ub_fin = in_mask & torch.isfinite(ub_t[:, 0])
    G_base = torch.cat([-A_t[lb_fin], A_t[ub_fin]], dim=0)
    h_base = torch.cat([-lb_t[lb_fin], ub_t[ub_fin]], dim=0)

    def expand_cons(B):
        return (
            A_t.unsqueeze(0).expand(B, -1, -1).contiguous(),
            lb_t.unsqueeze(0).expand(B, -1, -1).contiguous(),
            ub_t.unsqueeze(0).expand(B, -1, -1).contiguous(),
            G_base.unsqueeze(0).expand(B, -1, -1).contiguous(),
            h_base.unsqueeze(0).expand(B, -1, -1).contiguous(),
            Aeq_base.unsqueeze(0).expand(B, -1, -1).contiguous(),
            beq_base.unsqueeze(0).expand(B, -1, -1).contiguous(),
        )

    X_tr_t = torch.tensor(X_tr, dtype=torch.float64)
    Q_tr_t = torch.tensor(Q_tr, dtype=torch.float64)
    r_tr_t = torch.tensor(r_tr, dtype=torch.float64).unsqueeze(2)
    X_va_t = torch.tensor(X_va, dtype=torch.float64)
    Q_va_t = torch.tensor(Q_va, dtype=torch.float64)
    r_va_t = torch.tensor(r_va, dtype=torch.float64).unsqueeze(2)
    X_te_t = torch.tensor(X_te, dtype=torch.float64)
    Q_te_t = torch.tensor(Q_te, dtype=torch.float64)

    A_va, lb_va, ub_va, G_va, h_va, Aeq_va, beq_va = expand_cons(T_va)
    A_te, lb_te, ub_te, G_te, h_te, Aeq_te, beq_te = expand_cons(T_te)

    fwd_time = 0.0
    bwd_time = 0.0
    admm_time = 0.0
    polish_time = 0.0
    total_iters = 0
    n_batches_total = 0
    polish_acc = 0
    polish_cnt = 0

    best_val_loss = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    epoch_logs = []

    rng = np.random.RandomState(seed)
    for ep in range(n_epochs):
        perm = rng.permutation(T_tr)
        ep_loss = 0.0
        ep_n = 0
        for start_i in range(0, T_tr, batch_size):
            b_idx = perm[start_i : start_i + batch_size]
            B = len(b_idx)
            A_b, lb_b, ub_b, G_b, h_b, Aeq_b, beq_b = expand_cons(B)
            p_hat = -model(X_tr_t[b_idx])  # minimize 0.5 w^T Q w - mu_hat^T w

            t0 = time.perf_counter()
            w_b, info = solve_layer(layer, method, Q_tr_t[b_idx], p_hat, A_b, lb_b, ub_b, G_b, h_b, Aeq_b, beq_b)
            fwd_time += time.perf_counter() - t0
            n_batches_total += 1
            if info is not None:
                total_iters += info["iter"]
                admm_time += info["admm_time"]
                polish_time += info["polish_time"]
                if info["polish_status"] is not None:
                    polish_acc += sum(r == "accepted" for r, _ in info["polish_status"])
                    polish_cnt += len(info["polish_status"])

            # Decision-focused realized Markowitz loss (scaled by 100 for numerical gradient clarity)
            quad = 0.5 * torch.matmul(torch.matmul(w_b.transpose(1, 2), Q_tr_t[b_idx]), w_b).squeeze(-1).squeeze(-1)
            ret = (r_tr_t[b_idx] * w_b).sum(dim=(1, 2))
            loss = (quad - ret).mean() * 100.0

            optimizer.zero_grad()
            t1 = time.perf_counter()
            loss.backward()
            bwd_time += time.perf_counter() - t1
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            ep_loss += float(loss.item()) * B
            ep_n += B

        # Validation evaluation
        with torch.no_grad():
            p_va = -model(X_va_t)
            w_va, _ = solve_layer(layer, method, Q_va_t, p_va, A_va, lb_va, ub_va, G_va, h_va, Aeq_va, beq_va)
            quad_va = 0.5 * torch.matmul(torch.matmul(w_va.transpose(1, 2), Q_va_t), w_va).squeeze(-1).squeeze(-1)
            ret_va = (r_va_t * w_va).sum(dim=(1, 2))
            val_loss = float((quad_va - ret_va).mean().item() * 100.0)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        epoch_logs.append({"epoch": ep, "train_loss": ep_loss / ep_n, "val_loss": val_loss})

    # Load best validation checkpoint and evaluate out-of-sample test decisions
    model.load_state_dict(best_state)
    with torch.no_grad():
        p_te = -model(X_te_t)
        t_inf0 = time.perf_counter()
        w_te, info_te = solve_layer(layer, method, Q_te_t, p_te, A_te, lb_te, ub_te, G_te, h_te, Aeq_te, beq_te)
        infer_time = time.perf_counter() - t_inf0
        if info_te is not None:
            res_te = kkt_residuals(Q_te_t, p_te, A_te, lb_te, ub_te, w_te, info_te["y"])
            test_kkt = float(res_te["kkt"].max().item())
        else:
            test_kkt = float("nan")

    train_stats = {
        "forward_s": fwd_time,
        "backward_s": bwd_time,
        "total_s": fwd_time + bwd_time,
        "admm_s": admm_time,
        "polish_s": polish_time,
        "infer_s": infer_time,
        "mean_iters": total_iters / max(n_batches_total, 1),
        "total_iters": total_iters,
        "polish_acc_rate": (polish_acc / polish_cnt) if polish_cnt > 0 else 0.0,
        "best_val_loss": best_val_loss,
        "test_max_kkt": test_kkt,
    }
    return w_te[:, :, 0].numpy(), train_stats, epoch_logs, model.linear.weight.detach().numpy().flatten()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gamma", type=float, default=5.0)
    parser.add_argument("--w-max", type=float, default=0.12)
    parser.add_argument("--sector-cap", type=float, default=0.30)
    parser.add_argument("--tols", type=float, nargs="+", default=[1e-3, 1e-5])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--methods", type=str, nargs="+", default=["DFL-QPTH", "DFL-SCQPTH", "DFL-AA", "DFL-KKT", "DFL-AA-KKT"])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--out-dir", type=str, default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    out_dir = Path(args.out_dir)
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{time.strftime('%H:%M:%S')}] Preparing Kenneth French 49-Industry features & covariances...", flush=True)
    data = build_features_and_covariances(gamma=args.gamma)
    dates, ind_cols, feat_names = data["dates"], data["ind_cols"], data["feat_names"]
    X, Q, r, rf = data["X"], data["Q"], data["r"], data["rf"]
    A_np, lb_np, ub_np = build_constraints(ind_cols, w_max=args.w_max, sector_cap=args.sector_cap)

    # Chronological Train / Val / Test split
    tr_mask = dates < "2019-01-01"
    va_mask = (dates >= "2019-01-01") & (dates < "2021-01-01")
    te_mask = dates >= "2021-01-01"

    X_tr, Q_tr, r_tr, rf_tr = X[tr_mask], Q[tr_mask], r[tr_mask], rf[tr_mask]
    X_va, Q_va, r_va, rf_va = X[va_mask], Q[va_mask], r[va_mask], rf[va_mask]
    X_te, Q_te, r_te, rf_te = X[te_mask], Q[te_mask], r[te_mask], rf[te_mask]
    te_dates = dates[te_mask]

    print(
        f"Split sizes | Train: {tr_mask.sum()} ({dates[tr_mask][0].date()}..{dates[tr_mask][-1].date()}) | "
        f"Val: {va_mask.sum()} ({dates[va_mask][0].date()}..{dates[va_mask][-1].date()}) | "
        f"Test: {te_mask.sum()} ({te_dates[0].date()}..{te_dates[-1].date()}) | "
        f"Constraints: m={A_np.shape[0]} (1 eq + {A_np.shape[0]-1} ineq), n={A_np.shape[1]}",
        flush=True,
    )

    # Compute Oracle hindsight optimal utility on Test split for regret computation
    W_oracle = osqp_solve_portfolio(Q_te, -r_te, A_np, lb_np, ub_np)
    oracle_quad = np.einsum("ti,tij,tj->t", W_oracle, Q_te, W_oracle)
    oracle_util = 0.5 * oracle_quad - np.sum(W_oracle * r_te, axis=1)

    results = []
    wealth_df = pd.DataFrame(index=te_dates)

    # 1. Equal-Weight (1/N) baseline
    base_path = parts_dir / "baselines.csv"
    base_wl_path = parts_dir / "baselines_wealth.csv"
    if not (base_path.exists() and base_wl_path.exists()):
        base_rows = []
        base_wl = pd.DataFrame(index=te_dates)
        W_ew = np.full((len(te_dates), len(ind_cols)), 1.0 / len(ind_cols))
        m_ew, _, wl_ew = portfolio_metrics(W_ew, Q_te, r_te, rf_te, A_np, lb_np, ub_np, oracle_util)
        base_rows.append({"method": "Equal-Weight", "tol": 0.0, "seed": -1, **m_ew})
        base_wl["Equal-Weight"] = wl_ew
        print(f"  Equal-Weight | Sharpe={m_ew['sharpe']:.3f} | AnnRet={m_ew['ann_return']*100:.2f}% | MaxDD={m_ew['max_drawdown']*100:.2f}% | Regret={m_ew['mean_regret']:.6f}", flush=True)

        # 2. GMVP baseline (mu = 0)
        W_gmvp = osqp_solve_portfolio(Q_te, np.zeros_like(r_te), A_np, lb_np, ub_np)
        m_gmvp, _, wl_gmvp = portfolio_metrics(W_gmvp, Q_te, r_te, rf_te, A_np, lb_np, ub_np, oracle_util)
        base_rows.append({"method": "GMVP", "tol": 0.0, "seed": -1, **m_gmvp})
        base_wl["GMVP"] = wl_gmvp
        print(f"  GMVP         | Sharpe={m_gmvp['sharpe']:.3f} | AnnRet={m_gmvp['ann_return']*100:.2f}% | MaxDD={m_gmvp['max_drawdown']*100:.2f}% | Regret={m_gmvp['mean_regret']:.6f}", flush=True)

        # 3. Two-Stage Predict-then-Optimize (Ridge MSE on Train, select alpha on Val)
        from sklearn.linear_model import Ridge

        X_tr_flat = X_tr.reshape(-1, X_tr.shape[-1])
        y_tr_flat = r_tr.reshape(-1)
        best_alpha, best_va_obj = None, float("inf")
        best_W_te_2s = None
        for alpha in [1.0, 10.0, 100.0, 1000.0, 5000.0, 20000.0]:
            reg = Ridge(alpha=alpha).fit(X_tr_flat, y_tr_flat)
            mu_va = reg.predict(X_va.reshape(-1, X_va.shape[-1])).reshape(X_va.shape[0], -1)
            W_va_2s = osqp_solve_portfolio(Q_va, -mu_va, A_np, lb_np, ub_np)
            va_obj = float(np.mean(0.5 * np.einsum("ti,tij,tj->t", W_va_2s, Q_va, W_va_2s) - np.sum(W_va_2s * r_va, axis=1)))
            if va_obj < best_va_obj:
                best_va_obj = va_obj
                best_alpha = alpha
                mu_te = reg.predict(X_te.reshape(-1, X_te.shape[-1])).reshape(X_te.shape[0], -1)
                best_W_te_2s = osqp_solve_portfolio(Q_te, -mu_te, A_np, lb_np, ub_np)

        m_2s, _, wl_2s = portfolio_metrics(best_W_te_2s, Q_te, r_te, rf_te, A_np, lb_np, ub_np, oracle_util)
        base_rows.append({"method": "Two-Stage (MSE)", "tol": 0.0, "seed": -1, **m_2s})
        base_wl["Two-Stage (MSE)"] = wl_2s
        print(f"  Two-Stage    | alpha={best_alpha} | Sharpe={m_2s['sharpe']:.3f} | AnnRet={m_2s['ann_return']*100:.2f}% | MaxDD={m_2s['max_drawdown']*100:.2f}% | Regret={m_2s['mean_regret']:.6f}", flush=True)
        pd.DataFrame(base_rows).to_csv(base_path, index=False)
        base_wl.to_csv(base_wl_path)

    # 4. Decision-Focused Learning methods (checkpointed per tol/method/seed)
    dfl_methods = args.methods
    for tol in args.tols:
        tol_tag = f"{tol:.0e}".replace("-0", "-")
        for method in dfl_methods:
            for seed in args.seeds:
                r_path = parts_dir / f"run_{method}_t{tol_tag}_s{seed}.csv"
                w_path = parts_dir / f"wl_{method}_t{tol_tag}_s{seed}.csv"
                e_path = parts_dir / f"ep_{method}_t{tol_tag}_s{seed}.csv"
                if r_path.exists() and w_path.exists():
                    continue
                W_te_m, t_stats, ep_logs, weights = train_dfl(
                    method=method,
                    tol=tol,
                    seed=seed,
                    X_tr=X_tr, Q_tr=Q_tr, r_tr=r_tr,
                    X_va=X_va, Q_va=Q_va, r_va=r_va,
                    X_te=X_te, Q_te=Q_te,
                    A_np=A_np, lb_np=lb_np, ub_np=ub_np,
                    n_epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                )
                met, _, wl = portfolio_metrics(W_te_m, Q_te, r_te, rf_te, A_np, lb_np, ub_np, oracle_util)
                row = {"method": method, "tol": tol, "seed": seed, **met, **t_stats}
                pd.DataFrame([row]).to_csv(r_path, index=False)
                pd.DataFrame({f"{method}_{tol_tag}_s{seed}": wl}, index=te_dates).to_csv(w_path)
                pd.DataFrame([{"method": method, "tol": tol, "seed": seed, **e} for e in ep_logs]).to_csv(e_path, index=False)
                print(
                    f"  {method:11s} tol={tol_tag} s={seed} | tot={t_stats['total_s']:5.2f}s it={t_stats['mean_iters']:5.1f} | "
                    f"Sharpe={met['sharpe']:.3f} AnnRet={met['ann_return']*100:.2f}% MaxDD={met['max_drawdown']*100:.2f}% | "
                    f"BudgetErr={met['max_budget_err']:.2e} KKT={t_stats['test_max_kkt']:.2e}",
                    flush=True,
                )

    if args.no_merge:
        print(f"[{time.strftime('%H:%M:%S')}] Portfolio shard DONE (skipped merge).", flush=True)
        return

    # Merge all parts cleanly
    run_dfs = [pd.read_csv(base_path)] + [pd.read_csv(p) for p in sorted(parts_dir.glob("run_*.csv"))]
    pd.concat(run_dfs, ignore_index=True).to_csv(out_dir / "runs.csv", index=False)

    ep_files = sorted(parts_dir.glob("ep_*.csv"))
    if ep_files:
        pd.concat([pd.read_csv(p) for p in ep_files], ignore_index=True).to_csv(out_dir / "epochs.csv", index=False)

    wealth_df = pd.read_csv(base_wl_path, index_col=0, parse_dates=True)
    # Average wealth curves across seeds per (method, tol_tag)
    grouped_wl = {}
    for wp in sorted(parts_dir.glob("wl_*.csv")):
        df_w = pd.read_csv(wp, index_col=0, parse_dates=True)
        col = df_w.columns[0]
        key = col.rsplit("_s", 1)[0]
        grouped_wl.setdefault(key, []).append(df_w[col].to_numpy())
    for key, arrs in grouped_wl.items():
        wealth_df[key] = np.mean(arrs, axis=0)
    wealth_df.to_csv(out_dir / "wealth_curves.csv")
    print(f"[{time.strftime('%H:%M:%S')}] Saved merged runs.csv, epochs.csv, wealth_curves.csv to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
