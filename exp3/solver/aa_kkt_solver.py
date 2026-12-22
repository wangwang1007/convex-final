"""General linear-constraint SCQPTH with Anderson Acceleration and KKT Polishing.

Extends the Experiment 1 box-constrained AA-KKT-SCQPTH solver to general
strictly convex quadratic programs with both equality and two-sided linear
inequality constraints:

    min_x  0.5 * x^T Q x + p^T x
    s.t.   lb <= A x <= ub

where Q is SPD (n x n), A is (m x n), and equality rows satisfy lb_i == ub_i.
"""
from __future__ import annotations

import time
import torch
import torch.nn as nn


def make_control(**overrides):
    """Default SCQPTH control dictionary matching upstream scqpth_control()."""
    ctrl = {
        "max_iters": 10_000,
        "eps_abs": 1e-3,
        "eps_rel": 1e-3,
        "eps_infeas": 1e-4,
        "check_solved": 25,
        "check_feasible": 25,
        "alpha": 1.2,
        "alpha_iter": 100,
        "rho": None,
        "rho_min": 1e-6,
        "rho_max": 1e6,
        "adaptive_rho": True,
        "adaptive_rho_tol": 10,
        "adaptive_rho_iter": 50,
        "adaptive_rho_max_iter": 1_000,
        "sigma": 0.0,
        "verbose": False,
        "scale": True,
        "beta": None,
        "warm_start": False,
        "unroll": False,
        "eps": 1e-6,
        "aa": False,
        "aa_depth": 5,
        "aa_stride": 3,
        "kkt_polish": False,
        "kkt_max_rounds": 5,
        "kkt_tol": 1e-9,
        "trace": False,
    }
    ctrl.update(overrides)
    return ctrl


class Anderson:
    """Regularized Type-II Anderson mixing, one small least-squares fit per QP."""

    def __init__(self, lo: torch.Tensor, hi: torch.Tensor, depth: int = 5, stride: int = 3):
        self.lo = lo
        self.hi = hi
        self.depth = depth
        self.stride = stride
        self.attempts = 0
        self.rejected = 0
        self.mask = None
        self.clear()

    def clear(self):
        self.history = []
        self.pending = None

    def advance(self, i, x0, z0, u0, x, z, u, check, switch):
        if self.pending is not None:
            prev_norm, old = self.pending
            self.pending = None
            d = torch.cat((x - x0, (z + u) - (z0 + u0)), dim=1)
            good = d.norm(dim=1, keepdim=True) <= prev_norm
            self.rejected = self.rejected + ((~good) & self.mask).sum()
            return tuple(torch.where(good | (~self.mask), t, s) for t, s in zip((x, z, u), old))

        if i % self.stride or i % check in (0, check - 1) or i == switch - 1:
            return x, z, u

        f = torch.cat((x, z + u), dim=1)
        g = f - torch.cat((x0, z0 + u0), dim=1)
        self.history.append((f, g))
        if len(self.history) > self.depth + 1:
            self.history.pop(0)
        if len(self.history) < 3:
            return x, z, u

        fs, gs = zip(*self.history[:-1])
        dg = g - torch.cat(gs, dim=2)
        gram = dg.mT @ dg
        diag = gram.diagonal(dim1=1, dim2=2)
        diag.add_(1e-8 * diag.mean(1, keepdim=True) + 1e-28)
        try:
            coef = torch.linalg.solve(gram, dg.mT @ g)
        except RuntimeError:
            self.clear()
            return x, z, u

        candidate = f - (f - torch.cat(fs, dim=2)) @ coef
        xx, v = candidate.split((x.shape[1], z.shape[1]), dim=1)
        zz = torch.clamp(v, min=self.lo, max=self.hi)
        self.pending = (g.norm(dim=1, keepdim=True), (x, z, u))
        self.attempts = self.attempts + self.mask.sum()
        return tuple(torch.where(self.mask, t, s) for t, s in zip((xx, zz, v - zz), (x, z, u)))


@torch.no_grad()
def kkt_residuals(Q, p, A, lb, ub, x, y):
    """Exact unscaled KKT residuals for min 0.5 x^T Q x + p^T x s.t. lb <= Ax <= ub.

    Returns a dict of per-sample (B,) tensors:
      - station: ||Qx + p + A^T y||_inf
      - comp:    ||Ax - clip(Ax + y, lb, ub)||_inf  (feasibility + dual sign + complementarity)
      - feas:    max(max(lb - Ax, 0), max(Ax - ub, 0))_inf
      - kkt:     max(station, comp)
      - scale:   1 + max(||Qx||_inf, ||p||_inf, ||A^T y||_inf, ||Ax||_inf)
      - kkt_rel: kkt / scale
    """
    Ax = torch.matmul(A, x)
    Qx = torch.matmul(Q, x)
    ATy = torch.matmul(A.mT, y)
    station = (Qx + p + ATy).abs().amax(dim=(1, 2))
    proj = torch.clamp(Ax + y, min=lb, max=ub)
    comp = (Ax - proj).abs().amax(dim=(1, 2))
    feas = torch.maximum(
        torch.clamp(lb - Ax, min=0.0),
        torch.clamp(Ax - ub, min=0.0),
    ).amax(dim=(1, 2))
    scale = 1.0 + torch.maximum(
        torch.maximum(Qx.abs().amax(dim=(1, 2)), p.abs().amax(dim=(1, 2))),
        torch.maximum(ATy.abs().amax(dim=(1, 2)), Ax.abs().amax(dim=(1, 2))),
    )
    kkt = torch.maximum(station, comp)
    return {
        "station": station,
        "comp": comp,
        "feas": feas,
        "kkt": kkt,
        "scale": scale,
        "kkt_rel": kkt / scale,
    }


@torch.no_grad()
def polish_general_qp(Q, p, A, lb, ub, x, z, y, max_rounds: int = 5, tol: float = 1e-9):
    """Guarded Primal-Dual Active-Set (PDAS) KKT polishing for general linear constraints.

    Solves the reduced Schur-complement KKT system on the predicted active set:
        Q x + A_act^T y_act = -p
        A_act x             = b_act
    using one Cholesky factorization of Q per sample plus small active-set Schur solves.
    Independently accepted or reverted per batch item based on exact unscaled KKT residual.
    """
    X = x.clone()
    Z = z.clone()
    Y = y.clone()
    before_res = kkt_residuals(Q, p, A, lb, ub, x, y)
    before_kkt = before_res["kkt"]
    scales = before_res["scale"]

    n_batch, n_x, _ = x.shape
    status = []
    for j in range(n_batch):
        b_kkt = before_kkt[j].item()
        sc = scales[j].item()
        if b_kkt <= 1e-12 * sc:
            status.append(("already_accurate", 0))
            continue

        q = Q[j]
        b = p[j]
        a_mat = A[j]
        lo = lb[j]
        hi = ub[j]

        chol_q, info_q = torch.linalg.cholesky_ex(q)
        if info_q.item() != 0:
            status.append(("q_factorization", 0))
            continue

        x_unc = torch.cholesky_solve(-b, chol_q)
        eq = (hi - lo).abs() <= 1e-12
        ax0 = a_mat @ x[j]
        lower = (~eq) & (((y[j] < 0) & (z[j] <= lo + 1e-12)) | (ax0 < lo - 1e-9))
        upper = (~eq) & (~lower) & (((y[j] > 0) & (z[j] >= hi - 1e-12)) | (ax0 > hi + 1e-9))

        reason = "round_limit"
        count = 0
        for count in range(1, max_rounds + 1):
            active = eq | lower | upper
            idx = active.flatten().nonzero().flatten()
            k = idx.numel()
            if k == 0:
                x_cand = x_unc
                y_cand = torch.zeros_like(lo)
            else:
                a_act = a_mat.index_select(0, idx)
                b_act = torch.where(upper.index_select(0, idx), hi.index_select(0, idx), lo.index_select(0, idx))
                w_mat = torch.cholesky_solve(a_act.T, chol_q)
                schur = a_act @ w_mat
                schur = 0.5 * (schur + schur.T)
                rhs_y = a_act @ x_unc - b_act
                solved_y = False
                if k <= n_x:
                    chol_s, info_s = torch.linalg.cholesky_ex(schur)
                    if info_s.item() == 0:
                        y_act = torch.cholesky_solve(rhs_y, chol_s)
                        solved_y = True
                if not solved_y:
                    # Degenerate vertex (linearly dependent active constraints): minimum-norm lstsq
                    y_act = torch.linalg.lstsq(schur, rhs_y, rcond=1e-11).solution
                x_cand = x_unc - w_mat @ y_act
                y_cand = torch.zeros_like(lo)
                y_cand[idx] = y_act

            if not (torch.isfinite(x_cand).all().item() and torch.isfinite(y_cand).all().item()):
                reason = "nonfinite"
                break

            z_cand = a_mat @ x_cand
            free = ~(eq | lower | upper)
            new_lower = (~eq) & ((lower & (y_cand <= 0.0)) | (free & (z_cand < lo - 1e-12)))
            new_upper = (~eq) & (~new_lower) & ((upper & (y_cand >= 0.0)) | (free & (z_cand > hi + 1e-12)))

            if torch.equal(new_lower, lower) and torch.equal(new_upper, upper):
                stat_c = (q @ x_cand + b + a_mat.T @ y_cand).abs().max().item()
                comp_c = (z_cand - torch.clamp(z_cand + y_cand, min=lo, max=hi)).abs().max().item()
                kkt_c = max(stat_c, comp_c)
                if kkt_c <= tol * sc and kkt_c <= b_kkt:
                    X[j] = x_cand
                    Z[j] = z_cand
                    Y[j] = y_cand
                    reason = "accepted"
                else:
                    reason = "residual"
                break

            lower, upper = new_lower, new_upper

        status.append((reason, count))

    return X, Z, Y, status


@torch.no_grad()
def scqpth_solve(Q, p, A, lb, ub, control, x=None, z=None, y=None):
    """SCQPTH ADMM forward solve with optional Anderson Acceleration and KKT polishing."""
    max_iters = control.get("max_iters", 10_000)
    eps_abs = control.get("eps_abs", 1e-3)
    eps_rel = control.get("eps_rel", 1e-3)
    eps_infeas = control.get("eps_infeas", 1e-4)
    check_solved = control.get("check_solved", 25)
    check_feasible = control.get("check_feasible", check_solved)
    check_feasible = max(round(check_feasible / check_solved), 1) * check_solved
    alpha = control.get("alpha", 1.2)
    alpha_iter = control.get("alpha_iter", 100)
    rho = control.get("rho")
    rho_min = control.get("rho_min", 1e-6)
    rho_max = control.get("rho_max", 1e6)
    adaptive_rho = control.get("adaptive_rho", True)
    adaptive_rho_tol = control.get("adaptive_rho_tol", 10)
    adaptive_rho_iter = control.get("adaptive_rho_iter", 50)
    adaptive_rho_iter = max(round(adaptive_rho_iter / check_solved), 1) * check_solved
    adaptive_rho_max_iter = control.get("adaptive_rho_max_iter", 1_000)
    sigma = max(control.get("sigma", 0.0), 0.0)
    verbose = control.get("verbose", False)
    scale = control.get("scale", True)
    beta = control.get("beta")
    warm_start = control.get("warm_start", False)

    Q_orig, p_orig, A_orig, lb_orig, ub_orig = Q, p, A, lb, ub
    device = Q.device
    dtype = Q.dtype

    n_batch = Q.shape[0]
    n_A = A.shape[1]
    n_x = A.shape[2]
    if p is None:
        p = torch.zeros((n_batch, n_x, 1), dtype=dtype, device=device)
        p_orig = p
    p_norm = torch.linalg.norm(p, ord=torch.inf, dim=1, keepdim=True)
    any_lb = torch.max(lb) > -float("inf")
    any_ub = torch.min(ub) < float("inf")

    if scale:
        if Q is not None:
            Q_norm = torch.linalg.norm(Q, ord=torch.inf, dim=1)
            idx = Q_norm <= 0.0
            if torch.any(idx):
                Q_norm_min = torch.clamp(Q_norm.mean(dim=1), min=1e-6)
                Q_norm_clamp = torch.clamp(Q_norm, min=Q_norm_min.unsqueeze(1))
                Q_norm[idx] = Q_norm_clamp[idx]
            D = torch.sqrt(1.0 / Q_norm)
            if beta is None:
                v = torch.quantile(D, q=torch.tensor([0.10, 0.90], dtype=dtype, device=device), dim=1)
                beta_val = (1.0 - v[[0]] / v[[1]]).T
            else:
                beta_val = beta
            D = (1.0 - beta_val) * D + beta_val * D.mean(dim=1, keepdim=True)
            Q = D.unsqueeze(2) * Q * D.unsqueeze(1)
        else:
            D = 1.0
        p = D.unsqueeze(2) * p
        AD = A * D.unsqueeze(1)
        AD_norm = torch.linalg.norm(AD, ord=torch.inf, dim=2)
        idx = AD_norm <= 0.0
        if torch.any(idx):
            AD_norm_min = torch.clamp(AD_norm.mean(dim=1), min=1e-6)
            AD_norm_clamp = torch.clamp(AD_norm, min=AD_norm_min.unsqueeze(1))
            AD_norm[idx] = AD_norm_clamp[idx]
        E = (1.0 / AD_norm).unsqueeze(2)
        D = D.unsqueeze(2)
        A = E * AD
        lb = E * lb
        ub = E * ub
    else:
        D = 1.0
        E = 1.0

    lb_inf = torch.isinf(lb)
    ub_inf = torch.isinf(ub)
    lb_finite = lb.clone() if torch.any(lb_inf).item() else lb
    if torch.any(lb_inf).item():
        lb_finite[lb_inf] = 1.0
    ub_finite = ub.clone() if torch.any(ub_inf).item() else ub
    if torch.any(ub_inf).item():
        ub_finite[ub_inf] = 1.0

    AT = torch.transpose(A, dim0=1, dim1=2)
    ATA = torch.matmul(AT, A)

    if rho is None:
        A_norm = torch.linalg.matrix_norm(ATA, keepdim=True)
        if Q is not None:
            Q_norm = torch.linalg.matrix_norm(Q, keepdim=True)
            rho = Q_norm / A_norm
        else:
            rho = 1.0 / A_norm
        rho = rho * (n_A / n_x) ** 0.5
        rho = torch.clamp(rho, min=rho_min, max=rho_max)

    if warm_start and (x is not None) and (z is not None) and (y is not None):
        x = 0.95 * (x / D)
        z = 0.95 * (E * z)
        y = 0.95 * (y / E)
        u = y / rho
    else:
        x = torch.zeros((n_batch, n_x, 1), dtype=dtype, device=device)
        z = torch.zeros((n_batch, n_A, 1), dtype=dtype, device=device)
        u = torch.zeros((n_batch, n_A, 1), dtype=dtype, device=device)

    M = Q + rho * ATA if Q is not None else rho * ATA
    if sigma > 0:
        diag = M.diagonal(dim1=1, dim2=2) + sigma
        M[:, range(n_x), range(n_x)] = diag
    LU, P = torch.linalg.lu_factor(M)

    is_optimal = torch.zeros((n_batch, 1, 1), dtype=torch.bool, device=device)
    is_infeas = torch.zeros((n_batch, 1, 1), dtype=torch.bool, device=device)
    is_primal_infeas = torch.zeros((n_batch, 1, 1), dtype=torch.bool, device=device)
    is_dual_infeas = torch.zeros((n_batch, 1, 1), dtype=torch.bool, device=device)
    do_stop = torch.zeros((n_batch, 1, 1), dtype=torch.bool, device=device)
    primal_error = dual_error = tol_primal_rel_norm = tol_dual_rel_norm = torch.ones((n_batch, 1, 1), dtype=dtype, device=device)
    tol_primal = tol_dual = torch.ones((n_batch, 1, 1), dtype=dtype, device=device)

    trace = []
    use_aa = bool(control.get("aa", False))
    aa = Anderson(lb, ub, depth=control.get("aa_depth", 5), stride=control.get("aa_stride", 3)) if use_aa else None
    refactors = 0
    wait = 0

    t_admm_start = time.perf_counter()
    for i in range(max_iters):
        if adaptive_rho and i % adaptive_rho_iter == 0 and 0 < i < adaptive_rho_max_iter:
            num = primal_error / torch.clamp(tol_primal_rel_norm, min=1e-12)
            denom = torch.clamp(dual_error / torch.clamp(tol_dual_rel_norm, min=1e-12), min=1e-12)
            ratio = (num / denom) ** 0.5
            update_rho = ((ratio > adaptive_rho_tol).sum() > 0).item() or ((ratio < (1.0 / adaptive_rho_tol)).sum() > 0).item()
            if update_rho:
                refactors += 1
                if aa:
                    aa.clear()
                    wait = max(wait, i + check_solved)
                rho_new = rho * ratio
                rho = rho * do_stop + rho_new * torch.logical_not(do_stop)
                rho = torch.clamp(rho, min=rho_min, max=rho_max)
                M = Q + rho * ATA if Q is not None else rho * ATA
                if sigma > 0:
                    diag = M.diagonal(dim1=1, dim2=2) + sigma
                    M[:, range(n_x), range(n_x)] = diag
                LU, P = torch.linalg.lu_factor(M)

        if aa:
            if i == alpha_iter + 1:
                aa.clear()
            z_before = z

        x_prev = x
        rhs = -p + rho * torch.matmul(AT, z - u) + sigma * x_prev
        x = torch.linalg.lu_solve(LU, P, rhs)
        if i > alpha_iter:
            x = alpha * x + (1.0 - alpha) * x_prev

        Ax = torch.matmul(A, x)
        z = Ax + u
        if any_lb:
            z = torch.maximum(z, lb)
        if any_ub:
            z = torch.minimum(z, ub)

        r = Ax - z
        u_prev = u
        u = u_prev + r

        if i % check_solved == 0 or i >= (max_iters - 1):
            y_prev = rho * u_prev
            y = rho * u
            ATy = torch.matmul(AT, y)
            Qx = torch.matmul(Q, x) if Q is not None else 0.0
            s = Qx + p + ATy

            primal_error = torch.linalg.norm(r / E, ord=torch.inf, dim=1, keepdim=True)
            dual_error = torch.linalg.norm(s / D, ord=torch.inf, dim=1, keepdim=True)
            if verbose:
                is_feas = torch.logical_not(is_infeas)
                print(f"iter={i} primal={(primal_error * is_feas).max().item():.3e} dual={(dual_error * is_feas).max().item():.3e}")

            Ax_norm = torch.linalg.norm(Ax / E, ord=torch.inf, dim=1, keepdim=True)
            z_norm = torch.linalg.norm(z / E, ord=torch.inf, dim=1, keepdim=True)
            ATy_norm = torch.linalg.norm(ATy / D, ord=torch.inf, dim=1, keepdim=True)
            Qx_norm = torch.linalg.norm(Qx / D, ord=torch.inf, dim=1, keepdim=True) if Q is not None else 0.0

            tol_primal_rel_norm = torch.maximum(Ax_norm, z_norm)
            tol_dual_rel_norm = torch.maximum(torch.maximum(ATy_norm, Qx_norm), p_norm)
            tol_primal = eps_abs + eps_rel * tol_primal_rel_norm
            tol_dual = eps_abs + eps_rel * tol_dual_rel_norm
            if control.get("trace"):
                trace.append((i + 1, (primal_error / tol_primal).max().item(), (dual_error / tol_dual).max().item()))
            is_optimal = torch.logical_and(primal_error < tol_primal, dual_error < tol_dual)
            if torch.all(is_optimal).item():
                break

        if i % check_feasible == 0 or i >= (max_iters - 1):
            dy = y - y_prev
            dy_neg = torch.clamp(dy, max=0.0)
            dy_pos = torch.clamp(dy, min=0.0)
            dx = x - x_prev
            dy_norm = torch.linalg.norm(E * dy, ord=torch.inf, dim=1, keepdim=True)
            dx_norm = torch.linalg.norm(D * dx, ord=torch.inf, dim=1, keepdim=True)

            tol_primal_feas = eps_infeas * dy_norm
            tol_dual_feas = eps_infeas * dx_norm

            primal_infeas_1 = torch.linalg.norm(torch.matmul(AT, dy) / D, ord=torch.inf, dim=1, keepdim=True)
            is_primal_infeas_1 = torch.logical_and(dy_norm > 1e-12, primal_infeas_1 < tol_primal_feas)
            if torch.any(is_primal_infeas_1).item():
                lb_dy = (lb_finite * dy_neg).sum(dim=1, keepdim=True) if any_lb else 0.0
                ub_dy = (ub_finite * dy_pos).sum(dim=1, keepdim=True) if any_ub else 0.0
                # Exact Farkas certificate requires u^T (dy)_+ + l^T (dy)_- < -eps_infeas * ||dy||_inf
                is_primal_infeas_2 = (lb_dy + ub_dy) < -tol_primal_feas
                is_primal_infeas = torch.logical_and(is_primal_infeas_1, is_primal_infeas_2)
            else:
                is_primal_infeas = is_primal_infeas_1

            dual_infeas_1 = torch.linalg.norm(torch.matmul(Q, dx) / D, ord=torch.inf, dim=1, keepdim=True) if Q is not None else 0.0
            dual_infeas_2 = torch.linalg.norm(p * dx, ord=torch.inf, dim=1, keepdim=True)
            dual_infeas_3 = torch.linalg.norm(torch.matmul(A, dx) / E, ord=torch.inf, dim=1, keepdim=True)
            is_dual_infeas = torch.logical_and(
                dx_norm > 1e-12,
                torch.logical_and(
                    torch.logical_and(dual_infeas_1 < tol_dual_feas, dual_infeas_2 < tol_dual_feas),
                    dual_infeas_3 < tol_dual_feas,
                ),
            )
            is_infeas = torch.logical_or(torch.logical_or(is_primal_infeas, is_dual_infeas), is_infeas)
            do_stop = torch.logical_or(is_infeas, is_optimal)
            if torch.all(do_stop).item():
                break

        if aa and i == 0:
            wait = 175 if (u.abs().amax(dim=1) == 0).float().mean().item() > 0.5 else 0
        if aa and wait <= i < max_iters - 2:
            if i % check_solved == 0:
                ratio_now = torch.maximum(primal_error / tol_primal, dual_error / tol_dual)
                aa.mask = (ratio_now >= 1.0) & (rho > 1e-4)
                att = int(aa.attempts.item() if torch.is_tensor(aa.attempts) else aa.attempts)
                rej = int(aa.rejected.item() if torch.is_tensor(aa.rejected) else aa.rejected)
                if att >= 4 * n_batch and (rej / max(att, 1)) > 0.45:
                    aa.clear()
                    wait = max_iters
            if wait <= i:
                x, z, u = aa.advance(i, x_prev, z_before, u_prev, x, z, u, check_solved, alpha_iter + 1)

    admm_time = time.perf_counter() - t_admm_start

    x = D * x
    z = z / E
    y = E * y

    polish_time = 0.0
    polish_status = None
    if control.get("kkt_polish", False):
        t_pol = time.perf_counter()
        x, z, y, polish_status = polish_general_qp(
            Q_orig,
            p_orig,
            A_orig,
            lb_orig,
            ub_orig,
            x,
            z,
            y,
            max_rounds=control.get("kkt_max_rounds", 5),
            tol=control.get("kkt_tol", 1e-9),
        )
        polish_time = time.perf_counter() - t_pol

    y_neg = torch.clamp(y, max=0.0)
    y_pos = torch.clamp(y, min=0.0)

    is_opt_np = is_optimal[:, 0, 0].cpu().numpy()
    is_inf_np = is_infeas[:, 0, 0].cpu().numpy()
    stats = (
        refactors,
        int(aa.attempts.item() if torch.is_tensor(aa.attempts) else aa.attempts) if aa else 0,
        int(aa.rejected.item() if torch.is_tensor(aa.rejected) else aa.rejected) if aa else 0,
    )
    return {
        "x": x,
        "z": z,
        "y": y,
        "y_pos": y_pos,
        "y_neg": y_neg,
        "primal_error": primal_error,
        "dual_error": dual_error,
        "rho": rho,
        "iter": i + 1,
        "is_optimal": is_opt_np,
        "is_infeas": is_inf_np,
        "stats": stats,
        "trace": trace,
        "admm_time": admm_time,
        "polish_time": polish_time,
        "polish_status": polish_status,
    }


def scqpth_grad(dl_dz, x, z, y, Q, A, lb, ub, rho=None, ATA=None, LU=None, P=None, eps=1e-6):
    """Fixed-point implicit differentiation matching SCQPTH Proposition 2 & 3.

    Includes an equality-constraint fix: rows with lb == ub always have zero
    projection derivative (dpi_dx = 0) even if y_i == 0 numerically.
    """
    dtype = x.dtype
    device = x.device
    n_batch = Q.shape[0]
    n_x = A.shape[2]
    n_A = A.shape[1]
    y_neg = torch.clamp(y, max=0.0)
    y_pos = torch.clamp(y, min=0.0)
    if rho is None:
        rho = 1.0
    u = y / rho

    AT = torch.transpose(A, dim0=1, dim1=2)
    if ATA is None:
        ATA = torch.matmul(AT, A)
    ATA = ATA.clone()
    ATA[:, range(n_x), range(n_x)] = ATA.diagonal(dim1=1, dim2=2) + eps

    xt = torch.transpose(x, 1, 2)
    s_x_u = torch.matmul(A, x) + u

    dpi_dx = torch.ones((n_batch, n_A, 1), dtype=dtype, device=device)
    dpi_dx[s_x_u > ub] = 0.0
    dpi_dx[s_x_u < lb] = 0.0
    dpi_dx[(ub - lb).abs() <= 1e-12] = 0.0

    dl_dx = torch.matmul(A, torch.linalg.solve(ATA, dl_dz)) * dpi_dx

    if LU is None or P is None:
        M = Q + rho * ATA if Q is not None else rho * ATA
        LU, P = torch.linalg.lu_factor(M)

    lhs = torch.linalg.lu_solve(LU, P, AT * (2.0 * dpi_dx.squeeze(2).unsqueeze(1) - 1.0))
    lhs = -rho * torch.matmul(A, lhs)
    diag = lhs.diagonal(dim1=1, dim2=2) + dpi_dx.squeeze(2)
    lhs[:, range(n_A), range(n_A)] = diag + eps

    d_nu = torch.linalg.solve(torch.transpose(lhs, dim0=1, dim1=2), -dl_dx)

    d_x = torch.linalg.lu_solve(LU, P, torch.matmul(AT, d_nu))
    d_x_t = torch.transpose(d_x, 1, 2)
    dl_dp = d_x

    if Q is not None:
        dl_dQ1 = torch.matmul(0.50 * d_x, xt)
        dl_dQ = dl_dQ1 + torch.transpose(dl_dQ1, 1, 2)
    else:
        dl_dQ = None

    Ax_lb = z - lb
    Ax_ub = z - ub
    Adx = torch.matmul(A, d_x)
    lb_active = y_neg < 0
    lb_not_active = torch.logical_and(torch.logical_not(lb_active), Ax_lb > eps)
    ub_active = y_pos > 0
    ub_not_active = torch.logical_and(torch.logical_not(ub_active), Ax_ub > eps)
    dy_neg = torch.zeros(y_neg.shape, dtype=dtype, device=device)
    dy_pos = torch.zeros(y_pos.shape, dtype=dtype, device=device)
    dy_neg[lb_not_active] = Adx[lb_not_active] / Ax_lb[lb_not_active]
    dy_pos[ub_not_active] = Adx[ub_not_active] / Ax_ub[ub_not_active]

    kkt = torch.matmul(A, -dl_dz - torch.matmul(Q, d_x))
    AAT = torch.matmul(A, AT)
    AAT[:, range(n_A), range(n_A)] = AAT.diagonal(dim1=1, dim2=2) + eps
    dy = torch.linalg.solve(AAT, kkt)
    dy_neg[lb_active] = dy[lb_active] / y_neg[lb_active]
    dy_pos[ub_active] = dy[ub_active] / y_pos[ub_active]

    d_y = y_neg * dy_neg + y_pos * dy_pos
    dl_dA = torch.matmul(d_y, xt) + torch.matmul(y, d_x_t)
    dl_dlb = -y_neg * dy_neg
    dl_dub = -y_pos * dy_pos

    return (dl_dQ, dl_dp, dl_dA, dl_dlb, dl_dub, None)


class GeneralQPLayer(torch.autograd.Function):
    """Differentiable general-constraint QP layer supporting SCQPTH / AA / KKT / AA-KKT."""

    @staticmethod
    def forward(ctx, Q, p, A, lb, ub, control):
        sol = scqpth_solve(Q=Q.detach(), p=p.detach(), A=A.detach(), lb=lb.detach(), ub=ub.detach(), control=control)
        control["last_info"] = {
            "iter": sol["iter"],
            "is_optimal": sol["is_optimal"],
            "is_infeas": sol["is_infeas"],
            "stats": sol["stats"],
            "admm_time": sol["admm_time"],
            "polish_time": sol["polish_time"],
            "polish_status": sol["polish_status"],
            "z": sol["z"],
            "y": sol["y"],
        }
        x, z, y = sol["x"], sol["z"], sol["y"]
        ctx.eps = control.get("eps", 1e-6)
        ctx.save_for_backward(x, z, y, Q.detach(), A.detach(), lb.detach(), ub.detach())
        return x

    @staticmethod
    def backward(ctx, dl_dz):
        x, z, y, Q, A, lb, ub = ctx.saved_tensors
        return scqpth_grad(dl_dz=dl_dz.contiguous(), x=x, z=z, y=y, Q=Q, A=A, lb=lb, ub=ub, eps=ctx.eps)


class GeneralSCQPTHNet(nn.Module):
    def __init__(self, control):
        super().__init__()
        self.control = control

    def forward(self, Q, p, A, lb, ub):
        return GeneralQPLayer.apply(Q, p, A, lb, ub, self.control)


def clarabel_solve_qp(Q_np, p_np, A_np, lb_np, ub_np, tol: float = 1e-12):
    """High-precision interior-point reference QP solver via Clarabel.rs.

    Solves: min 0.5 x^T Q x + p^T x   s.t.  lb <= A x <= ub
    Supports equality rows (|ub - lb| <= 1e-12) and finite/infinite two-sided bounds.
    """
    import clarabel
    import numpy as np
    import scipy.sparse as sp

    Q_sym = 0.5 * (Q_np + Q_np.T)
    P = sp.triu(sp.csc_matrix(Q_sym), format="csc")
    q = np.asarray(p_np, dtype=np.float64).reshape(-1)
    lb = np.asarray(lb_np, dtype=np.float64).reshape(-1)
    ub = np.asarray(ub_np, dtype=np.float64).reshape(-1)

    eq_mask = np.abs(ub - lb) <= 1e-12
    ub_mask = (~eq_mask) & np.isfinite(ub)
    lb_mask = (~eq_mask) & np.isfinite(lb)

    rows_A = []
    rows_b = []
    cones = []
    if np.any(eq_mask):
        rows_A.append(A_np[eq_mask])
        rows_b.append(lb[eq_mask])
        cones.append(clarabel.ZeroConeT(int(eq_mask.sum())))
    n_ineq = 0
    if np.any(ub_mask):
        rows_A.append(A_np[ub_mask])
        rows_b.append(ub[ub_mask])
        n_ineq += int(ub_mask.sum())
    if np.any(lb_mask):
        rows_A.append(-A_np[lb_mask])
        rows_b.append(-lb[lb_mask])
        n_ineq += int(lb_mask.sum())
    if n_ineq > 0:
        cones.append(clarabel.NonnegativeConeT(n_ineq))

    A_c = sp.csc_matrix(np.vstack(rows_A))
    b_c = np.concatenate(rows_b)
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = tol
    settings.tol_gap_rel = tol
    settings.tol_feas = tol
    solver = clarabel.DefaultSolver(P, q, A_c, b_c, cones, settings)
    sol = solver.solve()
    return np.asarray(sol.x, dtype=np.float64)
