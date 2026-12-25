"""Batch rules for Experiment 2, adapted from SCQPTH (Apache-2.0, vendor/LICENSE).

The reference path is fixed to the paper's positive definite QPs with finite
bounds, no warm start and sigma=0. The historical backward remains the default.
Optional direct and compact adjoints are implemented in derivative.py.
"""
from time import perf_counter

from exp2.common import torch
from scqpth.scqpth import scqpth_grad


def norm(a):
    return torch.linalg.norm(a, ord=torch.inf, dim=1, keepdim=True)


def scales(Q, A, mode):
    if mode in ("original", "paper"):
        d = torch.sqrt(1 / torch.linalg.norm(Q, ord=torch.inf, dim=1))
        q = torch.quantile(d, d.new_tensor([.1, .9]), dim=1)
        beta = (1-q[[0]]/q[[1]]).T
        d = (1-beta)*d + beta*d.mean(dim=1, keepdim=True)
        row = torch.linalg.norm(A * d.unsqueeze(1), ord=torch.inf, dim=2)
        e = row if mode == "paper" else 1/row.clamp_min(1e-15)
        return d.unsqueeze(2), e.unsqueeze(2)
    d, e = torch.ones_like(Q[:, :, :1]), torch.ones_like(A[:, :, :1])
    if mode == "none":
        return d, e
    if mode != "ruiz":
        raise ValueError(mode)
    # Symmetric infinity-norm equilibration of [Q A'; A 0], five sweeps.
    for _ in range(5):
        H = d * Q * d.mT
        C = e * A * d.mT
        d = d / torch.maximum(norm(H), norm(C)).mT.clamp_min(1e-15).sqrt()
        e = e / norm(C.mT).mT.clamp_min(1e-15).sqrt()
    return d, e


def refactor(Q, ATA, rho, lu, piv, changed, cutoff):
    """Update factors for changed items, switching to a full batch at cutoff."""
    size = len(Q)
    if cutoff and changed.sum().item() < size*cutoff:
        indices = changed.flatten().nonzero().flatten()
        if len(indices):
            partial = Q[indices] + rho[indices]*ATA[indices]
            lu[indices], piv[indices] = torch.linalg.lu_factor(partial)
        return lu, piv, len(indices)
    factors, permutations = torch.linalg.lu_factor(Q + rho*ATA)
    return factors, permutations, size


def infeasible(Q, p, A, lo, hi, d, e, dx, dy):
    # Same certificates as upstream, restricted to finite l and u.
    ty = 1e-4*norm(e*dy)
    tx = 1e-4*norm(d*dx)
    primal = norm((A.mT @ dy)/d) < ty
    if primal.any().item():
        bound = (lo*dy.clamp(max=0)).sum(1, keepdim=True) + (hi*dy.clamp(min=0)).sum(1, keepdim=True)
        primal = primal & (bound < ty)
    dual = (norm((Q @ dx)/d) < tx) & (norm(p*dx) < tx) & (norm((A @ dx)/e) < tx)
    return primal | dual


@torch.no_grad()
def solve(Q, p, A, lo, hi, tol, group="G0", scale="original",
          limit=10000, trace=None, keep_going=False, switch=None, rescale=False,
          threshold=10.):
    """G0/G1 use batch triggers; G2/G3 use local triggers. Odd IDs cache LU."""
    if group not in ("G0", "G1", "G2", "G3", "fixed", "switch", "live"):
        raise ValueError(group)
    batch, m, n = A.shape
    local = group in ("G2", "G3", "switch")
    cutoff = 1.01 if group in ("G1", "G3") else 0
    if group == "switch":
        if switch is None:
            raise ValueError("Supply a calibrated crossover fraction")
        cutoff = switch
    p_norm = norm(p)
    d, e = scales(Q, A, scale)
    Q = d * Q * d.mT
    p = d * p
    A = e * (A * d.mT)
    lo, hi = e*lo, e*hi
    AT = A.mT
    ATA = AT @ A
    rho = torch.linalg.matrix_norm(Q, keepdim=True) / torch.linalg.matrix_norm(ATA, keepdim=True)
    rho = (rho*(m/n)**.5).clamp(1e-6, 1e6)
    x = torch.zeros_like(p)
    z, u = torch.zeros_like(lo), torch.zeros_like(lo)
    begin = perf_counter()
    lu, piv = torch.linalg.lu_factor(Q + rho*ATA)
    initial = perf_counter()-begin
    bad = torch.zeros_like(rho, dtype=torch.bool)
    count = 0
    for i in range(limit):
        # Match upstream: use residuals from the last completed check.
        if group != "fixed" and 0 < i < 1000 and i % 50 == 0:
            ratio = ((primal / primal_scale) / (dual / dual_scale).clamp_min(1e-12)).sqrt()
            crossed = (ratio > threshold) | (ratio < 1/threshold)
            adjust = (~stopped & crossed) if local else ~stopped
            triggered = (adjust if local else crossed).any().item()
            if group == "live":
                triggered = (crossed & ~stopped).any().item()
            before = rho
            matrices = 0
            seconds = 0.
            if triggered:
                rho = torch.where(adjust, rho*ratio, rho).clamp(1e-6, 1e6)
                if rescale:
                    u = u*(before/rho)
                begin = perf_counter()
                lu, piv, matrices = refactor(Q, ATA, rho, lu, piv, rho != before, cutoff)
                seconds = perf_counter()-begin
                count += matrices
            if trace is not None:
                trace.append(dict(i=i, trigger=int(triggered), crossed=int(crossed.sum()),
                                  changed=int((rho != before).sum()), stopped=int(stopped.sum()),
                                  stop_trigger=int((stopped & crossed).sum()), matrices=matrices,
                                  refactor_s=seconds, target_ratio=ratio[0].item(),
                                  target_old=before[0].item(), target_new=rho[0].item(),
                                  target_primal=primal[0].item(), target_dual=dual[0].item(),
                                  mask="".join(str(int(b)) for b in (rho != before).flatten().tolist()),
                                  rhos=" ".join(map(str, rho.flatten().tolist()))))
        old_x, old_u = x, u
        x = torch.linalg.lu_solve(lu, piv, -p + rho*(AT @ (z-u)))
        if i > 100:
            x = 1.2*x + (1-1.2)*old_x
        ax = A @ x
        z = torch.minimum(torch.maximum(ax+u, lo), hi)
        residual = ax-z
        u = old_u+residual
        if i % 25 == 0 or i == limit-1:
            y = rho*u
            aty, qx = AT @ y, Q @ x
            primal = norm(residual/e)
            dual = norm((qx+p+aty)/d)
            primal_scale = torch.maximum(norm(ax/e), norm(z/e))
            dual_scale = torch.maximum(torch.maximum(norm(aty/d), norm(qx/d)), p_norm)
            primal_tol = tol + tol*primal_scale
            dual_tol = tol + tol*dual_scale
            optimal = (primal < primal_tol) & (dual < dual_tol)
            if optimal.all().item() and not keep_going:
                break
            bad = bad | infeasible(Q, p, A, lo, hi, d, e, x-old_x, y-rho*old_u)
            stopped = bad | optimal
            if stopped.all().item() and not keep_going:
                break
    info = dict(steps=i+1, refactors=count, converged=int(optimal.sum()), infeasible=int(bad.sum()),
                primal=primal.max().item(), dual=dual.max().item())
    if trace is not None:
        info["initial_s"] = initial
    return d*x, z/e, e*y, info


class _Layer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, p, A, lo, hi, options, stats, derivative):
        x, z, y, info = solve(Q, p, A, lo, hi, **options)
        stats.update(info)
        ctx.derivative = derivative
        ctx.solved = info["converged"] == len(Q) and not info["infeasible"]
        ctx.save_for_backward(x, z, y, Q, A, lo, hi)
        return x

    @staticmethod
    def backward(ctx, grad):
        if ctx.derivative == "original":
            gradients = scqpth_grad(grad, *ctx.saved_tensors)
        elif ctx.derivative == "vendor_kkt":
            from scqpth.scqpth import scqpth_grad_kkt
            x, _, y, Q, A, lo, hi = ctx.saved_tensors
            gradients = scqpth_grad_kkt(grad,x,y,Q,A,lo,hi)
        else:
            from exp2.gradient.derivative import adjoint
            if not ctx.solved:
                raise RuntimeError("The forward iterate did not satisfy the requested tolerances.")
            gradients = adjoint(grad, *ctx.saved_tensors, mode=ctx.derivative)
        return (*gradients[:5], None, None, None)


class BatchQP(torch.nn.Module):
    """A differentiable CPU layer for batched SPD QPs with finite bounds."""
    def __init__(self, tol, normalize_rows=False, derivative="original", **options):
        super().__init__()
        if derivative not in ("original","direct","compact","vendor_kkt"):
            raise ValueError(derivative)
        self.derivative = derivative
        self.normalize_rows = normalize_rows
        self.options = dict(tol=tol, **options)
        self.stats = {}

    @classmethod
    def local(cls, tol=1e-5, normalize_rows=False, derivative="original"):
        """Per-instance update, tau=2, continuous unscaled dual, selective LU."""
        return cls(tol, normalize_rows=normalize_rows, group="G3", threshold=2.,
                   rescale=True, derivative=derivative)

    def forward(self, Q, p, A, lb, ub):
        if self.normalize_rows:
            # Equivalent constraints in a canonical coordinate system. Hold the
            # positive preconditioner fixed when taking the local derivative.
            weights = A.detach().abs().amax(dim=2, keepdim=True)
            if (weights <= 0).any().item():
                raise ValueError("Row normalization requires all constraint rows to be nonzero")
            A, lb, ub = A/weights, lb/weights, ub/weights
        return _Layer.apply(Q, p, A, lb, ub, self.options, self.stats, self.derivative)
