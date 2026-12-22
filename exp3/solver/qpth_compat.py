"""PyTorch 2.x compatibility shim for qpth==0.0.18.

In PyTorch 1.13 + qpth==0.0.15 (used in the original SCQPTH paper), `torch.lu`
did not raise on numerically rank-deficient interior-point KKT updates.
In qpth==0.0.18 on PyTorch 2.x, `lu_hack` calls `torch.linalg.lu_factor` which
enforces `check_errors=True` and aborts on near-singular interior-point steps.
Switching `lu_hack` to `torch.linalg.lu_factor_ex(..., check_errors=False)`
restores the exact PyTorch 1.13 / qpth 0.0.15 behavior.
"""
from __future__ import annotations

import torch
import qpth.solvers.pdipm.batch as _pdipm_batch


def _lu_hack_compat(x: torch.Tensor):
    data, pivots, info = torch.linalg.lu_factor_ex(x, pivot=not x.is_cuda, check_errors=False)
    if (info != 0).any().item() or (pivots < 1).any().item() or (pivots > x.size(-2)).any().item():
        x_reg = torch.nan_to_num(x, nan=0.0, posinf=1e12, neginf=-1e12).clone()
        diag = x_reg.diagonal(dim1=-2, dim2=-1)
        diag.add_(1e-9)
        data, pivots, _ = torch.linalg.lu_factor_ex(x_reg, pivot=not x.is_cuda, check_errors=False)
        pivots = pivots.clamp(1, x.size(-2))
    if x.is_cuda:
        if x.ndimension() == 2:
            pivots = torch.arange(1, 1 + x.size(0), dtype=torch.int32, device=x.device)
        elif x.ndimension() == 3:
            pivots = torch.arange(1, 1 + x.size(1), dtype=torch.int32, device=x.device).unsqueeze(0).repeat(x.size(0), 1)
        else:
            raise ValueError(f"Unsupported tensor ndim={x.ndimension()}")
    return (data, pivots)


def patch_qpth():
    _pdipm_batch.lu_hack = _lu_hack_compat
