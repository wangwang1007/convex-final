"""Shared, deterministic Experiment 2 data and timing protocol."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXP1 = ROOT.parent / "exp1"
for name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "4"
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".local" / "matplotlib"))
sys.path[:0] = [str(EXP1 / "vendor" / pkg) for pkg in ("scqpth", "scqpth_bench")]

import csv
import time
import warnings

import numpy as np
import torch
from experiments.utils import create_qp_data
from scqpth.control import scqpth_control
from scqpth.scqpth import SCQPTHNet

SIZES = (10, 25, 50, 100, 250, 500, 740, 1000)
SOLVERS = ("SCQPTH", "QPTH", "CVXPYLayers")


def data(n, m, seed, batch=32, requires_grad=True):
    return create_qp_data(n, m, batch, prob=.15, seed=seed, requires_grad=requires_grad)


def cvx_model(n, m, sparse=None):
    import cvxpy as cp
    from cvxpylayers.torch import CvxpyLayer
    from exp2.sparse_compile import sparse_compile

    root = cp.Parameter((n, n))
    p = cp.Parameter(n)
    G = cp.Parameter((2*m, n))
    h = cp.Parameter(2*m)
    x = cp.Variable(n)
    z = cp.Variable(1)
    problem = cp.Problem(cp.Minimize(.5*z + p.T @ x),
                         [G @ x <= h, cp.sum_squares(root @ x) <= z])
    if sparse is None:
        sparse = n >= 250
    with sparse_compile(n, m, sparse):
        return CvxpyLayer(problem, parameters=[root, p, G, h], variables=[x, z])


def model(name, n, m, tol):
    if name == "SCQPTH":
        return SCQPTHNet(scqpth_control(eps_abs=tol, eps_rel=tol))
    if name == "QPTH":
        from qpth.qp import QPFunction
        return QPFunction(eps=tol, verbose=0, notImprovedLim=3, maxIter=20, check_Q_spd=False)
    if name == "CVXPYLayers":
        return cvx_model(n, m)
    raise ValueError(name)


def measure(name, layer, inputs, tol):
    """One complete batch. Match the upstream script's forward/backward boundary."""
    Q, p, A, lo, hi, G, h = inputs
    batch, n, _ = p.shape
    if name == "QPTH":
        upstream = torch.ones(batch, n)
        pv, hv = p.squeeze(-1), h.squeeze(-1)
    else:
        upstream = torch.ones(batch, n, 1)
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("once")
        start = time.perf_counter()
        if name == "QPTH":
            x = layer(Q, pv, G, hv, Q.new_empty(0), Q.new_empty(0))
        elif name == "CVXPYLayers":
            x = layer(torch.linalg.cholesky(Q, upper=True), p.squeeze(-1), G,
                      h.squeeze(-1), solver_args={"max_iters": 10000, "eps": tol})[0]
        else:
            x = layer(Q, p, A, lo, hi)
        forward = time.perf_counter() - start
        start = time.perf_counter()
        if name == "CVXPYLayers":
            x.sum().backward()
        else:
            x.backward(upstream)
        backward = time.perf_counter() - start
    x = x.detach().reshape(batch, n, 1)
    gradients = [t.grad for t in (Q, p, A, lo, hi) if t.requires_grad]
    finite = all(t is not None and torch.isfinite(t).all().item() for t in [x, *gradients])
    with torch.no_grad():
        ax = A @ x
        violation = torch.maximum(lo-ax, ax-hi).clamp_min(0).max().item()
    message = " | ".join(dict.fromkeys(" ".join(str(w.message).split())[:160] for w in notes))
    info = dict(forward=forward, backward=backward, total=forward+backward,
                finite=int(finite), max_violation=violation, warnings=message[:400])
    return info, x, p.grad, Q.grad


def records(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_rows(path, rows):
    if not rows:
        raise ValueError(f"Empty table: {path}")
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
