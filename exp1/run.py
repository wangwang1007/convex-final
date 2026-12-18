# Adapted from ipo-lab/scqpth_bench, see vendor/scqpth_bench/LICENSE
import os, sys, csv, gc, warnings, traceback
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
for var in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='4'
os.environ['MPLBACKEND']='Agg'
sys.path[:0]=['vendor/'+k for k in ('scqpth','lqp_py','scqpth_bench')]
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scqpth.control import scqpth_control
from scqpth.scqpth import SCQPTHNet

from lqp_py.solve_box_qp_admm_torch import SolveBoxQP
from lqp_py.control import box_qp_control

from qpth.qp import QPFunction

import cvxpy as cp
from cvxpylayers.torch import CvxpyLayer

from experiments.utils import create_box_qp_data, plot_profile_bars
import time as time


def models_for(n_x,tol):
    global control_scs
    from sparse_compile import sparse_compile

    control_scqpth = scqpth_control(eps_abs=tol, eps_rel=tol)
    QP_scqpth = SCQPTHNet(control_scqpth)

    control_fp = box_qp_control(max_iters=10_000, eps_rel=tol, eps_abs=tol)
    QP_lqp = SolveBoxQP(control=control_fp)

    control_optnet = {"eps": tol, "verbose": 0, "notImprovedLim": 3, "maxIter": 20, "check_Q_spd": False}
    QP_optnet = QPFunction(**control_optnet)

    # --- cvx:
    if n_x <= 500:
        Q_sqrt = cp.Parameter((n_x, n_x))
        p_cvx = cp.Parameter(n_x)
        G_cvx = cp.Parameter((2 * n_x, n_x))
        h_cvx = cp.Parameter(2 * n_x)
        x_cvx = cp.Variable(n_x)
        z_cvx = cp.Variable(1)
        obj = cp.Minimize(0.5 * z_cvx + p_cvx.T @ x_cvx)
        cons = [G_cvx @ x_cvx <= h_cvx, cp.sum_squares(Q_sqrt @ x_cvx) <= z_cvx]
        problem = cp.Problem(obj, cons)

        with sparse_compile(n_x>=250):
            QP_scs = CvxpyLayer(problem, parameters=[Q_sqrt, p_cvx, G_cvx, h_cvx], variables=[x_cvx, z_cvx])  # gp=False
        control_scs = {'max_iters': 10_000, "eps": tol}
    else:
        QP_scs = None

    models = {"SCQPTH": QP_scqpth,
              "LQP": QP_lqp,
              "QPTH": QP_optnet}
    if QP_scs is not None:
        models["Cvxpylayers"] = QP_scs
    model_names = list(models.keys())


    return models

def trial(model_name,QP,n_x,i,mode):
    n_batch=32
    Q,p,A,lb,ub,G,h=create_box_qp_data(n_x,n_batch,0.5,seed=i)
    if mode=='paper':
        lb,ub=lb*n_x,ub*n_x
        h=torch.cat((-lb,ub),dim=1)
    leaf_p=p

    # --- forward:
    if model_name == "QPTH":
        p = p[:, :, 0]
        h = h[:, :, 0]
        lb = lb[:, :, 0]
        ub = ub[:, :, 0]
        dl_dz = torch.ones((n_batch, n_x))
    else:
        dl_dz = torch.ones((n_batch, n_x, 1))

    if model_name == "QPTH":
        # --- Forward
        start = time.perf_counter()
        x = QP(Q, p, G, h, torch.empty(0, dtype=Q.dtype), torch.empty(0, dtype=Q.dtype))
        forward_time = time.perf_counter() - start
        print('forward time: {:f}'.format(forward_time))
    elif model_name == "Cvxpylayers":
        # --- Forward
        start = time.perf_counter()
        x = QP(torch.linalg.cholesky(Q, upper=True), p[:, :, 0], G, h[:, :, 0],
                   solver_args=control_scs)
        x = x[0]
        forward_time = time.perf_counter() - start
        print('forward time: {:f}'.format(forward_time))
    elif model_name == "LQP":
        # --- Forward
        start = time.perf_counter()
        x = QP.forward(Q=Q, p=p, A=None, b=None, lb=lb, ub=ub)
        forward_time = time.perf_counter() - start
        print('forward time: {:f}'.format(forward_time))
    else:
        # --- Forward
        start = time.perf_counter()
        x = QP.forward(Q=Q, p=p, A=A, lb=lb, ub=ub)
        forward_time = time.perf_counter() - start
        print('forward time: {:f}'.format(forward_time))

    # --- backward
    if model_name == "Cvxpylayers":
        start = time.perf_counter()
        x.sum().backward()
        backward_time = time.perf_counter() - start
        print('backward time: {:f}'.format(backward_time))
    else:
        start = time.perf_counter()
        test = x.backward(dl_dz)
        backward_time = time.perf_counter() - start
        print('backward time: {:f}'.format(backward_time))

    # --- total time:
    total_time = forward_time + backward_time
    print('total time: {:f}'.format(total_time))


    finite=all(t is not None and torch.isfinite(t).all().item() for t in (x,Q.grad,leaf_p.grad))
    z=x.detach().reshape(n_batch,n_x)
    violation=max(0.,(lb.reshape_as(z)-z).max().item(),(z-ub.reshape_as(z)).max().item())
    return forward_time,backward_time,total_time,int(finite),violation

def run(n,exp,mode):
    dest=Path('results')/mode
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/'raw.csv'
    done=set()
    if path.exists():
        with path.open() as f:
            done={(int(r['n']),int(r['exp']),int(r['seed']),r['solver']) for r in csv.DictReader(f)}
    if all((n,exp,i,k) in done for i in range(10) for k in ['SCQPTH','LQP','QPTH']+['Cvxpylayers']*(n<=500)):return
    models=models_for(n,10.**-exp)
    with path.open('a',newline='') as f:
        w=csv.writer(f)
        if not f.tell():w.writerow('n exp seed solver forward backward total finite max_violation warnings'.split())
        for i in range(10):
            for name,model in models.items():
                if (n,exp,i,name) in done:continue
                print(mode,n,exp,i,name,flush=True)
                try:
                    with warnings.catch_warnings(record=True) as msgs:
                        warnings.simplefilter('once')
                        row=trial(name,model,n,i,mode)
                    notes=' | '.join(dict.fromkeys(' '.join(str(m.message).split())[:180] for m in msgs))
                    w.writerow([n,exp,i,name,*row,notes])
                    f.flush()
                except Exception:
                    traceback.print_exc()
                    if i==0:raise
            if n>=250:gc.collect()

if __name__=='__main__':
    print(sys.version,torch.__version__,torch.get_num_threads())
    for n in [10,25,50,100,250,500,740,1000]:
        for exp in (3,5):
            for mode in ('script','paper'):
                run(n,exp,mode)
                gc.collect()
    print('END')



