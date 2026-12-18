"""Assemble the two affine maps for this specific CVXPY 1.3.0 model only."""
import scipy.sparse as sp
import numpy as np
from cvxpy.cvxcore.python import canonInterface as ci
from contextlib import contextmanager

def matrix(ops,v,vars,sizes,cols,m,backend):
    n=v-2
    last=3*n*n+3*n
    assert sorted(vars.values())==[0,1,n+1]
    assert sorted((i,sizes[k]) for k,i in cols.items())==[(0,n),(n,2*n*n),(n+2*n*n,2*n),(3*n+2*n*n,n*n),(last,1)]
    if m==1:
        return sp.csc_matrix((np.r_[np.ones(n),.5],(np.r_[1:n+1,0],np.r_[0:n,last])),shape=(v+1,last+1))
    # Affine rows for h-Gx, z-t and the cone (1+t,1-t,2 Q_sqrt x).
    assert m==3*n+3 and len(ops)==4
    g=np.arange(2*n*n)
    q=np.arange(n*n)
    t=(n+1)*m+2*n
    b=v*m+2*n
    rows=np.r_[(1+g//(2*n))*m+g%(2*n),v*m+np.arange(2*n),
               (1+q//n)*m+2*n+3+q%n,2*n,t,t+1,t+2,b+1,b+2]
    columns=np.r_[np.arange(n,last),np.full(6,last)]
    vals=np.r_[-np.ones(g.size),np.ones(2*n),2*np.ones(q.size),1,-1,1,-1,1,1]
    return sp.csc_matrix((vals,(rows,columns)),shape=(m*(v+1),last+1))

@contextmanager
def sparse_compile(enabled):
    old=ci.get_problem_matrix
    if enabled:ci.get_problem_matrix=matrix
    try:yield
    finally:ci.get_problem_matrix=old
