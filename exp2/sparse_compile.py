"""CVXPY 1.3.0 on Windows: generalize exp1's affine map to 2m inequalities."""
from contextlib import contextmanager

import numpy as np
import scipy.sparse as sp
from cvxpy.cvxcore.python import canonInterface


@contextmanager
def sparse_compile(n, m, enabled):
    """Restrict the override to construction of this one unbatched DPP model."""
    if not enabled:
        yield
        return
    original = canonInterface.get_problem_matrix
    bounds = 2 * m
    g_end = n + bounds * n
    root_start = g_end + bounds
    last = root_start + n * n

    def matrix(ops, v, variables, sizes, cols, rows, backend):
        expected = [(0, n), (n, bounds*n), (g_end, bounds), (root_start, n*n), (last, 1)]
        if v != n + 2 or sorted(variables.values()) != [0, 1, n+1]:
            raise ValueError("Unexpected CVXPY variable ordering")
        if sorted((offset, sizes[k]) for k, offset in cols.items()) != expected:
            raise ValueError("Unexpected CVXPY parameter layout")
        if rows == 1:
            return sp.csc_matrix((np.r_[np.ones(n), .5],
                                  (np.r_[1:n+1, 0], np.r_[0:n, last])),
                                 shape=(v+1, last+1))
        if rows != bounds + n + 3 or len(ops) != 4:
            raise ValueError("Unexpected cone program")
        # h - Gx, z - t, and the cone (1+t, 1-t, 2 Q_sqrt x).
        g = np.arange(bounds * n)
        q = np.arange(n * n)
        t = (n+1) * rows + bounds
        b = v * rows + bounds
        indices = np.r_[(1+g//bounds)*rows + g%bounds, v*rows + np.arange(bounds),
                        (1+q//n)*rows + bounds+3 + q%n, bounds, t, t+1, t+2, b+1, b+2]
        columns = np.r_[np.arange(n, last), np.full(6, last)]
        data = np.r_[-np.ones(g.size), np.ones(bounds), 2*np.ones(q.size), 1, -1, 1, -1, 1, 1]
        return sp.csc_matrix((data, (indices, columns)), shape=(rows*(v+1), last+1))

    canonInterface.get_problem_matrix = matrix
    try:
        yield
    finally:
        canonInterface.get_problem_matrix = original
