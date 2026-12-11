"""Assignment solvers for M. All take
    S    (n_tasks x n_emps) score, lower is better; np.inf = not eligible
    load (n_tasks x n_emps) capacity used if task j goes to employee i
    cap  (n_emps,)          capacity of each employee
and return assign: array of employee index per task, -1 if unassigned.

  random            random eligible employee with capacity left
  recommend_only    best-scoring employee per task, ignores capacity
                    (developer recommendation / bug triage style)
  greedy            the paper's procedure: tasks in decreasing criticality,
                    each to the best-scoring employee with capacity left
  hungarian         exact optimum when every employee takes at most k tasks
                    (each employee replicated k times; linear_sum_assignment)
  milp              exact optimum with capacity in any unit (hours or tasks)
                    + optional workload-balance term mu * max load
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import lil_matrix

BIG = 1e6


def random_assign(S, load, cap, rng, order=None):
    n, m = S.shape
    rem = cap.astype(float).copy()
    out = -np.ones(n, dtype=int)
    for j in (order if order is not None else range(n)):
        ok = [i for i in range(m) if np.isfinite(S[j, i]) and rem[i] >= load[j, i] - 1e-9]
        if ok:
            i = int(rng.choice(ok))
            out[j], rem[i] = i, rem[i] - load[j, i]
    return out


def recommend_only(S, load, cap):
    out = -np.ones(S.shape[0], dtype=int)
    for j in range(S.shape[0]):
        if np.isfinite(S[j]).any():
            out[j] = int(np.argmin(S[j]))
    return out


def greedy(S, load, cap, order):
    rem = cap.astype(float).copy()
    out = -np.ones(S.shape[0], dtype=int)
    for j in order:
        cand = [(S[j, i], i) for i in range(S.shape[1]) if np.isfinite(S[j, i]) and rem[i] >= load[j, i] - 1e-9]
        if cand:
            _, i = min(cand)
            out[j], rem[i] = i, rem[i] - load[j, i]
    return out


def hungarian(S, slots: int):
    n, m = S.shape
    C = np.repeat(np.where(np.isfinite(S), S, BIG), slots, axis=1)   # n x (m*slots)
    rows, cols = linear_sum_assignment(C)
    out = -np.ones(n, dtype=int)
    for r, c in zip(rows, cols):
        if C[r, c] < BIG:
            out[r] = c // slots
    return out


def milp_assign(S, load, cap, mu=0.0, time_limit=30):
    """min sum S x + M * unassigned + mu * L
       s.t. each task assigned once (or left unassigned at cost M),
            sum_j load_ji x_ji <= cap_i,  sum_j load_ji x_ji <= L."""
    n, m = S.shape
    nx = n * m
    nv = nx + n + 1                                     # x, u (unassigned), L
    c = np.zeros(nv)
    finite = np.isfinite(S)
    c[:nx] = np.where(finite, S, 0).ravel()
    pen = (np.nanmax(np.where(finite, S, np.nan)) if finite.any() else 1.0) * 10 + 10
    c[nx:nx + n] = pen
    c[-1] = mu
    ub = np.ones(nv)
    ub[:nx] = finite.ravel().astype(float)
    ub[-1] = np.inf
    A = lil_matrix((n + 2 * m, nv))
    lo, hi = np.zeros(n + 2 * m), np.zeros(n + 2 * m)
    for j in range(n):
        A[j, j * m:(j + 1) * m] = 1
        A[j, nx + j] = 1
        lo[j] = hi[j] = 1
    for i in range(m):
        for j in range(n):
            A[n + i, j * m + i] = load[j, i]
            A[n + m + i, j * m + i] = load[j, i]
        A[n + m + i, nv - 1] = -1
        lo[n + i], hi[n + i] = -np.inf, cap[i]
        lo[n + m + i], hi[n + m + i] = -np.inf, 0
    integ = np.ones(nv)
    integ[-1] = 0
    res = milp(c, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=integ,
               bounds=Bounds(np.zeros(nv), ub), options={"time_limit": time_limit, "disp": False})
    out = -np.ones(n, dtype=int)
    if res.x is not None:
        X = res.x[:nx].reshape(n, m)
        for j in range(n):
            if X[j].max() > 0.5:
                out[j] = int(X[j].argmax())
    return out, res.status


def capacity_from_tasks(n_tasks, n_emps, factor):
    return math.ceil(factor * n_tasks / max(1, n_emps))
