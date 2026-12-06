#!/usr/bin/env python3
"""Multistart search for explicit s-stage, 4th-order Runge-Kutta methods with a large SSP coefficient.

Formulation (as in Ketcheson's RK-Opt, Butcher form): maximize r over (A, b, r) subject to
  - the 8 classical order conditions for order 4 (c = A 1),
  - K (I + r A)^{-1} >= 0 entrywise, with K = [A; b^T],
  - r K (I + r A)^{-1} 1 <= 1,
  - 0 <= A_ij <= 1 (strictly lower triangular), 0 <= b_i <= 1.
For every feasible (A, b, r) the SSP coefficient of (A, b) is >= r (Kraaijevanger's conditions).
Solver: SciPy SLSQP with analytic Jacobians, random initial guesses, one process per start batch.

This is a heuristic local search. It does not prove anything about the optimum.

A second formulation (--form canonical) uses the canonical Shu-Osher variables alpha = r K (I + rA)^{-1},
in which Kraaijevanger's conditions are linear (alpha >= 0, row sums <= 1).

Usage (Python 3 with NumPy and SciPy; tested with Python 3.12.3, NumPy 1.26.4, SciPy 1.11.4):
  python3 search_baseline.py --stages 17 --starts 400 --procs 8 --seed 1 --out runs_a.jsonl
  python3 search_baseline.py --stages 17 --form canonical --starts 400 --procs 8 --seed 2 --out runs_can.jsonl
  python3 search_baseline.py --stages 17 --refine runs_a.jsonl --top 10 --starts 8 --noise 0.02 --seed 3 --out runs_b.jsonl
  python3 search_baseline.py export <out.json> [seed=<n>] runs_a.jsonl [runs_b.jsonl ...]
      high-precision polish at the solver's r (order conditions + active SSP conditions, 70 digits)
  python3 search_baseline.py kkt <submission.json> <r>        first-order KKT check (float64)
  python3 search_baseline.py probe <submission.json> <r>      check.py's margin around r
Every finished start is appended to --out as one JSON line (r_opt, C_float, residuals, A, b).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time

import numpy as np
from scipy.optimize import minimize


class Problem:
    def __init__(self, s: int):
        self.s = s
        self.I, self.J = np.tril_indices(s, -1)
        self.m = len(self.I)
        self.n = self.m + s + 1
        # SSP constraint index lists: rows of A Y (strictly lower part) and the b-row
        mi = list(self.I) + [s] * s
        ni = list(self.J) + list(range(s))
        self.mc = np.array(mi)
        self.nc = np.array(ni)

    def unpack(self, x):
        s = self.s
        A = np.zeros((s, s))
        A[self.I, self.J] = x[: self.m]
        b = x[self.m: self.m + s]
        r = x[-1]
        return A, b, r

    def pack(self, A, b, r):
        return np.concatenate([A[self.I, self.J], b, [r]])

    # ---------- order conditions ----------
    def order(self, x):
        A, b, _ = self.unpack(x)
        c = A.sum(1)
        c2 = c * c
        Ac = A @ c
        return np.array([
            b.sum() - 1.0,
            b @ c - 1 / 2,
            b @ c2 - 1 / 3,
            b @ Ac - 1 / 6,
            b @ (c2 * c) - 1 / 4,
            b @ (c * Ac) - 1 / 8,
            b @ (A @ c2) - 1 / 12,
            b @ (A @ Ac) - 1 / 24,
        ])

    def order_jac(self, x):
        A, b, _ = self.unpack(x)
        s = self.s
        one = np.ones(s)
        c = A.sum(1)
        c2 = c * c
        c3 = c2 * c
        Ac = A @ c
        Ac2 = A @ c2
        A2c = A @ Ac
        Atb = A.T @ b
        AtAtb = A.T @ Atb
        Atbc = A.T @ (b * c)
        dA = [
            np.zeros((s, s)),
            np.outer(b, one),
            np.outer(2 * b * c, one),
            np.outer(b, c) + np.outer(Atb, one),
            np.outer(3 * b * c2, one),
            np.outer(b * Ac, one) + np.outer(b * c, c) + np.outer(Atbc, one),
            np.outer(b, c2) + np.outer(2 * c * Atb, one),
            np.outer(b, Ac) + np.outer(Atb, c) + np.outer(AtAtb, one),
        ]
        db = [one, c, c2, Ac, c3, c * Ac, Ac2, A2c]
        Jm = np.zeros((8, self.n))
        for k in range(8):
            Jm[k, : self.m] = dA[k][self.I, self.J]
            Jm[k, self.m: self.m + s] = db[k]
        return Jm

    # ---------- absolute monotonicity ----------
    def _pyk(self, x):
        A, b, r = self.unpack(x)
        s = self.s
        Y = np.linalg.inv(np.eye(s) + r * A)
        K = np.vstack([A, b[None, :]])
        P = K @ Y
        return A, b, r, Y, K, P

    def ssp(self, x):
        A, b, r, Y, K, P = self._pyk(x)
        q = 1.0 - r * P.sum(1)
        return np.concatenate([P[self.mc, self.nc], q])

    def ssp_jac(self, x):
        A, b, r, Y, K, P = self._pyk(x)
        s = self.s
        T = -r * P.copy()                       # (s+1) x s :  delta_{mi} - r P[m, i]
        T[np.arange(s), np.arange(s)] += 1.0
        dPdr = -P @ A @ Y
        Ysum = Y.sum(1)
        nP = len(self.mc)
        Jm = np.zeros((nP + s + 1, self.n))
        # P entries
        Jm[:nP, : self.m] = T[np.ix_(self.mc, self.I)] * Y[np.ix_(self.J, self.nc)].T
        Jm[:nP, self.m: self.m + s] = (self.mc[:, None] == s) * Y[:, self.nc].T
        Jm[:nP, -1] = dPdr[self.mc, self.nc]
        # q = 1 - r * rowsum(P)
        Jm[nP:, : self.m] = -r * T[:, self.I] * Ysum[self.J][None, :]
        Jm[nP:, self.m: self.m + s] = -r * (np.arange(s + 1)[:, None] == s) * Ysum[None, :]
        Jm[nP:, -1] = -P.sum(1) - r * dPdr.sum(1)
        return Jm


class CanonicalProblem:
    """Same problem in canonical Shu-Osher variables at parameter r:
        alpha_0 = r A (I + rA)^{-1}  (s x s, strictly lower),   alpha_s = r b^T (I + rA)^{-1},
    so that A = (W - I)/r and b^T = alpha_s W / r with W = (I - alpha_0)^{-1}.
    Kraaijevanger's conditions at r are exactly: alpha >= 0 and every row sum of [alpha_0; alpha_s] <= 1,
    i.e. LINEAR constraints. Variables x = (alpha_0 strictly lower, alpha_s, r); only the 8 order
    conditions are nonlinear."""

    def __init__(self, s: int):
        self.s = s
        self.base = Problem(s)
        self.I, self.J = self.base.I, self.base.J
        self.m = self.base.m
        self.n = self.m + s + 1
        # row-sum matrix for the linear constraints 1 - rowsum >= 0 (rows 1..s-1 of alpha_0, and alpha_s)
        R = np.zeros((s + 1, self.n))
        for k, (i, j) in enumerate(zip(self.I, self.J)):
            R[i, k] = 1.0
        R[s, self.m: self.m + s] = 1.0
        self.R = R[1:]          # row 0 of alpha_0 is empty

    def to_butcher(self, x):
        s = self.s
        a0 = np.zeros((s, s))
        a0[self.I, self.J] = x[: self.m]
        a_s = x[self.m: self.m + s]
        r = x[-1]
        W = np.linalg.inv(np.eye(s) - a0)
        A = (W - np.eye(s)) / r
        b = (a_s @ W) / r
        return A, b, r, W, a_s

    def order(self, x):
        A, b, r, _, _ = self.to_butcher(x)
        return self.base.order(self.base.pack(A, b, r))

    def order_jac(self, x):
        s = self.s
        A, b, r, W, a_s = self.to_butcher(x)
        Jb = self.base.order_jac(self.base.pack(A, b, r))      # w.r.t. (A strict lower, b)
        out = np.zeros((8, self.n))
        aW = a_s @ W
        for k in range(8):
            GA = np.zeros((s, s))
            GA[self.I, self.J] = Jb[k, : self.m]
            Gb = Jb[k, self.m: self.m + s]
            WGb = W @ Gb
            D0 = (W.T @ GA @ W.T + np.outer(aW, WGb)) / r
            out[k, : self.m] = D0[self.I, self.J]
            out[k, self.m: self.m + s] = WGb / r
            out[k, -1] = -(np.sum(GA * A) + Gb @ b) / r
        return out

    def lin(self, x):
        return 1.0 - self.R @ x

    def lin_jac(self, x):
        return -self.R


def random_start_canonical(cp: CanonicalProblem, rng):
    s = cp.s
    x = np.zeros(cp.n)
    dens = rng.choice([0.15, 0.3, 0.6])
    for i in range(1, s + 1):
        cols = np.arange(i) if i < s else np.arange(s)
        w = rng.random(len(cols)) * (rng.random(len(cols)) < dens)
        w[-1] += 1.0                         # favour the Euler-chain entry alpha_{i,i-1}
        w = w / w.sum() * rng.uniform(0.85, 1.0)
        if i < s:
            idx = [np.where((cp.I == i) & (cp.J == j))[0][0] for j in cols]
            x[idx] = w
        else:
            x[cp.m: cp.m + s] = w
    x[-1] = rng.uniform(0.5, 0.9) * max(s - 5, 2)
    return x


def solve_one_canonical(cp: CanonicalProblem, x0, maxiter=4000):
    s = cp.s
    bounds = [(0.0, 1.0)] * (cp.m + s) + [(1e-3, float(s))]
    cons = [{"type": "eq", "fun": cp.order, "jac": cp.order_jac},
            {"type": "ineq", "fun": cp.lin, "jac": cp.lin_jac}]
    e = np.zeros(cp.n)
    e[-1] = -1.0
    return minimize(lambda x: -x[-1], x0, jac=lambda x: e, bounds=bounds, constraints=cons,
                    method="SLSQP", options={"maxiter": maxiter, "ftol": 1e-15})


def ssp_margin(A, b, r):
    """min over all Kraaijevanger conditions at r (float); >= 0 means r is admissible."""
    s = len(b)
    Y = np.linalg.inv(np.eye(s) + r * A)
    v1 = Y.sum(1)
    AY = A @ Y
    bY = b @ Y
    vals = [v1.min(), AY[np.tril_indices(s, -1)].min() if s > 1 else 1.0, bY.min(), 1.0 - r * bY.sum()]
    return float(min(vals))


def ssp_coefficient(A, b, hi=None, tol=1e-13):
    s = len(b)
    hi = float(s) if hi is None else hi
    lo = 0.0
    if ssp_margin(A, b, 0.0) < -tol:
        return 0.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if ssp_margin(A, b, mid) >= -tol:
            lo = mid
        else:
            hi = mid
    return lo


def random_start(prob: Problem, rng):
    s = prob.s
    kind = rng.integers(3)
    if kind == 0:      # dense random
        A = np.tril(rng.random((s, s)), -1) / s
        b = rng.random(s)
    elif kind == 1:    # mostly sub-diagonal (chain of Euler steps) plus noise
        A = np.zeros((s, s))
        h = 1.0 / (0.7 * s)
        for i in range(1, s):
            A[i, : i] = h + 0.02 * h * rng.random(i)
            A[i, : i] *= (rng.random(i) < 0.5) | (np.arange(i) == i - 1)
        b = rng.random(s) * (rng.random(s) < 0.5)
        b[-1] += 1.0
    else:              # sparse random
        A = np.tril(rng.random((s, s)), -1) * (np.tril(rng.random((s, s)), -1) < 0.3) / 3
        b = rng.random(s) * (rng.random(s) < 0.6)
        b[-1] += 0.2
    b = b / b.sum()
    r = 0.5 * s * rng.random()
    return prob.pack(A, b, r), int(kind)


def solve_one(prob: Problem, x0, maxiter=4000):
    s = prob.s
    bounds = [(0.0, 1.0)] * (prob.m + s) + [(0.0, float(s))]
    cons = [
        {"type": "eq", "fun": prob.order, "jac": prob.order_jac},
        {"type": "ineq", "fun": prob.ssp, "jac": prob.ssp_jac},
    ]
    res = minimize(lambda x: -x[-1], x0, jac=lambda x: np.eye(1, prob.n, prob.n - 1)[0] * -1.0,
                   bounds=bounds, constraints=cons, method="SLSQP",
                   options={"maxiter": maxiter, "ftol": 1e-15})
    return res


def worker_canonical(s, seed):
    cp = CanonicalProblem(s)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    x0 = random_start_canonical(cp, rng)
    try:
        res = solve_one_canonical(cp, x0)
        A, b, r, _, _ = cp.to_butcher(res.x)
        A = np.where(np.tril(np.ones((s, s)), -1) > 0, np.clip(A, 0, None), 0.0)
        b = np.clip(b, 0, None)
        ores = float(np.abs(cp.order(res.x)).max())
        C = ssp_coefficient(A, b) if ores < 1e-9 else 0.0
        return {"s": s, "seed": seed, "kind": "canonical", "status": int(res.status),
                "message": str(res.message), "r_opt": float(r), "C_float": C, "order_res": ores,
                "nit": int(res.nit), "secs": round(time.time() - t0, 2),
                "A": A.tolist(), "b": b.tolist(), "alpha": res.x[:-1].tolist()}
    except Exception as exc:  # noqa: BLE001
        return {"s": s, "seed": seed, "kind": "canonical", "error": repr(exc), "C_float": 0.0}


def worker(args):
    s, seed, init = args[:3]
    if len(args) > 3 and args[3] == "canonical":
        return worker_canonical(s, seed)
    prob = Problem(s)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    if init is None:
        x0, kind = random_start(prob, rng)
    else:
        A0 = np.array(init["A"], dtype=float)
        b0 = np.array(init["b"], dtype=float)
        noise = init.get("noise", 1e-3)
        A0 = np.clip(np.tril(A0 + noise * rng.standard_normal((s, s)), -1), 0, 1)
        b0 = np.clip(b0 + noise * rng.standard_normal(s), 0, 1)
        x0 = prob.pack(A0, b0, init.get("r", 0.0) * 0.98)
        kind = -1
    try:
        res = solve_one(prob, x0)
        x = res.x
        A, b, r = prob.unpack(x)
        ores = float(np.abs(prob.order(x)).max())
        smin = float(prob.ssp(x).min())
        C = ssp_coefficient(A, b) if ores < 1e-9 else 0.0
        out = {"s": s, "seed": seed, "kind": kind, "status": int(res.status), "message": str(res.message),
               "r_opt": float(r), "C_float": C, "order_res": ores, "ssp_min": smin,
               "nit": int(res.nit), "secs": round(time.time() - t0, 2),
               "A": A.tolist(), "b": b.tolist()}
    except Exception as exc:  # noqa: BLE001
        out = {"s": s, "seed": seed, "kind": kind, "error": repr(exc), "C_float": 0.0}
    return out


# ---------- export: project onto the order conditions in 50-digit decimal arithmetic ----------

def _dec_order(A, b, s):
    from decimal import Decimal as D
    c = [sum(A[i][:i], D(0)) for i in range(s)]
    c2 = [x * x for x in c]
    c3 = [x * y for x, y in zip(c2, c)]
    Ac = [sum((A[i][j] * c[j] for j in range(i)), D(0)) for i in range(s)]
    Ac2 = [sum((A[i][j] * c2[j] for j in range(i)), D(0)) for i in range(s)]
    A2c = [sum((A[i][j] * Ac[j] for j in range(i)), D(0)) for i in range(s)]
    g = [sum(b, D(0)) - 1,
         sum(bi * ci for bi, ci in zip(b, c)) - D(1) / 2,
         sum(bi * ci for bi, ci in zip(b, c2)) - D(1) / 3,
         sum(bi * ci for bi, ci in zip(b, Ac)) - D(1) / 6,
         sum(bi * ci for bi, ci in zip(b, c3)) - D(1) / 4,
         sum(bi * ci * ai for bi, ci, ai in zip(b, c, Ac)) - D(1) / 8,
         sum(bi * ci for bi, ci in zip(b, Ac2)) - D(1) / 12,
         sum(bi * ci for bi, ci in zip(b, A2c)) - D(1) / 24]
    return g, c, c2, c3, Ac, Ac2, A2c


def polish_order(A_f, b_f, digits=50, iters=8, zero_tol=1e-13):
    """Least-norm Newton projection of (A, b) onto the 8 order conditions in Decimal arithmetic.
    Entries below zero_tol stay exactly 0 (sparsity pattern kept). Returns string matrices.
    Not used by the export: superseded by polish_active, kept to reproduce the precision trap
    described in log.md (~20:10), where this projection lowered C for s = 10 from 6 to 5.900558."""
    import decimal
    from decimal import Decimal as D
    s = len(b_f)
    with decimal.localcontext() as ctx:
        ctx.prec = digits
        A = [[D(repr(float(A_f[i][j]))) if (j < i and A_f[i][j] > zero_tol) else D(0) for j in range(s)]
             for i in range(s)]
        b = [D(repr(float(x))) if x > zero_tol else D(0) for x in b_f]
        varsA = [(i, j) for i in range(s) for j in range(i) if A[i][j] != 0]
        varsb = [i for i in range(s) if b[i] != 0]
        for _ in range(iters):
            g, c, c2, c3, Ac, Ac2, A2c = _dec_order(A, b, s)
            Atb = [sum((A[k][i] * b[k] for k in range(s)), D(0)) for i in range(s)]
            AtAtb = [sum((A[k][i] * Atb[k] for k in range(s)), D(0)) for i in range(s)]
            Atbc = [sum((A[k][i] * b[k] * c[k] for k in range(s)), D(0)) for i in range(s)]
            rows = []
            for k in range(8):
                row = []
                for (i, j) in varsA:
                    v = [D(0), b[i], 2 * b[i] * c[i], b[i] * c[j] + Atb[i], 3 * b[i] * c2[i],
                         b[i] * Ac[i] + b[i] * c[i] * c[j] + Atbc[i], b[i] * c2[j] + 2 * c[i] * Atb[i],
                         b[i] * Ac[j] + Atb[i] * c[j] + AtAtb[i]][k]
                    row.append(v)
                for i in varsb:
                    row.append([D(1), c[i], c2[i], Ac[i], c3[i], c[i] * Ac[i], Ac2[i], A2c[i]][k])
                rows.append(row)
            # solve (J J^T) y = g, step = J^T y
            n = 8
            G = [[sum((x * y for x, y in zip(rows[p], rows[q])), D(0)) for q in range(n)] + [g[p]] for p in range(n)]
            for col in range(n):
                piv = max(range(col, n), key=lambda t: abs(G[t][col]))
                G[col], G[piv] = G[piv], G[col]
                pv = G[col][col]
                G[col] = [v / pv for v in G[col]]
                for t in range(n):
                    if t != col and G[t][col] != 0:
                        f = G[t][col]
                        G[t] = [a - f * bb for a, bb in zip(G[t], G[col])]
            y = [G[p][n] for p in range(n)]
            step = [sum((rows[p][k] * y[p] for p in range(n)), D(0)) for k in range(len(varsA) + len(varsb))]
            for k, (i, j) in enumerate(varsA):
                A[i][j] -= step[k]
            for k, i in enumerate(varsb):
                b[i] -= step[len(varsA) + k]
        g = _dec_order(A, b, s)[0]
        res = max(abs(x) for x in g)
        neg = min([A[i][j] for (i, j) in varsA] + [b[i] for i in varsb])
        return ([[str(+x) for x in row] for row in A], [str(+x) for x in b], float(res), float(neg))


def _dec_ssp_entries(A, b, r, s, mc, nc):
    """P = K (I + r A)^{-1} at the listed entries and q = 1 - r P 1, in Decimal (forward substitution)."""
    from decimal import Decimal as D
    Y = [[D(0)] * s for _ in range(s)]
    for col in range(s):
        Y[col][col] = D(1)
        for i in range(col + 1, s):
            acc = D(0)
            for j in range(col, i):
                if A[i][j] != 0 and Y[j][col] != 0:
                    acc += A[i][j] * Y[j][col]
            Y[i][col] = -r * acc
    K = [row[:] for row in A] + [b[:]]
    P = [[sum((K[m][k] * Y[k][n] for k in range(s)), D(0)) for n in range(s)] for m in range(s + 1)]
    q = [1 - r * sum(P[m], D(0)) for m in range(s + 1)]
    return [P[m][n] for m, n in zip(mc, nc)], q


def polish_active(A_f, b_f, r_f, act_tol=1e-8, zero_tol=1e-12, prec=70, iters=14, verbose=True):
    """High-precision Newton (least-norm) on: order conditions + the SSP constraints active at r_f.
    Unknowns: the nonzero entries of A and b, and r. Zero entries stay exactly 0. The Jacobian is the
    float64 one of Problem; residuals are evaluated in Decimal with `prec` digits, so every step gains
    about 10-15 digits. Returns Decimal A, b, r and a report."""
    import decimal
    from decimal import Decimal as D
    s = len(b_f)
    prob = Problem(s)
    A_f = np.array(A_f, dtype=float)
    b_f = np.array(b_f, dtype=float)
    freeA = [(i, j) for i, j in zip(prob.I, prob.J) if A_f[i, j] > zero_tol]
    freeb = [i for i in range(s) if b_f[i] > zero_tol]
    colsA = [k for k, (i, j) in enumerate(zip(prob.I, prob.J)) if A_f[i, j] > zero_tol]
    cols = colsA + [prob.m + i for i in freeb] + [prob.n - 1]
    A0 = np.where(A_f > zero_tol, A_f, 0.0)
    b0 = np.where(b_f > zero_tol, b_f, 0.0)
    x = prob.pack(A0, b0, r_f)
    sv = prob.ssp(x)
    Js = prob.ssp_jac(x)
    nP = len(prob.mc)
    act = [k for k in range(len(sv)) if abs(sv[k]) < act_tol and np.abs(Js[k, cols]).max() > 1e-12]
    actP = [k for k in act if k < nP]
    actq = [k - nP for k in act if k >= nP]
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        A = [[D(repr(float(A0[i, j]))) if (i, j) in set(freeA) else D(0) for j in range(s)] for i in range(s)]
        b = [D(repr(float(v))) if i in freeb else D(0) for i, v in enumerate(b0)]
        r = D(repr(float(r_f)))
        mc = [int(prob.mc[k]) for k in actP]
        nc = [int(prob.nc[k]) for k in actP]
        hist = []
        for it in range(iters):
            g = _dec_order(A, b, s)[0]
            pv, q = _dec_ssp_entries(A, b, r, s, mc, nc)
            F = g + pv + [q[k] for k in actq]
            res = max(abs(v) for v in F)
            hist.append(float(res))
            if res < D(10) ** (-(prec - 12)):
                break
            xf = prob.pack(np.array([[float(v) for v in row] for row in A]), np.array([float(v) for v in b]), float(r))
            J = np.vstack([prob.order_jac(xf), prob.ssp_jac(xf)[act]])[:, cols]
            delta = np.linalg.lstsq(J, np.array([float(v) for v in F]), rcond=None)[0]
            for k, (i, j) in enumerate(freeA):
                A[i][j] -= D(repr(float(delta[k])))
            for k, i in enumerate(freeb):
                b[i] -= D(repr(float(delta[len(freeA) + k])))
            r -= D(repr(float(delta[-1])))
        # full constraint check at the polished r (all entries, not only the active ones)
        pall, qall = _dec_ssp_entries(A, b, r, s, [int(v) for v in prob.mc], [int(v) for v in prob.nc])
        report = {"n_free": len(cols), "n_eq": 8 + len(act), "n_active_P": len(actP), "n_active_q": len(actq),
                  "residual_history": hist, "r_polished": str(r), "min_entry_at_r": float(min(pall + qall)),
                  "min_nonzero_coeff": float(min([A[i][j] for (i, j) in freeA] + [b[i] for i in freeb]))}
        if verbose:
            print(json.dumps(report))
        return A, b, r, report


def export_best(jsonl_paths, out_path, digits_out=60):
    """Pick the line with the largest C_float, polish it in high precision, write a submission JSON."""
    import decimal
    best = None
    seed_pick = None
    if jsonl_paths and jsonl_paths[0].startswith("seed="):
        seed_pick = int(jsonl_paths[0][5:])
        jsonl_paths = jsonl_paths[1:]
    for p in jsonl_paths:
        for line in open(p):
            d = json.loads(line)
            if d.get("order_res", 1.0) > 1e-9:
                continue
            if seed_pick is not None:
                if d.get("seed") == seed_pick:
                    best = d
                continue
            if d.get("ssp_min", 0.0) < -1e-9:       # r_opt of a clearly infeasible end point: ignore it
                d["r_opt"] = d.get("C_float", 0.0)
            key = max(d.get("r_opt", 0.0), d.get("C_float", 0.0))
            if best is None or key > max(best.get("r_opt", 0.0), best.get("C_float", 0.0)):
                best = d
    # SLSQP stops with constraint violations ~1e-13 at its r_opt; several SSP conditions are active there,
    # and the bisection value C_float of the raw float tableau can lie far below r_opt. Polish at r_opt.
    r0 = max(best.get("r_opt", 0.0), best["C_float"])
    A, b, r, rep = polish_active(best["A"], best["b"], r0)
    with decimal.localcontext() as ctx:
        ctx.prec = digits_out
        A_out = [[str(+x) if x != 0 else "0" for x in row] for row in A]
        b_out = [str(+x) if x != 0 else "0" for x in b]
    json.dump({"A": A_out, "b": b_out}, open(out_path, "w"), indent=1)
    print(json.dumps({"source_seed": best.get("seed"), "C_float_before": best["C_float"],
                      "r_polished": rep["r_polished"][:30], "out": out_path}))


def _load_submission(path):
    from decimal import Decimal
    sub = json.load(open(path))
    A = np.array([[float(Decimal(str(x))) for x in row] for row in sub["A"]])
    b = np.array([float(Decimal(str(x))) for x in sub["b"]])
    return A, b


def kkt_report(path, r):
    """First-order KKT check of a tableau at r (float64 Jacobians): grad r = J_eq^T lam - J_act^T mu."""
    A, b = _load_submission(path)
    s = len(b)
    p = Problem(s)
    x = p.pack(A, b, r)
    free = [k for k in range(p.n - 1) if x[k] > 1e-12] + [p.n - 1]
    sv = p.ssp(x)
    act = [k for k in range(len(sv)) if abs(sv[k]) < 1e-8]
    M = np.vstack([p.order_jac(x)[:, free], -p.ssp_jac(x)[act][:, free]]).T
    grad = np.zeros(len(free))
    grad[-1] = 1.0
    coef, _, rank, _ = np.linalg.lstsq(M, grad, rcond=None)
    lam, mu = coef[:8], coef[8:]
    out = {"n_free": len(free), "n_active_ssp": len(act), "rank": int(rank),
           "kkt_residual": float(np.abs(M @ coef - grad).max()),
           "mu_min": float(mu.min()) if len(mu) else None, "lambda_l1": float(np.abs(lam).sum()),
           "first_order_change_of_C_from_order_tol_1e-12": float(np.abs(lam).sum() * 1e-12)}
    print(json.dumps(out, indent=1))


def margin_probe(path, r_ref):
    """check.py's 50-digit minimum SSP margin at r_ref + d for a range of d."""
    import decimal
    from decimal import Decimal
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import check  # noqa: E402
    with decimal.localcontext() as ctx:
        ctx.prec = check.PREC
        A, b = check._parse_tableau(json.loads(Path(path).read_text()))
        r0 = Decimal(r_ref)
        for d in ["-1e-3", "-1e-6", "-1e-9", "0", "1e-15", "1e-12", "1e-9", "1e-6", "1e-3"]:
            print(f"r = r_ref {d:>6}:  min margin {float(check._ssp_min_margin(A, b, r0 + Decimal(d))): .3e}")


def main(argv=None):
    cmd = sys.argv[1] if (argv is None and len(sys.argv) > 1) else None
    if cmd == "export":
        # python3 search_baseline.py export <out.json> [seed=<n>] <runs1.jsonl> [<runs2.jsonl> ...]
        export_best(sys.argv[3:], sys.argv[2])
        return
    if cmd == "kkt":
        # python3 search_baseline.py kkt <submission.json> <r>
        kkt_report(sys.argv[2], float(sys.argv[3]))
        return
    if cmd == "probe":
        # python3 search_baseline.py probe <submission.json> <r_ref>   (standard library + check.py)
        margin_probe(sys.argv[2], sys.argv[3])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", type=int, default=17)
    ap.add_argument("--starts", type=int, default=16)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--refine", default=None, help="JSON file with A, b (and r) to restart from")
    ap.add_argument("--noise", type=float, default=1e-3)
    ap.add_argument("--top", type=int, default=10, help="with --refine runs.jsonl: number of start points")
    ap.add_argument("--form", choices=["butcher", "canonical"], default="butcher",
                    help="variables of the random starts: Butcher (A, b, r) or canonical Shu-Osher (alpha, r)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.refine and a.refine.endswith(".jsonl"):
        # basin hopping: restart from the --top best distinct results, --starts restarts each
        rows = [json.loads(l) for l in open(a.refine)]
        rows = [r for r in rows if r.get("C_float", 0) > 0 and r.get("s") == a.stages]
        rows.sort(key=lambda r: -r["C_float"])
        tops, seen = [], set()
        for r in rows:
            key = round(r["C_float"], 6)
            if key not in seen:
                seen.add(key)
                tops.append({"A": r["A"], "b": r["b"], "r": r["C_float"], "noise": a.noise})
            if len(tops) >= a.top:
                break
        jobs = [(a.stages, a.seed * 100000 + 1000 * t + k, tops[t]) for t in range(len(tops))
                for k in range(a.starts)]
        a.starts = len(jobs)
    else:
        init = None
        if a.refine:
            init = json.load(open(a.refine))
            init["noise"] = a.noise
        jobs = [(a.stages, a.seed * 100000 + k, init, a.form) for k in range(a.starts)]
    best = 0.0
    t0 = time.time()
    with mp.Pool(a.procs) as pool, open(a.out, "a") as fh:
        for k, out in enumerate(pool.imap_unordered(worker, jobs), 1):
            fh.write(json.dumps(out) + "\n")
            fh.flush()
            if out.get("C_float", 0) > best:
                best = out["C_float"]
            print(f"[{k}/{a.starts}] seed {out['seed']} kind {out.get('kind')} C {out.get('C_float', 0):.10f} "
                  f"ord {out.get('order_res', float('nan')):.1e} best {best:.10f} ({time.time() - t0:.0f}s)",
                  flush=True)


if __name__ == "__main__":
    main()
