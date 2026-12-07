#!/usr/bin/env python3
"""
Exact rational lower-bound certificate for SSPRK(17,4).

Proves with zero tolerance in exact Python ``fractions.Fraction`` arithmetic that

    C*_{17,4} >= 11256873 / 1000000 = 11.256873.

Method
------
1. Parse the 17x17 strictly lower triangular matrix A >= 0 and original weight vector
   b_orig >= 0 from ``submission/example_submission.json`` exactly as rational numbers
   (``fractions.Fraction``; zero floating-point arithmetic anywhere in the script).
2. Construct the exact 8x17 classical fourth-order Butcher linear system

       M(A_rat) b = (1, 1/2, 1/3, 1/6, 1/4, 1/8, 1/12, 1/24)^T,

   matching the 8 rooted-tree order conditions in ``check.py``:
       sum b_i = 1,          sum b_i c_i = 1/2,
       sum b_i c_i^2 = 1/3,  sum b_i (Ac)_i = 1/6,
       sum b_i c_i^3 = 1/4,  sum b_i c_i (Ac)_i = 1/8,
       sum b_i (Ac^2)_i = 1/12,  sum b_i (A^2 c)_i = 1/24,
   where c = A e.
3. Fix b_j = b_orig[j] for j not in I = {2, 4, 6, 8, 10, 12, 14, 16} (the 8 nonzero
   even stage indices) and solve the nonsingular 8x8 exact linear system

       M_I(A_rat) b_I = rhs - M_{I^c}(A_rat) b_{I^c}

   by exact rational Gauss-Jordan elimination to obtain b_rat.
4. Certify in exact ``fractions.Fraction`` arithmetic (zero tolerance):
   - A_rat is strictly lower triangular and entrywise >= 0; b_rat is entrywise > 0;
   - All 8 fourth-order Butcher residuals are literally ``Fraction(0)``;
   - At r = 11256873/1000000, with X = (I + r A_rat)^{-1} computed by exact forward
     substitution, all 171 Kraaijevanger / Ferracina-Spijker SSP inequalities hold
     exactly (>= 0; in fact strictly > 0):
       (1) p = (I + rA)^{-1} e >= 0                                (17 entries),
       (2) A (I + rA)^{-1} >= 0  (equiv. R = r (I + rA)^{-1} A)   (136 entries),
       (3) b^T (I + rA)^{-1} >= 0 (equiv. v = r b^T (I + rA)^{-1}) (17 entries),
       (4) alpha = 1 - r b^T (I + rA)^{-1} e >= 0                  (1 scalar);
   - At r = 11256874/1000000, the inequalities are strictly violated (< 0), pinning
     C(A_rat, b_rat) to [11256873/1000000, 11256874/1000000).

Separation from check.py
------------------------
``submission/example_submission.json`` (verified by ``check.py`` under ``TOL_ORDER = 1e-12``,
``TOL_SSP = 1e-30``) is the numerical benchmark tableau. This script produces and certifies
a nearby exact rational tableau (A_rat, b_rat) with ``||b_rat - b_orig||_inf ~ 4.06e-58``
and zero order residuals, providing a rigorous exact-arithmetic lower-bound proof.

Usage:
    python3 -I certify_lower_bound.py
    python3 -I certify_lower_bound.py --json
    python3 -I certify_lower_bound.py --submission submission/example_submission.json
"""

from __future__ import annotations

import argparse
import decimal
import json
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

STAGES = 17
ORDER = 4
R_CERT = Fraction(11256873, 1000000)
R_NEXT = Fraction(11256874, 1000000)

# Deterministic 8-element index subset (all nonzero even stage indices).
# Fixing stages 0 and 1 keeps the tiny leading entries of b^T (I + rA)^{-1} strictly positive.
SOLVE_INDICES: tuple[int, ...] = (2, 4, 6, 8, 10, 12, 14, 16)

BUTCHER_NAMES: tuple[str, ...] = (
    "o1_b1",
    "o2_bc",
    "o3_bc2",
    "o3_bAc",
    "o4_bc3",
    "o4_bcAc",
    "o4_bAc2",
    "o4_bA2c",
)

BUTCHER_RHS: tuple[Fraction, ...] = (
    Fraction(1),
    Fraction(1, 2),
    Fraction(1, 3),
    Fraction(1, 6),
    Fraction(1, 4),
    Fraction(1, 8),
    Fraction(1, 12),
    Fraction(1, 24),
)

DEFAULT_SUBMISSION = Path(__file__).resolve().parent / "submission" / "example_submission.json"


def _to_fraction(val: Any, name: str) -> Fraction:
    """Convert a JSON value (Fraction, int, or decimal/rational string) to an exact Fraction."""
    if isinstance(val, bool):
        raise ValueError(f"{name}: boolean not allowed")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError(f"{name}: empty string")
        return Fraction(s)
    raise ValueError(f"{name}: unsupported type {type(val).__name__} (exact rational input required)")


def load_exact_tableau(path: Path) -> tuple[list[list[Fraction]], list[Fraction]]:
    """Parse a 17-stage explicit RK tableau strictly into exact Fractions."""
    text = path.read_text(encoding="utf-8")
    data = json.loads(text, parse_float=Fraction, parse_int=Fraction)
    if not isinstance(data, dict):
        raise ValueError("Submission JSON must be an object")
    if "A" not in data or "b" not in data:
        raise ValueError("Submission JSON must contain keys 'A' and 'b'")

    A_raw = data["A"]
    b_raw = data["b"]
    if not isinstance(A_raw, list) or len(A_raw) != STAGES:
        raise ValueError(f"A must be a {STAGES}x{STAGES} nested list")
    if not isinstance(b_raw, list) or len(b_raw) != STAGES:
        raise ValueError(f"b must be a list of length {STAGES}")

    zero = Fraction(0)
    A: list[list[Fraction]] = []
    for i, row in enumerate(A_raw):
        if not isinstance(row, list) or len(row) != STAGES:
            raise ValueError(f"A[{i}] must have length {STAGES}")
        parsed_row: list[Fraction] = []
        for j, val in enumerate(row):
            q = _to_fraction(val, f"A[{i}][{j}]")
            if j >= i and q != zero:
                raise ValueError(f"A must be strictly lower triangular: A[{i}][{j}] = {q} != 0")
            if q < zero:
                raise ValueError(f"A must be entrywise non-negative: A[{i}][{j}] = {q}")
            parsed_row.append(q)
        A.append(parsed_row)

    b: list[Fraction] = []
    for i, val in enumerate(b_raw):
        q = _to_fraction(val, f"b[{i}]")
        if q < zero:
            raise ValueError(f"b must be entrywise non-negative: b[{i}] = {q}")
        b.append(q)

    return A, b


def butcher_system_matrix(A: list[list[Fraction]]) -> list[list[Fraction]]:
    """Build the exact 8x17 Butcher fourth-order linear constraint matrix M(A)."""
    s = len(A)
    zero = Fraction(0)
    one = Fraction(1)
    c = [sum((A[i][j] for j in range(i)), zero) for i in range(s)]
    c2 = [x * x for x in c]
    c3 = [x * y for x, y in zip(c2, c)]
    Ac = [sum((A[i][j] * c[j] for j in range(i)), zero) for i in range(s)]
    cAc = [c[i] * Ac[i] for i in range(s)]
    Ac2 = [sum((A[i][j] * c2[j] for j in range(i)), zero) for i in range(s)]
    A2c = [sum((A[i][j] * Ac[j] for j in range(i)), zero) for i in range(s)]
    return [
        [one] * s,
        c,
        c2,
        Ac,
        c3,
        cAc,
        Ac2,
        A2c,
    ]


def butcher_residuals(A: list[list[Fraction]], b: list[Fraction]) -> dict[str, Fraction]:
    """Evaluate all 8 classical fourth-order Butcher residuals in exact Fraction arithmetic."""
    M = butcher_system_matrix(A)
    zero = Fraction(0)
    s = len(b)
    return {
        name: sum((M[row_idx][j] * b[j] for j in range(s)), zero) - rhs_val
        for row_idx, (name, rhs_val) in enumerate(zip(BUTCHER_NAMES, BUTCHER_RHS))
    }


def solve_linear_exact(mat: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    """Solve mat * x = rhs exactly in Fraction arithmetic via Gauss-Jordan elimination."""
    n = len(rhs)
    if len(mat) != n or any(len(row) != n for row in mat):
        raise ValueError(f"Expected {n}x{n} square matrix")
    zero = Fraction(0)
    aug = [mat[i][:] + [rhs[i]] for i in range(n)]

    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if aug[piv][col] == zero:
            raise ValueError(f"Singular linear system at pivot column {col}")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]

        pivot_val = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= pivot_val

        for r in range(n):
            if r != col and aug[r][col] != zero:
                factor = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]

    return [aug[i][n] for i in range(n)]


def project_weights_exact(
    A: list[list[Fraction]],
    b_orig: list[Fraction],
    indices: tuple[int, ...] = SOLVE_INDICES,
) -> list[Fraction]:
    """
    Solve M_I(A) b_I = rhs - M_{I^c}(A) b_{I^c} exactly in Fraction arithmetic,
    fixing b_j = b_orig[j] for all j not in indices.
    """
    s = len(b_orig)
    if len(indices) != len(BUTCHER_RHS) or len(set(indices)) != len(BUTCHER_RHS):
        raise ValueError(f"Expected {len(BUTCHER_RHS)} distinct stage indices, got {indices}")
    if any(not (0 <= idx < s) for idx in indices):
        raise ValueError(f"Stage indices out of range [0, {s - 1}]: {indices}")

    M = butcher_system_matrix(A)
    idx_set = set(indices)
    zero = Fraction(0)

    rhs_adj = [
        BUTCHER_RHS[row_idx]
        - sum((M[row_idx][j] * b_orig[j] for j in range(s) if j not in idx_set), zero)
        for row_idx in range(len(BUTCHER_RHS))
    ]
    sub_mat = [[M[row_idx][j] for j in indices] for row_idx in range(len(BUTCHER_RHS))]
    b_sub = solve_linear_exact(sub_mat, rhs_adj)

    b_rat = b_orig[:]
    for idx, val in zip(indices, b_sub):
        b_rat[idx] = val
    return b_rat


def invert_unit_lower_exact(A: list[list[Fraction]], r: Fraction) -> list[list[Fraction]]:
    """Compute X = (I + r A)^{-1} exactly by forward substitution (I + r A is unit lower triangular)."""
    s = len(A)
    zero = Fraction(0)
    one = Fraction(1)
    X = [[zero] * s for _ in range(s)]
    for col in range(s):
        X[col][col] = one
        for i in range(col + 1, s):
            acc = zero
            row_i = A[i]
            for k in range(col, i):
                if row_i[k] != zero and X[k][col] != zero:
                    acc += row_i[k] * X[k][col]
            X[i][col] = -r * acc
    return X


def evaluate_ssp_exact(
    A: list[list[Fraction]],
    b: list[Fraction],
    r: Fraction,
) -> dict[str, Any]:
    """
    Evaluate all 171 Kraaijevanger / Ferracina-Spijker SSP conditions at exact rational r:
      1. p = (I + rA)^{-1} e >= 0                            (17 entries)
      2. AX = A (I + rA)^{-1} >= 0,  R = r A (I + rA)^{-1}   (136 strictly lower entries)
      3. bX = b^T (I + rA)^{-1} >= 0, v = r b^T (I + rA)^{-1} (17 entries)
      4. alpha = 1 - r b^T (I + rA)^{-1} e >= 0              (1 scalar)
    """
    s = len(b)
    zero = Fraction(0)
    one = Fraction(1)
    X = invert_unit_lower_exact(A, r)

    # 1. p = (I + rA)^{-1} e
    p = [sum(X[i][: i + 1], zero) for i in range(s)]

    # 2. AX = A (I + rA)^{-1} (strictly lower triangular) and R = r AX = r (I + rA)^{-1} A
    AX_entries: list[tuple[int, int, Fraction]] = []
    for i in range(1, s):
        row_i = A[i]
        for col in range(i):
            acc = zero
            for k in range(col, i):
                if row_i[k] != zero and X[k][col] != zero:
                    acc += row_i[k] * X[k][col]
            AX_entries.append((i, col, acc))
    R_entries = [(i, col, r * val) for (i, col, val) in AX_entries]

    # 3. bX = b^T (I + rA)^{-1} and v = r b^T (I + rA)^{-1}
    bX: list[Fraction] = []
    for col in range(s):
        acc = zero
        for k in range(col, s):
            if b[k] != zero and X[k][col] != zero:
                acc += b[k] * X[k][col]
        bX.append(acc)
    v = [r * val for val in bX]

    # 4. alpha = 1 - r b^T (I + rA)^{-1} e
    alpha = one - r * sum(bX, zero)

    p_min_idx = min(range(s), key=lambda i: p[i])
    ax_min_i, ax_min_j, ax_min_val = min(AX_entries, key=lambda t: t[2])
    r_min_i, r_min_j, r_min_val = min(R_entries, key=lambda t: t[2])
    bx_min_idx = min(range(s), key=lambda j: bX[j])
    v_min_idx = min(range(s), key=lambda j: v[j])

    p_neg = sum(1 for val in p if val < zero)
    ax_neg = sum(1 for _, _, val in AX_entries if val < zero)
    r_neg = sum(1 for _, _, val in R_entries if val < zero)
    bx_neg = sum(1 for val in bX if val < zero)
    v_neg = sum(1 for val in v if val < zero)
    alpha_neg = 1 if alpha < zero else 0

    total_count = len(p) + len(AX_entries) + len(bX) + 1
    total_neg = p_neg + ax_neg + bx_neg + alpha_neg

    all_ge_zero = (
        p[p_min_idx] >= zero
        and ax_min_val >= zero
        and r_min_val >= zero
        and bX[bx_min_idx] >= zero
        and v[v_min_idx] >= zero
        and alpha >= zero
    )
    all_gt_zero = (
        p[p_min_idx] > zero
        and ax_min_val > zero
        and r_min_val > zero
        and bX[bx_min_idx] > zero
        and v[v_min_idx] > zero
        and alpha > zero
    )

    return {
        "r": r,
        "X": X,
        "p": p,
        "AX_entries": AX_entries,
        "R_entries": R_entries,
        "bX": bX,
        "v": v,
        "alpha": alpha,
        "total_conditions": total_count,
        "negative_conditions": total_neg,
        "admissible": all_ge_zero,
        "strictly_positive": all_gt_zero,
        "minima": {
            "p": {"value": p[p_min_idx], "index": p_min_idx, "negative_count": p_neg},
            "AX": {"value": ax_min_val, "index": [ax_min_i, ax_min_j], "negative_count": ax_neg},
            "R": {"value": r_min_val, "index": [r_min_i, r_min_j], "negative_count": r_neg},
            "bX": {"value": bX[bx_min_idx], "index": bx_min_idx, "negative_count": bx_neg},
            "v": {"value": v[v_min_idx], "index": v_min_idx, "negative_count": v_neg},
            "alpha": {"value": alpha, "negative_count": alpha_neg},
        },
    }


def certify(
    submission_path: Path = DEFAULT_SUBMISSION,
    r_cert: Fraction = R_CERT,
    r_next: Fraction = R_NEXT,
    indices: tuple[int, ...] = SOLVE_INDICES,
) -> dict[str, Any]:
    """Compute and verify the exact rational lower-bound certificate end-to-end."""
    zero = Fraction(0)
    A_rat, b_orig = load_exact_tableau(submission_path)
    orig_residuals = butcher_residuals(A_rat, b_orig)

    b_rat = project_weights_exact(A_rat, b_orig, indices=indices)
    cert_residuals = butcher_residuals(A_rat, b_rat)

    a_strictly_lower = all(
        A_rat[i][j] == zero for i in range(STAGES) for j in range(i, STAGES)
    )
    a_nonnegative = all(
        A_rat[i][j] >= zero for i in range(STAGES) for j in range(STAGES)
    )
    b_nonnegative = all(val >= zero for val in b_rat)
    b_strictly_positive = all(val > zero for val in b_rat)
    all_residuals_zero = all(val == zero for val in cert_residuals.values())

    diffs = [abs(b_rat[i] - b_orig[i]) for i in range(STAGES)]
    max_diff_idx = max(range(STAGES), key=lambda i: diffs[i])
    max_weight_diff = diffs[max_diff_idx]
    min_b_idx = min(range(STAGES), key=lambda i: b_rat[i])

    ssp_cert = evaluate_ssp_exact(A_rat, b_rat, r_cert)
    ssp_next = evaluate_ssp_exact(A_rat, b_rat, r_next)

    certified = (
        a_strictly_lower
        and a_nonnegative
        and b_nonnegative
        and all_residuals_zero
        and ssp_cert["admissible"]
        and (not ssp_next["admissible"])
    )

    return {
        "certified": certified,
        "submission_path": str(submission_path),
        "stages": STAGES,
        "order": ORDER,
        "solve_indices": list(indices),
        "fixed_indices": [i for i in range(STAGES) if i not in set(indices)],
        "A_rat": A_rat,
        "b_orig": b_orig,
        "b_rat": b_rat,
        "a_strictly_lower": a_strictly_lower,
        "a_nonnegative": a_nonnegative,
        "b_nonnegative": b_nonnegative,
        "b_strictly_positive": b_strictly_positive,
        "min_b_rat": b_rat[min_b_idx],
        "min_b_rat_index": min_b_idx,
        "max_weight_diff": max_weight_diff,
        "max_weight_diff_index": max_diff_idx,
        "orig_residuals": orig_residuals,
        "cert_residuals": cert_residuals,
        "all_residuals_zero": all_residuals_zero,
        "ssp_cert": ssp_cert,
        "ssp_next": ssp_next,
    }


def _fmt_sci(q: Fraction, sig: int = 6) -> str:
    """Format an exact Fraction in scientific notation via Decimal (zero float usage)."""
    if q == 0:
        return "0"
    with decimal.localcontext() as ctx:
        ctx.prec = max(sig + 15, 30)
        d = Decimal(q.numerator) / Decimal(q.denominator)
        return f"{d:+.{sig}e}"


def _fmt_dec(q: Fraction, places: int = 6) -> str:
    """Format an exact Fraction in fixed-point decimal via Decimal (zero float usage)."""
    with decimal.localcontext() as ctx:
        ctx.prec = max(places + 20, 30)
        d = Decimal(q.numerator) / Decimal(q.denominator)
        return f"{d:.{places}f}"


def _sign_label(q: Fraction) -> str:
    if q > 0:
        return "> 0"
    if q < 0:
        return "< 0"
    return "== 0"


def format_report_dict(cert: dict[str, Any]) -> dict[str, Any]:
    """Build a JSON-serializable summary dict (zero floats; exact strings + Decimal sci)."""
    def _summarize_ssp(ssp: dict[str, Any]) -> dict[str, Any]:
        minima = ssp["minima"]
        return {
            "r": f"{ssp['r'].numerator}/{ssp['r'].denominator}",
            "r_decimal": _fmt_sci(ssp["r"], sig=7),
            "admissible": ssp["admissible"],
            "strictly_positive": ssp["strictly_positive"],
            "total_conditions": ssp["total_conditions"],
            "negative_conditions": ssp["negative_conditions"],
            "minima": {
                "p_I_plus_rA_inv_e": {
                    "approx": _fmt_sci(minima["p"]["value"]),
                    "sign": _sign_label(minima["p"]["value"]),
                    "index": minima["p"]["index"],
                    "negative_count": minima["p"]["negative_count"],
                },
                "A_I_plus_rA_inv": {
                    "approx": _fmt_sci(minima["AX"]["value"]),
                    "sign": _sign_label(minima["AX"]["value"]),
                    "index": minima["AX"]["index"],
                    "negative_count": minima["AX"]["negative_count"],
                },
                "R_r_I_plus_rA_inv_A": {
                    "approx": _fmt_sci(minima["R"]["value"]),
                    "sign": _sign_label(minima["R"]["value"]),
                    "index": minima["R"]["index"],
                    "negative_count": minima["R"]["negative_count"],
                },
                "bT_I_plus_rA_inv": {
                    "approx": _fmt_sci(minima["bX"]["value"]),
                    "sign": _sign_label(minima["bX"]["value"]),
                    "index": minima["bX"]["index"],
                    "negative_count": minima["bX"]["negative_count"],
                },
                "v_r_bT_I_plus_rA_inv": {
                    "approx": _fmt_sci(minima["v"]["value"]),
                    "sign": _sign_label(minima["v"]["value"]),
                    "index": minima["v"]["index"],
                    "negative_count": minima["v"]["negative_count"],
                },
                "alpha_1_minus_r_bT_I_plus_rA_inv_e": {
                    "approx": _fmt_sci(minima["alpha"]["value"]),
                    "sign": _sign_label(minima["alpha"]["value"]),
                    "negative_count": minima["alpha"]["negative_count"],
                },
            },
        }

    orig_max_res = max(abs(val) for val in cert["orig_residuals"].values())
    return {
        "certified": cert["certified"],
        "stages": cert["stages"],
        "order": cert["order"],
        "submission_path": cert["submission_path"],
        "solve_indices": cert["solve_indices"],
        "fixed_indices": cert["fixed_indices"],
        "a_strictly_lower": cert["a_strictly_lower"],
        "a_nonnegative": cert["a_nonnegative"],
        "b_nonnegative": cert["b_nonnegative"],
        "b_strictly_positive": cert["b_strictly_positive"],
        "min_b_rat_approx": _fmt_sci(cert["min_b_rat"]),
        "min_b_rat_index": cert["min_b_rat_index"],
        "max_weight_diff_approx": _fmt_sci(cert["max_weight_diff"]),
        "max_weight_diff_index": cert["max_weight_diff_index"],
        "orig_max_butcher_residual_approx": _fmt_sci(orig_max_res),
        "cert_butcher_residuals": {k: str(v) for k, v in cert["cert_residuals"].items()},
        "all_residuals_zero": cert["all_residuals_zero"],
        "ssp_at_r_cert": _summarize_ssp(cert["ssp_cert"]),
        "ssp_at_r_next": _summarize_ssp(cert["ssp_next"]),
    }


def format_report_text(cert: dict[str, Any]) -> str:
    """Format a concise human-readable verification report."""
    ssp_lo = cert["ssp_cert"]
    ssp_hi = cert["ssp_next"]
    m_lo = ssp_lo["minima"]
    m_hi = ssp_hi["minima"]
    orig_max_res = max(abs(val) for val in cert["orig_residuals"].values())

    lines = [
        "=== SSPRK(17,4) Exact Rational Lower-Bound Certificate ===",
        f"Source tableau         : {cert['submission_path']}",
        f"Solve index set I      : {cert['solve_indices']}",
        f"Fixed index set I^c    : {cert['fixed_indices']}",
        f"A_rat strictly lower   : {cert['a_strictly_lower']} (entrywise >= 0: {cert['a_nonnegative']})",
        f"b_rat > 0 entrywise    : {cert['b_strictly_positive']} (min b_rat[{cert['min_b_rat_index']}] = {_fmt_sci(cert['min_b_rat'])})",
        f"max |b_rat - b_orig|   : {_fmt_sci(cert['max_weight_diff'])} (at index {cert['max_weight_diff_index']})",
        f"Original max residual  : {_fmt_sci(orig_max_res)}",
        f"Certified residuals    : all 8 literally Fraction(0) = {cert['all_residuals_zero']}",
        "",
        f"--- Exact SSP check at r = {ssp_lo['r'].numerator}/{ssp_lo['r'].denominator} ({_fmt_dec(ssp_lo['r'])}) ---",
        f"  Admissible (171/171 >= 0) : {ssp_lo['admissible']} (strictly > 0: {ssp_lo['strictly_positive']})",
        f"  min p = (I+rA)^(-1) e     : {_fmt_sci(m_lo['p']['value'])} ({_sign_label(m_lo['p']['value'])}) at i={m_lo['p']['index']}",
        f"  min A (I+rA)^(-1)         : {_fmt_sci(m_lo['AX']['value'])} ({_sign_label(m_lo['AX']['value'])}) at {tuple(m_lo['AX']['index'])}",
        f"  min R = r (I+rA)^(-1) A   : {_fmt_sci(m_lo['R']['value'])} ({_sign_label(m_lo['R']['value'])}) at {tuple(m_lo['R']['index'])}",
        f"  min b^T (I+rA)^(-1)       : {_fmt_sci(m_lo['bX']['value'])} ({_sign_label(m_lo['bX']['value'])}) at j={m_lo['bX']['index']}",
        f"  min v = r b^T (I+rA)^(-1) : {_fmt_sci(m_lo['v']['value'])} ({_sign_label(m_lo['v']['value'])}) at j={m_lo['v']['index']}",
        f"  alpha = 1 - r b^T X e     : {_fmt_sci(m_lo['alpha']['value'])} ({_sign_label(m_lo['alpha']['value'])})",
        "",
        f"--- Exact SSP check at r = {ssp_hi['r'].numerator}/{ssp_hi['r'].denominator} ({_fmt_dec(ssp_hi['r'])}) ---",
        f"  Admissible                : {ssp_hi['admissible']} ({ssp_hi['negative_conditions']}/{ssp_hi['total_conditions']} entries < 0)",
        f"  min p = (I+rA)^(-1) e     : {_fmt_sci(m_hi['p']['value'])} ({_sign_label(m_hi['p']['value'])}) at i={m_hi['p']['index']} ({m_hi['p']['negative_count']} < 0)",
        f"  min A (I+rA)^(-1)         : {_fmt_sci(m_hi['AX']['value'])} ({_sign_label(m_hi['AX']['value'])}) at {tuple(m_hi['AX']['index'])} ({m_hi['AX']['negative_count']} < 0)",
        f"  min R = r (I+rA)^(-1) A   : {_fmt_sci(m_hi['R']['value'])} ({_sign_label(m_hi['R']['value'])}) at {tuple(m_hi['R']['index'])} ({m_hi['R']['negative_count']} < 0)",
        f"  min b^T (I+rA)^(-1)       : {_fmt_sci(m_hi['bX']['value'])} ({_sign_label(m_hi['bX']['value'])}) at j={m_hi['bX']['index']} ({m_hi['bX']['negative_count']} < 0)",
        f"  min v = r b^T (I+rA)^(-1) : {_fmt_sci(m_hi['v']['value'])} ({_sign_label(m_hi['v']['value'])}) at j={m_hi['v']['index']} ({m_hi['v']['negative_count']} < 0)",
        f"  alpha = 1 - r b^T X e     : {_fmt_sci(m_hi['alpha']['value'])} ({_sign_label(m_hi['alpha']['value'])})",
        "",
        f"CERTIFIED: {cert['certified']}  (proves C*_{{17,4}} >= {ssp_lo['r'].numerator}/{ssp_lo['r'].denominator} = {_fmt_dec(ssp_lo['r'])})",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute and certify an exact rational SSPRK(17,4) lower bound at r = 11256873/1000000."
    )
    parser.add_argument(
        "--submission",
        type=Path,
        default=DEFAULT_SUBMISSION,
        help="Path to the 17-stage Butcher tableau JSON (default: submission/example_submission.json).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the certificate summary as a JSON object.",
    )
    args = parser.parse_args(argv)

    cert = certify(submission_path=args.submission)
    if args.as_json:
        print(json.dumps(format_report_dict(cert), indent=2))
    else:
        print(format_report_text(cert))
    return 0 if cert["certified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
