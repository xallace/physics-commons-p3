#!/usr/bin/env python3
"""
Reference checker for the OpenRSI Physics Commons problem proposal
  "Optimal SSP coefficient of 17-stage, fourth-order explicit Runge-Kutta methods (SSPRK(17,4))".

Input: a JSON object {"A": 17x17 nested list, "b": list of 17}, entries as JSON numbers or strings
(decimal strings such as "0.0833" or rationals such as "1/12"). Abscissae are c = A 1.

The checker
  1. validates the structure: s = 17, A strictly lower triangular, A >= 0, b >= 0 (entrywise);
  2. evaluates the 8 classical order conditions for order 4 (rooted trees up to order 4) in
     50-digit Decimal arithmetic and requires max |residual| <= TOL_ORDER = 1e-12;
  3. computes the SSP coefficient (radius of absolute monotonicity, Kraaijevanger 1991)
        C(A, b) = sup { r >= 0 : (I + rA)^{-1} 1 >= 0,  A (I + rA)^{-1} >= 0,
                                 b^T (I + rA)^{-1} >= 0,  1 - r b^T (I + rA)^{-1} 1 >= 0 }
     by 90-step bisection on [0, 12] in 50-digit Decimal arithmetic, accepting an r when every
     condition is >= -TOL_SSP (TOL_SSP = 1e-30);
  4. reports the pinned numerical score C_pinned = C rounded DOWN (ROUND_FLOOR) to 6 decimals.

C_pinned is a pinned numerical score of the submitted decimal coefficients under these tolerances.
It is not an exact (rational) certificate: an entry with |order residual| <= 1e-12 is accepted, and
admissibility is tested with the tolerance TOL_SSP. Upper bounds and optimality proofs are not
checked by this program.

The bisection interval ends at 12 = R_{17,4}, the known optimal threshold factor of degree-17
polynomials of order 4 (Ait-Haddou 2021, arXiv:1804.09972v2, Theorems 1.3 and 4.2: R_{17,4} =
R_{16,3} = 16 - sqrt(16) = 12). Every 17-stage method of order 4 has C <= R_{17,4} (and strictly
C*_{17,4} < 12 by Quiet Margin's Sept 6, 2026 Lean 4 theorem SSP17.no_original_tableau together with
compactness); tests/test_check.py (TestLinearBound) gives an independent exact-rational verification
of the linear threshold value R_{17,4} = 12 via its primal polynomial and Farkas certificate.

Usage:
  python3 -I check.py /path/to/submission.json
The verdict is the last line of the output (one JSON object).
"""

from __future__ import annotations

import decimal
import json
import math
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

STAGES = 17
ORDER = 4
LINEAR_UPPER_BOUND = Decimal("12")  # R_{17,4} (Ait-Haddou Thms 1.3 & 4.2; verified in tests/test_check.py)
TOL_ORDER = Decimal("1e-12")
TOL_SSP = Decimal("1e-30")
PREC = 50
SCORE_DECIMALS = 6

# Current record (pinned score of submission/example_submission.json); same value in README.md,
# record_verdict.json and the issue text. A submission sets a new record if C_pinned > RECORD_CUTOFF.
RECORD_C = Decimal("11.256873")
RECORD_CUTOFF = Decimal("11.256873")


def _to_decimal(val: Any, name: str) -> Decimal:
    if isinstance(val, bool):
        raise ValueError(f"{name}: boolean not allowed")
    if isinstance(val, int):
        return Decimal(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"{name}: non-finite float {val}")
        return Decimal(repr(val))
    if isinstance(val, str):
        s = val.strip()
        if "/" in s:
            frac = Fraction(s)
            return Decimal(frac.numerator) / Decimal(frac.denominator)
        d = Decimal(s)
        if not d.is_finite():
            raise ValueError(f"{name}: non-finite decimal {s}")
        return d
    raise ValueError(f"{name}: unsupported type {type(val).__name__}")


def _parse_tableau(data: dict[str, Any]) -> tuple[list[list[Decimal]], list[Decimal]]:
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

    A: list[list[Decimal]] = []
    for i, row in enumerate(A_raw):
        if not isinstance(row, list) or len(row) != STAGES:
            raise ValueError(f"A[{i}] must have length {STAGES}")
        parsed_row: list[Decimal] = []
        for j, val in enumerate(row):
            d = _to_decimal(val, f"A[{i}][{j}]")
            if j >= i and d != 0:
                raise ValueError(
                    f"A must be strictly lower triangular: A[{i}][{j}] = {d} != 0"
                )
            if d < 0:
                raise ValueError(f"A must be entrywise non-negative: A[{i}][{j}] = {d}")
            parsed_row.append(d)
        A.append(parsed_row)

    b: list[Decimal] = []
    for i, val in enumerate(b_raw):
        d = _to_decimal(val, f"b[{i}]")
        if d < 0:
            raise ValueError(f"b must be entrywise non-negative: b[{i}] = {d}")
        b.append(d)

    return A, b


def _butcher_residuals(
    A: list[list[Decimal]], b: list[Decimal]
) -> dict[str, Decimal]:
    s = STAGES
    c = [sum(A[i][j] for j in range(i)) for i in range(s)]
    c2 = [x * x for x in c]
    c3 = [x * y for x, y in zip(c2, c)]
    Ac = [sum(A[i][j] * c[j] for j in range(i)) for i in range(s)]
    Ac2 = [sum(A[i][j] * c2[j] for j in range(i)) for i in range(s)]
    A2c = [sum(A[i][j] * Ac[j] for j in range(i)) for i in range(s)]

    one = Decimal(1)
    return {
        "o1_b1": sum(b) - one,
        "o2_bc": sum(b[i] * c[i] for i in range(s)) - one / Decimal(2),
        "o3_bc2": sum(b[i] * c2[i] for i in range(s)) - one / Decimal(3),
        "o3_bAc": sum(b[i] * Ac[i] for i in range(s)) - one / Decimal(6),
        "o4_bc3": sum(b[i] * c3[i] for i in range(s)) - one / Decimal(4),
        "o4_bcAc": sum(b[i] * c[i] * Ac[i] for i in range(s)) - one / Decimal(8),
        "o4_bAc2": sum(b[i] * Ac2[i] for i in range(s)) - one / Decimal(12),
        "o4_bA2c": sum(b[i] * A2c[i] for i in range(s)) - one / Decimal(24),
    }


def _ssp_min_margin(
    A: list[list[Decimal]], b: list[Decimal], r: Decimal
) -> Decimal:
    s = STAGES
    zero = Decimal(0)
    one = Decimal(1)

    Minv = [[zero] * s for _ in range(s)]
    for col in range(s):
        Minv[col][col] = one
        for i in range(col + 1, s):
            acc = zero
            row_i = A[i]
            for j in range(col, i):
                if row_i[j] != zero and Minv[j][col] != zero:
                    acc += row_i[j] * Minv[j][col]
            Minv[i][col] = -r * acc

    min_val = one

    for i in range(s):
        v = sum(Minv[i][: i + 1])
        if v < min_val:
            min_val = v

    for i in range(1, s):
        row_i = A[i]
        for col in range(i):
            acc = zero
            for k in range(col, i):
                if row_i[k] != zero and Minv[k][col] != zero:
                    acc += row_i[k] * Minv[k][col]
            if acc < min_val:
                min_val = acc

    v3 = [zero] * s
    for col in range(s):
        acc = zero
        for k in range(col, s):
            if b[k] != zero and Minv[k][col] != zero:
                acc += b[k] * Minv[k][col]
        v3[col] = acc
        if acc < min_val:
            min_val = acc

    s4 = one - r * sum(v3)
    if s4 < min_val:
        min_val = s4

    return min_val


def _compute_ssp_coeff(
    A: list[list[Decimal]], b: list[Decimal], tol_ssp: Decimal = TOL_SSP
) -> tuple[Decimal, Decimal]:
    m_top = _ssp_min_margin(A, b, LINEAR_UPPER_BOUND)
    if m_top >= -tol_ssp:
        return LINEAR_UPPER_BOUND, m_top

    lo = Decimal(0)
    hi = LINEAR_UPPER_BOUND
    half = Decimal("0.5")
    for _ in range(90):
        mid = (lo + hi) * half
        if _ssp_min_margin(A, b, mid) >= -tol_ssp:
            lo = mid
        else:
            hi = mid
    return lo, _ssp_min_margin(A, b, lo)


def _pin(A: list[list[Decimal]], b: list[Decimal], r_cert: Decimal) -> Decimal:
    """Round r_cert down to SCORE_DECIMALS. The bisection value lies at most 12 * 2^-90 below the
    supremum; if the next grid point up is itself admissible (C exactly on the grid, e.g. C = 6),
    it is the correct floor and is returned instead."""
    quant = Decimal(10) ** (-SCORE_DECIMALS)
    c_pinned = r_cert.quantize(quant, rounding=decimal.ROUND_FLOOR)
    nxt = c_pinned + quant
    if nxt <= LINEAR_UPPER_BOUND and _ssp_min_margin(A, b, nxt) >= -TOL_SSP:
        c_pinned = nxt
    return c_pinned


def check_submission(path: Path) -> dict[str, Any]:
    with decimal.localcontext() as ctx:
        ctx.prec = PREC
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            A, b = _parse_tableau(raw)
        except Exception as exc:
            return {
                "valid": False,
                "reason": str(exc),
                "milestone": "invalid",
                "score": 0.0,
            }

        try:
            res = _butcher_residuals(A, b)
            max_order_res = max(abs(v) for v in res.values())
            if max_order_res > TOL_ORDER:
                return {
                    "valid": False,
                    "reason": (
                        f"4th-order Butcher residual {float(max_order_res):.3e} "
                        f"exceeds tolerance {float(TOL_ORDER):.1e}"
                    ),
                    "max_order_residual": float(max_order_res),
                    "milestone": "invalid",
                    "score": 0.0,
                }

            r_cert, margin_cert = _compute_ssp_coeff(A, b, tol_ssp=TOL_SSP)
            c_pinned = _pin(A, b, r_cert)
        except (ArithmeticError, ValueError) as exc:
            return {
                "valid": False,
                "reason": f"arithmetic error: {exc!r}",
                "milestone": "invalid",
                "score": 0.0,
            }

        quant = Decimal(10) ** (-SCORE_DECIMALS)
        c_eff = (c_pinned / Decimal(STAGES)).quantize(quant, rounding=decimal.ROUND_FLOOR)

        if c_pinned > RECORD_CUTOFF:
            milestone = "record_improvement"
        elif c_pinned == RECORD_CUTOFF:
            milestone = "record_match"
        else:
            milestone = "valid_below_record"

        return {
            "valid": True,
            "stages": STAGES,
            "order": ORDER,
            "C_50digit": f"{r_cert:.15f}",
            "C_pinned": f"{c_pinned:.{SCORE_DECIMALS}f}",
            "C_eff_pinned": f"{c_eff:.{SCORE_DECIMALS}f}",
            "min_ssp_margin_at_C": f"{float(margin_cert):.3e}",
            "max_order_residual": f"{float(max_order_res):.3e}",
            "linear_upper_bound": f"{LINEAR_UPPER_BOUND:.{SCORE_DECIMALS}f}",
            "record_C": f"{RECORD_C:.{SCORE_DECIMALS}f}",
            "record_cutoff": f"{RECORD_CUTOFF:.{SCORE_DECIMALS}f}",
            "milestone": milestone,
            "score": float(c_pinned),
        }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(json.dumps({"valid": False, "reason": "Usage: python3 -I check.py <submission.json>"}))
        sys.exit(1)
    verdict = check_submission(Path(sys.argv[1]))
    print(json.dumps(verdict))
