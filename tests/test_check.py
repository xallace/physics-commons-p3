#!/usr/bin/env python3
"""Tests for check.py (standard library only).

Run from the repository root:
    python3 -I -m unittest discover -s tests -v
or  python3 -I tests/test_check.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import check  # noqa: E402

S = 17


def zero_tableau():
    return [[F(0)] * S for _ in range(S)], [F(0)] * S


def to_json(A, b):
    return {"A": [[str(x) for x in row] for row in A], "b": [str(x) for x in b]}


def run(obj) -> dict:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "sub.json"
        p.write_text(json.dumps(obj), encoding="utf-8")
        return check.check_submission(p)


def shu_osher_to_butcher(alpha, beta, s):
    """Explicit Shu-Osher form y_i = sum_j alpha_ij y_j + dt beta_ij F(y_j), y_0 = u_n, y_s = u_{n+1}
    -> Butcher (A, b) with exact fractions."""
    a = [[F(0)] * s for _ in range(s + 1)]
    for i in range(1, s + 1):
        row = [F(0)] * s
        for j in range(i):
            aij = alpha.get((i, j), F(0))
            bij = beta.get((i, j), F(0))
            for k in range(s):
                row[k] += aij * a[j][k]
            row[j] += bij
        a[i] = row
    return [a[i][:] for i in range(s)], a[s][:]


def ssprk104_padded():
    """Ketcheson (2008) SSPRK(10,4), C = 6, embedded as the first 10 of 17 stages; stages 10..16 are
    unused (zero rows, zero weights)."""
    alpha, beta = {}, {}
    for i in list(range(1, 5)) + list(range(6, 10)):
        alpha[(i, i - 1)] = F(1)
        beta[(i, i - 1)] = F(1, 6)
    alpha[(5, 4)], beta[(5, 4)], alpha[(5, 0)] = F(2, 5), F(1, 15), F(3, 5)
    alpha[(10, 9)], beta[(10, 9)] = F(3, 5), F(1, 10)
    alpha[(10, 0)], alpha[(10, 4)], beta[(10, 4)] = F(1, 25), F(9, 25), F(3, 50)
    A10, b10 = shu_osher_to_butcher(alpha, beta, 10)
    A, b = zero_tableau()
    for i in range(10):
        for j in range(10):
            A[i][j] = A10[i][j]
        b[i] = b10[i]
    return A, b, A10


class TestStructure(unittest.TestCase):
    def test_missing_keys(self):
        self.assertFalse(run({"A": []})["valid"])

    def test_wrong_shape(self):
        A, b = zero_tableau()
        self.assertFalse(run(to_json(A[:-1], b))["valid"])
        self.assertFalse(run(to_json(A, b[:-1]))["valid"])

    def test_upper_triangular_entry(self):
        A, b = zero_tableau()
        A[3][3] = F(1, 10)
        v = run(to_json(A, b))
        self.assertFalse(v["valid"])
        self.assertIn("strictly lower triangular", v["reason"])

    def test_negative_entry(self):
        A, b = zero_tableau()
        A[5][2] = F(-1, 10)
        self.assertFalse(run(to_json(A, b))["valid"])
        A, b = zero_tableau()
        b[0] = F(-1, 10)
        self.assertFalse(run(to_json(A, b))["valid"])

    def test_non_finite_and_bad_values(self):
        A, b = zero_tableau()
        obj = to_json(A, b)
        obj["b"][0] = "NaN"
        self.assertFalse(run(obj)["valid"])
        obj["b"][0] = "1/0"
        self.assertFalse(run(obj)["valid"])
        obj["b"][0] = True
        self.assertFalse(run(obj)["valid"])

    def test_overflow_is_invalid_not_crash(self):
        A, b = zero_tableau()
        obj = to_json(A, b)
        obj["A"][16][15] = "1e999999"
        obj["b"][16] = "1e999999"
        v = run(obj)
        self.assertFalse(v["valid"])


class TestOrder(unittest.TestCase):
    def test_euler_chain_fails_order(self):
        A, b = zero_tableau()
        for i in range(1, S):
            for j in range(i):
                A[i][j] = F(1, S)
        b = [F(1, S)] * S
        v = run(to_json(A, b))
        self.assertFalse(v["valid"])
        self.assertIn("Butcher residual", v["reason"])

    def test_classical_rk4_padded_has_c_zero(self):
        A, b = zero_tableau()
        A[1][0], A[2][1], A[3][2] = F(1, 2), F(1, 2), F(1)
        b[0], b[1], b[2], b[3] = F(1, 6), F(1, 3), F(1, 3), F(1, 6)
        v = run(to_json(A, b))
        self.assertTrue(v["valid"])
        self.assertEqual(v["C_pinned"], "0.000000")
        self.assertLess(float(v["max_order_residual"]), 1e-40)   # rationals rounded to 50 digits

    def test_order_tolerance_boundary(self):
        A, b, _ = ssprk104_padded()
        obj = to_json(A, b)
        # perturb b[9] by 1e-11: residual of sum(b) = 1e-11 > 1e-12 -> invalid
        obj["b"][9] = str(Decimal(b[9].numerator) / Decimal(b[9].denominator) + Decimal("1e-11"))
        self.assertFalse(run(obj)["valid"])


class TestKnownMethods(unittest.TestCase):
    def test_ssprk104_abscissae(self):
        _, _, A10 = ssprk104_padded()
        c = [sum(row) for row in A10]
        self.assertEqual(c, [F(k, 6) for k in (0, 1, 2, 3, 4, 2, 3, 4, 5, 6)])

    def test_ssprk104_padded_scores_exactly_six(self):
        A, b, _ = ssprk104_padded()
        v = run(to_json(A, b))
        self.assertTrue(v["valid"])
        self.assertLess(float(v["max_order_residual"]), 1e-40)   # rationals rounded to 50 digits
        self.assertEqual(v["C_pinned"], "6.000000")
        self.assertEqual(v["C_eff_pinned"], "0.352941")   # floor(6/17, 6)

    def test_ssprk104_as_floats(self):
        """The same method given as JSON floats (1/6 -> 0.16666666666666666 etc.): still 4th order
        within 1e-12 and accepted; the score cannot exceed the exact method's C = 6 = R_{10,4}."""
        A, b, _ = ssprk104_padded()
        obj = {"A": [[float(x) for x in row] for row in A], "b": [float(x) for x in b]}
        v = run(obj)
        self.assertTrue(v["valid"])
        self.assertLessEqual(Decimal(v["C_pinned"]), Decimal(6))


class TestLinearBound(unittest.TestCase):
    """Exact-rational verification of the known linear threshold value R_{17,4} = 12
    (Ait-Haddou 2021, arXiv:1804.09972v2, Theorems 1.3 and 4.2), the end of the
    bisection interval in check.py."""

    @staticmethod
    def falling(j, k):
        out = 1
        for t in range(k):
            out *= (j - t)
        return out

    def test_feasible_at_12(self):
        # psi(z) = 1/85 + (24/35)(1 + z/12)^10 + (36/119)(1 + z/12)^17 is absolutely monotonic on
        # [-12, 0] (nonnegative coefficients in powers of (1 + z/12)) and psi(z) = e^z + O(z^5).
        gamma = {0: F(1, 85), 10: F(24, 35), 17: F(36, 119)}
        for k in range(5):
            self.assertEqual(sum(g * self.falling(j, k) for j, g in gamma.items()), F(12) ** k)

    def test_infeasible_above_12(self):
        # Farkas: y^T M >= 0 columnwise and y^T h(r) = -r (r-12)(r^2-18r+96)/1152 < 0 for r > 12.
        y = [F(0), F(1), F(-13, 48), F(5, 192), F(-1, 1152)]
        for j in range(S + 1):
            self.assertGreaterEqual(sum(y[k] * self.falling(j, k) for k in range(5)), 0)
        for r in (F(12) + F(1, 10 ** 12), F(25, 2), F(17)):
            val = sum(y[k] * r ** k for k in range(5))
            self.assertEqual(val, -r * (r - 12) * (r * r - 18 * r + 96) / 1152)
            self.assertLess(val, 0)
        self.assertEqual(check.LINEAR_UPPER_BOUND, Decimal(12))


class TestRecordSync(unittest.TestCase):
    """The record value must be identical in check.py, the example verdict, README.md."""

    def test_example_submission_matches_record(self):
        v = check.check_submission(ROOT / "submission" / "example_submission.json")
        self.assertTrue(v["valid"])
        self.assertEqual(v["C_pinned"], f"{check.RECORD_C:.6f}")
        self.assertEqual(check.RECORD_C, check.RECORD_CUTOFF)
        self.assertEqual(v["milestone"], "record_match")
        saved = json.loads((ROOT / "record_verdict.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, v)

    def test_readme_states_record(self):
        txt = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"{check.RECORD_C:.6f}", txt)

    def test_improvement_and_below(self):
        # a strictly better pinned value would be "record_improvement"; RK4 is "valid_below_record"
        A, b = zero_tableau()
        A[1][0], A[2][1], A[3][2] = F(1, 2), F(1, 2), F(1)
        b[0], b[1], b[2], b[3] = F(1, 6), F(1, 3), F(1, 3), F(1, 6)
        self.assertEqual(run(to_json(A, b))["milestone"], "valid_below_record")


def kraaijevanger_conditions(A, b, r):
    """All 171 conditions defining C(A, b), evaluated exactly (fractions): entries of (I + rA)^{-1} 1,
    the strictly lower part of A (I + rA)^{-1}, b^T (I + rA)^{-1}, and 1 - r b^T (I + rA)^{-1} 1."""
    s = len(b)
    X = [[F(0)] * s for _ in range(s)]  # (I + rA)^{-1}, unit lower triangular, by forward substitution
    for j in range(s):
        for i in range(j, s):
            v = F(1) if i == j else F(0)
            for k in range(j, i):
                v -= r * A[i][k] * X[k][j]
            X[i][j] = v
    out = [sum(X[i]) for i in range(s)]
    out += [sum(A[i][k] * X[k][j] for k in range(j, i)) for i in range(s) for j in range(i)]
    bX = [sum(b[k] * X[k][j] for k in range(j, s)) for j in range(s)]
    return out + bX + [1 - r * sum(bX)]


class TestRecordExact(unittest.TestCase):
    """Independent of check.py's bisection: in exact rational arithmetic, the submitted decimal tableau
    satisfies all conditions at r = RECORD_C and violates some at RECORD_C + 1e-6, so its SSP
    coefficient lies in [RECORD_C, RECORD_C + 1e-6). Its order residuals are tiny but not zero."""

    def test_record_bracket_exact(self):
        sub = json.loads((ROOT / "submission" / "example_submission.json").read_text(encoding="utf-8"))
        A = [[F(x) for x in row] for row in sub["A"]]
        b = [F(x) for x in sub["b"]]
        lo = F(str(check.RECORD_C))
        conds_lo = kraaijevanger_conditions(A, b, lo)
        self.assertEqual(len(conds_lo), 171)
        self.assertTrue(all(v >= 0 for v in conds_lo))
        self.assertTrue(any(v < 0 for v in kraaijevanger_conditions(A, b, lo + F(1, 10 ** 6))))
        c = [sum(row) for row in A]
        self.assertLess(abs(sum(b[i] * c[i] ** 3 for i in range(S)) - F(1, 4)), F(1, 10 ** 50))
        self.assertLess(abs(sum(b) - 1), F(1, 10 ** 50))

    def test_conditions_on_ssprk104(self):
        # sanity check of the exact evaluator: SSPRK(10,4) padded is admissible at 6, not at 6 + 1e-6
        A, b, _ = ssprk104_padded()
        self.assertTrue(all(v >= 0 for v in kraaijevanger_conditions(A, b, F(6))))
        self.assertTrue(any(v < 0 for v in kraaijevanger_conditions(A, b, F(6) + F(1, 10 ** 6))))


if __name__ == "__main__":
    unittest.main(verbosity=2)
