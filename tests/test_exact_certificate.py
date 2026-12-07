#!/usr/bin/env python3
"""Unit tests for the exact rational SSPRK(17,4) lower-bound certificate (stdlib only).

Run from the repository root:
    python3 -I -m unittest discover -s tests -v
or  python3 -I tests/test_exact_certificate.py
"""

from __future__ import annotations

import ast
import decimal
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import certify_lower_bound as cert_mod  # noqa: E402
import check  # noqa: E402
from tests.test_check import kraaijevanger_conditions, ssprk104_padded  # noqa: E402


class TestExactCertificate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cert = cert_mod.certify()

    def test_no_float_calls_in_certificate_module(self) -> None:
        """The exact solver/verifier script must not call float() anywhere."""
        src = (ROOT / "certify_lower_bound.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotEqual(
                    node.func.id,
                    "float",
                    "certify_lower_bound.py must not invoke float()",
                )

    def test_constants_align_with_check_py(self) -> None:
        self.assertEqual(cert_mod.STAGES, check.STAGES)
        self.assertEqual(cert_mod.ORDER, check.ORDER)
        self.assertEqual(cert_mod.R_CERT, Fraction(str(check.RECORD_C)))
        self.assertEqual(cert_mod.R_CERT, Fraction(11256873, 1000000))
        self.assertEqual(cert_mod.R_NEXT, Fraction(11256874, 1000000))

    def test_butcher_conditions_match_check_py(self) -> None:
        """All 8 Butcher conditions must match check._butcher_residuals identically."""
        A_104, b_104, _ = ssprk104_padded()
        res_104 = cert_mod.butcher_residuals(A_104, b_104)
        self.assertEqual(tuple(res_104.keys()), cert_mod.BUTCHER_NAMES)
        for name, val in res_104.items():
            self.assertIs(type(val), Fraction)
            self.assertEqual(val, Fraction(0), f"SSPRK(10,4) residual {name} != 0")

        # Compare exact Fraction residuals against check._butcher_residuals on example_submission.json
        A_rat = self.cert["A_rat"]
        b_orig = self.cert["b_orig"]
        res_exact = cert_mod.butcher_residuals(A_rat, b_orig)
        with decimal.localcontext() as ctx:
            ctx.prec = check.PREC
            raw = json.loads(
                (ROOT / "submission" / "example_submission.json").read_text(encoding="utf-8")
            )
            A_dec, b_dec = check._parse_tableau(raw)
            res_dec = check._butcher_residuals(A_dec, b_dec)
            self.assertEqual(list(res_exact.keys()), list(res_dec.keys()))
            for k in res_exact:
                ex_as_dec = Decimal(res_exact[k].numerator) / Decimal(res_exact[k].denominator)
                self.assertLess(abs(ex_as_dec - res_dec[k]), Decimal("1e-48"))

    def test_exact_tableau_structure_and_zero_order_residuals(self) -> None:
        c = self.cert
        self.assertTrue(c["certified"])
        self.assertTrue(c["a_strictly_lower"])
        self.assertTrue(c["a_nonnegative"])
        self.assertTrue(c["b_nonnegative"])
        self.assertTrue(c["b_strictly_positive"])

        # Fixed indices are untouched exact rationals from example_submission.json
        for j in c["fixed_indices"]:
            self.assertEqual(c["b_rat"][j], c["b_orig"][j])
            self.assertIs(type(c["b_rat"][j]), Fraction)

        # Solved weights remain tiny perturbations (~4.06e-58) of b_orig
        self.assertLess(c["max_weight_diff"], Fraction(1, 10 ** 57))
        self.assertGreater(c["min_b_rat"], Fraction(3, 100))

        # All 8 Butcher order-4 residuals are literally Fraction(0)
        self.assertTrue(c["all_residuals_zero"])
        self.assertEqual(len(c["cert_residuals"]), 8)
        for name, val in c["cert_residuals"].items():
            self.assertIs(type(val), Fraction)
            self.assertEqual(val, Fraction(0), f"Certified residual {name} != 0")

    def test_exact_matrix_identities_and_shu_osher_convex_sums(self) -> None:
        """Verify (I + rA) X = I, A X = X A, and Shu-Osher row sums == 1 in exact Fraction."""
        A = self.cert["A_rat"]
        b = self.cert["b_rat"]
        s = cert_mod.STAGES
        zero = Fraction(0)
        one = Fraction(1)

        for key in ("ssp_cert", "ssp_next"):
            ssp = self.cert[key]
            r = ssp["r"]
            X = ssp["X"]

            # (I + rA) * X == I
            for i in range(s):
                for j in range(s):
                    acc = X[i][j]
                    for k in range(i):
                        acc += r * A[i][k] * X[k][j]
                    expected = one if i == j else zero
                    self.assertEqual(acc, expected)

        # At r_cert, also verify A X == X A and convex combination row sums == 1
        ssp_lo = self.cert["ssp_cert"]
        r_lo = ssp_lo["r"]
        X_lo = ssp_lo["X"]
        for i in range(s):
            for j in range(s):
                ax_ij = sum((A[i][k] * X_lo[k][j] for k in range(s)), zero)
                xa_ij = sum((X_lo[i][k] * A[k][j] for k in range(s)), zero)
                self.assertEqual(ax_ij, xa_ij)

        # Shu-Osher convex combination: p_i + sum_{j<i} R_{i,j} == 1 and alpha + sum_j v_j == 1
        R_by_row: list[Fraction] = [zero] * s
        for i, _j, val in ssp_lo["R_entries"]:
            R_by_row[i] += val
        for i in range(s):
            self.assertEqual(ssp_lo["p"][i] + R_by_row[i], one)
        self.assertEqual(ssp_lo["alpha"] + sum(ssp_lo["v"], zero), one)

        # Cross-check against independent evaluator in tests/test_check.py
        indep = kraaijevanger_conditions(A, b, r_lo)
        self.assertEqual(len(indep), 171)
        self.assertTrue(all(v > zero for v in indep))

    def test_ssp_admissible_at_r_cert_and_violated_at_r_next(self) -> None:
        zero = Fraction(0)
        ssp_lo = self.cert["ssp_cert"]
        ssp_hi = self.cert["ssp_next"]

        # Strictly positive (hence >= 0) on all 171 conditions at r = 11256873/1000000
        self.assertTrue(ssp_lo["admissible"])
        self.assertTrue(ssp_lo["strictly_positive"])
        self.assertEqual(ssp_lo["total_conditions"], 171)
        self.assertEqual(ssp_lo["negative_conditions"], 0)
        for cond_name in ("p", "AX", "R", "bX", "v", "alpha"):
            val = ssp_lo["minima"][cond_name]["value"]
            self.assertIs(type(val), Fraction)
            self.assertGreater(val, zero)

        # Strictly violated at r = 11256874/1000000
        self.assertFalse(ssp_hi["admissible"])
        self.assertGreater(ssp_hi["negative_conditions"], 0)
        # p[1] = 1 - r_next * A[1][0] < 0 directly proves C(A_rat, b_rat) < 11256874/1000000
        p1_exact = Fraction(1) - cert_mod.R_NEXT * self.cert["A_rat"][1][0]
        self.assertEqual(ssp_hi["p"][1], p1_exact)
        self.assertLess(p1_exact, zero)
        self.assertLess(ssp_hi["minima"]["p"]["value"], zero)
        self.assertLess(ssp_hi["minima"]["AX"]["value"], zero)
        self.assertLess(ssp_hi["minima"]["R"]["value"], zero)
        self.assertLess(ssp_hi["minima"]["bX"]["value"], zero)
        self.assertLess(ssp_hi["minima"]["v"]["value"], zero)

    def test_certified_rational_tableau_matches_record_in_check_py(self) -> None:
        """Passing the exact rational (A_rat, b_rat) as 'p/q' strings to check.py yields record_match."""
        A_rat = self.cert["A_rat"]
        b_rat = self.cert["b_rat"]
        payload = {
            "A": [[f"{q.numerator}/{q.denominator}" if q.denominator != 1 else str(q.numerator) for q in row] for row in A_rat],
            "b": [f"{q.numerator}/{q.denominator}" if q.denominator != 1 else str(q.numerator) for q in b_rat],
        }
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "exact_cert_tableau.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            verdict = check.check_submission(p)
        self.assertTrue(verdict["valid"])
        self.assertEqual(verdict["C_pinned"], "11.256873")
        self.assertEqual(verdict["milestone"], "record_match")
        self.assertLess(Decimal(verdict["max_order_residual"]), Decimal("1e-48"))

    def test_exact_parser_rejects_invalid_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.json"
            # Non-strictly-lower-triangular A
            bad_A = [["0"] * 17 for _ in range(17)]
            bad_A[2][2] = "1/10"
            p.write_text(json.dumps({"A": bad_A, "b": ["0"] * 17}), encoding="utf-8")
            with self.assertRaises(ValueError):
                cert_mod.load_exact_tableau(p)

            # Boolean entry
            bad_b = ["0"] * 17
            bad_b[0] = True
            p.write_text(json.dumps({"A": [["0"] * 17 for _ in range(17)], "b": bad_b}), encoding="utf-8")
            with self.assertRaises(ValueError):
                cert_mod.load_exact_tableau(p)

    def test_cli_text_and_json_output(self) -> None:
        buf_text = io.StringIO()
        with redirect_stdout(buf_text):
            rc_text = cert_mod.main([])
        self.assertEqual(rc_text, 0)
        self.assertIn("CERTIFIED: True", buf_text.getvalue())
        self.assertIn("11256873/1000000", buf_text.getvalue())

        buf_json = io.StringIO()
        with redirect_stdout(buf_json):
            rc_json = cert_mod.main(["--json"])
        self.assertEqual(rc_json, 0)
        parsed = json.loads(buf_json.getvalue())
        self.assertTrue(parsed["certified"])
        self.assertTrue(parsed["all_residuals_zero"])
        self.assertTrue(parsed["ssp_at_r_cert"]["admissible"])
        self.assertFalse(parsed["ssp_at_r_next"]["admissible"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
