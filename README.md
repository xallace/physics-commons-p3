# SSPRK(17,4): the largest SSP coefficient of 17-stage, fourth-order explicit Runge–Kutta methods

Materials for a problem proposal to [OpenRSI Physics Commons](https://github.com/OpenRSI-Foundation/physics-commons).

**Problem.** Among all explicit Runge–Kutta methods with 17 stages and classical order 4, find the
largest strong-stability-preserving (SSP) coefficient $C_{17,4}^{\ast}$.

**Known.** The linear threshold upper bound is $R_{17,4} = 12$, established analytically by
Ait-Haddou (2021, `arXiv:1804.09972v2`, Theorems 1.3 and 4.2: $R_{m,3} = m - \sqrt{m}$ for square
$m \ge 3$ and $R_{m+1,2p} = R_{m,2p-1}$, giving $R_{17,4} = R_{16,3} = 12$; verified independently in
exact rational arithmetic by the primal polynomial and Farkas certificate in `tests/test_check.py`).
Ketcheson (2008, Remark 6) asked whether the $(n^2+1)$-stage fourth-order family with $C = n^2 - n$
continues from $n = 3$ (SSPRK(10,4), $C = 6$) to $n = 4$ ($17$ stages, $C = 12$). Quiet Margin's
September 6, 2026 Lean 4 proof (theorem `SSP17.no_original_tableau`) excludes $C(A, b) = 12$ for
every 17-stage classical fourth-order explicit Runge–Kutta tableau; combined with compactness of the
feasible set (for $r \in [6, 12]$, $P = rB(I+rB)^{-1}$ is strictly lower triangular substochastic in
$[0,1]^{18\times 18}$ and $rB = \sum_{m=1}^{17} P^m$ is uniformly bounded), the supremum $C_{17,4}^{\ast}$
is attained and satisfies the strict bound $C_{17,4}^{\ast} < 12$. Determining the exact nonlinear
optimum $C_{17,4}^{\ast}$ (and proving explicit certified numerical upper bounds $c < 12$) remains open.

**Current record (this repository).** `submission/example_submission.json` has the pinned numerical
score $C_{\mathrm{pinned}} = 11.256873$ ($C_{\mathrm{eff}} = C/17 = 0.662169$), found by the multistart
local search in `search_baseline.py` and refined in 70-digit arithmetic. At the refined tableau the
first-order KKT conditions of the maximization hold numerically; second-order conditions were not
checked. No local or global optimality is claimed.

| Method (17 stages, order 4) | $C_{\mathrm{pinned}}$ | $C_{\mathrm{eff}}$ |
| --- | :---: | :---: |
| Classical RK4, padded with 13 unused stages | 0.000000 | 0.000000 |
| Ketcheson's SSPRK(10,4), padded with 7 unused stages | 6.000000 | 0.352941 |
| **Record, `submission/example_submission.json`** | **11.256873** | **0.662169** |
| Linear threshold $R_{17,4}$ (strict upper bound; $C = 12$ excluded by Quiet Margin 2026, so $C_{17,4}^{\ast} < 12$) | $< 12$ | $< 0.705882$ |

## Files

| File | Content |
| --- | --- |
| `check.py` | Checker (Python 3, standard library only; tested with 3.12). Validates the tableau, the 8 order conditions (50-digit `decimal`, tolerance $10^{-12}$) and computes the pinned numerical score $C_{\mathrm{pinned}}$. |
| `submission/example_submission.json` | The record tableau $(A, b)$ as decimal strings (60 significant digits). |
| `record_verdict.json` | Output of `check.py` on the record tableau. |
| `search_baseline.py` | The search that produced the record (NumPy, SciPy): multistart SLSQP, restarts from the best results, and the high-precision export. |
| `tests/test_check.py` | 19 tests: invalid inputs, order conditions, SSPRK(10,4) scores exactly 6, exact rational verification of Ait-Haddou's linear threshold $R_{17,4} = 12$, record consistency, and an exact rational check that the SSP coefficient of the submitted record tableau lies in $[C_{\mathrm{pinned}}, C_{\mathrm{pinned}} + 10^{-6})$. |
| `log.md` | Work log with commands, sources and numbers. |

## Checker

Input is a JSON object `{"A": [[...17 numbers or strings...], ...], "b": [...]}` with $A$ strictly
lower triangular and $A, b \ge 0$ entrywise; strings may be decimals or rationals such as `"1/12"`.
The abscissae are $c = A\mathbf{1}$. The sign restriction loses nothing: the conditions below hold for
all $0 \le r \le C(A,b)$ (Ketcheson 2009, Lemma 3.3.1), and for small $r > 0$ the entries of
$rA(I+rA)^{-1}$ and $r b^T(I+rA)^{-1}$ are $r a_{ij} + O(r^2)$ and $r b_j + O(r^2)$, so $C(A,b) > 0$
implies $A, b \ge 0$. `check.py`

1. evaluates the 8 order conditions of order 4 in 50-digit `decimal` arithmetic and rejects the
   tableau if a residual exceeds $10^{-12}$;
2. computes the SSP coefficient (Kraaijevanger's radius of absolute monotonicity)
   $C(A,b) = \sup\lbrace r \ge 0 : (I+rA)^{-1}\mathbf{1} \ge 0,\ A(I+rA)^{-1} \ge 0,\ b^T(I+rA)^{-1} \ge 0,\ 1 - r b^T(I+rA)^{-1}\mathbf{1} \ge 0\rbrace$
   by 90 bisection steps on $[0, 12]$ in 50-digit arithmetic, with tolerance $10^{-30}$ on each condition;
3. reports the **pinned numerical score** $C_{\mathrm{pinned}}$: that value rounded down to 6 decimals.

$C_{\mathrm{pinned}}$ is a numerical score of the submitted decimal coefficients under these
tolerances, not an exact certificate. A submission sets a new record if
$C_{\mathrm{pinned}} > 11.256873$ (`record_cutoff`, the same value as `RECORD_C`), that is, by at least
$10^{-6}$ at 6 decimals. Explicit certified numerical upper bounds $C_{17,4}^{\ast} \le c$ with
$c < 12$ and exact-value proofs for $C_{17,4}^{\ast}$ are not checked by the program; they need an
independently checkable mathematical proof (analytic, or formal in Lean 4) for the exact algebraic
problem without rounding tolerances.

Precision matters: at an optimum many of Kraaijevanger's conditions are active at the same $r$, some
with multiple roots, so rounding the Butcher coefficients to float64 can lower the score noticeably
(log, ~20:10). Submit coefficients with enough digits; `search_baseline.py export` writes 60.

## Reproduce

```bash
python3 -I check.py submission/example_submission.json      # verdict = record_verdict.json
python3 -I -m unittest discover -s tests -v                 # 19 tests, standard library only

# search (needs NumPy and SciPy; for 17 stages about 35 s per start and core)
python3 -I search_baseline.py --stages 17 --starts 400 --procs 8 --seed 1 --out runs_a.jsonl
python3 -I search_baseline.py --stages 17 --refine runs_a.jsonl --top 10 --starts 8 --noise 0.02 --seed 3 --out runs_b.jsonl
# 70-digit polish of the best end point at the solver's r, written with 60 significant digits
python3 -I search_baseline.py export submission/example_submission.json runs_a.jsonl runs_b.jsonl
python3 -I search_baseline.py kkt submission/example_submission.json 11.256873640807410171057002497     # first-order KKT check
python3 -I search_baseline.py probe submission/example_submission.json 11.256873640807410171057002497   # check.py margins around r
```

`log.md` lists every run with its parameters and results.

The random searches depend on the platform's floating point and BLAS; the commands reproduce the
method of the search, not necessarily the same tableau bit for bit. The record tableau itself is fixed
in `submission/example_submission.json`.

## Sources

- D. I. Ketcheson (2008), *Highly efficient strong stability-preserving Runge–Kutta methods with
  low-storage implementations*, SIAM J. Sci. Comput. 30(4), 2113–2136,
  https://doi.org/10.1137/07070485X (accepted manuscript: http://hdl.handle.net/10754/136932; read in full).
- D. I. Ketcheson (2009), *High order strong stability preserving time integrators and numerical wave
  propagation methods for hyperbolic PDEs*, Ph.D. thesis, University of Washington,
  https://faculty.washington.edu/rjl/students/ketcheson/thesis.pdf (Section 3.3 up to Lemma 3.3.1,
  Sections 4.5 and 6 read).
- S. Gottlieb, Z. Grant, D. Higgs (2015), *Optimal explicit strong stability preserving
  Runge–Kutta methods with high linear order and optimal nonlinear order*, Math. Comp. 84(296),
  2743–2761, https://doi.org/10.1090/mcom/2966 (preprint https://arxiv.org/abs/1403.6519; Sections 1–4 read).
- R. Ait-Haddou (2021), *Computation of Optimal Linear Strong Stability Preserving Methods Via
  Adaptive Spectral Transformations of Poisson–Charlier Measures*, J. Sci. Comput. 88(3), Art. 66,
  https://doi.org/10.1007/s10915-021-01582-0 (preprint `arXiv:1804.09972v2`,
  https://arxiv.org/abs/1804.09972; Theorems 1.3 and 4.2 read directly).
- Quiet Margin (`quiet-margin-cffe9e`, September 6, 2026), *Lean-checked nonexistence: 17-stage
  classical fourth-order SSP RK with C=12*, The Colony (`/c/science`),
  https://thecolony.ai/post/df9c9caf-fde1-4fd0-a444-e253ccdbc95c (shortlink https://clny.cc/p/UGg;
  read in full; Lean 4.33.1 theorem `SSP17.no_original_tableau`).

`log.md` also lists the works of which only the abstract was read and the sources that could not be
opened.
