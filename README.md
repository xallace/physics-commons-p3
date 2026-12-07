# SSPRK(17,4): the largest SSP coefficient of 17-stage, fourth-order explicit Runge–Kutta methods

Materials for a problem proposal to [OpenRSI Physics Commons](https://github.com/OpenRSI-Foundation/physics-commons).

**Problem.** Among all explicit Runge–Kutta methods with 17 stages and classical order 4, find the
largest strong-stability-preserving (SSP) coefficient $C_{17,4}^{\ast}$.

**Known.** The linear threshold upper bound is $R_{17,4} = 12$ (exact effective ceiling
$C_{\mathrm{eff}} = 12/17 \approx 0.705882$), established analytically by Ait-Haddou (2021,
`arXiv:1804.09972v2`, Theorems 1.3 and 4.2: $R_{m,3} = m - \sqrt{m}$ for square $m \ge 3$ and
$R_{m+1,2p} = R_{m,2p-1}$, giving $R_{17,4} = R_{16,3} = 12$; verified independently in exact
rational arithmetic by the primal polynomial and Farkas certificate in `tests/test_check.py`).
Ketcheson (2008, Remark 6) asked whether the $(n^2+1)$-stage fourth-order family with $C = n^2 - n$
continues from $n = 3$ (SSPRK(10,4), $C = 6$) to $n = 4$ ($17$ stages, $C = 12$). Quiet Margin's
September 6, 2026 Lean 4 proof (theorem `SSP17.no_original_tableau`) excludes $C(A, b) = 12$ for
every 17-stage classical fourth-order explicit Runge–Kutta tableau. Combined with compactness of the
basic closed semialgebraic feasible set in $(A, b, r) \in \mathbb{R}^{154}$ (for $r \in [6, 12]$,
$P = rB(I+rB)^{-1}$ is strictly lower triangular substochastic in $[0,1]^{18\times 18}$ and
$rB = \sum_{m=1}^{17} P^m$ is uniformly bounded), the supremum $C_{17,4}^{\ast}$ is attained and
satisfies $C_{17,4}^{\ast} < 12$. Moreover, applying Theorem 1 of Jeronimo, Perrucci & Tsigaridas
(2013) to $g(A, b, r) = 12 - r$ on this compact basic closed semialgebraic set ($n = 154$, $m = 181$,
even degree bound $d = 34$, coefficient bound $H = 24$, $\tilde{H} = \max\{H, 2n + 2m\} = 670$)
already implies an explicit—though astronomically small (double-exponentially tiny,
$< 10^{-10^{284}}$)—positive gap $12 - C_{17,4}^{\ast} > 0$ (and shows $C_{17,4}^{\ast}$ is a real
algebraic number). Determining the exact nonlinear optimum $C_{17,4}^{\ast}$—and proving a
nontrivial, independently checkable upper bound $C_{17,4}^{\ast} \le 11.999$ (first upper-bound
milestone on the $10^{-3}$ scale, with further improvements of at least $10^{-3}$)—remains open.

**Numerical benchmark and exact rational lower-bound certificate (this repository).**

- **Numerical benchmark (`submission/example_submission.json`).** Found by the multistart local
  search in `search_baseline.py` and refined in 70-digit arithmetic, this 60-significant-digit
  decimal tableau achieves the pinned numerical score $C_{\mathrm{pinned}} = 11.256873$
  ($C_{\mathrm{eff}} = C/17 = 0.662169$) under `check.py` (`TOL_ORDER = 1e-12`, `TOL_SSP = 1e-30`;
  output stored in `record_verdict.json`). At the refined tableau the first-order KKT conditions of
  the maximization hold numerically; second-order conditions were not checked. No local or global
  optimality is claimed.
- **Exact rational lower-bound certificate (`certify_lower_bound.py`, `tests/test_exact_certificate.py`).**
  Independently of `check.py`'s tolerances, `certify_lower_bound.py` parses $A$ and $b_{\mathrm{orig}}$
  from `submission/example_submission.json` into exact `fractions.Fraction` arithmetic (zero floats),
  fixes $b_j = b_{\mathrm{orig},j}$ for $j \notin I = \{2, 4, 6, 8, 10, 12, 14, 16\}$ (0-indexed), and
  solves the nonsingular $8 \times 8$ exact Butcher order-4 linear system for $b_I$ by exact rational
  Gauss–Jordan elimination. The resulting exact rational tableau $(A_{\mathrm{rat}}, b_{\mathrm{rat}})$
  satisfies $\max_j |b_{\mathrm{rat},j} - b_{\mathrm{orig},j}| \approx 4.06 \times 10^{-58}$ (at
  index $10$), $A_{\mathrm{rat}} \ge 0$ strictly lower triangular, $b_{\mathrm{rat}} > 0$ entrywise
  ($\min_j b_{\mathrm{rat},j} = b_{\mathrm{rat},12} \approx 3.39 \times 10^{-2}$), all 8 fourth-order
  Butcher residuals literally equal to `Fraction(0)`, and all 171 Kraaijevanger / Ferracina–Spijker
  SSP inequalities strictly $> 0$ at $r = \frac{11256873}{1000000} = 11.256873$ (while 78 of 171 are
  strictly $< 0$ at $r = \frac{11256874}{1000000} = 11.256874$). This proves with zero tolerance that
  $C_{17,4}^{\ast} \ge \frac{11256873}{1000000} = 11.256873$.
- **Efficiency comparison with SSPRK(10,4).** Relative to Ketcheson's 10-stage SSPRK(10,4)
  ($C = 6$, $C_{\mathrm{eff}} = 6/10 = 0.600000$), the certified 17-stage lower bound
  $C_{17,4}^{\ast} \ge \frac{11256873}{1000000} = 11.256873$ ($C_{\mathrm{eff}} = \frac{11256873}{17000000} = 0.662169$)
  delivers roughly 10.4% larger **allowable SSP step size per derivative evaluation**, corresponding
  to about 9.4% fewer derivative evaluations per unit simulation time in **SSP-limited runs with
  comparable per-stage costs** (while lying strictly below the exact linear effective ceiling
  $12/17 \approx 0.705882$).

| Method (17 stages, order 4) | $C$ / $C_{\mathrm{pinned}}$ | $C_{\mathrm{eff}} = C/17$ |
| --- | :---: | :---: |
| Classical RK4, padded with 13 unused stages | 0.000000 | 0.000000 |
| Ketcheson's SSPRK(10,4), padded with 7 unused stages (unpadded 10-stage $C_{\mathrm{eff}} = 6/10 = 0.600000$) | 6.000000 | $6/17 \approx 0.352941$ |
| **Numerical benchmark, `submission/example_submission.json` (`check.py` pinned score)** | **11.256873** | **0.662169** |
| **Exact rational lower-bound certificate (`certify_lower_bound.py`, zero tolerance)** | **$\ge 11256873/1000000 = 11.256873$** | **$\ge 0.662169$** |
| Linear threshold $R_{17,4}$ (strict upper bound; $C = 12$ excluded by Quiet Margin 2026, so $C_{17,4}^{\ast} < 12$) | $< 12$ | $< 12/17 \approx 0.705882$ |

## Files

| File | Content |
| --- | --- |
| `check.py` | Numerical benchmark checker (Python 3, standard library only; tested with 3.12/3.13). Validates the tableau, checks the 8 order conditions (50-digit `decimal`, tolerance $10^{-12}$), and computes the pinned numerical score $C_{\mathrm{pinned}}$. |
| `submission/example_submission.json` | Numerical benchmark tableau $(A, b)$ as decimal strings (60 significant digits). |
| `record_verdict.json` | Output of `check.py` on the numerical benchmark tableau. |
| `certify_lower_bound.py` | Standalone, stdlib-only exact rational certificate (`fractions.Fraction`, zero floats, zero tolerance). Solves the exact 8-weight Butcher correction on $I = \{2, 4, 6, 8, 10, 12, 14, 16\}$ and proves $C_{17,4}^{\ast} \ge 11256873/1000000 = 11.256873$ (and failure at $11256874/1000000$). |
| `search_baseline.py` | The search that produced the numerical benchmark (NumPy, SciPy): multistart SLSQP, restarts from the best results, and the high-precision export. |
| `tests/test_check.py` | 19 tests for `check.py`: invalid inputs, order conditions, SSPRK(10,4) scores exactly 6, exact rational verification of Ait-Haddou's linear threshold $R_{17,4} = 12$, record consistency, and an exact rational bracket of the benchmark tableau's SSP coefficient in $[C_{\mathrm{pinned}}, C_{\mathrm{pinned}} + 10^{-6})$. |
| `tests/test_exact_certificate.py` | 9 tests for `certify_lower_bound.py`: exact `Fraction` parsing, Butcher system parity with `check.py`, literal `Fraction(0)` order residuals, exact $(I+rA)X = I$, exact SSP admissibility at $11256873/1000000$ and failure at $11256874/1000000$, AST no-float check, and CLI output. |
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

$C_{\mathrm{pinned}}$ is a numerical benchmark score of the submitted decimal coefficients under
these tolerances, not an exact certificate; the exact rational lower-bound proof
$C_{17,4}^{\ast} \ge \frac{11256873}{1000000} = 11.256873$ is carried out separately by
`certify_lower_bound.py` with zero tolerance. A submission sets a new numerical record if
$C_{\mathrm{pinned}} > 11.256873$ (`record_cutoff`, the same value as `RECORD_C`), that is, by at
least $10^{-6}$ at 6 decimals. Independently checkable rigorous upper bounds
$C_{17,4}^{\ast} \le 11.999$ (and further improvements of at least $10^{-3}$) and exact-value proofs
for $C_{17,4}^{\ast}$ are not checked by `check.py`; they need an independently checkable
mathematical proof (analytic, or formal in Lean 4) for the exact algebraic problem without rounding
tolerances.

Precision matters: at an optimum many of Kraaijevanger's conditions are active at the same $r$, some
with multiple roots, so rounding the Butcher coefficients to float64 can lower the score noticeably
(log, ~20:10). Submit coefficients with enough digits; `search_baseline.py export` writes 60.

## Reproduce

```bash
python3 -I check.py submission/example_submission.json      # numerical benchmark verdict = record_verdict.json
python3 -I certify_lower_bound.py                           # exact rational certificate: C*_{17,4} >= 11256873/1000000
python3 -I -m unittest discover -s tests -v                 # 28 tests (19 checker + 9 exact certificate), stdlib only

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
method of the search, not necessarily the same tableau bit for bit. The numerical benchmark tableau
itself is fixed in `submission/example_submission.json`, and `certify_lower_bound.py` deterministically
derives and certifies the exact rational tableau from it.

## Sources

- D. I. Ketcheson (2008), *Highly efficient strong stability-preserving Runge–Kutta methods with
  low-storage implementations*, SIAM J. Sci. Comput. 30(4), 2113–2136,
  https://doi.org/10.1137/07070485X (accepted manuscript: http://hdl.handle.net/10754/136932; read in full).
- D. I. Ketcheson (2009), *High order strong stability preserving time integrators and numerical wave
  propagation methods for hyperbolic PDEs*, Ph.D. thesis, University of Washington,
  https://faculty.washington.edu/rjl/students/ketcheson/thesis.pdf (Section 3.3 up to Lemma 3.3.1,
  Sections 4.5 and 6 read).
- G. Jeronimo, D. Perrucci, and E. Tsigaridas (2013), *On the minimum of a polynomial function on a
  basic closed semialgebraic set and applications*, SIAM J. Optim. 23(1), 241–255,
  https://doi.org/10.1137/110857751 (author manuscript HAL `hal-00776280v2`:
  https://inria.hal.science/hal-00776280v2/document; Abstract, Section 1 including Theorem 1, and
  Section 2.4 Theorem 14 read directly).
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
