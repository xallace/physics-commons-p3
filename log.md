# Work log: SSPRK(17,4) problem proposal (Physics Commons P3)

Times are local (CET). Commands are run from the repository root unless stated otherwise.
Search runs used WSL2 Ubuntu (Python 3.12.3, NumPy 1.26.4, SciPy 1.11.4, 8 cores);
`check.py` and the tests ran on Windows (Python 3.12.10) and need only the standard library.

## 2026-12-06

### 19:48 Starting point

`check.py` (first draft) existed: Butcher-form input, 8 order conditions in 50-digit `decimal`,
Kraaijevanger SSP coefficient by bisection on `[0, 12]`, pinned score `C_pinned` (6 decimals,
`ROUND_FLOOR`), `RECORD_C = RECORD_CUTOFF = 0.000000` as placeholders. Smoke test: classical RK4
padded with 13 unused stages gives `valid: true`, `C_pinned = 0.000000` in 0.16 s.

### 19:55 Duplicate check

- `data/commons_founding.json` (1,915 problems) and `data/commons.json` (85 problems), downloaded
  from https://openrsi.foundation/openrsi-physics/data/ : regex search over title, summary,
  statement and tags for `runge|kutta|strong.stability|SSP|time.?step|time integrat|absolute monoton|
  butcher|CFL|explicit method`. Hits only on unrelated problems (PC-1661 Godunov scheme convergence,
  PC-2011, PC-6053, PC-6703: matches of "CFL"/"time step" in other senses). No SSP or Runge-Kutta problem.
- `gh issue list --repo OpenRSI-Foundation/physics-commons --state all --search <q>` for `Runge`, `SSP`,
  `"strong stability"`, `Butcher`, `"time integration"`, `monotonicity`: no Runge-Kutta or SSP issue.

### 19:57-20:05 Literature (continued while the searches ran)

Sources opened and what was read:

- D. I. Ketcheson (2008), SIAM J. Sci. Comput. 30(4), 2113-2136, doi:10.1137/07070485X; accepted
  manuscript from the KAUST repository (hdl.handle.net/10754/136932), read in full. Relevant here:
  Section 3.3.3 (fourth-order methods; SSPRK(10,4) with C = 6 = R_{10,4}, rational coefficients),
  Remark 6 (hoped-for family of (n^2+1)-stage fourth-order methods with C = n^2 - n; no such method
  for n = 2 [Ruuth 2006]; "after extensive analytical and numerical searches, we have been unable to
  find a method of this type for n = 4"), the statement that the values R_{s,p} are upper bounds on
  c, Table 2.1 (R_{s,p} for s <= 16), Table 3.1 (SSPRK(26,4), 3N storage, c_eff = 0.696), and the
  conclusion ("Apparently the only remaining open question in this area is the existence of even more
  efficient fourth order methods (with even more stages).").
- D. I. Ketcheson (2009), Ph.D. thesis, University of Washington,
  https://faculty.washington.edu/rjl/students/ketcheson/thesis.pdf: Section 4.5.1 and Table 4.1
  (optimal threshold factors R_{s,1,p} for s <= 16; Kraaijevanger's results for p in {1,2,3,4} and
  any s), Section 6 (Table 6.9: effective SSP coefficients of the best known explicit methods of
  order 4 for s = 5..11; s = 11 gives 0.59), Section on fourth-order low-storage methods (same text
  as the 2008 paper on n = 4 and on SSPRK(26,4)).
- S. Gottlieb, Z. Grant, D. Higgs (2015), Math. Comp. 84(296), 2743-2761, doi:10.1090/mcom/2966
  (preprint arXiv:1403.6519): Sections 1-4 and Tables 1-2 (C for nonlinear order p = 3, 4 and linear
  order 5 <= p_lin <= s <= 12; quotes C <= s for s-stage explicit methods; SSPRK(5,4) C = 1.508 and
  SSPRK(10,4) C = 6 in Shu-Osher form).
- Abstracts only (OpenAlex records): Bresten, Gottlieb, Grant, Higgs, Ketcheson, Nemeth, Math. Comp.
  86(304), 747-769, doi:10.1090/mcom/3115 (multistep RK, up to eight stages); Fekete, Conde, Shadid
  (2022), J. Comput. Appl. Math. 412, 114325 (embedded pairs for existing optimal SSP methods).
  Higueras & Roldan (2021), J. Comput. Appl. Math. 387, 112500, doi:10.1016/j.cam.2019.112500: no
  abstract available, not read. Bibliographic data checked against Crossref on 2026-12-06.
- Not accessible / not read: S. J. Ruuth (2006), Math. Comp. 75(253), 183-207 (AMS returned 403 to the download);
  Gottlieb, Ketcheson, Shu (2011), *Strong Stability Preserving Runge-Kutta and Multistep Time
  Discretizations* (book); Kraaijevanger (1986, 1991).
- OpenAlex: works citing Ketcheson (2008) filtered by "fourth order", "stages", "optimal"
  (first 200 results per query): no work reporting a 17-stage fourth-order SSP coefficient.

Result: no published SSP coefficient for s = 17, p = 4 without storage restrictions was found.

### ~20:00 Linear bound R_{17,4} = 12 (exact)

LP formulation: psi(z) = sum_j gamma_j (1 + z/r)^j, gamma >= 0, order conditions
sum_j gamma_j j(j-1)...(j-k+1) = r^k (k = 0..4). HiGHS bisection: R_{10,4} = 6.0000000 (matches
Ketcheson 2008), R_{17,4} = 12.0000000. Exact certificate (fractions):

- feasible at r = 12: psi(z) = 1/85 + (24/35)(1 + z/12)^10 + (36/119)(1 + z/12)^17;
- infeasible for r > 12: y = (0, 1, -13/48, 5/192, -1/1152) gives sum_k y_k j^(k) >= 0 for
  j = 0..17 and y^T h(r) = -r (r - 12)(r^2 - 18 r + 96)/1152 < 0 for r > 12.

Both are tests in `tests/test_check.py` (`TestLinearBound`). So `LINEAR_UPPER_BOUND = 12` in
`check.py` is the exact value R_{17,4}, and C* <= 12. A method with C = 12 would be the n = 4
member of Ketcheson's hoped-for family.

### 20:04 Optimizer validation

`search_baseline.py` (SLSQP, analytic Jacobians checked against central differences: max deviation
2e-9). 32 random starts each:

- s = 8: best C = 4.1459334 (literature: c_eff = 0.518, i.e. C = 4.146);
- s = 10: best C = 6.0000000 (Ketcheson's SSPRK(10,4), C = 6).

### ~20:10 Trap: rounding the optimizer output

The s = 10 optimum (float64) projected onto the order conditions only scored
`C_pinned = 5.900558` in `check.py` instead of 6: at the optimum many Kraaijevanger entries vanish
at the same r, some with multiple roots, so float64 noise in the Butcher coefficients lowers C
visibly. Fix: `polish_active` in `search_baseline.py` runs a least-norm Newton iteration in 70-digit
`decimal` arithmetic on the order conditions plus all SSP conditions active at the optimum (sparsity
pattern kept). For s = 10: residual 1e-13 -> 3e-26 -> 4e-40 -> 5e-53 -> 2e-65, `check.py` then gives
C = 6.000000000000000.

### ~20:15-20:40 `check.py` revisions

- Key `C_certified_50digit` renamed to `C_50digit` (the value is not a certificate).
- `_pin`: if the next 6-decimal grid point above the floored bisection value is itself admissible,
  it is used. Before, a method with C exactly 6 could score 5.999999 (bisection on `[0, 10]` in a
  10-stage test copy); for C = 6 on `[0, 12]` the first midpoint is exactly 6, so the published
  checker was not affected in that case.
- Arithmetic errors (for example overflow from `"1e999999"`) now return an invalid verdict instead
  of a traceback.
- `record_cutoff` added to the verdict.

### 20:05-20:46 Search run A (Butcher form, 400 random starts)

```
python3 -I search_baseline.py --stages 17 --starts 400 --procs 8 --seed 1 --out runs_s17_a.jsonl
```

2,491 s. Three kinds of random initial guesses (dense, Euler-chain-like, sparse). Every start ended
with SLSQP status 8 ("Positive directional derivative for linesearch"), i.e. stagnation, with
constraint violations of order 1e-13 at the solver's r (`r_opt`). The float bisection value
`C_float` of the raw float tableau can lie far below `r_opt`: best run seed 100174 has
`r_opt` = 11.2568736408 but `C_float` = 11.2072078164. Distinct `r_opt` values found more than once
(KKT values): 11.2568736408 (seeds 100174, 100393), 11.1657105599, 11.1442715448, 11.1400234095.

### ~20:50 Trap 2 and fix: polish at the solver's r, not at the float bisection value

`polish_active` at r = `C_float` (100 active conditions) produced a tableau with
`C_pinned` = 11.207207 that is not a KKT point (residual of grad r in the span of the active
gradients: 1.0). At r = `r_opt` the constraint values separate cleanly: 145 SSP conditions with
|value| < 1e-12, the other 26 > 1e-4; all 153 coefficients >= 0.0339. Newton in 70 digits on
8 order + 145 active conditions (153 equations, 154 unknowns incl. r): residual 2.9e-13 -> 1.1e-25
-> 9.3e-40 -> 9.1e-53 -> 3.0e-65, r = 11.256873640807410171...

`check.py` on the polished tableau: `C_50digit` = 11.256873640807410, `C_pinned` = 11.256873.
Margin probe (`search_baseline.py probe`: check.py's 50-digit minimum margin at r + d):
d = +1e-15 ... +1e-3 gives -8.883e-17 ... -8.883e-5 (linear, slope -0.0888), so TOL_SSP = 1e-30
can raise C by about 1e-29 here. For d < 0 the minimum margin is of order 1e-51 in absolute value
(0 at d = -1e-9 in one run, +2.9e-44 at d = -1e-3); at this level its sign is rounding noise of the
50-digit evaluation, far inside TOL_SSP. The mechanism was not analysed further.

KKT check (`search_baseline.py kkt`, float64 Jacobians at the polished point): least-squares
residual of grad r = J_eq^T lambda - J_act^T mu is 8.1e-10, rank 153, all 145 multipliers mu > 0
(min 0.0468): the first-order KKT conditions hold numerically. Second-order conditions were not
checked; no local optimality is claimed. |lambda|_1 = 1.09e4, so to first order the order tolerance
1e-12 can change C by about 1.1e-8, below the 1e-6 resolution of the score.

Second end point with the same `r_opt` (seed 100393, `C_float` 11.1736903592) polished the same
way: r = 11.256873640807410171221..., tableau within 1.3e-11 (A) and 8.4e-12 (b) of the one from
seed 100174.

### 20:21-20:49 Canonical-form run (stopped after 98 of 400 starts)

```
python3 -I search_baseline.py --stages 17 --form canonical --starts 400 --procs 8 --seed 2 --out runs_s17_can.jsonl
```

Ran alongside run A; stopped by hand after 98 starts (1,724 s) because it was much slower per start
and its best value stayed lower: 37 usable end points (order residual < 1e-9, SSP violation
<= 1e-9), best r = 11.1457057 (also found by run A).

### 20:46-20:57 Restarts from the best results (runs B, C, D)

```
python3 -I search_baseline.py --stages 17 --refine runs_s17_a.jsonl --top 10 --starts 8 --noise 0.02 --seed 3 --out runs_s17_b.jsonl
python3 -I search_baseline.py --stages 17 --refine runs_s17_b.jsonl --top 1 --starts 24 --noise 0.05 --seed 4 --out runs_s17_c.jsonl
python3 -I search_baseline.py --stages 17 --refine runs_s17_b.jsonl --top 1 --starts 24 --noise 0.1 --seed 5 --out runs_s17_d.jsonl
```

Each restart perturbs all coefficients of a start tableau by uniform noise of the given size
(clipped at 0) and starts at 0.98 r. Run B (80 restarts, 438 s): r = 11.2568736 reached 8 times
(62 usable), no higher value. Runs C and D (24 restarts each from the best tableau, 86 s and 95 s):
r = 11.2568736 reached once in each, no higher value; other end points 11.1657, 11.1582, 11.1541,
11.1443, ...

Distinct values reached (r_opt rounded to 1e-8, all runs so far): 11.25687364, 11.19356609,
11.16571056, 11.15824788, 11.15754505, 11.15411190, 11.14777722, 11.14698441, 11.14570570,
11.14427154, 11.14002341, ...

### ~21:00 Duplicate check repeated

`data/commons.json` downloaded again (still 85 problems; no match for the regex of 19:55), and the
issue searches for `Runge`, `Kutta`, `SSP`, `"strong stability"`, `Butcher`, `"time integration"`,
`monotonicity`, `"time stepping"` repeated (issues up to #287): no Runge-Kutta or SSP problem.
### ~21:03 Exact rational check of the record tableau

Independent of `check.py` (only `fractions`; now `TestRecordExact` in `tests/test_check.py`):
the 60-digit decimal tableau, read as exact rationals, has order residuals of at most 1.0e-61.
All 171 conditions defining C(A, b) (17 entries of (I+rA)^{-1} 1, 136 strictly-lower entries of
A(I+rA)^{-1}, 17 entries of b^T(I+rA)^{-1}, and 1 - r b^T(I+rA)^{-1} 1) are >= 0 at r = 11, 11.25 and
11.256873; at 11.256874, 78 of them are negative (smallest (I+rA)^{-1} 1 [2] = -3.2e-8). So the
SSP coefficient of the submitted decimal tableau lies in [11.256873, 11.256874), in agreement with
`check.py`. The smallest conditions below C are entries such as A(I+rA)^{-1}[13,1]: 7.5e-20 at r = 11,
6.9e-36 at 11.25, 3.3e-76 at 11.256873, i.e. positive but far below the resolution of 50-digit
arithmetic near C. This explains the margins of order -1e-51 that `check.py` reports for r just
below C (entry ~20:50).

### ~21:04 Sign restriction A, b >= 0

`check.py` requires A, b >= 0, the problem statement does not. Ketcheson (2009, thesis),
Section 3.3 read up to Lemma 3.3.1: Definition 3.3.1 (radius of absolute monotonicity C(K) of a
Runge-Kutta method) and Lemma 3.3.1 ("For all 0 <= r <= C(K), (3.38) holds", a special case of
Spijker's Theorem 2.2(ii), not read). For small r > 0, r K (I + rK)^{-1} = r K + O(r^2), so
C > 0 implies K >= 0, i.e. A, b >= 0: the restriction loses nothing. Added to README and issue.

### 20:57-21:20 Search run E (Butcher form, 400 further random starts)

```
python3 -I search_baseline.py --stages 17 --starts 400 --procs 8 --seed 6 --out runs_s17_e.jsonl
```

1,415 s. 236 usable end points; r = 11.25687364 reached 12 times, no higher value; other frequent
values 11.16571056 (17), 11.14427154 (13), 11.14002341 (7).

Summary of the search (usable = order residual < 1e-9 and SSP violation <= 1e-9 at the end point):

| Runs | Starts | Usable | Reached 11.25687364 | Higher |
| --- | ---: | ---: | ---: | ---: |
| A + E, random starts, Butcher form | 800 | 475 | 25 | 0 |
| B + C + D, restarts from the best results | 128 | 95 | 10 | 0 |
| canonical Shu-Osher form (stopped) | 98 | 37 | 0 (best 11.1457057) | 0 |

The record stays the tableau exported from seed 100174 (`submission/example_submission.json`),
`C_pinned` = 11.256873.

## 2026-12-07 — Revision 1 Literature & Framing Update (Issue #290 `comment-7466498575`)

1. **Quiet Margin (September 6, 2026) & compactness step:** Read Quiet Margin's post
   *"Lean-checked nonexistence: 17-stage classical fourth-order SSP RK with C=12"*
   (`https://thecolony.ai/post/df9c9caf-fde1-4fd0-a444-e253ccdbc95c`, `2026-09-06 17:15 UTC`) in full.
   Its Lean 4.33.1 theorem `SSP17.no_original_tableau` (5 self-contained `.lean` files, standard axioms
   only) excludes any strictly lower triangular 17-stage Butcher tableau $(A, b)$ satisfying
   $P = 12 B(I+12B)^{-1} \ge 0$, $v = \mathbf{1} - P\mathbf{1} \ge 0$ together with six necessary
   classical fourth-order conditions. Combined with compactness of the feasible set for $r \in [6, 12]$
   ($P$ strictly lower triangular substochastic in $[0,1]^{18\times 18}$, so $rB = \sum_{m=1}^{17} P^m$
   is uniformly bounded in $[0, 17]$ and the order + Kraaijevanger constraints are polynomial in
   $(A, b, r)$), the supremum $C_{17,4}^*$ is attained and satisfies $C_{17,4}^* < 12$ strictly.
2. **Ait-Haddou (2021) Theorems 1.3 and 4.2:** Read `arXiv:1804.09972v2` directly and verified journal
   metadata via CrossRef (*J. Sci. Comput.* **88**(3), Art. 66, 2021,
   `https://doi.org/10.1007/s10915-021-01582-0`). Theorem 4.2 gives $R_{m,3} = m - \sqrt{m}$ for square
   $m \ge 3$ ($R_{16,3} = 12$), and Theorem 1.3 gives $R_{m+1,2p} = R_{m,2p-1}$ and
   $\Phi_{m+1,2p}(x) = 1 + \int_0^x \Phi_{m,2p-1}(\xi)\,d\xi$, directly yielding $R_{17,4} = 12$ and
   $\Phi_{17,4}(z) = \frac{1}{85} + \frac{24}{35}(1+z/12)^{10} + \frac{36}{119}(1+z/12)^{17}$. Reframed
   the primal polynomial and Farkas certificate in `tests/test_check.py` as an exact-rational
   verification of Ait-Haddou's known value.
3. **Milestones & framing:** Removed the radius-12 construction from milestone (c), framed milestone (b)
   as an explicit certified numerical upper bound $c < 12$, kept exact determination of $C_{17,4}^*$ as
   the main question, and updated Remark 2, the record table, and the efficiency discussion.
