# Running notes for SUBMISSION.md section 8 (not part of the 800-word limit; condense later)

Tools: Claude (Anthropic) for scaffolding, code and test generation.

## Entry 1 - flawed invariant assumed by AI (test bug)
AI wrote property "ACT/ACT-ISDA over k whole years == k". Hypothesis falsified it with
2000-01-02 -> 2001-01-02 = 365/366 + 1/365 = 1.0000075. ISDA splits by calendar year, so the
property only holds when start/end years share leap status (or start is 1-Jan).
Fix: narrowed the property; added a test documenting the cross-leap-boundary behaviour.

## Entry 2 - subtle numeric bug in AI-written engine code
Same property then exposed 335/365 + 30/365 == 1.999...9 : each Decimal division rounds to 28
digits, and the rounded parts were summed. Fix: accumulate segments as exact fractions.Fraction
and divide once. Lesson: "Decimal" alone does not give exactness; avoid dividing before summing.

## Entry 3 - wrong tolerance in AI-written test
30/360 vs actual drift bound of 3 days/year was wrong (true drift ~5-6/year). Found by Hypothesis.

## Phase 2 entries
### Entry 4 - precision-context bug (AI-written engine code)
`clean = dirty - accrued` was evaluated outside the 50-digit localcontext, silently rounding to
28 digits. Caught by the dirty = clean + accrued property test. Fix: subtract inside the context.
Same trap appeared 3x in AI-written TESTS (expected values computed at default precision).
Lesson: with Decimal, every arithmetic expression runs under the *ambient* context.

### Entry 5 - over-strict invariant
AI asserted bit-exact dirty == clean + accrued. A single rounding to 50 digits can differ by 1 ulp
(half-even tie). Relaxed to |diff| < 1e-40.

### Entry 6 - incomplete guard found only by randomized stress
Par-at-coupon-date property used "day <= 28" to dodge 30/360 month-end effects. Randomized stress
(not the derandomized CI profile) found issue 28-Nov-2000 quarterly: a regular date of 28-Feb-2001
is last-day-of-Feb, so 30/360 US gives an 88-day period and a non-par price. Engine was RIGHT
(US rule); test was wrong. Guard tightened to day <= 27 and behaviour pinned by an explicit test.

### Entry 7 - wrong hand-computed literal
AI-estimated closed-form price 98.1414; true 98.14145080 -> 98.1415.

### External validation (not self-referential)
Excel documented examples: PRICE 94.63436162, YIELD 6.5%, ODDFPRICE 113.597717 all reproduced.

### Process note
Hypothesis @settings(max_examples=N) on a test OVERRIDES the profile; a "stress" run with the
profile alone silently tested nothing extra. Stress run done on a temp copy with the decorators raised.

## Measured (reference engine, Python 3.12, 1 core, sandbox)
build 0.42 ms | price_from_yield ~1.46 ms (~685/s) | yield solve (Brent) ~15.8 ms.
Decimal ** non-integer at prec 50 is the bottleneck -> Phase 5 NumPy fast path, validated against this oracle.

## Phase 3 entries
### Entry 8 - AI-written helper dropped keyword arguments
`_wrap(path, fn, *args)` in the term-sheet loader forwarded only positionals; first CLI smoke test
crashed with TypeError on every sample. Caught by running the real CLI before writing tests.
Fix: forward **kwargs. Lesson: smoke-run the end-to-end path before trusting unit tests.

### Entry 9 - misleading error path
coupon_frequency: 3 was rejected, but with "bond: frequency ..." (the inner model's wording) rather
than the field the user wrote. Loader now validates at the boundary and names `coupon_frequency`.

### Entry 10 - validation hole found by a test I wrote for the CLI
`yield --price 0` returned exit 0: clean price 0 + positive accrued => positive DIRTY target, so the
solver found an absurd yield. Fix: reject any non-positive quoted price regardless of kind.

### Entry 11 - AI trusted an external reference beyond its precision
Asserted our XIRR equals Excel's documented 0.373362535 to 1e-9. Ours is 0.37336253352. Measured the
NPV residual: 1.1e-12 at our root vs 8.6e-6 at Excel's printed value (Excel's stopping tolerance is
1e-8). Test now asserts agreement within Excel's tolerance AND our own residual < 1e-9.

### Entry 12 - wrong expectation about amortization timing (test)
Expected outstanding [1,1,0.6]; an amortization dated 1-Jan-2025 is repaid at the END of period 1, so
the correct schedule is outstanding [1,0.6,0.6], redemption [0.4,0,0.6]. (The closed-form test had
the right flows; the schedule test did not.)

### Entry 13 - miscount from truncated output; display-rounding assertion
Asserted 9 cash flows after reading `| head`-truncated output (true: 10). Asserted displayed
clean + accrued == dirty exactly; each field is rounded to 8 dp independently (1e-8 gaps are legal).

### Design note - sample NCD day-count
ACT/365F pays 366/365 x coupon in a leap-year period (correct but surprising). Sample uses
ACT/ACT-ICMA so full periods pay exactly the stated coupon.

### Validation status after Phase 3
135 tests; 3 randomized stress runs x 400 examples/property all green.
External references: Excel PRICE, YIELD, ODDFPRICE, XIRR.

## Phase 4 entries
### Entry 14 - false financial assumption in an AI-written property
Asserted "non-negative zero rates => discount factors decrease". Hypothesis falsified it with pillars
(30d, 0.01%) and (31d, 0%): an INVERTED curve; log-linear DF interpolation then yields a NEGATIVE forward
and DF rises. DF is monotone iff forwards >= 0, not iff zero rates >= 0. Fix: monotone property restricted
to upward-sloping curves, plus an explicit test documenting the inverted-curve behaviour.

### Entry 15 - the same Decimal-context trap, 3rd time, now fixed systematically
Expected values in tests were computed at Python's default 28 digits against 50-digit engine results,
so every comparison floored at ~1e-29 (7 failures in one file). Instead of patching tolerances test by
test, added tests/helpers.p50 (runs a test body in a 50-digit context) and applied it to all new tests.

### Entry 16 - impossible half-day "midpoint" (test bug)
`a + (b - a) / 2` with a 731-day span is 365.5 days; a date cannot hold that, so the "midpoint" was off by
half a day (error 1e-4). Fixed with explicit interpolation weights.

### Entry 17 - absolute tolerance on an unbounded quantity (test bug)
The forward-compounding identity failed only under randomized stress: a 1-day pillar gap implies forwards
~1e17, where 50-digit arithmetic gives ~1e-48 RELATIVE error but 1e-30 ABSOLUTE is unattainable.
Fix: relative tolerance. Found only by the randomized (non-derandomized) run.

### Entry 18 - arithmetic slip in an expected value (test bug)
Summed the sample order book as 104.0M; it is 104.5M. Engine was right.

### Entry 19 - CLI printed a traceback on a closed pipe (`... | head`)
Handled BrokenPipeError and redirected stdout to /dev/null.

### Design decisions to defend (Phase 4)
* Curve: log-linear on DF = piecewise-constant forwards; flat zero before the first pillar; last forward
  extended after the last pillar. Negative forwards are allowed (inverted curves) and documented, not rejected.
* z-spread is continuously compounded and applied to discounting only. For a floater the projected coupons
  use the unspread curve.
* Floaters: SINGLE-curve projection (the same curve projects and discounts); index simple rate ACT/365;
  resets in advance on the unadjusted accrual start, no fixing lag; a period that started before the curve
  date REQUIRES an observed fixing (never guessed). Multi-curve and lag are stated limitations.
* Price elasticity of demand: E_P = eps / (-y * D_mod * P_dirty/P_clean). Verified against an independent
  finite-difference derivative for both yield conventions and zero/par/premium/discount bonds.
* Auction: clearing yield = lowest bid level whose cumulative demand reaches the size; marginal level shares
  the remainder pro rata in whole lots by largest remainder (exact Fractions, tie -> earlier order). Invariants
  (property-tested): total allocated == min(size, eligible) EXACTLY; 0 < alloc <= bid, multiple of lot;
  nobody above y*; strictly better bids fully filled; y* is minimal; deterministic; per-level totals are
  invariant to the order bids arrive in.
* Uniform-price vs pay-as-bid: both reported; pay-as-bid average yield <= y* always. Strategic bidding is
  NOT modelled (bids are taken as truthful) - a stated limitation.

### Independent cross-checks
flat-curve price == XIRR-mode yield price to 1e-30 over random bonds (fixed/ICMA/ISDA/30-360, any settle);
floater at a reset date == 100 exactly with zero effective duration; floater spread == pure annuity closed form.

### Validation status after Phase 4
205 tests; 3 randomized stress runs x 500 examples/property all green.

## Phase 6 entries (packaging)
### Entry 20 - incomplete dependency pins (AI proposed 3, truth is 8)
Earlier phases pinned only pytest, hypothesis and PyYAML. The real closure is 8 packages (attrs, iniconfig,
packaging, pluggy, sortedcontainers were floating), and "unpinned dependencies = instant failure". Found by
listing `pip freeze` from a clean install. Fix: full closure pinned, installed with `--no-deps`, and
tests/test_demo_and_packaging.py walks importlib.metadata to PROVE the closure is complete.
Mutation-tested: deleting a pin, loosening a pin to a range, or floating the base image tag each fail a test.

### Entry 21 - Makefile written with literal "\t" instead of a TAB
`printf $'\t'` is not supported by this sandbox's sh, so the recipe lines contained backslash-t and `make`
failed with "missing separator". Found by actually running `make run`. Fix: write the file from Python and
assert real tabs (also pinned by a test).

### Entry 22 - two assertions that could not fail
A test asserted `"summary.json" in artifacts or len(artifacts) >= 15` (first clause is never true, second is
loose) and a convoluted `latest` check. Tightened to exact assertions (16 artifacts; FROM uses the pinned ARG).

### Verification limits (be honest in the defense)
* NO Docker in the authoring environment: the image build itself has never been executed. Simulated: fresh venv,
  `pip install --no-deps -r requirements-dev.txt`, `pip check`, only the Dockerfile's COPY'd files, default CMD and
  full pytest, all green. Not verified: that the exact tag python:3.12.8-slim-bookworm resolves on your registry
  (override with --build-arg PY_IMAGE=python:3.12-slim).
* Authoring Python was 3.12.3; the image uses 3.12.8.

### Status after Phase 6
212 tests; `make run` = 15/15 invariant checks in ~0.2 s (budget: 3 min); outputs byte-identical across runs.

## Phase 5 entries (fast path, benchmarks)
### Entry 23 - quadratic algorithm hidden in a "correct" function (found by profiling, not tests)
`Schedule.periods_between` scanned the WHOLE date grid on every call => O(n^2) schedule builds (73% of compile
time; 2.6M min/max calls for 600 bonds). Results were always correct, so no test could flag it. cProfile did.
Fix: bisect to the first overlapping segment (O(n log n)). Compile 760 -> 2,445 bonds/s. Safety net: a test that
keeps the ORIGINAL naive algorithm as an oracle and checks exact Fraction equality on random schedules/intervals.

### Entry 24 - safeguarded Newton wasted 3-5x work (correct but slow)
The safeguard accepted a Newton step only if STRICTLY inside the bracket. After convergence the bracket is
one-sided (x was just assigned to a bound), so the converged step landed ON the bound, was rejected, and the
solver bisected away and re-converged: 28 passes per chunk instead of ~9. Found by counting kernel evaluations.
Fix: closed-bracket acceptance + freeze converged rows. Yield-solve throughput 207k -> 541k rows/s.

### Entry 25 - float64 noise-floor non-convergence (found by Hypothesis)
Bond 10 days from maturity: slope ~ -2.7, so one ulp of price (1.4e-14) ~ 1e-14 of yield == xtol; the iterate
flipped between two adjacent floats and "never converged". Fix: also converge when |f| <= 8*eps*target (the
representable limit) or the bracket has collapsed. Attainable yield accuracy is ~ 1e-13 / modified duration;
tests use that conditioning-aware bound, not a fixed one.

### Entry 26 - THE FAST PATH EXPOSED THREE BUGS IN THE REFERENCE ORACLE
A zero-coupon bond maturing on a Sunday, Modified-Following pays the preceding Friday == settlement date =>
tau = 0. The fast path REFUSED ("no yield reproduces the price"); the Decimal engine answered yield = 0.
Investigation found: (a) yield_from_price returned an arbitrary 0 when the price is independent of the yield;
(b) the XIRR-style convention priced a payment dated BEFORE settlement with NEGATIVE tau; (c) curve pricing
discounted such a payment backwards (DF ratio 1.00016 > 1). Root cause: payment adjustment can pull the pay date
before the accrual end, so settlement can sit in [pay_date, end) where ownership of the coupon is ambiguous.
Fix: reject that window explicitly where payment dates matter (XIRR convention, curve, fast curve kernels), and
make an undefined yield an error. Street convention unaffected. Regression tests in test_payment_date_edge.py.
LESSON: independently-implemented second path + randomized comparison validates the ORACLE, not just the copy.

### Entry 27 - test hygiene
Left a junk term (`... * 0 + ...`) in an assertion while thinking aloud; cleaned. Forgot @p50 in a new test
file and hit the Decimal-context trap a 4th time (fixed). Hypothesis tests that use the XIRR convention now
skip ONLY the documented ambiguous-window rejection (reject()), any other ValueError still fails.

### Measured in the authoring sandbox (1 shared 2.1 GHz Xeon core; RE-RUN `make bench` ON YOUR MACHINE)
reference Decimal engine: 616 prices/s, 63 yield solves/s.  fast path: 5.9M prices/s at 100k rows (7.8M peak at
10k), 406k yield solves/s, 2.4M risk/s, 623k curve prices/s, 320k z-spreads/s.  Speedup at 100k rows: x9,600
price, x6,400 yield.  Single-request warm latency p50: price 17.8 us (ref 395 us, x22), yield 258 us (ref
2,200 us, x8.5) -> small requests are overhead-bound; the win is BATCH throughput.  Parity vs oracle: max
4.3e-14 per 100 (price), 3.7e-14 (yield round trip), 7e-15 (modified duration).  Bucketing: x8.4 less memory
than padding to the global maximum.
BOTTLENECK: compile (exact Decimal cash flows) ~1,800 bonds/s/core = ~3,000x slower than repricing.

### Status after Phase 5
~240 tests; 3 randomized stress runs x 500 examples/property all green; make run = 23/23 checks.

## Entry 28 - platform-blind lockfile verification (found on the FIRST run outside the authoring sandbox)
Claimed "complete transitive closure" after checking only on Linux. On Windows, `pip check` reported
`pytest requires colorama, which is not installed` and test_pins_are_the_complete_transitive_closure failed.
Cause: pytest depends on colorama only when sys_platform == "win32"; the test evaluated environment markers for the
machine it ran on, so the gap was invisible on Linux. Fix: pin colorama==0.4.6 and evaluate markers for linux, win32
AND darwin. Mutation-checked: removing the pin now fails the test on Linux. LESSON: a reproducibility claim must be
verified on every platform the claim covers, or the check itself must range over platforms.
Result of that same Windows run: 239/240 tests, demo 23/23 and the CLI all correct on Python 3.12.10 / Windows 11.
