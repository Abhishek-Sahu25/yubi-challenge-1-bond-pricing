**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Abhishek Sahu
**Institution & Roll Identifier:** Vellore Institute of Technology, Chennai | 23BCE1709
**GitHub Repository Link:** https://github.com/Abhishek-Sahu25/yubi-challenge-1-bond-pricing.git
**Target Commit Hash:** 36b0d1e86def42fe18ac03e69d1443e8deaec8fd

## 1. Problem Definition
Price fixed-income instruments deterministically in bulk from term sheets, market data, day counts, and cash-flow schedules, connecting price to investor demand. I model "price elasticity of demand" as new-issue demand sensitivity to price, derived from a yield-demand curve and bond duration, to compute market-clearing yield.

## 2. Solution Approach with Use Case
End-to-end flow (`make run` or `python -m bondpricer.demo --out-dir out` exercises all paths in ~0.2 s):
1. Parse strict YAML/JSON term sheets (`termsheet.py`) covering dates, coupon, day count, calendar, amortization, call/put, and floating specs; reject unknown/duplicate keys, type errors, and unit mistakes.
2. `price`/`yield`/`cashflows`: clean, dirty, accrued, Macaulay/modified duration, convexity, DV01, yield-to-worst.
3. `curve-price`/`spread`: value fixed or floating bonds on a log-linear discount curve; solve z-spread.
4. `clear`: clear order books against issue size for whole-lot allocations and uniform vs. pay-as-bid costs.
5. `elasticity`/`fit-demand`: compute price elasticity and fit demand curves.

Trade-offs: an exact 50-digit `Decimal` reference engine paired with a NumPy `float64` fast path (`fast.py`) validated against it; ambiguous settlement windows are rejected, never guessed; an XIRR-style (`ACT365_ANNUAL`) convention lets adjusted payment dates shift discount times.

## 3. User Interface Design
CLI (`python -m bondpricer`) outputting deterministic JSON or formatted `--table` schedules with exact decimal strings.

## 4. System Architecture & Technical Approach
- **Pricing:** Street (`PERIODIC`): `dirty(y) = Σ CF_j (1+y/f)^(−τ_j)`, `clean = dirty − accrued`. XIRR-style: `τ = days/365` on business-day-adjusted payment dates.
- **Curve & Floaters:** Log-linear discount factors; z-spread `DF·e^(−s·t)`; floating coupon `clamp(forward + spread, floor, cap)` reset in advance on unadjusted accrual start.
- **Demand & Clearing:** `Q(y) = Q0(y/y0)^ε`; `E_P = ε / (−y·D_mod·P_dirty/P_clean)`; clearing yield `y0(S/Q0)^(1/ε)`. Auctions clear at the lowest yield reaching issue size, allocating marginal lots pro rata via exact-fraction largest remainder.
- **Schedules & Solvers:** Backward schedule construction from maturity prevents month-end clamping drift. Exact engine uses bracketed Brent's method; fast path uses size-class cash-flow bucketing, cache-sized chunks, and safeguarded Newton with bisection fallback.

## 5. Invariants, Concurrency & Edge Conditions
Verified via `pytest` (240 passed in 35.22 s) and `demo.py` (23/23 checks passed, 17 files written):
- Round-trip accuracy: `yield(price(y)) = y` (`err` `2.91e-49` amortizing, `6.42e-33` callable); z-spread `err ≤ 3.15e-32`.
- Accounting & monotonicity: `dirty = clean + accrued` (Sample Corp 7.5% Callable 2031 at 8.4% yield: clean `96.63599480`, accrued `3.26086957`, dirty `99.89686436`, modified duration `3.65580032`, DV01 `0.03652030`); price decreases strictly in yield; amortizing principal sums to 100.
- Cross-engine & auction: flat-curve equals XIRR price; zero-spread floater is par on reset (`duration=0.09506158`); `allocated == issue size` exactly (`pay-as-bid yield ≤ clearing yield`); byte-identical outputs across runs.

Concurrency: stateless functions with thread-local `Decimal` contexts; multi-core batch compilation proposed, not measured.

Edge cases: 30/360 US end-of-Feb rule; leap years; short/long stubs; amortization with calls; negative/zero yields; Sunday maturities; inverted curves; near-maturity conditioning; Excel `PRICE`/`YIELD`/`ODDFPRICE`/`XIRR` parity.

## 6. Empirical Benchmarks & Performance Metrics
Environment: Windows (`Intel64 Family 6 Model 142`, 8 logical cores, 1 used), Python 3.12.10, NumPy 2.1.3. Seed 7: 2,000 synthetic bonds (6 day counts, 4 frequencies, 10% amortizing, up to 20 years) plus illustrative curve and order book:
- **Throughput:** Exact engine: `461` prices/s, `47` yield solves/s. Fast path (100,000 rows): `4.13M` prices/s (`×8,967`), `350k` yield solves/s (`×7,426`), `510k` curve prices/s.
- **Latency p50 (p99):** Single price `28 µs` (`68 µs`) vs. `605 µs`; yield solve `361 µs` (`650 µs`) vs. `2,810 µs`.
- **Parity & Memory:** Max diff vs. 50-digit Decimal engine: `4.3e-14` (price), `1.1e-14` (yield); `demo.py` asserts `|diff| < 1e-11` across samples. `737` bytes/row (`×8.4` smaller than dense padding).

## 7. Trade-Off Analysis & Scalability Limits
- Float64 resolves price to `~1e-14`, bounding yield accuracy to `~1e-13 / D_mod`.
- At 10× scale, `Book.compile` (exact cash flows at `1,836` bonds/s/core) takes `54 s` for 100k new bonds; mitigate via term-sheet hash caching, multiprocessing, or Rust compilation. At 1M rows (`737 MB`), shard by size class.
- Limits: single-curve floaters (fast path excludes floaters); no ex-coupon, step-up coupons, or fixing lags; lunar holidays require `holidays_file`; truthful auction bids assumed.

## 8. AI Assistance Audit Log
Tools: Claude (Anthropic) for design, code, tests, review; Gemini (Google) for Git workflow and submission verification. Flaws caught and fixed:
- ACT/ACT ISDA summed separately rounded Decimal divisions (`1.999…9`); fixed using exact fractions.
- Fast-path cross-checks exposed exact-engine edge bugs (adjusted payment before settlement yielding negative `τ`, undefined yield returning `0`); fixed by rejecting ambiguous windows.
- Transitive pin audit passed on Linux but missed Windows' `colorama`; fixed cross-platform pin validation.
- Profiling uncovered a quadratic schedule builder and 3× redundant solver evaluations despite passing unit tests.