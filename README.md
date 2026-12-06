# Yubi Challenge - Problem 1: High-Precision Bond Pricing Engine

A deterministic fixed-income pricing engine: term sheets in, exact prices / yields / risk / curve valuations /
issue-clearing out. All reference arithmetic is `decimal.Decimal` at 50 digits (no binary floating point).

## Run it (one command)

    make run            # price every sample, assert invariants, write out/*.json   (~0.2 s)

or from a clean machine with only Docker:

    make docker-run     # = docker build -t yubi-bondpricer . && docker run --rm yubi-bondpricer

Other commands: `make test`, `make check` (run + test), `make bench` (performance, ~20 s),
`docker run --rm yubi-bondpricer python -m pytest` (tests inside the image).

`make run` prints one PASS/FAIL line per invariant (round trips, accounting identities, exact auction allocation)
and exits non-zero if any fails. Outputs are byte-identical across runs (asserted in `tests/`).

## Reproducibility

* `requirements.txt` (runtime: PyYAML) and `requirements-dev.txt` (+ test tools) pin the **complete transitive
  closure with `==`**. They are installed with `pip install --no-deps`, so a missing pin fails the build.
* `tests/test_demo_and_packaging.py` proves: every line is an exact pin; every dependency of every pinned package
  is itself pinned; installed versions match; the Dockerfile uses an exact interpreter tag.
* Python 3.12. No network access is needed at run time.

## Performance (measure it yourself: `make bench`)

Reference numbers from the authoring sandbox are in `docs/bench_sandbox_reference.json` (one shared core).
The benchmark reports compile cost and reprice cost separately, single-request latency percentiles, and parity
against the Decimal engine measured in the same run.

## Architecture

    term sheet (.json/.yaml) --termsheet.py--> Bond ----schedule.py----> Schedule (periods, stubs, amortization)
                                                |                              |
                       yield-based path         |                              |        curve-based path
        pricing.py  Pricer: accrued, tau, dirty/clean, Brent yield, risk       |   curve.py (log-linear DF)
        analytics.py: XIRR, yield-to-call/put/worst, reports                   |   curve_pricing.py: fixed + floating
                                                                               |   coupons, z-spread, effective risk
    market data (.yaml) --marketdata.py--> Curve + fixings, OrderBook
    demand.py: constant-elasticity demand, price elasticity, order-book auction, elasticity fit
    reports.py / cli.py / demo.py: JSON reports, command line, end-to-end run

| Module | Responsibility |
|---|---|
| `dates.py`, `daycount.py`, `calendars.py` | month arithmetic; 30/360 US, 30E/360, ACT/360, ACT/365F, ACT/ACT ISDA & ICMA; business-day rules |
| `instruments.py`, `schedule.py` | `Bond` model + validation; backward schedule generation, short/long stubs, amortization, truncation for calls |
| `pricing.py`, `solver.py` | street (PERIODIC) and XIRR-style (ACT365_ANNUAL) pricing, Brent's method, duration/convexity/DV01 |
| `analytics.py` | XIRR, yield-to-worst, report builders |
| `fast.py` | NumPy float64 fast path: `Book.compile` (exact cash flows) then bulk price / risk / yield / curve price / z-spread; size-class bucketing; safeguarded Newton |
| `bench.py`, `synth.py` | benchmark harness (throughput, latency percentiles, parity, memory) and deterministic synthetic universes |
| `curve.py`, `curve_pricing.py` | zero curve, curve pricing of fixed/floating bonds, z-spread, effective duration |
| `demand.py` | demand models, price elasticity of demand, order-book clearing, fit |
| `termsheet.py`, `marketdata.py` | strict loaders: unknown/duplicate keys and wrong types are errors naming the path |

## CLI

    python -m bondpricer price     data/sample/callable_semiannual.yaml --settle 2026-12-07 --yield-pct 8.4 --table
    python -m bondpricer yield     data/sample/callable_semiannual.yaml --settle 2026-12-07 --price 103.5 --table
    python -m bondpricer cashflows data/sample/amortizing_quarterly.yaml --settle 2026-12-07
    python -m bondpricer curve-price data/sample/floating/frn_quarterly.yaml --settle 2026-12-07 \
        --market data/sample/market/curve_illustrative.yaml --table
    python -m bondpricer spread    data/sample/ncd_bullet_xirr.yaml --settle 2026-12-07 \
        --market data/sample/market/curve_illustrative.yaml --price 104
    python -m bondpricer clear     --orders data/sample/market/orderbook_illustrative.yaml --size 50000000 \
        --termsheet data/sample/ncd_bullet_xirr.yaml --settle 2026-12-07 --table
    python -m bondpricer elasticity data/sample/ncd_bullet_xirr.yaml --settle 2026-12-07 --yield-pct 8.75 --eps 2
    python -m bondpricer fit-demand --orders data/sample/market/orderbook_illustrative.yaml --table

Rates are entered in **percent**. Prices are per 100 of outstanding principal.
(With `PYTHONPATH=src` when not using `make`.)

## Conventions worth knowing

* Cash flows whose period ends on or before settlement belong to the seller.
* A settlement between a coupon's ADJUSTED payment date and its accrual end (possible with Modified-Following)
  is rejected where payment dates matter (XIRR convention, curve): ownership of that coupon is ambiguous.
* Accrual uses unadjusted dates; payment dates are business-day adjusted. Adjusted dates move discount times only in
  the XIRR-style convention and on the curve, not in the street convention.
* 30/360 US applies the end-of-February rule, so a bond with a regular Feb-end date does not price at exactly par.
  30E/360 and ACT/ACT-ICMA do.
* Floating coupons: single curve, simple ACT/365 forward, reset in advance on the unadjusted accrual start. A period
  that began before the curve date needs an observed fixing; pricing refuses to guess one.
* Sample curve and order book are **invented** (labelled illustrative). No real market data is bundled.

## Known limitations

* Indian lunar-calendar holidays cannot be computed; supply `holidays_file` (loader supports it).
* No ex-coupon/record-date handling, step-up coupons, multi-curve projection, fixing lag, or strategic bidding.
* The Decimal reference engine is exact but slow (~600 prices/s). `fast.py` is ~1e4x faster in bulk and agrees
  with it to ~4e-14 (per 100); its bottleneck is the exact compile step (~1,800 bonds/s/core), which is cached.
* The fast path does not price floating-rate bonds (use `curve_pricing.price_on_curve`).
* The Dockerfile was not built in the environment this was authored in (no Docker there); its steps were
  simulated in a clean virtualenv with the same pinned install and file layout.
