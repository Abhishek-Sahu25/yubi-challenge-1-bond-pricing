# Yubi Challenge – Problem 1: High-Precision Bond Pricing Engine

A deterministic, high-precision fixed-income pricing engine for processing bond term sheets, market data, cash-flow schedules, yield calculations, risk analytics, curve valuations, demand elasticity, and primary-issue auctions.

The reference pricing engine uses Python's `decimal.Decimal` arithmetic with 50-digit precision. A separate NumPy-based float64 fast path enables high-throughput bulk calculations and is validated against the Decimal reference engine.

---

## Key Highlights

- **High-precision pricing:** 50-digit Decimal arithmetic for deterministic bond valuation.
- **Comprehensive bond support:** Fixed-rate, zero-coupon, amortizing, callable, puttable, and floating-rate instruments.
- **Multiple conventions:** PERIODIC and ACT365_ANNUAL (XIRR-style) yield conventions.
- **Risk analytics:** Macaulay duration, modified duration, convexity, and DV01.
- **Curve valuation:** Zero-curve pricing, floating-rate coupon projection, z-spread, and effective risk.
- **Demand and auction modelling:** Price elasticity, fitted demand, order-book clearing, and whole-lot allocation.
- **Bulk performance:** NumPy float64 fast path with size-class bucketing and safeguarded numerical solvers.
- **Strict input validation:** Rejects unknown keys, duplicate keys, invalid types, and ambiguous financial inputs.
- **Reproducibility:** Deterministic outputs, automated tests, and pinned dependencies.

## Quick Start

### Requirements

- Python 3.12
- NumPy 2.1.3
- Dependencies listed in `requirements.txt`
- Docker (optional)

### Installation

Clone the repository:

```bash
git clone https://github.com/Abhishek-Sahu25/yubi-challenge-1-bond-pricing.git
cd yubi-challenge-1-bond-pricing
```

Create and activate a virtual environment:

**Windows:**

```cmd
python -m venv .venv
.venv\Scripts\activate
```

**Linux/macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### Run the complete demonstration

```bash
make run
```

This executes the sample pricing workflows, verifies financial invariants, and writes JSON reports to `out/`.

Alternatively, on Windows without `make`:

```cmd
set PYTHONPATH=src
python -m bondpricer.demo --out-dir out
```

### Run tests

```bash
python -m pytest
```

### Run benchmarks

```bash
python -m bondpricer.bench --json out\bench.json
```

The benchmark measures exact-engine throughput, bulk pricing and risk performance, yield and curve calculations, single-request latency, numerical parity, and memory efficiency.

### Docker

Build and run the container:

```bash
docker build -t yubi-bondpricer .
docker run --rm yubi-bondpricer
```

Run tests inside the container:

```bash
docker run --rm yubi-bondpricer python -m pytest
```

---

## System Architecture

```text
                    TERM SHEET (YAML / JSON)
                              |
                         termsheet.py
                              |
                           Bond Model
                              |
                    schedule.py / dates.py
                              |
                       Cash-flow Schedule
                              |
              +---------------+---------------+
              |                               |
        Yield-based Pricing              Curve-based Pricing
              |                               |
          pricing.py                      curve.py
          solver.py                  curve_pricing.py
              |                               |
       Decimal Reference                  Zero Curve
          Engine                         Valuation
              |                               |
       analytics.py                 Floating-rate Coupons
       Duration / DV01                  Z-spread
       Convexity                         Effective Risk
              |                               |
              +---------------+---------------+
                              |
                       demand.py
                              |
                  Demand & Auction Engine
                              |
              Elasticity / Demand Fitting
                  Order-book Clearing
                   Whole-lot Allocation
                              |
                 reports.py / cli.py / demo.py
                              |
                       JSON / CLI Output
```

## Module Responsibilities

| Module | Responsibility |
|---|---|
| `dates.py`, `daycount.py`, `calendars.py` | Date arithmetic, day-count conventions, business-day adjustments, and holiday calendars |
| `instruments.py`, `schedule.py` | Bond modelling, validation, stubs, amortization, and call-related schedule truncation |
| `termsheet.py`, `marketdata.py` | Strict YAML/JSON term-sheet and market-data loaders |
| `pricing.py`, `solver.py` | Decimal-based pricing, accrued interest, yield solving, duration, convexity, and DV01 |
| `analytics.py` | XIRR, yield-to-call, yield-to-put, yield-to-worst, and reporting |
| `curve.py`, `curve_pricing.py` | Zero curves, fixed/floating curve valuation, z-spread, and effective risk |
| `fast.py` | NumPy-based bulk pricing, risk, yield, curve pricing, and spread calculations |
| `demand.py` | Constant-elasticity demand, price elasticity, order-book auctions, and demand fitting |
| `bench.py`, `synth.py` | Synthetic benchmark generation and performance measurement |
| `reports.py`, `cli.py`, `demo.py` | Command-line interface, JSON reports, and end-to-end demonstrations |

---

## Supported Functionality

### 1. Bond Pricing and Yield

Calculate:

- Clean price and dirty price
- Accrued interest
- Yield to maturity
- Macaulay duration
- Modified duration
- Convexity
- DV01
- Yield-to-call, yield-to-put, and yield-to-worst

### 2. Cash-flow Scheduling

Supports:

- Bullet and amortizing principal structures
- Quarterly, semiannual, and other supported coupon frequencies
- Short and long stubs
- Backward schedule generation
- Business-day adjustments
- Callable and puttable schedule truncation

### 3. Day-count and Yield Conventions

Supported day-count conventions:

- 30/360 US
- 30E/360
- ACT/360
- ACT/365F
- ACT/ACT ISDA
- ACT/ACT ICMA

Yield conventions:

- PERIODIC
- ACT365_ANNUAL (XIRR-style)

### 4. Curve-based Valuation

- Log-linear interpolation on discount factors
- Fixed-rate bond curve pricing
- Floating-rate coupon projection
- Coupon floors and caps
- Z-spread calculation
- Effective duration and curve risk analytics

### 5. Demand and Auction Engine

- Constant-elasticity demand modelling
- Price elasticity of demand
- Demand curve fitting
- Order-book-based issue clearing
- Uniform-price and pay-as-bid auction calculations
- Exact whole-lot allocations using largest-remainder pro-rata distribution

### 6. Bulk Pricing Engine

The NumPy fast path uses:

- Float64 vectorized calculations
- Cash-flow matrices grouped by size class
- Cache-sized processing chunks
- Safeguarded Newton yield solving with bisection fallback
- Exact Decimal cash-flow compilation
- Numerical parity checks against the reference engine

---

## CLI Examples

All interest rates are entered in percentage units. Prices are quoted per 100 units of outstanding principal.

**Price a callable bond:**

```bash
python -m bondpricer price \
    data/sample/callable_semiannual.yaml \
    --settle 2026-12-07 \
    --yield-pct 8.4 \
    --table
```

**Calculate yield from price:**

```bash
python -m bondpricer yield \
    data/sample/callable_semiannual.yaml \
    --settle 2026-12-07 \
    --price 103.5 \
    --table
```

**Generate cash flows:**

```bash
python -m bondpricer cashflows \
    data/sample/amortizing_quarterly.yaml \
    --settle 2026-12-07
```

**Calculate curve-based price:**

```bash
python -m bondpricer curve-price \
    data/sample/floating/frn_quarterly.yaml \
    --settle 2026-12-07 \
    --market data/sample/market/curve_illustrative.yaml \
    --table
```

**Calculate z-spread:**

```bash
python -m bondpricer spread \
    data/sample/ncd_bullet_xirr.yaml \
    --settle 2026-12-07 \
    --market data/sample/market/curve_illustrative.yaml \
    --price 104
```

**Calculate price elasticity:**

```bash
python -m bondpricer elasticity \
    data/sample/ncd_bullet_xirr.yaml \
    --settle 2026-12-07 \
    --yield-pct 8.75 \
    --eps 2
```

**Clear an issue using an order book:**

```bash
python -m bondpricer clear \
    --orders data/sample/market/orderbook_illustrative.yaml \
    --size 50000000 \
    --termsheet data/sample/ncd_bullet_xirr.yaml \
    --settle 2026-12-07 \
    --table
```

**Fit demand from order-book data:**

```bash
python -m bondpricer fit-demand \
    --orders data/sample/market/orderbook_illustrative.yaml \
    --table
```

---

## Testing and Validation

The implementation includes automated unit, integration, invariant, parity, and randomized/property-based tests.

Verified invariants include:

- `dirty_price = clean_price + accrued_interest`
- `yield(price(y)) = y`
- Bond price decreases as yield increases
- Principal amortization sums to the original face value
- Flat-curve valuation agrees with the corresponding XIRR-style calculation
- Zero-spread floating-rate bonds price at par on reset dates
- Auction allocations never exceed eligible demand or issue size
- No investor above the clearing yield receives an allocation
- Fast-path results agree with the Decimal reference engine within numerical tolerance
- Deterministic outputs across repeated runs

Latest local verification:

| Validation | Result |
|---|---:|
| Automated tests | 240 passed |
| End-to-end demo checks | 23/23 passed |
| Generated demonstration reports | 17 files |
| Demo execution time | ~0.2 seconds |

Run all automated tests:

```bash
python -m pytest
```

---

## Performance Benchmarks

**Measured environment:**

- Operating system: Windows
- CPU: Intel64 Family 6 Model 142 Stepping 12
- Logical cores: 8 (one core used)
- Python: 3.12.10
- NumPy: 2.1.3
- Synthetic universe: 2,000 bonds
- Random seed: 7

### Bulk Throughput

| Batch size | Pricing / second | Risk / second | Yield solves / second |
|---:|---:|---:|---:|
| 1 | 32,573 | 21,053 | 2,749 |
| 10 | 79,681 | 44,783 | 5,326 |
| 100 | 492,610 | 282,805 | 34,096 |
| 1,000 | 2,367,424 | 1,339,047 | 187,741 |
| 10,000 | 3,985,810 | 2,085,549 | 341,205 |
| 100,000 | 4,142,159 | 2,059,902 | 377,143 |

At 100,000 rows, the fast path achieves:

- **4.14 million prices per second**
- **2.06 million risk calculations per second**
- **377,143 yield solves per second**
- **602,872 curve prices per second**
- **281,097 spread calculations per second**

### Comparison with the Decimal Reference Engine

| Metric | Decimal reference | Fast path (100,000 rows) | Speedup |
|---|---:|---:|---:|
| Pricing | 467 prices/s | 4.14M prices/s | 8,877× |
| Yield solving | 47.9 solves/s | 377,143 solves/s | 7,872× |

### Single-request Latency

Warm-request latency:

| Operation | Fast path p50 | Fast path p99 | Reference p50 | Reference p99 |
|---|---:|---:|---:|---:|
| Pricing | 28.0 µs | 43.9 µs | 570.4 µs | 768.0 µs |
| Yield solving | 342.5 µs | 459.9 µs | 2,521.6 µs | 2,951.5 µs |

Cold pricing latency (including compilation/build):

- Fast path: 201.0 µs p50
- Reference engine: 730.9 µs p50

### Numerical Accuracy

Maximum absolute errors against the Decimal reference engine:

| Metric | Maximum absolute error |
|---|---:|
| Clean price | 4.26 × 10⁻¹⁴ |
| Dirty price | 4.26 × 10⁻¹⁴ |
| Yield round trip | 1.12 × 10⁻¹⁴ |
| Yield solver | 5.11 × 10⁻¹⁵ |
| Modified duration | 5.33 × 10⁻¹⁵ |
| Curve clean price | 5.68 × 10⁻¹⁴ |

### Memory Efficiency

- Memory consumption: **737.4 bytes per row**
- Size-class bucketing reduces memory usage by **8.36×** compared with padding all rows to the global maximum cash-flow count.

These figures are measured results from the local Windows benchmark environment, not theoretical estimates. Throughput and latency may vary with hardware and system load.

---

## Reproducibility and Dependency Management

- Runtime and development dependencies are pinned with exact versions using `==`.
- Installation uses the declared dependency manifests.
- Packaging tests verify dependency pins and installed versions.
- The Dockerfile uses a pinned interpreter image.
- No network access is required during normal runtime execution.
- Sample market curves and order books are illustrative synthetic data, not live market data.

Run:

```bash
make check
```

This executes the demonstration and automated test suite.

---

## Known Limitations

- Floating-rate valuation currently uses a single curve.
- No ex-coupon or record-date handling.
- No step-up coupon support.
- Multi-curve projection and fixing lag are not implemented.
- Indian lunar-calendar holidays require a supplied holiday list.
- Strategic or non-truthful bidding behaviour is not modelled.
- The fast path does not directly price floating-rate bonds; use `curve_pricing.price_on_curve`.
- Bulk performance is limited by exact cash-flow compilation, measured at approximately 1,830 bonds per second per core in the latest local benchmark.

Potential future improvements include caching compiled cash-flow books by term-sheet hash, parallel compilation, and moving the compilation layer to Rust.

---

## Repository Structure

```text
.
├── data/
│   └── sample/
├── docs/
│   ├── AI_AUDIT_NOTES.md
│   ├── bench_sandbox_reference.json
│   └── bench_windows_reference.json
├── src/
│   └── bondpricer/
├── tests/
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── README.md
└── SUBMISSION.md
```

*Note: `docs/bench_windows_reference.json` should be added after copying the latest local benchmark output into `docs/`.*

---

## Author

**Abhishek Sahu**  
B.Tech – Computer Science and Engineering  
Vellore Institute of Technology, Chennai  
GitHub: [Abhishek-Sahu25](https://github.com/Abhishek-Sahu25)

**Repository:** [yubi-challenge-1-bond-pricing](https://github.com/Abhishek-Sahu25/yubi-challenge-1-bond-pricing)

---