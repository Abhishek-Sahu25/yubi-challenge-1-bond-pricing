"""Benchmark harness:  make bench   /   python -m bondpricer.bench [--quick] [--json out/bench.json]

Reports, from ONE run on the machine it executes on:
  * environment (CPU, cores, Python, NumPy) and the seed/universe, so the run can be repeated;
  * compile cost (exact Decimal cash-flow build) vs reprice cost (pure NumPy) - never conflated;
  * throughput (rows/s) per operation and batch size, and speedup vs the Decimal reference engine;
  * single-request latency percentiles (p50/p90/p99/max), warm and cold;
  * PARITY of the fast path against the Decimal oracle measured in the same run;
  * memory layout: bytes per row and the saving from size-class bucketing vs padding to the global maximum.
Throughput at batch sizes above the compiled universe is measured on TILED copies of it; per-row cost does not
depend on the data except through solver iterations, which tiling preserves.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from collections import Counter
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np

from .curve import Curve
from .curve_pricing import price_on_curve
from .fast import MAX_ELEMS, Book
from .pricing import Pricer
from .synth import random_universe

CURVE_DATE = date(2026, 12, 5)
CURVE = Curve(CURVE_DATE, [(date(2027, 6, 5), "0.065"), (date(2029, 12, 5), "0.072"), (date(2036, 12, 5), "0.078")])

FULL = dict(n_base=2000, sizes=(1, 10, 100, 1000, 10000, 100000), reps=5, ref_n=300, ref_yield_n=60,
            lat_fast=2000, lat_ref=400, lat_ref_yield=80, lat_cold=300, parity_n=500, parity_yield_n=100)
QUICK = dict(n_base=120, sizes=(1, 10, 120, 1200), reps=2, ref_n=40, ref_yield_n=8,
             lat_fast=200, lat_ref=40, lat_ref_yield=8, lat_cold=30, parity_n=60, parity_yield_n=8)


def _cpu() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _times(fn, reps: int) -> list[float]:
    out = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t)
    return out


def _lat(fn, iters: int) -> dict:
    ns = []
    for _ in range(iters):
        t = time.perf_counter_ns()
        fn()
        ns.append(time.perf_counter_ns() - t)
    ns.sort()
    pick = lambda q: ns[min(len(ns) - 1, int(q * len(ns)))] / 1000.0
    return {"n": iters, "p50_us": round(pick(0.50), 2), "p90_us": round(pick(0.90), 2),
            "p99_us": round(pick(0.99), 2), "max_us": round(ns[-1] / 1000.0, 2)}


def _err(a: np.ndarray) -> dict:
    a = np.abs(np.asarray(a, dtype=float))
    return {"n": int(a.size), "max": float(a.max()), "mean": float(a.mean()), "p99": float(np.percentile(a, 99))}


def run(cfg: dict, seed: int = 7) -> dict:
    n = cfg["n_base"]
    uni = random_universe(n, seed=seed)
    items = [(b, s) for b, s, _ in uni]
    ys = np.array([float(y) for *_, y in uni])
    live = random_universe(n, seed=seed + 1, live_on=CURVE_DATE)
    litems = [(b, s) for b, s, _ in live]

    report: dict = {
        "environment": {"cpu": _cpu(), "logical_cores": os.cpu_count(), "python": platform.python_version(),
                        "numpy": np.__version__, "platform": platform.platform(), "threads_used": 1,
                        "chunk_elements": MAX_ELEMS},
        "universe": {"seed": seed, "bonds": n,
                     "frequency": dict(sorted(Counter(b.frequency for b, _ in items).items())),
                     "day_count": dict(sorted(Counter(b.day_count.value for b, _ in items).items())),
                     "amortizing": sum(1 for b, _ in items if b.amortization)},
    }

    # ---- compile (exact cash-flow build) ------------------------------------------------------
    holder = {}
    ct = _times(lambda: holder.__setitem__("b", Book.compile(items)), 3)
    book, med = holder["b"], statistics.median(ct)
    lbook = Book.compile(litems)
    report["compile"] = {"bonds": n, "median_s": round(med, 4), "bonds_per_s": round(n / med),
                         "us_per_bond": round(med / n * 1e6, 1)}
    report["universe"]["size_classes"] = {str(k): v for k, v in book.size_classes.items()}

    # ---- reference engine (Decimal) -----------------------------------------------------------
    pricers = [Pricer(b, s) for b, s in items[: cfg["ref_n"]]]
    yv = uni[: cfg["ref_n"]]
    rp = _times(lambda: [p.price_from_yield(y) for p, (_, _, y) in zip(pricers, yv)], 2)
    ry_n = cfg["ref_yield_n"]
    ry = _times(lambda: [p.yield_from_price(Decimal("99.5")) for p in pricers[:ry_n]], 1)
    ref_price_rate = cfg["ref_n"] / min(rp)
    ref_yield_rate = ry_n / min(ry)
    report["reference_engine"] = {"price_per_s": round(ref_price_rate, 1), "yield_solve_per_s": round(ref_yield_rate, 1)}

    # ---- throughput ---------------------------------------------------------------------------
    clean, _ = book.price(ys)
    lclean, _ = lbook.price_on_curve(CURVE)
    rows = []
    for size in cfg["sizes"]:
        if size <= n:
            bk, lb = Book.compile(items[:size]), Book.compile(litems[:size])
            y, c, lc = ys[:size], clean[:size], lclean[:size]
        else:
            k = -(-size // n)
            bk, lb = book.tiled(k), lbook.tiled(k)
            y, c, lc = np.tile(ys, k), np.tile(clean, k), np.tile(lclean, k)
        reps = cfg["reps"] if bk.n <= 10000 else max(2, cfg["reps"] - 2)
        ops = {
            "price": lambda: bk.dirty(y),
            "risk": lambda: bk.risk(y),
            "yield_from_price": lambda: bk.yield_from_price(c),
            "price_on_curve": lambda: lb.price_on_curve(CURVE),
            "spread_from_price": lambda: lb.spread_from_price(CURVE, lc),
        }
        row = {"rows": bk.n, "megabytes": round(bk.nbytes / 1e6, 2)}
        for name, fn in ops.items():
            t = _times(fn, reps)
            row[name] = {"median_ms": round(statistics.median(t) * 1e3, 4),
                         "rows_per_s": round(bk.n / statistics.median(t))}
        rows.append(row)
    report["throughput"] = rows
    top = rows[-1]
    report["speedup_vs_reference"] = {
        "at_rows": top["rows"],
        "price": round(top["price"]["rows_per_s"] / ref_price_rate),
        "yield_from_price": round(top["yield_from_price"]["rows_per_s"] / ref_yield_rate)}

    # ---- single-request latency ---------------------------------------------------------------
    b0, s0 = items[0]
    one, y0 = Book.compile([(b0, s0)]), float(ys[0])
    c0 = float(one.price(y0)[0][0])
    pr0, yd0 = Pricer(b0, s0), uni[0][2]
    report["latency_us"] = {
        "fast_price_warm": _lat(lambda: one.dirty(y0), cfg["lat_fast"]),
        "fast_yield_warm": _lat(lambda: one.yield_from_price(c0), cfg["lat_fast"]),
        "reference_price_warm": _lat(lambda: pr0.price_from_yield(yd0), cfg["lat_ref"]),
        "reference_yield_warm": _lat(lambda: pr0.yield_from_price(Decimal("99.5")), cfg["lat_ref_yield"]),
        "fast_price_cold(compile+price)": _lat(lambda: Book.compile([(b0, s0)]).dirty(y0), cfg["lat_cold"]),
        "reference_price_cold(build+price)": _lat(lambda: Pricer(b0, s0).price_from_yield(yd0), cfg["lat_cold"]),
    }

    # ---- parity against the Decimal oracle, measured in this run ------------------------------
    pn, pyn = cfg["parity_n"], cfg["parity_yield_n"]
    fc, fd = book.price(ys)
    refs = [Pricer(b, s).price_from_yield(y) for b, s, y in uni[:pn]]
    fy = book.yield_from_price(fc)
    fr = book.risk(ys)
    risk_ref = [Pricer(b, s).risk(y) for b, s, y in uni[:pn]]
    yref = [float(Pricer(b, s).yield_from_price(Decimal(float(fc[i])))) for i, (b, s, _) in enumerate(uni[:pyn])]
    curve_ref = [float(price_on_curve(b, s, CURVE).clean) for b, s in litems[:pn]]
    report["parity_vs_decimal_engine"] = {
        "clean_price_abs_error": _err(fc[:pn] - np.array([float(r.clean) for r in refs])),
        "dirty_price_abs_error": _err(fd[:pn] - np.array([float(r.dirty) for r in refs])),
        "yield_roundtrip_abs_error": _err(fy - ys),
        "yield_vs_decimal_solver_abs_error": _err(fy[:pyn] - np.array(yref)),
        "modified_duration_abs_error": _err(fr["modified"][:pn] - np.array([float(r.modified) for r in risk_ref])),
        "curve_clean_price_abs_error": _err(lbook.price_on_curve(CURVE)[0][:pn] - np.array(curve_ref)),
    }

    # ---- memory layout ------------------------------------------------------------------------
    kmax = max(book.size_classes)
    padded = n * kmax * (3 * 8) + n * 3 * 8
    report["memory_layout"] = {"bytes_per_row": round(book.nbytes / n, 1),
                               "bucketed_bytes": book.nbytes, "if_padded_to_global_max_bytes": padded,
                               "saving_factor": round(padded / book.nbytes, 2)}
    return report


def _print(r: dict) -> None:
    e = r["environment"]
    print(f"CPU: {e['cpu']} | cores: {e['logical_cores']} (1 used) | Python {e['python']} | NumPy {e['numpy']}")
    u = r["universe"]
    print(f"Universe: {u['bonds']} bonds, seed {u['seed']}, size classes {u['size_classes']}, amortizing {u['amortizing']}")
    c = r["compile"]
    print(f"\nCompile (exact Decimal cash flows): {c['bonds_per_s']:,} bonds/s ({c['us_per_bond']} us/bond)")
    ref = r["reference_engine"]
    print(f"Reference engine: {ref['price_per_s']:,.0f} prices/s | {ref['yield_solve_per_s']:,.1f} yield solves/s")
    print(f"\n{'rows':>9} {'MB':>7} {'price/s':>13} {'risk/s':>12} {'yield/s':>12} {'curve/s':>12} {'spread/s':>12}")
    for row in r["throughput"]:
        print(f"{row['rows']:>9,} {row['megabytes']:>7} {row['price']['rows_per_s']:>13,} {row['risk']['rows_per_s']:>12,} "
              f"{row['yield_from_price']['rows_per_s']:>12,} {row['price_on_curve']['rows_per_s']:>12,} "
              f"{row['spread_from_price']['rows_per_s']:>12,}")
    s = r["speedup_vs_reference"]
    print(f"\nSpeedup vs reference at {s['at_rows']:,} rows: price x{s['price']:,}, yield solve x{s['yield_from_price']:,}")
    print("\nSingle-request latency (microseconds):")
    for k, v in r["latency_us"].items():
        print(f"  {k:<36} p50 {v['p50_us']:>10,.1f}  p90 {v['p90_us']:>10,.1f}  p99 {v['p99_us']:>10,.1f}  max {v['max_us']:>11,.1f}")
    print("\nParity vs the Decimal engine (absolute error, per 100 / per unit):")
    for k, v in r["parity_vs_decimal_engine"].items():
        print(f"  {k:<36} n={v['n']:<5} max {v['max']:.2e}  p99 {v['p99']:.2e}  mean {v['mean']:.2e}")
    m = r["memory_layout"]
    print(f"\nMemory: {m['bytes_per_row']} B/row; bucketing saves x{m['saving_factor']} vs padding to the global maximum")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bondpricer.bench", description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="tiny configuration (used by the test-suite)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--json", type=Path, default=Path("out") / "bench.json")
    args = ap.parse_args(argv)
    rep = run(QUICK if args.quick else FULL, seed=args.seed)
    _print(rep)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
