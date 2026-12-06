"""End-to-end run on the bundled sample data:  make run   /   python -m bondpricer.demo

Pipeline (all deterministic, fixed settlement date, no clock, no randomness):
  1. every sample term sheet -> price from a yield, yield from that price, risk
  2. every fixed-rate term sheet -> curve price, z-spread round trip
  3. every floating-rate term sheet -> curve price with observed fixings
  4. order book -> issue clearing, price elasticity, elasticity fit
Each stage asserts an INVARIANT (round trips, accounting identities, exact allocation); the run exits
non-zero if any fails. Outputs: one JSON per artifact plus out/summary.json (byte-identical across runs).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from decimal import Decimal, localcontext
from pathlib import Path

from .analytics import price_report, yield_report
from .curve_pricing import price_on_curve, spread_from_price
from .fast import Book
from .marketdata import load_marketdata, load_orderbook
from .pricing import Pricer
from .reports import clearing_report, curve_price_report, elasticity_report, fit_report
from .termsheet import TermSheetError, load_termsheet

SETTLE = date(2026, 12, 7)
YIELD = Decimal("0.084")
SPREAD = Decimal("0.0100")
ISSUE_SIZE = Decimal(50_000_000)
DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data" / "sample"


class Run:
    def __init__(self, out_dir: Path):
        self.out = out_dir
        self.checks: list[dict] = []
        self.artifacts: list[str] = []
        out_dir.mkdir(parents=True, exist_ok=True)

    def write(self, name: str, obj: dict) -> None:
        (self.out / name).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        self.artifacts.append(name)

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.checks.append({"check": name, "passed": bool(ok), "detail": detail})


def _termsheets(data_dir: Path, sub: str = "") -> list[Path]:
    d = data_dir / sub if sub else data_dir
    return sorted(p for p in d.glob("*") if p.suffix.lower() in (".json", ".yaml", ".yml"))


def run(data_dir: Path, out_dir: Path) -> int:
    t0 = time.perf_counter()
    r = Run(out_dir)
    fixed = _termsheets(data_dir)
    floating = _termsheets(data_dir, "floating")
    market = _termsheets(data_dir, "market")
    if not fixed or not market:
        raise ValueError(f"no sample data found under {data_dir}")
    curve_file = next(p for p in market if "curve" in p.name)
    book_file = next(p for p in market if "orderbook" in p.name)
    md = load_marketdata(curve_file)

    # 1 + 2: fixed-rate bonds -------------------------------------------------------------
    for path in fixed:
        ts = load_termsheet(path)
        b, stem = ts.bond, path.stem
        p = Pricer(b, SETTLE)
        px = p.price_from_yield(YIELD)
        with localcontext() as ctx:
            ctx.prec = 50
            ident = abs(px.dirty - (px.clean + px.accrued))
        back = p.yield_from_price(px.clean)
        r.check(f"{stem}: dirty = clean + accrued", ident < Decimal("1e-40"))
        r.check(f"{stem}: yield(price(y)) = y", abs(back - YIELD) < Decimal("1e-14"), f"err={abs(back - YIELD):.2e}")
        fast = Book.compile([(b, SETTLE)])                 # NumPy fast path vs the exact engine
        fclean = fast.price(float(YIELD))[0][0]
        r.check(f"{stem}: fast path matches exact engine", abs(float(px.clean) - fclean) < 1e-11, "|diff| < 1e-11")
        r.check(f"{stem}: fast yield round trip", abs(fast.yield_from_price(fclean)[0] - float(YIELD)) < 1e-11,
                "|err| < 1e-11")
        r.write(f"{stem}.price.json", {"name": ts.name, **price_report(b, SETTLE, YIELD)})
        r.write(f"{stem}.yield.json", {"name": ts.name, **yield_report(b, SETTLE, px.clean.quantize(Decimal("0.0001")))})

        cp = price_on_curve(b, SETTLE, md.curve, spread=SPREAD, fixings=md.fixings)
        z = spread_from_price(b, SETTLE, md.curve, cp.clean, fixings=md.fixings)
        r.check(f"{stem}: z-spread round trip", abs(z - SPREAD) < Decimal("1e-15"), f"err={abs(z - SPREAD):.2e}")
        r.write(f"{stem}.curve.json", {"name": ts.name, **curve_price_report(b, SETTLE, md.curve, SPREAD * 10000, md.fixings)})

    # 3: floating-rate bonds --------------------------------------------------------------
    for path in floating:
        ts = load_termsheet(path)
        rep = curve_price_report(ts.bond, SETTLE, md.curve, 0, md.fixings)
        r.check(f"{path.stem}: floater has small rate risk", abs(Decimal(rep["effective_duration"])) < Decimal(1),
                f"duration={rep['effective_duration']}")
        r.write(f"{path.stem}.curve.json", {"name": ts.name, **rep})

    # 4: demand and issue clearing ----------------------------------------------------------
    book, lot = load_orderbook(book_file)
    ref = load_termsheet(fixed[0]).bond
    clear = clearing_report(book, ISSUE_SIZE, lot=lot, bond=ref, settle=SETTLE)
    r.check("auction: allocated == issue size exactly", Decimal(clear["allocated"]) == ISSUE_SIZE and clear["filled"])
    r.check("auction: pay-as-bid yield <= clearing yield",
            Decimal(clear["pay_as_bid_avg_yield_percent"]) <= Decimal(clear["clearing_yield_percent"]))
    r.write("auction.json", clear)
    r.write("elasticity.json", elasticity_report(ref, SETTLE, Decimal("0.0875"), Decimal(2)))
    r.write("demand_fit.json", fit_report(book))

    failed = [c for c in r.checks if not c["passed"]]
    r.write("summary.json", {"settlement": SETTLE.isoformat(), "yield_percent": "8.4", "z_spread_bp": "100",
                             "checks_total": len(r.checks), "checks_failed": len(failed),
                             "artifacts": sorted(r.artifacts), "checks": r.checks})
    width = max(len(c["check"]) for c in r.checks)
    for c in r.checks:
        print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['check']:<{width}}  {c['detail']}")
    print(f"\n{len(r.checks) - len(failed)}/{len(r.checks)} checks passed; {len(r.artifacts)} files written to "
          f"{out_dir} in {time.perf_counter() - t0:.1f}s")
    return 0 if not failed else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bondpricer.demo", description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA, help="sample data directory")
    ap.add_argument("--out-dir", type=Path, default=Path("out"), help="where to write the JSON outputs")
    args = ap.parse_args(argv)
    try:
        return run(args.data_dir, args.out_dir)
    except (TermSheetError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
