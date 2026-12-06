"""Command-line interface.

Yield-based (street / XIRR):
  python -m bondpricer price     TERMSHEET --settle 2026-12-07 --yield-pct 7.5
  python -m bondpricer yield     TERMSHEET --settle 2026-12-07 --price 99.25 [--dirty]
  python -m bondpricer cashflows TERMSHEET --settle 2026-12-07
Curve-based (fixed or floating):
  python -m bondpricer curve-price TERMSHEET --settle D --market CURVE [--spread-bps 25]
  python -m bondpricer spread      TERMSHEET --settle D --market CURVE --price 99.5 [--dirty]
Demand and issue clearing:
  python -m bondpricer clear      --orders BOOK --size 50000000 [--max-yield-pct 9] [--lot 1000]
                                  [--termsheet TS --settle D]
  python -m bondpricer elasticity TERMSHEET --settle D --yield-pct 8.5 --eps 1.8
  python -m bondpricer fit-demand --orders BOOK

Rates are entered in PERCENT. Output is JSON (strings, exact decimals) unless --table.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from decimal import Decimal, InvalidOperation

from .analytics import cashflow_rows, price_report, yield_report
from .instruments import YieldConvention
from .marketdata import load_marketdata, load_orderbook
from .pricing import Pricer
from .reports import (clearing_report, curve_price_report, elasticity_report, fit_report,
                      spread_report)
from .termsheet import TermSheetError, load_termsheet


def _date(s: str) -> date:
    try:
        return date.fromisoformat(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid date {s!r}; use YYYY-MM-DD") from None


def _dec(s: str) -> Decimal:
    try:
        d = Decimal(s)
    except InvalidOperation:
        raise argparse.ArgumentTypeError(f"invalid number {s!r}") from None
    if not d.is_finite():
        raise argparse.ArgumentTypeError(f"invalid number {s!r}")
    return d


def _conv(s: str) -> YieldConvention:
    try:
        return YieldConvention.parse(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bondpricer", description="Deterministic bond pricing engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def table(p: argparse.ArgumentParser) -> None:
        p.add_argument("--table", action="store_true", help="human-readable output instead of JSON")

    def bond_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("termsheet", help="path to a .json / .yaml term sheet")
        p.add_argument("--settle", type=_date, required=True, help="settlement date YYYY-MM-DD")
        table(p)

    def common(p: argparse.ArgumentParser) -> None:
        bond_args(p)
        p.add_argument("--convention", type=_conv, default=None,
                       help="override yield convention: periodic | xirr")

    p = sub.add_parser("price", help="price (and risk) from a yield")
    common(p)
    p.add_argument("--yield-pct", type=_dec, required=True, help="yield in percent, e.g. 7.5")
    p = sub.add_parser("yield", help="yield (and yield-to-worst) from a price")
    common(p)
    p.add_argument("--price", type=_dec, required=True, help="price per 100 outstanding")
    p.add_argument("--dirty", action="store_true", help="the price is dirty (default: clean)")
    p = sub.add_parser("cashflows", help="remaining cash flows after settlement")
    common(p)

    p = sub.add_parser("curve-price", help="price on a zero curve (fixed or floating), with z-spread")
    bond_args(p)
    p.add_argument("--market", required=True, help="curve (+fixings) file")
    p.add_argument("--spread-bps", type=_dec, default=Decimal(0), help="z-spread in basis points")
    p = sub.add_parser("spread", help="z-spread (bp) from a price")
    bond_args(p)
    p.add_argument("--market", required=True)
    p.add_argument("--price", type=_dec, required=True)
    p.add_argument("--dirty", action="store_true")

    p = sub.add_parser("clear", help="clear an order book against an issue size")
    p.add_argument("--orders", required=True)
    p.add_argument("--size", type=_dec, required=True, help="issue size (face amount)")
    p.add_argument("--max-yield-pct", type=_dec, default=None, help="issuer's maximum acceptable yield")
    p.add_argument("--lot", type=_dec, default=None, help="allocation lot (default: from the file, else 1)")
    p.add_argument("--termsheet", default=None, help="optional: translate yields into cash proceeds")
    p.add_argument("--settle", type=_date, default=None)
    table(p)
    p = sub.add_parser("elasticity", help="price elasticity of demand from a yield elasticity")
    bond_args(p)
    p.add_argument("--yield-pct", type=_dec, required=True)
    p.add_argument("--eps", type=_dec, required=True, help="yield elasticity of demand (> 0)")
    p = sub.add_parser("fit-demand", help="fit a constant-elasticity model to an order book")
    p.add_argument("--orders", required=True)
    table(p)
    return ap


def _print_table(rep: dict) -> None:
    for k, v in rep.items():
        if k in ("cashflows", "allocations"):
            continue
        if isinstance(v, list):
            for o in v:
                print(f"{k}: " + ", ".join(f"{a}={b}" for a, b in o.items()))
        else:
            print(f"{k:34s} {v}")
    for key in ("cashflows", "allocations"):
        rows = rep.get(key)
        if rows:
            print("\n" + "  ".join(f"{h:>14s}" for h in rows[0]))
            for r in rows:
                print("  ".join(f"{str(v):>14s}" for v in r.values()))


def _run(args) -> dict:
    if args.cmd == "clear":
        book, file_lot = load_orderbook(args.orders)
        bond = load_termsheet(args.termsheet).bond if args.termsheet else None
        if bond is not None and args.settle is None:
            raise ValueError("--settle is required together with --termsheet")
        return clearing_report(book, args.size, lot=args.lot if args.lot is not None else file_lot,
                               max_yield=None if args.max_yield_pct is None else args.max_yield_pct / 100,
                               bond=bond, settle=args.settle)
    if args.cmd == "fit-demand":
        return fit_report(load_orderbook(args.orders)[0])

    ts = load_termsheet(args.termsheet)
    bond = ts.bond
    if args.cmd == "price":
        rep = price_report(bond, args.settle, args.yield_pct / 100, args.convention)
    elif args.cmd == "yield":
        rep = yield_report(bond, args.settle, args.price, "dirty" if args.dirty else "clean", args.convention)
    elif args.cmd == "cashflows":
        p = Pricer(bond, args.settle, convention=args.convention)
        rep = {"settlement": args.settle.isoformat(), "cashflows": cashflow_rows(p, Decimal(0))}
        for r in rep["cashflows"]:               # at y=0 discounting is meaningless: drop those columns
            r.pop("discount_factor"); r.pop("pv")
    elif args.cmd == "curve-price":
        md = load_marketdata(args.market)
        rep = curve_price_report(bond, args.settle, md.curve, args.spread_bps, md.fixings)
    elif args.cmd == "spread":
        md = load_marketdata(args.market)
        rep = spread_report(bond, args.settle, md.curve, args.price, "dirty" if args.dirty else "clean", md.fixings)
    else:  # elasticity
        rep = elasticity_report(bond, args.settle, args.yield_pct / 100, args.eps)
    return {"name": ts.name, **rep} if ts.name else rep


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rep = _run(args)
    except (TermSheetError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    try:
        if getattr(args, "table", False):
            _print_table(rep)
        else:
            print(json.dumps(rep, indent=2))
        sys.stdout.flush()
    except BrokenPipeError:               # e.g. `... | head`: not an error, but don't print a traceback
        import os
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return 0


if __name__ == "__main__":
    sys.exit(main())
