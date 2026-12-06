"""Higher-level analytics and report builders (shared by the CLI and later the API)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from typing import Literal, Sequence

from .instruments import Bond, YieldConvention
from .pricing import PREC, Pricer
from .solver import brent

D0 = Decimal(0)


# ---------------------------------------------------------------- XIRR
def xirr(flows: Sequence[tuple[date, Decimal]]) -> Decimal:
    """Rate r with sum_i amount_i * (1+r)^(-(d_i - d_0)/365) = 0 (Excel XIRR definition).

    Requires exactly one sign change in date order, otherwise the root is not unique.
    """
    flows = sorted(((d, Decimal(a)) for d, a in flows), key=lambda x: x[0])
    signs = [a > 0 for _, a in flows if a != 0]
    if len(signs) < 2 or sum(1 for a, b in zip(signs, signs[1:]) if a != b) != 1:
        raise ValueError("xirr needs flows with exactly one sign change (one outflow phase, one inflow phase)")
    d0 = flows[0][0]
    with localcontext() as ctx:
        ctx.prec = PREC
        def f(r: Decimal) -> Decimal:
            base = Decimal(1) + r
            return sum((a * base ** (-(Decimal((d - d0).days) / Decimal(365))) for d, a in flows), D0)
        grid = [Decimal("-0.999999")] + [Decimal(x) / 1000 for x in
                (-900, -500, -200, -50, 0, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 100000, 1000000)]
        for lo, hi in zip(grid, grid[1:]):
            flo, fhi = f(lo), f(hi)
            if flo == 0:
                return lo
            if (flo > 0) != (fhi > 0):
                return brent(f, lo, hi)
    raise ValueError("xirr: no root found")


# ---------------------------------------------------------------- yield-to-worst
@dataclass(frozen=True)
class OptionYield:
    kind: str            # "call" | "put"
    exercise_date: date
    price: Decimal
    yield_: Decimal


@dataclass(frozen=True)
class YieldAnalysis:
    ytm: Decimal
    options: tuple[OptionYield, ...]
    ytw: Decimal
    ytw_to: str          # "maturity" or "call YYYY-MM-DD"


def yield_analysis(bond: Bond, settle: date, price, kind: Literal["clean", "dirty"] = "clean",
                   convention: YieldConvention | None = None) -> YieldAnalysis:
    """YTM, yield-to-call/put for every option still ahead of settlement, and yield-to-worst.

    Worst is the minimum over maturity and issuer CALLS (puts are investor options and
    can only help, so they are reported but excluded from 'worst').
    """
    price = Decimal(price)
    ytm = Pricer(bond, settle, convention=convention).yield_from_price(price, kind)
    opts: list[OptionYield] = []
    for label, items in (("call", bond.calls), ("put", bond.puts)):
        for o in items:
            if o.exercise_date <= settle:
                continue
            p = Pricer(bond, settle, convention=convention, exercise=o)
            opts.append(OptionYield(label, o.exercise_date, o.price, p.yield_from_price(price, kind)))
    worst, worst_to = ytm, "maturity"
    for o in opts:
        if o.kind == "call" and o.yield_ < worst:
            worst, worst_to = o.yield_, f"call {o.exercise_date.isoformat()}"
    return YieldAnalysis(ytm, tuple(opts), worst, worst_to)


# ---------------------------------------------------------------- reports (JSON-ready)
def _q(x: Decimal, places: int) -> str:
    return format(x.quantize(Decimal(1).scaleb(-places)), "f")


def _pct(y: Decimal, places: int = 6) -> str:
    with localcontext() as ctx:
        ctx.prec = PREC
        return _q(y * 100, places)


def _common(bond: Bond, p: Pricer) -> dict:
    return {
        "settlement": p.settle.isoformat(),
        "yield_convention": p.convention.value,
        "outstanding_fraction": str(p.outstanding),
        "outstanding_face": _q(bond.face * p.outstanding, 2),
    }


def cashflow_rows(p: Pricer, y: Decimal) -> list[dict]:
    with localcontext() as ctx:
        ctx.prec = PREC
        base = Decimal(1) + y / p.m
        rows = []
        for cf in p.cashflows:
            df = base ** (-cf.tau)
            rows.append({
                "pay_date": cf.pay_date.isoformat(),
                "coupon": _q(cf.coupon, 6), "principal": _q(cf.principal, 6), "total": _q(cf.amount, 6),
                "tau": _q(cf.tau, 8), "discount_factor": _q(df, 10), "pv": _q(cf.amount * df, 8),
            })
        return rows


def price_report(bond: Bond, settle: date, y: Decimal, convention: YieldConvention | None = None) -> dict:
    p = Pricer(bond, settle, convention=convention)
    r = p.price_from_yield(y)
    k = p.risk(y)
    return {
        **_common(bond, p),
        "yield_percent": _pct(y),
        "clean_price": _q(r.clean, 8), "dirty_price": _q(r.dirty, 8), "accrued_interest": _q(r.accrued, 8),
        "macaulay_duration": _q(k.macaulay, 8), "modified_duration": _q(k.modified, 8),
        "convexity": _q(k.convexity, 8), "dv01": _q(k.dv01, 8),
        "cashflows": cashflow_rows(p, y),
    }


def yield_report(bond: Bond, settle: date, price, kind: Literal["clean", "dirty"] = "clean",
                 convention: YieldConvention | None = None) -> dict:
    a = yield_analysis(bond, settle, price, kind, convention)
    p = Pricer(bond, settle, convention=convention)
    out = {
        **_common(bond, p),
        "input_price": str(Decimal(price)), "input_price_kind": kind,
        "ytm_percent": _pct(a.ytm),
        "yield_to_worst_percent": _pct(a.ytw), "yield_to_worst_to": a.ytw_to,
        "options": [{"kind": o.kind, "date": o.exercise_date.isoformat(), "price": str(o.price),
                     "yield_percent": _pct(o.yield_)} for o in a.options],
    }
    out["modified_duration_at_ytm"] = _q(p.risk(a.ytm).modified, 8)
    return out
