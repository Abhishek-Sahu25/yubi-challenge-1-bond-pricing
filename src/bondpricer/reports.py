"""JSON-ready report builders for curve pricing, demand and auctions."""
from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext
from typing import Literal, Mapping

from .analytics import PREC, _pct, _q
from .curve import Curve
from .curve_pricing import effective_risk, price_on_curve, spread_from_price
from .demand import (ClearingResult, OrderBook, clear_order_book, fit_constant_elasticity,
                     price_elasticity)
from .instruments import Bond
from .pricing import Pricer


def _bp(x: Decimal, places: int = 4) -> str:
    with localcontext() as ctx:
        ctx.prec = PREC
        return _q(x * 10000, places)


def curve_price_report(bond: Bond, settle: date, curve: Curve, spread_bp=0,
                       fixings: Mapping[date, Decimal] | None = None) -> dict:
    s = Decimal(spread_bp) / 10000
    px = price_on_curve(bond, settle, curve, spread=s, fixings=fixings)
    risk = effective_risk(bond, settle, curve, spread=s, fixings=fixings)
    rows = []
    with localcontext() as ctx:
        ctx.prec = PREC
        for f, df in zip(px.projection.cashflows, px.discount_factors):
            rows.append({"pay_date": f.pay_date.isoformat(), "coupon_rate_percent": _pct(f.rate, 6),
                         "coupon": _q(f.coupon, 6), "principal": _q(f.principal, 6),
                         "total": _q(f.amount, 6), "discount_factor": _q(df, 10),
                         "pv": _q(f.amount * df, 8)})
    return {"settlement": settle.isoformat(), "curve_valuation_date": curve.valuation_date.isoformat(),
            "floating": bond.floating is not None, "z_spread_bp": _q(Decimal(spread_bp), 4),
            "outstanding_fraction": str(px.projection.outstanding),
            "clean_price": _q(px.clean, 8), "dirty_price": _q(px.dirty, 8), "accrued_interest": _q(px.accrued, 8),
            "effective_duration": _q(risk.duration, 8), "effective_convexity": _q(risk.convexity, 8),
            "dv01_parallel": _q(risk.dv01, 8), "cashflows": rows}


def spread_report(bond: Bond, settle: date, curve: Curve, price, kind: Literal["clean", "dirty"] = "clean",
                  fixings: Mapping[date, Decimal] | None = None) -> dict:
    s = spread_from_price(bond, settle, curve, price, kind, fixings=fixings)
    back = price_on_curve(bond, settle, curve, spread=s, fixings=fixings)
    return {"settlement": settle.isoformat(), "input_price": str(Decimal(price)), "input_price_kind": kind,
            "z_spread_bp": _bp(s), "repriced_clean": _q(back.clean, 8), "repriced_dirty": _q(back.dirty, 8)}


def clearing_report(book: OrderBook, size, *, lot=1, max_yield=None,
                    bond: Bond | None = None, settle: date | None = None) -> dict:
    res: ClearingResult = clear_order_book(book, size, max_yield=max_yield, lot=lot)
    out = {
        "filled": res.filled, "size": str(res.size), "allocated": str(res.allocated),
        "shortfall": str(res.shortfall),
        "clearing_yield_percent": _pct(res.clearing_yield) if res.clearing_yield is not None else None,
        "pay_as_bid_avg_yield_percent": _pct(res.pay_as_bid_yield) if res.pay_as_bid_yield is not None else None,
        "bid_to_cover": _q(res.bid_to_cover, 4) if res.bid_to_cover is not None else None,
        "allocations": [{"order": a.index, "investor": a.investor, "bid_yield_percent": _pct(a.bid_yield),
                         "requested": str(a.requested), "allocated": str(a.allocated)}
                        for a in res.allocations],
    }
    if bond is not None and settle is not None and res.allocations:
        with localcontext() as ctx:
            ctx.prec = PREC
            pr = Pricer(bond, settle)
            cache: dict[Decimal, Decimal] = {}
            dirty = lambda y: cache.setdefault(y, pr.price_from_yield(y).dirty)
            uniform = sum((a.allocated * dirty(res.clearing_yield) / 100 for a in res.allocations), Decimal(0))
            pab = sum((a.allocated * dirty(a.bid_yield) / 100 for a in res.allocations), Decimal(0))
            out["cash_proceeds_uniform_price"] = _q(uniform, 2)
            out["cash_proceeds_pay_as_bid"] = _q(pab, 2)
            out["clearing_clean_price"] = _q(pr.price_from_yield(res.clearing_yield).clean, 8)
    return out


def elasticity_report(bond: Bond, settle: date, y: Decimal, eps) -> dict:
    p = Pricer(bond, settle)
    e = price_elasticity(p, y, eps)
    r = p.price_from_yield(y)
    k = p.risk(y)
    with localcontext() as ctx:
        ctx.prec = PREC
        return {"settlement": settle.isoformat(), "yield_percent": _pct(y), "yield_elasticity": str(Decimal(eps)),
                "clean_price": _q(r.clean, 8), "modified_duration": _q(k.modified, 8),
                "price_elasticity_of_demand": _q(e, 6),
                "demand_change_for_1pct_price_rise_percent": _q(e, 4)}


def fit_report(book: OrderBook) -> dict:
    f = fit_constant_elasticity(book)
    with localcontext() as ctx:
        ctx.prec = PREC
        return {"points": f.points, "yield_elasticity": _q(f.model.eps, 6), "r_squared": _q(f.r_squared, 6),
                "q0": _q(f.model.q0, 2), "y0_percent": _pct(f.model.y0)}
