"""Pricing on a zero curve: fixed and floating-rate bonds, z-spread, effective duration.

Discounting:  DF_s(pay) / DF_s(settle)  with  DF_s(d) = DF(d) * exp(-s * (d - val)/365)
(s = continuously-compounded z-spread). Cash flows are paid on their business-day
ADJUSTED dates. Prices are per 100 of outstanding principal at settlement.

Floating coupons (single-curve projection, index accrued ACT/365):
    index_i = observed fixing for the period start if start < curve.valuation_date,
              else the simple forward of the curve over [start, end]
    rate_i  = clamp(index_i + spread, floor, cap),   coupon_i = 100 * out_i * rate_i * yf_i / out_settle
A period that began before the curve date and has no fixing is an ERROR (never guessed).
Fixings are keyed by the (unadjusted) period START date.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from typing import Literal, Mapping

from .curve import Curve
from .instruments import Bond, ExerciseOption
from .pricing import PAY_WINDOW_MSG
from .schedule import build_schedule
from .solver import brent

PREC = 50
ZERO, ONE, HUNDRED, D365 = Decimal(0), Decimal(1), Decimal(100), Decimal(365)


@dataclass(frozen=True)
class CurveCashFlow:
    pay_date: date
    rate: Decimal        # annual coupon rate applied to this period
    coupon: Decimal      # per 100 outstanding at settlement
    principal: Decimal
    amount: Decimal


@dataclass(frozen=True)
class Projection:
    outstanding: Decimal
    accrued: Decimal
    cashflows: tuple[CurveCashFlow, ...]


@dataclass(frozen=True)
class CurvePrice:
    clean: Decimal
    dirty: Decimal
    accrued: Decimal
    discount_factors: tuple[Decimal, ...]     # DF_s(pay)/DF_s(settle), aligned with cash flows
    projection: Projection


def _period_rate(bond: Bond, start: date, end: date, curve: Curve,
                 fixings: Mapping[date, Decimal] | None) -> Decimal:
    spec = bond.floating
    if spec is None:
        return bond.coupon_rate
    if start < curve.valuation_date:
        if not fixings or start not in fixings:
            raise ValueError(f"missing index fixing for the floating period starting {start} "
                             f"(it began before the curve date {curve.valuation_date})")
        index = Decimal(fixings[start])
    else:
        index = curve.forward_rate(start, end)
    rate = index + spec.spread
    if spec.floor is not None:
        rate = max(rate, spec.floor)
    if spec.cap is not None:
        rate = min(rate, spec.cap)
    return rate


def project_cashflows(bond: Bond, settle: date, curve: Curve, *,
                      fixings: Mapping[date, Decimal] | None = None,
                      exercise: ExerciseOption | None = None) -> Projection:
    sched = build_schedule(bond)
    if exercise is not None:
        sched = sched.truncated(exercise.exercise_date, exercise.price)
    if not (bond.issue_date <= settle < sched.periods[-1].end):
        raise ValueError(f"settlement must satisfy issue_date <= settle < {sched.periods[-1].end}")
    if settle < curve.valuation_date:
        raise ValueError("settlement must not be before the curve valuation date")
    with localcontext() as ctx:
        ctx.prec = PREC
        idx = sched.period_index(settle)
        cur = sched.periods[idx]
        if cur.pay_date <= settle:
            raise ValueError(PAY_WINDOW_MSG.format(settle=settle, pay=cur.pay_date, end=cur.end))
        out = cur.outstanding
        cur_rate = _period_rate(bond, cur.start, cur.end, curve, fixings)
        accrued = HUNDRED * cur_rate * sched.accrual_year_fraction(cur.start, settle)
        flows = []
        for i in range(idx, len(sched.periods)):
            p = sched.periods[i]
            rate = cur_rate if i == idx else _period_rate(bond, p.start, p.end, curve, fixings)
            coupon = HUNDRED * p.outstanding * rate * sched.accrual_year_fraction(p.start, p.end) / out
            principal = HUNDRED * p.redemption / out
            flows.append(CurveCashFlow(p.pay_date, rate, coupon, principal, coupon + principal))
    return Projection(out, accrued, tuple(flows))


def _discount_factors(curve: Curve, settle: date, flows, spread: Decimal) -> tuple[Decimal, ...]:
    with localcontext() as ctx:
        ctx.prec = PREC
        base = curve.df(settle)
        return tuple(
            curve.df(f.pay_date) / base * (-spread * Decimal((f.pay_date - settle).days) / D365).exp()
            for f in flows
        )


def price_from_projection(proj: Projection, curve: Curve, settle: date, spread=ZERO) -> CurvePrice:
    spread = Decimal(spread)
    with localcontext() as ctx:
        ctx.prec = PREC
        dfs = _discount_factors(curve, settle, proj.cashflows, spread)
        dirty = sum((f.amount * d for f, d in zip(proj.cashflows, dfs)), ZERO)
        return CurvePrice(dirty - proj.accrued, dirty, proj.accrued, dfs, proj)


def price_on_curve(bond: Bond, settle: date, curve: Curve, *, spread=ZERO,
                   fixings: Mapping[date, Decimal] | None = None,
                   exercise: ExerciseOption | None = None) -> CurvePrice:
    proj = project_cashflows(bond, settle, curve, fixings=fixings, exercise=exercise)
    return price_from_projection(proj, curve, settle, spread)


def spread_from_price(bond: Bond, settle: date, curve: Curve, price,
                      kind: Literal["clean", "dirty"] = "clean", *,
                      fixings: Mapping[date, Decimal] | None = None,
                      exercise: ExerciseOption | None = None,
                      xtol: Decimal = Decimal("1e-18")) -> Decimal:
    """Continuously-compounded z-spread that reprices the bond to `price` (strictly monotone => unique)."""
    price = Decimal(price)
    if price <= 0:
        raise ValueError("price must be positive")
    proj = project_cashflows(bond, settle, curve, fixings=fixings, exercise=exercise)
    with localcontext() as ctx:
        ctx.prec = PREC
        target = price + proj.accrued if kind == "clean" else price
        g = lambda s: price_from_projection(proj, curve, settle, s).dirty - target
        lo, hi, step = Decimal("-0.05"), Decimal("0.05"), Decimal("0.05")
        n = 0
        while g(lo) < 0:
            hi, lo = lo, lo - step
            step *= 2
            n += 1
            if n > 12:
                raise ValueError("no spread reproduces this price")
        n = 0
        while g(hi) > 0:
            lo, hi = hi, hi + step
            step *= 2
            n += 1
            if n > 12:
                raise ValueError("no spread reproduces this price")
        return brent(g, lo, hi, xtol=xtol)


@dataclass(frozen=True)
class EffectiveRisk:
    duration: Decimal      # years: -(P- - ... ) full revaluation under +/- parallel curve shift
    convexity: Decimal
    dv01: Decimal          # price change per +1bp parallel shift (sign: negative for ordinary bonds)


def effective_risk(bond: Bond, settle: date, curve: Curve, *, spread=ZERO,
                   fixings: Mapping[date, Decimal] | None = None,
                   exercise: ExerciseOption | None = None, shift_bp=1) -> EffectiveRisk:
    """Full revaluation under +/- parallel zero-rate shifts (floating coupons re-project)."""
    h = Decimal(shift_bp) / Decimal(10000)
    p0 = price_on_curve(bond, settle, curve, spread=spread, fixings=fixings, exercise=exercise).dirty
    pu = price_on_curve(bond, settle, curve.shifted(shift_bp), spread=spread, fixings=fixings, exercise=exercise).dirty
    pd = price_on_curve(bond, settle, curve.shifted(-Decimal(shift_bp)), spread=spread, fixings=fixings,
                        exercise=exercise).dirty
    with localcontext() as ctx:
        ctx.prec = PREC
        return EffectiveRisk(duration=(pd - pu) / (2 * h * p0),
                             convexity=(pu + pd - 2 * p0) / (h * h * p0),
                             dv01=(pu - pd) / (2 * Decimal(shift_bp)))
