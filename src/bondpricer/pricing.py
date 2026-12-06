"""Reference pricing engine (exact Decimal, 50-digit working precision).

Prices are quoted per 100 of OUTSTANDING principal at settlement (equals face for
bullet bonds). Cash flows after settlement are scaled by 1 / outstanding(settle).

PERIODIC (street / ISMA) yield convention
-----------------------------------------
Yield y is an annual nominal rate compounded ``f`` times a year. For a
settlement date inside coupon period c (start ps, end pe):

    accrued_yf = yf(ps, settle)             accrued   = 100 * rate * accrued_yf
    alpha      = accrued_yf / yf(ps, pe)    (fraction of the period elapsed)
    w          = (1 - alpha) * L_c          (periods until the next cash flow)
    tau_j      = w + sum of L for later periods   (j-th remaining cash flow)
    dirty(y)   = sum_j CF_j * (1 + y/f)^(-tau_j)
    clean      = dirty - accrued

ACT365_ANNUAL (XIRR-style, common for Indian corporate bonds)
-------------------------------------------------------------
    tau_j = (pay_date_j - settle).days / 365,   m = 1,   dirty(y) = sum_j CF_j (1+y)^(-tau_j)
Here the business-day-ADJUSTED payment dates move the discount exponents.

Coupons accrue on the outstanding principal of each period. A cash flow whose
(unadjusted) period end is <= settlement belongs to the seller.

Payment-date window: Modified-Following/Preceding can pull a payment date EARLIER than the accrual end. A
settlement in [pay_date, end) is then ambiguous (the coupon is already paid but its period is not over), so it is
REJECTED for the XIRR-style convention and on a curve, where payment dates matter. The street convention does not
use payment dates and is unaffected. Prices are per
100; Decimal arithmetic uses the ambient context, so callers combining results
should use a context with >= 50 digits (or a tolerance) -- see tests.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from typing import Literal

from .instruments import Bond, ExerciseOption, YieldConvention
from .schedule import Schedule, build_schedule
from .solver import brent

PREC = 50
PAY_WINDOW_MSG = ("settlement {settle} falls on/after the adjusted payment date {pay} of the current coupon but "
                  "before its accrual end {end}: ownership of that coupon is ambiguous. Choose another settlement "
                  "date, or use the street (PERIODIC) convention / an UNADJUSTED payment convention")
ZERO, ONE, HUNDRED = Decimal(0), Decimal(1), Decimal(100)


@dataclass(frozen=True)
class CashFlow:
    pay_date: date
    coupon: Decimal      # per 100 of outstanding principal at settlement
    principal: Decimal
    amount: Decimal      # coupon + principal (computed at working precision)
    tau: Decimal         # compounding periods from settlement


@dataclass(frozen=True)
class PriceResult:
    clean: Decimal
    dirty: Decimal
    accrued: Decimal


@dataclass(frozen=True)
class Risk:
    macaulay: Decimal    # years
    modified: Decimal    # years
    convexity: Decimal   # years^2
    dv01: Decimal        # price change per 1bp, per 100 outstanding


class Pricer:
    """Pre-computes cash flows for (bond, settlement) once; evaluates many yields cheaply."""

    def __init__(self, bond: Bond, settle: date, schedule: Schedule | None = None, *,
                 convention: YieldConvention | None = None,
                 exercise: ExerciseOption | None = None):
        if bond.floating is not None:
            raise ValueError("a floating-rate bond has no yield-based price; use price_on_curve "
                             "(curve_pricing.py)")
        self.bond = bond
        self.settle = settle
        self.convention = convention or bond.yield_convention
        self.exercise = exercise
        sched = schedule or build_schedule(bond)
        if exercise is not None:
            sched = sched.truncated(exercise.exercise_date, exercise.price)
        self.schedule = sched
        if not (bond.issue_date <= settle < sched.periods[-1].end):
            raise ValueError(f"settlement must satisfy issue_date <= settle < {sched.periods[-1].end}")
        # compounding periods per year: coupon frequency for PERIODIC, 1 for XIRR-style
        self.m = bond.frequency if self.convention is YieldConvention.PERIODIC else 1
        with localcontext() as ctx:
            ctx.prec = PREC
            self._build()

    def _build(self) -> None:
        b, s = self.bond, self.schedule
        idx = s.period_index(self.settle)
        cur = s.periods[idx]
        if self.convention is YieldConvention.ACT365_ANNUAL and cur.pay_date <= self.settle:
            raise ValueError(PAY_WINDOW_MSG.format(settle=self.settle, pay=cur.pay_date, end=cur.end))
        self.outstanding = cur.outstanding                  # fraction of original face at settlement
        accrued_yf = s.accrual_year_fraction(cur.start, self.settle)
        full_yf = s.accrual_year_fraction(cur.start, cur.end)
        if full_yf == 0:  # degenerate 30/360 stub (e.g. 30-Jan -> 31-Jan)
            alpha = Decimal((self.settle - cur.start).days) / Decimal((cur.end - cur.start).days)
        else:
            alpha = accrued_yf / full_yf
        self.alpha = alpha
        self.accrued = HUNDRED * b.coupon_rate * accrued_yf   # per 100 outstanding (outstanding cancels)

        cfs: list[CashFlow] = []
        tau = (ONE - alpha) * Decimal(cur.length.numerator) / Decimal(cur.length.denominator)
        for i in range(idx, len(s.periods)):
            p = s.periods[i]
            if i > idx:
                tau += Decimal(p.length.numerator) / Decimal(p.length.denominator)
            t = tau if self.convention is YieldConvention.PERIODIC \
                else Decimal((p.pay_date - self.settle).days) / Decimal(365)
            coupon = HUNDRED * p.outstanding * b.coupon_rate * s.accrual_year_fraction(p.start, p.end) / self.outstanding
            principal = HUNDRED * p.redemption / self.outstanding
            cfs.append(CashFlow(p.pay_date, coupon, principal, coupon + principal, t))
        self.cashflows: tuple[CashFlow, ...] = tuple(cfs)

    # -- core valuation ---------------------------------------------------
    def _base(self, y: Decimal) -> Decimal:
        base = ONE + y / self.m
        if base <= 0:
            raise ValueError("yield must satisfy 1 + y/m > 0")
        return base

    def dirty(self, y) -> Decimal:
        y = Decimal(y) if not isinstance(y, Decimal) else y
        with localcontext() as ctx:
            ctx.prec = PREC
            base = self._base(y)
            return sum((cf.amount * base ** (-cf.tau) for cf in self.cashflows), ZERO)

    def price_from_yield(self, y) -> PriceResult:
        with localcontext() as ctx:
            ctx.prec = PREC          # subtract at working precision, else clean rounds to 28 digits
            d = self.dirty(y)
            return PriceResult(clean=d - self.accrued, dirty=d, accrued=self.accrued)

    def risk(self, y) -> Risk:
        y = Decimal(y) if not isinstance(y, Decimal) else y
        m = Decimal(self.m)
        with localcontext() as ctx:
            ctx.prec = PREC
            base = self._base(y)
            p = s1 = s2 = ZERO
            for cf in self.cashflows:
                pv = cf.amount * base ** (-cf.tau)
                p += pv
                s1 += cf.tau * pv
                s2 += cf.tau * (cf.tau + ONE) * pv
            macaulay = s1 / (m * p)
            modified = macaulay / base
            convexity = s2 / (m * m * base * base * p)
            dv01 = modified * p / Decimal(10000)
            return Risk(macaulay, modified, convexity, dv01)

    # -- inverse: yield from price ---------------------------------------
    def yield_from_price(self, price, kind: Literal["clean", "dirty"] = "clean",
                         xtol: Decimal = Decimal("1e-18")) -> Decimal:
        price = Decimal(price) if not isinstance(price, Decimal) else price
        with localcontext() as ctx:
            ctx.prec = PREC
            if price <= 0:
                raise ValueError("price must be positive")
            if not any(cf.tau > 0 and cf.amount > 0 for cf in self.cashflows):
                raise ValueError("the price does not depend on the yield (every cash flow falls at the settlement "
                                 "instant), so no yield can be inferred from it")
            target = price + self.accrued if kind == "clean" else price
            floor = -Decimal(self.m) * Decimal("0.999999")   # keep 1 + y/m > 0
            g = lambda y: self.dirty(y) - target             # strictly decreasing in y

            lo, hi, step = Decimal("0"), Decimal("0.10"), Decimal("0.10")
            while g(lo) < 0:                         # price too low at lo -> lower the yield
                hi, lo = lo, max(lo - step, floor)
                step *= 2
                if lo == floor and g(lo) < 0:
                    raise ValueError("no yield reproduces this price")
            while g(hi) > 0:                         # price too high at hi -> raise the yield
                lo, hi = hi, hi + step
                step *= 2
                if hi > Decimal(10_000):
                    raise ValueError("no yield reproduces this price")
            return brent(g, lo, hi, xtol=xtol)
