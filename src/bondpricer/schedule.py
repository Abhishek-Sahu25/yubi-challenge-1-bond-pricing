"""Coupon schedule generation.

Regular dates are generated BACKWARD from maturity, each computed directly from
the maturity date (never chained) so month-end clamping cannot drift:
    reg_k = add_months(maturity, -k * 12/freq, end_of_month)
The first period is a short stub if issue is not on the grid; a long first
stub is obtained by giving ``first_coupon_date`` (an earlier grid date is skipped).

Accrual uses UNADJUSTED dates; only ``pay_date`` is business-day adjusted.
``length`` is the period length in nominal coupon periods (1 for regular,
<1 short stub, >1 long stub), measured on the regular grid.

Amortization: ``outstanding`` is the fraction of ORIGINAL face outstanding during
the period (coupons accrue on it); ``redemption`` is the fraction of original face
repaid at the period end (the last period repays everything left).
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal, localcontext
from fractions import Fraction

from .dates import add_months
from .daycount import DayCount, year_fraction
from .instruments import Bond


@dataclass(frozen=True)
class Period:
    start: date
    end: date
    pay_date: date
    length: Fraction
    outstanding: Decimal = Decimal(1)
    redemption: Decimal = Decimal(1)


@dataclass(frozen=True)
class Schedule:
    bond: Bond
    grid: tuple[date, ...]       # regular dates, ascending, grid[0] <= issue, grid[-1] == maturity
    periods: tuple[Period, ...]

    def period_index(self, settle: date) -> int:
        for i, p in enumerate(self.periods):
            if p.start <= settle < p.end:
                return i
        raise ValueError(f"settlement {settle} is outside [{self.periods[0].start}, {self.periods[-1].end})")

    def periods_between(self, start: date, end: date) -> Fraction:
        """Length of [start, end] in nominal coupon periods, using the regular grid.

        Visits only the grid segments that overlap [start, end] (bisect to the first one), so a schedule
        build is O(n log n) rather than O(n^2).
        """
        total = Fraction(0)
        grid = self.grid
        i = max(bisect_right(grid, start) - 1, 0)
        while i + 1 < len(grid) and grid[i] < end:
            a, b = grid[i], grid[i + 1]
            lo, hi = max(a, start), min(b, end)
            if hi > lo:
                total += Fraction((hi - lo).days, (b - a).days)
            i += 1
        return total

    def accrual_year_fraction(self, start: date, end: date) -> Decimal:
        b = self.bond
        if b.day_count is DayCount.ACT_ACT_ICMA:
            f = self.periods_between(start, end)
            return Decimal(f.numerator) / (Decimal(f.denominator) * b.frequency)
        return year_fraction(start, end, b.day_count)

    def truncated(self, exercise_date: date, price: Decimal) -> "Schedule":
        """Schedule that redeems ALL outstanding principal at `price`/100 on exercise_date."""
        idx = next((i for i, p in enumerate(self.periods) if p.end == exercise_date), None)
        if idx is None or idx == len(self.periods) - 1:
            raise ValueError(f"exercise date {exercise_date} must be a coupon date before maturity")
        kept = list(self.periods[: idx + 1])
        with localcontext() as ctx:
            ctx.prec = 50
            kept[-1] = replace(kept[-1], redemption=kept[-1].outstanding * price / Decimal(100))
        return Schedule(bond=self.bond, grid=self.grid, periods=tuple(kept))


def build_schedule(bond: Bond) -> Schedule:
    step = 12 // bond.frequency
    grid: list[date] = []
    k = 0
    while True:
        g = add_months(bond.maturity_date, -k * step, bond.end_of_month)
        grid.append(g)
        if g <= bond.issue_date:
            break
        k += 1
    grid.reverse()

    regular = [g for g in grid if g > bond.issue_date]
    if bond.first_coupon_date is not None:
        if bond.first_coupon_date not in regular:
            raise ValueError(
                f"first_coupon_date {bond.first_coupon_date} is not a regular coupon date "
                f"of this schedule (regular dates: {regular[0]} ... {regular[-1]})"
            )
        regular = [g for g in regular if g >= bond.first_coupon_date]

    nodes = [bond.issue_date] + regular
    base = Schedule(bond=bond, grid=tuple(grid), periods=())
    raw = [
        Period(start=s, end=e,
               pay_date=bond.calendar.adjust(e, bond.business_day_convention),
               length=base.periods_between(s, e))
        for s, e in zip(nodes, nodes[1:])
    ]

    interior_ends = {p.end for p in raw[:-1]}
    for label, items, attr in (("amortization", bond.amortization, "payment_date"),
                               ("call", bond.calls, "exercise_date"),
                               ("put", bond.puts, "exercise_date")):
        bad = sorted(getattr(i, attr) for i in items if getattr(i, attr) not in interior_ends)
        if bad:
            sample = ", ".join(str(d) for d in sorted(interior_ends)[:4])
            raise ValueError(f"{label} date(s) {[str(d) for d in bad]} are not coupon dates before "
                             f"maturity (e.g. valid: {sample}, ...)")

    amort = {a.payment_date: a.fraction for a in bond.amortization}
    periods: list[Period] = []
    with localcontext() as ctx:
        ctx.prec = 50
        outstanding = Decimal(1)
        for i, p in enumerate(raw):
            redemption = outstanding if i == len(raw) - 1 else amort.get(p.end, Decimal(0))
            periods.append(replace(p, outstanding=outstanding, redemption=redemption))
            outstanding = outstanding - redemption
    return Schedule(bond=bond, grid=tuple(grid), periods=tuple(periods))
