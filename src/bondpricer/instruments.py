"""Term-sheet model for a fixed-rate bond: bullet or amortizing, optionally callable/puttable."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, localcontext
from enum import Enum

from .calendars import BusinessDayConvention, Calendar, weekends_only
from .daycount import DayCount

VALID_FREQUENCIES = (1, 2, 4, 12)


def to_decimal(x) -> Decimal:
    """Convert via str so floats like 0.0575 become Decimal('0.0575'), not binary noise."""
    if isinstance(x, Decimal):
        return x
    if isinstance(x, bool):
        raise TypeError("a boolean is not a number")
    if isinstance(x, float):
        return Decimal(repr(x))
    return Decimal(str(x))


class YieldConvention(str, Enum):
    """How a quoted yield maps to discount factors."""
    PERIODIC = "PERIODIC"            # street: y/f compounding, exponents in coupon periods
    ACT365_ANNUAL = "ACT365_ANNUAL"  # XIRR-style: (1+y)^(-days/365) on actual payment dates

    @classmethod
    def parse(cls, text: str) -> "YieldConvention":
        key = text.strip().upper().replace(" ", "_").replace("-", "_")
        aliases = {"PERIODIC": cls.PERIODIC, "STREET": cls.PERIODIC, "ISMA": cls.PERIODIC,
                   "ACT365_ANNUAL": cls.ACT365_ANNUAL, "XIRR": cls.ACT365_ANNUAL,
                   "ACT/365": cls.ACT365_ANNUAL, "ACT_365": cls.ACT365_ANNUAL}
        try:
            return aliases[key]
        except KeyError:
            raise ValueError(f"Unknown yield convention: {text!r}") from None


@dataclass(frozen=True)
class Amortization:
    """Principal repayment of `fraction` of ORIGINAL face on a coupon date."""
    payment_date: date
    fraction: Decimal

    def __post_init__(self) -> None:
        object.__setattr__(self, "fraction", to_decimal(self.fraction))
        if not (Decimal(0) < self.fraction < Decimal(1)):
            raise ValueError(f"amortization fraction must be in (0, 1), got {self.fraction}")


@dataclass(frozen=True)
class ExerciseOption:
    """Early redemption of ALL outstanding principal at `price` per 100 outstanding."""
    exercise_date: date
    price: Decimal

    def __post_init__(self) -> None:
        object.__setattr__(self, "price", to_decimal(self.price))
        if self.price <= 0:
            raise ValueError("exercise price must be positive")


@dataclass(frozen=True)
class FloatingSpec:
    """Floating coupon: clamp(index + spread, floor, cap); all values are annual fractions."""
    spread: Decimal
    floor: Decimal | None = None
    cap: Decimal | None = None
    index: str | None = None          # label only (e.g. "MIBOR"); projection uses the supplied curve

    def __post_init__(self) -> None:
        object.__setattr__(self, "spread", to_decimal(self.spread))
        if self.floor is not None:
            object.__setattr__(self, "floor", to_decimal(self.floor))
        if self.cap is not None:
            object.__setattr__(self, "cap", to_decimal(self.cap))
        if not (Decimal(-1) < self.spread < Decimal(1)):
            raise ValueError("floating spread must be within (-1, 1) as a fraction (0.0150 = 150bp)")
        if self.floor is not None and self.cap is not None and self.floor > self.cap:
            raise ValueError("floating floor must not exceed cap")


@dataclass(frozen=True)
class Bond:
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal              # annual nominal fraction, e.g. Decimal("0.0575"); 0 => zero-coupon
    frequency: int = 2                # coupons (and PERIODIC compounding) per year
    day_count: DayCount = DayCount.THIRTY_360_US
    face: Decimal = Decimal(100)
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar: Calendar = field(default_factory=weekends_only)
    end_of_month: bool = False
    first_coupon_date: date | None = None   # set for a long first stub; must be a regular date
    amortization: tuple[Amortization, ...] = ()
    calls: tuple[ExerciseOption, ...] = ()
    puts: tuple[ExerciseOption, ...] = ()
    yield_convention: YieldConvention = YieldConvention.PERIODIC
    floating: FloatingSpec | None = None    # if set, coupon_rate must be 0 and pricing needs a curve

    def __post_init__(self) -> None:
        object.__setattr__(self, "coupon_rate", to_decimal(self.coupon_rate))
        object.__setattr__(self, "face", to_decimal(self.face))
        if self.issue_date >= self.maturity_date:
            raise ValueError("issue_date must be before maturity_date")
        if self.frequency not in VALID_FREQUENCIES:
            raise ValueError(f"frequency must be one of {VALID_FREQUENCIES}")
        if not (Decimal(0) <= self.coupon_rate <= Decimal(1)):
            raise ValueError("coupon_rate must be within [0, 1] (as a fraction, 0.0575 = 5.75%)")
        if self.face <= 0:
            raise ValueError("face must be positive")
        if self.floating is not None and self.coupon_rate != 0:
            raise ValueError("a floating-rate bond must have coupon_rate 0 (its coupon comes from `floating`)")
        if self.first_coupon_date is not None and not (
            self.issue_date < self.first_coupon_date <= self.maturity_date
        ):
            raise ValueError("first_coupon_date must be after issue and not after maturity")

        amort = tuple(sorted(self.amortization, key=lambda a: a.payment_date))
        calls = tuple(sorted(self.calls, key=lambda o: o.exercise_date))
        puts = tuple(sorted(self.puts, key=lambda o: o.exercise_date))
        object.__setattr__(self, "amortization", amort)
        object.__setattr__(self, "calls", calls)
        object.__setattr__(self, "puts", puts)

        dates = [a.payment_date for a in amort]
        if len(set(dates)) != len(dates):
            raise ValueError("duplicate amortization dates")
        for d in dates:
            if not (self.issue_date < d < self.maturity_date):
                raise ValueError(f"amortization date {d} must be strictly between issue and maturity "
                                 "(maturity repays the remaining principal automatically)")
        with localcontext() as ctx:
            ctx.prec = 50
            total = sum((a.fraction for a in amort), Decimal(0))
        if total >= 1:
            raise ValueError(f"amortization fractions sum to {total} >= 1: nothing left for maturity")
        for label, opts in (("call", calls), ("put", puts)):
            ds = [o.exercise_date for o in opts]
            if len(set(ds)) != len(ds):
                raise ValueError(f"duplicate {label} dates")
            for d in ds:
                if not (self.issue_date < d < self.maturity_date):
                    raise ValueError(f"{label} date {d} must be strictly between issue and maturity")
