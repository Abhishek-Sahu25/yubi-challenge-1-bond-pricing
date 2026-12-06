"""Day-count conventions. All fractions are exact ``Decimal`` values.

Conventions implemented
-----------------------
30/360 US (NASD / Bond Basis, including the end-of-February rules),
30E/360 (Eurobond), ACT/360, ACT/365F, ACT/ACT ISDA, ACT/ACT ICMA.

Design rules: end < start is rejected (never silently negative); ACT/ACT ICMA
requires its reference coupon period and rejects dates outside it.
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from fractions import Fraction
from enum import Enum

from .dates import is_leap, last_day_of_month


class DayCount(str, Enum):
    THIRTY_360_US = "30/360US"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"

    @classmethod
    def parse(cls, text: str) -> "DayCount":
        key = text.strip().upper().replace(" ", "")
        aliases = {
            "30/360": cls.THIRTY_360_US, "30/360US": cls.THIRTY_360_US,
            "BONDBASIS": cls.THIRTY_360_US, "30U/360": cls.THIRTY_360_US,
            "30E/360": cls.THIRTY_E_360, "EUROBONDBASIS": cls.THIRTY_E_360,
            "ACT/360": cls.ACT_360,
            "ACT/365": cls.ACT_365F, "ACT/365F": cls.ACT_365F,
            "ACT/ACT": cls.ACT_ACT_ISDA, "ACT/ACT-ISDA": cls.ACT_ACT_ISDA,
            "ACT/ACT-ICMA": cls.ACT_ACT_ICMA, "ACT/ACT-ISMA": cls.ACT_ACT_ICMA,
        }
        try:
            return aliases[key]
        except KeyError:
            raise ValueError(f"Unknown day-count convention: {text!r}") from None


def _check_order(start: date, end: date) -> None:
    if end < start:
        raise ValueError(f"end {end} is before start {start}")


def _is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == last_day_of_month(d.year, 2)


def _days_30_360(y1: int, m1: int, d1: int, y2: int, m2: int, d2: int) -> int:
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def days_between(start: date, end: date, convention: DayCount) -> int:
    """Day count under the convention (actual days or 30/360 days)."""
    _check_order(start, end)
    if convention is DayCount.THIRTY_360_US:
        d1, d2 = start.day, end.day
        if _is_last_day_of_feb(start) and _is_last_day_of_feb(end):
            d2 = 30
        if _is_last_day_of_feb(start):
            d1 = 30
        if d2 == 31 and d1 >= 30:
            d2 = 30
        if d1 == 31:
            d1 = 30
        return _days_30_360(start.year, start.month, d1, end.year, end.month, d2)
    if convention is DayCount.THIRTY_E_360:
        return _days_30_360(start.year, start.month, min(start.day, 30),
                            end.year, end.month, min(end.day, 30))
    return (end - start).days


def _year_days(year: int) -> int:
    return 366 if is_leap(year) else 365


def year_fraction(
    start: date,
    end: date,
    convention: DayCount,
    *,
    period_start: date | None = None,
    period_end: date | None = None,
    frequency: int | None = None,
) -> Decimal:
    """Exact year fraction between two dates.

    ``period_start``, ``period_end`` and ``frequency`` (coupons per year) are
    required for ACT/ACT ICMA and ignored otherwise.
    """
    _check_order(start, end)
    n = days_between(start, end, convention)

    if convention in (DayCount.THIRTY_360_US, DayCount.THIRTY_E_360):
        return Decimal(n) / Decimal(360)
    if convention is DayCount.ACT_360:
        return Decimal(n) / Decimal(360)
    if convention is DayCount.ACT_365F:
        return Decimal(n) / Decimal(365)

    if convention is DayCount.ACT_ACT_ISDA:
        if start == end:
            return Decimal(0)
        if start.year == end.year:
            return Decimal(n) / Decimal(_year_days(start.year))
        # Sum calendar-year segments as exact rationals and divide ONCE, so that
        # e.g. 335/365 + 30/365 is exactly 1, not 0.999...9 from double rounding.
        exact = (
            Fraction((date(start.year + 1, 1, 1) - start).days, _year_days(start.year))
            + (end.year - start.year - 1)
            + Fraction((end - date(end.year, 1, 1)).days, _year_days(end.year))
        )
        return Decimal(exact.numerator) / Decimal(exact.denominator)

    if convention is DayCount.ACT_ACT_ICMA:
        if period_start is None or period_end is None or not frequency:
            raise ValueError("ACT/ACT-ICMA needs period_start, period_end and frequency")
        if frequency <= 0:
            raise ValueError("frequency must be positive")
        if not (period_start <= start <= end <= period_end):
            raise ValueError("ACT/ACT-ICMA dates must lie inside the reference period")
        period_days = (period_end - period_start).days
        if period_days <= 0:
            raise ValueError("reference period must have positive length")
        return Decimal(n) / (Decimal(frequency) * Decimal(period_days))

    raise ValueError(f"Unsupported convention {convention}")  # pragma: no cover
