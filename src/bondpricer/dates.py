"""Small, pure date helpers shared by the schedule and day-count layers."""
from __future__ import annotations

import calendar as _stdlib_calendar
from datetime import date


def is_leap(year: int) -> bool:
    return _stdlib_calendar.isleap(year)


def last_day_of_month(year: int, month: int) -> int:
    return _stdlib_calendar.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    return d.day == last_day_of_month(d.year, d.month)


def add_months(d: date, months: int, end_of_month: bool = False) -> date:
    """Shift by whole months, clamping the day to the target month's length.

    With end_of_month=True an end-of-month input stays at end of month
    (e.g. 30-Apr + 1m -> 31-May instead of 30-May).
    """
    total = d.year * 12 + (d.month - 1) + months
    year, month = divmod(total, 12)
    month += 1
    last = last_day_of_month(year, month)
    if end_of_month and is_end_of_month(d):
        return date(year, month, last)
    return date(year, month, min(d.day, last))
