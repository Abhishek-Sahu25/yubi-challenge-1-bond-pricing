"""Holiday calendars and business-day adjustment.

Honest limitation: Indian gazetted holidays (Diwali, Holi, Eid...) follow the
lunar calendar and cannot be derived by rule. ``india_fixed`` only knows the
fixed-date national holidays; load the official yearly list with
``Calendar.from_iso_dates`` for production use.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from enum import Enum
from typing import Iterable

_MAX_SEARCH = 60  # guards against a calendar in which every day is a holiday


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"

    @classmethod
    def parse(cls, text: str) -> "BusinessDayConvention":
        key = text.strip().upper().replace(" ", "_").replace("-", "_")
        try:
            return cls(key)
        except ValueError:
            raise ValueError(f"Unknown business-day convention: {text!r}") from None


@dataclass(frozen=True)
class Calendar:
    name: str
    holidays: frozenset[date] = frozenset()
    fixed_holidays: frozenset[tuple[int, int]] = frozenset()  # (month, day) every year
    weekend: frozenset[int] = frozenset({5, 6})  # Mon=0 ... Sun=6

    def is_holiday(self, d: date) -> bool:
        return d in self.holidays or (d.month, d.day) in self.fixed_holidays

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and not self.is_holiday(d)

    def _roll(self, d: date, step: int) -> date:
        cur = d
        for _ in range(_MAX_SEARCH):
            if self.is_business_day(cur):
                return cur
            cur += timedelta(days=step)
        raise ValueError(f"No business day within {_MAX_SEARCH} days of {d} in {self.name}")

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        C = BusinessDayConvention
        if convention is C.UNADJUSTED:
            return d
        if convention is C.FOLLOWING:
            return self._roll(d, +1)
        if convention is C.PRECEDING:
            return self._roll(d, -1)
        if convention is C.MODIFIED_FOLLOWING:
            adj = self._roll(d, +1)
            return adj if adj.month == d.month else self._roll(d, -1)
        if convention is C.MODIFIED_PRECEDING:
            adj = self._roll(d, -1)
            return adj if adj.month == d.month else self._roll(d, +1)
        raise ValueError(f"Unsupported convention {convention}")  # pragma: no cover

    def add_business_days(self, d: date, n: int) -> date:
        """Move n business days forward (n>0) or backward (n<0). n=0 returns d."""
        step = 1 if n >= 0 else -1
        cur, remaining = d, abs(n)
        while remaining:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur

    @classmethod
    def from_iso_dates(cls, name: str, iso_dates: Iterable[str], **kwargs) -> "Calendar":
        return cls(name=name, holidays=frozenset(date.fromisoformat(s) for s in iso_dates), **kwargs)


def weekends_only() -> Calendar:
    return Calendar(name="WEEKENDS_ONLY")


def india_fixed() -> Calendar:
    """Sat/Sun plus fixed-date Indian national holidays (see module docstring)."""
    return Calendar(
        name="INDIA_FIXED",
        fixed_holidays=frozenset({(1, 26), (8, 15), (10, 2), (12, 25)}),
    )
