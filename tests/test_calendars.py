from datetime import date, timedelta

import pytest
from hypothesis import given, strategies as st

from bondpricer.calendars import (BusinessDayConvention as B, Calendar,
                                  india_fixed, weekends_only)

dates = st.dates(min_value=date(2000, 1, 1), max_value=date(2060, 12, 31))
ALL = [B.FOLLOWING, B.PRECEDING, B.MODIFIED_FOLLOWING, B.MODIFIED_PRECEDING]


def test_saturday_rolls():
    cal = weekends_only()
    sat = date(2024, 6, 1)
    assert sat.weekday() == 5
    assert cal.adjust(sat, B.FOLLOWING) == date(2024, 6, 3)
    assert cal.adjust(sat, B.PRECEDING) == date(2024, 5, 31)
    assert cal.adjust(sat, B.UNADJUSTED) == sat


def test_modified_following_does_not_cross_month():
    cal = weekends_only()
    d = date(2023, 12, 30)  # Saturday; following would be 1-Jan-2024
    assert d.weekday() == 5
    assert cal.adjust(d, B.FOLLOWING) == date(2024, 1, 1)
    assert cal.adjust(d, B.MODIFIED_FOLLOWING) == date(2023, 12, 29)


def test_modified_preceding_does_not_cross_month():
    cal = weekends_only()
    d = date(2023, 4, 1)  # Saturday
    assert cal.adjust(d, B.PRECEDING) == date(2023, 3, 31)
    assert cal.adjust(d, B.MODIFIED_PRECEDING) == date(2023, 4, 3)


def test_holiday_chain():
    cal = Calendar.from_iso_dates("T", ["2024-06-03", "2024-06-04"])
    assert cal.adjust(date(2024, 6, 1), B.FOLLOWING) == date(2024, 6, 5)


def test_india_fixed_holidays():
    cal = india_fixed()
    assert not cal.is_business_day(date(2025, 8, 15))  # Friday, Independence Day
    assert not cal.is_business_day(date(2024, 1, 26))  # Friday, Republic Day
    assert cal.is_business_day(date(2024, 1, 25))


def test_add_business_days():
    cal = weekends_only()
    fri = date(2024, 5, 31)
    assert cal.add_business_days(fri, 1) == date(2024, 6, 3)
    assert cal.add_business_days(fri, 2) == date(2024, 6, 4)
    assert cal.add_business_days(date(2024, 6, 3), -1) == fri
    assert cal.add_business_days(fri, 0) == fri


def test_all_holiday_calendar_fails_loudly():
    cal = Calendar(name="DEAD", weekend=frozenset(range(7)))
    with pytest.raises(ValueError):
        cal.adjust(date(2024, 1, 1), B.FOLLOWING)


def test_parse_convention():
    assert B.parse("modified following") is B.MODIFIED_FOLLOWING
    with pytest.raises(ValueError):
        B.parse("sideways")


@given(dates)
def test_adjusted_is_business_day_and_idempotent(d):
    cal = india_fixed()
    for conv in ALL:
        a = cal.adjust(d, conv)
        assert cal.is_business_day(a)
        assert cal.adjust(a, conv) == a


@given(dates)
def test_direction(d):
    cal = india_fixed()
    assert cal.adjust(d, B.FOLLOWING) >= d
    assert cal.adjust(d, B.PRECEDING) <= d


@given(dates)
def test_modified_conventions_stay_in_month(d):
    cal = india_fixed()
    assert cal.adjust(d, B.MODIFIED_FOLLOWING).month == d.month
    assert cal.adjust(d, B.MODIFIED_PRECEDING).month == d.month


@given(dates, st.integers(0, 200))
def test_forward_backward_business_days_roundtrip(d, n):
    cal = india_fixed()
    if not cal.is_business_day(d):
        return
    assert cal.add_business_days(cal.add_business_days(d, n), -n) == d
