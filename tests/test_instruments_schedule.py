from datetime import date, timedelta
from decimal import Decimal as D
from fractions import Fraction

import pytest
from hypothesis import given, settings, strategies as st

from bondpricer.daycount import DayCount as DC
from bondpricer.instruments import Bond
from bondpricer.schedule import build_schedule
from bondpricer.calendars import BusinessDayConvention as B, weekends_only


def test_bond_validation():
    ok = dict(issue_date=date(2024, 1, 1), maturity_date=date(2029, 1, 1), coupon_rate="0.05")
    Bond(**ok)
    with pytest.raises(ValueError):
        Bond(**{**ok, "maturity_date": date(2023, 1, 1)})
    with pytest.raises(ValueError):
        Bond(**{**ok, "frequency": 3})
    with pytest.raises(ValueError):
        Bond(**{**ok, "coupon_rate": "5"})          # 500% almost certainly a units mistake
    with pytest.raises(ValueError):
        Bond(**{**ok, "face": 0})
    with pytest.raises(ValueError):
        Bond(**{**ok, "first_coupon_date": date(2023, 6, 1)})


def test_float_coupon_is_not_binary_noise():
    assert Bond(date(2024, 1, 1), date(2029, 1, 1), 0.0575).coupon_rate == D("0.0575")


def test_regular_semiannual_schedule():
    s = build_schedule(Bond(date(2024, 3, 15), date(2027, 3, 15), "0.06", 2, DC.ACT_ACT_ICMA))
    assert [p.end for p in s.periods] == [date(2024, 9, 15), date(2025, 3, 15), date(2025, 9, 15),
                                          date(2026, 3, 15), date(2026, 9, 15), date(2027, 3, 15)]
    assert all(p.length == 1 for p in s.periods)


def test_short_first_stub():
    s = build_schedule(Bond(date(2008, 10, 15), date(2021, 3, 1), "0.0785", 2, DC.ACT_ACT_ICMA))
    assert s.periods[0].start == date(2008, 10, 15) and s.periods[0].end == date(2009, 3, 1)
    assert s.periods[0].length == Fraction(137, 181)       # 137 days of a 181-day regular period
    assert all(p.length == 1 for p in s.periods[1:])


def test_long_first_stub_via_first_coupon_date():
    # issue 15-Jan-2024; regular dates are 15-Mar/15-Sep (maturity 15-Sep-2026).
    b = Bond(date(2024, 1, 15), date(2026, 9, 15), "0.05", 2, DC.ACT_ACT_ICMA,
             first_coupon_date=date(2024, 9, 15))
    s = build_schedule(b)
    assert s.periods[0].end == date(2024, 9, 15)
    assert s.periods[0].length > 1                         # skipped the 15-Mar-2024 date


def test_first_coupon_date_must_be_on_grid():
    with pytest.raises(ValueError):
        build_schedule(Bond(date(2024, 1, 15), date(2026, 9, 15), "0.05", 2, first_coupon_date=date(2024, 8, 1)))


def test_end_of_month_grid_does_not_drift():
    # Maturity 31-Aug: dates must be 31-Aug / 28-Feb (or 29), not drift to 28-Aug.
    s = build_schedule(Bond(date(2023, 8, 31), date(2026, 8, 31), "0.05", 2, DC.ACT_ACT_ICMA))
    assert [p.end for p in s.periods] == [date(2024, 2, 29), date(2024, 8, 31), date(2025, 2, 28),
                                          date(2025, 8, 31), date(2026, 2, 28), date(2026, 8, 31)]
    assert all(p.length == 1 for p in s.periods)


def test_payment_date_adjusted_accrual_not():
    b = Bond(date(2024, 1, 1), date(2025, 6, 1), "0.05", 1, business_day_convention=B.FOLLOWING)
    s = build_schedule(b)
    last = s.periods[-1]
    assert last.end == date(2025, 6, 1) and last.end.weekday() == 6   # Sunday
    assert last.pay_date == date(2025, 6, 2)


dates = st.dates(min_value=date(2000, 1, 1), max_value=date(2040, 12, 31))


@settings(max_examples=150)
@given(dates, st.integers(40, 9000), st.sampled_from([1, 2, 4, 12]), st.booleans())
def test_schedule_invariants(issue, days, freq, eom):
    mat = issue + timedelta(days=days)
    s = build_schedule(Bond(issue, mat, "0.05", freq, DC.ACT_ACT_ICMA, end_of_month=eom))
    ps = s.periods
    assert ps[0].start == issue and ps[-1].end == mat
    assert all(a.end == b.start for a, b in zip(ps, ps[1:]))            # contiguous, no gaps
    assert all(p.start < p.end for p in ps)                              # strictly increasing
    assert all(p.length == 1 for p in ps[1:])                            # only first may be a stub
    assert 0 < ps[0].length <= 1
    # total length in periods equals the sum of period lengths (grid is consistent)
    assert sum(p.length for p in ps) == s.periods_between(issue, mat)
