from datetime import date, timedelta
from decimal import Decimal

import pytest
from hypothesis import given, strategies as st

from bondpricer.dates import is_leap
from bondpricer.daycount import DayCount as DC, days_between, year_fraction

dates = st.dates(min_value=date(1990, 1, 1), max_value=date(2100, 12, 31))


def q6(x: Decimal) -> Decimal:
    return x.quantize(Decimal("0.000001"))


# ---- known values -------------------------------------------------------
def test_30_360_us_eom_feb_rules():
    # both last day of Feb -> D2=30, D1=30 => exactly 360 days over a year
    assert days_between(date(2023, 2, 28), date(2024, 2, 29), DC.THIRTY_360_US) == 360
    # Feb EOM to Mar 31: D1->30, D2 31->30 => 30 days (US) but 32 under 30E
    assert days_between(date(2023, 2, 28), date(2023, 3, 31), DC.THIRTY_360_US) == 30
    assert days_between(date(2023, 2, 28), date(2023, 3, 31), DC.THIRTY_E_360) == 32
    # 28-Feb-2024 is NOT end of Feb (leap year): D2 stays 31 since D1 < 30
    assert days_between(date(2024, 2, 28), date(2024, 3, 31), DC.THIRTY_360_US) == 33


def test_30_360_us_vs_e_on_31st():
    assert days_between(date(2023, 1, 31), date(2023, 3, 31), DC.THIRTY_360_US) == 60
    # D1=15, D2=31: US keeps 31 (D1<30), 30E caps to 30
    assert days_between(date(2023, 1, 15), date(2023, 3, 31), DC.THIRTY_360_US) == 76
    assert days_between(date(2023, 1, 15), date(2023, 3, 31), DC.THIRTY_E_360) == 75


def test_act_conventions():
    a, b = date(2024, 1, 1), date(2025, 1, 1)  # 366 actual days
    assert year_fraction(a, b, DC.ACT_360) == Decimal(366) / 360
    assert year_fraction(a, b, DC.ACT_365F) == Decimal(366) / 365


def test_act_act_isda_isda_doc_example():
    # ISDA 2006 definitions example: 1-Nov-2003 -> 1-May-2004 = 0.497724
    yf = year_fraction(date(2003, 11, 1), date(2004, 5, 1), DC.ACT_ACT_ISDA)
    assert q6(yf) == Decimal("0.497724")


def test_act_act_isda_full_years_are_exact():
    assert year_fraction(date(2023, 3, 15), date(2026, 3, 15), DC.ACT_ACT_ISDA) == Decimal(3)


def test_act_act_icma():
    yf = year_fraction(date(2003, 11, 1), date(2004, 2, 1), DC.ACT_ACT_ICMA,
                       period_start=date(2003, 11, 1), period_end=date(2004, 5, 1), frequency=2)
    assert q6(yf) == Decimal("0.252747")  # 92 / (2 * 182)


def test_icma_full_period_is_one_over_frequency_exactly():
    ps, pe = date(2024, 2, 29), date(2024, 8, 29)
    assert year_fraction(ps, pe, DC.ACT_ACT_ICMA, period_start=ps, period_end=pe,
                         frequency=2) == Decimal(1) / 2


# ---- rejection of bad input --------------------------------------------
def test_end_before_start_rejected():
    for conv in (DC.THIRTY_360_US, DC.THIRTY_E_360, DC.ACT_360, DC.ACT_365F, DC.ACT_ACT_ISDA):
        with pytest.raises(ValueError):
            year_fraction(date(2024, 1, 2), date(2024, 1, 1), conv)


def test_icma_requires_reference_period_and_containment():
    with pytest.raises(ValueError):
        year_fraction(date(2024, 1, 1), date(2024, 2, 1), DC.ACT_ACT_ICMA)
    with pytest.raises(ValueError):
        year_fraction(date(2024, 1, 1), date(2024, 9, 1), DC.ACT_ACT_ICMA,
                      period_start=date(2024, 1, 1), period_end=date(2024, 7, 1), frequency=2)


def test_parse_aliases():
    assert DC.parse("ACT/365") is DC.ACT_365F
    assert DC.parse("30/360") is DC.THIRTY_360_US
    assert DC.parse(" act / act ") is DC.ACT_ACT_ISDA
    with pytest.raises(ValueError):
        DC.parse("BANANA")


# ---- property-based invariants -----------------------------------------
@given(dates)
def test_zero_length_is_zero(d):
    for conv in (DC.THIRTY_360_US, DC.THIRTY_E_360, DC.ACT_360, DC.ACT_365F, DC.ACT_ACT_ISDA):
        assert year_fraction(d, d, conv) == 0


@given(dates, st.integers(0, 4000), st.integers(0, 4000))
def test_actual_conventions_are_additive(a, n1, n2):
    b, c = a + timedelta(days=n1), a + timedelta(days=n1 + n2)
    for conv in (DC.ACT_360, DC.ACT_365F, DC.ACT_ACT_ISDA):
        lhs = year_fraction(a, c, conv)
        rhs = year_fraction(a, b, conv) + year_fraction(b, c, conv)
        assert abs(lhs - rhs) < Decimal("1e-20")


@given(dates, st.integers(0, 4000), st.integers(0, 4000))
def test_monotonic_in_end_date(a, n1, n2):
    b, c = a + timedelta(days=n1), a + timedelta(days=n1 + n2)
    for conv in DC:
        if conv is DC.ACT_ACT_ICMA:
            continue
        assert year_fraction(a, b, conv) <= year_fraction(a, c, conv)


@given(dates, st.integers(0, 3000))
def test_30_360_bounded_by_actual(a, n):
    b = a + timedelta(days=n)
    # A 360-day year vs 365/366 actual drifts ~5-6 days per year, plus month-end noise.
    for conv in (DC.THIRTY_360_US, DC.THIRTY_E_360):
        diff = abs(days_between(a, b, conv) - n)
        assert diff <= 6 * (n // 360 + 1) + 3


@given(dates, st.integers(1, 30))
def test_act_act_isda_anniversary_is_integer_when_leap_status_matches(a, k):
    # ISDA splits by calendar year, so an anniversary is exactly k only if the
    # start and end years are both leap or both non-leap (or start is 1-Jan).
    if a.month == 2 and a.day == 29:
        return
    b = date(a.year + k, a.month, a.day)
    if is_leap(a.year) != is_leap(b.year) and not (a.month == 1 and a.day == 1):
        return
    assert year_fraction(a, b, DC.ACT_ACT_ISDA) == Decimal(k)


def test_act_act_isda_anniversary_not_integer_across_leap_boundary():
    # documents the known behaviour: 365/366 + 1/365
    yf = year_fraction(date(2000, 1, 2), date(2001, 1, 2), DC.ACT_ACT_ISDA)
    assert yf == Decimal(365) / 366 + Decimal(1) / 365


@given(dates, st.integers(1, 365), st.integers(0, 365))
def test_icma_inside_period_never_exceeds_one_period(ps, plen, off):
    pe = ps + timedelta(days=plen)
    s = ps + timedelta(days=min(off, plen))
    yf = year_fraction(s, pe, DC.ACT_ACT_ICMA, period_start=ps, period_end=pe, frequency=2)
    assert Decimal(0) <= yf <= Decimal(1) / 2
