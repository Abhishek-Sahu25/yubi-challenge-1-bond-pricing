from datetime import date, timedelta
from decimal import Decimal as D, localcontext

import pytest
from hypothesis import given, settings, strategies as st

from bondpricer.daycount import DayCount as DC
from bondpricer.dates import add_months
from bondpricer.instruments import Bond
from bondpricer.pricing import Pricer
from bondpricer.solver import brent


# ---------- external reference values (Excel documentation examples) ----------
def test_excel_price_example():
    b = Bond(date(2007, 11, 15), date(2017, 11, 15), "0.0575", 2, DC.THIRTY_360_US)
    r = Pricer(b, date(2008, 2, 15)).price_from_yield("0.065")
    assert round(r.clean, 8) == D("94.63436162")
    assert r.accrued == D("1.4375")                       # 90/360 * 5.75% * 100


def test_excel_yield_example():
    b = Bond(date(2007, 11, 15), date(2016, 11, 15), "0.0575", 2, DC.THIRTY_360_US)
    y = Pricer(b, date(2008, 2, 15)).yield_from_price("95.04287")
    assert abs(y - D("0.065")) < D("1e-7")                # price input is rounded to 5 dp


def test_excel_oddfprice_short_first_stub():
    b = Bond(date(2008, 10, 15), date(2021, 3, 1), "0.0785", 2, DC.ACT_ACT_ICMA,
             first_coupon_date=date(2009, 3, 1))
    r = Pricer(b, date(2008, 11, 11)).price_from_yield("0.0625")
    assert round(r.clean, 6) == D("113.597717")


# ---------- closed-form checks ----------
def test_two_year_semiannual_closed_form():
    b = Bond(date(2024, 1, 1), date(2026, 1, 1), "0.05", 2, DC.THIRTY_360_US)
    r = Pricer(b, date(2024, 1, 1)).price_from_yield("0.06")
    with localcontext() as c:
        c.prec = 40
        v = 1 / D("1.03") ** 4
        expected = D("2.5") * (1 - v) / D("0.03") + 100 * v
    assert abs(r.clean - expected) < D("1e-25")
    assert round(r.clean, 4) == D("98.1415")   # 98.14145080...


def test_zero_coupon_closed_form():
    b = Bond(date(2024, 1, 1), date(2029, 1, 1), 0, 2, DC.THIRTY_360_US)   # 10 semiannual periods
    r = Pricer(b, date(2024, 1, 1)).price_from_yield("0.08")
    with localcontext() as c:
        c.prec = 40
        expected = 100 / D("1.04") ** 10
    assert abs(r.clean - expected) < D("1e-25")
    assert r.accrued == 0


def test_par_when_coupon_equals_yield_on_coupon_date():
    for dc in (DC.THIRTY_360_US, DC.THIRTY_E_360, DC.ACT_ACT_ICMA):
        b = Bond(date(2024, 3, 15), date(2034, 3, 15), "0.07", 2, dc)
        p = Pricer(b, date(2026, 9, 15))                       # a coupon date
        assert abs(p.price_from_yield("0.07").clean - 100) < D("1e-20"), dc


def test_settlement_validation_and_boundary():
    b = Bond(date(2024, 1, 1), date(2026, 1, 1), "0.05")
    with pytest.raises(ValueError):
        Pricer(b, date(2026, 1, 1))                            # at maturity
    with pytest.raises(ValueError):
        Pricer(b, date(2023, 12, 31))                          # before issue


def test_coupon_on_settlement_date_goes_to_seller():
    b = Bond(date(2024, 1, 1), date(2026, 1, 1), "0.06", 2)
    on_date = Pricer(b, date(2024, 7, 1))
    assert len(on_date.cashflows) == 3 and on_date.accrued == 0
    assert on_date.cashflows[0].tau == 1


def test_bad_yield_and_price_rejected():
    p = Pricer(Bond(date(2024, 1, 1), date(2026, 1, 1), "0.05"), date(2024, 1, 1))
    with pytest.raises(ValueError):
        p.dirty(D("-2.5"))                                     # 1 + y/f <= 0
    with pytest.raises(ValueError):
        p.yield_from_price(0)
    with pytest.raises(ValueError):
        p.yield_from_price(-5)


def test_negative_yield_supported():
    p = Pricer(Bond(date(2024, 1, 1), date(2029, 1, 1), "0.01"), date(2024, 1, 1))
    price = p.price_from_yield("-0.005").clean
    assert price > 100
    assert abs(p.yield_from_price(price) - D("-0.005")) < D("1e-15")


def test_deterministic_across_instances():
    b = Bond(date(2024, 1, 1), date(2031, 5, 17), "0.0825", 4, DC.ACT_ACT_ISDA)
    results = {Pricer(b, date(2025, 2, 3)).price_from_yield("0.0731").dirty for _ in range(5)}
    assert len(results) == 1


# ---------- risk: analytic vs numerical derivatives ----------
@pytest.mark.parametrize("dc", [DC.THIRTY_360_US, DC.ACT_ACT_ICMA, DC.ACT_365F, DC.ACT_ACT_ISDA])
def test_risk_matches_finite_differences(dc):
    b = Bond(date(2024, 2, 10), date(2034, 8, 20), "0.0675", 2, dc)
    p = Pricer(b, date(2025, 5, 5))
    y, h = D("0.071"), D("1e-6")
    r = p.risk(y)
    P0, Pu, Pd = p.dirty(y), p.dirty(y + h), p.dirty(y - h)
    d1 = (Pu - Pd) / (2 * h)
    d2 = (Pu - 2 * P0 + Pd) / (h * h)
    assert abs(r.modified - (-d1 / P0)) < D("1e-9")
    assert abs(r.convexity - d2 / P0) < D("1e-6")
    assert abs(r.dv01 - (-d1 * D("0.0001"))) < D("1e-10")
    assert 0 < r.modified < r.macaulay


def test_zero_coupon_macaulay_equals_maturity():
    b = Bond(date(2024, 1, 1), date(2034, 1, 1), 0, 2)
    assert abs(Pricer(b, date(2024, 1, 1)).risk("0.05").macaulay - 10) < D("1e-20")


# ---------- Brent ----------
def test_brent_known_roots_and_unbracketed():
    r = brent(lambda x: x * x - 2, D(0), D(2))
    assert abs(r - D(2).sqrt()) < D("1e-17")
    with pytest.raises(ValueError):
        brent(lambda x: x * x + 1, D(-1), D(1))


# ---------- property-based invariants ----------
DCS = [DC.THIRTY_360_US, DC.THIRTY_E_360, DC.ACT_360, DC.ACT_365F, DC.ACT_ACT_ISDA, DC.ACT_ACT_ICMA]
bonds = st.builds(
    lambda issue, days, f, cbps, dc, eom: Bond(issue, issue + timedelta(days=days), D(cbps) / 10000, f, dc,
                                              end_of_month=eom),
    st.dates(date(2000, 1, 1), date(2035, 12, 31)),
    st.integers(120, 9000),
    st.sampled_from([1, 2, 4, 12]),
    st.integers(0, 2000),
    st.sampled_from(DCS),
    st.booleans(),
)
yields = st.integers(-100, 3000).map(lambda x: D(x) / 10000)


@settings(max_examples=60)
@given(bonds, st.floats(0, 0.999), yields)
def test_price_properties(bond, frac, y):
    span = (bond.maturity_date - bond.issue_date).days
    settle = bond.issue_date + timedelta(days=int(frac * (span - 1)))
    p = Pricer(bond, settle)
    r = p.price_from_yield(y)
    with localcontext() as c:
        c.prec = 50
        # identity holds to within 1 ulp of the 50-digit working precision (single rounding)
        assert abs(r.dirty - (r.clean + r.accrued)) < D("1e-40")
    assert r.accrued >= 0 and r.dirty > 0
    # accrued never exceeds the coupon of the period it accrues in (tiny day-count slack)
    cur = p.schedule.periods[p.schedule.period_index(settle)]
    assert r.accrued <= 100 * bond.coupon_rate * p.schedule.accrual_year_fraction(cur.start, cur.end) + D("1e-20")
    # strictly decreasing in yield
    assert p.dirty(y + D("0.0001")) < r.dirty
    # sum of undiscounted flows = remaining coupons + principal, all non-negative
    assert all(cf.amount >= 0 for cf in p.cashflows)
    assert p.cashflows[-1].amount >= 100
    # tau strictly increasing
    assert all(a.tau < b.tau for a, b in zip(p.cashflows, p.cashflows[1:]))


@settings(max_examples=40)
@given(bonds, st.floats(0, 0.999), yields)
def test_yield_price_roundtrip(bond, frac, y):
    span = (bond.maturity_date - bond.issue_date).days
    settle = bond.issue_date + timedelta(days=int(frac * (span - 1)))
    p = Pricer(bond, settle)
    price = p.price_from_yield(y).clean
    assert abs(p.yield_from_price(price) - y) < D("1e-14")
    dirty = p.price_from_yield(y).dirty
    assert abs(p.yield_from_price(dirty, kind="dirty") - y) < D("1e-14")


@settings(max_examples=40)
@given(st.dates(date(2000, 1, 1), date(2030, 12, 28)), st.integers(2, 40),
       st.sampled_from([1, 2, 4, 12]), st.integers(1, 1500), st.sampled_from([DC.THIRTY_360_US, DC.THIRTY_E_360, DC.ACT_ACT_ICMA]),
       st.integers(0, 39))
def test_par_invariant_on_regular_grid(issue, nper, f, cbps, dc, k):
    # day<=27: a regular date of 28-Feb in a non-leap year is 'last day of Feb' and triggers
    # the 30/360-US end-of-February rule (see test below), so par is not exact there.
    issue = issue.replace(day=min(issue.day, 27))
    step = 12 // f
    mat = add_months(issue, nper * step)
    bond = Bond(issue, mat, D(cbps) / 10000, f, dc)
    settle = add_months(issue, (k % nper) * step)
    p = Pricer(bond, settle)
    assert abs(p.price_from_yield(bond.coupon_rate).clean - 100) < D("1e-15")


def test_30_360_us_feb_end_quirk_is_documented_behaviour():
    # Quarterly, issue 28-Nov-2000: the period starting on 28-Feb-2001 (last day of Feb) counts
    # 88 days under 30/360 US, so its coupon is rate*88/360, not rate/4. Not a bug: the US rule.
    b = Bond(date(2000, 11, 28), date(2001, 5, 28), "0.06", 4, DC.THIRTY_360_US)
    p = Pricer(b, date(2000, 11, 28))
    amounts = [cf.amount for cf in p.cashflows]
    assert amounts[0] == D("1.5")                              # 90/360 * 6% * 100
    assert abs(amounts[1] - (D(100) + D("6") * 88 / 360)) < D("1e-25")   # 88 days
    assert p.price_from_yield("0.06").clean != 100
    # 30E/360 has no such quirk and prices at par
    b30e = Bond(date(2000, 11, 28), date(2001, 5, 28), "0.06", 4, DC.THIRTY_E_360)
    assert abs(Pricer(b30e, date(2000, 11, 28)).price_from_yield("0.06").clean - 100) < D("1e-20")
