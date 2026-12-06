"""Regression: Modified-Following can pull a payment BEFORE settlement while the accrual period is still open.

Found when the fast path refused to solve a yield that the reference engine answered with an arbitrary 0.
"""
from datetime import date
from decimal import Decimal as D

import pytest

from bondpricer.calendars import BusinessDayConvention as B
from bondpricer.curve import Curve
from bondpricer.curve_pricing import price_on_curve
from bondpricer.daycount import DayCount as DC
from bondpricer.fast import Book
from bondpricer.instruments import Bond, YieldConvention as YC
from bondpricer.pricing import Pricer
from helpers import p50

ISSUE, MATURITY = date(2006, 1, 1), date(2009, 5, 31)             # 2009-05-31 is a Sunday
CURVE = Curve(date(2009, 1, 1), [(date(2010, 1, 1), "0.06")])


def zero(bdc=B.MODIFIED_FOLLOWING):
    return Bond(ISSUE, MATURITY, 0, 1, DC.THIRTY_360_US, business_day_convention=bdc)


@p50
def test_setup_is_what_we_think():
    p = Pricer(zero(), date(2009, 5, 28), convention=YC.ACT365_ANNUAL)
    assert MATURITY.strftime("%A") == "Sunday" and p.cashflows[0].pay_date == date(2009, 5, 29)   # pulled back


@pytest.mark.parametrize("settle", [date(2009, 5, 29), date(2009, 5, 30)])        # on the pay date / after it
@p50
def test_ambiguous_window_is_rejected_everywhere_payment_dates_matter(settle):
    with pytest.raises(ValueError, match="ownership of that coupon is ambiguous"):
        Pricer(zero(), settle, convention=YC.ACT365_ANNUAL)
    with pytest.raises(ValueError, match="ownership of that coupon is ambiguous"):
        price_on_curve(zero(), settle, CURVE)                                    # used to discount BACKWARDS
    with pytest.raises(ValueError, match="ownership of that coupon is ambiguous"):
        Book.compile([(zero(), settle)], convention=YC.ACT365_ANNUAL)
    with pytest.raises(ValueError, match="ownership of that coupon is ambiguous"):    # street-compiled Book, curve kernel
        Book.compile([(zero(), settle)]).price_on_curve(CURVE)


@p50
def test_street_convention_does_not_use_payment_dates_and_is_unaffected():
    p = Pricer(zero(), date(2009, 5, 29))                                        # PERIODIC: no payment-date rule
    assert p.cashflows[0].tau > 0
    assert Book.compile([(zero(), date(2009, 5, 29))]).dirty(0.05)[0] > 0


@p50
def test_day_before_the_payment_date_and_unadjusted_bonds_price_normally():
    p = Pricer(zero(), date(2009, 5, 28), convention=YC.ACT365_ANNUAL)
    assert p.cashflows[0].tau == D(1) / 365 and p.price_from_yield("0.05").clean < 100
    assert price_on_curve(zero(), date(2009, 5, 28), CURVE).discount_factors[0] < 1
    u = Pricer(zero(B.UNADJUSTED), date(2009, 5, 30), convention=YC.ACT365_ANNUAL)    # pay date 2009-05-31
    assert u.cashflows[0].tau == D(1) / 365


@p50
def test_an_undefined_yield_is_an_error_not_an_arbitrary_number():
    # street convention, single cash flow, 30E/360: settle 30-May vs end 31-May counts the same days => alpha = 1, tau = 0
    b = Bond(date(2009, 4, 30), date(2009, 5, 31), "0.06", 12, DC.THIRTY_E_360)
    p = Pricer(b, date(2009, 5, 30))
    assert p.cashflows[0].tau == 0 and p.price_from_yield("0.01").dirty == p.price_from_yield("0.50").dirty
    with pytest.raises(ValueError, match="does not depend on the yield"):
        p.yield_from_price(100)
