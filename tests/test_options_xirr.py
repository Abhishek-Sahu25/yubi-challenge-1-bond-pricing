from datetime import date
from decimal import Decimal as D

import pytest

from bondpricer.analytics import xirr, yield_analysis
from bondpricer.calendars import BusinessDayConvention as B, Calendar
from bondpricer.daycount import DayCount as DC
from bondpricer.instruments import Bond, ExerciseOption as X, YieldConvention as YC
from bondpricer.pricing import Pricer


# ------------------------------------------------------------------ XIRR
def test_xirr_excel_documentation_example():
    flows = [(date(2008, 1, 1), D(-10000)), (date(2008, 3, 1), D(2750)), (date(2008, 10, 30), D(4250)),
             (date(2009, 2, 15), D(3250)), (date(2009, 4, 1), D(2750))]
    r = xirr(flows)
    # Excel's printed 0.373362535 is only good to its own stopping tolerance (1e-8)...
    assert abs(r - D("0.373362535")) < D("1e-8")
    # ...so also prove OUR root is exact: NPV residual ~1e-12, vs ~8.6e-6 at Excel's printed value.
    d0 = flows[0][0]
    npv = sum(float(a) * (1 + float(r)) ** (-(d - d0).days / 365) for d, a in flows)
    assert abs(npv) < 1e-9


def test_xirr_rejects_ambiguous_or_trivial_flows():
    with pytest.raises(ValueError):
        xirr([(date(2024, 1, 1), D(100)), (date(2025, 1, 1), D(100))])            # no sign change
    with pytest.raises(ValueError):
        xirr([(date(2024, 1, 1), D(-100)), (date(2024, 6, 1), D(150)), (date(2025, 1, 1), D(-60)),
              (date(2026, 1, 1), D(30))])                                            # 3 sign changes


def xirr_bond(**kw):
    base = dict(issue_date=date(2025, 1, 1), maturity_date=date(2029, 1, 1), coupon_rate="0.08",
                frequency=1, day_count=DC.ACT_ACT_ICMA, business_day_convention=B.FOLLOWING,
                yield_convention=YC.ACT365_ANNUAL)
    base.update(kw)
    return Bond(**base)


def test_xirr_mode_equals_independent_xirr_of_buyer_cashflows():
    p = Pricer(xirr_bond(), date(2025, 6, 10))
    y = D("0.0912")
    dirty = p.price_from_yield(y).dirty
    flows = [(p.settle, -dirty)] + [(cf.pay_date, cf.amount) for cf in p.cashflows]
    assert abs(xirr(flows) - y) < D("1e-14")                       # two independent code paths
    assert abs(p.yield_from_price(dirty, "dirty") - y) < D("1e-14")


def test_xirr_mode_matches_float_reference():
    p = Pricer(xirr_bond(), date(2025, 6, 10))
    y = 0.0912
    ref = sum(float(cf.amount) * (1 + y) ** (-(cf.pay_date - p.settle).days / 365) for cf in p.cashflows)
    assert abs(float(p.dirty(D("0.0912"))) - ref) < 1e-9


def test_payment_date_adjustment_moves_price_only_in_xirr_mode():
    hol = Calendar.from_iso_dates("H", ["2026-01-01", "2027-01-01"])     # Thu / Fri coupon dates
    for conv, must_differ in ((YC.ACT365_ANNUAL, True), (YC.PERIODIC, False)):
        a = Pricer(xirr_bond(), date(2025, 6, 10), convention=conv).price_from_yield("0.09").dirty
        b = Pricer(xirr_bond(calendar=hol), date(2025, 6, 10), convention=conv).price_from_yield("0.09").dirty
        assert (a != b) is must_differ
        if must_differ:
            assert b < a                                              # later payment => lower PV


# ------------------------------------------------------------------ call / put
def callable_bond(**kw):
    base = dict(issue_date=date(2024, 1, 1), maturity_date=date(2029, 1, 1), coupon_rate="0.06",
                frequency=1, day_count=DC.THIRTY_360_US,
                calls=(X(date(2027, 1, 1), "102"),), puts=(X(date(2028, 1, 1), "100"),))
    base.update(kw)
    return Bond(**base)


def test_price_to_call_closed_form():
    b = callable_bond()
    p = Pricer(b, date(2024, 1, 1), exercise=b.calls[0])
    expected = D(6) / D("1.05") + D(6) / D("1.05") ** 2 + D(108) / D("1.05") ** 3   # 6 + 102 at the call
    assert abs(p.price_from_yield("0.05").clean - expected) < D("1e-25")


def test_par_call_at_par_with_coupon_equal_yield():
    b = callable_bond(calls=(X(date(2027, 1, 1), "100"),))
    p = Pricer(b, date(2025, 1, 1), exercise=b.calls[0])
    assert abs(p.price_from_yield("0.06").clean - 100) < D("1e-20")


def test_exercise_validation():
    with pytest.raises(ValueError):
        callable_bond(calls=(X(date(2029, 1, 1), "100"),))                       # at maturity
    with pytest.raises(ValueError):
        callable_bond(calls=(X(date(2027, 1, 1), "100"), X(date(2027, 1, 1), "101")))   # duplicate
    with pytest.raises(ValueError):
        X(date(2027, 1, 1), "0")
    from bondpricer.schedule import build_schedule
    with pytest.raises(ValueError, match="not coupon dates"):
        build_schedule(callable_bond(calls=(X(date(2027, 3, 1), "100"),)))
    b = callable_bond()
    with pytest.raises(ValueError):
        Pricer(b, date(2027, 1, 1), exercise=b.calls[0])                         # settle on/after exercise


def test_yield_to_worst_selection():
    b = callable_bond(puts=())
    prem = yield_analysis(b, date(2024, 1, 1), "108")                            # premium: call is worst
    assert prem.ytw < prem.ytm and prem.ytw_to == "call 2027-01-01"
    disc = yield_analysis(b, date(2024, 1, 1), "92")                             # discount: maturity is worst
    assert disc.ytw == disc.ytm and disc.ytw_to == "maturity"
    assert all(o.yield_ > disc.ytm for o in disc.options)                        # call at discount yields more


def test_puts_reported_but_never_worst_and_past_options_skipped():
    b = callable_bond()
    a = yield_analysis(b, date(2024, 1, 1), "108")
    assert {o.kind for o in a.options} == {"call", "put"}
    assert a.ytw_to.startswith("call")
    later = yield_analysis(b, date(2027, 6, 1), "101")                           # call date already passed
    assert [o.kind for o in later.options] == ["put"]
    assert later.ytw == later.ytm


def test_price_yield_roundtrip_to_exercise():
    b = callable_bond()
    p = Pricer(b, date(2024, 7, 1), exercise=b.calls[0])
    for y in ("0.01", "0.06", "0.15"):
        price = p.price_from_yield(y).clean
        assert abs(p.yield_from_price(price) - D(y)) < D("1e-14")
