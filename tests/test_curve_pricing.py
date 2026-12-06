from datetime import date, timedelta
from decimal import Decimal as D

import pytest
from hypothesis import given, settings, strategies as st

from bondpricer.analytics import yield_analysis
from bondpricer.calendars import BusinessDayConvention as B
from bondpricer.curve import Curve
from bondpricer.curve_pricing import (effective_risk, price_on_curve, project_cashflows,
                                      spread_from_price)
from bondpricer.daycount import DayCount as DC
from bondpricer.instruments import (Amortization as A, Bond, ExerciseOption as X, FloatingSpec,
                                    YieldConvention as YC)
from bondpricer.pricing import Pricer
from helpers import p50

V = date(2026, 12, 5)


def flat(r, val=V):
    return Curve(val, [(val + timedelta(days=365), r), (val + timedelta(days=3650), r),
                       (val + timedelta(days=12000), r)])


CURVE = Curve(V, [(date(2027, 6, 5), "0.065"), (date(2029, 12, 5), "0.072"), (date(2036, 12, 5), "0.078")])


# ------------------------------------------------ fixed bonds: cross-checks against the yield engine
@settings(max_examples=60)
@given(st.dates(date(2020, 1, 1), date(2030, 12, 31)), st.integers(200, 6000),
       st.sampled_from([1, 2, 4, 12]), st.integers(0, 1500),
       st.sampled_from([DC.THIRTY_360_US, DC.THIRTY_E_360, DC.ACT_365F, DC.ACT_ACT_ISDA, DC.ACT_ACT_ICMA]),
       st.floats(0, 0.99), st.integers(0, 100), st.integers(0, 2000))
@p50
def test_flat_curve_equals_xirr_mode_yield_price(issue, days, f, cbps, dc, frac, lead, ybps):
    bond = Bond(issue, issue + timedelta(days=days), D(cbps) / 10000, f, dc,
                business_day_convention=B.FOLLOWING)
    settle = issue + timedelta(days=int(frac * (days - 1)))
    y = D(ybps) / 10000
    curve = flat(y, val=settle - timedelta(days=lead))       # valuation date on/before settlement
    c = price_on_curve(bond, settle, curve)
    x = Pricer(bond, settle, convention=YC.ACT365_ANNUAL).price_from_yield(y)
    assert abs(c.dirty - x.dirty) < D("1e-30")               # independent code paths agree
    assert abs(c.clean - x.clean) < D("1e-30") and abs(c.accrued - x.accrued) < D("1e-30")


@p50
def test_cashflow_projection_matches_yield_engine_for_amortizing_bond():
    bond = Bond(date(2025, 1, 15), date(2029, 1, 15), "0.095", 4, DC.ACT_ACT_ICMA,
                amortization=(A(date(2027, 1, 15), "0.25"), A(date(2028, 1, 15), "0.25")))
    settle = date(2026, 12, 7)
    proj = project_cashflows(bond, settle, CURVE)
    p = Pricer(bond, settle)
    assert proj.outstanding == p.outstanding and abs(proj.accrued - p.accrued) < D("1e-35")
    assert [f.pay_date for f in proj.cashflows] == [c.pay_date for c in p.cashflows]
    for a, b in zip(proj.cashflows, p.cashflows):
        assert abs(a.coupon - b.coupon) < D("1e-35") and abs(a.principal - b.principal) < D("1e-35")


@p50
def test_call_exercise_on_curve():
    bond = Bond(date(2024, 1, 1), date(2029, 1, 1), "0.06", 1, DC.THIRTY_360_US,
                calls=(X(date(2027, 1, 1), "102"),))
    px = price_on_curve(bond, date(2025, 1, 1), flat("0.05", date(2025, 1, 1)), exercise=bond.calls[0])
    expected = D(6) / D("1.05") + D(108) / D("1.05") ** 2          # 6 at 2026, 6 + 102 at 2027
    assert abs(px.dirty - expected) < D("1e-30")


# ------------------------------------------------ z-spread
@p50
def test_zspread_roundtrip_monotonicity_and_zero_at_curve_price():
    bond = Bond(date(2025, 4, 1), date(2031, 4, 1), "0.09", 2, DC.ACT_ACT_ICMA)
    settle = date(2026, 12, 7)
    at_curve = price_on_curve(bond, settle, CURVE)
    assert abs(spread_from_price(bond, settle, CURVE, at_curve.clean)) < D("1e-25")
    prev = None
    for s in ("-0.01", "0", "0.005", "0.02", "0.10"):
        px = price_on_curve(bond, settle, CURVE, spread=s).clean
        assert prev is None or px < prev                           # strictly decreasing in spread
        prev = px
        assert abs(spread_from_price(bond, settle, CURVE, px) - D(s)) < D("1e-15")
    d = price_on_curve(bond, settle, CURVE, spread="0.0123").dirty
    assert abs(spread_from_price(bond, settle, CURVE, d, "dirty") - D("0.0123")) < D("1e-15")
    with pytest.raises(ValueError):
        spread_from_price(bond, settle, CURVE, 0)


@p50
def test_flat_curve_effective_duration_equals_modified_duration():
    bond = Bond(date(2025, 4, 1), date(2031, 4, 1), "0.09", 1, DC.ACT_ACT_ICMA)
    settle = date(2026, 4, 1)
    r = effective_risk(bond, settle, flat("0.08", settle))
    m = Pricer(bond, settle, convention=YC.ACT365_ANNUAL).risk("0.08")
    assert abs(r.duration - m.modified) < D("1e-6")                # finite-difference vs analytic
    assert abs(r.convexity - m.convexity) < D("1e-3")
    assert r.dv01 < 0


# ------------------------------------------------ floaters
def frn(**kw):
    base = dict(issue_date=date(2026, 12, 5), maturity_date=date(2029, 12, 5), coupon_rate=0, frequency=4,
                day_count=DC.ACT_365F, business_day_convention=B.UNADJUSTED, floating=FloatingSpec("0"))
    base.update(kw)
    return Bond(**base)


@p50
def test_floater_prices_at_par_on_a_reset_date_and_has_zero_effective_duration():
    bond = frn()
    for settle in (date(2026, 12, 5),):
        assert abs(price_on_curve(bond, settle, CURVE).dirty - 100) < D("1e-35")
        r = effective_risk(bond, settle, CURVE)                    # par for ANY curve => no rate risk
        assert abs(r.duration) < D("1e-30") and abs(r.dv01) < D("1e-28")


@p50
def test_floater_spread_adds_a_pure_annuity():
    spread = D("0.0175")
    bond, plain = frn(floating=FloatingSpec(spread)), frn()
    settle = date(2026, 12, 5)
    price = price_on_curve(bond, settle, CURVE).dirty
    assert price > 100
    sched_end = [date(2027, 3, 5), date(2027, 6, 5), date(2027, 9, 5), date(2027, 12, 5), date(2028, 3, 5),
                 date(2028, 6, 5), date(2028, 9, 5), date(2028, 12, 5), date(2029, 3, 5), date(2029, 6, 5),
                 date(2029, 9, 5), date(2029, 12, 5)]
    starts = [settle] + sched_end[:-1]
    annuity = sum((D((e - s).days) / 365 * CURVE.df(e) for s, e in zip(starts, sched_end)), D(0)) / CURVE.df(settle)
    assert abs(price - (100 + 100 * spread * annuity)) < D("1e-30")      # independent closed form
    assert abs(price_on_curve(plain, settle, CURVE).dirty - 100) < D("1e-35")


@p50
def test_floater_requires_fixing_for_a_period_that_already_started():
    bond = frn(issue_date=date(2026, 10, 1), maturity_date=date(2029, 10, 1))
    settle = date(2026, 12, 7)                                      # inside the period starting 2026-10-01
    with pytest.raises(ValueError, match="missing index fixing"):
        price_on_curve(bond, settle, CURVE)
    with pytest.raises(ValueError, match="missing index fixing"):
        price_on_curve(bond, settle, CURVE, fixings={date(2026, 7, 1): D("0.06")})   # wrong date
    base = price_on_curve(bond, settle, CURVE, fixings={date(2026, 10, 1): D("0.06")})
    bump = price_on_curve(bond, settle, CURVE, fixings={date(2026, 10, 1): D("0.07")})
    # +1% fixing raises ONLY the current coupon (linear): dirty by 100*1%*yf*DF(pay)/DF(settle), accrued by 100*1%*accrued_yf
    pay = date(2027, 1, 1)
    yf = D((pay - date(2026, 10, 1)).days) / 365
    assert abs((bump.dirty - base.dirty) - 100 * D("0.01") * yf * CURVE.df(pay) / CURVE.df(settle)) < D("1e-30")
    acc_yf = D((settle - date(2026, 10, 1)).days) / 365
    assert abs((bump.accrued - base.accrued) - 100 * D("0.01") * acc_yf) < D("1e-30")
    assert abs(base.projection.cashflows[0].rate - D("0.06")) < D("1e-40")
    assert abs(base.projection.cashflows[1].rate - CURVE.forward_rate(pay, date(2027, 4, 1))) < D("1e-35")


@p50
def test_floor_and_cap_bind():
    lo = frn(floating=FloatingSpec("0", floor="0.09"))              # forwards ~6.5-7.8% => floor binds
    hi = frn(floating=FloatingSpec("0", cap="0.05"))                # cap binds
    free = frn()
    settle = date(2026, 12, 5)
    for b, expect in ((lo, D("0.09")), (hi, D("0.05"))):
        rates = [f.rate for f in project_cashflows(b, settle, CURVE).cashflows]
        assert all(r == expect for r in rates), rates
    assert (price_on_curve(hi, settle, CURVE).dirty < price_on_curve(free, settle, CURVE).dirty
            < price_on_curve(lo, settle, CURVE).dirty)


@p50
def test_floater_validation_and_yield_engine_rejection():
    with pytest.raises(ValueError, match="coupon_rate 0"):
        Bond(date(2026, 12, 5), date(2029, 12, 5), "0.05", 4, floating=FloatingSpec("0.01"))
    with pytest.raises(ValueError):
        FloatingSpec("0.01", floor="0.10", cap="0.05")
    with pytest.raises(ValueError):
        FloatingSpec("1.5")
    with pytest.raises(ValueError, match="no yield-based price"):
        Pricer(frn(), date(2026, 12, 5))
    with pytest.raises(ValueError, match="no yield-based price"):
        yield_analysis(frn(), date(2026, 12, 5), "100")


@p50
def test_settlement_validation():
    bond = Bond(date(2025, 4, 1), date(2031, 4, 1), "0.09", 2)
    with pytest.raises(ValueError, match="before the curve valuation date"):
        price_on_curve(bond, date(2026, 12, 1), CURVE)
    with pytest.raises(ValueError):
        price_on_curve(bond, date(2031, 4, 1), CURVE)
    with pytest.raises(ValueError):
        price_on_curve(bond, date(2026, 12, 7), CURVE, exercise=X(date(2027, 3, 3), "100"))
