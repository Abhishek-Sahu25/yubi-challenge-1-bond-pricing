from datetime import date
from decimal import Decimal as D

import pytest
from hypothesis import given, settings, strategies as st

from bondpricer.daycount import DayCount as DC
from bondpricer.dates import add_months
from bondpricer.instruments import Amortization as A, Bond, YieldConvention
from bondpricer.pricing import Pricer
from bondpricer.schedule import build_schedule

I, M = date(2024, 1, 1), date(2027, 1, 1)


def amort_bond(**kw):
    base = dict(issue_date=I, maturity_date=M, coupon_rate="0.05", frequency=1,
                day_count=DC.THIRTY_360_US, amortization=(A(date(2025, 1, 1), "0.4"),))
    base.update(kw)
    return Bond(**base)


def test_outstanding_and_redemption_per_period():
    s = build_schedule(amort_bond())
    # 40% is repaid at the END of period 1 (1-Jan-2025): later periods carry 60% outstanding
    assert [p.outstanding for p in s.periods] == [D(1), D("0.6"), D("0.6")]
    assert [p.redemption for p in s.periods] == [D("0.4"), D(0), D("0.6")]


def test_closed_form_price_at_issue():
    r = Pricer(amort_bond(), I).price_from_yield("0.06")
    expected = D(45) / D("1.06") + D(3) / D("1.06") ** 2 + D(63) / D("1.06") ** 3
    assert abs(r.clean - expected) < D("1e-25")


def test_outstanding_normalisation_mid_life():
    p = Pricer(amort_bond(), date(2025, 7, 1))          # inside period 2, which carries 60% outstanding
    assert p.outstanding == D("0.6")
    # per 100 OUTSTANDING: remaining principal sums to exactly 100
    assert abs(sum(cf.principal for cf in p.cashflows) - 100) < D("1e-20")
    # accrued per 100 outstanding ignores the amortization (rate * yf)
    assert abs(p.accrued - D(5) * D(180) / D(360)) < D("1e-25")


def test_settlement_on_amortization_date_belongs_after_repayment():
    p = Pricer(amort_bond(), date(2025, 1, 1))
    assert p.outstanding == D("0.6") and p.accrued == 0


def test_amortization_validation():
    with pytest.raises(ValueError):
        amort_bond(amortization=(A(date(2025, 1, 1), "0.5"), A(date(2025, 1, 1), "0.1")))   # duplicate
    with pytest.raises(ValueError):
        amort_bond(amortization=(A(date(2025, 1, 1), "0.5"), A(date(2026, 1, 1), "0.5")))   # leaves nothing
    with pytest.raises(ValueError):
        amort_bond(amortization=(A(M, "0.3"),))                                              # at maturity
    with pytest.raises(ValueError):
        A(date(2025, 1, 1), "0")
    with pytest.raises(ValueError):
        A(date(2025, 1, 1), "1")
    with pytest.raises(ValueError, match="not coupon dates"):
        build_schedule(amort_bond(amortization=(A(date(2025, 3, 1), "0.2"),)))               # not a coupon date


@pytest.mark.parametrize("conv", list(YieldConvention))
def test_risk_matches_finite_differences(conv):
    b = amort_bond(frequency=2, maturity_date=date(2028, 1, 1),
                   amortization=(A(date(2025, 7, 1), "0.2"), A(date(2026, 7, 1), "0.3")),
                   day_count=DC.ACT_ACT_ICMA)
    p = Pricer(b, date(2025, 2, 10), convention=conv)
    y, h = D("0.07"), D("1e-6")
    r = p.risk(y)
    P0, Pu, Pd = p.dirty(y), p.dirty(y + h), p.dirty(y - h)
    assert abs(r.modified - (-(Pu - Pd) / (2 * h) / P0)) < D("1e-9")
    assert abs(r.convexity - (Pu - 2 * P0 + Pd) / (h * h) / P0) < D("1e-6")


@settings(max_examples=60)
@given(st.dates(date(2000, 1, 1), date(2030, 12, 31)), st.integers(4, 24),
       st.sampled_from([1, 2, 4, 12]), st.integers(1, 1500),
       st.sampled_from([DC.THIRTY_E_360, DC.ACT_ACT_ICMA]), st.data())
def test_par_invariant_with_amortization(issue, nper, f, cbps, dc, data):
    issue = issue.replace(day=min(issue.day, 27))
    step = 12 // f
    idxs = data.draw(st.lists(st.integers(1, nper - 1), unique=True, max_size=min(8, nper - 1)))
    fracs = [data.draw(st.integers(1, 10)) for _ in idxs]               # <= 80% in total
    amort = tuple(A(add_months(issue, i * step), D(x) / 100) for i, x in zip(idxs, fracs))
    bond = Bond(issue, add_months(issue, nper * step), D(cbps) / 10000, f, dc, amortization=amort)
    settle = add_months(issue, data.draw(st.integers(0, nper - 1)) * step)
    p = Pricer(bond, settle)
    assert abs(p.price_from_yield(bond.coupon_rate).clean - 100) < D("1e-15")
    assert abs(sum(cf.principal for cf in p.cashflows) - 100) < D("1e-20")
