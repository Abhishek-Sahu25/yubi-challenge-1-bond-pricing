from datetime import date, timedelta
from decimal import Decimal as D

import pytest
from hypothesis import given, settings, strategies as st

from bondpricer.curve import Curve
from helpers import p50

V = date(2026, 12, 5)
PILLARS = [(date(2027, 12, 5), "0.07"), (date(2031, 12, 5), "0.07"), (date(2041, 12, 5), "0.07")]


def years(d):
    return D((d - V).days) / 365


@pytest.mark.parametrize("comp,expect", [("annual", lambda r, t: (1 + r) ** (-t)),
                                         ("continuous", lambda r, t: (-r * t).exp())])
@p50
def test_flat_curve_is_exact_everywhere(comp, expect):
    c = Curve(V, [(d, "0.07") for d, _ in PILLARS], comp)
    for d in (V + timedelta(days=1), date(2027, 6, 1), date(2027, 12, 5), date(2029, 3, 3),
              date(2041, 12, 5), date(2050, 1, 1), date(2080, 7, 7)):    # before / between / after pillars
        assert abs(c.df(d) - expect(D("0.07"), years(d))) < D("1e-40"), d


@p50
def test_pillars_reproduced_and_df_at_valuation_is_one():
    c = Curve(V, [(date(2027, 12, 5), "0.065"), (date(2029, 12, 5), "0.072"), (date(2036, 12, 5), "0.078")])
    assert c.df(V) == 1
    for d, r in c.pillars:
        assert abs(c.zero_rate(d) - r) < D("1e-40")
        assert abs(c.df(d) - (1 + r) ** (-years(d))) < D("1e-40")


@p50
def test_log_linear_interpolation_and_forward_consistency():
    c = Curve(V, [(date(2027, 12, 5), "0.065"), (date(2029, 12, 5), "0.072")])
    a, b = date(2027, 12, 5), date(2029, 12, 5)
    for days in (1, 100, 365, 700):                  # explicit weight, since a date cannot be a half-day
        d = a + timedelta(days=days)
        w = D(days) / D((b - a).days)
        assert abs(c.ln_df(d) - ((1 - w) * c.ln_df(a) + w * c.ln_df(b))) < D("1e-40")   # linear in ln DF
    # piecewise-constant forward: two sub-period continuous forwards inside one segment coincide
    d1, d2, d3 = date(2028, 3, 1), date(2028, 9, 1), date(2029, 3, 1)
    f12 = (c.ln_df(d1) - c.ln_df(d2)) / (D((d2 - d1).days) / 365)
    f23 = (c.ln_df(d2) - c.ln_df(d3)) / (D((d3 - d2).days) / 365)
    assert abs(f12 - f23) < D("1e-35")


@p50
def test_extrapolation_is_continuous_and_uses_last_forward():
    c = Curve(V, [(date(2027, 12, 5), "0.065"), (date(2029, 12, 5), "0.072")])
    last = date(2029, 12, 5)
    assert abs(c.ln_df(last + timedelta(days=1)) - c.ln_df(last)) < D("0.001")
    d1, d2 = date(2031, 1, 1), date(2032, 1, 1)
    seg = (c.ln_df(last) - c.ln_df(date(2027, 12, 5))) / (years(last) - years(date(2027, 12, 5)))
    assert abs((c.ln_df(d2) - c.ln_df(d1)) / (years(d2) - years(d1)) - seg) < D("1e-35")


@p50
def test_forward_rate_definition_and_compounding_consistency():
    c = Curve(V, [(date(2027, 12, 5), "0.065"), (date(2029, 12, 5), "0.072"), (date(2036, 12, 5), "0.078")])
    a, b, d = date(2027, 3, 1), date(2028, 9, 1), date(2031, 6, 1)
    fab, fbd, fad = c.forward_rate(a, b), c.forward_rate(b, d), c.forward_rate(a, d)
    ta, tb, td = D((b - a).days) / 365, D((d - b).days) / 365, D((d - a).days) / 365
    assert abs((1 + fab * ta) * (1 + fbd * tb) - (1 + fad * td)) < D("1e-35")
    assert abs(1 + fab * ta - c.df(a) / c.df(b)) < D("1e-35")
    with pytest.raises(ValueError):
        c.forward_rate(b, a)


@p50
def test_shift():
    c = Curve(V, [(date(2027, 12, 5), "0.065"), (date(2029, 12, 5), "0.072")])
    s = c.shifted(25)
    assert [r for _, r in s.pillars] == [D("0.0675"), D("0.0745")]
    assert c.shifted(0) == c
    assert s.df(date(2029, 12, 5)) < c.df(date(2029, 12, 5))


@p50
def test_validation():
    with pytest.raises(ValueError):
        Curve(V, [])
    with pytest.raises(ValueError):
        Curve(V, [(date(2027, 1, 1), "0.05"), (date(2027, 1, 1), "0.06")])
    with pytest.raises(ValueError):
        Curve(V, [(V, "0.05")])                                   # pillar not after valuation
    with pytest.raises(ValueError):
        Curve(V, [(date(2027, 1, 1), "-1")])                      # DF undefined
    with pytest.raises(ValueError):
        Curve(V, [(date(2027, 1, 1), "0.05")], "weekly")
    c = Curve(V, [(date(2027, 1, 1), "0.05")])
    with pytest.raises(ValueError):
        c.df(date(2026, 12, 1))                                   # before valuation date
    with pytest.raises(ValueError):
        c.zero_rate(V)


@p50
def test_single_pillar_extrapolates_flat():
    c = Curve(V, [(date(2027, 12, 5), "0.06")])
    assert abs(c.df(date(2040, 1, 1)) - D("1.06") ** (-years(date(2040, 1, 1)))) < D("1e-40")


rates = st.integers(0, 1500).map(lambda x: D(x) / 10000)


@settings(max_examples=80)
@given(st.lists(st.tuples(st.integers(30, 12000), rates), min_size=1, max_size=6, unique_by=lambda x: x[0]),
       st.lists(st.integers(1, 20000), min_size=3, max_size=3, unique=True))
@p50
def test_random_curve_properties(pts, offs):
    c = Curve(V, [(V + timedelta(days=d), r) for d, r in pts])
    d1, d2, d3 = sorted(V + timedelta(days=o) for o in offs)
    assert c.df(d1) > 0 and c.df(d2) > 0 and c.df(d3) > 0                  # DF is always positive
    f12, f23, f13 = c.forward_rate(d1, d2), c.forward_rate(d2, d3), c.forward_rate(d1, d3)
    t12, t23, t13 = (D((d2 - d1).days) / 365, D((d3 - d2).days) / 365, D((d3 - d1).days) / 365)
    lhs, rhs = (1 + f12 * t12) * (1 + f23 * t23), 1 + f13 * t13
    # RELATIVE tolerance: a 1-day pillar gap can imply forwards ~1e17, so absolute error scales with magnitude
    assert abs(lhs - rhs) <= D("1e-30") * max(D(1), abs(rhs))


@settings(max_examples=60)
@given(st.lists(st.tuples(st.integers(30, 12000), rates), min_size=1, max_size=6, unique_by=lambda x: x[0]),
       st.lists(st.integers(1, 20000), min_size=3, max_size=3, unique=True))
@p50
def test_upward_sloping_curve_has_decreasing_df(pts, offs):
    # DF decreases iff forwards are >= 0. Sorting the rates ascending makes t*r increasing => ln DF decreasing.
    pts = sorted(pts)
    rs = sorted(r for _, r in pts)
    c = Curve(V, [(V + timedelta(days=d), r) for (d, _), r in zip(pts, rs)])
    d1, d2, d3 = sorted(V + timedelta(days=o) for o in offs)
    assert D(0) < c.df(d3) <= c.df(d2) <= c.df(d1) <= 1


@p50
def test_inverted_curve_can_have_negative_forward_documented():
    # Non-negative zero rates do NOT guarantee a decreasing DF: this inverted pair gives a negative forward.
    c = Curve(V, [(V + timedelta(days=30), "0.0001"), (V + timedelta(days=31), "0")])
    assert c.df(V + timedelta(days=31)) > c.df(V + timedelta(days=30))
    assert c.forward_rate(V + timedelta(days=30), V + timedelta(days=31)) < 0
