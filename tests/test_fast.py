"""Fast path (NumPy float64) vs the Decimal reference engine, plus solver/layout invariants."""
import random
from datetime import date, timedelta
from decimal import Decimal as D

import numpy as np
import pytest
from hypothesis import given, reject, settings, strategies as st

from bondpricer.curve import Curve
from bondpricer.curve_pricing import price_on_curve, spread_from_price
from bondpricer.daycount import DayCount as DC
from bondpricer.fast import Book, _ln_df
from bondpricer.instruments import Bond, FloatingSpec, YieldConvention as YC
from bondpricer.pricing import Pricer
from bondpricer.schedule import build_schedule
from bondpricer.synth import random_universe
from helpers import p50

# Bounds are ~100x the errors MEASURED in development (price 5.7e-14, yield 1.2e-14 per unit).
PRICE_TOL = 1e-11
YIELD_TOL = 1e-11
UNIV = random_universe(500, seed=11)
ITEMS = [(b, s) for b, s, _ in UNIV]
YS = np.array([float(y) for *_, y in UNIV])


def compile_or_reject(items, conv=None):
    """Book.compile, treating ONLY the documented ambiguous-payment-window rejection as 'invalid input: skip'."""
    try:
        return Book.compile(items, convention=conv)
    except ValueError as e:
        if "ownership of that coupon is ambiguous" in str(e):
            reject()
        raise


def ref_price(b, s, y, conv=None):
    return Pricer(b, s, convention=conv).price_from_yield(y)


# ------------------------------------------------------------------ price parity
def test_excel_price_example():
    b = Bond(date(2007, 11, 15), date(2017, 11, 15), "0.0575", 2, DC.THIRTY_360_US)
    clean, dirty = Book.compile([(b, date(2008, 2, 15))]).price(0.065)
    assert abs(clean[0] - 94.63436162) < 1e-8 and abs((dirty - clean)[0] - 1.4375) < 1e-12


@pytest.mark.parametrize("conv", [None, YC.PERIODIC, YC.ACT365_ANNUAL])
def test_price_parity_with_decimal_engine(conv):
    book = Book.compile(ITEMS, convention=conv)
    clean, dirty = book.price(YS)
    errs = []
    for i, (b, s, y) in enumerate(UNIV[:200]):
        r = ref_price(b, s, y, conv)
        errs += [abs(clean[i] - float(r.clean)), abs(dirty[i] - float(r.dirty))]
    assert max(errs) < PRICE_TOL, max(errs)
    assert np.allclose(dirty - clean, [float(Pricer(b, s, convention=conv).accrued) for b, s in ITEMS], atol=1e-12)


def test_risk_parity_with_decimal_engine():
    book = Book.compile(ITEMS)
    r = book.risk(YS)
    for i, (b, s, y) in enumerate(UNIV[:150]):
        k = Pricer(b, s).risk(y)
        assert abs(r["macaulay"][i] - float(k.macaulay)) < 1e-10
        assert abs(r["modified"][i] - float(k.modified)) < 1e-10
        assert abs(r["convexity"][i] - float(k.convexity)) < 1e-8 * max(1.0, float(k.convexity))
        assert abs(r["dv01"][i] - float(k.dv01)) < 1e-10


def test_yield_parity_and_roundtrip():
    book = Book.compile(ITEMS)
    clean, dirty = book.price(YS)
    for kind, px in (("clean", clean), ("dirty", dirty)):
        y = book.yield_from_price(px, kind)
        assert np.abs(y - YS).max() < YIELD_TOL, kind
    y = book.yield_from_price(clean)
    for i, (b, s, yy) in enumerate(UNIV[:60]):                       # against the Decimal Brent solver
        ref = Pricer(b, s).yield_from_price(D(float(clean[i])))
        assert abs(y[i] - float(ref)) < YIELD_TOL


@settings(max_examples=60)
@given(st.dates(date(2005, 1, 1), date(2035, 12, 31)), st.integers(60, 9000), st.sampled_from([1, 2, 4, 12]),
       st.integers(0, 2000), st.sampled_from(list(DC)), st.floats(0, 0.999), st.integers(-100, 3000),
       st.sampled_from(list(YC)))
def test_random_bond_parity_including_negative_yields(issue, days, f, cbps, dc, frac, ybps, conv):
    b = Bond(issue, issue + timedelta(days=days), D(cbps) / 10000, f, dc)
    s = issue + timedelta(days=int(frac * (days - 1)))
    y = D(ybps) / 10000
    book = compile_or_reject([(b, s)], conv)
    clean, _ = book.price(float(y))
    ref = ref_price(b, s, y, conv)
    assert abs(clean[0] - float(ref.clean)) < PRICE_TOL
    assert abs(book.yield_from_price(clean)[0] - float(y)) < 1e-9          # tiny-duration bonds are ill-conditioned
    k, kr = book.risk(float(y)), Pricer(b, s, convention=conv).risk(y)
    assert abs(k["modified"][0] - float(kr.modified)) < 1e-9


# ------------------------------------------------------------------ layout and independence invariants
def test_size_classes_and_padding_are_inert():
    book = Book.compile(ITEMS)
    assert sum(book.size_classes.values()) == len(ITEMS)
    for b in book._blocks:
        assert b.k >= 4 and (b.k & (b.k - 1)) == 0                       # power of two
        assert (b.nflows <= b.k).all() and (b.nflows > b.k // 2).all() or b.k == 4
        for r in range(len(b.idx)):
            pad = slice(int(b.nflows[r]), None)
            assert (b.amount[r, pad] == 0).all() and (b.tau[r, pad] == 0).all()
            assert (b.pay_ord[r, pad] == b.settle_ord[r]).all()


def test_results_come_back_in_input_order():
    order = list(range(len(ITEMS)))
    random.Random(5).shuffle(order)
    a = Book.compile(ITEMS).price(YS)[0]
    b = Book.compile([ITEMS[i] for i in order]).price(YS[order])[0]
    assert np.allclose(b, a[order], atol=1e-12, rtol=0)


def test_chunking_does_not_change_results_and_rows_are_independent():
    book = Book.compile(ITEMS)
    base_p, base_y = book.dirty(YS), book.yield_from_price(book.price(YS)[0])
    for me in (7, 64, 1000, 1 << 20):
        assert np.allclose(book.dirty(YS, max_elems=me), base_p, atol=1e-11, rtol=0), me
        assert np.allclose(book.yield_from_price(book.price(YS)[0], max_elems=me), base_y, atol=1e-11, rtol=0), me
    for i in (0, 123, 499):                                              # a row alone equals the row in a batch
        solo = Book.compile([ITEMS[i]]).dirty(YS[i])[0]
        assert abs(solo - base_p[i]) < 1e-11


def test_deterministic_and_tiled_book_matches():
    book = Book.compile(ITEMS)
    assert np.array_equal(book.price(YS)[0], book.price(YS)[0])
    t = book.tiled(3)
    assert t.n == 3 * book.n
    assert np.allclose(t.dirty(np.tile(YS, 3)), np.tile(book.dirty(YS), 3), atol=1e-11, rtol=0)


def test_scalar_and_shape_handling():
    book = Book.compile(ITEMS[:10])
    assert np.allclose(book.dirty(0.07), book.dirty(np.full(10, 0.07)))
    with pytest.raises(ValueError, match="length 10"):
        book.dirty(np.ones(9) * 0.05)


# ------------------------------------------------------------------ rejection of bad input
def test_bad_inputs_are_rejected():
    b = Bond(date(2025, 1, 1), date(2026, 1, 1), "0.05", 2)
    book = Book.compile([(b, date(2025, 3, 1))])
    with pytest.raises(ValueError, match="1 \\+ y/m > 0"):
        book.dirty(-2.5)
    with pytest.raises(ValueError, match="finite"):
        book.dirty(float("nan"))
    for bad in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and positive"):
            book.yield_from_price(bad)
    with pytest.raises(ValueError, match="no yield reproduces"):
        book.yield_from_price(1e30)                                      # not reachable by any yield
    with pytest.raises(ValueError, match="no yield-based price"):
        Book.compile([(Bond(date(2025, 1, 1), date(2026, 1, 1), 0, 4, floating=FloatingSpec("0.01")),
                       date(2025, 3, 1))])
    with pytest.raises(ValueError):
        Book.compile([(b, date(2026, 1, 1))])                            # settlement at maturity


# ------------------------------------------------------------------ curve fast path
V = date(2026, 12, 5)
CURVE = Curve(V, [(date(2027, 6, 5), "0.065"), (date(2029, 12, 5), "0.072"), (date(2036, 12, 5), "0.078")])
LIVE = random_universe(150, seed=21, live_on=V)
LITEMS = [(b, s) for b, s, _ in LIVE]


def test_curve_log_df_vectorisation_matches_reference():
    dates = [V, V + timedelta(days=1), date(2027, 3, 1), date(2027, 6, 5), date(2028, 1, 1), date(2029, 12, 5),
             date(2033, 3, 3), date(2036, 12, 5), date(2045, 1, 1), date(2070, 1, 1)]
    t = np.array([(d - V).days / 365.0 for d in dates])
    ref = [float(CURVE.ln_df(d)) for d in dates]
    assert np.allclose(_ln_df(t, CURVE), ref, atol=1e-13, rtol=0)
    one = Curve(V, [(date(2027, 12, 5), "0.06")])                        # single pillar: flat zero both sides
    assert np.allclose(_ln_df(t, one), [float(one.ln_df(d)) for d in dates], atol=1e-13, rtol=0)


def test_curve_price_and_spread_parity():
    book = Book.compile(LITEMS)
    rng = np.random.default_rng(3)
    sp = rng.uniform(-0.01, 0.05, book.n)
    clean, dirty = book.price_on_curve(CURVE, sp)
    for i in range(0, 150, 3):
        b, s = LITEMS[i]
        ref = price_on_curve(b, s, CURVE, spread=D(float(sp[i])))
        assert abs(clean[i] - float(ref.clean)) < PRICE_TOL and abs(dirty[i] - float(ref.dirty)) < PRICE_TOL
    back = book.spread_from_price(CURVE, clean)
    assert np.abs(back - sp).max() < 1e-11
    assert np.abs(book.spread_from_price(CURVE, dirty, "dirty") - sp).max() < 1e-11
    for i in range(0, 150, 15):                                          # against the Decimal Brent solver
        b, s = LITEMS[i]
        ref = spread_from_price(b, s, CURVE, D(float(clean[i])))
        assert abs(back[i] - float(ref)) < 1e-10


def test_curve_path_rejects_settlement_before_valuation_date():
    b = Bond(date(2025, 4, 1), date(2031, 4, 1), "0.09", 2)
    with pytest.raises(ValueError, match="before the curve valuation date"):
        Book.compile([(b, date(2026, 12, 1))]).price_on_curve(CURVE)


def test_flat_curve_fast_price_equals_fast_xirr_yield_price():
    flat = Curve(V, [(V + timedelta(days=365), "0.07"), (V + timedelta(days=9000), "0.07")])
    bk_curve = Book.compile(LITEMS)
    bk_xirr = Book.compile(LITEMS, convention=YC.ACT365_ANNUAL)
    assert np.allclose(bk_curve.price_on_curve(flat)[1], bk_xirr.dirty(0.07), atol=1e-10, rtol=0)


# ------------------------------------------------------------------ optimisation equivalence
def naive_periods_between(sched, start, end):
    """The original O(n) algorithm, kept here as the oracle for the bisect optimisation."""
    from fractions import Fraction
    total = Fraction(0)
    for a, b in zip(sched.grid, sched.grid[1:]):
        lo, hi = max(a, start), min(b, end)
        if hi > lo:
            total += Fraction((hi - lo).days, (b - a).days)
    return total


def test_periods_between_optimisation_is_exactly_equivalent():
    rng = random.Random(9)
    for b, _s, _y in random_universe(120, seed=4):
        sched = build_schedule(b)
        g0, gN = sched.grid[0], sched.grid[-1]
        span = (gN - g0).days
        for _ in range(25):
            a = g0 + timedelta(days=rng.randrange(0, span + 1))
            e = a + timedelta(days=rng.randrange(0, (gN - a).days + 1))
            assert sched.periods_between(a, e) == naive_periods_between(sched, a, e)
        for a, e in ((g0, gN), (gN, gN), (g0, g0), (g0 - timedelta(days=30), g0 + timedelta(days=30)),
                     (gN - timedelta(days=30), gN + timedelta(days=30))):
            assert sched.periods_between(a, e) == naive_periods_between(sched, a, e)


def test_solver_converges_at_the_float64_noise_floor_regression():
    # Found by Hypothesis: a bond 10 days from maturity has slope ~ -2.7, so one ulp of price (~1.4e-14)
    # is ~1e-14 of yield == xtol; the iterate flipped between two adjacent floats and never "converged".
    issue = date(2005, 1, 1)
    b = Bond(issue, issue + timedelta(days=8977), D(769) / 10000, 12, DC.ACT_ACT_ICMA)
    s = issue + timedelta(days=int(0.999 * 8976))
    assert (b.maturity_date - s).days == 10
    book = Book.compile([(b, s)])
    clean, _ = book.price(-0.002)
    y = book.yield_from_price(clean)
    assert abs(y[0] + 0.002) < 1e-13                                     # accurate to the conditioning limit
    ref = Pricer(b, s).yield_from_price(D(float(clean[0])))
    assert abs(y[0] - float(ref)) < 1e-12


@settings(max_examples=120)
@given(st.dates(date(2005, 1, 1), date(2035, 12, 31)), st.integers(30, 9000), st.sampled_from([1, 2, 4, 12]),
       st.integers(0, 2500), st.sampled_from(list(DC)), st.floats(0.90, 0.99999), st.integers(-150, 6000),
       st.sampled_from(list(YC)))
def test_solver_near_maturity_with_conditioning_aware_tolerance(issue, days, f, cbps, dc, frac, ybps, conv):
    """Settle in the last 10% of life (tiny duration = ill-conditioned yield) and demand the TRUE limit:
    a yield cannot be resolved better than ~ noise / modified duration."""
    b = Bond(issue, issue + timedelta(days=days), D(cbps) / 10000, f, dc)
    s = issue + timedelta(days=min(days - 1, int(frac * (days - 1))))
    y = D(ybps) / 10000
    book = compile_or_reject([(b, s)], conv)
    clean, _ = book.price(float(y))
    got = book.yield_from_price(clean)[0]                                  # must converge, never raise
    mod = max(float(Pricer(b, s, convention=conv).risk(y).modified), 1e-4)
    # float64 resolves a price near 100 to ~1.4e-14, so the attainable yield error is ~ 1e-13 / modified duration
    assert abs(got - float(y)) <= 1e-12 + 1e-13 / mod
