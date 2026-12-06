import random
from datetime import date
from decimal import Decimal as D

import pytest
from hypothesis import given, settings, strategies as st

from bondpricer.daycount import DayCount as DC
from bondpricer.demand import (ConstantElasticityDemand as CED, Order, OrderBook, clear_order_book,
                               fit_constant_elasticity, price_elasticity)
from bondpricer.instruments import Bond, YieldConvention as YC
from bondpricer.pricing import Pricer
from helpers import p50


# ------------------------------------------------ constant elasticity
@p50
def test_constant_elasticity_closed_form_and_roundtrip():
    m = CED(q0=1_000_000, y0="0.08", eps="2.5")
    assert m.demand("0.08") == 1_000_000
    assert abs(m.demand("0.09") - 1_000_000 * (D("0.09") / D("0.08")) ** D("2.5")) < D("1e-30")
    for size in ("500000", "1000000", "7300000", "99999999"):
        y = m.clearing_yield(size)
        assert abs(m.demand(y) - D(size)) < D("1e-25")            # solves Q(y*) = S
    assert m.clearing_yield(2_000_000) > m.clearing_yield(1_000_000)    # bigger issue => higher yield
    # eps = d ln Q / d ln y: verify numerically
    y, h = D("0.085"), D("1e-9")
    num = (m.demand(y * (1 + h)).ln() - m.demand(y * (1 - h)).ln()) / ((1 + h).ln() - (1 - h).ln())
    assert abs(num - D("2.5")) < D("1e-15")


@p50
def test_constant_elasticity_validation():
    for kw in (dict(q0=0, y0="0.08", eps=1), dict(q0=1, y0=0, eps=1), dict(q0=1, y0="0.08", eps=0),
               dict(q0=1, y0="0.08", eps=-1)):
        with pytest.raises(ValueError):
            CED(**kw)
    m = CED(1, "0.08", 1)
    with pytest.raises(ValueError):
        m.demand(0)
    with pytest.raises(ValueError):
        m.clearing_yield(0)


# ------------------------------------------------ price elasticity: formula vs an independent numeric derivative
@pytest.mark.parametrize("conv", list(YC))
@pytest.mark.parametrize("y,cpn", [("0.05", "0.09"), ("0.09", "0.09"), ("0.12", "0.06"), ("0.0875", "0")])
@p50
def test_price_elasticity_matches_finite_difference(conv, y, cpn):
    bond = Bond(date(2025, 4, 1), date(2031, 4, 1), cpn, 2, DC.ACT_ACT_ICMA)
    p = Pricer(bond, date(2026, 12, 7), convention=conv)
    eps, y, h = D("1.8"), D(y), D("1e-8")
    model = CED(1_000_000, y, eps)
    formula = price_elasticity(p, y, eps)
    # numeric: d ln Q / d ln P_clean along the yield path, central differences
    q_up, q_dn = model.demand(y + h), model.demand(y - h)
    p_up, p_dn = p.price_from_yield(y + h).clean, p.price_from_yield(y - h).clean
    numeric = (q_up.ln() - q_dn.ln()) / (p_up.ln() - p_dn.ln())
    assert formula < 0 and abs(formula - numeric) < D("1e-6") * abs(formula)
    assert abs(price_elasticity(p, y, 2 * eps) - 2 * formula) < D("1e-30")        # linear in eps


@p50
def test_longer_duration_means_less_price_elastic_demand():
    short = Pricer(Bond(date(2025, 4, 1), date(2028, 4, 1), "0.09", 2), date(2026, 12, 7))
    long_ = Pricer(Bond(date(2025, 4, 1), date(2045, 4, 1), "0.09", 2), date(2026, 12, 7))
    # same yield elasticity: a duration-heavy bond moves a lot in price per yield move, so |E_P| is smaller
    assert abs(price_elasticity(long_, "0.09", 2)) < abs(price_elasticity(short, "0.09", 2))


# ------------------------------------------------ order book: hand-computed example
BOOK = OrderBook(tuple(Order(D(y) / 100, D(q), n) for n, y, q in [
    ("A", "8.25", 5_000_000), ("B", "8.25", 3_000_000), ("C", "8.40", 7_500_000), ("D", "8.50", 10_000_000),
    ("E", "8.50", 5_000_000), ("F", "8.60", 8_000_000), ("G", "8.75", 12_000_000), ("H", "8.75", 6_000_000),
    ("I", "8.90", 9_000_000), ("J", "9.00", 15_000_000), ("K", "9.10", 4_000_000), ("L", "9.25", 20_000_000)]))


@p50
def test_hand_computed_auction():
    r = clear_order_book(BOOK, 50_000_000, lot=100_000)
    assert r.filled and r.clearing_yield == D("0.0875") and r.allocated == 50_000_000 and r.shortfall == 0
    got = {a.investor: a.allocated for a in r.allocations}
    # cumulative below 8.75% = 38.5M, so 11.5M shared by G(12M)/H(6M): 7.6667M/3.8333M -> whole lots 7.7M/3.8M
    assert got == {"A": 5_000_000, "B": 3_000_000, "C": 7_500_000, "D": 10_000_000, "E": 5_000_000,
                   "F": 8_000_000, "G": 7_700_000, "H": 3_800_000}
    assert r.bid_to_cover == D("56500000") / D("50000000")
    assert r.pay_as_bid_yield == D("425.925") / 50 / 100                     # sum(alloc*yield)/size = 8.5185%
    assert r.uniform_yield == D("0.0875") > r.pay_as_bid_yield


@p50
def test_exact_fill_at_a_level_boundary_and_demand_function():
    r = clear_order_book(BOOK, 38_500_000, lot=100_000)               # exactly the cumulative demand at 8.60%
    assert r.clearing_yield == D("0.086") and r.allocated == 38_500_000
    assert all(a.allocated == a.requested for a in r.allocations)
    assert BOOK.demand("0.0875") == 56_500_000 and BOOK.demand("0.08") == 0
    assert BOOK.levels()[0] == (D("0.0825"), D(8_000_000))


@p50
def test_undersubscribed_and_yield_cap():
    r = clear_order_book(BOOK, 200_000_000, lot=100_000)
    assert not r.filled and r.clearing_yield is None and r.allocated == D(104_500_000)
    assert r.shortfall == D(95_500_000) and r.bid_to_cover is None
    capped = clear_order_book(BOOK, 50_000_000, max_yield="0.0850", lot=100_000)      # only bids <= 8.5% eligible
    assert not capped.filled and capped.allocated == D(30_500_000) and all(a.bid_yield <= D("0.085") for a in capped.allocations)
    ok = clear_order_book(BOOK, 30_000_000, max_yield="0.0850", lot=100_000)
    assert ok.filled and ok.clearing_yield == D("0.085")


@p50
def test_lot_validation_and_tie_break():
    with pytest.raises(ValueError, match="multiple of the lot"):
        clear_order_book(BOOK, 50_000_050, lot=100_000)
    with pytest.raises(ValueError, match="multiple of the lot"):
        clear_order_book(OrderBook((Order("0.08", 150_000),)), 100_000, lot=100_000)
    with pytest.raises(ValueError):
        clear_order_book(BOOK, 0)
    with pytest.raises(ValueError):
        Order("0.08", 0)
    with pytest.raises(ValueError):
        OrderBook(())
    # two equal orders, one lot left over: the EARLIER order gets it (deterministic tie-break)
    book = OrderBook((Order("0.08", 3, "first"), Order("0.08", 3, "second")))
    r = clear_order_book(book, 3, lot=1)
    assert {a.investor: a.allocated for a in r.allocations} == {"first": 2, "second": 1}


# ------------------------------------------------ property tests: allocation invariants
orders_st = st.lists(st.tuples(st.integers(700, 760), st.integers(1, 40)), min_size=1, max_size=12)


@settings(max_examples=250)
@given(orders_st, st.integers(1, 400), st.sampled_from([1, 5]), st.one_of(st.none(), st.integers(700, 760)),
       st.randoms(use_true_random=False))
@p50
def test_allocation_invariants(raw, size_lots, lot, cap, rnd):
    book = OrderBook(tuple(Order(D(y) / 10000, D(q * lot), f"i{i}") for i, (y, q) in enumerate(raw)))
    size = D(size_lots * lot)
    cap_y = None if cap is None else D(cap) / 10000
    r = clear_order_book(book, size, max_yield=cap_y, lot=lot)
    eligible = sum((o.quantity for o in book.orders if cap_y is None or o.yield_ <= cap_y), D(0))

    assert r.allocated == min(size, eligible)                                 # exact: no over/under-allocation
    assert r.filled == (eligible >= size)
    assert r.shortfall == (D(0) if r.filled else size - eligible)
    for a in r.allocations:
        assert 0 < a.allocated <= a.requested and a.allocated % lot == 0      # whole lots, never above the bid
        assert cap_y is None or a.bid_yield <= cap_y
    if r.filled:
        y = r.clearing_yield
        assert all(a.bid_yield <= y for a in r.allocations)                   # nobody above the clearing yield
        elig_below = sum((o.quantity for o in book.orders if o.yield_ < y), D(0))
        assert elig_below < size <= book.demand(y)                            # y* is the LOWEST level that fills
        for i, o in enumerate(book.orders):
            if o.yield_ < y:
                assert next(a.allocated for a in r.allocations if a.index == i) == o.quantity   # strictly better bids fully filled
        assert r.pay_as_bid_yield <= y and r.bid_to_cover >= 1
    # determinism, and per-yield-level totals do not depend on the order in which bids were received
    assert clear_order_book(book, size, max_yield=cap_y, lot=lot) == r
    shuffled = list(book.orders)
    rnd.shuffle(shuffled)
    r2 = clear_order_book(OrderBook(tuple(shuffled)), size, max_yield=cap_y, lot=lot)
    totals = lambda res: sorted((a.bid_yield, sum(x.allocated for x in res.allocations if x.bid_yield == a.bid_yield))
                                for a in res.allocations)
    assert r2.clearing_yield == r.clearing_yield and totals(r2) == totals(r)


# ------------------------------------------------ fitting
@p50
def test_fit_recovers_known_elasticity_exactly():
    truth = CED(q0=7_500_000, y0="0.09", eps="3.2")
    ys = [D(x) / 10000 for x in (800, 825, 850, 900, 950, 1000, 1100)]
    cum = [truth.demand(y) for y in ys]
    orders = tuple(Order(y, q - (cum[i - 1] if i else D(0)), None) for i, (y, q) in enumerate(zip(ys, cum)))
    fit = fit_constant_elasticity(OrderBook(orders))
    assert abs(fit.model.eps - D("3.2")) < D("1e-30") and abs(1 - fit.r_squared) < D("1e-30")
    assert fit.points == 7
    # the fitted model reproduces demand at an unseen yield
    assert abs(fit.model.demand("0.0925") - truth.demand("0.0925")) < D("1e-20")


@p50
def test_fit_needs_enough_distinct_levels():
    with pytest.raises(ValueError, match="at least 3"):
        fit_constant_elasticity(OrderBook((Order("0.08", 1), Order("0.09", 1))))
    with pytest.raises(ValueError, match="at least 3"):
        fit_constant_elasticity(OrderBook(tuple(Order("0.08", 1) for _ in range(5))))
