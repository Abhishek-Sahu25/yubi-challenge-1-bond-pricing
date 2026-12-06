"""Investor demand models and issue clearing.

Two models of demand for a new issue, as a function of the issue yield y
(higher yield => more demand):

1. ConstantElasticityDemand:  Q(y) = Q0 * (y / y0)^eps,   eps = d ln Q / d ln y.
   Clearing yield for target size S has a closed form: y* = y0 * (S / Q0)^(1/eps).

2. OrderBook: investors submit (min acceptable yield, quantity) bids.
   Demand(y) = sum of quantities with bid yield <= y (a step function).

Price elasticity of demand (the quantity the problem statement asks for):
    E_P = d ln Q / d ln P_clean = eps / ( -y * D_mod * P_dirty / P_clean )
because dP/dy = -D_mod * P_dirty (accrued interest does not depend on y). It is negative:
demand falls as price rises, and a longer duration or higher yield makes demand LESS
price-elastic for the same yield elasticity.

Auction (clear_order_book): the clearing yield is the LOWEST bid level at which cumulative
demand reaches the issue size. Bids below it are filled in full; bids exactly at it share
the remainder pro rata in whole lots by largest remainder (exact rational arithmetic, ties
to the earlier order), so total allocated == size exactly. Both uniform-price (everyone
gets the clearing yield) and pay-as-bid costs are reported.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Sequence

from .instruments import to_decimal

PREC = 50
ZERO, ONE = Decimal(0), Decimal(1)


# ---------------------------------------------------------------- constant elasticity
@dataclass(frozen=True)
class ConstantElasticityDemand:
    q0: Decimal       # quantity demanded at the reference yield
    y0: Decimal       # reference yield (fraction, > 0)
    eps: Decimal      # yield elasticity of demand (> 0)

    def __post_init__(self) -> None:
        for name in ("q0", "y0", "eps"):
            object.__setattr__(self, name, to_decimal(getattr(self, name)))
        if self.q0 <= 0 or self.y0 <= 0 or self.eps <= 0:
            raise ValueError("q0, y0 and eps must all be positive")

    def demand(self, y) -> Decimal:
        y = to_decimal(y)
        if y <= 0:
            raise ValueError("the constant-elasticity model needs y > 0")
        with localcontext() as ctx:
            ctx.prec = PREC
            return self.q0 * (y / self.y0) ** self.eps

    def clearing_yield(self, size) -> Decimal:
        size = to_decimal(size)
        if size <= 0:
            raise ValueError("size must be positive")
        with localcontext() as ctx:
            ctx.prec = PREC
            return self.y0 * (size / self.q0) ** (ONE / self.eps)


def price_elasticity(pricer, y, eps) -> Decimal:
    """Elasticity of demand with respect to the CLEAN price (see module docstring)."""
    y, eps = to_decimal(y), to_decimal(eps)
    if y <= 0:
        raise ValueError("y must be positive")
    with localcontext() as ctx:
        ctx.prec = PREC
        r = pricer.price_from_yield(y)
        d_mod = pricer.risk(y).modified
        return eps / (-y * d_mod * r.dirty / r.clean)


# ---------------------------------------------------------------- order book
@dataclass(frozen=True)
class Order:
    yield_: Decimal          # minimum acceptable yield, as a fraction
    quantity: Decimal        # face amount
    investor: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "yield_", to_decimal(self.yield_))
        object.__setattr__(self, "quantity", to_decimal(self.quantity))
        if self.quantity <= 0:
            raise ValueError("order quantity must be positive")


@dataclass(frozen=True)
class OrderBook:
    orders: tuple[Order, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "orders", tuple(self.orders))
        if not self.orders:
            raise ValueError("an order book needs at least one order")

    def demand(self, y) -> Decimal:
        y = to_decimal(y)
        with localcontext() as ctx:
            ctx.prec = PREC
            return sum((o.quantity for o in self.orders if o.yield_ <= y), ZERO)

    def levels(self) -> list[tuple[Decimal, Decimal]]:
        """[(yield, cumulative demand at that yield)] ascending, one row per distinct bid yield."""
        out: list[tuple[Decimal, Decimal]] = []
        with localcontext() as ctx:
            ctx.prec = PREC
            for y in sorted({o.yield_ for o in self.orders}):
                out.append((y, self.demand(y)))
        return out


@dataclass(frozen=True)
class Allocation:
    index: int               # position in the input order list
    investor: str | None
    bid_yield: Decimal
    requested: Decimal
    allocated: Decimal


@dataclass(frozen=True)
class ClearingResult:
    filled: bool
    size: Decimal
    clearing_yield: Decimal | None     # None when the issue cannot be filled
    allocated: Decimal
    shortfall: Decimal
    bid_to_cover: Decimal | None       # demand at or below the clearing yield / size
    uniform_yield: Decimal | None      # = clearing_yield: yield paid on EVERY allocated unit
    pay_as_bid_yield: Decimal | None   # allocation-weighted average of the winning bids
    allocations: tuple[Allocation, ...]


def clear_order_book(book: OrderBook, size, *, max_yield=None, lot=1) -> ClearingResult:
    size, lot = to_decimal(size), to_decimal(lot)
    if size <= 0 or lot <= 0:
        raise ValueError("size and lot must be positive")
    if size % lot != 0:
        raise ValueError(f"size {size} is not a multiple of the lot {lot}")
    for o in book.orders:
        if o.quantity % lot != 0:
            raise ValueError(f"order quantity {o.quantity} is not a multiple of the lot {lot}")
    cap = None if max_yield is None else to_decimal(max_yield)

    indexed = [(i, o) for i, o in enumerate(book.orders) if cap is None or o.yield_ <= cap]
    indexed.sort(key=lambda t: (t[1].yield_, t[0]))
    eligible = sum((o.quantity for _, o in indexed), ZERO)

    alloc: dict[int, Fraction] = {}
    clearing: Decimal | None = None
    with localcontext() as ctx:
        ctx.prec = PREC
        if eligible < size:                           # undersubscribed: fill everything eligible
            for i, o in indexed:
                alloc[i] = Fraction(o.quantity)
        else:
            cum = ZERO
            levels = sorted({o.yield_ for _, o in indexed})
            for y in levels:
                at_level = [(i, o) for i, o in indexed if o.yield_ == y]
                level_q = sum((o.quantity for _, o in at_level), ZERO)
                if cum + level_q >= size:
                    clearing = y
                    remaining = size - cum
                    for i, o in at_level:
                        alloc[i] = Fraction(0)
                    # pro rata in whole lots, largest remainder, ties -> earlier order
                    lots_left = int(remaining / lot)
                    shares = {i: Fraction(o.quantity) * Fraction(remaining) / Fraction(level_q) / Fraction(lot)
                              for i, o in at_level}
                    base = {i: int(s) for i, s in shares.items()}      # floor (shares >= 0)
                    extra = lots_left - sum(base.values())
                    order = sorted(at_level, key=lambda t: (-(shares[t[0]] - base[t[0]]), t[0]))
                    for k, (i, _) in enumerate(order):
                        alloc[i] = Fraction(base[i] + (1 if k < extra else 0)) * Fraction(lot)
                    break
                for i, o in at_level:
                    alloc[i] = Fraction(o.quantity)
                cum += level_q

        allocations = tuple(
            Allocation(i, o.investor, o.yield_, o.quantity, Decimal(alloc[i].numerator) / Decimal(alloc[i].denominator))
            for i, o in sorted(indexed, key=lambda t: t[0]) if alloc.get(i, 0) != 0
        )
        total = sum((a.allocated for a in allocations), ZERO)
        filled = clearing is not None
        pab = (sum((a.allocated * a.bid_yield for a in allocations), ZERO) / total) if total > 0 else None
        cover = (sum((o.quantity for o in book.orders if o.yield_ <= clearing), ZERO) / size
                 if filled else None)
        return ClearingResult(filled, size, clearing, total, size - total if not filled else ZERO,
                              cover, clearing, pab, allocations)


# ---------------------------------------------------------------- fitting
@dataclass(frozen=True)
class DemandFit:
    model: ConstantElasticityDemand
    r_squared: Decimal
    points: int


def fit_constant_elasticity(book: OrderBook) -> DemandFit:
    """OLS of ln(cumulative demand) on ln(yield) over the book's distinct yield levels."""
    pts = [(y, q) for y, q in book.levels() if y > 0 and q > 0]
    if len(pts) < 3:
        raise ValueError("need at least 3 distinct positive bid yields to fit an elasticity")
    with localcontext() as ctx:
        ctx.prec = PREC
        xs = [y.ln() for y, _ in pts]
        ys = [q.ln() for _, q in pts]
        n = Decimal(len(pts))
        mx, my = sum(xs) / n, sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        syy = sum((y - my) ** 2 for y in ys)
        if sxx == 0:
            raise ValueError("degenerate book: all yields equal")
        eps = sxy / sxx
        if eps <= 0:
            raise ValueError("fitted elasticity is not positive: demand does not rise with yield")
        # model anchored at the geometric-mean yield: Q0 = exp(my), y0 = exp(mx)
        model = ConstantElasticityDemand(q0=my.exp(), y0=mx.exp(), eps=eps)
        r2 = (sxy * sxy) / (sxx * syy) if syy != 0 else ONE
        return DemandFit(model, r2, len(pts))
