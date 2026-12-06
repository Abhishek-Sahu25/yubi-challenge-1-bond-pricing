"""Vectorised float64 fast path (NumPy), validated against the Decimal reference engine.

Compile once, reprice many times
--------------------------------
``Book.compile`` builds each bond's cash flows with the EXACT Decimal engine (so cash-flow dates, stubs,
amortization and accrual are defined by the oracle) and converts them to float64 arrays. Everything after that
is pure NumPy:

  dirty(y)  = sum_j a_j * exp(-tau_j * log1p(y/m))                 (both yield conventions: tau, m precompiled)
  curve     = sum_j a_j * exp(lnDF(pay_j) - lnDF(settle) - s*(pay_j - settle)/365)

Layout: rows are BUCKETED by cash-flow count (size classes 4, 8, 16, ... flows) instead of padded to the global
maximum, so one 30-year monthly bond (360 flows) does not make every row 360 wide. Padding inside a bucket has
amount 0 and tau 0, so it contributes exactly 0 to every sum. Evaluation is chunked by rows (max_elems) to keep
temporaries cache-sized. Results are returned in INPUT order.

Solvers (yield from price, z-spread from price) are safeguarded Newton: a bracket [lo, hi] with f(lo) > 0 >= f(hi)
is always maintained (price is strictly monotone in y and in the spread), a Newton step is taken when it lands
strictly inside the bracket and bisection otherwise, so convergence is guaranteed like Brent's method.

Accuracy: float64, so ~1e-13 absolute on a price per 100; bounds are MEASURED against the Decimal engine in
tests/test_fast.py and reported by `python -m bondpricer.bench`. Floating-rate bonds are not supported here
(use curve_pricing.price_on_curve).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Callable, Literal, Sequence

import numpy as np

from .curve import Curve
from .instruments import Bond, YieldConvention
from .pricing import Pricer

MAX_ELEMS = 1 << 16          # elements per temporary (512 KiB of float64, cache-sized; see bench): rows per chunk = MAX_ELEMS // k
_NOISE = 8.0 * np.finfo(np.float64).eps   # residual noise floor, as a fraction of the target price
_FLOOR_FRACTION = 0.99       # yields are searched down to -0.99 * m  (keeps 1 + y/m > 0 and exp() finite-ish)
_EVAL = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class _Block:
    idx: np.ndarray        # (n,)  positions in the caller's input order
    amount: np.ndarray     # (n,k) cash flow per 100 outstanding (0 in padding)
    tau: np.ndarray        # (n,k) compounding periods from settlement (0 in padding)
    pay_ord: np.ndarray    # (n,k) payment date ordinal (= settle ordinal in padding)
    m: np.ndarray          # (n,)  compounding periods per year
    accrued: np.ndarray    # (n,)
    settle_ord: np.ndarray  # (n,)
    nflows: np.ndarray     # (n,)  true number of cash flows

    @property
    def k(self) -> int:
        return self.amount.shape[1]

    def rows(self, lo: int, hi: int) -> "_Block":
        s = slice(lo, hi)
        return _Block(self.idx[s], self.amount[s], self.tau[s], self.pay_ord[s], self.m[s], self.accrued[s],
                      self.settle_ord[s], self.nflows[s])


def _size_class(n: int) -> int:
    return max(4, 1 << (n - 1).bit_length())


# ----------------------------------------------------------------------------------------------- kernels
def _yield_sums(blk: _Block, y: np.ndarray, order: int):
    """P, then S1 = sum a*tau*E, then S2 = sum a*tau*(tau+1)*E (E = exp(-tau*log1p(y/m)))."""
    with np.errstate(over="ignore", invalid="ignore"):
        E = np.exp(-blk.tau * np.log1p(y / blk.m)[:, None])
        P = np.einsum("ij,ij->i", blk.amount, E)
        if order == 0:
            return (P,)
        S1 = np.einsum("ij,ij,ij->i", blk.amount, blk.tau, E)
        if order == 1:
            return P, S1
        S2 = S1 + np.einsum("ij,ij,ij,ij->i", blk.amount, blk.tau, blk.tau, E)
        return P, S1, S2


def _check_yield(blk: _Block, y: np.ndarray) -> None:
    bad = ~(1.0 + y / blk.m > 0.0) | ~np.isfinite(y)
    if bad.any():
        raise ValueError(f"yield must be finite with 1 + y/m > 0 (first offending input row: {int(blk.idx[bad][0])})")


def _safe_newton(f: _EVAL, x0: np.ndarray, lo: np.ndarray, hi: np.ndarray, *, xtol: float, ftol=0.0,
                 maxit: int = 200):
    """Root of a strictly DECREASING f on [lo, hi]; requires f(lo) > 0 >= f(hi). Returns (x, converged).

    A row is converged when the step is below xtol, the bracket has collapsed, or |f| <= ftol. The ftol test is the
    float64 NOISE FLOOR: a price near 100 is only resolved to ~1.4e-14, so for a short-dated bond (slope ~ -3) the
    iterate can flip between two adjacent floats forever and never satisfy the step test.

    A Newton step is accepted when it lies in the CLOSED bracket (a converged step lands on a bound, because x was
    just assigned to one); otherwise bisect. Converged rows are frozen so they cannot be perturbed afterwards.
    """
    x = np.clip(x0, lo, hi)
    done = np.zeros(x.shape, dtype=bool)
    for _ in range(maxit):
        v, d = f(x)
        pos = v > 0.0
        lo = np.where(pos, x, lo)
        hi = np.where(pos, hi, x)
        with np.errstate(divide="ignore", invalid="ignore"):
            xn = x - v / d
        bad = ~np.isfinite(xn) | (xn < lo) | (xn > hi)
        xn = np.where(bad, 0.5 * (lo + hi), xn)
        newly = ((np.abs(xn - x) <= xtol * (1.0 + np.abs(xn))) | (v == 0.0) | (np.abs(v) <= ftol)
                 | (hi - lo <= xtol * (1.0 + np.abs(xn))))
        x = np.where(done, x, xn)
        done |= newly
        if done.all():
            break
    return x, done


def _bracket(f: _EVAL, lo: np.ndarray, hi: np.ndarray, lo_limit, hi_limit):
    """Expand [lo, hi] until f(lo) > 0 >= f(hi). Returns (lo, hi, ok)."""
    for _ in range(80):
        v = f(lo)[0]
        need = ~(v > 0.0) & (lo > lo_limit)
        if not need.any():
            break
        lo = np.where(need, np.maximum(lo_limit, 2.0 * lo - 0.05), lo)
    ok = f(lo)[0] > 0.0
    for _ in range(80):
        v = f(hi)[0]
        need = (v > 0.0) & (hi < hi_limit)
        if not need.any():
            break
        hi = np.where(need, np.minimum(hi_limit, 2.0 * hi + 0.05), hi)
    ok &= ~(f(hi)[0] > 0.0)
    return lo, hi, ok


# ----------------------------------------------------------------------------------------------- Book
class Book:
    """A compiled set of (bond, settlement) pairs, repriced in bulk. Build with ``Book.compile``."""

    def __init__(self, blocks: list[_Block], n: int):
        self._blocks, self.n = blocks, n

    # ---- construction -------------------------------------------------------------------------
    @classmethod
    def compile(cls, items: Sequence[tuple[Bond, date]], convention: YieldConvention | None = None) -> "Book":
        rows: dict[int, list] = {}
        for i, (bond, settle) in enumerate(items):
            p = Pricer(bond, settle, convention=convention)          # raises for floaters / bad settlement
            cf = p.cashflows
            rows.setdefault(_size_class(len(cf)), []).append((
                i, [float(c.amount) for c in cf], [float(c.tau) for c in cf], [c.pay_date.toordinal() for c in cf],
                float(p.m), float(p.accrued), settle.toordinal()))
        blocks = []
        for k in sorted(rows):
            grp = rows[k]
            n = len(grp)
            amount, tau = np.zeros((n, k)), np.zeros((n, k))
            pay = np.empty((n, k), dtype=np.int64)
            for r, (_, a, t, po, _m, _acc, so) in enumerate(grp):
                L = len(a)
                amount[r, :L], tau[r, :L], pay[r, :L], pay[r, L:] = a, t, po, so
            blocks.append(_Block(
                idx=np.array([g[0] for g in grp], dtype=np.int64), amount=amount, tau=tau, pay_ord=pay,
                m=np.array([g[4] for g in grp]), accrued=np.array([g[5] for g in grp]),
                settle_ord=np.array([g[6] for g in grp], dtype=np.int64),
                nflows=np.array([len(g[1]) for g in grp], dtype=np.int64)))
        return cls(blocks, len(items))

    def tiled(self, copies: int) -> "Book":
        """`copies` repetitions of this book (rows independent => cost is data-independent; for benchmarking)."""
        blocks = []
        for b in self._blocks:
            idx = np.concatenate([b.idx + c * self.n for c in range(copies)])
            blocks.append(_Block(idx, np.tile(b.amount, (copies, 1)), np.tile(b.tau, (copies, 1)),
                                 np.tile(b.pay_ord, (copies, 1)), np.tile(b.m, copies), np.tile(b.accrued, copies),
                                 np.tile(b.settle_ord, copies), np.tile(b.nflows, copies)))
        return Book(blocks, self.n * copies)

    # ---- introspection ------------------------------------------------------------------------
    @property
    def size_classes(self) -> dict[int, int]:
        return {b.k: len(b.idx) for b in self._blocks}

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for b in self._blocks for a in (b.amount, b.tau, b.pay_ord, b.m, b.accrued, b.settle_ord))

    # ---- helpers ------------------------------------------------------------------------------
    def _chunks(self, max_elems: int):
        for b in self._blocks:
            step = max(1, max_elems // b.k)
            for lo in range(0, len(b.idx), step):
                yield b.rows(lo, min(lo + step, len(b.idx)))

    def _vec(self, x, name: str) -> np.ndarray:
        a = np.asarray(x, dtype=np.float64)
        if a.ndim == 0:
            a = np.full(self.n, float(a))
        if a.shape != (self.n,):
            raise ValueError(f"{name} must be a scalar or an array of length {self.n}, got shape {a.shape}")
        return a

    # ---- pricing from a yield -----------------------------------------------------------------
    def dirty(self, y, *, max_elems: int = MAX_ELEMS) -> np.ndarray:
        yv = self._vec(y, "y")
        out = np.empty(self.n)
        for c in self._chunks(max_elems):
            yc = yv[c.idx]
            _check_yield(c, yc)
            out[c.idx] = _yield_sums(c, yc, 0)[0]
        return out

    def price(self, y, *, max_elems: int = MAX_ELEMS) -> tuple[np.ndarray, np.ndarray]:
        """(clean, dirty) per 100 outstanding."""
        d = self.dirty(y, max_elems=max_elems)
        return d - self._accrued(), d

    def _accrued(self) -> np.ndarray:
        out = np.empty(self.n)
        for b in self._blocks:
            out[b.idx] = b.accrued
        return out

    def risk(self, y, *, max_elems: int = MAX_ELEMS) -> dict[str, np.ndarray]:
        yv = self._vec(y, "y")
        keys = ("macaulay", "modified", "convexity", "dv01")
        out = {k: np.empty(self.n) for k in keys}
        for c in self._chunks(max_elems):
            yc = yv[c.idx]
            _check_yield(c, yc)
            P, S1, S2 = _yield_sums(c, yc, 2)
            base = 1.0 + yc / c.m
            mac = S1 / (c.m * P)
            mod = mac / base
            out["macaulay"][c.idx], out["modified"][c.idx] = mac, mod
            out["convexity"][c.idx] = S2 / (c.m * c.m * base * base * P)
            out["dv01"][c.idx] = mod * P / 10000.0
        return out

    # ---- yield from price ---------------------------------------------------------------------
    def yield_from_price(self, price, kind: Literal["clean", "dirty"] = "clean", *, xtol: float = 1e-14,
                         max_elems: int = MAX_ELEMS) -> np.ndarray:
        pv = self._vec(price, "price")
        if not (np.isfinite(pv).all() and (pv > 0).all()):
            raise ValueError("prices must be finite and positive")
        out = np.empty(self.n)
        for c in self._chunks(max_elems):
            target = pv[c.idx] + (c.accrued if kind == "clean" else 0.0)

            def f(y, c=c, target=target):
                P, S1 = _yield_sums(c, y, 1)
                return P - target, -S1 / (c.m * (1.0 + y / c.m))

            n = len(c.idx)
            floor = -_FLOOR_FRACTION * c.m
            lo, hi, ok = _bracket(f, np.maximum(floor, -0.05), np.full(n, 1.0), floor, 1.0e4)
            # initial guess: approximate-YTM formula  (coupon + (100-P)/T) / ((100+P)/2)
            T = np.maximum(c.tau.max(axis=1) / c.m, 1.0 / 365.0)
            cpn = np.maximum(c.amount.sum(axis=1) - 100.0, 0.0)
            y0 = (cpn / T + (100.0 - target) / T) / ((100.0 + target) / 2.0)
            y, conv = _safe_newton(f, np.where(np.isfinite(y0), y0, 0.05), lo, hi, xtol=xtol,
                                   ftol=_NOISE * target)
            bad = ~(ok & conv)
            if bad.any():
                raise ValueError(f"no yield reproduces the price (first offending input row: {int(c.idx[bad][0])})")
            out[c.idx] = y
        return out

    # ---- curve pricing (fixed-rate cash flows) ------------------------------------------------
    def _curve_terms(self, c: _Block, curve: Curve):
        val = curve.valuation_date.toordinal()
        if (c.settle_ord < val).any():
            raise ValueError("settlement must not be before the curve valuation date")
        real = np.arange(c.k)[None, :] < c.nflows[:, None]
        if (real & (c.pay_ord <= c.settle_ord[:, None])).any():
            raise ValueError("a payment date falls on/before settlement (adjusted payment earlier than the accrual "
                             "end): ownership of that coupon is ambiguous, so it cannot be priced on a curve")
        L = _ln_df((c.pay_ord - val) / 365.0, curve) - _ln_df((c.settle_ord - val) / 365.0, curve)[:, None]
        D = (c.pay_ord - c.settle_ord[:, None]) / 365.0
        return L, D

    def price_on_curve(self, curve: Curve, spread=0.0, *, max_elems: int = MAX_ELEMS):
        """(clean, dirty): discount at DF(pay)/DF(settle)*exp(-s*(pay-settle)/365), s = continuous z-spread."""
        sv = self._vec(spread, "spread")
        out = np.empty(self.n)
        for c in self._chunks(max_elems):
            L, D = self._curve_terms(c, curve)
            out[c.idx] = np.einsum("ij,ij->i", c.amount, np.exp(L - sv[c.idx][:, None] * D))
        return out - self._accrued(), out

    def spread_from_price(self, curve: Curve, price, kind: Literal["clean", "dirty"] = "clean", *,
                          xtol: float = 1e-14, max_elems: int = MAX_ELEMS) -> np.ndarray:
        pv = self._vec(price, "price")
        if not (np.isfinite(pv).all() and (pv > 0).all()):
            raise ValueError("prices must be finite and positive")
        out = np.empty(self.n)
        for c in self._chunks(max_elems):
            L, D = self._curve_terms(c, curve)
            target = pv[c.idx] + (c.accrued if kind == "clean" else 0.0)

            def f(s, c=c, L=L, D=D, target=target):
                E = np.exp(L - s[:, None] * D)
                return np.einsum("ij,ij->i", c.amount, E) - target, -np.einsum("ij,ij,ij->i", c.amount, D, E)

            n = len(c.idx)
            lo, hi, ok = _bracket(f, np.full(n, -0.05), np.full(n, 0.05), -50.0, 50.0)
            s, conv = _safe_newton(f, np.zeros(n), lo, hi, xtol=xtol, ftol=_NOISE * target)
            bad = ~(ok & conv)
            if bad.any():
                raise ValueError(f"no spread reproduces the price (first offending input row: {int(c.idx[bad][0])})")
            out[c.idx] = s
        return out


def _ln_df(t: np.ndarray, curve: Curve) -> np.ndarray:
    """Vectorised Curve.ln_df: log-linear inside, flat zero before the first pillar, last forward after."""
    ts = np.array([float(x) for x in curve._times])
    ls = np.array([float(x) for x in curve._lndf])
    out = np.interp(t, ts, ls)
    out = np.where(t <= ts[0], ls[0] * t / ts[0], out)
    slope = (ls[-1] - ls[-2]) / (ts[-1] - ts[-2]) if len(ts) > 1 else ls[0] / ts[0]
    return np.where(t >= ts[-1], ls[-1] + slope * (t - ts[-1]), out)
