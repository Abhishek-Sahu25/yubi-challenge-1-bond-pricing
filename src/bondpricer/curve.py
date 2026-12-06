"""Zero-rate yield curve (exact Decimal, 50-digit working precision).

Input pillars are zero rates (annual- or continuously-compounded, ACT/365 from the
valuation date). Internally we store ln DF at each pillar and interpolate
LOG-LINEARLY in time, i.e. forward rates are piecewise constant (no arbitrage while
DF > 0). Outside the pillars:
  * before the first pillar: flat zero rate (ln DF proportional to t),
  * after the last pillar: the last segment's forward is extended (or flat zero if
    there is a single pillar).
Forward rates are SIMPLE rates, ACT/365, between two dates.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, localcontext

from .instruments import to_decimal

PREC = 50
D365 = Decimal(365)


@dataclass(frozen=True)
class Curve:
    valuation_date: date
    pillars: tuple[tuple[date, Decimal], ...]     # (date, zero rate as a fraction)
    compounding: str = "annual"                   # "annual" | "continuous"
    _times: tuple = field(init=False, repr=False, compare=False, default=())
    _lndf: tuple = field(init=False, repr=False, compare=False, default=())

    def __post_init__(self) -> None:
        if self.compounding not in ("annual", "continuous"):
            raise ValueError("compounding must be 'annual' or 'continuous'")
        pillars = tuple(sorted(((d, to_decimal(r)) for d, r in self.pillars), key=lambda x: x[0]))
        if not pillars:
            raise ValueError("a curve needs at least one pillar")
        dates = [d for d, _ in pillars]
        if len(set(dates)) != len(dates):
            raise ValueError("duplicate pillar dates")
        if dates[0] <= self.valuation_date:
            raise ValueError("pillar dates must be after the valuation date")
        if self.compounding == "annual" and any(r <= -1 for _, r in pillars):
            raise ValueError("annually-compounded zero rates must be > -100%")
        with localcontext() as ctx:
            ctx.prec = PREC
            ts = tuple(Decimal((d - self.valuation_date).days) / D365 for d in dates)
            if self.compounding == "annual":
                lndf = tuple(-t * (Decimal(1) + r).ln() for t, (_, r) in zip(ts, pillars))
            else:
                lndf = tuple(-t * r for t, (_, r) in zip(ts, pillars))
        object.__setattr__(self, "pillars", pillars)
        object.__setattr__(self, "_times", ts)
        object.__setattr__(self, "_lndf", lndf)

    # ------------------------------------------------------------------
    def _t(self, d: date) -> Decimal:
        days = (d - self.valuation_date).days
        if days < 0:
            raise ValueError(f"{d} is before the curve valuation date {self.valuation_date}")
        return Decimal(days) / D365

    def ln_df(self, d: date) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = PREC
            t = self._t(d)
            ts, ls = self._times, self._lndf
            if t == 0:
                return Decimal(0)
            if t <= ts[0]:
                return ls[0] * t / ts[0]
            if t >= ts[-1]:
                slope = (ls[-1] - ls[-2]) / (ts[-1] - ts[-2]) if len(ts) > 1 else ls[0] / ts[0]
                return ls[-1] + slope * (t - ts[-1])
            i = bisect_right(ts, t)
            w = (t - ts[i - 1]) / (ts[i] - ts[i - 1])
            return ls[i - 1] + w * (ls[i] - ls[i - 1])

    def df(self, d: date) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = PREC
            return self.ln_df(d).exp()

    def zero_rate(self, d: date) -> Decimal:
        """Annually-compounded zero rate to date d."""
        with localcontext() as ctx:
            ctx.prec = PREC
            t = self._t(d)
            if t == 0:
                raise ValueError("zero rate is undefined at the valuation date")
            return (-self.ln_df(d) / t).exp() - Decimal(1)

    def forward_rate(self, d1: date, d2: date) -> Decimal:
        """Simple forward rate over [d1, d2], ACT/365."""
        if d2 <= d1:
            raise ValueError("forward period must have positive length")
        with localcontext() as ctx:
            ctx.prec = PREC
            tau = Decimal((d2 - d1).days) / D365
            return ((self.ln_df(d1) - self.ln_df(d2)).exp() - Decimal(1)) / tau

    def shifted(self, bp) -> "Curve":
        """Parallel shift of every pillar's zero rate by `bp` basis points."""
        h = to_decimal(bp) / Decimal(10000)
        return Curve(self.valuation_date, tuple((d, r + h) for d, r in self.pillars), self.compounding)
