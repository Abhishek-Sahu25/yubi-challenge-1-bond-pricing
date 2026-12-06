"""Deterministic synthetic bond universes (for benchmarks and parity tests). Same seed => same universe."""
from __future__ import annotations

import random
from datetime import date, timedelta
from decimal import Decimal

from .daycount import DayCount
from .instruments import Amortization, Bond
from .schedule import build_schedule

_DAY_COUNTS = list(DayCount)
_FREQS = [1, 2, 2, 2, 4, 12]


def random_universe(n: int, seed: int = 7, amortizing_share: float = 0.1, live_on: date | None = None):
    """n tuples (bond, settlement, yield) spanning all day counts, frequencies, stubs and amortization.

    With ``live_on`` every settlement is on/after that date (needed for curve pricing, whose valuation date
    bounds settlement): issue up to 5y before settlement, maturity 60 days to 20y after it.
    """
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        if live_on is None:
            issue = date(2015, 1, 1) + timedelta(days=rng.randrange(0, 365 * 11))
            tenor = rng.randrange(400, 365 * 20)
            settle = issue + timedelta(days=rng.randrange(0, tenor - 1))
        else:
            settle = live_on + timedelta(days=rng.randrange(0, 365 * 2))
            issue = settle - timedelta(days=rng.randrange(0, 365 * 5))
            tenor = (settle - issue).days + rng.randrange(60, 365 * 20)
        kw = dict(issue_date=issue, maturity_date=issue + timedelta(days=tenor),
                  coupon_rate=Decimal(rng.randrange(0, 1301)) / 10000, frequency=rng.choice(_FREQS),
                  day_count=rng.choice(_DAY_COUNTS), end_of_month=rng.random() < 0.2)
        bond = Bond(**kw)
        if rng.random() < amortizing_share:
            ends = [p.end for p in build_schedule(bond).periods[:-1]]
            if len(ends) >= 2:
                picks = sorted(rng.sample(ends, k=min(len(ends), rng.randint(1, 3))))
                bond = Bond(**kw, amortization=tuple(Amortization(d, Decimal(rng.randint(5, 25)) / 100) for d in picks))
        out.append((bond, settle, Decimal(rng.randrange(200, 1500)) / 10000))
    return out
