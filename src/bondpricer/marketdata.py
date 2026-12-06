"""Strict loaders for market data: yield curve (+ index fixings) and investor order books.

curve file:   valuation_date, compounding (annual|continuous, default annual),
              pillars [{date, rate_percent}], fixings [{date, rate_percent}] (optional), name (optional)
order book:   orders [{yield_percent, quantity, investor?}], lot (optional, default 1), name (optional)
Rates are PERCENT. Unknown / duplicate keys and bad types are errors naming the path.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

from .curve import Curve
from .demand import Order, OrderBook
from .termsheet import TermSheetError, _date, _keys, _num, _str, _wrap, read_mapping


@dataclass(frozen=True)
class MarketData:
    curve: Curve
    fixings: dict[date, Decimal]
    name: str | None = None


def parse_marketdata(data: dict) -> MarketData:
    d = _keys(data, "market data", {"valuation_date", "pillars"}, {"compounding", "fixings", "name"})
    pillars_raw = d["pillars"]
    if not isinstance(pillars_raw, list) or not pillars_raw:
        raise TermSheetError("pillars: expected a non-empty list")
    pillars = []
    for i, it in enumerate(pillars_raw):
        e = _keys(it, f"pillars[{i}]", {"date", "rate_percent"}, set())
        pillars.append((_date(e["date"], f"pillars[{i}].date"),
                        _num(e["rate_percent"], f"pillars[{i}].rate_percent") / 100))
    comp = _str(d["compounding"], "compounding").lower() if "compounding" in d else "annual"
    curve = _wrap("curve", Curve, _date(d["valuation_date"], "valuation_date"), tuple(pillars), comp)

    fixings: dict[date, Decimal] = {}
    fx = d.get("fixings", [])
    if not isinstance(fx, list):
        raise TermSheetError("fixings: expected a list")
    for i, it in enumerate(fx):
        e = _keys(it, f"fixings[{i}]", {"date", "rate_percent"}, set())
        dt = _date(e["date"], f"fixings[{i}].date")
        if dt in fixings:
            raise TermSheetError(f"fixings[{i}].date: duplicate fixing for {dt}")
        fixings[dt] = _num(e["rate_percent"], f"fixings[{i}].rate_percent") / 100
    return MarketData(curve, fixings, _str(d["name"], "name") if "name" in d else None)


def load_marketdata(path: str | Path) -> MarketData:
    return parse_marketdata(read_mapping(Path(path)))


def parse_orderbook(data: dict) -> tuple[OrderBook, Decimal]:
    d = _keys(data, "order book", {"orders"}, {"lot", "name"})
    raw = d["orders"]
    if not isinstance(raw, list) or not raw:
        raise TermSheetError("orders: expected a non-empty list")
    orders = []
    for i, it in enumerate(raw):
        e = _keys(it, f"orders[{i}]", {"yield_percent", "quantity"}, {"investor"})
        orders.append(_wrap(f"orders[{i}]", Order,
                            _num(e["yield_percent"], f"orders[{i}].yield_percent") / 100,
                            _num(e["quantity"], f"orders[{i}].quantity"),
                            _str(e["investor"], f"orders[{i}].investor") if "investor" in e else None))
    lot = _num(d["lot"], "lot") if "lot" in d else Decimal(1)
    if lot <= 0:
        raise TermSheetError("lot: must be positive")
    return OrderBook(tuple(orders)), lot


def load_orderbook(path: str | Path) -> tuple[OrderBook, Decimal]:
    return parse_orderbook(read_mapping(Path(path)))
