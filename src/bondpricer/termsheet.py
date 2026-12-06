"""Strict term-sheet loader (JSON / YAML) -> Bond.

Design rules: unknown keys, duplicate keys, wrong types and ambiguous units are
ERRORS with the offending path in the message. Nothing is silently defaulted
except optional fields documented below.

Fields
------
required: issue_date, maturity_date, coupon_rate_percent (unless floating), coupon_frequency, day_count
optional: name, isin, face_value (100), business_day_convention (MODIFIED_FOLLOWING),
          calendar (weekends_only), end_of_month (false), first_coupon_date,
          yield_convention (PERIODIC), amortization [{date, percent_of_face}],
          call_schedule / put_schedule [{date, price}],
          floating {spread_percent, floor_percent, cap_percent, index}  (replaces coupon_rate_percent)
Rates are percent (9.25 means 9.25%) and the field name says so on purpose.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import yaml

from .calendars import BusinessDayConvention, Calendar, india_fixed, weekends_only
from .daycount import DayCount
from .instruments import (VALID_FREQUENCIES, Amortization, Bond, ExerciseOption, FloatingSpec,
                          YieldConvention, to_decimal)


class TermSheetError(ValueError):
    """Raised for any invalid term sheet; message always names the offending path."""


@dataclass(frozen=True)
class TermSheet:
    bond: Bond
    name: str | None = None
    isin: str | None = None


_FREQ = {"annual": 1, "semi-annual": 2, "semiannual": 2, "quarterly": 4, "monthly": 12}
_CALENDARS = {"weekends_only": weekends_only, "india_fixed": india_fixed}


# ---------------------------------------------------------------- strict parsing helpers
class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys (PyYAML silently keeps the last)."""


def _no_dupes(loader: _StrictLoader, node: yaml.MappingNode, deep: bool = False):
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise TermSheetError(f"duplicate key {key!r} (line {key_node.start_mark.line + 1})")
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_dupes)


def _json_pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise TermSheetError(f"duplicate key {k!r}")
        out[k] = v
    return out


def _keys(d: Any, path: str, required: set[str], optional: set[str]) -> dict:
    if not isinstance(d, dict):
        raise TermSheetError(f"{path or 'term sheet'}: expected an object/mapping")
    missing = sorted(required - d.keys())
    if missing:
        raise TermSheetError(f"{path + '.' if path else ''}{missing[0]}: required field is missing")
    unknown = sorted(set(d) - required - optional)
    if unknown:
        raise TermSheetError(f"{path + '.' if path else ''}{unknown[0]}: unknown field "
                             f"(allowed: {', '.join(sorted(required | optional))})")
    return d


def _date(v: Any, path: str) -> date:
    if isinstance(v, datetime):
        raise TermSheetError(f"{path}: expected a date (YYYY-MM-DD), got a datetime")
    if isinstance(v, date):
        return v
    if isinstance(v, str):
        try:
            return date.fromisoformat(v)
        except ValueError:
            pass
    raise TermSheetError(f"{path}: expected an ISO date YYYY-MM-DD, got {v!r}")


def _num(v: Any, path: str) -> Decimal:
    if isinstance(v, bool) or not isinstance(v, (int, float, str, Decimal)):
        raise TermSheetError(f"{path}: expected a number, got {v!r}")
    try:
        d = to_decimal(v)
    except (InvalidOperation, ValueError):
        raise TermSheetError(f"{path}: expected a number, got {v!r}") from None
    if not d.is_finite():
        raise TermSheetError(f"{path}: number must be finite")
    return d


def _bool(v: Any, path: str) -> bool:
    if not isinstance(v, bool):
        raise TermSheetError(f"{path}: expected true/false, got {v!r}")
    return v


def _str(v: Any, path: str) -> str:
    if not isinstance(v, str) or not v.strip():
        raise TermSheetError(f"{path}: expected a non-empty string, got {v!r}")
    return v


def _wrap(path: str, fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except TermSheetError:
        raise
    except (ValueError, TypeError) as e:
        raise TermSheetError(f"{path}: {e}") from None


def _calendar(v: Any, path: str, base_dir: Path | None) -> Calendar:
    if isinstance(v, str):
        try:
            return _CALENDARS[v.strip().lower()]()
        except KeyError:
            raise TermSheetError(f"{path}: unknown calendar {v!r} (known: {', '.join(_CALENDARS)}; "
                                 "or an object with holidays / holidays_file)") from None
    d = _keys(v, path, set(), {"name", "base", "holidays", "holidays_file"})
    base = _calendar(d.get("base", "weekends_only"), f"{path}.base", base_dir)
    holidays = {_date(h, f"{path}.holidays[{i}]") for i, h in enumerate(d.get("holidays", []))}
    if "holidays_file" in d:
        f = Path(_str(d["holidays_file"], f"{path}.holidays_file"))
        f = f if f.is_absolute() or base_dir is None else base_dir / f
        try:
            lines = [ln.split("#")[0].strip() for ln in f.read_text().splitlines()]
        except OSError as e:
            raise TermSheetError(f"{path}.holidays_file: cannot read {f}: {e.strerror}") from None
        for n, ln in enumerate(l for l in lines if l):
            holidays.add(_date(ln, f"{path}.holidays_file:{f.name} entry {n + 1}"))
    return Calendar(name=str(d.get("name", base.name + "+CUSTOM")),
                    holidays=frozenset(holidays) | base.holidays,
                    fixed_holidays=base.fixed_holidays, weekend=base.weekend)


# ---------------------------------------------------------------- public API
def parse_termsheet(data: dict, base_dir: Path | None = None) -> TermSheet:
    req = {"issue_date", "maturity_date", "coupon_frequency", "day_count"}
    if not (isinstance(data, dict) and "floating" in data):
        req.add("coupon_rate_percent")
    opt = {"coupon_rate_percent", "floating", "name", "isin", "face_value", "business_day_convention", "calendar", "end_of_month",
           "first_coupon_date", "yield_convention", "amortization", "call_schedule", "put_schedule"}
    d = _keys(data, "", req, opt)
    if "floating" in d and "coupon_rate_percent" in d:
        raise TermSheetError("coupon_rate_percent: not allowed together with 'floating' "
                             "(a floating-rate bond has no fixed coupon)")

    freq_raw = d["coupon_frequency"]
    if isinstance(freq_raw, str) and freq_raw.strip().lower() in _FREQ:
        freq = _FREQ[freq_raw.strip().lower()]
    elif isinstance(freq_raw, int) and not isinstance(freq_raw, bool):
        freq = freq_raw
    else:
        raise TermSheetError(f"coupon_frequency: expected one of 1, 2, 4, 12 or "
                             f"{', '.join(_FREQ)}; got {freq_raw!r}")
    if freq not in VALID_FREQUENCIES:
        raise TermSheetError(f"coupon_frequency: must be one of {VALID_FREQUENCIES}, got {freq}")

    def option_list(key: str) -> tuple[ExerciseOption, ...]:
        items = d.get(key, [])
        if not isinstance(items, list):
            raise TermSheetError(f"{key}: expected a list")
        out = []
        for i, it in enumerate(items):
            e = _keys(it, f"{key}[{i}]", {"date", "price"}, set())
            out.append(_wrap(f"{key}[{i}]", ExerciseOption, _date(e["date"], f"{key}[{i}].date"),
                             _num(e["price"], f"{key}[{i}].price")))
        return tuple(out)

    amort_raw = d.get("amortization", [])
    if not isinstance(amort_raw, list):
        raise TermSheetError("amortization: expected a list")
    amort = []
    for i, it in enumerate(amort_raw):
        e = _keys(it, f"amortization[{i}]", {"date", "percent_of_face"}, set())
        pct = _num(e["percent_of_face"], f"amortization[{i}].percent_of_face")
        amort.append(_wrap(f"amortization[{i}]", Amortization,
                           _date(e["date"], f"amortization[{i}].date"), pct / 100))

    kwargs: dict[str, Any] = dict(
        issue_date=_date(d["issue_date"], "issue_date"),
        maturity_date=_date(d["maturity_date"], "maturity_date"),
        coupon_rate=(_num(d["coupon_rate_percent"], "coupon_rate_percent") / 100
                     if "coupon_rate_percent" in d else Decimal(0)),
        frequency=freq,
        day_count=_wrap("day_count", DayCount.parse, _str(d["day_count"], "day_count")),
        amortization=tuple(amort), calls=option_list("call_schedule"), puts=option_list("put_schedule"),
    )
    if "face_value" in d:
        kwargs["face"] = _num(d["face_value"], "face_value")
    if "business_day_convention" in d:
        kwargs["business_day_convention"] = _wrap("business_day_convention", BusinessDayConvention.parse,
                                                  _str(d["business_day_convention"], "business_day_convention"))
    if "calendar" in d:
        kwargs["calendar"] = _calendar(d["calendar"], "calendar", base_dir)
    if "end_of_month" in d:
        kwargs["end_of_month"] = _bool(d["end_of_month"], "end_of_month")
    if "first_coupon_date" in d:
        kwargs["first_coupon_date"] = _date(d["first_coupon_date"], "first_coupon_date")
    if "yield_convention" in d:
        kwargs["yield_convention"] = _wrap("yield_convention", YieldConvention.parse,
                                           _str(d["yield_convention"], "yield_convention"))
    if "floating" in d:
        f = _keys(d["floating"], "floating", {"spread_percent"}, {"floor_percent", "cap_percent", "index"})
        kwargs["floating"] = _wrap("floating", FloatingSpec,
                                   _num(f["spread_percent"], "floating.spread_percent") / 100,
                                   _num(f["floor_percent"], "floating.floor_percent") / 100
                                   if "floor_percent" in f else None,
                                   _num(f["cap_percent"], "floating.cap_percent") / 100
                                   if "cap_percent" in f else None,
                                   _str(f["index"], "floating.index") if "index" in f else None)
    bond = _wrap("bond", Bond, **kwargs)
    # structural validation against the generated schedule (coupon dates, stubs)
    from .schedule import build_schedule
    _wrap("schedule", build_schedule, bond)
    return TermSheet(bond=bond,
                     name=_str(d["name"], "name") if "name" in d else None,
                     isin=_str(d["isin"], "isin") if "isin" in d else None)


def read_mapping(path: Path) -> dict:
    """Read a .json/.yaml/.yml file strictly (no duplicate keys, exact decimals)."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise TermSheetError(f"cannot read {path}: {e.strerror}") from None
    try:
        if path.suffix.lower() == ".json":
            return json.loads(text, parse_float=Decimal, object_pairs_hook=_json_pairs)
        if path.suffix.lower() in (".yaml", ".yml"):
            return yaml.load(text, Loader=_StrictLoader)
        raise TermSheetError(f"{path.name}: unsupported extension (use .json, .yaml or .yml)")
    except (json.JSONDecodeError, yaml.YAMLError) as e:
        raise TermSheetError(f"{path.name}: not valid {path.suffix[1:].upper()}: {e}") from None


def load_termsheet(source: str | Path | dict) -> TermSheet:
    if isinstance(source, dict):
        return parse_termsheet(source)
    path = Path(source)
    return parse_termsheet(read_mapping(path), base_dir=path.parent)
