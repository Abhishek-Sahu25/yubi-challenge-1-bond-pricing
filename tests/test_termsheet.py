import json
from datetime import date
from decimal import Decimal as D
from pathlib import Path

import pytest

from bondpricer.daycount import DayCount
from bondpricer.instruments import YieldConvention
from bondpricer.pricing import Pricer
from bondpricer.termsheet import TermSheetError, load_termsheet, parse_termsheet

SAMPLES = sorted(Path(__file__).resolve().parent.parent.joinpath("data/sample").glob("*.[jy]*"))

BASE = {"issue_date": "2025-01-01", "maturity_date": "2030-01-01", "coupon_rate_percent": 9.25,
        "coupon_frequency": "semi-annual", "day_count": "30/360"}


def with_(**kw):
    d = dict(BASE)
    d.update(kw)
    return d


def test_samples_exist():
    assert len(SAMPLES) >= 4


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.name)
def test_every_sample_loads_and_prices(path):
    ts = load_termsheet(path)
    p = Pricer(ts.bond, date(2026, 12, 7))
    r = p.price_from_yield("0.084")
    assert r.dirty > 0 and abs(p.yield_from_price(r.clean) - D("0.084")) < D("1e-14")
    assert load_termsheet(path) == ts                              # deterministic parse


def test_percent_units_are_exact_for_json_and_yaml(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps(BASE))
    (tmp_path / "a.yaml").write_text("\n".join(f"{k}: {v}" for k, v in BASE.items()))
    j, y = load_termsheet(tmp_path / "a.json"), load_termsheet(tmp_path / "a.yaml")
    assert j.bond.coupon_rate == y.bond.coupon_rate == D("0.0925")   # no binary-float noise
    assert j.bond == y.bond


def test_parsed_fields():
    b = parse_termsheet(with_(coupon_frequency=4, day_count="ACT/365", end_of_month=True,
                              yield_convention="xirr", face_value=1000)).bond
    assert b.frequency == 4 and b.day_count is DayCount.ACT_365F and b.end_of_month
    assert b.yield_convention is YieldConvention.ACT365_ANNUAL and b.face == 1000


ERRORS = [
    (with_(coupn_rate_percent=1), "coupn_rate_percent: unknown field"),
    ({k: v for k, v in BASE.items() if k != "day_count"}, "day_count: required"),
    (with_(issue_date="01/01/2025"), "issue_date: expected an ISO date"),
    (with_(issue_date="2025-13-01"), "issue_date: expected an ISO date"),
    (with_(coupon_rate_percent="abc"), "coupon_rate_percent: expected a number"),
    (with_(coupon_rate_percent=True), "coupon_rate_percent: expected a number"),
    (with_(coupon_rate_percent=-1), "coupon_rate must be within"),
    (with_(coupon_rate_percent=925), "coupon_rate must be within"),          # 925% => units mistake
    (with_(coupon_frequency=3), "coupon_frequency"),
    (with_(coupon_frequency="weekly"), "coupon_frequency"),
    (with_(day_count="BANANA"), "day_count: Unknown day-count"),
    (with_(business_day_convention="SIDEWAYS"), "business_day_convention"),
    (with_(calendar="mars"), "calendar: unknown calendar"),
    (with_(end_of_month="yes"), "end_of_month: expected true/false"),
    (with_(yield_convention="vibes"), "yield_convention"),
    (with_(maturity_date="2024-01-01"), "issue_date must be before maturity_date"),
    (with_(face_value=0), "face must be positive"),
    (with_(first_coupon_date="2025-02-01"), "first_coupon_date"),
    (with_(amortization="25"), "amortization: expected a list"),
    (with_(amortization=[{"date": "2026-01-01"}]), "amortization[0].percent_of_face: required"),
    (with_(amortization=[{"date": "2026-01-01", "percent_of_face": 10, "x": 1}]), "amortization[0].x: unknown"),
    (with_(amortization=[{"date": "2026-03-17", "percent_of_face": 10}]), "not coupon dates"),
    (with_(amortization=[{"date": "2026-01-01", "percent_of_face": 100}]), "amortization fraction"),
    (with_(call_schedule=[{"date": "2027-01-01", "price": -5}]), "call_schedule[0]"),
    (with_(call_schedule=[{"date": "2027-03-03", "price": 100}]), "not coupon dates"),
    (with_(call_schedule={"date": "2027-01-01"}), "call_schedule: expected a list"),
    (with_(calendar={"holidays": ["nope"]}), "calendar.holidays[0]"),
    (with_(calendar={"unknown_key": 1}), "calendar.unknown_key: unknown field"),
    (with_(name=""), "name: expected a non-empty string"),
    ([1, 2], "expected an object"),
]


@pytest.mark.parametrize("data,msg", ERRORS, ids=[m[:40] for _, m in ERRORS])
def test_invalid_term_sheets_are_rejected_with_a_path(data, msg):
    with pytest.raises(TermSheetError) as e:
        parse_termsheet(data)
    assert msg in str(e.value)


def test_duplicate_keys_rejected_in_yaml_and_json(tmp_path):
    (tmp_path / "d.yaml").write_text("issue_date: 2025-01-01\nissue_date: 2025-02-01\n")
    with pytest.raises(TermSheetError, match="duplicate key 'issue_date'"):
        load_termsheet(tmp_path / "d.yaml")
    (tmp_path / "d.json").write_text('{"issue_date": "2025-01-01", "issue_date": "2025-02-01"}')
    with pytest.raises(TermSheetError, match="duplicate key 'issue_date'"):
        load_termsheet(tmp_path / "d.json")


def test_file_level_errors(tmp_path):
    with pytest.raises(TermSheetError, match="cannot read"):
        load_termsheet(tmp_path / "missing.json")
    (tmp_path / "x.txt").write_text("{}")
    with pytest.raises(TermSheetError, match="unsupported extension"):
        load_termsheet(tmp_path / "x.txt")
    (tmp_path / "bad.json").write_text("{not json")
    with pytest.raises(TermSheetError, match="not valid JSON"):
        load_termsheet(tmp_path / "bad.json")
    (tmp_path / "bad.yaml").write_text("a: [unclosed")
    with pytest.raises(TermSheetError, match="not valid YAML"):
        load_termsheet(tmp_path / "bad.yaml")


def test_yaml_datetime_and_bad_yaml_types_rejected(tmp_path):
    (tmp_path / "t.yaml").write_text("\n".join(f"{k}: {v}" for k, v in BASE.items()).replace(
        "issue_date: 2025-01-01", "issue_date: 2025-01-01 10:30:00"))
    with pytest.raises(TermSheetError, match="issue_date: expected a date"):
        load_termsheet(tmp_path / "t.yaml")


def test_holidays_file_relative_to_term_sheet(tmp_path):
    (tmp_path / "hol.txt").write_text("# comment\n2030-01-01   # a Tuesday\n\n2029-12-31\n")
    d = with_(calendar={"holidays_file": "hol.txt"}, business_day_convention="FOLLOWING")
    (tmp_path / "ts.json").write_text(json.dumps(d))
    b = load_termsheet(tmp_path / "ts.json").bond
    assert not b.calendar.is_business_day(date(2030, 1, 1)) and not b.calendar.is_business_day(date(2029, 12, 31))
    from bondpricer.schedule import build_schedule
    assert build_schedule(b).periods[-1].pay_date == date(2030, 1, 2)       # rolled past both holidays
    (tmp_path / "bad.txt").write_text("2030-01-01\nnot-a-date\n")
    with pytest.raises(TermSheetError, match=r"entry 2"):
        parse_termsheet(with_(calendar={"holidays_file": str(tmp_path / "bad.txt")}))
    with pytest.raises(TermSheetError, match="cannot read"):
        parse_termsheet(with_(calendar={"holidays_file": str(tmp_path / "nope.txt")}))


def test_call_and_amortization_survive_parsing():
    b = parse_termsheet(with_(amortization=[{"date": "2027-01-01", "percent_of_face": 20}],
                              call_schedule=[{"date": "2028-01-01", "price": 101.5}],
                              put_schedule=[{"date": "2029-01-01", "price": 100}])).bond
    assert b.amortization[0].fraction == D("0.2") and b.calls[0].price == D("101.5") and b.puts[0].price == 100
