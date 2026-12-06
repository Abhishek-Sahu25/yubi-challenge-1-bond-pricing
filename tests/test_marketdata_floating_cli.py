import json
from datetime import date
from decimal import Decimal as D
from pathlib import Path

import pytest

from bondpricer.cli import main
from bondpricer.marketdata import load_marketdata, load_orderbook, parse_marketdata, parse_orderbook
from bondpricer.termsheet import TermSheetError, load_termsheet, parse_termsheet
from helpers import p50

S = Path(__file__).resolve().parent.parent / "data" / "sample"
CURVE_F = str(S / "market" / "curve_illustrative.yaml")
BOOK_F = str(S / "market" / "orderbook_illustrative.yaml")
FRN = str(S / "floating" / "frn_quarterly.yaml")
NCD = str(S / "ncd_bullet_xirr.yaml")

CURVE = {"valuation_date": "2026-12-05", "pillars": [{"date": "2027-12-05", "rate_percent": 6.5}]}


def run(capsys, *argv):
    code = main(list(argv))
    o = capsys.readouterr()
    return code, o.out, o.err


# ------------------------------------------------ loaders
def test_sample_market_files_load():
    md = load_marketdata(CURVE_F)
    assert md.curve.valuation_date == date(2026, 12, 5) and len(md.curve.pillars) == 7
    assert md.fixings == {date(2026, 10, 1): D("0.0655")}                 # exact decimal, percent -> fraction
    book, lot = load_orderbook(BOOK_F)
    assert len(book.orders) == 12 and lot == 100000 and book.orders[0].investor == "A"


@pytest.mark.parametrize("data,msg", [
    ({**CURVE, "extra": 1}, "extra: unknown field"),
    ({"valuation_date": "2026-12-05"}, "pillars: required"),
    ({**CURVE, "pillars": []}, "pillars: expected a non-empty list"),
    ({**CURVE, "pillars": [{"date": "2027-12-05"}]}, "pillars[0].rate_percent: required"),
    ({**CURVE, "pillars": [{"date": "2026-12-05", "rate_percent": 6}]}, "after the valuation date"),
    ({**CURVE, "pillars": [{"date": "2027-12-05", "rate_percent": -100}]}, "> -100%"),
    ({**CURVE, "compounding": "weekly"}, "compounding must be"),
    ({**CURVE, "fixings": [{"date": "2026-10-01", "rate_percent": 6}, {"date": "2026-10-01", "rate_percent": 7}]},
     "duplicate fixing"),
    ({**CURVE, "fixings": "x"}, "fixings: expected a list"),
    ({**CURVE, "valuation_date": "05/12/2026"}, "valuation_date: expected an ISO date"),
])
def test_invalid_market_data(data, msg):
    with pytest.raises(TermSheetError, match=msg.replace("[", r"\[").replace("]", r"\]").replace("(", r"\(").replace(")", r"\)")):
        parse_marketdata(data)


@pytest.mark.parametrize("data,msg", [
    ({"orders": []}, "orders: expected a non-empty list"),
    ({"orders": [{"yield_percent": 8}]}, "orders[0].quantity: required"),
    ({"orders": [{"yield_percent": 8, "quantity": -5}]}, "quantity must be positive"),
    ({"orders": [{"yield_percent": "x", "quantity": 5}]}, "yield_percent: expected a number"),
    ({"orders": [{"yield_percent": 8, "quantity": 5, "who": "A"}]}, "orders[0].who: unknown field"),
    ({"orders": [{"yield_percent": 8, "quantity": 5}], "lot": 0}, "lot: must be positive"),
])
def test_invalid_order_books(data, msg):
    with pytest.raises(TermSheetError) as e:
        parse_orderbook(data)
    assert msg in str(e.value)


# ------------------------------------------------ floating term sheet
FRN_BASE = {"issue_date": "2026-04-01", "maturity_date": "2029-04-01", "coupon_frequency": "quarterly",
            "day_count": "ACT/365", "floating": {"spread_percent": 1.25, "floor_percent": 5, "cap_percent": 12}}


def test_floating_term_sheet_parses_exactly():
    b = load_termsheet(FRN).bond
    assert b.floating.spread == D("0.0125") and b.floating.floor == D("0.05") and b.floating.cap == D("0.12")
    assert b.coupon_rate == 0


@pytest.mark.parametrize("patch,msg", [
    ({"coupon_rate_percent": 8}, "not allowed together with 'floating'"),
    ({"floating": {}}, "floating.spread_percent: required"),
    ({"floating": {"spread_percent": 1, "oops": 2}}, "floating.oops: unknown field"),
    ({"floating": {"spread_percent": 1, "floor_percent": 9, "cap_percent": 5}}, "floor must not exceed cap"),
    ({"floating": {"spread_percent": 150}}, "floating spread must be within"),
])
def test_invalid_floating_term_sheets(patch, msg):
    with pytest.raises(TermSheetError) as e:
        parse_termsheet({**FRN_BASE, **patch})
    assert msg in str(e.value)


def test_fixed_bond_still_requires_a_coupon():
    d = {k: v for k, v in FRN_BASE.items() if k != "floating"}
    with pytest.raises(TermSheetError, match="coupon_rate_percent: required"):
        parse_termsheet(d)


# ------------------------------------------------ CLI
def test_curve_price_floater_and_fixed(capsys):
    code, out, _ = run(capsys, "curve-price", FRN, "--settle", "2026-12-07", "--market", CURVE_F)
    rep = json.loads(out)
    assert code == 0 and rep["floating"] is True
    assert abs(D(rep["effective_duration"])) < D("0.2")                    # a floater resets: tiny rate risk
    assert rep["cashflows"][0]["coupon_rate_percent"] == "7.800000"        # fixing 6.55% + 125bp, as supplied
    code, out, _ = run(capsys, "curve-price", NCD, "--settle", "2026-12-07", "--market", CURVE_F)
    fixed = json.loads(out)
    assert D(fixed["effective_duration"]) > 2 and D(fixed["dv01_parallel"]) < 0


def test_spread_roundtrip_through_cli(capsys):
    _, out, _ = run(capsys, "curve-price", NCD, "--settle", "2026-12-07", "--market", CURVE_F, "--spread-bps", "137.5")
    price = json.loads(out)["clean_price"]
    _, out, _ = run(capsys, "spread", NCD, "--settle", "2026-12-07", "--market", CURVE_F, "--price", price)
    assert abs(D(json.loads(out)["z_spread_bp"]) - D("137.5")) < D("0.0001")    # price rounded to 8 dp


def test_clear_cli_matches_hand_calculation(capsys):
    code, out, _ = run(capsys, "clear", "--orders", BOOK_F, "--size", "50000000",
                       "--termsheet", NCD, "--settle", "2026-12-07")
    rep = json.loads(out)
    assert code == 0 and rep["filled"] and rep["clearing_yield_percent"] == "8.750000"
    assert rep["pay_as_bid_avg_yield_percent"] == "8.518500" and rep["bid_to_cover"] == "1.1300"
    assert sum(D(a["allocated"]) for a in rep["allocations"]) == 50_000_000
    assert D(rep["cash_proceeds_pay_as_bid"]) > D(rep["cash_proceeds_uniform_price"])
    code, out, _ = run(capsys, "clear", "--orders", BOOK_F, "--size", "200000000")
    assert json.loads(out)["filled"] is False and json.loads(out)["shortfall"] == "95500000"
    code, out, _ = run(capsys, "clear", "--orders", BOOK_F, "--size", "50000000", "--max-yield-pct", "8.5", "--lot", "1000")
    assert json.loads(out)["filled"] is False


def test_elasticity_and_fit_cli(capsys):
    _, out, _ = run(capsys, "elasticity", NCD, "--settle", "2026-12-07", "--yield-pct", "8.75", "--eps", "2")
    rep = json.loads(out)
    assert D(rep["price_elasticity_of_demand"]) < 0 and rep["yield_elasticity"] == "2"
    _, out, _ = run(capsys, "fit-demand", "--orders", BOOK_F)
    assert D(json.loads(out)["yield_elasticity"]) > 0 and json.loads(out)["points"] == 9


def test_cli_error_paths(capsys, tmp_path):
    code, _, err = run(capsys, "price", FRN, "--settle", "2026-12-07", "--yield-pct", "7")
    assert code == 2 and "no yield-based price" in err
    nofix = tmp_path / "c.yaml"
    nofix.write_text("valuation_date: 2026-12-05\npillars:\n  - {date: 2027-12-05, rate_percent: 6.5}\n")
    code, _, err = run(capsys, "curve-price", FRN, "--settle", "2026-12-07", "--market", str(nofix))
    assert code == 2 and "missing index fixing" in err
    code, _, err = run(capsys, "curve-price", NCD, "--settle", "2026-11-01", "--market", CURVE_F)
    assert code == 2 and "before the curve valuation date" in err
    code, _, err = run(capsys, "clear", "--orders", BOOK_F, "--size", "50000000", "--termsheet", NCD)
    assert code == 2 and "--settle is required" in err
    code, _, err = run(capsys, "clear", "--orders", BOOK_F, "--size", "50000050")
    assert code == 2 and "multiple of the lot" in err
    code, _, err = run(capsys, "clear", "--orders", str(tmp_path / "missing.yaml"), "--size", "1")
    assert code == 2 and "cannot read" in err
    with pytest.raises(SystemExit):
        main(["clear", "--orders", BOOK_F])                                  # --size is required
