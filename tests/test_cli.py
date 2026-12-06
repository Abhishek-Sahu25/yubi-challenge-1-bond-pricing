import json
from decimal import Decimal as D
from pathlib import Path

import pytest

from bondpricer.cli import main

S = Path(__file__).resolve().parent.parent / "data" / "sample"
CALLABLE = str(S / "callable_semiannual.yaml")
AMORT = str(S / "amortizing_quarterly.yaml")


def run(capsys, *argv):
    code = main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_price_json(capsys):
    code, out, err = run(capsys, "price", CALLABLE, "--settle", "2026-12-07", "--yield-pct", "8.4")
    rep = json.loads(out)
    assert code == 0 and err == ""
    assert rep["name"].startswith("Sample Corp") and rep["yield_percent"] == "8.400000"
    # each field is rounded to 8 dp independently, so the displayed sum can differ by 1 unit in the 8th place
    assert abs(D(rep["dirty_price"]) - (D(rep["clean_price"]) + D(rep["accrued_interest"]))) <= D("1.5e-8")
    assert len(rep["cashflows"]) == 10 and rep["cashflows"][-1]["principal"] == "100.000000"


def test_yield_price_roundtrip_through_the_cli(capsys):
    _, out, _ = run(capsys, "price", AMORT, "--settle", "2026-12-07", "--yield-pct", "9.1234")
    price = json.loads(out)["clean_price"]
    code, out, _ = run(capsys, "yield", AMORT, "--settle", "2026-12-07", "--price", price)
    # price is rounded to 8 dp, so the recovered yield matches to ~1e-7 percent
    assert code == 0 and abs(D(json.loads(out)["ytm_percent"]) - D("9.1234")) < D("1e-6")


def test_dirty_flag_and_convention_override(capsys):
    _, out, _ = run(capsys, "price", AMORT, "--settle", "2026-12-07", "--yield-pct", "8", "--convention", "xirr")
    rep = json.loads(out)
    assert rep["yield_convention"] == "ACT365_ANNUAL"
    _, out, _ = run(capsys, "yield", AMORT, "--settle", "2026-12-07", "--price", rep["dirty_price"],
                    "--dirty", "--convention", "xirr")
    assert abs(D(json.loads(out)["ytm_percent"]) - 8) < D("1e-6")


def test_yield_to_worst_in_cli(capsys):
    _, out, _ = run(capsys, "yield", CALLABLE, "--settle", "2026-12-07", "--price", "103.5")
    rep = json.loads(out)
    assert rep["yield_to_worst_to"] == "call 2028-06-30" and D(rep["yield_to_worst_percent"]) < D(rep["ytm_percent"])


def test_cashflows_command_and_table_mode(capsys):
    code, out, _ = run(capsys, "cashflows", AMORT, "--settle", "2026-12-07")
    rows = json.loads(out)["cashflows"]
    assert code == 0 and "pv" not in rows[0] and rows[-1]["pay_date"] == "2028-01-17"
    code, out, _ = run(capsys, "price", AMORT, "--settle", "2026-12-07", "--yield-pct", "8", "--table")
    assert "clean_price" in out and "pay_date" in out


def test_errors_exit_2_with_message_on_stderr(capsys, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"issue_date": "2025-01-01"}))
    code, out, err = run(capsys, "price", str(bad), "--settle", "2026-01-01", "--yield-pct", "5")
    assert code == 2 and out == "" and err.startswith("error:") and "required field is missing" in err
    code, _, err = run(capsys, "price", CALLABLE, "--settle", "2032-01-01", "--yield-pct", "5")   # after maturity
    assert code == 2 and "settlement must satisfy" in err
    code, _, err = run(capsys, "price", CALLABLE, "--settle", "2026-12-07", "--yield-pct", "-500")
    assert code == 2 and "yield must satisfy" in err
    code, _, err = run(capsys, "yield", CALLABLE, "--settle", "2026-12-07", "--price", "0")
    assert code == 2


@pytest.mark.parametrize("argv", [
    ["price", CALLABLE, "--settle", "07-12-2026", "--yield-pct", "5"],
    ["price", CALLABLE, "--settle", "2026-12-07", "--yield-pct", "abc"],
    ["price", CALLABLE, "--settle", "2026-12-07", "--yield-pct", "nan"],
    ["price", CALLABLE, "--settle", "2026-12-07"],
    ["price", CALLABLE, "--settle", "2026-12-07", "--yield-pct", "5", "--convention", "vibes"],
    [],
])
def test_bad_arguments_exit_nonzero(argv):
    with pytest.raises(SystemExit) as e:
        main(argv)
    assert e.value.code == 2
