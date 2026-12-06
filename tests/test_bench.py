import json

from bondpricer.bench import QUICK, main, run


def test_bench_quick_run_reports_parity_speedup_and_layout(tmp_path, capsys):
    out = tmp_path / "bench.json"
    assert main(["--quick", "--json", str(out)]) == 0
    capsys.readouterr()
    r = json.loads(out.read_text())

    for key in ("environment", "universe", "compile", "reference_engine", "throughput", "speedup_vs_reference",
                "latency_us", "parity_vs_decimal_engine", "memory_layout"):
        assert key in r
    env = r["environment"]
    assert env["python"] and env["numpy"] and env["logical_cores"] >= 1

    # parity is measured IN the benchmark run and must be at the float64 noise level
    for name, e in r["parity_vs_decimal_engine"].items():
        assert e["n"] > 0 and e["max"] < 1e-11, (name, e)

    # batch throughput must beat the exact engine by orders of magnitude (threshold far below the ~5000x seen)
    assert r["speedup_vs_reference"]["price"] > 50 and r["speedup_vs_reference"]["yield_from_price"] > 20
    sizes = [row["rows"] for row in r["throughput"]]
    assert sizes == sorted(sizes) and len(sizes) == len(QUICK["sizes"])
    assert all(row[op]["rows_per_s"] > 0 for row in r["throughput"]
               for op in ("price", "risk", "yield_from_price", "price_on_curve", "spread_from_price"))

    lat = r["latency_us"]["fast_price_warm"]
    assert lat["p50_us"] <= lat["p90_us"] <= lat["p99_us"] <= lat["max_us"]
    assert r["memory_layout"]["saving_factor"] > 2                   # size-class bucketing vs global padding


def test_bench_universe_is_deterministic_for_a_seed():
    a, b = run(QUICK, seed=3), run(QUICK, seed=3)
    assert a["universe"] == b["universe"]
    assert a["universe"] != run(QUICK, seed=4)["universe"]
