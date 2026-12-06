"""Reproducibility, packaging and end-to-end tests."""
import hashlib
import json
import re
import shutil
from importlib import metadata
from pathlib import Path

import pytest
from packaging.requirements import Requirement

from bondpricer.demo import DEFAULT_DATA, main as demo_main

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ end-to-end demo
def digest_dir(d: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir())}


def test_demo_runs_clean_and_is_byte_for_byte_deterministic(tmp_path, capsys):
    assert demo_main(["--out-dir", str(tmp_path / "a")]) == 0
    assert demo_main(["--out-dir", str(tmp_path / "b")]) == 0
    capsys.readouterr()
    a, b = digest_dir(tmp_path / "a"), digest_dir(tmp_path / "b")
    assert a == b and len(a) >= 15                                   # identical bytes across runs
    summary = json.loads((tmp_path / "a" / "summary.json").read_text())
    assert summary["checks_failed"] == 0 and summary["checks_total"] >= 15
    assert len(summary["artifacts"]) == 16 and (tmp_path / "a" / "summary.json").exists()
    assert all(c["passed"] for c in summary["checks"])


def test_demo_outputs_are_valid_and_consistent(tmp_path, capsys):
    demo_main(["--out-dir", str(tmp_path)])
    capsys.readouterr()
    price = json.loads((tmp_path / "ncd_bullet_xirr.price.json").read_text())
    assert price["yield_percent"] == "8.400000" and price["yield_convention"] == "ACT365_ANNUAL"
    auction = json.loads((tmp_path / "auction.json").read_text())
    assert auction["filled"] and auction["allocated"] == "50000000"


def test_demo_fails_loudly_on_bad_input(tmp_path, capsys):
    assert demo_main(["--data-dir", str(tmp_path / "nope"), "--out-dir", str(tmp_path / "o")]) == 2
    assert "error:" in capsys.readouterr().err
    bad = tmp_path / "data"
    shutil.copytree(DEFAULT_DATA, bad)
    (bad / "broken.yaml").write_text("issue_date: 2025-01-01\n")      # incomplete term sheet
    assert demo_main(["--data-dir", str(bad), "--out-dir", str(tmp_path / "o2")]) == 2
    assert "required field is missing" in capsys.readouterr().err


# ------------------------------------------------------------------ strict dependency pinning
def pin_lines(path: Path):
    for ln in path.read_text().splitlines():
        ln = ln.split("#")[0].strip()
        if ln and not ln.startswith("-r"):
            yield ln


def test_every_requirement_is_pinned_exactly():
    for name in ("requirements.txt", "requirements-dev.txt"):
        lines = list(pin_lines(ROOT / name))
        assert lines, name
        for ln in lines:
            assert re.fullmatch(r"[A-Za-z0-9_.\-]+==[0-9][A-Za-z0-9.\-+]*", ln), f"{name}: {ln!r} is not an exact pin"


def test_pins_are_the_complete_transitive_closure():
    """Every runtime dependency of every pinned package is itself pinned (pip --no-deps is safe)."""
    pinned = {}
    for ln in list(pin_lines(ROOT / "requirements.txt")) + list(pin_lines(ROOT / "requirements-dev.txt")):
        n, v = ln.split("==")
        pinned[n.lower().replace("_", "-")] = v
    missing = []
    for name, version in pinned.items():
        dist = metadata.distribution(name)
        assert dist.version == version, f"{name}: installed {dist.version} != pinned {version}"
        for req in map(Requirement, dist.requires or []):
            # needed on ANY platform? (colorama is pytest's dependency on win32 only: evaluating the marker just for
            # the machine running the test hid it on Linux and the lockfile was incomplete for Windows)
            if req.marker is not None and not any(
                    req.marker.evaluate({"extra": "", "sys_platform": plat}) for plat in ("linux", "win32", "darwin")):
                continue                                              # e.g. tomli on Python < 3.11
            if req.name.lower().replace("_", "-") not in pinned:
                missing.append(f"{name} -> {req.name}")
    assert not missing, f"unpinned transitive dependencies: {missing}"


def test_dockerfile_is_reproducible_by_construction():
    text = (ROOT / "Dockerfile").read_text()
    assert re.search(r"^FROM\s+\$\{PY_IMAGE\}\s*$", text, re.M)                  # base image comes from the pinned ARG
    assert re.search(r"^ARG PY_IMAGE=python:3\.12\.\d+-slim", text, re.M)          # exact patch version
    assert "latest" not in re.findall(r"^ARG PY_IMAGE=.*$", text, re.M)[0]
    assert "pip install --no-deps -r requirements-dev.txt" in text and "pip check" in text
    for needed in ("COPY src", "COPY tests", "COPY data", "COPY requirements.txt requirements-dev.txt"):
        assert needed in text
    assert "USER app" in text and "CMD" in text


def test_makefile_has_one_command_run_target():
    mk = (ROOT / "Makefile").read_text()
    assert re.search(r"^run:\n\t\$\(PY\) -m bondpricer\.demo", mk, re.M)
    assert re.search(r"^docker-run: docker-build\n\tdocker run --rm", mk, re.M)
