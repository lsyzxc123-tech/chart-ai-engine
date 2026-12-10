"""예산 입력 경계값·회귀 시험 (2026-12-11 보강). PR 의 기본 시험은 tests/test_runbudget.py 에 그대로 둔다."""
import ast
import os
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import runbudget  # noqa: E402


def read(raw, default="1", **kw):
    os.environ["X_BUDGET"] = raw
    try:
        return runbudget.usd("X_BUDGET", default, **kw)
    finally:
        os.environ.pop("X_BUDGET", None)


@pytest.mark.parametrize("raw", [
    "1_0", "1_000", "１０", "٣", "१२", "1e2", "1E2", "1e300", "1e999", "5e-324", "1e-400", "+3", "-3", "-0", "-0.0", "0", "0.0", "00",
    "0x10", "0b1", "1,5", "1.", ".5", "$5", "5$", "5 5", "5\n5", "nan", "NaN", " nan ", "inf", "+inf", "-inf", "Infinity",
    "True", "None", "null", "five", "--1", "1..2", "1.2.3", "½", "⅕", "１．５", "5​", "​5",
])
def test_refused_forms(raw):
    with pytest.raises(SystemExit):
        read(raw)


@pytest.mark.parametrize("raw,want", [("1", 1.0), ("0.5", 0.5), ("0.01", 0.01), ("12.50", 12.5), ("007", 7.0), (" 2 ", 2.0), ("\t3\n", 3.0),
                                      ("0.000001", 0.000001), ("100", 100.0)])
def test_accepted_forms(raw, want):
    assert read(raw) == want


@pytest.mark.parametrize("raw", ["nan", "inf", "0", "-1", "abc", "1e2", ""])
def test_a_bad_default_stops_too(raw):
    os.environ.pop("X_BUDGET", None)
    with pytest.raises(SystemExit):
        runbudget.usd("X_BUDGET", raw)


def test_blank_and_missing_use_the_default():
    os.environ.pop("X_BUDGET", None)
    assert runbudget.usd("X_BUDGET", "2.5") == 2.5
    assert read("   ", "2.5") == 2.5
    assert read("", "2.5") == 2.5


def test_max_usd_is_inclusive_and_checked():
    assert read("5", max_usd=5) == 5.0
    with pytest.raises(SystemExit):
        read("5.000001", max_usd=5)
    for bad_max in (0, -1, float("nan")):
        with pytest.raises(SystemExit):
            read("1", max_usd=bad_max)
    assert read("1", max_usd=float("inf")) == 1.0      # no ceiling when infinity is passed explicitly


def test_result_is_always_finite_and_positive():
    import math
    for raw in ("0.1", "9", "123456789012345678901234567890"):
        v = read(raw)
        assert math.isfinite(v) and v > 0


def test_the_stop_message_does_not_echo_the_input():
    os.environ["X_BUDGET"] = "secret-looking-value"
    try:
        with pytest.raises(SystemExit) as e:
            runbudget.usd("X_BUDGET", "1")
    finally:
        os.environ.pop("X_BUDGET", None)
    assert "secret-looking-value" not in str(e.value)


# ---- regression: no paid script may read its budget around the check ----------------------------------------------
def _is_paid(p):
    t = p.read_text(encoding="utf-8")
    return p.name != "runbudget.py" and ("anthropic" in t.lower() or "runbudget" in t or "BUDGET" in t)


PAID = [p for p in sorted(ROOT.glob("*.py")) if _is_paid(p)]


def _budget_assignments(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and "BUDGET" in t.id.upper() for t in node.targets):
            yield node


def test_there_are_paid_scripts_to_check():
    assert PAID, "no script mentions anthropic; the regression below would pass for nothing"


@pytest.mark.parametrize("path", PAID, ids=lambda p: p.name)
def test_budget_comes_from_runbudget_never_from_float(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = list(_budget_assignments(tree))
    for node in found:
        src = ast.unparse(node.value)
        assert "runbudget.usd" in src, f"{path.name}:{node.lineno} reads a budget without runbudget: {src}"
        assert "float(" not in src, f"{path.name}:{node.lineno} wraps float() around the budget: {src}"


@pytest.mark.parametrize("path", PAID, ids=lambda p: p.name)
def test_budget_is_read_before_the_api_client_exists(path):
    text = path.read_text(encoding="utf-8")
    if "runbudget.usd" not in text:
        pytest.skip("this script has no per-run budget input")
    clients = [i for i in (text.find("Anthropic("), text.find("anthropic.Anthropic")) if i >= 0]
    if not clients:
        pytest.skip("this script builds no client itself")
    assert text.index("runbudget.usd") < min(clients), f"{path.name} builds the client before it reads the budget"


def test_every_workflow_budget_input_reaches_a_checked_script():
    envs = set()
    for wf in (ROOT / ".github" / "workflows").glob("*.yml"):
        for line in wf.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if "inputs.budget" in s and ":" in s:
                envs.add(s.split(":")[0].strip())
    used = {n.split("runbudget.usd(")[1].split(",")[0].strip('"\' ') for p in PAID for n in [p.read_text(encoding="utf-8")] if "runbudget.usd(" in n}
    missing = {e for e in envs if not any(e == u for u in used)}
    assert not missing, f"workflow budget env without a runbudget check: {missing}"
