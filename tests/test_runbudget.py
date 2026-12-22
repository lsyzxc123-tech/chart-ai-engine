"""실행 1회 API 예산 입력 검사 — nan·inf·0 이하·글자 입력이 비용 상한을 없애지 못하게 (2026-12-11 감사)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import runbudget  # noqa: E402


@pytest.mark.parametrize("raw", ["nan", "NaN", "inf", "-inf", "Infinity", "0", "-1", "abc", "1e999"])
def test_bad_budget_stops(monkeypatch, raw):
    monkeypatch.setenv("X_BUDGET", raw)
    with pytest.raises(SystemExit):
        runbudget.usd("X_BUDGET", "1")


@pytest.mark.parametrize("raw,want", [("2.5", 2.5), (" 3 ", 3.0), ("", 1.0)])
def test_good_budget(monkeypatch, raw, want):
    monkeypatch.setenv("X_BUDGET", raw)
    assert runbudget.usd("X_BUDGET", "1") == want


def test_missing_uses_default(monkeypatch):
    monkeypatch.delenv("X_BUDGET", raising=False)
    assert runbudget.usd("X_BUDGET", "0.5") == 0.5


def test_nan_would_never_stop_without_check():
    # 고치기 전 동작 재현: float('nan') 은 어떤 지출과 비교해도 거짓 → '상한 도달' 판정이 영원히 안 남
    b = float("nan")
    assert not any(spent >= b for spent in (0.0, 1.0, 1e9))
