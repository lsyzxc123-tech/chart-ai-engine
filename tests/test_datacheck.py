"""자료 품질 검사기(datacheck.py) 시험 — 가짜 표만 쓴다 (실제 자료·수치 없음).

각 검사가 ① 깨끗한 표에서는 0 건 ② 일부러 넣은 문제를 정확한 건수로 찾는지 본다.
"""
import os
import subprocess
import sys
from datetime import date

import numpy as np
import pandas as pd
import pytest

os.environ.pop("CORE_DIR", None)
os.environ["CORE_SAMPLE"] = "1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import chart_ai as C  # noqa: E402
import datacheck as D  # noqa: E402
import scan  # noqa: E402

ASOF = date(2025, 12, 31)


def rep():
    return D.Report()


# ───────── 공통 검사 ─────────
def test_missing_and_duplicates():
    r = rep()
    df = pd.DataFrame({"k": ["a", "b", "b", "c"], "v": [1, None, 2, " "]})
    D.missing(r, "f", df, ["k", "v", "zz"])
    D.duplicates(r, "f", df, ["k"])
    assert r.count("결측") == 2 and r.count("열 없음") == 1 and r.count("중복 행") == 1


def test_dates_holiday_weekend_future_order_and_bad_format():
    r = rep()
    df = pd.DataFrame({"d": ["2025-12-23", "2025-12-25", "2025-12-27", "2026-01-05", "2025-12-22", "nope", None]})
    D.unparseable_dates(r, "f", df, "d")
    D.non_trading(r, "f", df, "d")       # 12-25 성탄절, 12-27 토요일
    D.future(r, "f", df, "d", ASOF)      # 2026-01-05
    D.order(r, "f", df, "d")             # 12-22 가 앞 행들보다 이름
    assert (r.count("날짜 형식 오류"), r.count("휴장일 날짜"), r.count("미래 날짜"), r.count("날짜 역순")) == (1, 2, 1, 1)


def test_not_after_strict_and_loose():
    df = pd.DataFrame({"a": ["2025-01-06", "2025-01-07", "2025-01-08", None],
                       "b": ["2025-01-07", "2025-01-07", "2025-01-07", "2025-01-07"]})
    r = rep()
    D.not_after(r, "f", df, "a", "b")
    assert r.count() == 1                 # 01-08 > 01-07
    r = rep()
    D.not_after(r, "f", df, "a", "b", strict=True)
    assert r.count() == 2                 # 같은 날도 문제 (룩어헤드)


def test_numbers_positive_range_jumps():
    r = rep()
    df = pd.DataFrame({"p": [1.0, 0.0, -2, None], "s": [-5, 6, 2.5, 0], "ret": [10, -60, 51, 50]})
    D.positive(r, "f", df, ["p"])
    D.non_negative(r, "f", df, ["s"])
    D.in_range(r, "f", df, "s", -5, 5, integer=True)
    D.jumps(r, "f", df, ["ret"], limit=50)
    assert r.count("0·음수 가격") == 2 and r.count("음수") == 1
    assert r.count("범위 이탈[-5,5]") == 2                # 6 은 범위 밖, 2.5 는 정수 아님
    assert r.count("급변(절댓값>50%)") == 2


def test_price_jumps_by_key():
    df = pd.DataFrame({"d": ["2025-01-02", "2025-01-03", "2025-01-02", "2025-01-03"],
                       "t": ["A", "A", "B", "B"], "c": [10, 30, 10, 11]})
    r = rep()
    D.price_jumps(r, "f", df, "d", "t", "c", limit=50)
    assert r.count() == 1 and r.issues[0].samples == ["1"]


def test_session_gaps_and_trading_day_count():
    df = pd.DataFrame({"d": ["2025-12-22", "2025-12-23", "2025-12-26", "2025-12-30"]})
    r = rep()
    miss = D.session_gaps(r, "f", df, "d")
    assert miss == ["2025-12-24", "2025-12-29"]          # 12-25 휴장, 주말은 빠진 것으로 안 셈
    assert D.trading_days_between(date(2025, 12, 24), date(2025, 12, 29)) == 2


def test_stale_open_rows():
    df = pd.DataFrame({"d": ["2025-12-01", "2025-12-29", "2025-12-01"], "st": ["open", "open", "done"]})
    r = rep()
    D.stale_open(r, "f", df, "d", (df.st == "open").to_numpy(), ASOF, 5)
    assert r.count() == 1


def test_coverage_threshold():
    r = rep()
    assert D.coverage(r, "f", ["A", "B", "C", "D"], {"A", "B", "C"}, 70) == pytest.approx(75)
    assert r.count() == 0
    D.coverage(r, "f", ["A", "B", "C", "D"], {"A"}, 70)
    assert r.count() == 1


def test_markdown_lists_only_problems_and_has_no_values_beyond_samples():
    r = rep()
    D.duplicates(r, "f", pd.DataFrame({"k": ["a", "a"]}), ["k"])
    D.missing(r, "g", pd.DataFrame({"k": ["a"]}), ["k"])
    md = r.markdown()
    assert "| f | 중복 행 | k | 1 | 2 | 1 |" in md and "| g |" not in md


def test_datacheck_is_not_wired_into_any_workflow():
    """연결은 승인 대상이라 워크플로·도구에서 부르지 않는다 (수동 실행 전용)."""
    for d in (".github/workflows", "tools"):
        for f in os.listdir(os.path.join(ROOT, d)):
            p = os.path.join(ROOT, d, f)
            if os.path.isfile(p):
                assert "datacheck" not in open(p, encoding="utf-8", errors="ignore").read(), f


def test_cli_on_empty_folder_reports_missing_files(tmp_path):
    env = dict(os.environ, CORE_SAMPLE="1")
    env.pop("CORE_DIR", None)
    out = subprocess.run([sys.executable, os.path.join(ROOT, "datacheck.py"), str(tmp_path), "--asof", "2025-12-31"],
                         env=env, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "파일 없음" in out.stdout


# ───────── chart-ai 결과 파일 검사 (가짜 폴더) ─────────
def write(tmp, rel, df):
    p = tmp / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)


def fake_repo(tmp):
    days = pd.bdate_range("2025-12-01", "2025-12-12")   # 휴장일 없는 2주
    fw = pd.DataFrame([{"date": d.date().isoformat(), "ticker": t, "judgment": "관망", "close": 10.0, "source": "live",
                        "ret_5d": 1.0 if i < 5 else None, "ret_10d": None, "ret_20d": None,
                        "spy_5d": 0.5, "spy_10d": None, "spy_20d": None}
                       for i, d in enumerate(days) for t in ("A", "B")])
    write(tmp, "results/forward.csv", fw)
    write(tmp, "results/signals.csv", pd.DataFrame([{
        "signal_date": "2025-12-01", "ticker": "A", "judgment": "Long", "status": "손절", "close": 10, "entry": 10.1,
        "stop": 9.5, "target1": 11, "entry_date": "2025-12-02", "fill": 10.1, "exit_date": "2025-12-03", "exit_price": 9.5}]))
    cand = pd.DataFrame([{"date": "2025-12-01", "ticker": "A", "condition": "pullback", "close": 10.0, "atr": 0.5,
                          "stop_ref": 10.0 - 0.5, "status": "손절", "entry_date": "2025-12-02", "fill": 10.0,
                          "exit_date": "2025-12-03", "exit_price": 9.5, "R": -1.0, "return_pct": -5.0, "spy_return_pct": 0.1}])
    write(tmp, "results/candidates.csv", cand)
    write(tmp, "results/filter_backtest/decisions.csv", pd.DataFrame(
        [{"signal_date": "2025-12-01", "ticker": "A", "condition": "pullback", "decision": "통과", "p_up": 55}]))
    write(tmp, "results/api_usage.csv", pd.DataFrame(
        [{"date": "2025-12-01", "kind": "daily", "model": "m", "calls": 1, "input_tokens": 1, "output_tokens": 1,
          "cost_usd": 0.01}]))
    t = pd.DataFrame([{"condition": "pullback", "ticker": "A", "signal_date": "2025-12-01", "entry_date": "2025-12-02",
                       "exit_date": "2025-12-04", "fill": 10, "exit_price": 11, "ret": 10.0}])
    (tmp / "results/rule_backtest").mkdir(parents=True, exist_ok=True)
    t.to_csv(tmp / "results/rule_backtest/trades.csv.gz", index=False, compression="gzip")
    write(tmp, "results/earnings_history.csv", pd.DataFrame([{"ticker": "A", "date": "2025-12-10", "hour": 16}]))
    return fw, cand


def test_clean_fake_repo_has_no_problems(tmp_path):
    fake_repo(tmp_path)
    r = D.check_repo(str(tmp_path), date(2025, 12, 12))
    assert r.issues == [], r.markdown()


def test_fake_repo_problems_are_found(tmp_path):
    fw, cand = fake_repo(tmp_path)
    fw.loc[len(fw)] = fw.iloc[0]                                  # 중복 행
    fw.loc[0, "ret_5d"] = 80.0                                    # 급변
    fw.loc[2, "ret_5d"] = None                                    # 5거래일 지났는데 비어 있음
    fw = fw[fw.date != "2025-12-05"]                              # 빠진 회차
    write(tmp_path, "results/forward.csv", fw)
    bad = cand.iloc[0].copy()
    bad["ticker"], bad["entry_date"], bad["R"] = "B", "2025-12-01", -2.0   # 룩어헤드 + R 재계산 불일치
    write(tmp_path, "results/candidates.csv", pd.concat([cand, bad.to_frame().T]))
    write(tmp_path, "results/api_usage.csv", pd.DataFrame(
        [{"date": "2025-12-01", "kind": "daily", "model": "m", "cost_usd": 0.01}] * 2))   # 같은 날 정식 분석 2번
    r = D.check_repo(str(tmp_path), date(2025, 12, 12))
    got = {(i.file, i.check): i.count for i in r.issues}
    assert got[("results/forward.csv", "중복 행")] == 1
    assert got[("results/forward.csv", "급변(절댓값>50%)")] == 1
    assert got[("results/forward.csv", "ret_5d 미채움")] == 1
    assert got[("results/forward.csv(live)", "빠진 거래일")] == 1
    assert got[("results/candidates.csv", "룩어헤드(진입≤신호일)")] == 1
    assert got[("results/candidates.csv", "R 재계산 불일치")] == 1
    assert got[("results/api_usage.csv(daily)", "중복 행")] == 1


def test_profile_constants_follow_the_engine():
    assert D.HORIZONS == C.HORIZONS
    assert set(D.LIVE_DONE) == set(scan.DONE)
