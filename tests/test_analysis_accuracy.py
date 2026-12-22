"""분석 계산 정확도 — 엔진의 지표·조건·가상매매·채점 계산을 손계산·단순 구현과 대조한다.

가짜 가격과 시험용 임의 값만 쓴다 (네트워크·비공개 값 없음). 시험용 값은 실제 설정과 겹치지 않게 골랐다.
알려진 결함은 xfail(strict) 로 남긴다 — 고치면 xpass 로 시험이 실패하니 그때 표시를 지운다.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

os.environ.pop("CORE_DIR", None)
os.environ["CORE_SAMPLE"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import chart_ai as C  # noqa: E402
import conditions as K  # noqa: E402


@pytest.fixture
def rules(monkeypatch):
    """시험용 임의 규칙 값 (실제 설정과 무관)"""
    for k, v in {"STOP_ATR": 1.2, "TARGET_R": 2.5, "MAX_HOLD": 4, "MIN_PRICE": 3.0, "MIN_DOLLAR_VOL": 1e6,
                 "PULLBACK_RSI2_MAX": 15, "RS_RANK_MAX": 0.3, "BBW_PCT_MAX": 0.25, "RVOL_MIN": 1.3}.items():
        monkeypatch.setattr(K, k, v)
    monkeypatch.setattr(C, "TRIGGER_WINDOW", 3)
    monkeypatch.setattr(C, "MAX_HOLD", 6)


def wilder_rsi(c, n):
    """교과서식 Wilder RSI (첫 변화로 시작, 이후 1/n 지수평균). 하락이 0 이면 100."""
    up = dn = None
    out = [np.nan]
    for i in range(1, len(c)):
        d = c[i] - c[i - 1]
        u, v = max(d, 0.0), max(-d, 0.0)
        up, dn = (u, v) if up is None else (up + (u - up) / n, dn + (v - dn) / n)
        out.append(100.0 if dn == 0 else 100 - 100 / (1 + up / dn))
    return np.array(out)


def panel(n=320, m=8, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n)
    cols = [f"T{i}" for i in range(m)]
    close = pd.DataFrame(50 * np.exp(np.cumsum(rng.normal(0.0004, 0.02, (n, m)), axis=0)), index=idx, columns=cols)
    high = close * (1 + rng.uniform(0, 0.02, (n, m)))
    low = close * (1 - rng.uniform(0, 0.02, (n, m)))
    P = {"Close": close, "Open": close.shift(1).fillna(close), "High": high, "Low": low,
         "Volume": pd.DataFrame(rng.integers(1e5, 1e6, (n, m)).astype(float), index=idx, columns=cols)}
    return P, close["T0"] * 1.0


# ───────── 지표 ─────────
def test_both_rsi_versions_match_wilder_where_defined():
    rng = np.random.default_rng(7)
    c = pd.Series(100 + np.cumsum(rng.normal(0, 1, 200)))
    c.iloc[0] = c.iloc[1] + 1          # 첫 변화를 하락으로 두어 하락 평균이 처음부터 0 이 아니게
    for n in (2, 14):
        want = wilder_rsi(c.to_numpy(), n)
        assert np.allclose(C.rsi(c, n).to_numpy()[1:], want[1:])
        assert np.allclose(K._rsi(c, n).to_numpy()[1:], want[1:])
    # 두 파일의 RSI 가 같은 값을 내야 한다 (매일 분석 입력과 조건 스캔이 따로 놀지 않게)
    assert np.allclose(C.rsi(c, 2), K._rsi(c, 2), equal_nan=True)


def test_rsi_is_100_when_there_was_no_down_move_yet():
    c = pd.Series([10.0, 11, 12, 13, 14, 15])
    assert C.rsi(c, 2).iloc[-1] == 100 and K._rsi(c, 2).iloc[-1] == 100


def test_rsi_stays_empty_when_price_never_moved_and_0_when_only_falling():
    """반대 방향: 움직임이 전혀 없으면 여전히 빈 값(100 으로 채우지 않음), 내리기만 하면 0."""
    flat = pd.Series([10.0] * 6)
    assert C.rsi(flat, 2).iloc[1:].isna().all() and K._rsi(flat, 2).iloc[1:].isna().all()
    down = pd.Series([15.0, 14, 13, 12, 11, 10])
    assert C.rsi(down, 2).iloc[-1] == 0 and K._rsi(down, 2).iloc[-1] == 0


def test_atr_matches_a_true_range_loop():
    P, _ = panel(60, 1)
    h, l, c = (P[k]["T0"].to_numpy() for k in ("High", "Low", "Close"))
    tr = [h[0] - l[0]] + [max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) for i in range(1, len(c))]
    want, a = [], None
    for x in tr:
        a = x if a is None else a + (x - a) / 14
        want.append(a)
    df = pd.DataFrame({k: P[k]["T0"] for k in ("Open", "High", "Low", "Close", "Volume")})
    assert np.allclose(C.atr(df).to_numpy(), want)
    assert np.allclose(K.indicators(P, P["Close"]["T0"])["atr"]["T0"].to_numpy(), want)


def test_condition_indicators_match_plain_pandas(rules):
    P, spy = panel()
    ind = K.indicators(P, spy)
    C_, V, H = P["Close"], P["Volume"], P["High"]
    t = "T3"
    i = len(C_) - 1
    s50 = C_[t].iloc[i - 49:i + 1].mean()
    s50_5 = C_[t].iloc[i - 54:i - 4].mean()
    assert ind["sma50"][t].iloc[i] == pytest.approx(s50)
    assert ind["sma50_slope5"][t].iloc[i] == pytest.approx(s50 / s50_5 - 1)
    assert ind["rvol"][t].iloc[i] == pytest.approx(V[t].iloc[i] / V[t].iloc[i - 50:i].mean())   # 오늘 제외 50일
    assert ind["hi20_prev"][t].iloc[i] == pytest.approx(H[t].iloc[i - 20:i].max())             # 오늘 제외 20일
    rs = C_.iloc[i] / C_.iloc[i - 20] - 1 - (spy.iloc[i] / spy.iloc[i - 20] - 1)
    assert ind["rs_rank"].iloc[i].to_numpy() == pytest.approx(rs.rank(pct=True).to_numpy())
    w = (4 * C_[t].rolling(20).std() / C_[t].rolling(20).mean()).iloc[i - 119:i + 1]
    assert ind["bbw_pct"][t].iloc[i] == pytest.approx(w.rank(pct=True).iloc[-1])
    dv = (C_[t] * V[t]).iloc[i - 49:i + 1].mean()
    assert bool(ind["liquid"][t].iloc[i]) == bool(C_[t].iloc[i] >= K.MIN_PRICE and dv >= K.MIN_DOLLAR_VOL)


def test_condition_signals_match_their_written_rules(rules):
    P, spy = panel()
    ind = K.indicators(P, spy)
    sig = K.signals(ind, P["Close"])
    c = P["Close"]
    up = (c > ind["sma200"]) & ind["liquid"]
    want = {"pullback": up & (ind["sma50_slope5"] > 0) & (ind["rsi2"] < K.PULLBACK_RSI2_MAX),
            "rs_rebound": up & (ind["rs_rank"] <= K.RS_RANK_MAX),
            "squeeze_breakout": ind["liquid"] & (ind["bbw_pct"].shift(1) <= K.BBW_PCT_MAX) & (c > ind["hi20_prev"])
            & (ind["rvol"] >= K.RVOL_MIN)}
    for k, w in want.items():
        assert sig[k][0].equals(w), k
    assert sig["pullback"][1].equals(-ind["rsi2"]) and sig["squeeze_breakout"][1].equals(ind["rvol"])


def test_scan_and_rule_backtest_use_the_same_signal_definition():
    """매일 스캔과 조건 백테스트가 같은 지표·조건·가상매매 함수를 부른다 (따로 정의하지 않음)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for f in ("scan.py", "rule_backtest.py"):
        s = open(os.path.join(root, f), encoding="utf-8").read()
        assert "K.indicators(" in s and "K.signals(" in s and "K.simulate_one(" in s, f
        assert "def signals" not in s and "def simulate_one" not in s, f


# ───────── 조건 가상매매 (simulate_one) ─────────
def run(o, h, l, c, atr=1.0, s=0):
    return K.simulate_one(*(np.array(x, dtype=float) for x in (o, h, l, c)), atr, s)


def test_simulate_one_hand_cases(rules):
    # 진입: 신호 다음날 시가 100, 위험 = 1.2 → 손절 98.8, 목표 103
    r = run([0, 100, 101, 102], [0, 100.5, 103.5, 0], [0, 99.5, 100.5, 0], [0, 100, 101, 0])
    assert (r["status"], r["exit_price"], r["x"]) == ("목표 도달", pytest.approx(103.0), 2)
    assert r["R"] == pytest.approx(2.5)
    # 같은 날 손절·목표 둘 다 닿으면 손절 (보수적)
    r = run([0, 100, 100], [0, 100.2, 104], [0, 99.9, 98], [0, 100, 100])
    assert (r["status"], r["exit_price"]) == ("손절", pytest.approx(98.8))
    # 갭 하락으로 손절가 아래에서 시작하면 그 시가에 체결 (진입 다음날부터)
    r = run([0, 100, 97], [0, 100.2, 97.5], [0, 99.9, 96], [0, 100, 97])
    assert (r["status"], r["exit_price"], r["R"]) == ("손절", 97.0, pytest.approx(-2.5))
    # 끝까지 안 닿으면 보유 MAX_HOLD 거래일째 종가
    flat = [0] + [100] * 6
    r = run(flat, [0] + [100.5] * 6, [0] + [99.5] * 6, [0, 100, 100.1, 100.2, 100.3, 100.4, 100.5])
    assert (r["status"], r["x"], r["exit_price"]) == ("기간 만료", 4, pytest.approx(100.3))
    # 자료가 모자라면 아직 진행 중 (None)
    assert run([0, 100, 100], [0, 100.5, 100.5], [0, 99.5, 99.5], [0, 100, 100]) is None
    assert run([0, 100], [0, 100], [0, 100], [0, 100], atr=0.0) is None


def test_simulate_one_closes_even_if_the_last_holding_day_close_is_missing(rules):
    o = [0, 100, 100, 100, 100, 100, 100]
    c = [0, 100, 100, 100, np.nan, 100, 100]
    r = run(o, [x + 0.5 for x in o], [x - 0.5 for x in o], c)
    assert r is not None
    assert (r["status"], r["x"], r["exit_price"]) == ("기간 만료", 5, pytest.approx(100.0))


def test_simulate_one_still_open_when_no_valid_close_after_the_holding_period(rules):
    """반대 방향: 만기일 뒤로 유효 종가가 하나도 없으면 진짜 진행 중 (None)."""
    o = [0, 100, 100, 100, 100, 100, 100]
    c = [0, 100, 100, 100, np.nan, np.nan, np.nan]
    assert run(o, [x + 0.5 for x in o], [x - 0.5 for x in o], c) is None


def test_simulate_one_after_missing_expiry_close_still_honours_stop_first(rules):
    """만기일 종가가 비어 다음 날로 밀리면, 그날 시가가 손절가 아래면 손절이 기간 만료보다 먼저."""
    o = [0, 100, 100, 100, 100, 97]
    c = [0, 100, 100, 100, np.nan, 97]
    r = run(o, [x + 0.5 for x in o], [x - 0.5 for x in o], c)
    assert (r["status"], r["x"], r["exit_price"]) == ("손절", 5, 97.0)


# ───────── 매일 분석 입력 지표 (features) ─────────
def frame(n=300, seed=11):
    P, spy = panel(n, 1, seed)
    df = pd.DataFrame({k: P[k]["T0"] for k in ("Open", "High", "Low", "Close", "Volume")})
    return df, pd.DataFrame({"Close": spy * 0.5 + 10})


def test_features_match_hand_formulas():
    df, spy = frame()
    f = C.features(df, spy)
    c, v = df.Close, df.Volume
    r2 = lambda x: round(float(x), 2)  # noqa: E731
    assert f["close_vs_sma50_pct"] == r2((c.iloc[-1] / c.iloc[-50:].mean() - 1) * 100)
    assert f["rvol_today"] == r2(v.iloc[-1] / v.iloc[-51:-1].mean())
    assert f["from_52w_high_pct"] == r2((c.iloc[-1] / df.High.iloc[-252:].max() - 1) * 100)
    s = spy.Close.reindex(df.index)
    assert f["rs_vs_spy_20d_pct"] == r2((c.iloc[-1] / c.iloc[-21] - s.iloc[-1] / s.iloc[-21]) * 100)
    w = 4 * c.rolling(20).std() / c.rolling(20).mean()
    assert f["bb_width_pctile_120d"] == r2((w.iloc[-120:] < w.iloc[-1]).mean() * 100)
    assert f["rsi2"] == r2(wilder_rsi(c.to_numpy(), 2)[-1])
    assert f["date"] == df.index[-1].date().isoformat()


# ───────── 매일 분석 채점 (grade_row·사후 수익률·판단점수) ─────────
def bars(rows, start="2025-03-03"):
    idx = pd.bdate_range(start, periods=len(rows))
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=idx)


def sig(**kw):
    base = {"signal_date": "2025-02-28", "judgment": "Long", "close": 100.0, "entry": 101.0, "stop": 98.0,
            "target1": 107.0, "hold_days": 5}
    base.update(kw)
    return pd.Series(base)


def test_grade_row_hand_cases(rules, monkeypatch):
    monkeypatch.setattr(C, "spy_ret", lambda d0, d1: 0.0)
    # 돌파 매수: 갭으로 진입가 위에서 시작하면 시가 체결
    r = C.grade_row(sig(), bars([[102, 103, 101.5, 102.5], [103, 108, 102, 107]]))
    assert (r["status"], r["fill"], r["exit_price"]) == ("목표1 도달", 102.0, 107.0)
    assert r["R"] == pytest.approx(round(5 / 3, 2)) and r["return_pct"] == pytest.approx(round(5 / 102 * 100, 2))
    # 눌림 매수(진입가 < 종가): 저가가 진입가에 닿을 때 체결, 같은 날 손절도 닿으면 손절
    r = C.grade_row(sig(entry=99.0, stop=97.0, target1=104.0), bars([[100, 100.5, 96.5, 97]]))
    assert (r["status"], r["fill"], r["exit_price"]) == ("손절", 99.0, 97.0)
    # 트리거 창(시험값 3거래일) 안에 안 닿으면 미발동
    r = C.grade_row(sig(), bars([[100, 100.5, 99.5, 100]] * 4))
    assert r["status"] == "미발동" and r["exit_date"] == "2025-03-06"
    # 보유 기간: 계획(5) 과 상한(시험값 6) 중 작은 값, 만료는 그날 종가
    r = C.grade_row(sig(hold_days=2), bars([[101, 101.5, 100.5, 101], [101, 102, 100.5, 101.7], [0, 0, 0, 0]]))
    assert (r["status"], r["exit_price"], r["exit_date"]) == ("기간 만료", 101.7, "2025-03-04")
    # 신호일 당일 봉은 보지 않는다 (룩어헤드 없음)
    df = bars([[101, 108, 100, 107], [100, 100.5, 99.5, 100]], start="2025-02-28")
    assert C.grade_row(sig(), df) is None


def test_forward_returns_and_score(monkeypatch, tmp_path):
    idx = pd.bdate_range("2025-01-02", periods=30)
    px = pd.DataFrame({"Close": np.arange(100.0, 130.0)}, index=idx)
    spy = pd.DataFrame({"Close": np.linspace(400, 429, 30)}, index=idx)
    monkeypatch.setattr(C, "history", lambda t, period="2y": spy if t == "SPY" else px)
    monkeypatch.setitem(C.P, "forward", str(tmp_path / "forward.csv"))
    row = {"date": idx[3].date().isoformat(), "ticker": "AAA", "judgment": "Long", "close": 103.0}
    fw = C.update_forward([row])
    got = fw.iloc[0]
    for h in C.HORIZONS:
        want = round((px.Close.iloc[3 + h] / px.Close.iloc[3] - 1) * 100, 2) if 3 + h < 30 else np.nan
        assert (np.isnan(want) and pd.isna(got[f"ret_{h}d"])) or got[f"ret_{h}d"] == want
    sc = C.add_score(fw).iloc[0]
    assert sc.score == pytest.approx(sc.ret_10d - sc.spy_10d)
    short = C.add_score(fw.assign(judgment="Short")).iloc[0]
    assert short.score == pytest.approx(-(sc.ret_10d - sc.spy_10d))
    assert C.add_score(fw.assign(judgment="관망")).iloc[0].score == 0
