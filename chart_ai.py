"""
차트 분석 AI — 매일 장 마감 후 GitHub Actions에서 자동 실행

흐름
 1) yfinance로 일봉 수집 (tickers.txt + SPY/QQQ/VIX/섹터 ETF)
 2) 지표는 전부 파이썬이 계산 (AI가 숫자를 지어낼 여지를 없앰)
 3) Claude Haiku가 계산된 숫자 + '학습된 규칙'을 보고 판단
 4) 파이썬이 AI 답을 검증 (R:R 재계산, 손절폭·진입가 이상치, 실적일 충돌)
 5) results/chart_YYYY-MM-DD.xlsx 저장
 6) 채점: (a) 트레이드 플랜대로 가상매매  (b) 모든 판단의 5/10/20일 사후 수익률
 7) API 사용량·비용 기록
 8) 자기개선: 매주 금요일, 쌓인 성적을 보고 규칙을 수정 (성과가 나빠지면 자동 롤백)
"""
import json
import os
import sys
import threading
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf
from anthropic import Anthropic

import market_session   # 미국 거래일 회차 (실행 제어만, 전략과 무관)
import model_cutoff as MC   # 모델별 공식 채점 시작일 (학습 마감 이전 = 오염 구간)

# ───────── 설정 (여기만 바꾸면 됨) ─────────
MODEL = os.getenv("CHART_AI_MODEL", "claude-haiku-5-5")          # 매일 종목 분석
# 모델을 바꾸면 model_cutoff.OFFICIAL_FROM에 새 모델의 공식 채점 시작일이 있어야 실행됨
# (docs/평가기준_미래참조편향.md)
REVIEW_MODEL = os.getenv("REVIEW_MODEL", "claude-sonnet-5-5")    # 주 1회 규칙 개선
# 100만 토큰당 가격 USD (입력, 출력). 2026-10 Anthropic 가격표 기준(프롬프트 10만 토큰 이하)
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00)}
import corecfg
_K = corecfg.params('chart_ai')
MIN_RR = _K["MIN_RR"]  # 이 미만이면 강제로 관망
MAX_TICKERS = 40        # 비용 상한
TRIGGER_WINDOW = _K["TRIGGER_WINDOW"]  # 진입 트리거 유효 거래일
MAX_HOLD = _K["MAX_HOLD"]  # 가상매매 최대 보유 거래일
HORIZONS = (5, 10, 20)  # 사후 수익률 측정 기간
REVIEW_WEEKDAY = 4      # 금요일 데이터일 때 자기개선 실행
MIN_REVIEW_SAMPLES = _K["MIN_REVIEW_SAMPLES"]
ROLLBACK_MIN_SAMPLES = _K["ROLLBACK_MIN_SAMPLES"]  # 새 규칙 성과를 판단할 최소 표본
ROLLBACK_MARGIN = _K["ROLLBACK_MARGIN"]  # 판단점수가 이전 버전보다 이만큼(%p) 나쁘면 롤백
MAX_RULES = _K["MAX_RULES"]
# 낙폭 비교용 가상 포트폴리오
POSITION_WEIGHT = _K["POSITION_WEIGHT"]
GOAL_RET_GAP = _K["GOAL_RET_GAP"]
GOAL_MDD_RATIO = _K["GOAL_MDD_RATIO"]
# AI 답 검증 범위 (validate), 보고서 문구, 학습 규칙 머리말
RISK_ATR_MIN, RISK_ATR_MAX, ENTRY_ATR_MAX = _K["RISK_ATR_MIN"], _K["RISK_ATR_MAX"], _K["ENTRY_ATR_MAX"]
CAND_PLAN_NOTE = _K["CAND_PLAN_NOTE"]
LESSONS_TMPL = _K["LESSONS_TMPL"]

RESULTS = "results"
P = {k: os.path.join(RESULTS, v) for k, v in {
    "signals": "signals.csv", "forward": "forward.csv", "usage": "api_usage.csv",
    "lessons": "lessons.json", "changelog": "changelog.md", "scorecard": "scorecard.xlsx"}.items()}
ET = ZoneInfo("America/New_York")

SECTOR_ETF = {
    "Technology": "XLK", "Financial Services": "XLF", "Healthcare": "XLV",
    "Consumer Cyclical": "XLY", "Consumer Defensive": "XLP", "Energy": "XLE",
    "Industrials": "XLI", "Basic Materials": "XLB", "Utilities": "XLU",
    "Real Estate": "XLRE", "Communication Services": "XLC",
}
# 사후 분석·자기개선에 쓰는 핵심 지표
KEY_FEATS = ["rsi14", "rsi2", "rvol_today", "close_vs_sma50_pct", "close_vs_sma200_pct",
             "rs_vs_spy_20d_pct", "bb_width_pctile_120d", "from_52w_high_pct", "atr_pct"]


# ───────── 1. 데이터 ─────────
def load_tickers(path="tickers.txt"):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            t = line.split("#")[0].strip().upper()
            if t and t not in out:
                out.append(t)
    return out[:MAX_TICKERS]


_cache = {}


def history(ticker, period="2y"):
    if ticker in _cache:
        return _cache[ticker]
    try:
        df = yf.Ticker(ticker).history(period=period, auto_adjust=False)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    except Exception as e:
        print(f"[{ticker}] 데이터 실패: {e}")
        df = pd.DataFrame()
    _cache[ticker] = df
    return df


def ticker_meta(ticker):
    """섹터와 다음 실적일. 실패하면 None."""
    sector, earn = None, None
    tk = yf.Ticker(ticker)
    try:
        sector = (tk.info or {}).get("sector")
    except Exception:
        pass
    try:
        cal = tk.calendar
        ed = None
        if isinstance(cal, dict):
            ed = cal.get("Earnings Date")
        elif isinstance(cal, pd.DataFrame) and "Earnings Date" in cal.index:
            ed = cal.loc["Earnings Date"].iloc[0]
        if isinstance(ed, (list, tuple)):
            ed = ed[0] if ed else None
        if ed is not None:
            earn = pd.Timestamp(ed).date()
    except Exception:
        pass
    return sector, earn


# ───────── 2. 지표 (파이썬 계산) ─────────
def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(df, n=14):
    pc = df.Close.shift()
    tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def r2(x):
    try:
        x = float(x)
        return None if np.isnan(x) or np.isinf(x) else round(x, 2)
    except (TypeError, ValueError):
        return None


def pct(a, b):
    return r2((a / b - 1) * 100) if b else None


def features(df, spy):
    c, v = df.Close, df.Volume
    last = df.iloc[-1]
    f = {"date": df.index[-1].date().isoformat(), "close": r2(last.Close),
         "chg_1d_pct": pct(c.iloc[-1], c.iloc[-2]),
         "gap_today_pct": pct(last.Open, c.iloc[-2])}

    smas = {}
    for n in (10, 20, 50, 200):
        s = c.rolling(n).mean()
        smas[n] = s.iloc[-1]
        f[f"sma{n}"] = r2(s.iloc[-1])
        f[f"sma{n}_slope5d_pct"] = pct(s.iloc[-1], s.iloc[-6])
        f[f"close_vs_sma{n}_pct"] = pct(c.iloc[-1], s.iloc[-1])
    valid = {k: val for k, val in smas.items() if not np.isnan(val)}
    f["ma_order"] = " > ".join(f"SMA{k}" for k, _ in sorted(valid.items(), key=lambda kv: -kv[1]))

    r14, r2_ = rsi(c, 14), rsi(c, 2)
    f["rsi14"], f["rsi2"] = r2(r14.iloc[-1]), r2(r2_.iloc[-1])
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    hist = macd - sig
    f["macd"], f["macd_signal"], f["macd_hist"] = r2(macd.iloc[-1]), r2(sig.iloc[-1]), r2(hist.iloc[-1])
    f["macd_hist_rising"] = bool(hist.iloc[-1] > hist.iloc[-2])
    cross = np.sign(hist).diff().iloc[-5:]
    f["macd_cross_5d"] = "bull" if (cross > 0).any() else ("bear" if (cross < 0).any() else "none")

    # 단순 다이버전스: 20일 신고가인데 RSI는 직전 고점보다 5p 이상 낮음 (저점은 반대)
    hi20, lo20 = c.iloc[-21:-1].max(), c.iloc[-21:-1].min()
    div = "none"
    if c.iloc[-1] >= hi20 and r14.iloc[-1] < r14.iloc[-21:-1].max() - 5:
        div = "bearish"
    elif c.iloc[-1] <= lo20 and r14.iloc[-1] > r14.iloc[-21:-1].min() + 5:
        div = "bullish"
    f["rsi_divergence"] = div

    a = atr(df)
    f["atr14"], f["atr_pct"] = r2(a.iloc[-1]), r2(a.iloc[-1] / c.iloc[-1] * 100)
    m20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    width = (4 * sd20 / m20)
    f["bb_upper"], f["bb_lower"] = r2(m20.iloc[-1] + 2 * sd20.iloc[-1]), r2(m20.iloc[-1] - 2 * sd20.iloc[-1])
    f["bb_width_pctile_120d"] = r2((width.iloc[-120:] < width.iloc[-1]).mean() * 100)

    avg50 = v.iloc[-51:-1].mean()
    f["rvol_today"] = r2(v.iloc[-1] / avg50) if avg50 else None
    f["rvol_5d_avg"] = r2(v.iloc[-5:].mean() / avg50) if avg50 else None
    f["avg_dollar_vol_50d_musd"] = r2((c.iloc[-51:-1] * v.iloc[-51:-1]).mean() / 1e6)

    y = df.iloc[-252:]
    f["high_52w"], f["low_52w"] = r2(y.High.max()), r2(y.Low.min())
    f["from_52w_high_pct"] = pct(c.iloc[-1], y.High.max())
    f["from_52w_low_pct"] = pct(c.iloc[-1], y.Low.min())
    for n in (20, 60):
        w = df.iloc[-n - 1:-1]
        f[f"swing_high_{n}d"], f[f"swing_low_{n}d"] = r2(w.High.max()), r2(w.Low.min())

    # 거래량 집중 가격대(최근 60일, 대략적인 volume profile)
    w = df.iloc[-60:]
    bins = pd.cut(w.Close, 12)
    f["vol_poc_60d"] = r2(w.groupby(bins, observed=True).Volume.sum().idxmax().mid)

    wk = df.resample("W-FRI").agg({"Close": "last"}).dropna()
    f["weekly_close_vs_10w_pct"] = pct(wk.Close.iloc[-1], wk.Close.rolling(10).mean().iloc[-1])
    f["weekly_close_vs_40w_pct"] = pct(wk.Close.iloc[-1], wk.Close.rolling(40).mean().iloc[-1])
    f["weekly_rsi14"] = r2(rsi(wk.Close, 14).iloc[-1])

    s = spy.Close.reindex(df.index).ffill()
    for n in (20, 60):
        f[f"rs_vs_spy_{n}d_pct"] = r2((c.iloc[-1] / c.iloc[-n - 1] - s.iloc[-1] / s.iloc[-n - 1]) * 100)

    f["last_10_bars"] = [
        {"d": i.date().isoformat(), "o": r2(r.Open), "h": r2(r.High), "l": r2(r.Low), "c": r2(r.Close),
         "rvol": r2(r.Volume / avg50) if avg50 else None}
        for i, r in df.iloc[-10:].iterrows()
    ]
    return f


def market_context():
    out = {}
    for t in ("SPY", "QQQ", "IWM"):
        df = history(t)
        if df.empty:
            out[t] = "N/A"
            continue
        c = df.Close
        out[t] = {"close": r2(c.iloc[-1]), "date": df.index[-1].date().isoformat(),
                  "vs_sma20_pct": pct(c.iloc[-1], c.rolling(20).mean().iloc[-1]),
                  "vs_sma50_pct": pct(c.iloc[-1], c.rolling(50).mean().iloc[-1]),
                  "ret_20d_pct": pct(c.iloc[-1], c.iloc[-21])}
    vix = history("^VIX")
    out["VIX"] = r2(vix.Close.iloc[-1]) if not vix.empty else "N/A"
    return out


def sector_context(sector):
    etf = SECTOR_ETF.get(sector or "")
    if not etf:
        return {"sector": sector or "N/A", "etf": "N/A"}
    df, spy = history(etf), history("SPY")
    if df.empty:
        return {"sector": sector, "etf": etf, "rs_vs_spy_20d_pct": "N/A"}
    c, s = df.Close, spy.Close.reindex(df.index).ffill()
    return {"sector": sector, "etf": etf,
            "etf_vs_sma50_pct": pct(c.iloc[-1], c.rolling(50).mean().iloc[-1]),
            "rs_vs_spy_20d_pct": r2((c.iloc[-1] / c.iloc[-21] - s.iloc[-1] / s.iloc[-21]) * 100)}




# ───────── 3. API 호출 + 비용 기록 ─────────
client = None
USAGE = {}   # (kind, model) -> [calls, in_tokens, out_tokens]


_lock = threading.Lock()


def get_client():
    global client
    with _lock:
        client = client or Anthropic(max_retries=6)
    return client


def call_claude(kind, model, **kw):
    resp = get_client().messages.create(model=model, **kw)
    u = getattr(resp, "usage", None)
    with _lock:
        rec = USAGE.setdefault((kind, model), [0, 0, 0])
        rec[0] += 1
        rec[1] += getattr(u, "input_tokens", 0) or 0
        rec[2] += getattr(u, "output_tokens", 0) or 0
    return resp


def cost(model, tin, tout):
    pin, pout = PRICES.get(model, (np.nan, np.nan))
    return round(tin / 1e6 * pin + tout / 1e6 * pout, 4)


def save_usage(date):
    rows = [{"date": date, "kind": k, "model": m, "calls": c, "input_tokens": i,
             "output_tokens": o, "cost_usd": cost(m, i, o)} for (k, m), (c, i, o) in USAGE.items()]
    if not rows:
        return pd.DataFrame()
    old = pd.read_csv(P["usage"]) if os.path.exists(P["usage"]) else pd.DataFrame()
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(P["usage"], index=False)
    return pd.DataFrame(rows)


def tool_call(resp, name):
    for b in resp.content:
        if getattr(b, "type", "") == "tool_use" and getattr(b, "name", name) == name:
            return dict(b.input)
    text = "".join(getattr(b, "text", "") or "" for b in resp.content)
    if "{" in text:
        return json.loads(text[text.index("{"): text.rindex("}") + 1])
    raise ValueError(f"결과 없음 stop_reason={getattr(resp, 'stop_reason', '?')} 응답={text[:300]!r}")


NO_FORCED_TOOL = set()   # 도구 강제 지정을 지원하지 않는 모델 (예: Sonnet 5.5)


def ask_tool(kind, model, system, tool, content, max_tokens):
    """도구(tool)로 결과를 받는다. 모델이 강제 지정을 거부하면 auto로 바꿔 재시도."""
    msgs = [{"role": "user", "content": content}]
    for attempt in range(3):
        forced = model not in NO_FORCED_TOOL
        kw = {"tool_choice": {"type": "tool", "name": tool["name"]}} if forced else {}
        try:
            resp = call_claude(kind, model, max_tokens=max_tokens, system=system, tools=[tool],
                               messages=msgs, **kw)
        except Exception as e:
            if forced and "tool_choice" in str(e):
                NO_FORCED_TOOL.add(model)
                print(f"  {model}: 도구 강제 지정 미지원 → 자동 모드로 전환")
                continue
            raise
        try:
            return tool_call(resp, tool["name"]), resp
        except ValueError:
            if attempt == 2:
                raise
            msgs = [{"role": "user", "content": content + f"\n\n반드시 {tool['name']} 도구를 호출해서 제출하라."}]
    raise ValueError("도구 응답 없음")


# ───────── 4. 학습된 규칙 (자기개선 결과) ─────────
def load_lessons():
    if os.path.exists(P["lessons"]):
        with open(P["lessons"], encoding="utf-8") as f:
            return json.load(f)
    return {"version": 0, "updated": None, "rules": [], "history": []}


def save_lessons(L):
    with open(P["lessons"], "w", encoding="utf-8") as f:
        json.dump(L, f, ensure_ascii=False, indent=2)


def lessons_text(L):
    if not L["rules"]:
        return ""
    lines = "\n".join(f"- {r['rule']}  (근거: {r['evidence']})" for r in L["rules"])
    return LESSONS_TMPL.format(version=L['version'], lines=lines)


def changelog(text):
    with open(P["changelog"], "a", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n\n")


# ───────── 5. 종목 분석 ─────────
SYSTEM = corecfg.prompt("chart_ai.SYSTEM")

S = {"type": "string"}
N = {"type": ["number", "null"]}
TOOL = _K["TOOL"]


def ask_ai(payload, system, kind="daily"):
    """반환: (결과 dict 또는 None, 입력 토큰, 출력 토큰) — 재시도 토큰까지 합산"""
    msg = json.dumps(payload, ensure_ascii=False, default=str)
    tin = tout = 0
    for attempt in range(2):
        try:
            ai, resp = ask_tool(kind, MODEL, system, TOOL, msg, 3000)
            u = getattr(resp, "usage", None)
            tin += getattr(u, "input_tokens", 0) or 0
            tout += getattr(u, "output_tokens", 0) or 0
            return ai, tin, tout
        except Exception as e:
            print(f"  AI 응답 오류({attempt + 1}/2): {type(e).__name__}: {str(e)[:300]}")
    return None, tin, tout


def validate(ai, f, days_to_earn):
    warns = []
    j = ai.get("judgment", "관망")
    entry, stop, t1 = (r2(ai.get(k)) for k in ("entry", "stop", "target1"))
    close, a = f["close"], f["atr14"]
    rr = None
    if j in ("Long", "Short"):
        if None in (entry, stop, t1):
            warns.append("진입/손절/목표 누락 → 관망 처리")
            j = "관망"
        else:
            risk = (entry - stop) if j == "Long" else (stop - entry)
            reward = (t1 - entry) if j == "Long" else (entry - t1)
            if risk <= 0 or reward <= 0:
                warns.append("손절/목표 방향 오류 → 관망 처리")
                j = "관망"
            else:
                rr = r2(reward / risk)
                if a and not (RISK_ATR_MIN * a <= risk <= RISK_ATR_MAX * a):
                    warns.append(f"손절폭 {risk / a:.2f} ATR (정상 {RISK_ATR_MIN}~{RISK_ATR_MAX})")
                if a and abs(entry - close) > ENTRY_ATR_MAX * a:
                    warns.append(f"진입가가 종가에서 {abs(entry - close) / a:.2f} ATR 떨어짐")
                if rr < MIN_RR:
                    warns.append(f"R:R {rr} < {MIN_RR} → 관망 처리")
                    j = "관망"
    hold = ai.get("hold_days") or 0
    if days_to_earn is not None and days_to_earn <= max(int(hold), 5):
        warns.append(f"⚠ 실적 D-{days_to_earn} (보유기간 내)")
    return j, rr, warns


# ───────── 6. 채점 (a) 트레이드 플랜 가상매매 ─────────
SIG_COLS = ["signal_date", "ticker", "judgment", "setup", "confidence", "close", "entry", "stop",
            "target1", "rr", "hold_days", "lessons_ver", "source", "status", "entry_date", "fill",
            "exit_date", "exit_price", "R", "return_pct", "spy_return_pct", "model"]


def spy_ret(d0, d1):
    s = history("SPY").Close
    try:
        return r2((s.loc[pd.Timestamp(d1)] / s.loc[pd.Timestamp(d0)] - 1) * 100)
    except KeyError:
        return None


def grade_row(row, df):
    """신호 다음 날부터 진행. 갭은 시가 체결, 같은 날 손절·목표 동시 터치는 손절(보수적)."""
    after = df[df.index > pd.Timestamp(row.signal_date)]
    if after.empty:
        return None
    long = row.judgment == "Long"
    e, s, t = row.entry, row.stop, row.target1
    breakout = (e >= row.close) if long else (e <= row.close)
    fill, edate = None, None
    for i, (d, b) in enumerate(after.iterrows()):
        if fill is None:
            if i >= TRIGGER_WINDOW:
                return {"status": "미발동", "exit_date": d.date().isoformat()}
            if long and breakout and b.High >= e:
                fill = max(b.Open, e)
            elif long and not breakout and b.Low <= e:
                fill = min(b.Open, e)
            elif not long and breakout and b.Low <= e:
                fill = min(b.Open, e)
            elif not long and not breakout and b.High >= e:
                fill = max(b.Open, e)
            else:
                continue
            edate, start = d, i
        out = None
        if (b.Low <= s) if long else (b.High >= s):
            out = ("손절", min(b.Open, s) if long else max(b.Open, s))
        elif (b.High >= t) if long else (b.Low <= t):
            out = ("목표1 도달", max(b.Open, t) if long else min(b.Open, t))
        elif i - start + 1 >= min(int(row.hold_days) if pd.notna(row.hold_days) and row.hold_days > 0 else MAX_HOLD, MAX_HOLD):
            out = ("기간 만료", b.Close)
        if out:
            status, px = out
            sign = 1 if long else -1
            return {"status": status, "entry_date": edate.date().isoformat(), "fill": r2(fill),
                    "exit_date": d.date().isoformat(), "exit_price": r2(px),
                    "R": r2(sign * (px - fill) / abs(e - s)),
                    "return_pct": r2(sign * (px / fill - 1) * 100),
                    "spy_return_pct": spy_ret(edate, d)}
    return None


def update_signals(today_signals):
    log = pd.read_csv(P["signals"], dtype=object) if os.path.exists(P["signals"]) else pd.DataFrame()
    log = log.reindex(columns=SIG_COLS)
    for c in ("close", "entry", "stop", "target1", "rr", "hold_days"):
        log[c] = pd.to_numeric(log[c], errors="coerce")
    log["lessons_ver"] = pd.to_numeric(log.lessons_ver, errors="coerce").fillna(0).astype(int)
    for i, row in log[log.status == "진행중"].iterrows():
        res = grade_row(row, history(row.ticker))
        for k, v in (res or {}).items():
            log.at[i, k] = v
    new = pd.DataFrame(today_signals, columns=SIG_COLS)
    key = log.signal_date.astype(str) + log.ticker.astype(str)
    new = new[~(new.signal_date.astype(str) + new.ticker.astype(str)).isin(key)]
    log = pd.concat([log, new], ignore_index=True) if len(new) else log
    log.to_csv(P["signals"], index=False)
    return log


# ───────── 7. 채점 (b) 모든 판단의 사후 수익률 ─────────
FWD_COLS = (["date", "ticker", "judgment", "setup", "confidence", "close", "lessons_ver", "source", "spy_vs_sma50"]
            + KEY_FEATS + [f"ret_{h}d" for h in HORIZONS] + [f"spy_{h}d" for h in HORIZONS] + ["model"])


NUM_COLS = (["confidence", "close", "lessons_ver", "spy_vs_sma50"] + KEY_FEATS
            + [f"ret_{h}d" for h in HORIZONS] + [f"spy_{h}d" for h in HORIZONS])


def numeric(df):
    for c in NUM_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def update_forward(today_rows):
    fw = pd.read_csv(P["forward"]) if os.path.exists(P["forward"]) else pd.DataFrame(columns=FWD_COLS)
    fw = numeric(fw.reindex(columns=FWD_COLS))
    new = numeric(pd.DataFrame(today_rows).reindex(columns=FWD_COLS))
    if len(new):
        new = new[~(new.date.astype(str) + new.ticker).isin(fw.date.astype(str) + fw.ticker)]
        fw = pd.concat([fw, new], ignore_index=True)
    spy = history("SPY").Close
    for i, row in fw[fw[f"ret_{HORIZONS[-1]}d"].isna()].iterrows():
        c = history(row.ticker).Close
        d = pd.Timestamp(row.date)
        if d not in c.index or d not in spy.index:
            continue
        p, ps = c.index.get_loc(d), spy.index.get_loc(d)
        for h in HORIZONS:
            if p + h < len(c) and pd.isna(row[f"ret_{h}d"]):
                fw.at[i, f"ret_{h}d"] = r2((c.iloc[p + h] / c.iloc[p] - 1) * 100)
            if ps + h < len(spy) and pd.isna(row[f"spy_{h}d"]):
                fw.at[i, f"spy_{h}d"] = r2((spy.iloc[ps + h] / spy.iloc[ps] - 1) * 100)
    fw.to_csv(P["forward"], index=False)
    return fw


def add_score(fw):
    """판단점수 = 방향(Long +1, Short −1, 관망 0) × 10일 SPY 대비 초과수익률. 높을수록 좋은 판단."""
    fw = numeric(fw.copy())
    fw["source"] = fw["source"].fillna("live") if "source" in fw else "live"
    fw["excess_10d"] = fw.ret_10d - fw.spy_10d
    fw["dir"] = fw.judgment.map({"Long": 1, "Short": -1}).fillna(0)
    fw["score"] = fw.dir * fw.excess_10d
    return fw


def fwd_summary(fw, by):
    d = fw.dropna(subset=["ret_10d"])
    if d.empty:
        return pd.DataFrame()
    g = d.groupby(by, dropna=False)
    out = pd.DataFrame({
        "건수": g.size(),
        **{f"평균 {h}일 수익률%": g[f"ret_{h}d"].mean().round(2) for h in HORIZONS},
        "평균 10일 SPY 대비%p": g.excess_10d.mean().round(2),
        "10일 상승 비율%": g.ret_10d.apply(lambda x: round((x > 0).mean() * 100, 1)),
        "판단점수": g.score.mean().round(3)}).reset_index()
    return out


# ───────── 8. 자기개선 (주 1회) ─────────
REVIEW_SYSTEM = corecfg.prompt("chart_ai.REVIEW_SYSTEM")

REVIEW_TOOL = _K["REVIEW_TOOL"]


def bucket_table(d, feat, q=4):
    try:
        b = pd.qcut(d[feat], q, duplicates="drop")
    except (ValueError, TypeError):
        return None
    g = d.groupby([b, "judgment"], observed=True)
    t = pd.DataFrame({"n": g.size(), "excess_10d": g.excess_10d.mean().round(2)}).reset_index()
    t[feat] = t[feat].astype(str)
    return t.to_dict("records")


def version_scores(fw):
    d = fw.dropna(subset=["ret_10d"])
    return d.groupby("lessons_ver").agg(n=("score", "size"), score=("score", "mean")).round(3)


def maybe_rollback(L, fw, date):
    """현재 버전 성과가 이전 버전보다 확실히 나쁘면 이전 규칙으로 되돌린다."""
    if not L["history"]:
        return False
    vs = version_scores(fw)
    cur, prev = L["version"], L["history"][-1]["version"]
    if cur not in vs.index or prev not in vs.index:
        return False
    c, p = vs.loc[cur], vs.loc[prev]
    if c.n >= ROLLBACK_MIN_SAMPLES and p.n >= ROLLBACK_MIN_SAMPLES and c.score < p.score - ROLLBACK_MARGIN:
        old = L["history"].pop()
        L["history"].append({"version": cur, "rules": L["rules"]})
        L.update(version=cur + 1, updated=date, rules=old["rules"])
        save_lessons(L)
        changelog(f"## {date} · v{cur + 1} (자동 롤백)\n- v{cur} 판단점수 {c.score:.3f} (n={int(c.n)}) < "
                  f"v{prev} {p.score:.3f} (n={int(p.n)}) − {ROLLBACK_MARGIN} → v{prev} 규칙으로 복귀")
        print(f"자동 롤백: v{cur} → v{prev} 규칙 (새 번호 v{cur + 1})")
        return True
    return False


def review_payload(fw, sig, L):
    """리뷰 AI에게 줄 성적 요약. fw는 add_score를 거친 것."""
    d = fw.dropna(subset=["ret_10d"])
    done = sig[sig.status.isin(["손절", "목표1 도달", "기간 만료"])]
    missed = d[d.judgment == "관망"].nlargest(8, "excess_10d")
    worst = d[d.judgment != "관망"].nsmallest(8, "score")
    return {
        "current_rules": L["rules"], "current_version": L["version"],
        "version_scores": version_scores(fw).reset_index().to_dict("records"),
        "by_source(backtest=과거 재현, live=실전)": fwd_summary(d, ["source", "judgment"]).to_dict("records"),
        "by_judgment": fwd_summary(d, "judgment").to_dict("records"),
        "by_confidence": fwd_summary(d, "confidence").to_dict("records"),
        "by_setup": fwd_summary(d, "setup").to_dict("records"),
        "by_market": fwd_summary(d.assign(mkt=np.where(d.spy_vs_sma50 > 0, "SPY>SMA50", "SPY<SMA50")),
                                 "mkt").to_dict("records"),
        "feature_buckets": {f: bucket_table(d, f) for f in KEY_FEATS},
        "paper_trades": {"n": len(done), "win_rate": r2((pd.to_numeric(done.R) > 0).mean() * 100) if len(done) else None,
                         "avg_return_pct": r2(pd.to_numeric(done.return_pct).mean()) if len(done) else None},
        "drawdown_vs_spy": drawdown_table(equity_curve(done) if len(done) else None, len(done)).to_dict("records"),
        "missed_opportunities(관망인데 크게 오름)": missed[["date", "ticker", "excess_10d"] + KEY_FEATS].to_dict("records"),
        "worst_calls": worst[["date", "ticker", "judgment", "excess_10d"] + KEY_FEATS].to_dict("records"),
    }


def run_review(payload, kind="review"):
    """리뷰 AI 호출 → (decision, rules, memo). 실패 시 None"""
    try:
        rv, _ = ask_tool(kind, REVIEW_MODEL, REVIEW_SYSTEM, REVIEW_TOOL,
                         json.dumps(payload, ensure_ascii=False, default=str), 4000)
    except Exception as e:
        print(f"리뷰 AI 실패: {e}")
        return None
    rules = [{"rule": str(r["rule"])[:200], "evidence": str(r["evidence"])[:200]}
             for r in rv.get("rules", []) if r.get("rule") and r.get("evidence")][:MAX_RULES]
    return rv.get("decision"), rules, rv.get("memo", "")


def self_improve(fw, sig, date):
    # 공식 성적만 사용: 현재 모델로 만든 기록 + 학습 마감 이후 (docs/평가기준_미래참조편향.md)
    n0, s0 = len(fw), len(sig)
    fw, sig = MC.official(fw, "date", MODEL), MC.official(sig, "signal_date", MODEL)
    print(f"자기개선 표본: 사후수익률 {len(fw)}/{n0}건, 가상매매 {len(sig)}/{s0}건 "
          f"(오염 구간·다른 모델 기록 제외, {MODEL} 공식 시작일 {MC.official_from(MODEL)})")
    L = load_lessons()
    if maybe_rollback(L, fw, date):
        return
    n = len(fw.dropna(subset=["ret_10d"]))
    if n < MIN_REVIEW_SAMPLES:
        print(f"자기개선 대기: 10일 사후수익률 {n}/{MIN_REVIEW_SAMPLES}건")
        return
    out = run_review(review_payload(fw, sig, L))
    if out is None:
        return
    decision, rules, memo = out
    if decision != "change" or not rules or rules == L["rules"]:
        changelog(f"## {date} · v{L['version']} 유지\n{memo}")
        print("자기개선: 규칙 유지")
        return
    L["history"].append({"version": L["version"], "rules": L["rules"]})
    L.update(version=L["version"] + 1, updated=date, rules=rules)
    save_lessons(L)
    body = "\n".join(f"- {r['rule']} — {r['evidence']}" for r in rules)
    changelog(f"## {date} · v{L['version']} (표본 {n}건)\n**변경 요약**\n{memo}\n\n**현재 규칙**\n{body}")
    print(f"자기개선: v{L['version']} 규칙 적용")


# ───────── 9. 성적표 엑셀 ─────────
def style(ws, header=1):
    from openpyxl.styles import Alignment, Font, PatternFill
    ws.freeze_panes = f"A{header + 1}"
    for cell in ws[header]:
        cell.font = Font(name="Arial", bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F3864")
    for col in ws.columns:
        width = max(len(str(c.value or "")) for c in col[header - 1:50])
        ws.column_dimensions[col[0].column_letter].width = min(max(10, width * 1.2), 60)
        for c in col[header:]:
            c.font = Font(name="Arial")
            c.alignment = Alignment(wrap_text=width > 60, vertical="top")


def market_view(mkt, ver):
    """시장 시트용 표 + 분석 시트 맨 위 요약 한 줄"""
    rows, above50 = [], {}
    for t in ("SPY", "QQQ", "IWM"):
        m = mkt.get(t)
        if not isinstance(m, dict):
            rows.append({"구분": t, "상태": "N/A(확인 불가)"})
            continue
        v20, v50 = m.get("vs_sma20_pct"), m.get("vs_sma50_pct")
        above50[t] = v50 is not None and v50 > 0
        state = ("상승추세 (SMA20·50 위)" if v20 > 0 and v50 > 0 else
                 "하락추세 (SMA20·50 아래)" if v20 < 0 and v50 < 0 else "혼조")
        rows.append({"구분": t, "종가": m["close"], "기준일": m["date"], "SMA20 대비%": v20,
                     "SMA50 대비%": v50, "20일 수익률%": m.get("ret_20d_pct"), "상태": state})
    vix = mkt.get("VIX")
    vix_ok = isinstance(vix, (int, float))
    vix_state = ("N/A(확인 불가)" if not vix_ok else "낮음 (<15)" if vix < 15 else "보통 (15~20)" if vix < 20
                 else "높음 (20~30)" if vix < 30 else "매우 높음 (30+)")
    rows.append({"구분": "VIX", "종가": vix if vix_ok else None, "상태": vix_state})
    spy_up, qqq_up = above50.get("SPY"), above50.get("QQQ")
    if spy_up and qqq_up and vix_ok and vix < 20:
        verdict = "순풍"
        why = "SPY·QQQ 모두 SMA50 위, VIX 20 미만"
    elif spy_up is False and (qqq_up is False or (vix_ok and vix >= 20)):
        verdict = "역풍"
        why = "SPY가 SMA50 아래" + (", QQQ도 SMA50 아래" if qqq_up is False else "") + (
            ", VIX 20 이상" if vix_ok and vix >= 20 else "")
    else:
        verdict = "중립"
        why = "지수 간 방향이 엇갈림"
    rows.append({"구분": "종합 판정", "상태": f"{verdict} — {why}"})
    rows.append({"구분": "학습 규칙 버전", "상태": f"v{ver}"})

    def part(t):
        m = mkt.get(t)
        return f"{t} ${m['close']} (SMA50 {m['vs_sma50_pct']:+.2f}%)" if isinstance(m, dict) else f"{t} N/A"
    summary = (f"시장 {verdict}: " + " · ".join(part(t) for t in ("SPY", "QQQ", "IWM"))
               + (f" · VIX {vix}" if vix_ok else " · VIX N/A") + f"  |  학습 규칙 v{ver}")
    return pd.DataFrame(rows), summary


def equity_curve(done):
    """청산된 가상매매로 일별 포트폴리오 자산곡선을 만든다 (보유 중 평가손익까지 반영)."""
    d = done.dropna(subset=["entry_date", "exit_date", "fill", "exit_price"]).copy()
    if d.empty:
        return None
    spy = history("SPY").Close
    start, end = pd.Timestamp(d.entry_date.min()), pd.Timestamp(d.exit_date.max())
    dates = spy.index[(spy.index >= start) & (spy.index <= end)]
    if len(dates) == 0:
        return None
    rets = pd.DataFrame(np.nan, index=dates, columns=range(len(d)))
    for k, (_, row) in enumerate(d.iterrows()):
        c = history(row.ticker).Close.reindex(dates).ffill()
        e0, e1 = pd.Timestamp(row.entry_date), pd.Timestamp(row.exit_date)
        px = c.loc[e0:e1].copy()
        if px.empty:
            continue
        px.iloc[-1] = float(row.exit_price)
        prev = px.shift()
        prev.iloc[0] = float(row.fill)
        sign = 1 if row.judgment == "Long" else -1
        rets.loc[px.index, k] = sign * (px / prev - 1)
    n_open = rets.notna().sum(axis=1)
    w = np.minimum(POSITION_WEIGHT, 1 / n_open.replace(0, np.nan)).fillna(0)
    port = rets.fillna(0).sum(axis=1) * w
    exposure = (n_open * w).clip(upper=1)
    base = spy.index[spy.index < start]
    s0 = spy.loc[base[-1]] if len(base) else spy.loc[dates[0]]
    spy_r = spy.loc[dates] / pd.concat([pd.Series([s0]), spy.loc[dates].iloc[:-1]]).values - 1
    curve = pd.DataFrame({
        "전략 자산": (1 + port).cumprod(),
        "SPY 자산": (1 + spy_r).cumprod(),
        "SPY×평균노출 자산": (1 + spy_r * exposure.mean()).cumprod(),
        "보유 종목 수": n_open, "투자 비중%": (exposure * 100).round(1)})
    for col in ("전략", "SPY", "SPY×평균노출"):
        eq = curve[f"{col} 자산"]
        curve[f"{col} 낙폭%"] = ((eq / eq.cummax() - 1) * 100).round(2)
    curve.index = curve.index.date
    curve.index.name = "날짜"
    return curve


def drawdown_table(curve, n_trades):
    if curve is None:
        return pd.DataFrame({"구분": ["아직 청산된 가상매매 없음 — 첫 청산 후 계산"]})
    days = len(curve)
    rows = []
    for col, label in (("전략", "전략 (가상매매)"), ("SPY", "SPY 보유"),
                       ("SPY×평균노출", "SPY × 전략 평균 투자비중")):
        eq = curve[f"{col} 자산"]
        ret = (eq.iloc[-1] - 1) * 100
        mdd = curve[f"{col} 낙폭%"].min()
        vol = eq.pct_change().fillna(eq.iloc[0] - 1).std() * np.sqrt(252) * 100
        rows.append({"구분": label, "총수익률%": r2(ret), "최대 낙폭(MDD)%": r2(mdd),
                     "수익÷|MDD|": r2(ret / abs(mdd)) if mdd else None, "연환산 변동성%": r2(vol)})
    t = pd.DataFrame(rows)
    gap = t.at[0, "총수익률%"] - t.at[1, "총수익률%"]
    ratio = abs(t.at[0, "최대 낙폭(MDD)%"]) / abs(t.at[1, "최대 낙폭(MDD)%"]) if t.at[1, "최대 낙폭(MDD)%"] else None
    ok = gap >= GOAL_RET_GAP and ratio is not None and ratio <= GOAL_MDD_RATIO
    info = [
        {"구분": "기간", "총수익률%": f"{curve.index[0]} ~ {curve.index[-1]} ({days}거래일, 청산 {n_trades}건)"},
        {"구분": "평균 투자 비중%", "총수익률%": r2(curve["투자 비중%"].mean())},
        {"구분": "수익률 차이 (전략 − SPY)", "총수익률%": f"{gap:+.2f}%p"},
        {"구분": "낙폭 비율 (전략 MDD ÷ SPY MDD)", "총수익률%": f"{ratio:.2f}배" if ratio is not None else "N/A"},
        {"구분": "목표 판정", "총수익률%": ("달성" if ok else "미달") + f" (기준: 수익 차이 ≥ {GOAL_RET_GAP}%p, "
                                                             f"낙폭 비율 ≤ {GOAL_MDD_RATIO}배)"
                                       + (" · 표본 20건 미만이라 참고만" if n_trades < 20 else "")},
    ]
    return pd.concat([t, pd.DataFrame([{}]), pd.DataFrame(info)], ignore_index=True)


def add_curve_chart(ws, n, curve):
    from openpyxl.chart import LineChart, Reference
    lo = min(curve["전략 자산"].min(), curve["SPY 자산"].min())
    for cols, title, anchor, ytitle in (((2, 4), "자산곡선 (시작=1)", "M2", "자산"),
                                         ((7, 9), "낙폭 % (전략 vs SPY)", "M20", "%")):
        ch = LineChart()
        ch.title, ch.y_axis.title, ch.height, ch.width = title, ytitle, 8, 18
        ch.x_axis.delete = ch.y_axis.delete = False
        ch.x_axis.tickLblPos = "low"
        if cols[0] == 2:
            ch.y_axis.scaling.min = float(np.floor(lo * 20) / 20)
        for c in range(cols[0], cols[1] + 1):
            if c in (3, 8):   # SPY×평균노출 계열은 표에만
                continue
            ch.add_data(Reference(ws, min_col=c, min_row=1, max_row=n + 1), titles_from_data=True)
        ch.set_categories(Reference(ws, min_col=1, min_row=2, max_row=n + 1))
        ws.add_chart(ch, anchor)


CAND_LOG = os.path.join(RESULTS, "candidates.csv")
CAND_DONE = ["손절", "목표 도달", "기간 만료"]


def candidates_today(data_date):
    """scan.py가 오늘 찾은 조건 후보 (AI 통과 → 거름 → 미검토 순)"""
    if not os.path.exists(CAND_LOG):
        return pd.DataFrame({"안내": ["조건 후보 기록 없음 (scan.py 실행 전)"]})
    c = pd.read_csv(CAND_LOG)
    c = c[c.date.astype(str) == data_date.isoformat()]
    if c.empty:
        return pd.DataFrame({"안내": ["오늘 조건을 충족한 종목 없음"]})
    order = {"통과": 0, "거름": 1}
    c = c.assign(_o=c.ai_filter.map(order).fillna(2)).sort_values(["_o", "condition", "rank"])
    out = pd.DataFrame({
        "AI 필터": c.ai_filter, "시장 국면": c.get("market_regime"), "조건": c.condition_name, "조건 내 순위": c["rank"], "티커": c.ticker,
        "종가": c.close, "참고 손절": c.stop_ref, "참고 목표": c.target_ref,
        "실적일": c.earnings, "AI 10일 SPY 초과 확률%": c.ai_p_up, "AI 사유": c.ai_reason, "API 비용$": c.api_cost})
    out["매매 계획"] = CAND_PLAN_NOTE
    return out


def condition_scorecard():
    """조건만 vs 조건 + AI 필터 성과 비교"""
    if not os.path.exists(CAND_LOG):
        return pd.DataFrame({"구분": ["조건 후보 기록 없음"]})
    c = pd.read_csv(CAND_LOG)
    d = c[c.status.isin(CAND_DONE)].copy()
    if d.empty:
        return pd.DataFrame({"구분": [f"아직 청산된 조건 후보 없음 (진행 중 {int((c.status == '진행중').sum())}건)"]})
    for col in ("R", "return_pct", "spy_return_pct", "univ_return_pct", "ai_p_up"):
        d[col] = pd.to_numeric(d[col], errors="coerce")

    def summ(g, cond, grp):
        return {"조건": cond, "그룹": grp, "건수": len(g), "승률%": r2((g.return_pct > 0).mean() * 100),
                "평균 수익률%": r2(g.return_pct.mean()), "평균 R": r2(g.R.mean()),
                "같은기간 SPY%": r2(g.spy_return_pct.mean()), "같은기간 유니버스%": r2(g.univ_return_pct.mean()),
                "유니버스 대비%p": r2((g.return_pct - g.univ_return_pct).mean()),
                "SPY 대비%p": r2((g.return_pct - g.spy_return_pct).mean())}
    rows = []
    for cond, g in [("전체", d)] + list(d.groupby("condition_name")):
        rows.append(summ(g, cond, "조건만 (전체)"))
        for grp in ("통과", "거름"):
            sub = g[g.ai_filter == grp]
            if len(sub):
                rows.append(summ(sub, cond, f"AI {grp}"))
    p = d.dropna(subset=["ai_p_up"])
    if len(p):
        p["구간"] = pd.cut(p.ai_p_up, [-1, 40, 60, 100], labels=["AI 확률 ≤40%", "41~60%", "61%+"])
        for b, g in p.groupby("구간", observed=True):
            r = summ(g, "AI 확률 보정", str(b))
            r["실제 SPY 초과 비율%"] = r2(((g.return_pct - g.spy_return_pct) > 0).mean() * 100)
            rows.append(r)
    return pd.DataFrame(rows)


def write_scorecard(sig, fw):
    done = sig[sig.status.isin(["손절", "목표1 도달", "기간 만료"])].copy()
    for c in ("R", "return_pct", "spy_return_pct"):
        done[c] = pd.to_numeric(done[c], errors="coerce")
    if len(done):
        held = (pd.to_datetime(done.exit_date) - pd.to_datetime(done.entry_date)).dt.days

        def summ(g, label):
            return {"구분": label, "건수": len(g), "승률%": r2((g.R > 0).mean() * 100),
                    "평균 수익률%": r2(g.return_pct.mean()), "중앙값 수익률%": r2(g.return_pct.median()),
                    "같은 기간 SPY 평균%": r2(g.spy_return_pct.mean()),
                    "SPY 대비 초과%p": r2(g.return_pct.mean() - g.spy_return_pct.mean()),
                    "평균 R": r2(g.R.mean()), "최대 손실%": r2(g.return_pct.min()),
                    "평균 보유일(달력)": r2(held.loc[g.index].mean())}
        rows = [summ(done, "전체")]
        done["source"] = done["source"].fillna("live")
        for key in ("source", "judgment", "setup", "confidence", "lessons_ver"):
            rows += [summ(g, f"{key}={v}") for v, g in done.groupby(key)]
        paper = pd.DataFrame(rows)
    else:
        paper = pd.DataFrame({"구분": ["아직 청산된 가상매매 없음 (Long/Short 신호가 나오고 진입·청산돼야 집계)"]})
    counts = sig.status.value_counts().rename_axis("상태").reset_index(name="건수")
    curve = equity_curve(done) if len(done) else None
    dd = drawdown_table(curve, len(done))

    fw = add_score(fw)
    by_j = fwd_summary(fw, ["source", "judgment"])
    by_v = fwd_summary(fw, "lessons_ver")
    usage = pd.read_csv(P["usage"]) if os.path.exists(P["usage"]) else pd.DataFrame()
    if len(usage):
        month = usage.date.astype(str).str[:7]
        paper["누적 API 비용$"] = [round(usage.cost_usd.sum(), 4)] + [None] * (len(paper) - 1)
        paper["이번 달 API 비용$"] = [round(usage[month == month.max()].cost_usd.sum(), 4)] + [None] * (len(paper) - 1)
    L = load_lessons()
    rules = pd.DataFrame(L["rules"]) if L["rules"] else pd.DataFrame({"rule": ["아직 학습된 규칙 없음"]})
    rules.insert(0, "version", L["version"])

    with pd.ExcelWriter(P["scorecard"], engine="openpyxl") as w:
        condition_scorecard().to_excel(w, sheet_name="조건 성과", index=False)
        paper.to_excel(w, sheet_name="가상매매 요약", index=False)
        dd.to_excel(w, sheet_name="낙폭 비교 (vs SPY)", index=False)
        if curve is not None:
            cols = ["전략 자산", "SPY×평균노출 자산", "SPY 자산", "보유 종목 수", "투자 비중%",
                    "전략 낙폭%", "SPY×평균노출 낙폭%", "SPY 낙폭%"]
            curve[cols].round(4).to_excel(w, sheet_name="수익곡선")
        (by_j if len(by_j) else pd.DataFrame({"구분": ["10일 경과한 판단 없음"]})).to_excel(
            w, sheet_name="판단별 사후수익률", index=False)
        (by_v if len(by_v) else pd.DataFrame({"구분": ["데이터 없음"]})).to_excel(
            w, sheet_name="규칙 버전별 성과", index=False)
        rules.to_excel(w, sheet_name="현재 학습 규칙", index=False)
        counts.to_excel(w, sheet_name="가상매매 상태", index=False)
        sig.sort_values("signal_date", ascending=False).to_excel(w, sheet_name="가상매매 상세", index=False)
        fw.sort_values("date", ascending=False).to_excel(w, sheet_name="사후수익률 상세", index=False)
        for ws in w.book.worksheets:
            style(ws)
        if curve is not None:
            add_curve_chart(w.book["수익곡선"], len(curve), curve)


# ───────── 10. 메인 ─────────
def main():
    MC.official_from(MODEL)   # 기준 날짜가 없는 모델이면 여기서 멈춤
    os.makedirs(RESULTS, exist_ok=True)
    spy = history("SPY")
    if spy.empty:
        sys.exit("SPY 데이터 실패 — 종료")
    data_date = spy.index[-1].date()
    today_et = datetime.now(ET).date()
    manual = os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch" or os.getenv("FORCE") == "1"
    target = os.getenv("TARGET_SESSION", "")   # 게이트가 정한 회차(미국 거래일). 없으면 예전 판정
    if target and market_session.too_late(target, datetime.now(ET)):
        print(f"회차 {target} 분석 시작이 다음 장 시작에 너무 가까움 — 건너뜀 (지난 판단 소급 금지)")
        market_session.mark("not_ready")
        return
    if not market_session.should_process(data_date, today_et, manual, target):
        if target:
            print(f"회차 {target} 자료 미준비(최신 {data_date}) — 건너뜀")
            market_session.mark("not_ready")
        else:
            print(f"오늘({today_et})은 휴장일이거나 데이터 미반영(최신 {data_date}) — 건너뜀")
        return

    L = load_lessons()
    system = SYSTEM + lessons_text(L)
    mkt = market_context()
    spy_vs50 = mkt["SPY"]["vs_sma50_pct"] if isinstance(mkt.get("SPY"), dict) else None
    rows, raw, signals, fwd_rows = [], [], [], []
    tickers = load_tickers()
    print(f"분석 대상 {len(tickers)}개, 데이터 기준일 {data_date}, 학습 규칙 v{L['version']}({len(L['rules'])}개)")
    for t in tickers:
        df = history(t)
        if len(df) < 210:
            rows.append({"티커": t, "판단": "N/A", "경고": "데이터 부족(200일 미만) 또는 수집 실패"})
            continue
        f = features(df, spy)
        stale = (pd.Timestamp(data_date) - pd.Timestamp(f["date"])).days >= 2
        sector, earn = ticker_meta(t)
        upcoming = earn is not None and earn >= data_date
        dte = int(np.busday_count(data_date, earn)) if upcoming else None
        payload = {"ticker": t, "indicators": f, "market": mkt, "sector": sector_context(sector),
                   "next_earnings": earn.isoformat() if upcoming else "N/A(확인 불가)",
                   "days_to_earnings": dte if upcoming else "N/A"}
        if earn is not None and not upcoming:
            payload["recent_earnings"] = f"{earn.isoformat()} ({int(np.busday_count(earn, data_date))}거래일 전 발표 완료)"
        print(f"  {t} 분석 중…")
        ai, tin, tout = ask_ai(payload, system)
        api_cols = {"API 토큰(입력/출력)": f"{tin:,} / {tout:,}", "API 비용$": cost(MODEL, tin, tout)}
        if ai is None:
            rows.append({"티커": t, "판단": "N/A", "경고": "AI 응답 실패", **api_cols})
            continue
        j, rr, warns = validate(ai, f, dte)
        if stale:
            warns.insert(0, f"⚠ 데이터 오래됨({f['date']})")
        earn_txt = earn.isoformat() if upcoming else (f"최근 발표 {earn.isoformat()}" if earn else "N/A")
        rows.append({
            "티커": t, "기준일": f["date"], "섹터": sector or "N/A", "종가": f["close"],
            "등락%": f["chg_1d_pct"], "판단": j, "AI원판단": ai.get("judgment"), "셋업": ai.get("setup"),
            "확신도": ai.get("confidence"), "진입": r2(ai.get("entry")), "진입 트리거": ai.get("entry_trigger"),
            "손절": r2(ai.get("stop")), "1차목표": r2(ai.get("target1")), "2차목표": r2(ai.get("target2")),
            "R:R(재계산)": rr, "보유일": ai.get("hold_days"), "실적일": earn_txt,
            "경고": " / ".join(warns), "근거": ai.get("thesis"), "추세": ai.get("trend"),
            "지지·저항": ai.get("levels"), "모멘텀": ai.get("momentum"), "거래량": ai.get("volume"),
            "반대 논리": ai.get("counter_case"), "무효 조건": ai.get("invalidation"),
            "약한 근거": ai.get("weakest_point"), "실적 시나리오": ai.get("earnings_note"), **api_cols,
        })
        raw.append({"ticker": t, **{k: v for k, v in f.items() if k != "last_10_bars"}})
        fwd_rows.append({"date": f["date"], "ticker": t, "judgment": j, "setup": ai.get("setup"), "source": "live",
                         "model": MODEL,
                         "confidence": ai.get("confidence"), "close": f["close"], "lessons_ver": L["version"],
                         "spy_vs_sma50": spy_vs50, **{k: f.get(k) for k in KEY_FEATS}})
        if j in ("Long", "Short"):
            signals.append({"signal_date": f["date"], "ticker": t, "judgment": j, "setup": ai.get("setup"), "source": "live",
                            "model": MODEL,
                            "confidence": ai.get("confidence"), "close": f["close"],
                            "entry": r2(ai.get("entry")), "stop": r2(ai.get("stop")),
                            "target1": r2(ai.get("target1")), "rr": rr, "hold_days": ai.get("hold_days"),
                            "lessons_ver": L["version"], "status": "진행중"})

    # 채점·자기개선 (자기개선 API 비용도 오늘 기록에 포함되도록 비용 저장 전에 실행)
    sig = update_signals(signals)
    fw = update_forward(fwd_rows)
    if pd.Timestamp(data_date).weekday() == REVIEW_WEEKDAY or os.getenv("FORCE_REVIEW") == "1":
        self_improve(add_score(fw), sig, data_date.isoformat())
    today_usage = save_usage(data_date.isoformat())
    write_scorecard(sig, fw)

    res = pd.DataFrame(rows)
    if "확신도" not in res.columns:
        res["확신도"] = np.nan
    res["_o"] = res["판단"].map({"Long": 0, "Short": 1, "관망": 2}).fillna(3)
    res = res.sort_values(["_o", "확신도"], ascending=[True, False]).drop(columns="_o")
    mkt_df, mkt_summary = market_view(mkt, load_lessons()["version"])
    # 분석 시트 맨 아래에 API 비용 합계 행
    tail = []
    allu = pd.read_csv(P["usage"]) if os.path.exists(P["usage"]) else pd.DataFrame()
    today_all = allu[allu.date.astype(str) == data_date.isoformat()] if len(allu) else allu
    labels = {"daily": "합계: 관심 종목 분석", "review": "합계: 주간 자기개선", "filter": "합계: 조건 후보 AI 필터"}
    if len(today_all):
        g = today_all.groupby(["kind", "model"], as_index=False)[
            ["calls", "input_tokens", "output_tokens", "cost_usd"]].sum()
        for r in g.itertuples():
            tail.append({"티커": labels.get(r.kind, f"합계: {r.kind}"), "판단": f"{r.model} {r.calls}회",
                         "API 토큰(입력/출력)": f"{r.input_tokens:,} / {r.output_tokens:,}",
                         "API 비용$": round(r.cost_usd, 4)})
        month = str(data_date)[:7]
        tail.append({"티커": "오늘 총 비용", "API 비용$": round(today_all.cost_usd.sum(), 4)})
        tail.append({"티커": f"{month} 누적 비용",
                     "API 비용$": round(allu[allu.date.astype(str).str[:7] == month].cost_usd.sum(), 4)})
    if tail:
        res = pd.concat([res, pd.DataFrame([{}]), pd.DataFrame(tail)], ignore_index=True)
    path = os.path.join(RESULTS, f"chart_{data_date.isoformat()}.xlsx")
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        res.to_excel(w, sheet_name="분석", index=False, startrow=2)
        candidates_today(data_date).to_excel(w, sheet_name="조건 후보", index=False)
        mkt_df.to_excel(w, sheet_name="시장", index=False)
        pd.DataFrame(raw).to_excel(w, sheet_name="지표 원데이터", index=False)
        for ws in w.book.worksheets:
            style(ws, header=3 if ws.title == "분석" else 1)
        from openpyxl.styles import Font
        ws = w.book["분석"]
        ws["A1"] = mkt_summary
        ws["A1"].font = Font(name="Arial", bold=True, size=12)
    print(f"저장: {path} | 신호 {len(signals)}개")
    if not any(r.get("판단") in ("Long", "Short", "관망") for r in rows):
        sys.exit("⚠ 모든 종목에서 AI 응답 실패 — 위 로그의 'AI 응답' 줄을 확인하세요")


if __name__ == "__main__":
    main()
