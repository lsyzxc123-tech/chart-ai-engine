"""
차트 조건(규칙) — 조건 백테스트(rule_backtest.py)와 매일 스캔(scan.py)이 같은 정의를 쓴다.
조건은 AI가 아니라 숫자 규칙. 진입·손절·목표·보유기간도 기계적으로 정한다.
"""
import io
import os
import time

import numpy as np
import pandas as pd
import yfinance as yf

# ───────── 매매 규칙 (모든 조건 공통) ─────────
import corecfg
_K = corecfg.params('conditions')
STOP_ATR = _K["STOP_ATR"]
TARGET_R = _K["TARGET_R"]
MAX_HOLD = _K["MAX_HOLD"]  # 최대 보유 거래일
MIN_PRICE = _K["MIN_PRICE"]
MIN_DOLLAR_VOL = _K["MIN_DOLLAR_VOL"]
STALE_SIGNAL_DAYS = 10  # 마지막 신호가 마지막 데이터일보다 이만큼(거래일) 이상 앞서 끝나면 경고

CONDITIONS = _K["CONDITIONS"]
# ───────── 시장 국면 필터 (신규 진입만 막음, 보유 중인 건 원래 규칙대로 청산) ─────────
VIX_MAX = _K["VIX_MAX"]
REGIMES = _K["REGIMES"]


def regime_masks(spy_close, vix_close, index):
    """{국면 필터: 날짜별 진입 허용 여부(bool Series)}"""
    spy = spy_close.reindex(index).ffill()
    vix = vix_close.reindex(index).ffill()
    above = spy > spy.rolling(200).mean()
    return {"none": pd.Series(True, index=index), "spy200": above, "spy200_vix": above & (vix < VIX_MAX)}


# ───────── 시장 국면 분류 (성과를 나눠 보는 용도, 진입 규칙 아님) — 정의: docs/국면별_성과_기준.md ─────────
MARKET = {"up": "상승", "side": "횡보", "down": "하락", "na": "판단 불가"}
MARKET_MA, MARKET_LOOKBACK, MARKET_BAND = _K["MARKET_MA"], _K["MARKET_LOOKBACK"], _K["MARKET_BAND"]


def market_regime(spy_close, index):
    """날짜별 국면 코드(그날 종가 기준). 상승·하락·횡보 기준 수치는 비공개 설정에 있다."""
    spy = spy_close.reindex(index).ffill()
    ma, mom = spy.rolling(MARKET_MA).mean(), spy / spy.shift(MARKET_LOOKBACK) - 1
    out = pd.Series("side", index=index)
    out[(spy > ma) & (mom >= MARKET_BAND)] = "up"
    out[(spy < ma) & (mom <= -MARKET_BAND)] = "down"
    out[ma.isna() | mom.isna()] = "na"
    return out


def apply_regime(sigs, mask):
    m = mask.values[:, None]
    return {k: (sig & m, score) for k, (sig, score) in sigs.items()}


PLAN_TEXT = _K["PLAN_TEXT"]
# 조건별 문턱값 (signals 에서 씀)
PULLBACK_RSI2_MAX = _K["PULLBACK_RSI2_MAX"]
RS_RANK_MAX = _K["RS_RANK_MAX"]
BBW_PCT_MAX = _K["BBW_PCT_MAX"]
RVOL_MIN = _K["RVOL_MIN"]


# ───────── 유니버스 (S&P 500) ─────────
UNIVERSE_FILE = os.path.join("results", "universe_sp500.txt")


def get_sp500(max_age_days=7):
    """위키백과에서 S&P 500 구성 종목을 받아 캐시. 실패하면 캐시 → 없으면 빈 목록."""
    fresh = os.path.exists(UNIVERSE_FILE) and (time.time() - os.path.getmtime(UNIVERSE_FILE)) < max_age_days * 86400
    if not fresh:
        try:
            import requests
            html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                                headers={"User-Agent": "Mozilla/5.0 (chart-ai research)"}, timeout=30).text
            t = pd.read_html(io.StringIO(html))[0]
            syms = sorted({str(s).strip().replace(".", "-") for s in t["Symbol"]})
            if len(syms) > 400:
                os.makedirs(os.path.dirname(UNIVERSE_FILE), exist_ok=True)
                with open(UNIVERSE_FILE, "w") as f:
                    f.write("\n".join(syms))
        except Exception as e:
            print(f"S&P 500 목록 갱신 실패(캐시 사용): {e}")
    if os.path.exists(UNIVERSE_FILE):
        return [s for s in open(UNIVERSE_FILE).read().split() if s]
    return []


# ───────── 데이터 패널 (날짜 × 종목) ─────────
def download(tickers, start, auto_adjust, chunk=100):
    """yfinance로 일봉을 받아 {Open, High, Low, Close, Volume: DataFrame(날짜×종목)} 반환"""
    parts = []
    tickers = list(dict.fromkeys(tickers))
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        for attempt in range(3):
            try:
                df = yf.download(part, start=start, auto_adjust=auto_adjust, group_by="column",
                                 threads=True, progress=False)
                if df is not None and len(df):
                    parts.append(df)
                    break
            except Exception as e:
                print(f"  다운로드 재시도 {attempt + 1}: {e}")
                time.sleep(5)
        print(f"  다운로드 {min(i + chunk, len(tickers))}/{len(tickers)}")
    raw = pd.concat(parts, axis=1)
    raw.index = pd.to_datetime(raw.index).tz_localize(None).normalize()
    out = {}
    for k in ("Open", "High", "Low", "Close", "Volume"):
        p = raw[k]
        if isinstance(p, pd.Series):
            p = p.to_frame(tickers[0])
        out[k] = p.loc[:, ~p.columns.duplicated()].sort_index()
    good = out["Close"].columns[out["Close"].notna().sum() > 260]
    out = {k: v[good] for k, v in out.items()}
    # 휴장일 행 제거: ^VIX 같은 지수는 미국 증시 휴장일(예: 2026-05-25)에도 값이 있어, 합치면 모든 종목이 빈 행이 생긴다.
    # 그 빈 행이 rolling 창에 들어가면 SMA200·BB폭 등이 그 뒤 몇 달간 NaN → 신호가 사라짐. 종목이 하나도 없는 날은 지운다.
    stocks = [c for c in out["Close"].columns if not str(c).startswith("^")]
    if stocks:
        empty = out["Close"][stocks].isna().all(axis=1)
        if empty.any():
            print(f"  휴장일 행 {int(empty.sum())}개 제거 (종목 데이터 없음, 지수만 있음): "
                  + ", ".join(d.date().isoformat() for d in out["Close"].index[empty][-10:]))
            out = {k: v[~empty] for k, v in out.items()}
    return out


def ticker_frame(P, t):
    return pd.DataFrame({k: P[k][t] for k in ("Open", "High", "Low", "Close", "Volume")}).dropna()


# ───────── 지표 (전 종목 한 번에) ─────────
def _rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)   # 하락 평균 0 → 100, 둘 다 0 → 빈 값


def indicators(P, spy_close):
    O, H, L, C, V = (P[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    ind = {"sma50": C.rolling(50).mean(), "sma200": C.rolling(200).mean()}
    ind["sma50_slope5"] = ind["sma50"] / ind["sma50"].shift(5) - 1
    ind["rsi2"] = _rsi(C, 2)
    pc = C.shift(1)
    tr = np.fmax(np.fmax((H - L).values, (H - pc).abs().values), (L - pc).abs().values)
    ind["atr"] = pd.DataFrame(tr, index=C.index, columns=C.columns).ewm(alpha=1 / 14, adjust=False).mean()
    m20, sd20 = C.rolling(20).mean(), C.rolling(20).std()
    ind["bbw_pct"] = (4 * sd20 / m20).rolling(120).rank(pct=True)
    ind["rvol"] = V / V.shift(1).rolling(50).mean()
    ind["hi20_prev"] = H.shift(1).rolling(20).max()
    spy = spy_close.reindex(C.index).ffill()
    rs20 = C.pct_change(20, fill_method=None).sub(spy.pct_change(20), axis=0)
    ind["rs_rank"] = rs20.rank(axis=1, pct=True)
    ind["liquid"] = (C >= MIN_PRICE) & ((C * V).rolling(50).mean() >= MIN_DOLLAR_VOL)
    return ind


def signals(ind, C):
    """{조건: (신호 DataFrame(bool), 점수 DataFrame — 높을수록 우선)}"""
    up = (C > ind["sma200"]) & ind["liquid"]
    return {
        "pullback": (up & (ind["sma50_slope5"] > 0) & (ind["rsi2"] < PULLBACK_RSI2_MAX), -ind["rsi2"]),
        "rs_rebound": (up & (ind["rs_rank"] <= RS_RANK_MAX), -ind["rs_rank"]),
        "squeeze_breakout": (ind["liquid"] & (ind["bbw_pct"].shift(1) <= BBW_PCT_MAX) & (C > ind["hi20_prev"])
                             & (ind["rvol"] >= RVOL_MIN), ind["rvol"]),
    }


def signal_freshness(sigs, dates, max_gap=STALE_SIGNAL_DAYS):
    """마지막 신호일(모든 조건 합쳐서)과 마지막 데이터일 사이 거래일 수 → (마지막 신호일, 간격, 경고 문구 또는 None).
    정상이면 매일 S&P 500 어딘가에서 신호가 나오므로, 간격이 크면 데이터·지표 계산 문제일 가능성이 높다."""
    any_sig = pd.concat([s.any(axis=1) for s, _ in sigs.values()], axis=1).any(axis=1)
    hit = any_sig.index[any_sig.values]
    last = hit.max() if len(hit) else None
    gap = (len(dates) - 1 - dates.get_loc(last)) if last is not None else len(dates)
    msg = None
    if gap >= max_gap:
        msg = (f"신호가 {last.date() if last is not None else '없음'}에서 끝남 — 마지막 데이터일 {dates[-1].date()}보다 "
               f"{gap}거래일 앞섬 (기준 {max_gap}). 데이터 빈 행·지표 NaN 확인 필요")
    return last, gap, msg


# ───────── 매매 시뮬레이션 ─────────
def simulate_one(o, h, l, c, atr_s, s):
    """신호일 s(인덱스) → 다음날 시가 진입. 끝났으면 dict, 아직 진행 중이면 None.
    만기 거래일 종가가 비면 그 뒤 첫 유효 종가 날에 같은 순서(손절·목표·만료)로 판정.
    갭으로 손절/목표를 넘으면 시가 체결, 같은 날 둘 다 닿으면 손절(보수적)."""
    n, e = len(c), s + 1
    if e >= n or not np.isfinite(o[e]) or not np.isfinite(atr_s) or atr_s <= 0:
        return None
    fill = o[e]
    risk = STOP_ATR * atr_s
    stop, tgt = fill - risk, fill + TARGET_R * risk
    for k in range(e, n):
        if not np.isfinite(c[k]):
            continue
        if k > e and o[k] <= stop:
            px, st = o[k], "손절"
        elif k > e and o[k] >= tgt:
            px, st = o[k], "목표 도달"
        elif l[k] <= stop:
            px, st = stop, "손절"
        elif h[k] >= tgt:
            px, st = tgt, "목표 도달"
        elif k >= e + MAX_HOLD - 1:            # 만기일 종가가 비면 다음 유효 종가에 청산
            px, st = c[k], "기간 만료"
        else:
            continue
        return {"e": e, "x": k, "fill": fill, "exit_price": px, "status": st,
                "R": (px - fill) / risk, "ret": px / fill - 1}
    return None


def bench(P, e, x, spy_o, spy_c):
    """같은 기간(진입일 시가→청산일 종가) SPY와 유니버스 동일가중 평균 수익률"""
    spy_r = spy_c[x] / spy_o[e] - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        r = P["Close"].values[x] / P["Open"].values[e] - 1
    r = r[np.isfinite(r)]
    return spy_r, (r.mean() if len(r) else np.nan)
