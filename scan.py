"""
매일 조건 스캔 — chart_ai.py보다 먼저 실행된다.
 1) S&P 500 + 관심 종목에서 조건(conditions.py) 충족 종목을 찾음 (AI 미사용)
 2) 조건별 상위 N개만 AI(Haiku)에게 '거를 이유가 있나'를 물음 → 통과 / 거름
 3) results/candidates.csv 에 기록하고, 이전 후보들을 실제 가격으로 채점
    (AI가 거른 후보도 똑같이 채점해서 '조건만' vs '조건 + AI 필터'를 비교)
candidates.csv 는 나중에 실적 AI와 합칠 때 (date, ticker) 키로 붙이는 표준 출력이다.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import chart_ai as C
import conditions as K
import market_session   # 미국 거래일 회차 (실행 제어만, 전략과 무관)

MAX_AI_PER_COND = int(os.getenv("SCAN_MAX_AI", "10"))   # 조건별 AI 검토 상한 (비용 상한)
LOG = os.path.join(C.RESULTS, "candidates.csv")
COLS = ["date", "ticker", "condition", "condition_name", "rank", "score", "close", "atr", "stop_ref",
        "target_ref", "market_regime", "regime_ok", "earnings", "ai_filter", "ai_p_up", "ai_reason", "api_cost", "source", "status",
        "entry_date", "fill", "exit_date", "exit_price", "R", "return_pct", "spy_return_pct", "univ_return_pct"]
DONE = ["손절", "목표 도달", "기간 만료"]

import corecfg
_K = corecfg.params('scan')
FILTER_SYSTEM = corecfg.prompt("scan.FILTER_SYSTEM")

FILTER_TOOL = _K["FILTER_TOOL"]


def load_log():
    if os.path.exists(LOG):
        return pd.read_csv(LOG, dtype={"entry_date": object, "exit_date": object, "status": object}).reindex(columns=COLS)
    return pd.DataFrame(columns=COLS)


def grade(log, P, spy):
    dates = P["Close"].index
    spy_o, spy_c = spy["Open"].reindex(dates).values, spy["Close"].reindex(dates).values
    for c in ("R", "return_pct", "spy_return_pct", "univ_return_pct", "fill", "exit_price"):
        log[c] = log[c].astype(object)
    for i, row in log[log.status == "진행중"].iterrows():
        t, d = row.ticker, pd.Timestamp(row.date)
        if t not in P["Close"].columns or d not in dates:
            continue
        s, j = dates.get_loc(d), P["Close"].columns.get_loc(t)
        r = K.simulate_one(*(P[k].values[:, j] for k in ("Open", "High", "Low", "Close")), float(row.atr), s)
        if r is None:
            continue
        sr, ur = K.bench(P, r["e"], r["x"], spy_o, spy_c)
        log.loc[i, ["status", "entry_date", "fill", "exit_date", "exit_price", "R", "return_pct",
                    "spy_return_pct", "univ_return_pct"]] = [
            r["status"], dates[r["e"]].date().isoformat(), C.r2(r["fill"]), dates[r["x"]].date().isoformat(),
            C.r2(r["exit_price"]), C.r2(r["R"]), C.r2(r["ret"] * 100), C.r2(sr * 100), C.r2(ur * 100)]
    return log


def ai_filter(t, P, mkt, cond, data_date):
    df = K.ticker_frame(P, t)
    f = C.features(df, C.history("SPY"))
    sector, earn = C.ticker_meta(t)
    upcoming = earn is not None and earn >= data_date
    dte = int(np.busday_count(data_date, earn)) if upcoming else None
    payload = {"ticker": t, "condition": K.CONDITIONS[cond]["이름"] + " — " + K.CONDITIONS[cond]["규칙"],
               "plan": K.PLAN_TEXT, "indicators": f, "market": mkt, "sector": C.sector_context(sector),
               "next_earnings": earn.isoformat() if upcoming else "N/A(확인 불가)",
               "days_to_earnings": dte if upcoming else "N/A"}
    earn_txt = (f"{earn.isoformat()} (D-{dte})" if upcoming else (f"최근 {earn.isoformat()}" if earn else "N/A"))
    try:
        ai, resp = C.ask_tool("filter", C.MODEL, FILTER_SYSTEM, FILTER_TOOL,
                              json.dumps(payload, ensure_ascii=False, default=str), 800)
        u = resp.usage
        cost = C.cost(C.MODEL, u.input_tokens or 0, u.output_tokens or 0)
        return ai.get("decision"), ai.get("p_up"), ai.get("reason"), cost, earn_txt
    except Exception as e:
        print(f"  [{t}] AI 필터 실패: {type(e).__name__}: {str(e)[:200]}")
        return "AI 실패", None, None, None, earn_txt


def main():
    os.makedirs(C.RESULTS, exist_ok=True)
    spy_h = C.history("SPY")
    if spy_h.empty:
        raise SystemExit("SPY 데이터 실패")
    data_date = spy_h.index[-1].date()
    today_et = datetime.now(C.ET).date()
    manual = os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch" or os.getenv("FORCE") == "1"
    target = os.getenv("TARGET_SESSION", "")   # 게이트가 정한 회차(미국 거래일). 없으면 예전 판정
    if target and market_session.too_late(target, datetime.now(C.ET)):
        print("회차 분석 시작이 다음 장 시작에 너무 가까움 — 스캔 건너뜀")
        return
    if not market_session.should_process(data_date, today_et, manual, target):
        print(f"휴장일 또는 데이터 미반영 — 스캔 건너뜀")
        return

    uni = K.get_sp500()
    watch = C.load_tickers()
    tickers = sorted(set(uni) | set(watch))
    print(f"스캔 대상 {len(tickers)}종목 (S&P 500 {len(uni)} + 관심 종목)")
    start = (data_date - timedelta(days=760)).isoformat()
    P = K.download(tickers + ["SPY"], start, auto_adjust=False)
    spy = pd.DataFrame({"Open": P["Open"]["SPY"], "Close": P["Close"]["SPY"]})
    P = {k: v.drop(columns="SPY", errors="ignore") for k, v in P.items()}
    dates = P["Close"].index
    if dates[-1].date() != data_date:
        print(f"⚠ 패널 마지막 날짜 {dates[-1].date()} ≠ {data_date}")

    log = grade(load_log(), P, spy)
    ind = K.indicators(P, spy["Close"])
    sigs = K.signals(ind, P["Close"])
    sc_spy = spy["Close"].dropna()
    vix_h = C.history("^VIX")
    vix_now = float(vix_h.Close.iloc[-1]) if not vix_h.empty else np.nan
    above = bool(sc_spy.iloc[-1] > sc_spy.rolling(200).mean().iloc[-1])
    regime_ok = above and (vix_now < K.VIX_MAX)
    regime_txt = (f"SPY {'>' if above else '<'} SMA200 · VIX {vix_now:.1f} → "
                  + ("진입 허용" if regime_ok else "국면 필터상 진입 보류"))
    print(f"시장 국면: {regime_txt}")
    open_keys = set(zip(log.ticker[log.status == "진행중"], log.condition[log.status == "진행중"]))
    today = dates[-1].date().isoformat()
    new = []
    for cond, (sig, score) in sigs.items():
        hit = sig.iloc[-1]
        sc = score.iloc[-1][hit[hit].index].sort_values(ascending=False)
        n_new = 0
        for rank, (t, v) in enumerate(sc.items(), 1):
            if (t, cond) in open_keys or ((log.date == today) & (log.ticker == t) & (log.condition == cond)).any():
                continue
            n_new += 1
            close, atr = P["Close"][t].iloc[-1], ind["atr"][t].iloc[-1]
            new.append({"date": today, "ticker": t, "condition": cond, "condition_name": K.CONDITIONS[cond]["이름"],
                        "rank": rank, "score": C.r2(v), "close": C.r2(close), "atr": round(float(atr), 4),
                        "stop_ref": C.r2(close - K.STOP_ATR * atr),
                        "target_ref": C.r2(close + K.TARGET_R * K.STOP_ATR * atr),
                        "market_regime": regime_txt, "regime_ok": regime_ok,
                        "ai_filter": (None if n_new <= MAX_AI_PER_COND else
                                      "AI 필터 꺼짐" if MAX_AI_PER_COND == 0 else "미검토(상한 초과)"),
                        "source": "live", "status": "진행중"})
    print(f"오늘 조건 충족 {len(new)}건: " + ", ".join(
        f"{K.CONDITIONS[c]['이름']} {sum(r['condition'] == c for r in new)}" for c in K.CONDITIONS))

    todo = [r for r in new if r["ai_filter"] is None]
    if todo:
        mkt = C.market_context()
        with ThreadPoolExecutor(4) as ex:
            outs = list(ex.map(lambda r: ai_filter(r["ticker"], P, mkt, r["condition"], data_date), todo))
        for r, (dec, p, reason, cost, earn) in zip(todo, outs):
            r.update(ai_filter=dec, ai_p_up=p, ai_reason=reason, api_cost=cost, earnings=earn)
    log = pd.concat([log, pd.DataFrame(new).reindex(columns=COLS)], ignore_index=True) if new else log
    log.to_csv(LOG, index=False)
    C.save_usage(data_date.isoformat())
    passed = sum(r["ai_filter"] == "통과" for r in new)
    print(f"AI 검토 {len(todo)}건 → 통과 {passed}건 · 채점 완료 누적 {log.status.isin(DONE).sum()}건")


if __name__ == "__main__":
    main()
