"""
차트 분석 AI 백테스트 — 과거 날짜로 되돌아가 '그날까지의 데이터만' 보고 판단시킨 뒤 실제 결과로 채점

단계 (중간에 끊겨도 다시 실행하면 이어서 진행)
 A. 기준선: START~END 매 거래일, 학습 규칙 없이(v0) 전 종목 판단
 B. 학습: VALID_FROM 이전(기본 7~8월) 공식 성적만 리뷰 AI에게 보여주고 규칙 제안을 받음
 C. 검증: VALID_FROM~END(기본 9월)를 제안 규칙으로 다시 판단 → v0와 성적 비교
 D. 반영: 검증 통과 시 규칙을 실전(lessons.json)에 적용하고,
          기준선 데이터를 실전 기록(forward.csv, signals.csv)에 합쳐 자기개선이 바로 쓰게 함

미래 정보 차단
 - AI 학습 마감 이전 기간은 '오염 구간': 시작일은 모델의 공식 채점 시작일 이후로 당김(BT_START보다 늦으면).
   이미 기록된 오염 구간 판단은 성적·학습·검증·실전 자기개선에서 빼고 보고서 '오염 구간(참고)' 시트에만 표시
   (docs/평가기준_미래참조편향.md, model_cutoff.py)
 - 가격·지표·시장·섹터 데이터는 매 판단일까지 잘라서 사용
 - 실적일은 과거 실적 발표 이력에서 그날 기준으로 계산
 - AI가 날짜·종목을 알아보고 '기억'으로 답하지 못하게 티커는 STOCK, 날짜는 D-0 형식,
   가격은 그날 종가=100으로 환산해서 보냄 (AI가 낸 진입/손절/목표가는 다시 실제 가격으로 되돌림)
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yfinance as yf

import chart_ai as C
import model_cutoff as MC

# ───────── 설정 ─────────
OFFICIAL_FROM = MC.official_from(C.MODEL)               # 모델 학습 마감 다음 날 (표에 없는 모델이면 멈춤)
START_REQ = os.getenv("BT_START", OFFICIAL_FROM)
START = max(START_REQ, OFFICIAL_FROM)                    # 오염 구간은 새로 판단하지 않음
END = os.getenv("BT_END", "2026-09-30")
VALID_FROM = os.getenv("BT_VALID_FROM", "2026-09-01")   # 이 날부터는 검증 구간
import runbudget  # noqa: E402
BUDGET_USD = runbudget.usd("BT_BUDGET_USD", "10")      # 이 금액 넘으면 멈춤
TIME_LIMIT_MIN = float(os.getenv("BT_TIME_LIMIT_MIN", "320"))  # GitHub 6시간 제한 전에 저장하고 멈춤
WORKERS = int(os.getenv("BT_WORKERS", "4"))               # 동시 API 호출 수
import corecfg
_K = corecfg.params('backtest')
ADOPT_MARGIN = _K["ADOPT_MARGIN"]
DIR = os.path.join(C.RESULTS, "backtest")
F = {k: os.path.join(DIR, v) for k, v in {
    "judg": "judgments.csv", "proposal": "proposal.json", "state": "state.json",
    "report": "backtest_report.xlsx"}.items()}
T0 = time.time()

PRICE_KEYS = ["close", "sma10", "sma20", "sma50", "sma200", "macd", "macd_signal", "macd_hist", "atr14",
              "bb_upper", "bb_lower", "high_52w", "low_52w", "swing_high_20d", "swing_low_20d",
              "swing_high_60d", "swing_low_60d", "vol_poc_60d"]
BT_NOTE = corecfg.prompt("backtest.BT_NOTE")


# ───────── 데이터: 전체를 받아두고 판단일까지만 잘라서 제공 ─────────
FULL = {}
_orig_history = C.history
AS_OF = None


def full(t):
    if t not in FULL:
        C._cache.pop(t, None)
        FULL[t] = _orig_history(t, period="5y")
    return FULL[t]


def asof_history(t, period="2y"):
    df = full(t)
    return df if AS_OF is None else df.loc[:AS_OF]


C.history = asof_history

EARN = {}


def earnings_hist(t):
    if t not in EARN:
        dates = []
        try:
            ed = yf.Ticker(t).get_earnings_dates(limit=16)
            dates = sorted({pd.Timestamp(x).tz_localize(None).normalize() if pd.Timestamp(x).tzinfo
                            else pd.Timestamp(x).normalize() for x in ed.index})
        except Exception as e:
            print(f"[{t}] 실적 이력 없음: {e}")
        EARN[t] = dates
    return EARN[t]


SECTOR = {}


def sector_of(t):
    if t not in SECTOR:
        try:
            SECTOR[t] = (yf.Ticker(t).info or {}).get("sector")
        except Exception:
            SECTOR[t] = None
    return SECTOR[t]


# ───────── 익명화 ─────────
def anonymize(f, mkt, sector_ctx, dte, days_since):
    k = 100 / f["close"]
    g = {}
    for key, v in f.items():
        if key == "date":
            continue
        if key in PRICE_KEYS and v is not None:
            g[key] = round(v * k, 2)
        elif key == "last_10_bars":
            g[key] = [{"d": f"D-{9 - i}", **{x: round(b[x] * k, 2) for x in "ohlc" if b[x] is not None},
                       "rvol": b["rvol"]} for i, b in enumerate(v)]
        elif key == "avg_dollar_vol_50d_musd":
            g["liquidity"] = "high" if (v or 0) > 500 else "mid" if (v or 0) > 50 else "low"
        else:
            g[key] = v
    m = {kk: ({x: y for x, y in vv.items() if x not in ("close", "date")} if isinstance(vv, dict) else vv)
         for kk, vv in mkt.items()}
    payload = {"ticker": "STOCK", "indicators": g, "market": m, "sector": sector_ctx,
               "next_earnings": f"{dte}거래일 후" if dte is not None else "N/A(확인 불가)",
               "days_to_earnings": dte if dte is not None else "N/A"}
    if days_since is not None and days_since <= 30:
        payload["recent_earnings"] = f"{days_since}거래일 전 발표 완료"
    return payload, k


# ───────── 하루치 판단 ─────────
def judge_day(day, tickers, system, phase, ver):
    global AS_OF
    AS_OF = day
    spy = C.history("SPY")
    if spy.empty or spy.index[-1] != day:
        return []
    mkt = C.market_context()
    spy_vs50 = mkt["SPY"]["vs_sma50_pct"] if isinstance(mkt.get("SPY"), dict) else None
    jobs = []
    for t in tickers:
        df = C.history(t)
        if len(df) < 210 or df.index[-1] != day:
            continue
        f = C.features(df, spy)
        ed = earnings_hist(t)
        nxt = [e for e in ed if e >= day]
        prv = [e for e in ed if e < day]
        dte = int(np.busday_count(day.date(), nxt[0].date())) if nxt else None
        since = int(np.busday_count(prv[-1].date(), day.date())) if prv else None
        payload, k = anonymize(f, mkt, C.sector_context(sector_of(t)), dte, since)
        jobs.append((t, f, payload, k, dte))
    AS_OF = None

    def run(job):
        t, f, payload, k, dte = job
        ai, tin, tout = C.ask_ai(payload, system, kind=f"backtest-{phase}")
        return t, f, k, dte, ai, tin, tout

    with ThreadPoolExecutor(WORKERS) as ex:
        results = list(ex.map(run, jobs))
    rows = []
    for t, f, k, dte, ai, tin, tout in results:
        base = {"phase": phase, "lessons_ver": ver, "date": day.date().isoformat(), "ticker": t, "model": C.MODEL,
                "close": f["close"], "spy_vs_sma50": spy_vs50, "tin": tin, "tout": tout,
                **{x: f.get(x) for x in C.KEY_FEATS}}
        if ai is None:
            rows.append({**base, "judgment": "N/A"})
            continue
        for x in ("entry", "stop", "target1", "target2"):   # 환산 가격 → 실제 가격
            v = C.r2(ai.get(x))
            ai[x] = round(v / k, 2) if v is not None else None
        j, rr, warns = C.validate(ai, f, dte)
        rows.append({**base, "judgment": j, "ai_judgment": ai.get("judgment"), "setup": ai.get("setup"),
                     "confidence": ai.get("confidence"), "entry": ai["entry"], "stop": ai["stop"],
                     "target1": ai["target1"], "target2": ai["target2"], "rr": rr,
                     "hold_days": ai.get("hold_days"), "warns": " / ".join(warns),
                     "thesis(환산가격)": ai.get("thesis"), "counter_case": ai.get("counter_case")})
    return rows


def spent():
    return sum(C.cost(m, i, o) for (k, m), (c, i, o) in C.USAGE.items())


def run_phase(phase, ver, system, days, tickers, judg):
    ok_rows = judg[(judg.phase == phase) & (judg.judgment != "N/A")] if len(judg) else judg
    done = set(zip(ok_rows.date, ok_rows.ticker)) if len(ok_rows) else set()   # 실패(N/A)는 다음 실행 때 재시도
    todo = [d for d in days if not all((d.date().isoformat(), t) in done for t in tickers)]
    print(f"[{phase}] 남은 거래일 {len(todo)}/{len(days)} (규칙 v{ver})")
    for i, day in enumerate(todo):
        if spent() > BUDGET_USD:
            print(f"예산 ${BUDGET_USD} 초과 — 여기서 멈춤. 다시 실행하면 이어서 진행")
            return judg, False
        if (time.time() - T0) / 60 > TIME_LIMIT_MIN:
            print("시간 제한 도달 — 저장 후 멈춤. 다시 실행하면 이어서 진행")
            return judg, False
        left = [t for t in tickers if (day.date().isoformat(), t) not in done]
        rows = judge_day(day, left, system, phase, ver)
        judg = pd.concat([judg, pd.DataFrame(rows)], ignore_index=True)
        judg = MC.mark(judg.drop_duplicates(["phase", "date", "ticker"], keep="last"), "date")
        judg.to_csv(F["judg"], index=False)
        if i == 0 or (i + 1) % 10 == 0:
            n = (judg.phase == phase).sum()
            per = spent() / max(1, sum(c for c, _, _ in C.USAGE.values()))
            print(f"  {day.date()} 완료 · 이번 실행 비용 ${spent():.3f} · 호출당 약 ${per:.5f} "
                  f"· 남은 예상 ${per * len(tickers) * (len(todo) - i - 1):.2f}")
    return judg, True


# ───────── 채점 ─────────
def score(judg):
    """사후수익률(5/10/20일) + 판단점수"""
    rows = []
    spy = full("SPY").Close
    for _, r in judg[judg.judgment.isin(["Long", "Short", "관망"])].iterrows():
        c, d = full(r.ticker).Close, pd.Timestamp(r.date)
        if d not in c.index or d not in spy.index:
            continue
        p, ps = c.index.get_loc(d), spy.index.get_loc(d)
        rec = r.to_dict()
        for h in C.HORIZONS:
            rec[f"ret_{h}d"] = C.r2((c.iloc[p + h] / c.iloc[p] - 1) * 100) if p + h < len(c) else None
            rec[f"spy_{h}d"] = C.r2((spy.iloc[ps + h] / spy.iloc[ps] - 1) * 100) if ps + h < len(spy) else None
        rows.append(rec)
    fw = pd.DataFrame(rows)
    fw["source"] = "backtest"
    return C.add_score(fw)


def paper(judg):
    sig = judg[judg.judgment.isin(["Long", "Short"])].rename(columns={"date": "signal_date"}).copy()
    sig["source"] = "backtest"
    sig["status"] = "진행중"
    for c in ("close", "entry", "stop", "target1", "rr", "hold_days"):
        sig[c] = pd.to_numeric(sig[c], errors="coerce")
    sig = sig.reindex(columns=C.SIG_COLS)
    res_cols = ["status", "entry_date", "fill", "exit_date", "exit_price", "R", "return_pct", "spy_return_pct"]
    sig[res_cols] = sig[res_cols].astype(object)
    for i, row in sig.iterrows():
        for k, v in (C.grade_row(row, full(row.ticker)) or {}).items():
            sig.at[i, k] = v
    return sig


def closed(sig):
    d = sig[sig.status.isin(["손절", "목표1 도달", "기간 만료"])].copy()
    for c in ("R", "return_pct", "spy_return_pct"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def paper_summary(sig, label):
    d = closed(sig)
    if d.empty:
        return {"구분": label, "청산 건수": 0}
    return {"구분": label, "청산 건수": len(d), "승률%": C.r2((d.R > 0).mean() * 100),
            "평균 수익률%": C.r2(d.return_pct.mean()), "같은 기간 SPY 평균%": C.r2(d.spy_return_pct.mean()),
            "평균 R": C.r2(d.R.mean())}


def contam_sheet(fw_c, sig_c):
    """오염 구간(학습 마감 이전) 성적 — 참고용, 공식 성적과 섞지 않음"""
    head = pd.DataFrame([{"구분": f"⚠ 오염 구간: {C.MODEL} 학습 마감 이전({OFFICIAL_FROM} 전) 또는 다른 모델 기록. "
                                  "AI가 결과를 기억했을 수 있어 공식 성적·학습·검증·자기개선에서 제외"}])
    if fw_c is None or len(fw_c) == 0:
        return pd.concat([head, pd.DataFrame([{"구분": "오염 구간 기록 없음"}])], ignore_index=True)
    fs = C.fwd_summary(fw_c, "judgment").rename(columns={"judgment": "구분"})
    ps = pd.DataFrame([paper_summary(sig_c, "가상매매")])
    return pd.concat([head, fs, pd.DataFrame([{}]), ps], ignore_index=True)


# ───────── 메인 ─────────
TODAY = pd.Timestamp.now(tz=C.ET).date().isoformat()
_saved = False


def save_usage_once():
    global _saved
    if not _saved and C.USAGE:
        C.save_usage(TODAY)
        _saved = True


def main():
    try:
        _main()
    finally:
        save_usage_once()   # 중간에 멈춰도 이번 실행 비용은 기록


def _main():
    os.makedirs(DIR, exist_ok=True)
    state = json.load(open(F["state"])) if os.path.exists(F["state"]) else {}
    if state.get("merged"):
        print("이 백테스트는 이미 끝나서 실전 기록에 반영됐습니다. 다시 하려면 results/backtest 폴더를 지우세요.")
        return
    if START != START_REQ:
        print(f"⚠ BT_START {START_REQ}는 {C.MODEL} 학습 마감 이전(오염 구간) → 시작일을 {START}로 당김")
    if not (START <= VALID_FROM <= END):
        sys.exit(f"검증 시작일 {VALID_FROM}이 백테스트 기간 {START}~{END} 밖입니다")
    tickers = C.load_tickers()
    for t in ["SPY", "QQQ", "IWM", "^VIX"] + tickers + list(C.SECTOR_ETF.values()):
        full(t)
    spy_days = full("SPY").index
    days = [d for d in spy_days if pd.Timestamp(START) <= d <= pd.Timestamp(END)]
    valid_days = [d for d in days if d >= pd.Timestamp(VALID_FROM)]
    print(f"백테스트 {START}~{END}: {len(days)}거래일 × {len(tickers)}종목 "
          f"(+ 검증 {len(valid_days)}거래일 재실행) = 최대 {(len(days) + len(valid_days)) * len(tickers)}회 호출")
    judg = pd.read_csv(F["judg"]) if os.path.exists(F["judg"]) else pd.DataFrame()
    for c in ("phase", "date", "ticker"):
        if c not in judg:
            judg[c] = pd.Series(dtype=object)
    judg = MC.mark(judg, "date")

    # A. 기준선 (v0, 규칙 없음)
    judg, ok = run_phase("base", 0, C.SYSTEM + BT_NOTE, days, tickers, judg)
    if not ok:
        return
    # 공식 = 현재 모델 + 학습 마감 이후. 그 외(이전 실행의 오염 구간 기록)는 참고 시트로만
    base_all = judg[judg.phase == "base"]
    base = MC.official(base_all, "date", C.MODEL)
    base_c = base_all.drop(base.index)
    fw_base, sig_base = score(base), paper(base)
    fw_c, sig_c = (score(base_c), paper(base_c)) if len(base_c) else (pd.DataFrame(), pd.DataFrame())
    print(f"기준선 판단: 공식 {len(base)}건 · 오염 구간/다른 모델 {len(base_c)}건 (성적에서 제외)")
    train_lab = f"학습({START}~{VALID_FROM} 전)"
    valid_lab = f"검증({VALID_FROM}~{END})"

    # B. 학습 (학습 구간 공식 성적만 보고 규칙 제안)
    if os.path.exists(F["proposal"]):
        prop = json.load(open(F["proposal"], encoding="utf-8"))
    else:
        train_fw = fw_base[fw_base.date < VALID_FROM]
        train_sig = sig_base[sig_base.signal_date < VALID_FROM]
        out = C.run_review(C.review_payload(train_fw, train_sig, {"version": 0, "rules": []}),
                           kind="backtest-review")
        if out is None:
            sys.exit("리뷰 AI 실패 — 다시 실행하세요")
        prop = dict(zip(("decision", "rules", "memo"), out))
        if prop["decision"] != "change":
            prop["rules"] = []
        json.dump(prop, open(F["proposal"], "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"규칙 제안 {len(prop['rules'])}개 ({prop['decision']})")

    # C. 검증 (검증 구간을 제안 규칙으로 재판단)
    adopt, cmp = False, pd.DataFrame()
    if prop["rules"]:
        L1 = {"version": 1, "rules": prop["rules"]}
        judg, ok = run_phase("valid", 1, C.SYSTEM + C.lessons_text(L1) + BT_NOTE, valid_days, tickers, judg)
        if not ok:
            return
        valid = MC.official(judg[judg.phase == "valid"], "date", C.MODEL)
        fw_v, sig_v = score(valid), paper(valid)
        fw_b9 = fw_base[fw_base.date >= VALID_FROM]
        sig_b9 = sig_base[sig_base.signal_date >= VALID_FROM]
        s0, s1 = fw_b9.score.mean(), fw_v.score.mean()
        adopt = bool(s1 >= s0 + ADOPT_MARGIN)
        cmp = pd.DataFrame([
            {"구분": f"{valid_lab} · 규칙 없음 (v0)", "판단 수": len(fw_b9), "판단점수": C.r2(s0),
             "Long 수": int((fw_b9.judgment == "Long").sum()), "Short 수": int((fw_b9.judgment == "Short").sum()),
             **{k: v for k, v in paper_summary(sig_b9, "").items() if k != "구분"}},
            {"구분": f"{valid_lab} · 제안 규칙 (v1)", "판단 수": len(fw_v), "판단점수": C.r2(s1),
             "Long 수": int((fw_v.judgment == "Long").sum()), "Short 수": int((fw_v.judgment == "Short").sum()),
             **{k: v for k, v in paper_summary(sig_v, "").items() if k != "구분"}},
            {"구분": f"판정: {'채택' if adopt else '기각'} (기준: v1 판단점수 ≥ v0 + {ADOPT_MARGIN})"}])

    # D. 실전 반영
    today = TODAY
    fwd = pd.read_csv(C.P["forward"]) if os.path.exists(C.P["forward"]) else pd.DataFrame()
    # 오염 구간 기록도 합치되(model 열로 구분 가능) 실전 자기개선은 MC.official로 걸러 씀
    fwd = pd.concat([fw_base.reindex(columns=C.FWD_COLS), fw_c.reindex(columns=C.FWD_COLS),
                     fwd.reindex(columns=C.FWD_COLS)], ignore_index=True)
    fwd.drop_duplicates(["date", "ticker"], keep="last").sort_values("date").to_csv(C.P["forward"], index=False)
    sg = pd.read_csv(C.P["signals"], dtype=object) if os.path.exists(C.P["signals"]) else pd.DataFrame()
    sg = pd.concat([sig_base.reindex(columns=C.SIG_COLS), sig_c.reindex(columns=C.SIG_COLS),
                    sg.reindex(columns=C.SIG_COLS)], ignore_index=True)
    sg.drop_duplicates(["signal_date", "ticker"], keep="last").sort_values("signal_date").to_csv(
        C.P["signals"], index=False)

    L = C.load_lessons()
    memo = prop.get("memo", "")
    rules_txt = "\n".join(f"- {r['rule']} — {r['evidence']}" for r in prop["rules"]) or "- (제안 없음)"
    head = (f"## {today} · 백테스트 {START}~{END} ({len(fw_base)}건 판단)\n"
            f"{train_lab} → {valid_lab} (공식 {len(fw_base)}건, 오염 구간 {len(fw_c)}건 제외). 판단점수 v0 {cmp.iloc[0]['판단점수'] if len(cmp) else 'N/A'} / "
            f"v1 {cmp.iloc[1]['판단점수'] if len(cmp) else 'N/A'}\n**리뷰 메모**\n{memo}\n\n**제안 규칙**\n{rules_txt}\n")
    if adopt and L["version"] == 0:
        L["history"].append({"version": 0, "rules": []})
        L.update(version=1, updated=today, rules=prop["rules"])
        C.save_lessons(L)
        C.changelog(head + "\n→ **검증 통과, 실전 규칙 v1로 적용**")
    elif adopt:
        C.changelog(head + f"\n→ 검증은 통과했지만 실전 규칙이 이미 v{L['version']}라 자동 적용하지 않음")
    else:
        C.changelog(head + "\n→ **검증 실패, 규칙 미적용** (데이터는 실전 기록에 합쳐 다음 자기개선에 사용)")

    # 보고서
    curve = C.equity_curve(closed(sig_base))
    usage = [{"단계": k, "모델": m, "호출": c, "입력 토큰": i, "출력 토큰": o, "비용$": C.cost(m, i, o)}
             for (k, m), (c, i, o) in C.USAGE.items()]
    if len(judg) and "tin" in judg:   # 이전 실행분 포함 전체 비용 (리뷰 제외)
        tot = C.cost(C.MODEL, pd.to_numeric(judg.tin).sum(), pd.to_numeric(judg.tout).sum())
        usage.append({"단계": "전체 판단 합계(이전 실행 포함)", "모델": C.MODEL, "호출": len(judg),
                      "입력 토큰": int(pd.to_numeric(judg.tin).sum()), "출력 토큰": int(pd.to_numeric(judg.tout).sum()),
                      "비용$": tot})
    summ = pd.DataFrame([
        {"항목": "기간", "값": f"{START} ~ {END} ({len(days)}거래일, 종목 {len(tickers)}개)"},
        {"항목": "모델 / 공식 채점 시작일", "값": f"{C.MODEL} / {OFFICIAL_FROM} (이전은 오염 구간 — 공식 성적 제외)"},
        {"항목": "학습 / 검증 구간", "값": f"{START}~{VALID_FROM} 전 / {VALID_FROM}~{END}"},
        {"항목": "기준선 판단 수 (공식)", "값": len(fw_base)},
        {"항목": "오염 구간 판단 수 (참고, 제외)", "값": len(fw_c)},
        {"항목": "검증 결과", "값": "채택" if adopt else ("기각" if prop["rules"] else "리뷰 AI가 규칙 변경 안 함")},
        {"항목": "참고", "값": "AI 문장 속 가격은 종가=100 환산 가격. 진입/손절/목표 열은 실제 가격으로 되돌린 값"}])
    with pd.ExcelWriter(F["report"], engine="openpyxl") as w:
        summ.to_excel(w, sheet_name="요약", index=False)
        (cmp if len(cmp) else pd.DataFrame({"구분": ["검증 없음"]})).to_excel(w, sheet_name="검증 v0 vs v1", index=False)
        C.fwd_summary(fw_base.assign(구간=np.where(fw_base.date < VALID_FROM, train_lab, valid_lab)),
                      ["구간", "judgment"]).to_excel(w, sheet_name="판단별 사후수익률", index=False)
        pd.DataFrame([paper_summary(sig_base, f"공식 전체({START}~{END}, v0)")]).to_excel(
            w, sheet_name="가상매매 요약", index=False)
        contam_sheet(fw_c, sig_c).to_excel(w, sheet_name="오염 구간(참고)", index=False)
        C.drawdown_table(curve, len(closed(sig_base))).to_excel(w, sheet_name="낙폭 비교 (vs SPY)", index=False)
        pd.DataFrame(prop["rules"] or [{"rule": "제안 없음"}]).to_excel(w, sheet_name="제안 규칙", index=False)
        pd.DataFrame(usage).to_excel(w, sheet_name="API 비용", index=False)
        judg.to_excel(w, sheet_name="판단 상세", index=False)
        for ws in w.book.worksheets:
            C.style(ws)
    save_usage_once()          # 실전 성적표의 누적 API 비용에도 포함
    C.history = _orig_history
    C._cache.update(FULL)
    C.write_scorecard(pd.read_csv(C.P["signals"], dtype=object).reindex(columns=C.SIG_COLS),
                      pd.read_csv(C.P["forward"]))
    json.dump({"merged": True, "adopted": adopt, "finished": today}, open(F["state"], "w"))
    print(f"완료: {F['report']} · 규칙 {'채택' if adopt else '미채택'}")


if __name__ == "__main__":
    main()
