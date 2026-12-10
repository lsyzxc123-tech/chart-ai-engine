"""
AI 필터 과거 검증 — "AI가 거른 신호가 실제로 더 나빴나?"를 확인한다.

 1) rule_backtest.py가 만든 신호(results/rule_backtest/trades.csv.gz)에서 기간 내 표본을 조건별로 뽑음
 2) 각 신호를 '그날까지의 데이터'로 익명화해서(티커·날짜 가림, 가격 환산) 실전과 같은 AI 필터에 보냄
 3) 결과(이미 아는 실제 수익률)와 합쳐 '전체 vs 통과 vs 거름'을 비교, AI 확률(p_up) 보정도 확인
중간에 멈춰도 다시 실행하면 이어서 진행. 결과: results/filter_backtest/report.xlsx

미래 참조 편향: 모델 학습 마감 이전 신호는 '오염 구간' — 새로 AI에 보내지 않고(시작일을 공식 채점 시작일로 당김),
이미 판단된 기록은 '오염 구간(참고)' 시트에만 표시하고 공식 판정에서 뺀다 (docs/평가기준_미래참조편향.md)
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import backtest as B      # 판단일까지 자르기·익명화·실적 이력 (import 시 chart_ai.history가 시점 버전으로 바뀜)
import chart_ai as C
import model_cutoff as MC
import conditions as K
import scan as S

OFFICIAL_FROM = MC.official_from(C.MODEL)            # 표에 없는 모델이면 멈춤
FROM_REQ = os.getenv("FB_FROM", OFFICIAL_FROM)
FROM = max(FROM_REQ, OFFICIAL_FROM)                   # 오염 구간 신호는 새로 판단하지 않음
TO = os.getenv("FB_TO", "2026-12-31")
N_PER_COND = int(os.getenv("FB_N", "400"))          # 조건별 표본 수
import runbudget  # noqa: E402
BUDGET_USD = runbudget.usd("FB_BUDGET_USD", "3")
WORKERS = int(os.getenv("FB_WORKERS", "4"))
DIR = os.path.join(C.RESULTS, "filter_backtest")
DEC = os.path.join(DIR, "decisions.csv")
TRADES = os.path.join(C.RESULTS, "rule_backtest", "trades.csv.gz")
KEY = ["signal_date", "ticker", "condition"]
# 판정 기준: docs/평가기준_AI필터판정.md
import corecfg
_K = corecfg.params('filter_backtest')
MIN_LIFT = _K["MIN_LIFT"]  # 통과 − 전체 최소 차이 (%p)
N_BOOT = 2000          # 신호일 블록 부트스트랩 반복 수
SETTLE_DAYS = _K["SETTLE_DAYS"]  # 신호일 + 이만큼 거래일이 지나야 집계 (결과 확정)
FINAL_DAYS = _K["FINAL_DAYS"]  # 고유 신호일이 이만큼 쌓여야 확정 판정, 그 전은 '잠정'


def spent():
    return sum(C.cost(m, i, o) for (k, m), (c, i, o) in C.USAGE.items())


def block_boot(m, a_mask, b_mask, n=N_BOOT, seed=0):
    """신호일 단위 블록 부트스트랩: 신호일을 복원추출해 그날 신호를 통째로 넣고 (A 평균 − B 평균)의 95% 구간"""
    rng = np.random.default_rng(seed)
    day_idx = m.groupby("signal_date").indices
    days = list(day_idx)
    ex, a, b = m.excess.values, a_mask.values, b_mask.values
    out = []
    for _ in range(n):
        idx = np.concatenate([day_idx[d] for d in rng.choice(days, len(days))])
        ea, eb = ex[idx][a[idx]], ex[idx][b[idx]]
        if len(ea) and len(eb):
            out.append(ea.mean() - eb.mean())
    return tuple(np.percentile(out, [2.5, 97.5])) if out else (np.nan, np.nan)


def settled(m, calendar):
    """신호일 + SETTLE_DAYS 거래일이 마지막 데이터일 이내인 신호만 → (집계 대상, 제외된 신호)"""
    cal = pd.Index(sorted(set(calendar)))
    cut = cal[-SETTLE_DAYS - 1] if len(cal) > SETTLE_DAYS else cal[0]
    ok = m.signal_date <= cut
    return m[ok], m[~ok]


def group_stats(d, label):
    if d.empty:
        return {"구분": label, "건수": 0}
    ex = d.ret - d.univ_ret
    return {"구분": label, "건수": len(d), "승률%": C.r2((d.ret > 0).mean() * 100),
            "평균 수익률%": C.r2(d.ret.mean()), "평균 R": C.r2(d.R.mean()),
            "같은기간 유니버스%": C.r2(d.univ_ret.mean()), "유니버스 대비%p": C.r2(ex.mean()),
            "유니버스 이긴 비율%": C.r2((ex > 0).mean() * 100),
            "SPY 대비%p": C.r2((d.ret - d.spy_ret).mean())}


def build_payloads(sample):
    """신호마다 그 날짜 기준 데이터로 익명화된 입력을 만든다 (API 호출 없음)"""
    out = []
    for day, g in sample.groupby("signal_date"):
        B.AS_OF = pd.Timestamp(day)
        spy = C.history("SPY")
        if spy.empty or spy.index[-1] != B.AS_OF:
            B.AS_OF = None
            continue
        mkt = C.market_context()
        for r in g.itertuples():
            df = C.history(r.ticker)
            if len(df) < 210 or df.index[-1] != B.AS_OF:
                continue
            f = C.features(df, spy)
            ed = B.earnings_hist(r.ticker)
            nxt = [e for e in ed if e >= B.AS_OF]
            prv = [e for e in ed if e < B.AS_OF]
            dte = int(np.busday_count(B.AS_OF.date(), nxt[0].date())) if nxt else None
            since = int(np.busday_count(prv[-1].date(), B.AS_OF.date())) if prv else None
            payload, _ = B.anonymize(f, mkt, C.sector_context(B.sector_of(r.ticker)), dte, since)
            payload["condition"] = K.CONDITIONS[r.condition]["이름"] + " — " + K.CONDITIONS[r.condition]["규칙"]
            payload["plan"] = K.PLAN_TEXT
            out.append(((r.signal_date, r.ticker, r.condition), payload))
        B.AS_OF = None
    return out


def group_rows(m):
    rows = [group_stats(m, "전체 (조건만)"), group_stats(m[m.decision == "통과"], "AI 통과"),
            group_stats(m[m.decision == "거름"], "AI 거름")]
    for cond, g in m.groupby("condition"):
        name = K.CONDITIONS[cond]["이름"]
        rows += [group_stats(g, f"{name} · 전체"), group_stats(g[g.decision == "통과"], f"{name} · 통과"),
                 group_stats(g[g.decision == "거름"], f"{name} · 거름")]
    if "spy200_ok" in m:
        for ok, g in m.groupby("spy200_ok"):
            tag = "SPY>SMA200" if str(ok) == "True" else "SPY<SMA200"
            rows += [group_stats(g[g.decision == "통과"], f"{tag} · 통과"),
                     group_stats(g[g.decision == "거름"], f"{tag} · 거름")]
    return pd.DataFrame(rows)


def analyze(m, period, calendar):
    """공식 표본(학습 마감 이후)만으로 판정 → (verdict, groups, calib, useful, lift, ci)"""
    if m.empty:
        verdict = pd.DataFrame([
            {"항목": "표본", "값": f"공식 표본 0건 ({period}) — {C.MODEL} 공식 채점 시작일 {OFFICIAL_FROM} 이후 기록 없음"},
            {"항목": "판정", "값": "판단 불가 — 공식 표본 없음. 기존 기록은 '오염 구간(참고)' 시트 참고(공식 성적 아님)"}])
        return verdict, pd.DataFrame({"구분": ["공식 표본 없음"]}), pd.DataFrame(), False, np.nan, np.nan
    m, dropped = settled(m, calendar)
    if m.empty:
        verdict = pd.DataFrame([{"항목": "판정", "값": f"판단 불가 — 결과 확정된 신호 없음 (제외 {len(dropped)}건)"}])
        return verdict, pd.DataFrame({"구분": ["결과 확정 신호 없음"]}), pd.DataFrame(), False, np.nan, (np.nan, np.nan)
    groups = group_rows(m)
    m = m.copy()
    m["확률 구간"] = pd.cut(m.p_up, [-1, 35, 45, 55, 65, 100], labels=["≤35", "36~45", "46~55", "56~65", "66+"])
    calib = m.groupby("확률 구간", observed=True).apply(
        lambda g: pd.Series({"건수": len(g), "AI 평균 확률%": C.r2(g.p_up.mean()),
                             "실제 SPY 초과 비율%": C.r2(((g.ret - g.spy_ret) > 0).mean() * 100),
                             "유니버스 대비%p": C.r2(g.excess.mean())}), include_groups=False).reset_index()
    rho = m[["p_up", "excess"]].rank().corr().iloc[0, 1]

    is_p, is_r, is_all = m.decision == "통과", m.decision == "거름", m.decision.notna()
    pas, rej = m[is_p].excess, m[is_r].excess
    lift = pas.mean() - m.excess.mean()
    lo, hi = block_boot(m, is_p, is_all)
    lo_r, hi_r = block_boot(m, is_p, is_r)
    n_days = m.signal_date.nunique()
    useful = bool(lift >= MIN_LIFT and lo > 0)
    word = "유효" if useful else ("해로움" if hi < 0 else "효과 없음")
    final = n_days >= FINAL_DAYS
    drop_txt = (f"{len(dropped)}건 (통과 {int((dropped.decision == '통과').sum())} / "
                f"거름 {int((dropped.decision == '거름').sum())})")
    verdict = pd.DataFrame([
        {"항목": "표본", "값": f"{len(m)}건 · 고유 신호일 {n_days}일 ({period}, 공식) · 통과 {len(pas)} / 거름 {len(rej)} "
                             f"(거름 비율 {len(rej) / len(m):.0%})"},
        {"항목": f"제외 (신호일+{SETTLE_DAYS}거래일 미경과)", "값": drop_txt},
        {"항목": "통과 − 전체 (매매 규칙 수익, 유니버스 대비)", "값": f"{lift:+.2f}%p · 95% 구간 [{lo:+.2f}, {hi:+.2f}]"},
        {"항목": "통과 − 거름 (참고)", "값": f"{pas.mean() - rej.mean():+.2f}%p · 95% 구간 [{lo_r:+.2f}, {hi_r:+.2f}]"},
        {"항목": "AI 확률과 실제 초과수익의 순위상관", "값": f"{rho:+.3f} (0이면 무관, +면 맞히는 편)"},
        {"항목": "판정", "값": f"{word} ({'확정' if final else f'잠정 — 신호일 {n_days}/{FINAL_DAYS}'}) "
                             f"(기준: 통과−전체 ≥ +{MIN_LIFT}%p 그리고 95% 구간 하한 > 0, 해로움 = 상한 < 0)"},
        {"항목": "방법", "값": f"95% 구간 = 신호일 단위 블록 부트스트랩 {N_BOOT}회. 보조 지표(10거래일 SPY 대비)는 "
                             "scripts/diagnose_ai_filter.py. 기준: docs/평가기준_AI필터판정.md"},
        {"항목": "주의", "값": f"{OFFICIAL_FROM} 이전(학습 마감 이전) 기록은 오염 구간으로 제외함"}])
    return verdict, groups, calib, useful, lift, (lo, hi)


def contam_sheet(mc):
    """오염 구간(학습 마감 이전 또는 다른 모델) 기록 — 참고용, 공식 판정에 쓰지 않음"""
    head = pd.DataFrame([{"구분": f"⚠ 오염 구간: {C.MODEL} 학습 마감 이전({OFFICIAL_FROM} 전) 또는 다른 모델 기록 "
                                  f"{len(mc)}건" + (f" ({mc.signal_date.min()}~{mc.signal_date.max()})" if len(mc) else "")
                                  + ". AI가 결과를 기억했을 수 있어 공식 판정에서 제외"}])
    return pd.concat([head, group_rows(mc)], ignore_index=True) if len(mc) else head


def main():
    os.makedirs(DIR, exist_ok=True)
    if not os.path.exists(TRADES):
        sys.exit("먼저 rule-backtest를 실행하세요 (results/rule_backtest/trades.csv.gz 필요)")
    if FROM != FROM_REQ:
        print(f"⚠ FB_FROM {FROM_REQ}는 {C.MODEL} 학습 마감 이전(오염 구간) → 시작일을 {FROM}로 당김")
    tr_all = pd.read_csv(TRADES)
    tr = tr_all[(tr_all.signal_date >= FROM) & (tr_all.signal_date <= TO)]
    sample = (pd.concat([g.sample(min(len(g), N_PER_COND), random_state=42)
                         for _, g in tr.groupby("condition")]).sort_values("signal_date")
              if len(tr) else tr.copy())
    print(f"표본 {len(sample)}건 ({FROM}~{TO}, 조건별 최대 {N_PER_COND}) · 예산 ${BUDGET_USD}")
    if tr_all.signal_date.max() < FROM:
        print(f"⚠ 규칙 신호가 {tr_all.signal_date.max()}까지만 있음 → 공식 표본 없음. rule-backtest를 다시 실행하세요")

    dec = pd.read_csv(DEC) if os.path.exists(DEC) else pd.DataFrame(columns=KEY + ["decision", "p_up", "reason", "model"])
    done = set(map(tuple, dec[dec.decision.isin(["통과", "거름"])][KEY].astype(str).values)) if len(dec) else set()
    todo = sample[~sample[KEY].astype(str).apply(tuple, axis=1).isin(done)] if len(sample) else sample
    print(f"남은 표본 {len(todo)}건")

    if len(todo):
        # 데이터 미리 받기 (판단일 1년 전부터) + 섹터·실적 이력
        tickers = sorted(set(todo.ticker))
        start = (pd.Timestamp(todo.signal_date.min()) - pd.Timedelta(days=420)).date().isoformat()
        extra = ["SPY", "QQQ", "IWM", "^VIX"] + list(C.SECTOR_ETF.values())
        P = K.download(tickers + extra, start, auto_adjust=False)
        for t in P["Close"].columns:
            B.FULL[t] = K.ticker_frame(P, t)
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(B.sector_of, tickers))
            list(ex.map(B.earnings_hist, tickers))
        jobs = build_payloads(todo)
        print(f"입력 준비 {len(jobs)}건 → AI 필터 호출")
        system = S.FILTER_SYSTEM + B.BT_NOTE

        def run(job):
            key, payload = job
            if spent() > BUDGET_USD:
                return key, "예산 초과", None, None
            try:
                ai, _ = C.ask_tool("filter-backtest", C.MODEL, system, S.FILTER_TOOL,
                                   json.dumps(payload, ensure_ascii=False, default=str), 800)
                return key, ai.get("decision"), ai.get("p_up"), ai.get("reason")
            except Exception as e:
                return key, "AI 실패", None, str(e)[:200]

        rows = []
        t0 = time.time()
        for i in range(0, len(jobs), 100):
            with ThreadPoolExecutor(WORKERS) as ex:
                for key, d, p, r in ex.map(run, jobs[i:i + 100]):
                    rows.append(dict(zip(KEY, key), decision=d, p_up=p, reason=r, model=C.MODEL))
            dec = pd.concat([dec, pd.DataFrame(rows)], ignore_index=True).drop_duplicates(KEY, keep="last")
            dec = MC.mark(dec, "signal_date")
            rows = []
            dec.to_csv(DEC, index=False)
            print(f"  {min(i + 100, len(jobs))}/{len(jobs)} · 비용 ${spent():.3f} · {time.time() - t0:.0f}초")
            if spent() > BUDGET_USD:
                print("예산 도달 — 저장 후 멈춤. 다시 실행하면 이어서 진행")
                break
    C.save_usage(pd.Timestamp.now(tz=C.ET).date().isoformat())

    # ───── 분석 ─────
    dec = MC.mark(dec, "signal_date")
    allm = tr_all.merge(dec, on=KEY, how="inner")
    allm = allm[allm.decision.isin(["통과", "거름"])].copy()
    allm["p_up"] = pd.to_numeric(allm.p_up, errors="coerce")
    allm["excess"] = allm.ret - allm.univ_ret
    m = MC.official(allm, "signal_date", C.MODEL)
    m = m[(m.signal_date >= FROM) & (m.signal_date <= TO)]
    mc = allm.drop(MC.official(allm, "signal_date", C.MODEL).index)   # 오염 구간 + 다른 모델 기록
    print(f"분석: 공식 {len(m)}건 · 오염 구간(참고) {len(mc)}건")
    if m.empty and mc.empty:
        sys.exit("분석할 결과 없음")
    calendar = set(tr_all.signal_date) | set(tr_all.exit_date)   # 거래일 달력 (매일 신호가 있어 충분히 촘촘함)
    verdict, groups, calib, useful, lift, ci = analyze(m, f"{FROM}~{TO}", calendar)
    contam = contam_sheet(mc)
    usage = pd.read_csv(C.P["usage"]) if os.path.exists(C.P["usage"]) else pd.DataFrame()
    fb = usage[usage.kind == "filter-backtest"] if len(usage) else usage
    cost = pd.DataFrame([{"항목": "AI 필터 검증 누적 비용$", "값": round(fb.cost_usd.sum(), 4) if len(fb) else 0},
                         {"항목": "호출 수", "값": int(fb.calls.sum()) if len(fb) else 0}])
    detail = allm[KEY + ["model", MC.FLAG, "decision", "p_up", "reason", "ret", "univ_ret", "spy_ret", "excess",
                         "status", "R"]]
    with pd.ExcelWriter(os.path.join(DIR, "report.xlsx"), engine="openpyxl") as w:
        pd.concat([verdict, pd.DataFrame([{}]), cost]).to_excel(w, sheet_name="판정", index=False)
        groups.to_excel(w, sheet_name="통과 vs 거름", index=False)
        calib.to_excel(w, sheet_name="AI 확률 보정", index=False)
        contam.to_excel(w, sheet_name="오염 구간(참고)", index=False)
        detail.sort_values("signal_date").to_excel(w, sheet_name="상세 (AI 사유)", index=False)
        for ws in w.book.worksheets:
            C.style(ws)
    print(f"완료: {DIR}/report.xlsx · " + ("공식 표본 없음" if m.empty else
          f"{'유효' if useful else '유효 아님'} (통과−전체 {lift:+.2f}%p, 95% [{ci[0]:+.2f}, {ci[1]:+.2f}])"))


if __name__ == "__main__":
    main()
