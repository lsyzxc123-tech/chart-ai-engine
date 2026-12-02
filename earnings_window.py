"""
실적 구간 효과 검증 — 조건 신호가 실적 발표를 끼고 있을 때 성적이 달라지나? (API 비용 0원)

 - 입력: results/rule_backtest/trades.csv.gz (rule-backtest 결과, 국면 필터 없음 기준)
 - 실적 발표 이력: yfinance → results/earnings_history.csv 로 저장 (나중에 실적 AI 통합 때도 재사용)
 - 발표 시각 반영: 장 시작 전(정오 이전) 발표 → 그날이 반응일, 장 마감 후 발표 → 다음 거래일이 반응일
 - 분류 (반응일 기준)
     보유기간 내 실적 예정: 진입 다음날 ~ 최대 보유기간 안에 반응일이 잡혀 있음
       (진입 시점에 알 수 있는 정보만 사용. '실제로 들고 있었나'로 나누면 실적 전에 손절된
        매매가 빠져서 결과가 부풀려진다 — 1차 분석의 오류)
     진입일 = 반응일: 실적 반응 당일 시가에 진입
     실적 직후 5일 내 진입: 반응일이 진입 전 1~5거래일
     실적 무관: 그 외
결과: results/earnings_window/report.xlsx
"""
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yfinance as yf

import chart_ai as C
import conditions as K

TRADES = os.path.join(C.RESULTS, "rule_backtest", "trades.csv.gz")
EH = os.path.join(C.RESULTS, "earnings_history.csv")
OUT = os.path.join(C.RESULTS, "earnings_window")
SPLIT = os.getenv("RB_SPLIT", "2023-01-01")
# 진입 시점에 알 수 있는 정보로만 분류 (사후 정보로 나누면 손절당한 매매가 빠져 결과가 부풀려짐)
CATS = ["보유기간 내 실적 예정", "진입일 = 반응일", "실적 직후 5일 내 진입", "실적 무관"]


def fetch_one(t):
    for attempt in range(3):
        try:
            ed = yf.Ticker(t).get_earnings_dates(limit=60)
            if ed is None or ed.empty:
                return []
            out = []
            for ts in ed.index:
                ts = pd.Timestamp(ts)
                if ts.tzinfo is not None:
                    ts = ts.tz_convert("America/New_York").tz_localize(None)
                out.append((t, ts.date().isoformat(), ts.hour))
            return out
        except Exception as e:
            time.sleep(2 + attempt * 3)
            err = e
    print(f"  [{t}] 실적 이력 실패: {err}")
    return []


def load_history(tickers):
    """캐시(earnings_history.csv)에 없는 종목만 새로 받음"""
    have = pd.read_csv(EH) if os.path.exists(EH) else pd.DataFrame(columns=["ticker", "date", "hour"])
    need = sorted(set(tickers) - set(have.ticker))
    if need:
        print(f"실적 이력 다운로드 {len(need)}종목 (캐시 {have.ticker.nunique()}종목)")
        rows = []
        with ThreadPoolExecutor(6) as ex:
            for i, r in enumerate(ex.map(fetch_one, need), 1):
                rows += r
                if i % 50 == 0:
                    print(f"  {i}/{len(need)}")
        new = pd.DataFrame(rows, columns=["ticker", "date", "hour"])
        have = pd.concat([have, new], ignore_index=True).drop_duplicates(["ticker", "date"])
        have.to_csv(EH, index=False)
    return have


def welch_p(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 10 or len(b) < 10:
        return np.nan
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return math.erfc(abs((a.mean() - b.mean()) / se) / math.sqrt(2)) if se else np.nan


def stats(d, base=None):
    if d.empty:
        return {"건수": 0}
    ex = d.ret - d.univ_ret
    out = {"건수": len(d), "승률%": C.r2((d.ret > 0).mean() * 100), "평균 수익률%": C.r2(d.ret.mean()),
           "유니버스 대비%p": C.r2(ex.mean()), "유니버스 이긴 비율%": C.r2((ex > 0).mean() * 100),
           "평균 R": C.r2(d.R.mean()), "수익률 표준편차%": C.r2(d.ret.std()),
           "하위 5% 수익률%": C.r2(d.ret.quantile(0.05)), "손절 비율%": C.r2((d.status == "손절").mean() * 100)}
    if base is not None and len(base):
        out["'실적 무관' 대비 p값"] = C.r2(welch_p(ex, base.ret - base.univ_ret))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(TRADES):
        sys.exit("먼저 rule-backtest를 실행하세요 (results/rule_backtest/trades.csv.gz 필요)")
    tr = pd.read_csv(TRADES, parse_dates=["signal_date", "entry_date", "exit_date"])
    eh = load_history(sorted(tr.ticker.unique()))
    eh["date"] = pd.to_datetime(eh.date)

    cal = yf.Ticker("SPY").history(start="2014-06-01", auto_adjust=True).index
    cal = pd.DatetimeIndex(pd.to_datetime(cal).tz_localize(None).normalize())
    pos = {d: i for i, d in enumerate(cal)}

    def react_idx(d, hour):
        """발표일·시각 → 반응 거래일 인덱스. 장 시작 전(1~11시) 발표만 당일 반응,
        장 마감 후·시각 불명(0시 표기 포함)은 다음 거래일 반응으로 본다."""
        i = cal.searchsorted(d)
        premarket = hour is not None and 0 < hour < 12
        if i < len(cal) and cal[i] == d and not premarket:
            i += 1
        return i

    ev = {}
    cover = {}
    for t, g in eh.groupby("ticker"):
        idx = sorted(react_idx(d, None if pd.isna(x) else int(x)) for d, x in zip(g.date, g.hour))
        ev[t] = np.array(idx)
        cover[t] = (g.date.min() - pd.Timedelta(days=100), g.date.max())

    cats, dte = [], []
    for r in tr.itertuples():
        e_i, x_i = pos.get(r.entry_date), pos.get(r.exit_date)
        c = cover.get(r.ticker)
        if r.ticker not in ev or e_i is None or x_i is None or not (c[0] <= r.signal_date <= c[1]):
            cats.append("실적 이력 없음")
            dte.append(np.nan)
            continue
        a = ev[r.ticker]
        if ((a > e_i) & (a <= e_i + K.MAX_HOLD - 1)).any():
            cats.append("보유기간 내 실적 예정")
        elif (a == e_i).any():
            cats.append("진입일 = 반응일")
        elif ((a < e_i) & (a >= e_i - 5)).any():
            cats.append("실적 직후 5일 내 진입")
        else:
            cats.append("실적 무관")
        nxt = a[a >= e_i]
        dte.append(int(nxt[0] - e_i) if len(nxt) else np.nan)
    tr["실적 구분"] = cats
    tr["진입 후 반응일까지(거래일)"] = dte
    tr["구간"] = np.where(tr.entry_date < pd.Timestamp(SPLIT), "학습", "검증")
    use = tr[tr["실적 구분"] != "실적 이력 없음"]
    print(f"분석 대상 {len(use):,}/{len(tr):,}건 (실적 이력 범위 안) · "
          f"{use.signal_date.min().date()}~{use.signal_date.max().date()}")

    rows = []
    for cond in ["전체"] + list(K.CONDITIONS):
        d0 = use if cond == "전체" else use[use.condition == cond]
        name = "세 조건 전체" if cond == "전체" else K.CONDITIONS[cond]["이름"]
        for pname in ("전체 기간", "학습", "검증"):
            d1 = d0 if pname == "전체 기간" else d0[d0.구간 == pname]
            base = d1[d1["실적 구분"] == "실적 무관"]
            for cat in CATS:
                rows.append({"조건": name, "구간": pname, "실적 구분": cat,
                             **stats(d1[d1["실적 구분"] == cat], None if cat == "실적 무관" else base)})
    table = pd.DataFrame(rows)

    held = use[use["실적 구분"].isin(["보유기간 내 실적 예정", "실적 무관"])]
    yearly = (held.assign(연도=held.entry_date.dt.year, ex=held.ret - held.univ_ret)
                  .pivot_table(index="연도", columns="실적 구분", values="ex", aggfunc=["mean", "count"]).round(2))
    yearly.columns = [f"{'유니버스 대비%p' if a == 'mean' else '건수'} · {b}" for a, b in yearly.columns]
    yearly = yearly.reset_index()
    if {"유니버스 대비%p · 보유기간 내 실적 예정", "유니버스 대비%p · 실적 무관"} <= set(yearly.columns):
        yearly["차이(예정 − 무관)%p"] = (yearly["유니버스 대비%p · 보유기간 내 실적 예정"]
                                       - yearly["유니버스 대비%p · 실적 무관"]).round(2)

    b = use[use["진입 후 반응일까지(거래일)"].notna()].copy()
    b["반응일까지"] = pd.cut(b["진입 후 반응일까지(거래일)"], [-1, 0, 3, 6, 9, 20, 70],
                         labels=["당일", "1~3일", "4~6일", "7~9일", "10~20일", "21일+"])
    timing = pd.DataFrame([{"진입 후 반응일까지": str(k), **stats(g)}
                           for k, g in b.groupby("반응일까지", observed=True)])

    ov = table[(table.조건 == "세 조건 전체") & (table.구간 == "전체 기간")].set_index("실적 구분")
    try:
        h, n0 = ov.loc["보유기간 내 실적 예정"], ov.loc["실적 무관"]
        pval = h["'실적 무관' 대비 p값"]
        diff = h["유니버스 대비%p"] - n0["유니버스 대비%p"]
        tr_ = table[(table.조건 == "세 조건 전체") & (table["실적 구분"].isin(["보유기간 내 실적 예정", "실적 무관"]))]
        sign = tr_.pivot(index="구간", columns="실적 구분", values="유니버스 대비%p")
        checks = [(sign.loc[p, "보유기간 내 실적 예정"] > sign.loc[p, "실적 무관"]) == (diff > 0)
                  for p in ("학습", "검증") if p in sign.index and sign.loc[p].notna().all()]
        consistent = len(checks) == 2 and all(checks)
        verdict = [
            {"항목": "분석 표본", "값": f"{len(use):,}건 (실적 이력이 있는 기간) / 전체 {len(tr):,}건"},
            {"항목": "실적 예정 vs 실적 무관 (유니버스 대비)",
             "값": f"{h['유니버스 대비%p']:+.2f}%p vs {n0['유니버스 대비%p']:+.2f}%p → 차이 {diff:+.2f}%p "
                  f"(p={pval})"},
            {"항목": "위험 (수익률 표준편차 / 하위 5%)",
             "값": f"실적 예정 {h['수익률 표준편차%']}% / {h['하위 5% 수익률%']}% vs "
                  f"실적 무관 {n0['수익률 표준편차%']}% / {n0['하위 5% 수익률%']}%"},
            {"항목": "학습·검증 방향 일치", "값": "일치" if consistent else "불일치 (우연 가능성 큼)"},
            {"항목": "판정", "값": ("실적 낀 신호가 유의하게 좋음 → 실적 AI와 결합할 1순위 조건"
                                  if diff > 0.2 and consistent and (pval if pd.notna(pval) else 1) < 0.05 else
                                  "실적 낀 신호가 유의하게 나쁨 → 실적 구간 회피 규칙이 맞음"
                                  if diff < -0.2 and consistent and (pval if pd.notna(pval) else 1) < 0.05 else
                                  "뚜렷한 차이 없음 — 실적 구간 자체로는 우위 없음")
                    + " (기준: 차이 ±0.2%p 이상, p<0.05, 학습·검증 방향 일치)"},
            {"항목": "주의", "값": "생존 편향(현재 S&P 500 종목)과 실적 이력이 없는 과거 구간 제외. "
                                 "같은 종목·기간 신호가 겹쳐 실제 독립 표본은 더 적음"}]
    except KeyError:
        verdict = [{"항목": "판정", "값": "분류별 표본 부족"}]

    with pd.ExcelWriter(os.path.join(OUT, "report.xlsx"), engine="openpyxl") as w:
        pd.DataFrame(verdict).to_excel(w, sheet_name="판정", index=False)
        table.to_excel(w, sheet_name="실적 구분별 성과", index=False)
        yearly.to_excel(w, sheet_name="연도별 (실적 예정 vs 무관)", index=False)
        timing.to_excel(w, sheet_name="진입~반응일 거리별", index=False)
        for ws in w.book.worksheets:
            C.style(ws)
    print(f"완료: {OUT}/report.xlsx")
    for v in verdict:
        print(f"  {v['항목']}: {v['값']}")


if __name__ == "__main__":
    main()
