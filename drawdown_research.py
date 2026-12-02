"""
낙폭 축소 연구 — docs/연구기준_낙폭축소.md 기준 그대로 실행. AI 미사용, API 비용 0원.
매일 스캔·실전 동작은 바꾸지 않는다 (연구 전용 스크립트).

 - 기준선: 세 조건 합산 × 국면 필터 spy200_vix, 종목당 10%, 최대 10종목
 - 단일 변형 9개 → 학습 구간(2016~2022)만 보고 고름 → 조합 최대 1개 → 최종 후보 1개만 검증(2023~)
결과: results/drawdown_research/report.md, report.xlsx
"""
import json
import os

import numpy as np
import pandas as pd

import conditions as K
import chart_ai as C
import rule_backtest as RB

OUT = os.path.join(C.RESULTS, "drawdown_research")
import corecfg
_K = corecfg.params('drawdown_research')
GOAL_MDD_RATIO, GOAL_RET_GAP = _K["GOAL_MDD_RATIO"], _K["GOAL_RET_GAP"]
TRAIN, VALID = tuple(_K["TRAIN"]), tuple(_K["VALID"])

BASE = _K["BASE"]
SINGLES = _K["SINGLES"]
BASE_STOP, BASE_HOLD = K.STOP_ATR, K.MAX_HOLD   # 변형 실행 뒤 되돌릴 원래 값


def to_md(df, index=False):
    d = df.reset_index() if index else df
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "---|" * len(d.columns)
    body = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def simulate(tr, Cl, atr, dates, p):
    """하루씩 진행: 진입 판단은 전날까지의 자기 자산 곡선(브레이크)으로, 수익은 보유 종목 평가손익으로."""
    tr = tr.sort_values(["e", "score_n"], ascending=[True, False])
    by_e = {e: g for e, g in tr.groupby("e", sort=True)}
    n = len(dates)
    ret, expo = np.zeros(n), np.zeros(n)
    held = []            # [x, ticker, j, fill, exit_price, e, w]
    eq, peak, braked = 1.0, 1.0, False
    trades = 0
    for k in range(n):
        held = [h for h in held if h[0] >= k]
        if k in by_e and not braked:
            names = {h[1] for h in held}
            slots, new = RB.MAX_POS - len(held), 0
            for r in by_e[k].itertuples():
                if slots <= 0 or (p["max_new"] and new >= p["max_new"]):
                    break
                if r.ticker in names:
                    continue
                w = p["weight"]
                if p["volw"]:
                    a, c = atr[r.e - 1, r.j], Cl[r.e - 1, r.j]
                    ap = a / c * 100 if np.isfinite(a) and np.isfinite(c) and c > 0 else np.nan
                    w = min(p["weight"], p["weight"] * 1.5 / ap) if np.isfinite(ap) and ap > 0 else p["weight"]
                held.append([r.x, r.ticker, r.j, r.fill, r.exit_price, r.e, w])
                names.add(r.ticker)
                slots -= 1
                new += 1
                trades += 1
        for x, t, j, fill, xp, e, w in held:
            prev = fill if k == e else Cl[k - 1, j]
            cur = xp if k == x else Cl[k, j]
            if np.isfinite(prev) and np.isfinite(cur) and prev > 0:
                ret[k] += w * (cur / prev - 1)
            expo[k] += w
        eq *= 1 + ret[k]
        peak = max(peak, eq)
        if p["brake"]:
            dd = eq / peak - 1
            if not braked and dd <= -p["brake"]:
                braked = True
            elif braked and dd >= -p["brake"] / 2:
                braked = False
    return pd.Series(ret, index=dates), pd.Series(np.clip(expo, 0, 1), index=dates), trades


def stats(r, spy_r, expo, mask):
    st, sp = RB.curve_stats(r[mask], "전략"), RB.curve_stats(spy_r[mask], "SPY")
    e = expo[mask].mean()
    spx = RB.curve_stats(spy_r[mask] * e, "SPY×노출")
    ratio = abs(st["MDD%"]) / abs(sp["MDD%"]) if sp["MDD%"] else np.nan
    gap = st["CAGR%"] - sp["CAGR%"]
    ok = bool(ratio <= GOAL_MDD_RATIO and gap >= GOAL_RET_GAP)
    return {"CAGR%": st["CAGR%"], "MDD%": st["MDD%"], "SPY CAGR%": sp["CAGR%"], "SPY MDD%": sp["MDD%"],
            "MDD÷SPY": C.r2(ratio), "CAGR 차%p": C.r2(gap), "평균 투자비중%": C.r2(e * 100),
            "SPY×노출 CAGR%": spx["CAGR%"], "SPY×노출 MDD%": spx["MDD%"], "목표": "달성" if ok else "미달", "_ok": ok}


def main():
    os.makedirs(OUT, exist_ok=True)
    uni = K.get_sp500()
    if len(uni) < 400:
        uni = sorted(set(uni) | set(C.load_tickers()))
    P = K.download(uni + ["SPY", "^VIX"], RB.DATA_START, auto_adjust=True)
    spy = pd.DataFrame({"Open": P["Open"]["SPY"], "Close": P["Close"]["SPY"]})
    vix = P["Close"]["^VIX"] if "^VIX" in P["Close"] else pd.Series(np.nan, index=P["Close"].index)
    P = {k: v.drop(columns=["SPY", "^VIX"], errors="ignore") for k, v in P.items()}
    dates = P["Close"].index
    ind = K.indicators(P, spy["Close"])
    sigs = K.signals(ind, P["Close"])
    masks = K.regime_masks(spy["Close"], vix, dates)
    sma50_ok = spy["Close"].reindex(dates).ffill() > spy["Close"].reindex(dates).ffill().rolling(50).mean()
    Cl, atr = P["Close"].values, ind["atr"].values
    spy_r = spy["Close"].reindex(dates).pct_change().fillna(0)
    m_train = RB.period_mask(dates, *TRAIN)
    m_valid = RB.period_mask(dates, *VALID)

    cache = {}

    def trades_for(p):
        key = (p["sma50"], p["stop"], p["hold"])
        if key not in cache:
            K.STOP_ATR, K.MAX_HOLD = p["stop"], p["hold"]
            mask = masks["spy200_vix"] & sma50_ok if p["sma50"] else masks["spy200_vix"]
            tr = RB.run_trades(P, ind, K.apply_regime(sigs, mask), spy)
            tr["score_n"] = tr.groupby(["condition", "e"]).score.rank(pct=True)
            cache[key] = tr
            K.STOP_ATR, K.MAX_HOLD = BASE_STOP, BASE_HOLD
        return cache[key]

    def run(p):
        return simulate(trades_for(p), Cl, atr, dates, p)

    # 점검: 기준선이 rule_backtest.py 의 "세 조건 합산 · spy200_vix" 와 같은지
    tr0 = trades_for(BASE)
    d0, _ = RB.portfolio(tr0, Cl, dates, "score_n")
    r0, _, _ = simulate(tr0, Cl, atr, dates, BASE)
    diff = float((d0.ret - r0).abs().max())
    print(f"기준선 일치 점검: 일별 수익 최대 차이 {diff:.2e}")
    if diff > 1e-9:
        raise SystemExit("기준선이 rule_backtest.py 와 다름 — 중단")

    rows, curves = [], {}
    variants = {"기준선": dict(BASE)}
    for name, ch in SINGLES.items():
        variants[name] = {**BASE, **{k: v for k, v in ch.items() if k != "code"}}
    for name, p in variants.items():
        print(f"[{name}]")
        r, e, n = run(p)
        curves[name] = r
        rows.append({"변형": name, "코드": SINGLES.get(name, {}).get("code", "-"), "매매 수(전체)": n,
                     **stats(r, spy_r, e, m_train)})

    # 조합 (문서 규칙)
    singles = [x for x in rows if x["코드"] != "-" and x["_ok"]]
    singles.sort(key=lambda x: (-x["CAGR%"], abs(x["MDD%"])))
    combo_note = "학습 구간 달성 단일 변형 2개 미만 → 조합 없음"
    if len(singles) >= 2:
        first = singles[0]
        second = next((x for x in singles[1:] if x["코드"] != first["코드"]), None)
        if second:
            name = f"조합: {first['변형']} + {second['변형']}"
            p = {**variants[first["변형"]]}
            p.update({k: v for k, v in SINGLES[second["변형"]].items() if k != "code"})
            variants[name] = p
            print(f"[{name}]")
            r, e, n = run(p)
            curves[name] = r
            rows.append({"변형": name, "코드": "조합", "매매 수(전체)": n, **stats(r, spy_r, e, m_train)})
            combo_note = name
        else:
            combo_note = "달성 단일 변형이 모두 같은 방법 → 조합 없음"

    train = pd.DataFrame(rows)
    cand = train[(train["코드"] != "-") & train["_ok"]].sort_values(["CAGR%", "MDD%"], ascending=[False, False])
    result = {"시험 변형 수(기준선 제외)": int((train["코드"] != "-").sum()), "조합": combo_note}
    valid_row = None
    if cand.empty:
        result["결론"] = "학습 구간 미달 — 두 목표를 모두 충족한 변형 없음. 검증 구간은 보지 않음"
    else:
        best = cand.iloc[0]["변형"]
        r, e, n = run(variants[best])
        valid_row = {"변형": best, **stats(r, spy_r, e, m_valid)}
        result["최종 후보"] = best
        result["결론"] = ("채택 후보 — 검증 구간에서도 두 목표 충족" if valid_row["_ok"]
                        else "불채택 — 검증 구간에서 목표 미달")

    yr = pd.DataFrame({k: v for k, v in curves.items()} | {"SPY": spy_r})
    yr = yr[m_train]
    yr = (((1 + yr).groupby(yr.index.year).prod() - 1) * 100).round(2)

    show = train.drop(columns=["_ok"])
    with pd.ExcelWriter(os.path.join(OUT, "report.xlsx"), engine="openpyxl") as w:
        show.to_excel(w, sheet_name="학습 구간", index=False)
        if valid_row:
            pd.DataFrame([valid_row]).drop(columns=["_ok"]).to_excel(w, sheet_name="검증(최종 후보만)", index=False)
        yr.to_excel(w, sheet_name="연도별(학습)")
        pd.DataFrame([result]).T.to_excel(w, sheet_name="결론")
        for ws in w.book.worksheets:
            C.style(ws)

    cols = ["변형", "CAGR%", "MDD%", "MDD÷SPY", "CAGR 차%p", "평균 투자비중%", "SPY×노출 CAGR%", "SPY×노출 MDD%", "목표"]
    md = ["# 낙폭 축소 연구 결과", "", f"기준: docs/연구기준_낙폭축소.md · 데이터 {dates[0].date()} ~ {dates[-1].date()}", "",
          f"**결론: {result['결론']}**", ""]
    md += [f"- {k}: {v}" for k, v in result.items() if k != "결론"]
    md += ["", "## 학습 구간 (2016~2022)", "", to_md(show[cols])]
    if valid_row:
        md += ["", "## 검증 구간 (2023~, 최종 후보만)", "",
               to_md(pd.DataFrame([valid_row])[cols])]
    md += ["", "## 연도별 수익률 (학습 구간, %)", "", to_md(yr.rename_axis("연도"), index=True)]
    open(os.path.join(OUT, "report.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(result, open(os.path.join(OUT, "result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
