"""
조건 백테스트 — S&P 500 전 종목, 2016년~현재. AI를 쓰지 않으므로 API 비용 0원.

 - 조건·매매 규칙은 conditions.py (매일 스캔과 같은 정의)
 - 학습 구간(2016~2022) / 검증 구간(2023~)을 나눠서 본다. 규칙을 고칠 때는 학습 구간만 보고 고칠 것.
 - 수수료·슬리피지: 매수·매도 각 0.10% 반영 (RB_COST_BPS 로 조정, 0 = 비용 없음)
 - 비교 기준: SPY, 그리고 유니버스(S&P 500 현재 구성 종목) 동일가중 평균
 - 주의: 현재 S&P 500 구성 종목으로 과거를 돌리므로 생존 편향이 있음(살아남은 종목만 포함).
   유니버스 평균 대비 초과수익으로 보면 이 편향이 상당 부분 상쇄된다.
결과: results/rule_backtest/report.xlsx
"""
import os
import sys

import numpy as np
import pandas as pd

import conditions as K
import chart_ai as C

DATA_START = os.getenv("RB_DATA_START", "2015-01-01")
TRADE_START = os.getenv("RB_START", "2016-01-01")
SPLIT = os.getenv("RB_SPLIT", "2023-01-01")
import corecfg
_K = corecfg.params('rule_backtest')
WEIGHT, MAX_POS = _K["WEIGHT"], _K["MAX_POS"]
COST_BPS = float(os.getenv("RB_COST_BPS") or 10)   # 수수료·슬리피지: 매수·매도 각각 (10 = 0.10%, 0 = 비용 없음)
OUT = os.path.join(C.RESULTS, "rule_backtest")


def run_trades(P, ind, sigs, spy):
    dates = P["Close"].index
    t0 = dates.searchsorted(pd.Timestamp(TRADE_START))
    O, H, L, Cl = (P[k].values for k in ("Open", "High", "Low", "Close"))
    atr = ind["atr"].values
    spy_o, spy_c = spy["Open"].reindex(dates).values, spy["Close"].reindex(dates).values
    rows = []
    for cond, (sig, score) in sigs.items():
        S, SC = sig.values, score.values
        for j, t in enumerate(P["Close"].columns):
            nxt = 0
            for s in np.flatnonzero(S[:, j]):
                if s < t0 or s < nxt:
                    continue
                r = K.simulate_one(O[:, j], H[:, j], L[:, j], Cl[:, j], atr[s, j], s)
                if r is None:
                    continue
                # 비용: 매수는 비싸게, 매도는 싸게 체결한 것으로 계산 (손절·목표 판정 가격은 그대로)
                gross = r["ret"]
                r["fill"], r["exit_price"] = r["fill"] * (1 + COST_BPS / 1e4), r["exit_price"] * (1 - COST_BPS / 1e4)
                r["ret"] = r["exit_price"] / r["fill"] - 1
                r["R"] = (r["exit_price"] - r["fill"]) / (K.STOP_ATR * atr[s, j])
                sr, ur = K.bench(P, r["e"], r["x"], spy_o, spy_c)
                rows.append({"condition": cond, "ticker": t, "j": j, "e": r["e"], "x": r["x"],
                             "signal_date": dates[s], "entry_date": dates[r["e"]], "exit_date": dates[r["x"]],
                             "score": SC[s, j], "fill": r["fill"], "exit_price": r["exit_price"],
                             "status": r["status"], "R": r["R"], "ret": r["ret"] * 100, "ret_gross": gross * 100,
                             "spy_ret": sr * 100, "univ_ret": ur * 100, "hold": r["x"] - r["e"] + 1})
                nxt = r["x"] + 1
        print(f"  {cond}: 누적 매매 {len(rows):,}건")
    return pd.DataFrame(rows)


def portfolio(tr, Cl, dates, score_col="score"):
    """매일 빈 자리(최대 10)만큼 점수 높은 신호부터 진입. 보유 중 평가손익까지 일별 반영."""
    tr = tr.sort_values(["e", score_col], ascending=[True, False])
    held, sel = [], []
    for e, g in tr.groupby("e", sort=True):
        held = [p for p in held if p[0] >= e]
        names = {p[1] for p in held}
        slots = MAX_POS - len(held)
        for r in g.itertuples():
            if slots <= 0:
                break
            if r.ticker in names:
                continue
            sel.append(r)
            held.append((r.x, r.ticker))
            names.add(r.ticker)
            slots -= 1
    ret, pos = np.zeros(len(dates)), np.zeros(len(dates))
    for r in sel:
        for k in range(r.e, r.x + 1):
            prev = r.fill if k == r.e else Cl[k - 1, r.j]
            cur = r.exit_price if k == r.x else Cl[k, r.j]
            if np.isfinite(prev) and np.isfinite(cur) and prev > 0:
                ret[k] += WEIGHT * (cur / prev - 1)
            pos[k] += 1
    return pd.DataFrame({"ret": ret, "pos": pos}, index=dates), pd.DataFrame(sel)


def curve_stats(r, label):
    eq = (1 + r).cumprod()
    n = len(r)
    cagr = eq.iloc[-1] ** (252 / n) - 1 if n else np.nan
    mdd = (eq / eq.cummax() - 1).min()
    vol = r.std() * np.sqrt(252)
    return {"구분": label, "CAGR%": C.r2(cagr * 100), "MDD%": C.r2(mdd * 100),
            "CAGR÷|MDD|": C.r2(cagr / abs(mdd)) if mdd else None, "연변동성%": C.r2(vol * 100),
            "총수익률%": C.r2((eq.iloc[-1] - 1) * 100)}


def payoff(ret):
    """손익비 = 평균 이익 ÷ 평균 손실 (공통 지표, ai-securities docs/공통지표.md)"""
    w, l = ret[ret > 0], ret[ret < 0]
    return C.r2(w.mean() / -l.mean()) if len(w) and len(l) else None


def trade_stats(d):
    if d.empty:
        return {"매매 수": 0}
    yrs = max((d.entry_date.max() - d.entry_date.min()).days / 365.25, 0.5)
    return {"매매 수": len(d), "연평균 매매": C.r2(len(d) / yrs), "승률%": C.r2((d.ret > 0).mean() * 100),
            "평균 수익률%": C.r2(d.ret.mean()), "비용 전 평균 수익률%": C.r2(d.ret_gross.mean()),
            "PF": C.r2(d.ret[d.ret > 0].sum() / -d.ret[d.ret < 0].sum()) if (d.ret < 0).any() else None, "손익비": payoff(d.ret), "중앙값%": C.r2(d.ret.median()), "평균 R": C.r2(d.R.mean()),
            "같은기간 SPY%": C.r2(d.spy_ret.mean()), "같은기간 유니버스%": C.r2(d.univ_ret.mean()),
            "SPY 대비%p": C.r2((d.ret - d.spy_ret).mean()),
            "유니버스 대비%p": C.r2((d.ret - d.univ_ret).mean()),
            "유니버스 대비 이긴 비율%": C.r2(((d.ret - d.univ_ret) > 0).mean() * 100),
            "평균 보유일": C.r2(d.hold.mean())}


def market_curve(dr, sr):
    """한 국면에 속한 날들만 이어 붙인 성과 (전략 dr, SPY sr: 같은 날짜의 일별 수익률)"""
    n = len(dr)
    if n == 0:
        return {"거래일": 0}
    out = {"거래일": n}
    for label, r in (("전략", dr), ("SPY", sr)):
        eq = (1 + r).cumprod()
        out |= {f"{label} 누적%": C.r2((eq.iloc[-1] - 1) * 100), f"{label} 연환산%": C.r2((eq.iloc[-1] ** (252 / n) - 1) * 100),
                f"{label} 이은 낙폭%": C.r2(min((eq / eq.cummax() - 1).min(), eq.min() - 1, 0) * 100)}
    out["전략 가장 나쁜 하루%"] = C.r2(dr.min() * 100)
    return out


def market_trades(d):
    if d.empty:
        return {"매매 수": 0}
    return {"매매 수": len(d), "승률%": C.r2((d.ret > 0).mean() * 100), "평균 수익률%": C.r2(d.ret.mean()),
            "PF": C.r2(d.ret[d.ret > 0].sum() / -d.ret[d.ret < 0].sum()) if (d.ret < 0).any() else None,
            "손익비": payoff(d.ret), "평균 R": C.r2(d.R.mean()), "SPY 대비%p": C.r2((d.ret - d.spy_ret).mean())}


def period_mask(dates, a, b):
    return (dates >= pd.Timestamp(a)) & ((dates < pd.Timestamp(b)) if b else True)


def main():
    os.makedirs(OUT, exist_ok=True)
    uni = K.get_sp500()
    if len(uni) < 400:
        print(f"⚠ S&P 500 목록이 {len(uni)}개뿐 — 관심 종목으로 대체")
        uni = sorted(set(uni) | set(C.load_tickers()))
    print(f"유니버스 {len(uni)}종목, 데이터 {DATA_START}~ (수정주가)")
    P = K.download(uni + ["SPY", "^VIX"], DATA_START, auto_adjust=True)
    spy = pd.DataFrame({"Open": P["Open"]["SPY"], "Close": P["Close"]["SPY"]})
    vix = P["Close"]["^VIX"] if "^VIX" in P["Close"] else pd.Series(np.nan, index=P["Close"].index)
    P = {k: v.drop(columns=["SPY", "^VIX"], errors="ignore") for k, v in P.items()}
    dates = P["Close"].index
    print(f"유효 종목 {P['Close'].shape[1]}개, {dates[0].date()}~{dates[-1].date()}")

    ind = K.indicators(P, spy["Close"])
    base_sigs = K.signals(ind, P["Close"])
    last_sig, sig_gap, stale = K.signal_freshness(base_sigs, dates)
    if stale:
        print(f"::warning title=rule-backtest 신호 끊김::{stale}")   # GitHub Actions 화면에 경고로 표시
        print(f"⚠ {stale}")
    else:
        print(f"신호 점검 OK: 마지막 신호 {last_sig.date()} (마지막 데이터일과 {sig_gap}거래일 차이)")
    masks = K.regime_masks(spy["Close"], vix, dates)
    mk = K.market_regime(spy["Close"], dates)      # 그날 종가 기준 국면
    mk_prev = mk.shift(1).fillna("na")             # 하루 수익률은 전 거래일 종가 기준 국면으로 나눔
    mkt_daily, mkt_trades = [], []
    Cl = P["Close"].values
    spy_r = spy["Close"].pct_change().fillna(0)
    univ_r = P["Close"].pct_change(fill_method=None).mean(axis=1).fillna(0)
    periods = {"학습": (TRADE_START, SPLIT), "검증": (SPLIT, None), "전체": (TRADE_START, None)}

    summary, curves, yearly, tstats, compare = [], {}, [], [], []
    all_tr = []
    for rg, rg_name in K.REGIMES.items():
        print(f"[국면 필터: {rg_name}]")
        tr = run_trades(P, ind, K.apply_regime(base_sigs, masks[rg]), spy)
        if tr.empty:
            continue
        tr["regime"] = rg
        tr["구간"] = np.where(tr.entry_date < pd.Timestamp(SPLIT), "학습", "검증")
        tr["score_n"] = tr.groupby(["condition", "e"]).score.rank(pct=True)
        tr["market"] = mk.values[tr.e.values - 1]  # 매매는 신호일(진입 전날) 종가 기준 국면
        all_tr.append(tr)
        books = {c: portfolio(tr[tr.condition == c], Cl, dates) for c in K.CONDITIONS}
        books["all"] = portfolio(tr, Cl, dates, "score_n")
        for cond, (daily, sel) in books.items():
            name = K.CONDITIONS[cond]["이름"] if cond in K.CONDITIONS else "세 조건 합산"
            curves[f"{name} · {rg_name}"] = daily.ret
            row_cmp = {"조건": name, "국면 필터": rg_name}
            for pname, (a, b) in periods.items():
                m = period_mask(dates, a, b)
                dr, sr, ur = daily.ret[m], spy_r[m], univ_r[m]
                expo = (daily.pos[m] * WEIGHT).clip(upper=1).mean()
                st, sp = curve_stats(dr, "전략"), curve_stats(sr, "SPY")
                spx, un = curve_stats(sr * expo, "SPY×노출"), curve_stats(ur, "유니버스")
                gap = (st["CAGR%"] or 0) - (sp["CAGR%"] or 0)
                ratio = abs(st["MDD%"]) / abs(sp["MDD%"]) if sp["MDD%"] else np.nan
                ok = gap >= C.GOAL_RET_GAP and ratio <= C.GOAL_MDD_RATIO
                verdict = ("달성" if ok else "미달") + f" (CAGR 차 {gap:+.1f}%p, MDD {ratio:.2f}배)"
                summary.append({"조건": name, "국면 필터": rg_name, "구간": pname,
                                "전략 총수익률%": st["총수익률%"], "전략 CAGR%": st["CAGR%"], "전략 MDD%": st["MDD%"],
                                "SPY 총수익률%": sp["총수익률%"],
                                "SPY CAGR%": sp["CAGR%"], "SPY MDD%": sp["MDD%"],
                                "SPY×노출 CAGR%": spx["CAGR%"], "SPY×노출 MDD%": spx["MDD%"],
                                "유니버스 CAGR%": un["CAGR%"], "평균 투자비중%": C.r2(expo * 100),
                                "CAGR÷|MDD|": st["CAGR÷|MDD|"], "SPY CAGR÷|MDD|": sp["CAGR÷|MDD|"],
                                "목표 판정": verdict})
                if pname != "전체":
                    row_cmp.update({f"{pname} CAGR%": st["CAGR%"], f"{pname} MDD%": st["MDD%"],
                                    f"{pname} 투자비중%": C.r2(expo * 100), f"{pname} 판정": verdict})
            compare.append(row_cmp)
            for pname in ("학습", "검증"):
                m = period_mask(dates, *periods[pname])
                tot = int((m & (mk_prev != "na").values).sum())
                for code, mname in K.MARKET.items():
                    mm = m & (mk_prev == code).values
                    if code == "na" and not mm.any():
                        continue
                    st = market_curve(daily.ret[mm], spy_r[mm])
                    mkt_daily.append({"조건": name, "국면 필터": rg_name, "구간": pname, "시장 국면": mname,
                                      "기간 비중%": C.r2(st["거래일"] / tot * 100) if tot and code != "na" else None, **st})
                    if code != "na":
                        s2 = sel[(sel["구간"] == pname) & (sel["market"] == code)] if len(sel) else sel
                        mkt_trades.append({"조건": name, "국면 필터": rg_name, "구간": pname, "시장 국면": mname,
                                           **market_trades(s2)})
            y = pd.DataFrame({"전략": daily.ret, "SPY": spy_r, "유니버스": univ_r})
            y = y[dates >= pd.Timestamp(TRADE_START)]
            yr = ((1 + y).groupby(y.index.year).prod() - 1) * 100
            yr.insert(0, "국면 필터", rg_name)
            yr.insert(0, "조건", name)
            yearly.append(yr.round(2).reset_index(names="연도"))
        for cond in list(K.CONDITIONS) + ["all"]:
            name = K.CONDITIONS[cond]["이름"] if cond in K.CONDITIONS else "세 조건 합산(전체 신호)"
            d = tr if cond == "all" else tr[tr.condition == cond]
            for pname in ("학습", "검증"):
                tstats.append({"조건": name, "국면 필터": rg_name, "구간": pname,
                               **trade_stats(d[d.구간 == pname])})
    if not all_tr:
        sys.exit("매매가 하나도 없음 — 데이터 확인 필요")

    # SPY 기준선 (비교용 행)
    for pname, (a, b) in periods.items():
        if pname == "전체":
            continue
        m = period_mask(dates, a, b)
        sp = curve_stats(spy_r[m], "SPY")
        compare.append({"조건": "SPY 보유 (비교)", "국면 필터": "-", f"{pname} CAGR%": sp["CAGR%"],
                        f"{pname} MDD%": sp["MDD%"]})
    cmp = pd.DataFrame(compare).groupby(["조건", "국면 필터"], sort=False).first().reset_index()

    eq = pd.DataFrame(curves)
    eq["SPY"], eq["유니버스(동일가중)"] = spy_r, univ_r
    eq = (1 + eq[eq.index >= pd.Timestamp(TRADE_START)]).cumprod().resample("W-FRI").last().round(4)
    eq.index = eq.index.date
    eq.index.name = "주"
    chart_cols = [c for c in eq.columns if c.startswith("세 조건 합산")] + ["SPY", "유니버스(동일가중)"]
    eq = eq[chart_cols + [c for c in eq.columns if c not in chart_cols]]

    defs = pd.DataFrame([{"구분": v["이름"], "코드": k, "규칙": v["규칙"], "같은 날 우선순위": v["우선순위"]}
                         for k, v in K.CONDITIONS.items()]
                        + [{"구분": f"국면 필터: {v}", "코드": k} for k, v in K.REGIMES.items()]
                        + [{"구분": "공통 매매 규칙", "규칙": K.PLAN_TEXT + f" · 종목당 {WEIGHT:.0%}, 최대 {MAX_POS}종목"},
                           {"구분": "공통 필터", "규칙": f"주가 ≥ ${K.MIN_PRICE:.0f}, 50일 평균 거래대금 ≥ ${K.MIN_DOLLAR_VOL / 1e6:.0f}M"}])
    info = pd.DataFrame([
        {"항목": "유니버스", "값": f"S&P 500 현재 구성 {P['Close'].shape[1]}종목 (생존 편향 있음 — 유니버스 대비로 볼 것)"},
        {"항목": "데이터", "값": f"{dates[0].date()} ~ {dates[-1].date()}, 수정주가(배당·분할 반영)"},
        {"항목": "신호 점검", "값": f"⚠ {stale}" if stale else
         f"OK — 마지막 신호 {last_sig.date()} (마지막 데이터일과 {sig_gap}거래일 차이, 기준 {K.STALE_SIGNAL_DAYS})"},
        {"항목": "학습 / 검증", "값": f"{TRADE_START} ~ {SPLIT} 전 / {SPLIT} ~"},
        {"항목": "국면 필터", "값": "신규 진입만 막음. 이미 보유한 종목은 원래 손절·목표·기간 규칙대로 청산"},
        {"항목": "목표 기준", "값": f"CAGR이 SPY보다 {C.GOAL_RET_GAP}%p 이상 뒤지지 않고 MDD가 SPY의 {C.GOAL_MDD_RATIO}배 이하"},
        {"항목": "시장 국면(성과 나눠 보기)", "값": f"상승 = SPY > {K.MARKET_MA}일선 그리고 {K.MARKET_LOOKBACK}일 수익률 ≥ +{K.MARKET_BAND:.0%} · "
         f"하락 = {K.MARKET_MA}일선 아래 그리고 ≤ −{K.MARKET_BAND:.0%} · 그 외 횡보. 하루 수익률은 전날 종가, 매매는 신호일 종가 기준 "
         "(docs/국면별_성과_기준.md). 국면별 값은 그 날들만 이은 것"},
        {"항목": "공통 지표", "값": "총수익률 · CAGR · MDD · 칼마(= CAGR÷|MDD|) · 매매 수 · 승률 · 손익비(평균 이익÷평균 손실) · PF(총이익÷총손실) · 평균 R"},
        {"항목": "수수료·슬리피지", "값": f"매수·매도 각 {COST_BPS / 100:.2f}% 반영 (수익률·R·자산곡선 모두 비용 뺀 값. SPY·유니버스는 비용 없음)"},
        {"항목": "API 비용", "값": "0원 (AI 미사용)"}])

    path = os.path.join(OUT, "report.xlsx")
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        cmp.to_excel(w, sheet_name="국면 필터 비교", index=False)
        pd.DataFrame(summary).to_excel(w, sheet_name="포트폴리오 요약", index=False)
        pd.DataFrame(tstats).to_excel(w, sheet_name="매매 통계", index=False)
        pd.concat(yearly).to_excel(w, sheet_name="연도별 수익률", index=False)
        pd.DataFrame(mkt_daily).to_excel(w, sheet_name="국면별 성과(일별)", index=False)
        pd.DataFrame(mkt_trades).to_excel(w, sheet_name="국면별 매매(편입분)", index=False)
        eq.to_excel(w, sheet_name="자산곡선(주간)")
        defs.to_excel(w, sheet_name="조건 정의", index=False)
        info.to_excel(w, sheet_name="데이터 정보", index=False)
        for ws in w.book.worksheets:
            C.style(ws)
        from openpyxl.chart import LineChart, Reference
        ws = w.book["자산곡선(주간)"]
        ch = LineChart()
        ch.title, ch.height, ch.width = "세 조건 합산 × 국면 필터 vs SPY (시작=1)", 10, 24
        ch.x_axis.delete = ch.y_axis.delete = False
        ch.x_axis.tickLblPos = "low"
        n = len(eq)
        for c in range(2, len(chart_cols) + 2):
            ch.add_data(Reference(ws, min_col=c, min_row=1, max_row=n + 1), titles_from_data=True)
        ch.set_categories(Reference(ws, min_col=1, min_row=2, max_row=n + 1))
        from openpyxl.utils import get_column_letter
        ws.add_chart(ch, get_column_letter(eq.shape[1] + 3) + "2")
    base = pd.concat(all_tr)
    base = base[base.regime == "none"].copy()
    base["spy200_ok"] = masks["spy200"].values[base.e - 1] if len(base) else []
    base["spy200_vix_ok"] = masks["spy200_vix"].values[base.e - 1] if len(base) else []
    base["market"] = base["market"].map(K.MARKET)
    base.drop(columns=["j", "e", "x", "regime"]).to_csv(os.path.join(OUT, "trades.csv.gz"), index=False,
                                                       compression="gzip")
    print(f"완료: {path} · 기준 매매 {len(base):,}건")


if __name__ == "__main__":
    main()
