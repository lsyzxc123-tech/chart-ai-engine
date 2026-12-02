"""
AI 필터 진단 — "AI 판단/필터가 실제로 도움이 되는가?"

기존 코드·프롬프트·설정은 건드리지 않고, 저장소에 쌓인 기록만 읽어서 사후 수익률로 비교한다.
AI(API) 호출 없음 — 코드에서 차단 (API 키 제거 + anthropic import 금지). 비용 0. 가격 데이터는 yfinance.

입력 (있는 것만 사용)
  results/backtest/judgments.csv     백테스트 AI 판단 (최종 judgment + AI 원판단 ai_judgment + 확신도 + 토큰)
  results/chart_YYYY-MM-DD.xlsx      실전(live) 일일 분석 — '분석' 시트의 판단 / AI원판단 / 확신도 / API 비용$
  results/forward.csv                판단 기록 (xlsx에 없는 live 판단 보충용)
  results/candidates.csv             실전 조건 후보 (규칙만 통과, scan.py)
  results/filter_backtest/decisions.csv  조건 후보 AI 필터 과거 검증 (통과/거름 + p_up)
  results/api_usage.csv              API 비용
  conditions.py                      규칙 조건 정의 (읽기 전용으로 import — 백테스트 기간 규칙 후보 재구성)

수익률 정의
  신호일 s → 진입 = s+1 거래일 시가, 청산 = s+N 거래일 종가 (N = 5, 10, 20)
  SPY 대비 초과수익 = 종목 수익률 − 같은 구간(s+1 시가 → s+N 종가) SPY 수익률
  가격은 배당·분할 조정(auto_adjust=True)

공식 / 오염 구간 (docs/평가기준_미래참조편향.md)
  AI 기록(차트 AI 판단, 조건 AI 필터)은 판단일이 그 모델의 공식 채점 시작일(학습 마감 다음 날, model_cutoff.py)
  이전이면 '오염 구간'으로 따로 표시하고 결론(공식 성적)에서 뺀다. 규칙만 쓰는 그룹(1, 1-b)은 같은 기간 비교 기준선.

결과: results/diagnosis_YYYY-MM-DD.md
"""
import glob
import math
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

# ── AI(API) 호출 차단: 저장된 기록 + 가격 데이터만 사용 ──
# API 키를 지우고, anthropic 패키지 import 자체를 막는다 (실수로 chart_ai 등을 불러도 실패하도록).
os.environ.pop("ANTHROPIC_API_KEY", None)
sys.modules["anthropic"] = None   # import anthropic → ImportError

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 엔진 코드 폴더
ROOT = os.getcwd()   # 결과(results/)는 실행한 폴더(비공개 저장소) 기준 — conditions.py도 같은 상대경로를 씀

import conditions as K  # noqa: E402  (읽기 전용 사용)
import model_cutoff as MC  # noqa: E402  (외부 의존 없음)

RES = os.path.join(ROOT, "results")
HORIZONS = [5, 10, 20]
MAIN_H = 10                 # 결론에 쓰는 기간 (기존 채점과 같은 10거래일)
MIN_N = 30                  # 그룹당 최소 표본
MIN_DATES = 20              # 그룹당 최소 고유 신호일 (같은 날 신호끼리는 서로 독립이 아님)
N_BOOT = 2000
RNG = np.random.default_rng(0)


# ───────── 1. 기록 읽기 ─────────
def read_csv(path, **kw):
    p = os.path.join(RES, path)
    return pd.read_csv(p, **kw) if os.path.exists(p) else pd.DataFrame()


def num(s):
    return pd.to_numeric(s, errors="coerce")


def load_backtest_judgments():
    j = read_csv("backtest/judgments.csv")
    if j.empty:
        return j
    j = j[j.judgment.isin(["Long", "Short", "관망"])].copy()
    if "phase" in j:
        j = j[j.phase == "base"]   # valid 단계는 같은 날을 다른 규칙으로 다시 판단한 것 → 중복 제외
    j["source"] = "backtest"
    j["model"] = MC.models_of(j)
    return j[["date", "ticker", "judgment", "ai_judgment", "confidence", "source", "model"]]


def load_live_judgments():
    rows = []
    for path in sorted(glob.glob(os.path.join(RES, "chart_*.xlsx"))):
        try:
            x = pd.read_excel(path, sheet_name="분석", header=2)
        except Exception as e:
            print(f"  {os.path.basename(path)} 읽기 실패: {e}")
            continue
        if "판단" not in x or "기준일" not in x:
            continue
        x = x[x["판단"].isin(["Long", "Short", "관망"]) & x["기준일"].notna()]
        cost = num(x["API 비용$"]) if "API 비용$" in x else np.nan
        rows.append(pd.DataFrame({
            "date": pd.to_datetime(x["기준일"]).dt.date.astype(str), "ticker": x["티커"].astype(str),
            "judgment": x["판단"], "ai_judgment": x.get("AI원판단"), "confidence": num(x.get("확신도")),
            "api_cost": cost, "source": "live"}))
    live = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["date", "ticker", "judgment", "ai_judgment", "confidence", "api_cost", "source"])
    fw = read_csv("forward.csv")
    if len(fw):
        fw = fw[(fw.source == "live") & fw.judgment.isin(["Long", "Short", "관망"])]
        fw = fw[["date", "ticker", "judgment", "confidence"]].assign(source="live", ai_judgment=np.nan)
        live = pd.concat([live, fw], ignore_index=True)
    return live.drop_duplicates(["date", "ticker"], keep="first")   # xlsx(원판단 포함) 우선


def load_filter_records():
    """조건 후보 AI 필터 (scan.py): backtest = filter_backtest, live = candidates.csv 중 실제 AI 검토분"""
    out = []
    d = read_csv("filter_backtest/decisions.csv")
    if len(d):
        out.append(pd.DataFrame({"date": d.signal_date, "ticker": d.ticker, "condition": d.condition,
                                 "decision": d.decision, "p_up": num(d.p_up), "source": "backtest",
                                 "model": MC.models_of(d)}))
    c = read_csv("candidates.csv")
    if len(c):
        c = c[c.ai_filter.isin(["통과", "거름"])]
        out.append(pd.DataFrame({"date": c.date, "ticker": c.ticker, "condition": c.condition,
                                 "decision": c.ai_filter, "p_up": num(c.ai_p_up), "source": "live"}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["date", "ticker", "condition", "decision", "p_up", "source"])


# ───────── 2. 가격 · 수익률 ─────────
def load_prices(tickers, start):
    print(f"가격 다운로드: {len(tickers)}종목, {start}~")
    return K.download(list(tickers) + ["SPY"], start, auto_adjust=True)


def add_returns(df, P):
    """df(date, ticker)에 ret_N / spy_N / ex_N (%) 열 추가. 아직 N일이 안 지났으면 NaN."""
    df = df.copy()
    dates = P["Close"].index
    O, C = P["Open"], P["Close"]
    so, sc = O["SPY"].values, C["SPY"].values
    pos = dates.searchsorted(pd.to_datetime(df.date).values)
    ok_date = (pos < len(dates)) & (dates[np.minimum(pos, len(dates) - 1)] == pd.to_datetime(df.date).values)
    col = C.columns.get_indexer(df.ticker)
    Ov, Cv = O.values, C.values
    for n in HORIZONS:
        r = np.full(len(df), np.nan)
        s = np.full(len(df), np.nan)
        for i, (p, j, okd) in enumerate(zip(pos, col, ok_date)):
            if not okd or j < 0 or p + n >= len(dates):
                continue
            e, x = Ov[p + 1, j], Cv[p + n, j]
            if np.isfinite(e) and np.isfinite(x) and e > 0:
                r[i] = (x / e - 1) * 100
                s[i] = (sc[p + n] / so[p + 1] - 1) * 100
        df[f"ret_{n}"], df[f"spy_{n}"], df[f"ex_{n}"] = r, s, r - s
    return df


def rule_candidates(P, start, end, tickers):
    """conditions.py 규칙으로 기간 내 조건 충족 (날짜, 종목) 재구성 — AI 판단 전 전체 후보"""
    cols = [t for t in tickers if t in P["Close"].columns]
    Pu = {k: v[cols] for k, v in P.items()}
    ind = K.indicators(Pu, P["Close"]["SPY"])
    sigs = K.signals(ind, Pu["Close"])
    out = []
    for cond, (sig, _) in sigs.items():
        s = sig.loc[pd.Timestamp(start):pd.Timestamp(end)]
        st = s.stack()
        st = st[st]
        out.append(pd.DataFrame({"date": st.index.get_level_values(0).date.astype(str),
                                 "ticker": st.index.get_level_values(1), "condition": cond}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["date", "ticker", "condition"])


# ───────── 3. 통계 ─────────
def fmt(v, d=2, pct=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{v:+.{d}f}" if not pct else f"{v:.0f}%"


def stats(d, n):
    r, x = d[f"ret_{n}"].dropna(), d[f"ex_{n}"].dropna()
    k = len(r)
    return {"n_all": len(d), "n": k, "dates": d.loc[r.index, "date"].nunique() if k else 0,
            "mean": r.mean() if k else np.nan, "median": r.median() if k else np.nan,
            "win": (r > 0).mean() * 100 if k else np.nan,
            "ex_mean": x.mean() if k else np.nan, "ex_median": x.median() if k else np.nan,
            "beat": (x > 0).mean() * 100 if k else np.nan}


def boot_diff(a, b, n):
    """평균 초과수익 차이(a − b)의 95% 구간 — 신호일 단위 블록 부트스트랩 (같은 날 신호 상관 반영)"""
    col = f"ex_{n}"
    a, b = a[["date", col]].dropna(), b[["date", col]].dropna()
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan, np.nan
    diff = a[col].mean() - b[col].mean()
    days = np.array(sorted(set(a.date) | set(b.date)))
    idx = {d: i for i, d in enumerate(days)}
    ia, ib = a.date.map(idx).values, b.date.map(idx).values
    sa = np.bincount(ia, a[col].values, len(days)); ca = np.bincount(ia, minlength=len(days))
    sb = np.bincount(ib, b[col].values, len(days)); cb = np.bincount(ib, minlength=len(days))
    w = RNG.multinomial(len(days), np.full(len(days), 1 / len(days)), size=N_BOOT)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = (w @ sa) / (w @ ca) - (w @ sb) / (w @ cb)
    d = d[np.isfinite(d)]
    if len(d) < 100:
        return diff, np.nan, np.nan
    return diff, np.percentile(d, 2.5), np.percentile(d, 97.5)


def needed_n(a, b, n):
    """현재 차이를 95% 신뢰로 구분하려면 그룹당 대략 몇 건(독립 표본 가정)이 필요한가"""
    col = f"ex_{n}"
    x, y = a[col].dropna(), b[col].dropna()
    if len(x) < 5 or len(y) < 5:
        return None
    diff = abs(x.mean() - y.mean())
    sd = math.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
    if diff == 0 or not np.isfinite(sd):
        return None
    return int(math.ceil(2 * (1.96 * sd / diff) ** 2))


def verdict(a, b, n=MAIN_H):
    sa, sb = stats(a, n), stats(b, n)
    diff, lo, hi = boot_diff(a, b, n)
    enough = min(sa["n"], sb["n"]) >= MIN_N and min(sa["dates"], sb["dates"]) >= MIN_DATES
    if not np.isfinite(diff):
        v = "판단 불가 (결과 확정된 표본 없음)"
    elif not enough:
        v = "표본 부족 → 판단 보류"
    elif np.isfinite(lo) and lo > 0:
        v = "(1) 도움이 됨"
    elif np.isfinite(hi) and hi < 0:
        v = "(3) 오히려 해로움"
    else:
        v = "(2) 효과 없음 (차이를 통계적으로 구분할 수 없음)"
        need = needed_n(a, b, n)
        if need and min(sa["n"], sb["n"]) < need:
            v += " — 단, 관측된 크기의 차이를 잡기엔 표본이 작음"
    return {"sa": sa, "sb": sb, "diff": diff, "lo": lo, "hi": hi, "enough": enough, "v": v,
            "need": needed_n(a, b, n)}


# ───────── 4. 그룹 정의 ─────────
def groups_for(src, J, R, F):
    """[(섹션, 라벨, DataFrame)]"""
    j = J[J.source == src]
    f = F[F.source == src]
    g = []
    sec = "차트 AI 판단 (관심 종목, chart_ai.py)"
    g.append((sec, "1. 규칙 조건만 통과한 전체 후보 (S&P500+관심, AI 판단 전)", R.get(src, pd.DataFrame())))
    rk = R.get(src, pd.DataFrame())
    if len(rk):
        g.append((sec, "1-b. 그 중 관심 종목만 (AI 판단 대상과 같은 종목군)",
                  rk[rk.ticker.isin(set(J.ticker))]))
    g.append((sec, "기준. AI 판단 대상 전체 (관심 종목 매일, AI 판단 전)", j))
    g.append((sec, "2. AI 원판단 Long", j[j.ai_judgment == "Long"]))
    g.append((sec, "3. AI 원판단 관망", j[j.ai_judgment == "관망"]))
    if (j.ai_judgment == "Short").any():
        g.append((sec, "(참고) AI 원판단 Short — 수익률은 매수 기준", j[j.ai_judgment == "Short"]))
    g.append((sec, "4. 최종 Long (R:R 필터 통과)", j[j.judgment == "Long"]))
    g.append((sec, "5. R:R 필터로 Long → 관망 전환", j[(j.ai_judgment == "Long") & (j.judgment == "관망")]))
    if j.ai_judgment.isna().any():
        g.append((sec, "(참고) 원판단 기록 없음 (forward.csv에만 있는 판단)", j[j.ai_judgment.isna()]))
    for c in sorted(j.confidence.dropna().unique()):
        g.append((sec, f"6. 확신도 {int(c)} (전체 판단)", j[j.confidence == c]))
    for c in sorted(j.confidence.dropna().unique()):
        jl = j[(j.confidence == c) & (j.ai_judgment == "Long")]
        if len(jl):
            g.append((sec, f"6-L. 확신도 {int(c)} · AI 원판단 Long", jl))
    sec = "조건 후보 AI 필터 (scan.py · filter_backtest.py)"
    g.append((sec, "F0. AI 필터 검토 대상 전체 (규칙 후보)", f))
    g.append((sec, "F1. AI 통과", f[f.decision == "통과"]))
    g.append((sec, "F2. AI 거름", f[f.decision == "거름"]))
    for lo, hi, lab in [(0, 45, "<45"), (45, 55, "45~54"), (55, 101, "≥55")]:
        g.append((sec, f"F3. AI p_up {lab}%", f[(f.p_up >= lo) & (f.p_up < hi)]))
    return g


# ───────── 5. 비용 ─────────
def cost_section(J, live):
    lines = ["## 후보 1건당 평균 API 비용", "",
             "| 구분 | 출처 | 호출(건) | 총 비용$ | 1건당 평균$ | 최종 Long 1건당$ |", "|---|---|---:|---:|---:|---:|"]
    u = read_csv("api_usage.csv")
    names = {"daily": "차트 AI 판단 (live)", "backtest-base": "차트 AI 판단 (backtest)",
             "backtest-valid": "차트 AI 판단 (backtest 검증)", "filter": "조건 AI 필터 (live)",
             "filter-backtest": "조건 AI 필터 (backtest)", "review": "주간 자기개선 (live)",
             "backtest-review": "자기개선 (backtest)"}
    if len(u):
        g = u.groupby("kind").agg(calls=("calls", "sum"), cost=("cost_usd", "sum"))
        for kind, r in g.iterrows():
            longs = ""
            if kind in ("daily", "backtest-base"):
                src = "live" if kind == "daily" else "backtest"
                nl = (J[J.source == src].judgment == "Long").sum()
                longs = f"{r.cost / nl:.4f}" if nl else "Long 0건"
            per = f"{r.cost / r.calls:.5f}" if r.calls else "–"
            lines.append(f"| {names.get(kind, kind)} | api_usage.csv | {int(r.calls)} | {r.cost:.4f} | {per} | {longs} |")
    if len(live) and "api_cost" in live and live.api_cost.notna().any():
        c = live.api_cost.dropna()
        lines.append(f"| 차트 AI 판단 (live, 종목별) | chart_*.xlsx | {len(c)} | {c.sum():.4f} | {c.mean():.5f} | |")
    cand = read_csv("candidates.csv")
    if len(cand) and num(cand.api_cost).notna().any():
        c = num(cand.api_cost).dropna()
        lines.append(f"| 조건 AI 필터 (live, 후보별) | candidates.csv | {len(c)} | {c.sum():.4f} | {c.mean():.5f} | |")
    lines += ["", "- 1건당 평균 = 총 비용 ÷ 호출 수. 재시도 호출이 있으면 실제 '후보 1건당'보다 조금 높게 나올 수 있음.", ""]
    return lines


# ───────── 6. 보고서 ─────────
def table(rows, n):
    out = [f"**{n}거래일** (진입: 신호 다음 날 시가 → 청산: 신호일+{n}거래일 종가)", "",
           "| 그룹 | 표본 | 결과 확정 | 고유 신호일 | 평균% | 중앙값% | 승률 | SPY 대비 초과 평균%p | 초과 중앙값%p | SPY 이긴 비율 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, lab, d in rows:
        s = stats(d, n) if len(d) else {"n_all": 0, "n": 0, "dates": 0, **{k: np.nan for k in
                                        ("mean", "median", "win", "ex_mean", "ex_median", "beat")}}
        out.append(f"| {lab} | {s['n_all']} | {s['n']} | {s['dates']} | {fmt(s['mean'])} | {fmt(s['median'])} | "
                   f"{fmt(s['win'], pct=True)} | {fmt(s['ex_mean'])} | {fmt(s['ex_median'])} | {fmt(s['beat'], pct=True)} |")
    return out + [""]


CONTAM = "contaminated"
SOURCES = ("live", "backtest", CONTAM)
TAG = {"live": "LIVE", "backtest": "BACKTEST (공식)", CONTAM: "오염 구간 (참고·제외)"}

COMPARISONS = [
    ("최종 Long vs AI 판단 대상 전체", "4. 최종 Long (R:R 필터 통과)", "기준. AI 판단 대상 전체 (관심 종목 매일, AI 판단 전)",
     "AI가 고른 Long이 '다 사는 것'보다 나았나"),
    ("최종 Long vs 규칙 조건 통과 전체", "4. 최종 Long (R:R 필터 통과)",
     "1. 규칙 조건만 통과한 전체 후보 (S&P500+관심, AI 판단 전)", "AI Long이 규칙 후보 전체보다 나았나"),
    ("AI 원판단 Long vs AI 원판단 관망", "2. AI 원판단 Long", "3. AI 원판단 관망", "AI의 Long/관망 구분 자체에 정보가 있나"),
    ("최종 Long vs R:R 전환", "4. 최종 Long (R:R 필터 통과)", "5. R:R 필터로 Long → 관망 전환",
     "R:R 필터가 걸러낸 쪽이 실제로 더 나빴나"),
    ("조건 AI 통과 vs 거름", "F1. AI 통과", "F2. AI 거름", "조건 후보 AI 필터가 나쁜 후보를 걸렀나"),
    ("조건 AI 통과 vs 검토 대상 전체", "F1. AI 통과", "F0. AI 필터 검토 대상 전체 (규칙 후보)",
     "필터를 켜면 규칙만 쓸 때보다 나아지나"),
]


def overall(vs):
    """핵심 비교 결과 → 소스별 종합 판정"""
    ok = [v for v in vs if v["enough"] and np.isfinite(v["diff"])]
    if not ok:
        return "판단 불가 — 모든 비교에서 표본 부족", False
    if any("해로움" in v["v"] for v in ok):
        return "(3) 오히려 해로움", True
    if any("도움" in v["v"] for v in ok):
        return "(1) 도움이 됨", True
    return "(2) 효과 없음", True


def main():
    today = datetime.now(timezone.utc).date().isoformat()
    bt, live = load_backtest_judgments(), load_live_judgments()
    J = pd.concat([bt, live.drop(columns=["api_cost"], errors="ignore")], ignore_index=True)
    J["date"] = J.date.astype(str)
    J = J.drop_duplicates(["date", "ticker", "source"])
    F = load_filter_records()
    F["date"] = F.date.astype(str)
    # 학습 마감 이전 AI 기록 → '오염 구간' (원래 source는 src0에 보관)
    for D in (J, F):
        D["src0"] = D.source
        D.loc[MC.contaminated(D, "date").values, "source"] = CONTAM
    print(f"판단 기록: backtest {(J.source == 'backtest').sum()}건, live {(J.source == 'live').sum()}건, "
          f"오염 구간 {(J.source == CONTAM).sum()}건 · 조건 AI 필터 기록 {len(F)}건 "
          f"(오염 구간 {(F.source == CONTAM).sum()}건)")

    periods = {s: (J[J.source == s].date.min(), J[J.source == s].date.max()) for s in SOURCES
               if (J.source == s).any()}
    all_dates = [d for p in periods.values() for d in p] + list(F.date)
    start = (pd.Timestamp(min(all_dates)) - timedelta(days=430)).date().isoformat()
    uni = K.get_sp500(max_age_days=10_000)   # 저장소 캐시 사용 (파일 갱신 안 함)
    tickers = sorted(set(uni) | set(J.ticker) | set(F.ticker))
    P = load_prices(tickers, start)
    last_px = P["Close"].index[-1].date().isoformat()

    # 1번 그룹: 규칙 조건 통과 전체 후보
    R = {}
    for s in ("backtest", CONTAM):
        if s in periods:
            R[s] = rule_candidates(P, *periods[s], tickers)
    cand = read_csv("candidates.csv")
    live_rule = cand[["date", "ticker", "condition"]] if len(cand) else pd.DataFrame(columns=["date", "ticker", "condition"])
    if "live" in periods:
        r = rule_candidates(P, periods["live"][0], last_px, tickers)
        live_rule = pd.concat([live_rule.assign(date=live_rule.date.astype(str)), r], ignore_index=True)
    R["live"] = live_rule
    for s in R:   # 여러 조건에 동시에 걸린 같은 (날짜, 종목)은 1건으로
        R[s] = add_returns(R[s].drop_duplicates(["date", "ticker"]), P)
    J = add_returns(J, P)
    F = add_returns(F, P)

    L = [f"# AI 필터 진단 — {today}", "",
         f"- 가격 데이터 기준일: {last_px} (yfinance, 배당·분할 조정)",
         "- 수익률: 신호 다음 날 **시가 진입** → 신호일 + N거래일 **종가 청산**. "
         "SPY 대비 초과 = 같은 구간 SPY 수익률을 뺀 값(%p). 승률 = 수익률 > 0 비율.",
         "- 모든 그룹은 **매수 기준**으로 계산 (Short 판단도 매수 수익률로 표시).",
         "- '결과 확정' = N거래일이 지나 수익률이 계산된 건수. 같은 종목이 여러 날 연속 신호를 내면 기간이 겹쳐 "
         "서로 독립이 아니므로 '고유 신호일' 수를 함께 봐야 함.",
         f"- 표본 충분 기준: 비교하는 두 그룹 모두 결과 확정 ≥ {MIN_N}건 그리고 고유 신호일 ≥ {MIN_DATES}일. "
         "차이의 95% 구간은 신호일 단위 블록 부트스트랩.",
         "- **공식 / 오염 구간**: AI 기록은 판단일이 그 모델의 공식 채점 시작일(학습 마감 다음 날) 이전이면 "
         "'오염 구간'으로 분리하고 결론에서 제외 ("
         + ", ".join(f"{m} = {d}부터" for m, d in MC.OFFICIAL_FROM.items())
         + "). 규칙 조건 그룹(1, 1-b)은 같은 기간 비교 기준선이라 구간만 따라감. 기준: docs/평가기준_미래참조편향.md", ""]
    for s, (a, b) in periods.items():
        L.append(f"- 차트 AI 판단 기간 [{TAG[s]}]: {a} ~ {b}, {(J.source == s).sum()}건")
    for s in SOURCES:
        f = F[F.source == s]
        L.append(f"- 조건 AI 필터 기록 [{TAG[s]}]: " + (f"{f.date.min()} ~ {f.date.max()}, {len(f)}건" if len(f)
                 else "없음" + (" (실전 스캔은 SCAN_MAX_AI=0으로 AI 필터 꺼짐)" if s == "live" else "")))
    L.append("")

    results = {}
    for src in SOURCES:
        title = {"live": "## LIVE — 실전 기록 (실제로 그날 판단한 것)",
                 "backtest": "## BACKTEST (공식 · 학습 마감 이후) — AI가 과거 날짜를 나중에 판단한 것 (익명화)",
                 CONTAM: "## 오염 구간 — 참고용 · 공식 성적 제외 ⚠ 모델 학습 마감 이전 기간 "
                         "(AI가 결과를 기억했을 수 있음)"}[src]
        L += [title, ""]
        if not (J.source == src).any() and not (F.source == src).any():
            L += ["기록 없음.", ""]
            results[src] = ([], ("기록 없음", False))
            continue
        G = groups_for(src, J, R, F)
        for sec in dict.fromkeys(s for s, _, _ in G):
            L += [f"### {sec}", ""]
            rows = [g for g in G if g[0] == sec]
            if sec.startswith("조건") and all(len(d) == 0 for _, _, d in rows):
                L += ["기록 없음.", ""]
                continue
            for n in HORIZONS:
                L += table(rows, n)
        by = {lab: d for _, lab, d in G}
        vs = []
        L += [f"### 핵심 비교 ({MAIN_H}거래일 SPY 대비 초과수익, A − B)", "",
              "| 비교 | 질문 | A 확정/신호일 | B 확정/신호일 | 차이%p | 95% 구간 | 판정 | 현재 차이 구분에 필요한 표본(그룹당, 대략) |",
              "|---|---|---:|---:|---:|---:|---|---:|"]
        for name, a, b, q in COMPARISONS:
            da, db = by.get(a, pd.DataFrame()), by.get(b, pd.DataFrame())
            if len(da) == 0 and len(db) == 0:
                L.append(f"| {name} | {q} | 0 | 0 | – | – | 기록 없음 | – |")
                continue
            v = verdict(da, db)
            v["name"] = name
            vs.append(v)
            ci = f"[{fmt(v['lo'])}, {fmt(v['hi'])}]"
            L.append(f"| {name} | {q} | {v['sa']['n']}/{v['sa']['dates']} | {v['sb']['n']}/{v['sb']['dates']} | "
                     f"{fmt(v['diff'])} | {ci} | {v['v']} | {v['need'] if v['need'] else '–'} |")
        L.append("")
        results[src] = (vs, overall(vs))

    L += cost_section(J, live)

    # 결론
    L += ["## 결론", ""]
    for src in SOURCES:
        vs, (ov, has) = results[src]
        L.append(f"**{TAG[src]}: {ov}**")
        for v in vs:
            L.append(f"- {v['name']}: 차이 {fmt(v['diff'])}%p → {v['v']}")
        L.append("")
    live_ov, live_has = results["live"][1]
    bt_ov, bt_has = results["backtest"][1]
    L.append("**종합** (공식 성적만 사용 — 오염 구간 결과는 근거로 쓰지 않음)")
    if live_has:
        L.append(f"- 실전 기록 기준 AI 필터는 **{live_ov}**." + (f" (backtest 참고 결과: {bt_ov})" if bt_has else ""))
    else:
        L.append("- 실전(live) 기록은 아직 표본이 부족해 결론을 낼 수 없음 → **판단 보류**.")
        if bt_has:
            L.append(f"- backtest(공식, 학습 마감 이후) 기준으로는 **{bt_ov}**. 단, AI가 과거를 사후에 판단한 결과라 "
                     "실전 성능의 근거로는 약함. live 표본이 쌓인 뒤 이 진단을 다시 실행할 것.")
    L.append(f"- 표본 충분 여부: 기준(그룹당 결과 확정 ≥ {MIN_N}건 · 고유 신호일 ≥ {MIN_DATES}일)을 "
             "충족하지 못한 비교는 위 표에 '표본 부족'으로 표시. '필요한 표본'은 현재 관측된 차이가 진짜라고 가정할 때 "
             "95%로 구분하는 데 필요한 대략적 독립 표본 수(겹치는 기간을 고려하면 더 많이 필요).")
    L.append("")

    path = os.path.join(RES, f"diagnosis_{today}.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    print("\n".join(L[-14:]))
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
