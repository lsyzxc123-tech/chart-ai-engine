"""자료 품질 결정론 검사 — 비공개 저장소의 결과·자료 파일을 읽어 문제 건수만 센다.

- 읽기만 한다. 파일을 고치지 않고, 네트워크·API 를 쓰지 않는다.
- 실행 워크플로에는 연결하지 않는다 (수동: python datacheck.py <비공개 저장소 폴더> [--asof YYYY-MM-DD]).
- 출력은 검사 이름·파일·열·건수·예시 행 번호뿐이다. 문턱값은 자료 품질 안전 한도이고 전략 수치가 아니다.
- 날짜 검사는 market_session 의 NYSE 달력(휴장일·주말)을 쓴다.
"""
import os
import sys
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

import market_session as M

JUMP_PCT = 50.0      # 하루·한 구간 수익률 절댓값이 이보다 크면 '급변'으로 센다 (자료 오류 의심 표시용, 전략 수치 아님)
MAX_SAMPLES = 5      # 문제마다 보여 줄 예시 행 수


@dataclass
class Issue:
    file: str
    check: str
    column: str
    count: int
    total: int
    samples: list = field(default_factory=list)


class Report:
    def __init__(self):
        self.issues, self.checked = [], []

    def add(self, file, check, column, bad, total=None, labels=None):
        """bad: bool 배열(문제 행) 또는 건수. 0 건이면 '검사함'으로만 남긴다."""
        if isinstance(bad, (int, np.integer)):
            n, samples = int(bad), []
            total = n if total is None else total
        else:
            bad = np.asarray(bad, dtype=bool)
            n, total = int(bad.sum()), len(bad) if total is None else total
            idx = np.flatnonzero(bad)[:MAX_SAMPLES]
            samples = [str(labels[i]) if labels is not None else int(i) for i in idx]
        self.checked.append((file, check, column))
        if n:
            self.issues.append(Issue(file, check, column, n, int(total), samples))
        return n

    def count(self, check=None, file=None):
        return sum(i.count for i in self.issues if (check is None or i.check == check) and (file is None or i.file == file))

    def markdown(self):
        lines = [f"검사 {len(self.checked)}개 · 문제 {len(self.issues)}종", "",
                 "| 파일 | 검사 | 열 | 건수 | 전체 | 예시(행 번호·값) |", "|---|---|---|---|---|---|"]
        for i in self.issues:
            lines.append(f"| {i.file} | {i.check} | {i.column} | {i.count} | {i.total} | {', '.join(map(str, i.samples))} |")
        return "\n".join(lines)


# ───────── 날짜 도우미 ─────────
def to_dates(s):
    """문자열·시각 → date 배열(못 읽으면 None). 시각이 붙어 있어도 날짜만 본다."""
    d = pd.to_datetime(pd.Series(s), errors="coerce")
    return np.array([x.date() if pd.notna(x) else None for x in d], dtype=object)


def trading_days_between(a, b):
    """a 다음 거래일부터 b 까지 거래일 수 (a<b). a>=b 면 0."""
    n, d = 0, a
    while d < b:
        d = M.next_trading_day(d)
        if d <= b:
            n += 1
    return n


# ───────── 개별 검사 (DataFrame 하나) ─────────
def missing(rep, name, df, cols):
    for c in cols:
        if c not in df.columns:
            rep.add(name, "열 없음", c, 1, 1)
            continue
        v = df[c]
        bad = v.isna() | (v.astype(str).str.strip() == "")
        rep.add(name, "결측", c, bad.to_numpy())


def duplicates(rep, name, df, keys):
    keys = [k for k in keys if k in df.columns]
    if keys:
        bad = df.duplicated(keys, keep="first").to_numpy()
        rep.add(name, "중복 행", "+".join(keys), bad, labels=df.index)


def unparseable_dates(rep, name, df, col):
    raw = df[col]
    d = to_dates(raw)
    bad = np.array([x is None for x in d]) & raw.notna().to_numpy()
    rep.add(name, "날짜 형식 오류", col, bad, labels=df.index)
    return d


def order(rep, name, df, col):
    """덧붙이기 장부: 날짜가 앞 행보다 이르면 역순."""
    d = pd.to_datetime(df[col], errors="coerce")
    bad = (d < d.cummax().shift(1)).to_numpy()
    rep.add(name, "날짜 역순", col, bad, labels=df.index)


def future(rep, name, df, col, asof):
    d = to_dates(df[col])
    bad = np.array([x is not None and x > asof for x in d])
    rep.add(name, "미래 날짜", col, bad, labels=df.index)


def non_trading(rep, name, df, col):
    d = to_dates(df[col])
    bad = np.array([x is not None and not M.is_trading_day(x) for x in d])
    rep.add(name, "휴장일 날짜", col, bad, labels=[f"{i}:{x}" for i, x in zip(df.index, d)])


def not_after(rep, name, df, a, b, strict=False, check="날짜 순서 역전"):
    """a 가 b 보다 늦으면(또는 strict 면 같아도) 문제. 둘 중 하나라도 비면 넘어간다."""
    da, db = to_dates(df[a]), to_dates(df[b])
    bad = np.array([x is not None and y is not None and (x >= y if strict else x > y) for x, y in zip(da, db)])
    rep.add(name, check, f"{a}≤{b}" if not strict else f"{a}<{b}", bad, labels=df.index)


def positive(rep, name, df, cols):
    for c in cols:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce")
            rep.add(name, "0·음수 가격", c, (v <= 0).to_numpy(), labels=df.index)


def non_negative(rep, name, df, cols):
    for c in cols:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce")
            rep.add(name, "음수", c, (v < 0).to_numpy(), labels=df.index)


def in_range(rep, name, df, col, lo, hi, integer=False):
    v = pd.to_numeric(df[col], errors="coerce")
    bad = (v < lo) | (v > hi)
    if integer:
        bad = bad | (v.notna() & (v % 1 != 0))
    rep.add(name, f"범위 이탈[{lo},{hi}]", col, bad.to_numpy(), labels=df.index)


def jumps(rep, name, df, cols, limit=JUMP_PCT):
    """퍼센트 수익률 열의 절댓값이 limit 초과면 '급변' (분할·자료 오류 의심 표시)."""
    for c in cols:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce")
            rep.add(name, f"급변(절댓값>{limit:g}%)", c, (v.abs() > limit).to_numpy(), labels=df.index)


def price_jumps(rep, name, df, date_col, key_col, price_col, limit=JUMP_PCT):
    """같은 키(종목)의 연속 행 가격 변화가 limit% 를 넘으면 급변."""
    d = df[[date_col, key_col, price_col]].copy()
    d["_d"] = pd.to_datetime(d[date_col], errors="coerce")
    d["_p"] = pd.to_numeric(d[price_col], errors="coerce")
    d = d.sort_values([key_col, "_d"])
    chg = d.groupby(key_col)["_p"].pct_change(fill_method=None).abs() * 100
    bad = pd.Series(False, index=df.index)
    bad.loc[chg.index] = (chg > limit).to_numpy()
    rep.add(name, f"가격 급변>{limit:g}%", price_col, bad.to_numpy(), labels=df.index)


def session_gaps(rep, name, df, col, start=None):
    """매일 쌓이는 장부: 처음~마지막 날짜 사이 거래일 중 빠진 회차."""
    d = sorted({x for x in to_dates(df[col]) if x is not None and (start is None or x >= start)})
    if len(d) < 2:
        return []
    have, miss, cur = set(d), [], d[0]
    while cur < d[-1]:
        cur = M.next_trading_day(cur)
        if cur not in have:
            miss.append(cur.isoformat())
    rep.add(name, "빠진 거래일", col, len(miss), trading_days_between(d[0], d[-1]) + 1)
    if miss:
        rep.issues[-1].samples = miss[:MAX_SAMPLES]
    return miss


def stale_open(rep, name, df, date_col, open_mask, asof, max_days, check="미완료 정체"):
    """open_mask 행(아직 안 끝난 행) 중 date_col 뒤로 거래일 max_days 를 넘긴 행."""
    d = to_dates(df[date_col])
    m = np.asarray(open_mask, dtype=bool)
    bad = np.array([bool(o) and x is not None and trading_days_between(x, asof) > max_days for o, x in zip(m, d)])
    rep.add(name, check, date_col, bad, labels=[f"{i}:{x}" for i, x in zip(df.index, d)])
    return bad


def coverage(rep, name, universe, have, min_pct, check="커버리지 부족"):
    """universe 중 have 에 있는 비율(%). min_pct 미만이면 문제 1건으로 남긴다."""
    u = list(dict.fromkeys(universe))
    hit = sum(t in have for t in u)
    pct = hit / len(u) * 100 if u else 0.0
    rep.add(name, f"{check}<{min_pct:g}%", f"{pct:.1f}%", int(pct < min_pct), len(u))
    return pct


def read_csv(root, rel):
    path = os.path.join(root, rel)
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, dtype=object, compression="infer")


def parse_args(argv):
    root = argv[1] if len(argv) > 1 and not argv[1].startswith("--") else "."
    asof = date.today()
    if "--asof" in argv:
        asof = date.fromisoformat(argv[argv.index("--asof") + 1])
    return root, asof


# ───────── chart-ai 비공개 저장소 결과 파일 ─────────
HORIZONS = (5, 10, 20)   # chart_ai.HORIZONS 와 같다 (사후 수익률 측정 기간, 시험이 같은지 확인)
LIVE_DONE = ("손절", "목표 도달", "기간 만료")


def _params(section):
    import corecfg   # 처음 쓸 때 읽는다 (CORE_DIR 또는 CORE_SAMPLE 필요)
    return corecfg.params(section)


def check_forward(rep, fw, asof):
    n = "results/forward.csv"
    missing(rep, n, fw, ["date", "ticker", "judgment", "close"])
    duplicates(rep, n, fw, ["date", "ticker"])
    unparseable_dates(rep, n, fw, "date")
    future(rep, n, fw, "date", asof)
    non_trading(rep, n, fw, "date")
    positive(rep, n, fw, ["close"])
    jumps(rep, n, fw, [f"ret_{h}d" for h in HORIZONS] + [f"spy_{h}d" for h in HORIZONS])
    for h in HORIZONS:   # h 거래일이 지났는데 사후 수익률이 비어 있으면 채점 누락 (하루 여유)
        stale_open(rep, n, fw, "date", fw[f"ret_{h}d"].isna().to_numpy(), asof, h, check=f"ret_{h}d 미채움")
    live = fw[fw.get("source", pd.Series("live", index=fw.index)).fillna("live") == "live"]
    session_gaps(rep, n + "(live)", live, "date")


def check_signals(rep, s, asof):
    n = "results/signals.csv"
    k = _params("chart_ai")
    missing(rep, n, s, ["signal_date", "ticker", "judgment", "status"])
    duplicates(rep, n, s, ["signal_date", "ticker"])
    for c in ("signal_date", "entry_date", "exit_date"):
        unparseable_dates(rep, n, s, c)
        future(rep, n, s, c, asof)
        non_trading(rep, n, s, c)
    not_after(rep, n, s, "signal_date", "entry_date", strict=True, check="룩어헤드(진입≤신호일)")
    not_after(rep, n, s, "entry_date", "exit_date")
    positive(rep, n, s, ["close", "entry", "stop", "target1", "fill", "exit_price"])
    stale_open(rep, n, s, "signal_date", (s.status == "진행중").to_numpy(), asof,
               int(k["TRIGGER_WINDOW"]) + int(k["MAX_HOLD"]) + 1)


def check_candidates(rep, c, asof):
    n = "results/candidates.csv"
    k = _params("conditions")
    missing(rep, n, c, ["date", "ticker", "condition", "close", "atr", "status"])
    duplicates(rep, n, c, ["date", "ticker", "condition"])
    for col in ("date", "entry_date", "exit_date"):
        unparseable_dates(rep, n, c, col)
        future(rep, n, c, col, asof)
        non_trading(rep, n, c, col)
    not_after(rep, n, c, "date", "entry_date", strict=True, check="룩어헤드(진입≤신호일)")
    not_after(rep, n, c, "entry_date", "exit_date")
    positive(rep, n, c, ["close", "atr", "fill", "exit_price"])
    jumps(rep, n, c, ["return_pct", "spy_return_pct"])
    done = c.status.isin(LIVE_DONE).to_numpy()
    rep.add(n, "완료인데 청산 칸 빔", "exit_date·exit_price·R",
            done & (c.exit_date.isna() | c.exit_price.isna() | c.R.isna()).to_numpy(), labels=c.index)
    stale_open(rep, n, c, "date", (c.status == "진행중").to_numpy(), asof, int(k["MAX_HOLD"]) + 1)
    # 재계산 대조: 기록된 R·수익률·참고 손절가가 기록된 가격으로 다시 계산한 값과 같은가
    # (기록 값은 소수 둘째 자리 반올림이라 그 오차만큼 허용)
    f, x, a, cl = (pd.to_numeric(c[col], errors="coerce") for col in ("fill", "exit_price", "atr", "close"))
    risk = float(k["STOP_ATR"]) * a
    r_tol = 0.006 + 0.01 / risk
    rep.add(n, "R 재계산 불일치", "R", ((pd.to_numeric(c.R, errors="coerce") - (x - f) / risk).abs() > r_tol).to_numpy(),
            labels=c.index)
    ret_tol = 0.006 + 100 * 0.01 / f
    rep.add(n, "수익률 재계산 불일치", "return_pct",
            ((pd.to_numeric(c.return_pct, errors="coerce") - (x / f - 1) * 100).abs() > ret_tol).to_numpy(), labels=c.index)
    rep.add(n, "참고 손절가 재계산 불일치", "stop_ref",
            ((pd.to_numeric(c.stop_ref, errors="coerce") - (cl - risk)).abs() > 0.011).to_numpy(), labels=c.index)


def check_decisions(rep, d):
    n = "results/filter_backtest/decisions.csv"
    missing(rep, n, d, ["signal_date", "ticker", "condition", "decision"])
    duplicates(rep, n, d, ["signal_date", "ticker", "condition"])
    non_trading(rep, n, d, "signal_date")
    in_range(rep, n, d, "p_up", 0, 100)


def check_usage(rep, u):
    n = "results/api_usage.csv"
    missing(rep, n, u, ["date", "kind", "model", "cost_usd"])
    non_negative(rep, n, u, ["cost_usd", "calls", "input_tokens", "output_tokens"])
    daily = u[u.kind == "daily"]
    duplicates(rep, n + "(daily)", daily, ["date", "kind"])     # 같은 자료일 정식 분석 2번 = 중복 실행 비용
    non_trading(rep, n + "(daily)", daily, "date")


def check_trades(rep, t):
    n = "results/rule_backtest/trades.csv.gz"
    missing(rep, n, t, ["condition", "ticker", "signal_date", "entry_date", "exit_date", "fill", "exit_price"])
    duplicates(rep, n, t, ["condition", "ticker", "signal_date"])
    for col in ("signal_date", "entry_date", "exit_date"):
        non_trading(rep, n, t, col)
    not_after(rep, n, t, "signal_date", "entry_date", strict=True, check="룩어헤드(진입≤신호일)")
    not_after(rep, n, t, "entry_date", "exit_date")
    positive(rep, n, t, ["fill", "exit_price"])
    jumps(rep, n, t, ["ret"])


def check_earnings_history(rep, e):
    n = "results/earnings_history.csv"
    missing(rep, n, e, ["ticker", "date"])
    duplicates(rep, n, e, ["ticker", "date"])
    unparseable_dates(rep, n, e, "date")
    in_range(rep, n, e, "hour", 0, 23, integer=True)


def check_repo(root, asof):
    rep = Report()
    steps = [("results/forward.csv", lambda d: check_forward(rep, d, asof)),
             ("results/signals.csv", lambda d: check_signals(rep, d, asof)),
             ("results/candidates.csv", lambda d: check_candidates(rep, d, asof)),
             ("results/filter_backtest/decisions.csv", lambda d: check_decisions(rep, d)),
             ("results/api_usage.csv", lambda d: check_usage(rep, d)),
             ("results/rule_backtest/trades.csv.gz", lambda d: check_trades(rep, d)),
             ("results/earnings_history.csv", lambda d: check_earnings_history(rep, d))]
    for rel, fn in steps:
        d = read_csv(root, rel)
        if d is None:
            rep.add(rel, "파일 없음", "-", 1, 1)
        else:
            fn(d)
    return rep


if __name__ == "__main__":
    root, asof = parse_args(sys.argv)
    print(check_repo(root, asof).markdown())
