"""
AI 채점 기준 날짜 (미래 참조 편향 방지) — docs/평가기준_미래참조편향.md

모델 학습 마감 이전 기간의 AI 결과는 '오염 구간'으로 표시하고 공식 성적에서 뺀다.
규칙만 쓰는 쪽(conditions.py, rule_backtest.py)에는 적용하지 않는다.
anthropic 등 외부 의존 없음 → AI 호출을 막아둔 진단 스크립트에서도 import 가능.
"""
import pandas as pd

# 모델 ID → 공식 채점 시작일 (학습 데이터 마감 다음 날). 모델을 추가하면 여기와 문서 표에 한 줄 추가.
OFFICIAL_FROM = {
    "claude-haiku-5-5": "2026-07-01",   # 학습 데이터 마감 2026년 6월 (공식 문서 확인)
    "claude-haiku-4-5": "2025-08-01",   # 학습 데이터 마감 2025년 7월
}
# model 열이 생기기 전 기록은 모두 이 모델로 만든 것 (results/api_usage.csv로 확인)
LEGACY_MODEL = "claude-haiku-5-5"
FLAG = "오염"


def official_from(model):
    """모델의 공식 채점 시작일(YYYY-MM-DD). 표에 없는 모델이면 실행을 멈춘다."""
    if model not in OFFICIAL_FROM:
        raise SystemExit(f"⚠ 모델 '{model}'의 학습 마감 기준 날짜가 없습니다. "
                         f"model_cutoff.py의 OFFICIAL_FROM과 docs/평가기준_미래참조편향.md에 추가하세요.")
    return OFFICIAL_FROM[model]


def models_of(df):
    """df의 model 열 (없거나 비어 있으면 LEGACY_MODEL)"""
    m = df["model"] if "model" in df else pd.Series(index=df.index, dtype=object)
    return m.where(m.notna() & (m.astype(str) != ""), LEGACY_MODEL).astype(str)


def contaminated(df, date_col):
    """행별 오염 여부 (판단일 < 그 행 모델의 공식 채점 시작일)"""
    if len(df) == 0:
        return pd.Series(dtype=bool, index=df.index)
    start = models_of(df).map(official_from)
    return df[date_col].astype(str).str[:10] < start


def mark(df, date_col):
    """model(빈칸은 LEGACY_MODEL로 채움)과 오염 열을 붙인 사본"""
    df = df.copy()
    df["model"] = models_of(df)
    df[FLAG] = contaminated(df, date_col)
    return df


def official(df, date_col, model=None):
    """공식 성적용 행만: 오염 아님 + (model을 주면) 그 모델로 만든 기록만 — 모델끼리 섞지 않음"""
    if len(df) == 0:
        return df
    keep = ~contaminated(df, date_col)
    if model is not None:
        keep &= models_of(df) == model
    return df[keep]
