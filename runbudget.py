"""실행 1회 API 예산 상한 읽기 (2026-12-11 감사).

워크플로 입력(budget)이 그대로 환경 변수로 들어온다. 값이 숫자가 아니거나(nan·inf 포함) 0 이하이면
비용 비교(`spent >= 상한`)가 항상 거짓이 되어 상한 없이 돌 수 있으므로 실행 전에 멈춘다.
빈 값이면 기본값을 쓴다. 기본값·상한 크기는 바꾸지 않는다 (이 모듈은 형식만 검사).
"""
import math
import os


def usd(env_name: str, default: str) -> float:
    raw = (os.environ.get(env_name) or "").strip() or default
    try:
        v = float(raw)
    except ValueError:
        v = float("nan")
    if not math.isfinite(v) or v <= 0:
        raise SystemExit(f"{env_name} 값이 올바른 금액이 아님 — 비용 상한 없이 돌지 않도록 실행하지 않음")
    return v
