"""실행 1회 API 예산 상한 읽기 (2026-12-11 감사, 보강).

워크플로 입력(budget)이 그대로 환경 변수로 들어온다. 값이 숫자가 아니거나(nan·inf 포함) 0 이하이면
비용 비교(`spent >= 상한`)가 항상 거짓이 되어 상한 없이 돌 수 있으므로 실행 전에 멈춘다.
빈 값이면 기본값을 쓴다. 기본값·상한 크기는 바꾸지 않는다 (이 모듈은 형식만 검사).

보강: 파이썬 `float()` 은 `1_0`, 전각·아랍 숫자(`１０`), `1e300` 도 받는다. 사람이 쓴 금액으로 보기 어려운 형태이므로
ASCII 숫자와 소수점만 허용한다(부호·지수·밑줄·공백 안쪽 불가). `max_usd` 를 주면 그 위의 값도 멈춘다(값은 호출하는 쪽이
비공개 설정에서 읽어 넘긴다; 이 파일에는 숫자를 두지 않는다).
"""
import os
import re

_AMOUNT = re.compile(r"[0-9]+(\.[0-9]+)?")


def usd(env_name: str, default: str, max_usd: float | None = None) -> float:
    raw = (os.environ.get(env_name) or "").strip() or default
    v = float("nan")
    if raw.isascii() and _AMOUNT.fullmatch(raw):
        v = float(raw)
    if not (v > 0 and v != float("inf")):  # nan, inf, 0 and anything the pattern refused all end here
        raise SystemExit(f"{env_name} 값이 올바른 금액이 아님 — 비용 상한 없이 돌지 않도록 실행하지 않음")
    if max_usd is not None and (not (max_usd > 0) or v > max_usd):
        raise SystemExit(f"{env_name} 값이 허용 최대 금액을 넘음 — 실행하지 않음")
    return v
