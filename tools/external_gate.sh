#!/usr/bin/env bash
# 정식 회차 실행 문. 판정은 tools/gate.py (미국 거래일 회차 기준, UTC 날짜 아님). 사용: external_gate.sh <워크플로 파일> <본 작업 이름>
# 공개 화면에는 통과/건너뜀과 회차 날짜·이유 낱말만 찍는다.
set -euo pipefail
python3 "$(dirname "$0")/gate.py" gate "$1" "$2"
