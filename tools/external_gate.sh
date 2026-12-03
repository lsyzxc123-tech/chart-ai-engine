#!/usr/bin/env bash
# 외부 예약(cron-job.org 등)이나 GitHub 예약이 같은 날 겹쳐도 한 번만 돌게 하는 문. 사용: gate.sh <워크플로 파일>
# 열림(go=true): 사람이 손으로 돌렸을 때(via 비어 있음).
# 닫힘(go=false): 예약·외부 호출인데 (1) 변수 AUTORUN 이 true 가 아니거나 (2) 오늘(UTC) 이미 성공했거나 도는 중인 실행이 있을 때.
# 공개 화면에는 실행 상태만 찍는다.
set -euo pipefail
wf="$1"
out="${GITHUB_OUTPUT:-/dev/stdout}"
if [ "${EVENT:-}" != "schedule" ] && [ "${VIA:-}" != "external" ]; then
  echo "go=true" >> "$out"; echo "수동 실행: 통과"; exit 0
fi
if [ "${AUTORUN:-}" != "true" ]; then
  echo "go=false" >> "$out"; echo "AUTORUN 이 꺼져 있어 건너뜀"; exit 0
fi
since="$(date -u +%Y-%m-%d)T00:00:00Z"
n=$(gh api "repos/${GITHUB_REPOSITORY:?}/actions/workflows/$wf/runs?per_page=50&created=%3E%3D$since" \
  --jq "[.workflow_runs[] | select(.id != ${RUN_ID:?}) | select(.event==\"schedule\" or .event==\"workflow_dispatch\") | select(.status!=\"completed\" or .conclusion==\"success\")] | length")
if [ "$n" -gt 0 ]; then
  echo "go=false" >> "$out"; echo "오늘 이미 성공했거나 도는 실행이 ${n}건 있어 건너뜀"
else
  echo "go=true" >> "$out"; echo "오늘 실행 없음: 통과"
fi
