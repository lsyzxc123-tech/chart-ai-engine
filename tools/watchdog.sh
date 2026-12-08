#!/usr/bin/env bash
# 오늘 정기 실행 점검. 사용: watchdog.sh <워크플로 파일> <오늘 UTC 기준 예약 시각 HH:MM>
# - 오늘 실행이 하나도 없으면(예약이 안 뜸) 수동 실행을 걸고 텔레그램으로 알린다.
# - 오늘 실행이 전부 실패했으면 텔레그램으로 알린다(다시 돌리지는 않는다).
# - 성공했거나 도는 중이면 아무것도 안 한다.
# 공개 화면에는 실행 상태만 찍는다. 결과·수치는 다루지 않는다.
set -euo pipefail
wf="$1"
# GitHub 예약이 몇 시간 늦게 떠서 UTC 날짜가 넘어가도, '가장 최근 예약 시각' 기준으로 본다
# (날짜만 오늘로 잡으면 늦게 뜬 점검이 어제 정상 실행을 못 보고 헛재실행함 — 2026-12-08 사고).
now="${WATCHDOG_NOW:-$(date -u +%Y-%m-%dT%H:%M:%SZ)}"
since="${now%%T*}T$2:00Z"
if [[ "$now" < "$since" ]]; then
  since="$(date -u -d "${since%%T*} -1 day" +%Y-%m-%d)T$2:00Z"
fi
dow="$(date -u -d "${since%%T*}" +%u)"
if [ "$dow" -ge 6 ]; then   # 예약은 평일만. 마지막 예약 시각이 주말이면 점검할 게 없다
  echo "마지막 예약 시각 $since 이 주말이라 점검 없음"; exit 0
fi
repo="${GITHUB_REPOSITORY:?}"
name="${repo#*/}"

# 매매 부서 알림은 별도 방으로: TG_TRADING_TOKEN·TG_TRADING_CHAT 이 있으면 그쪽, 없으면 기존 방으로 보낸다.
TG_TOKEN="${TG_TRADING_TOKEN:-${TG_TOKEN:-}}"
TG_CHAT="${TG_TRADING_CHAT:-${TG_CHAT:-}}"

notify() {
  if [ -z "${TG_TOKEN:-}" ] || [ -z "${TG_CHAT:-}" ]; then
    echo "텔레그램 비밀값이 없어 알림을 못 보냄: $1"
    return 1
  fi
  curl -sS --fail -o /dev/null "https://api.telegram.org/bot${TG_TOKEN}/sendMessage" \
    --data-urlencode "chat_id=${TG_CHAT}" --data-urlencode "text=$1" \
    || { echo "텔레그램 전송 실패"; return 1; }
  echo "알림 보냄: $1"
}

if [ "${TEST_ONLY:-false}" = "true" ]; then
  notify "✅ $name: 점검 알림 시험 메시지야. 이게 보이면 텔레그램 설정 끝."
  exit $?
fi

states=$(gh api "repos/$repo/actions/workflows/$wf/runs?per_page=20&created=%3E%3D$since" \
  --jq '.workflow_runs[] | select(.event=="schedule" or .event=="workflow_dispatch") | .status + ":" + (.conclusion // "")')
echo "오늘($since 이후) $wf 실행: ${states:-없음}" | tr '\n' ' '; echo

if [ -z "$states" ]; then
  gh api -X POST "repos/$repo/actions/workflows/$wf/dispatches" -f ref=main
  notify "⚠️ $name: 오늘 예약 실행이 안 떠서 자동으로 다시 돌렸어. 반복되면 확인 필요."
elif grep -qE '^completed:success$|^(queued|in_progress|waiting|pending|requested):' <<<"$states"; then
  echo "정상"
else
  notify "❌ $name: 오늘 실행이 실패했어. 기록은 비공개 저장소 logs/ 에 있어."
fi
