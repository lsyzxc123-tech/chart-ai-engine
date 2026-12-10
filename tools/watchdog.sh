#!/usr/bin/env bash
# 정식 회차 점검. 사용: watchdog.sh <워크플로 파일> <본 작업 이름>
# 판정은 tools/gate.py status (미국 거래일 회차 기준). 게이트만 통과하고 본 작업이 건너뛰어진 실행(SKIPPED)은 완료로 세지 않는다.
# - SUCCESS·RUNNING: 아무것도 안 함
# - 창 안인데 NOT_RUN·SKIPPED·NOT_READY: 한 번만 다시 걸고(게이트가 중복을 막음) 텔레그램으로 알림
# - FAILED·PARTIAL·BLOCKED: 알림만 (다시 돌리지 않음)
# - 창이 지났는데 처리 안 됨: 놓친 회차로 알림만 (지난 판단을 소급해 만들지 않음)
# - UNKNOWN(이력 조회 불완전): 알림만
# 공개 화면에는 상태 낱말·회차 날짜·건수만 찍는다. 결과·수치는 다루지 않는다.
set -euo pipefail
wf="$1"; job="$2"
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

line="$(GATE_NOW="${WATCHDOG_NOW:-}" python3 "$(dirname "$0")/gate.py" status "$wf" "$job")"
echo "$line"
state="$(sed -n 's/.*state=\([A-Z_]*\).*/\1/p' <<<"$line")"
session="$(sed -n 's/.*session=\([0-9-]*\).*/\1/p' <<<"$line")"
win="$(sed -n 's/.*window=\([a-z]*\).*/\1/p' <<<"$line")"

case "$state" in
  SUCCESS|RUNNING) echo "정상" ;;
  PARTIAL) notify "⚠️ $name: 회차 $session 처리는 됐지만 일부 단계가 실패했어. 기록은 비공개 저장소 logs/ 에 있어." ;;
  BLOCKED) notify "⛔ $name: 회차 $session 재시도 한도에 걸려 멈췄어. 기록은 비공개 저장소 logs/ 에 있어." ;;
  FAILED) notify "❌ $name: 회차 $session 실행이 실패했어. 기록은 비공개 저장소 logs/ 에 있어." ;;
  NOT_RUN|SKIPPED|NOT_READY)
    if [ "$win" = "open" ]; then
      # via=external: 다시 건 실행도 예약 호출로 취급돼 게이트가 AUTORUN 을 확인한다 (수동 실행으로 AUTORUN=false 우회 방지)
      gh api -X POST "repos/$repo/actions/workflows/$wf/dispatches" -f ref=main -f 'inputs[via]=external'
      notify "⚠️ $name: 회차 $session 이 아직 처리 안 돼서($state) 한 번 다시 걸었어. 반복되면 확인 필요."
    else
      notify "⚠️ $name: 회차 $session 을 놓쳤어($state). 지난 회차라 다시 돌리지 않아."
    fi ;;
  UNKNOWN) notify "❓ $name: 회차 $session 이력 조회가 불완전해서 판정 못 했어. 다시 걸지 않아." ;;
  *) notify "❓ $name: 점검 결과를 읽지 못했어."; exit 1 ;;
esac
