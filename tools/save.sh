#!/usr/bin/env bash
# 결과와 실행 기록을 비공개 저장소(현재 폴더)에 저장한다. 공개 화면에는 성공·실패만 찍는다.
# 사용: bash .engine/tools/save.sh <커밋 제목> <저장할 경로...>   (ONLY_LOGS=true 면 실행 기록만)
set -uo pipefail
title="$1"; shift
dir="${RUNNER_TEMP:-/tmp}/quiet-logs"
{
  stamp="$(date -u +%Y%m%dT%H%M%SZ)-${GITHUB_RUN_ID:-local}-${GITHUB_JOB:-job}"
  if compgen -G "$dir/*.log" >/dev/null; then
    mkdir -p "logs/${GITHUB_JOB:-run}"
    cat "$dir"/*.log >"logs/${GITHUB_JOB:-run}/$stamp.log"
    [ -f "$dir/summary.md" ] && cp "$dir/summary.md" "logs/${GITHUB_JOB:-run}/$stamp.summary.md"
  fi
  git config user.name "github-actions[bot]"
  git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
  [ "${ONLY_LOGS:-false}" = "true" ] && set --        # 실패한 실행: 결과는 두고 실행 기록만 저장
  for p in "$@" logs; do [ -e "$p" ] && git add -- "$p"; done
  if git diff --cached --quiet; then
    rc=0
  else
    git commit -q -m "$title $(date -u +%F)"
    rc=1
    for i in 1 2 3; do
      if git pull -q --rebase -X theirs origin main && git push -q origin HEAD:main; then rc=0; break; fi
      sleep 5
    done
  fi
} >/dev/null 2>&1
echo "저장 종료 코드 $rc"
exit "$rc"
