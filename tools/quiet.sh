#!/usr/bin/env bash
# 워크플로 단계의 기본 셸. 단계 출력(종목·신호·수치가 섞임)을 공개 실행 화면에 찍지 않고 파일에만 모은다.
# 모은 기록은 tools/save.sh 가 비공개 저장소에 함께 저장한다.
# 사용: defaults.run.shell: bash .engine/tools/quiet.sh {0}
script="$1"
dir="${RUNNER_TEMP:-/tmp}/quiet-logs"
mkdir -p "$dir"
n=$(find "$dir" -name '*.log' | wc -l)
log="$dir/$(printf '%02d' "$((n + 1))").log"
export GITHUB_STEP_SUMMARY="$dir/summary.md"   # 실행 요약도 공개 화면에 뜨므로 비공개 기록으로 돌린다
echo "===== 단계 $((n + 1)) · $(date -u +%FT%TZ)" >"$log"
bash --noprofile --norc -eo pipefail "$script" >>"$log" 2>&1
rc=$?
echo "exit=$rc" >>"$log"
echo "단계 종료 코드 $rc (출력은 비공개 기록에만 남김)"
exit "$rc"
