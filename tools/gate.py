"""정식 회차 실행 문(gate)과 점검(status). 표준 라이브러리 + gh 명령만 쓴다.

회차(미국 정규장 거래일) 기준으로 판정한다. UTC 날짜는 쓰지 않는다.
- 실시간 창(장 마감 + 여유 ~ 다음 거래일 장 시작 90분 전) 밖이면 누구 실행이든 분석하지 않는다 (지난 판단 소급 금지).
- 같은 회차를 실제로 처리한 실행(본 작업의 '회차 완료' 단계 성공)이 있으면 다시 돌지 않는다.
  게이트만 통과하고 본 작업이 건너뛰어진 실행(SKIPPED)·자료 미준비·실패는 완료로 세지 않는다.
- 같은 회차 실패는 FAIL_LIMIT 번, 자료 미준비는 NOT_READY_LIMIT 번까지만 다시 시도한다 (무제한 재시도 금지).
- 이력 조회가 불완전하면(한도·API 오류) 판정하지 않고 닫는다 (watchdog 은 UNKNOWN 으로 알림).
- 예약·외부 호출은 변수 AUTORUN=true 일 때만. 손으로 돌린 실행도 창 안에서는 같은 판정을 받는다
  (그 실행이 회차를 정상 처리하면 완료로 인정, 진단만 하고 끝나면 정식 회차를 막지 않음).

본 작업 이름은 '<작업> <회차>' (예: run 2026-12-09), 표시 단계 이름은 DONE_STEP·NOT_READY_STEP.
공개 화면에는 회차 날짜·상태 낱말·건수만 찍는다.

사용:
  python tools/gate.py gate <워크플로 파일> <작업>    → GITHUB_OUTPUT 에 go=·session=
  python tools/gate.py status <워크플로 파일> <작업>  → 상태 한 줄 (watchdog.sh 가 읽음)
시각을 정해 시험할 때는 환경 변수 GATE_NOW=2026-12-09T22:07:00Z.
"""
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import market_session as M  # noqa: E402

DONE_STEP = "회차 완료"
NOT_READY_STEP = "회차 자료 미준비"
FAIL_LIMIT = 2            # 실패한 실행은 AI 호출 비용이 났을 수 있다: 회차당 최대 2번 (예전 구조의 하루 최대 실행 수와 같게)
NOT_READY_LIMIT = 6
MAX_PAGES = 5
MAX_LOOKUPS = 150         # 실행별 작업 조회 상한. 넘으면 조회 불완전 → 닫힘(fail-closed)
LOOKBACK = timedelta(hours=12)   # 창 시작 전에 만들어져 창 안에서 돈 실행도 보려고 앞으로 더 본다


class Incomplete(Exception):
    """조회가 끝까지 안 됨 (쪽수·조회 수 한도, API 오류). 판정하지 않고 닫는다."""


def classify(jobs, job, session):
    """실행 하나의 작업 목록 → 이 회차에 대한 상태 낱말."""
    for j in jobs:
        if j.get("name") != f"{job} {session}":
            continue
        steps = {s.get("name"): s for s in (j.get("steps") or [])}
        if j.get("status") != "completed":
            return "RUNNING"
        if (steps.get(DONE_STEP) or {}).get("conclusion") == "success":
            bad = any(s.get("conclusion") == "failure" for s in steps.values())
            return "PARTIAL" if bad else "SUCCESS"
        if (steps.get(NOT_READY_STEP) or {}).get("conclusion") == "success":
            return "NOT_READY"
        if j.get("conclusion") == "skipped":
            return "SKIPPED"
        return "FAILED"          # 실패·취소·시간 초과, 또는 성공인데 완료 표시가 없음(결과 확인 안 됨)
    return "SKIPPED"             # 게이트가 막았거나 다른 회차 실행


def tally(states):
    c = {k: 0 for k in ("SUCCESS", "PARTIAL", "RUNNING", "FAILED", "NOT_READY", "SKIPPED")}
    for s in states:
        c[s] = c.get(s, 0) + 1
    return c


def summarize(c, window_open):
    """회차 상태 하나로 줄인다: SUCCESS·PARTIAL·RUNNING·BLOCKED·FAILED·NOT_READY·SKIPPED·NOT_RUN."""
    if c["SUCCESS"]:
        return "SUCCESS"
    if c["PARTIAL"]:
        return "PARTIAL"
    if c["RUNNING"]:
        return "RUNNING"
    if c["FAILED"] >= FAIL_LIMIT or c["NOT_READY"] >= NOT_READY_LIMIT:
        return "BLOCKED"
    if c["FAILED"]:
        return "FAILED"
    if c["NOT_READY"]:
        return "NOT_READY"
    if c["SKIPPED"]:
        return "SKIPPED"
    return "NOT_RUN"


def decide(event, via, autorun, now, states):
    """(go, 회차 또는 '', 이유). states 는 이 회차 창 안에서 앞선 실행들의 classify 결과."""
    w = M.window(now)
    if w is None:
        return False, "", "실시간 창 밖 (장 중이거나 다음 장이 이미 열림) — 지난 회차는 소급하지 않음"
    scheduled = event == "schedule" or via == "external"
    if scheduled and autorun != "true":
        return False, "", "AUTORUN 이 꺼져 있음"
    s = w[0].isoformat()
    state = summarize(tally(states), True)
    if state in ("SUCCESS", "PARTIAL"):
        return False, s, f"회차 {s} 이미 처리됨 ({state})"
    if state == "RUNNING":
        return False, s, f"회차 {s} 처리 중인 실행 있음"
    if state == "BLOCKED":
        return False, s, f"회차 {s} 재시도 한도 도달 (BLOCKED)"
    return True, s, f"회차 {s} 처리 ({state} 뒤)"


def _gh(path):
    r = subprocess.run(["gh", "api", path], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def collect(repo, wf, job, session, start, self_id):
    """창 시작 LOOKBACK 전부터 만든 실행을 오래된 것부터 보고 이 회차 상태를 모은다. 완료·처리 중을 만나면 멈춘다.
    쪽수·조회 수 한도에 걸리면 Incomplete (판정 안 함)."""
    since = (start - LOOKBACK).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    runs, complete = [], False
    for page in range(1, MAX_PAGES + 1):
        data = _gh(f"repos/{repo}/actions/workflows/{wf}/runs?per_page=100&page={page}&created=%3E%3D{since}")
        batch = data.get("workflow_runs") or []
        runs += batch
        if len(batch) < 100:
            complete = True
            break
    if not complete:
        raise Incomplete(f"실행 목록이 {MAX_PAGES}쪽을 넘음")
    runs = [r for r in runs if str(r.get("id")) != str(self_id) and r.get("event") in ("schedule", "workflow_dispatch")]
    runs.sort(key=lambda r: r.get("created_at") or "")
    states, lookups = [], 0
    for r in runs:
        if r.get("status") not in ("completed", "in_progress"):
            continue             # 아직 대기 중인 실행: 자기 차례에 스스로 판정한다 (동시 실행은 concurrency 가 막음)
        lookups += 1
        if lookups > MAX_LOOKUPS:
            raise Incomplete(f"작업 조회가 {MAX_LOOKUPS}건을 넘음")
        jobs = _gh(f"repos/{repo}/actions/runs/{r['id']}/jobs?per_page=30").get("jobs") or []
        st = classify(jobs, job, session)
        if st == "SKIPPED" and r.get("status") == "in_progress":
            st = "RUNNING"       # 게이트 단계에 있는 실행: 끝나기 전엔 처리 여부를 모른다
        if st == "SKIPPED" and (r.get("created_at") or "") < start.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"):
            continue             # 창 전에 만들어져 이 회차를 처리하지 않은 실행 (지난 회차 것): 세지 않음
        states.append(st)
        if st in ("SUCCESS", "PARTIAL", "RUNNING"):
            break
    return states


def _now():
    v = os.getenv("GATE_NOW")
    return datetime.fromisoformat(v.replace("Z", "+00:00")) if v else datetime.now(timezone.utc)


def main(argv):
    if len(argv) != 4 or argv[1] not in ("gate", "status"):
        sys.exit("사용: python tools/gate.py gate|status <워크플로 파일> <작업>")
    mode, wf, job = argv[1:]
    repo = os.environ["GITHUB_REPOSITORY"]
    now = _now()
    if mode == "gate":
        w = M.window(now)
        try:
            states = collect(repo, wf, job, w[0].isoformat(), w[1], os.getenv("RUN_ID", "")) if w else []
            go, s, why = decide(os.getenv("EVENT", ""), os.getenv("VIA", ""), os.getenv("AUTORUN", ""), now, states)
        except (Incomplete, subprocess.CalledProcessError, ValueError) as e:
            go, s, why = False, "", f"이력 조회 불완전 — 닫음 ({type(e).__name__})"
        with open(os.getenv("GITHUB_OUTPUT") or "/dev/stdout", "a", encoding="utf-8") as f:
            f.write(f"go={'true' if go else 'false'}\nsession={s if go else ''}\n")
        print(("통과: " if go else "건너뜀: ") + why)
        return 0
    s = M.latest_session(now)
    start, end = M.close_at(s) + M.READY_AFTER, M.open_at(M.next_trading_day(s)) - M.ADMIT_BEFORE_OPEN
    open_ = now < end
    try:
        c = tally(collect(repo, wf, job, s.isoformat(), start, ""))
    except (Incomplete, subprocess.CalledProcessError, ValueError) as e:
        print(f"state=UNKNOWN session={s.isoformat()} window={'open' if open_ else 'closed'} reason={type(e).__name__}")
        return 0
    print(f"state={summarize(c, open_)} session={s.isoformat()} window={'open' if open_ else 'closed'} "
          f"failed={c['FAILED']} not_ready={c['NOT_READY']} skipped={c['SKIPPED']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
