"""회차(미국 거래일) 기준 실행 문·점검 시험. 실제 GitHub·시세 호출 없음."""
import json
import os
import re
import stat
import subprocess
import sys
from datetime import date, datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import market_session as M  # noqa: E402
import gate as G  # noqa: E402

WF = "chart-ai.yml"
JOB = "run"


def t(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def d(s):
    return date.fromisoformat(s)


# ───────── 달력 (NYSE 공식 발표 2026~2028 과 대조) ─────────
OFFICIAL_HOLIDAYS = {
    2026: ["2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19",
           "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25"],
    2027: ["2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18",
           "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24"],
    2028: ["2028-01-17", "2028-02-21", "2028-04-14", "2028-05-29", "2028-06-19", "2028-07-04",
           "2028-09-04", "2028-11-23", "2028-12-25"],
}
OFFICIAL_EARLY = {2026: ["2026-11-27", "2026-12-24"], 2027: ["2027-11-26"], 2028: ["2028-07-03", "2028-11-24"]}


def test_holidays_match_official_calendar():
    for y, days in OFFICIAL_HOLIDAYS.items():
        assert M.holidays(y) == {d(x) for x in days}, y


def test_early_closes_match_official_calendar():
    for y, days in OFFICIAL_EARLY.items():
        assert M.early_closes(y) == {d(x) for x in days}, y


def test_new_year_on_saturday_is_not_observed_on_friday():
    assert M.is_trading_day(d("2027-12-31"))


def test_special_closure_is_not_a_trading_day():
    assert not M.is_trading_day(d("2025-01-09"))


def test_close_time_follows_daylight_saving():
    assert M.close_at(d("2026-03-06")).astimezone(timezone.utc).hour == 21   # 동부 표준시
    assert M.close_at(d("2026-03-09")).astimezone(timezone.utc).hour == 20   # 서머타임 (3-8 시작)
    assert M.close_at(d("2026-11-02")).astimezone(timezone.utc).hour == 21   # 서머타임 끝 (11-1)
    assert M.close_at(d("2026-11-27")).astimezone(timezone.utc).hour == 18   # 조기 폐장 13:00 EST


# ───────── 실시간 창 ─────────
def s(now):
    w = M.window(t(now))
    return w[0].isoformat() if w else None


def test_window_normal_schedule():
    assert s("2026-12-09T22:07:00Z") == "2026-12-09"


def test_window_not_ready_before_close_buffer():
    assert s("2026-12-09T21:30:00Z") is None    # 장 마감 30분 뒤: 그날 자료 반영 전, 전 회차 창은 이미 닫힘


def test_window_survives_utc_midnight():
    assert s("2026-12-09T23:59:00Z") == "2026-12-09"
    assert s("2026-12-10T00:01:00Z") == "2026-12-09"


def test_window_late_schedule_next_utc_day_still_same_session():
    # 12-08 사고: 22:07 UTC 예약이 다음 UTC 날짜 06:41 에 뜸 → 같은 회차로 처리해야 함
    assert s("2026-12-10T06:41:00Z") == "2026-12-09"


def test_window_closes_before_next_open():
    assert s("2026-12-10T12:59:00Z") == "2026-12-09"
    assert s("2026-12-10T13:00:00Z") is None     # 장 시작(14:30 UTC) 90분 전부터 새 실행 안 받음
    assert s("2026-12-10T14:30:00Z") is None     # 09:30 EST 장 시작 = 지난 회차 소급 금지
    assert s("2026-12-10T16:00:00Z") is None     # 장 중


def test_window_over_weekend_and_holiday():
    assert s("2026-12-12T10:00:00Z") == "2026-12-11"         # 토요일 → 금요일 회차
    assert s("2026-11-26T22:07:00Z") == "2026-11-25"         # 추수감사절 예약 → 전날 회차 창
    assert s("2026-07-06T11:59:00Z") == "2026-07-02"         # 7-3 휴장 + 주말 → 월요일 장 시작 90분 전까지
    assert s("2026-07-06T12:00:00Z") is None


def test_window_early_close_and_summer_time():
    assert s("2026-11-27T18:30:00Z") is None                 # 13:00 EST 마감 + 30분
    assert s("2026-11-27T19:01:00Z") == "2026-11-27"
    assert s("2026-07-02T20:30:00Z") is None                 # 서머타임 16:00 EDT = 20:00 UTC, 여유 전
    assert s("2026-07-02T21:01:00Z") == "2026-07-02"


# ───────── 분석 단계 진행 판정 (전략 출력 동일성) ─────────
def test_should_process_without_target_is_unchanged():
    for dd in (d("2026-12-08"), d("2026-12-09")):
        for today in (d("2026-12-08"), d("2026-12-09")):
            for manual in (False, True):
                old = not (dd != today and not manual)   # 예전 코드의 조건 그대로
                assert M.should_process(dd, today, manual, "") == old


def test_should_process_with_target_needs_exact_data_date():
    assert M.should_process(d("2026-12-09"), d("2026-12-10"), False, "2026-12-09")
    assert not M.should_process(d("2026-12-08"), d("2026-12-09"), True, "2026-12-09")   # 수동이어도 자료 미준비는 안 함
    assert not M.should_process(d("2026-12-10"), d("2026-12-10"), False, "2026-12-09")  # 다음 날 봉이 섞이면 안 함


def test_scripts_keep_old_gate_when_no_target():
    for f in ("chart_ai.py", "scan.py"):
        src = open(os.path.join(ROOT, f), encoding="utf-8").read()
        assert "market_session.should_process(data_date, today_et, manual, target)" in src, f
        assert 'os.getenv("TARGET_SESSION", "")' in src, f


# ───────── 작업 목록 → 상태 ─────────
def job(session, status="completed", conclusion="success", steps=()):
    return {"name": f"{JOB} {session}" if session is not None else f"{JOB} ", "status": status,
            "conclusion": conclusion, "steps": [{"name": n, "conclusion": c} for n, c in steps]}


GATE = {"name": "gate", "status": "completed", "conclusion": "success", "steps": []}
S = "2026-12-09"


def test_classify_states():
    done = job(S, steps=[("관심 종목 분석", "success"), (G.DONE_STEP, "success")])
    assert G.classify([GATE, done], JOB, S) == "SUCCESS"
    part = job(S, steps=[("조건 스캔", "failure"), (G.DONE_STEP, "success")])
    assert G.classify([GATE, part], JOB, S) == "PARTIAL"
    nr = job(S, steps=[(G.DONE_STEP, "skipped"), (G.NOT_READY_STEP, "success")])
    assert G.classify([GATE, nr], JOB, S) == "NOT_READY"
    assert G.classify([GATE, job(None, conclusion="skipped")], JOB, S) == "SKIPPED"   # 게이트 성공 뒤 본 작업 건너뜀
    assert G.classify([GATE], JOB, S) == "SKIPPED"
    assert G.classify([GATE, job(S, status="in_progress", conclusion=None)], JOB, S) == "RUNNING"
    assert G.classify([GATE, job(S, conclusion="failure")], JOB, S) == "FAILED"
    assert G.classify([GATE, job(S, conclusion="cancelled")], JOB, S) == "FAILED"     # 강제 종료
    assert G.classify([GATE, job(S, conclusion="timed_out")], JOB, S) == "FAILED"
    assert G.classify([GATE, job(S, steps=[("관심 종목 분석", "success")])], JOB, S) == "FAILED"  # 성공인데 완료 표시 없음
    assert G.classify([GATE, job("2026-12-08", steps=[(G.DONE_STEP, "success")])], JOB, S) == "SKIPPED"  # 다른 회차


# ───────── 실행 문 판정 ─────────
NOW = t("2026-12-09T22:07:00Z")


def go(event, via, states, autorun="true", now=NOW):
    return G.decide(event, via, autorun, now, states)[:2]


def test_gate_normal_schedule():
    assert go("schedule", "", []) == (True, S)


def test_gate_blocks_duplicate_and_concurrent():
    assert go("workflow_dispatch", "external", ["SUCCESS"]) == (False, S)
    assert go("workflow_dispatch", "external", ["PARTIAL"]) == (False, S)
    assert go("schedule", "", ["RUNNING"]) == (False, S)


def test_manual_diagnosis_does_not_block_schedule():
    assert go("schedule", "", ["NOT_READY", "SKIPPED"]) == (True, S)


def test_manual_normal_run_counts_as_done():
    assert go("schedule", "", ["SUCCESS"]) == (False, S)    # 같은 회차 수동 실행이 처리했으면 인정


def test_gate_skipped_runs_do_not_count():
    assert go("workflow_dispatch", "external", ["SKIPPED"] * 30) == (True, S)


def test_retry_after_failure_is_capped():
    assert go("schedule", "", ["FAILED"]) == (True, S)
    assert go("schedule", "", ["FAILED"] * (G.FAIL_LIMIT - 1)) == (True, S)
    assert go("schedule", "", ["FAILED"] * G.FAIL_LIMIT) == (False, S)
    assert go("schedule", "", ["NOT_READY"] * G.NOT_READY_LIMIT) == (False, S)


def test_autorun_off_blocks_scheduled_but_not_manual():
    assert go("schedule", "", [], autorun="") == (False, "")
    assert go("workflow_dispatch", "external", [], autorun="false") == (False, "")
    assert go("workflow_dispatch", "", [], autorun="") == (True, S)


def test_outside_window_blocks_everyone():
    for now in ("2026-12-10T15:00:00Z", "2026-12-09T21:30:00Z"):
        assert go("workflow_dispatch", "", [], now=t(now)) == (False, "")
        assert go("schedule", "", [], now=t(now)) == (False, "")


def test_replay_2026_12_08_incident():
    # 늦게 뜬 예약(다음 UTC 날 06:41)이 전날 회차를 처리하고, 그날 저녁 정식 회차는 막히지 않아야 함
    assert go("schedule", "", [], now=t("2026-12-09T06:41:00Z")) == (True, "2026-12-08")
    assert go("workflow_dispatch", "external", [], now=t("2026-12-09T22:07:00Z")) == (True, "2026-12-09")


def test_holiday_schedule_fire_does_not_rerun_done_session():
    assert go("schedule", "", ["SUCCESS"], now=t("2026-11-26T22:07:00Z")) == (False, "2026-11-25")


def test_summarize_states():
    c = G.tally
    assert G.summarize(c([]), True) == "NOT_RUN"
    assert G.summarize(c(["SKIPPED"]), True) == "SKIPPED"
    assert G.summarize(c(["SKIPPED", "NOT_READY"]), True) == "NOT_READY"
    assert G.summarize(c(["FAILED", "SKIPPED"]), True) == "FAILED"
    assert G.summarize(c(["FAILED"] * G.FAIL_LIMIT), True) == "BLOCKED"
    assert G.summarize(c(["FAILED", "SUCCESS"]), True) == "SUCCESS"


# ───────── GitHub 조회 (가짜 응답) ─────────
def fake_runs(runs, jobs):
    calls = []

    def _gh(path):
        calls.append(path)
        if "/jobs" in path:
            rid = int(re.search(r"runs/(\d+)/jobs", path).group(1))
            return {"jobs": jobs.get(rid, [GATE])}
        page = int(re.search(r"[?&]page=(\d+)", path).group(1))
        return {"workflow_runs": runs if page == 1 else []}
    return _gh, calls


def run(i, created, status="completed", event="workflow_dispatch"):
    return {"id": i, "created_at": created, "status": status, "event": event}


def test_collect_oldest_first_and_stops_at_done(monkeypatch):
    runs = [run(3, "2026-12-09T22:20:00Z"), run(1, "2026-12-09T22:07:00Z", event="schedule"),
            run(2, "2026-12-09T22:10:00Z"), run(9, "2026-12-09T22:30:00Z"), run(4, "2026-12-09T22:25:00Z", "queued")]
    jobs = {1: [GATE, job(S, conclusion="failure")], 2: [GATE, job(S, steps=[(G.DONE_STEP, "success")])]}
    _gh, calls = fake_runs(runs, jobs)
    monkeypatch.setattr(G, "_gh", _gh)
    states = G.collect("o/r", WF, JOB, S, t("2026-12-09T22:00:00Z"), self_id=9)
    assert states == ["FAILED", "SUCCESS"]
    assert not any("runs/3/jobs" in c or "runs/9/jobs" in c or "runs/4/jobs" in c for c in calls)
    assert "created=%3E%3D2026-12-09T10:00:00Z" in calls[0]   # 창 시작 12시간 전부터


def test_collect_in_progress_gate_counts_as_running(monkeypatch):
    _gh, _ = fake_runs([run(5, "2026-12-09T22:07:00Z", "in_progress")], {5: [GATE]})
    monkeypatch.setattr(G, "_gh", _gh)
    assert G.collect("o/r", WF, JOB, S, t("2026-12-09T22:00:00Z"), self_id="") == ["RUNNING"]


# ───────── 워크플로·점검 스크립트 ─────────
def test_workflow_wires_session_markers():
    s = open(os.path.join(ROOT, ".github", "workflows", WF), encoding="utf-8").read()
    assert "bash tools/external_gate.sh chart-ai.yml run" in s
    assert "session: ${{ steps.g.outputs.session }}" in s
    assert "name: run ${{ needs.gate.outputs.session }}" in s
    assert f"- name: {G.DONE_STEP}" in s and f"- name: {G.NOT_READY_STEP}" in s
    assert s.count("TARGET_SESSION: ${{ needs.gate.outputs.session }}") == 2
    assert "id: ai" in s and "steps.ai.outputs.state" in s
    w = open(os.path.join(ROOT, ".github", "workflows", "watchdog.yml"), encoding="utf-8").read()
    assert "bash tools/watchdog.sh chart-ai.yml run" in w


def _watchdog(tmp_path, now, runs, jobs):
    """가짜 gh 로 watchdog.sh 를 돌린다. 반환: (종료 코드, 출력, 다시 걸기 호출 수)"""
    fixture = tmp_path / "fx.json"
    fixture.write_text(json.dumps({"runs": runs, "jobs": {str(k): v for k, v in jobs.items()}}))
    log = tmp_path / "posts"
    gh = tmp_path / "gh"
    gh.write_text(f"""#!{sys.executable}
import json, re, sys
fx = json.load(open({str(fixture)!r}))
a = sys.argv[1:]
if "-X" in a:
    open({str(log)!r}, "a").write(" ".join(a) + "\\n"); sys.exit(0)
p = a[-1]
m = re.search(r"runs/(\\d+)/jobs", p)
if m:
    print(json.dumps({{"jobs": fx["jobs"].get(m.group(1), [])}}))
else:
    print(json.dumps({{"workflow_runs": fx["runs"] if "&page=1&" in p else []}}))
""")
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "GITHUB_REPOSITORY": "o/chart-ai-engine",
           "WATCHDOG_NOW": now}
    for k in ("TG_TOKEN", "TG_CHAT", "TG_TRADING_TOKEN", "TG_TRADING_CHAT"):
        env.pop(k, None)
    r = subprocess.run(["bash", os.path.join(ROOT, "tools", "watchdog.sh"), WF, JOB], env=env,
                       capture_output=True, text=True)
    posts = log.read_text().count("dispatches") if log.exists() else 0
    return r.returncode, r.stdout, posts


def test_watchdog_success_does_nothing(tmp_path):
    rc, out, posts = _watchdog(tmp_path, "2026-12-09T23:50:00Z", [run(1, "2026-12-09T22:07:00Z", event="schedule")],
                               {1: [GATE, job(S, steps=[(G.DONE_STEP, "success")])]})
    assert rc == 0 and "state=SUCCESS" in out and "정상" in out and posts == 0


def test_watchdog_skipped_is_not_done_and_reruns_once(tmp_path):
    rc, out, posts = _watchdog(tmp_path, "2026-12-09T23:50:00Z", [run(1, "2026-12-09T22:07:00Z")],
                               {1: [GATE, job(None, conclusion="skipped")]})
    assert "state=SKIPPED" in out and "window=open" in out and posts == 1


def test_watchdog_failed_notifies_without_rerun(tmp_path):
    rc, out, posts = _watchdog(tmp_path, "2026-12-09T23:50:00Z", [run(1, "2026-12-09T22:07:00Z")],
                               {1: [GATE, job(S, conclusion="failure")]})
    assert "state=FAILED" in out and posts == 0


def test_watchdog_late_after_open_does_not_backfill(tmp_path):
    rc, out, posts = _watchdog(tmp_path, "2026-12-10T15:10:00Z", [], {})
    assert "state=NOT_RUN" in out and "session=2026-12-09" in out and "window=closed" in out and posts == 0


def test_cli_window():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "market_session.py"), "window", "--now",
                        "2026-12-10T06:41:00Z"], capture_output=True, text=True)
    assert r.stdout.strip() == "2026-12-09"


def test_done_marker_needs_saved_results():
    # 실행은 성공했지만 결과 저장이 실패하면 완료로 세지 않아야 함 → 완료 표시는 저장 단계 뒤, 조건에 always() 없음
    s = open(os.path.join(ROOT, ".github", "workflows", WF), encoding="utf-8").read()
    save, done = s.index("- name: 결과·실행 기록 저장"), s.index(f"- name: {G.DONE_STEP}")
    assert save < done
    assert "always()" not in s[done:s.index(f"- name: {G.NOT_READY_STEP}")]


# ───────── 재심사 추가 검증 (12-10) ─────────
def test_gate_passed_near_window_end_but_analysis_late_is_refused():
    # 창 끝 직전에 게이트를 통과해도, 실행 대기 때문에 분석이 장 시작 30분 전 이후에 시작하면 하지 않음
    assert go("schedule", "", [], now=t("2026-12-10T12:59:00Z")) == (True, S)
    assert not M.too_late(S, t("2026-12-10T13:59:00Z"))
    assert M.too_late(S, t("2026-12-10T14:00:00Z"))
    assert M.too_late(S, t("2026-12-10T15:00:00Z"))   # 장 시작 뒤 분석·저장 불가


def test_scripts_check_too_late_before_data_gate():
    for f in ("chart_ai.py", "scan.py"):
        src = open(os.path.join(ROOT, f), encoding="utf-8").read()
        assert src.index("market_session.too_late(target") < src.index("market_session.should_process(")


def test_run_created_before_window_but_done_inside_counts(monkeypatch):
    # 창 시작(22:00 UTC) 전에 만들어져 대기하다 창 안에서 이 회차를 처리한 실행 → 완료로 봐야 중복 없음
    runs = [run(1, "2026-12-09T21:55:00Z", event="schedule")]
    _gh, calls = fake_runs(runs, {1: [GATE, job(S, steps=[(G.DONE_STEP, "success")])]})
    monkeypatch.setattr(G, "_gh", _gh)
    assert G.collect("o/r", WF, JOB, S, t("2026-12-09T22:00:00Z"), self_id="") == ["SUCCESS"]
    assert "created=%3E%3D2026-12-09T10:00:00Z" in calls[0]   # 12시간 앞까지 조회


def test_previous_session_runs_are_not_counted(monkeypatch):
    runs = [run(1, "2026-12-09T08:00:00Z"), run(2, "2026-12-09T09:00:00Z")]
    jobs = {1: [GATE, job("2026-12-08", steps=[(G.DONE_STEP, "success")])], 2: [GATE, job(None, conclusion="skipped")]}
    _gh, _ = fake_runs(runs, jobs)
    monkeypatch.setattr(G, "_gh", _gh)
    assert G.collect("o/r", WF, JOB, S, t("2026-12-09T22:00:00Z"), self_id="") == []


def test_incomplete_history_closes_gate(monkeypatch, tmp_path):
    many = [run(i, "2026-12-09T22:%02d:00Z" % (i % 60)) for i in range(100)]
    _gh, _ = fake_runs(many, {})
    monkeypatch.setattr(G, "_gh", lambda p: {"workflow_runs": many} if "/runs?" in p else {"jobs": [GATE]})
    try:
        G.collect("o/r", WF, JOB, S, t("2026-12-09T22:00:00Z"), self_id="")
        raise AssertionError("쪽수 한도에서 멈춰야 함")
    except G.Incomplete:
        pass
    few = [run(i, "2026-12-09T22:30:00Z") for i in range(G.MAX_LOOKUPS + 1)][:99]
    monkeypatch.setattr(G, "MAX_LOOKUPS", 10)
    monkeypatch.setattr(G, "_gh", lambda p: {"workflow_runs": few} if "/runs?" in p and "&page=1&" in p
                        else ({"workflow_runs": []} if "/runs?" in p else {"jobs": [GATE]}))
    try:
        G.collect("o/r", WF, JOB, S, t("2026-12-09T22:00:00Z"), self_id="")
        raise AssertionError("조회 수 한도에서 멈춰야 함")
    except G.Incomplete:
        pass
    # 게이트 본체: 불완전·API 오류면 닫힘
    out = tmp_path / "out"
    for err in (G.Incomplete("x"), subprocess.CalledProcessError(1, "gh")):
        def boom(*a, e=err):
            raise e
        monkeypatch.setattr(G, "collect", boom)
        monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
        monkeypatch.setenv("GITHUB_OUTPUT", str(out))
        monkeypatch.setenv("GATE_NOW", "2026-12-09T22:07:00Z")
        monkeypatch.setenv("EVENT", "schedule")
        monkeypatch.setenv("AUTORUN", "true")
        out.write_text("")
        G.main(["gate.py", "gate", WF, JOB])
        assert "go=false" in out.read_text()


def test_repeated_requests_cause_at_most_fail_limit_costly_runs():
    # 출처 미확인·반복 호출(12-09 68회 같은)이 몰려도: 처리 가능한 실행은 회차당 실패 FAIL_LIMIT 번 + 성공 1번이 상한
    states, executed = [], 0
    for _ in range(68):
        ok, _s = go("workflow_dispatch", "", states)
        if ok:
            executed += 1
            states.append("FAILED")
        else:
            states.append("SKIPPED")
    assert executed == G.FAIL_LIMIT
    states, executed = [], 0
    for _ in range(68):
        ok, _s = go("workflow_dispatch", "external", states)
        executed += ok
        states.append("SUCCESS" if ok else "SKIPPED")
    assert executed == 1


def test_watchdog_unknown_when_history_lookup_fails(tmp_path):
    gh = tmp_path / "gh"
    gh.write_text("#!/bin/sh\necho 'api error' >&2\nexit 1\n")
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "GITHUB_REPOSITORY": "o/r",
           "WATCHDOG_NOW": "2026-12-09T23:50:00Z"}
    for k in ("TG_TOKEN", "TG_CHAT", "TG_TRADING_TOKEN", "TG_TRADING_CHAT"):
        env.pop(k, None)
    r = subprocess.run(["bash", os.path.join(ROOT, "tools", "watchdog.sh"), WF, JOB], env=env,
                       capture_output=True, text=True)
    assert "state=UNKNOWN" in r.stdout and "dispatches" not in r.stdout


def test_results_not_saved_once_next_session_opened():
    # 분석 시작 제한(30분 전)을 지나 실행이 길어져 장이 열리면: 그 실행의 결과는 저장 안 하고 완료로도 안 셈
    assert not M.opened(S, t("2026-12-10T14:29:59Z"))
    assert M.opened(S, t("2026-12-10T14:30:00Z"))
    assert M.opened("2026-07-02", t("2026-07-06T13:30:00Z")) and not M.opened("2026-07-02", t("2026-07-06T13:29:00Z"))
    s = open(os.path.join(ROOT, ".github", "workflows", WF), encoding="utf-8").read()
    late, save = s.index("- name: 회차 시각 확인"), s.index("- name: 결과·실행 기록 저장")
    assert late < save
    blk = s[late:save]
    assert "if: always() && needs.gate.outputs.session != ''" in blk
    assert 'market_session.py opened "$SESSION"' in blk
    # 시각 확인이 'false' 를 내지 않으면(늦음·실패·빈 값) 결과 없이 기록만 저장 = 닫힘 쪽
    assert "ONLY_LOGS: ${{ job.status != 'success' || steps.late.outputs.late != 'false' }}" in s
    done = s[s.index(f"- name: {G.DONE_STEP}"):s.index(f"- name: {G.NOT_READY_STEP}")]
    assert "steps.late.outputs.late == 'false'" in done


def test_cli_opened():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "market_session.py"), "opened", "2026-12-09", "--now",
                        "2026-12-10T14:31:00Z"], capture_output=True, text=True)
    assert r.stdout.strip() == "true"


def test_watchdog_rerun_goes_through_autorun_check(tmp_path):
    # watchdog 이 다시 거는 실행은 via=external 로 걸려 게이트가 AUTORUN 을 확인한다 (수동 실행으로 우회 X)
    rc, out, posts = _watchdog(tmp_path, "2026-12-09T23:50:00Z", [run(1, "2026-12-09T22:07:00Z")],
                               {1: [GATE, job(None, conclusion="skipped")]})
    assert posts == 1 and "inputs[via]=external" in (tmp_path / "posts").read_text()
    assert go("workflow_dispatch", "external", [], autorun="false") == (False, "")
