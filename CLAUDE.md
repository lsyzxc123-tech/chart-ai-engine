# CLAUDE.md — chart-ai-engine (공개 저장소)

이 저장소는 공개다. 아래를 넣지 않는다: 프롬프트 원문, 전략 수치·기준값, 종목·신호·성과 같은 결과, 비밀값, 운영 문서 내용, 개인 정보.

## 규칙
- 새 수치나 프롬프트가 필요하면 코드에는 이름만 두고 값은 비공개 저장소 `core/` 에 넣는다 (`corecfg.params`, `corecfg.prompt`). `core.sample/` 에는 자리 표시 값만.
- 주석·문서·커밋 메시지·PR 본문에도 실제 수치를 적지 않는다.
- 워크플로: action 은 커밋 해시로 고정, 기본 권한 `contents: read`, 비밀은 쓰는 단계의 env 에만, 실행 단계는 `tools/quiet.sh` 셸. `pull_request_target` 금지. `tests/test_core.py` 가 확인한다.
- 실행 동작이 바뀌는 변경은 비공개 저장소의 규칙(CLAUDE.md)에 따른 승인 절차를 따른다.
- main 직접 push 금지. PR → 테스트 통과 → 머지.
- 실패 원인은 비공개 저장소 `logs/` 의 실행 기록에서 본다. 공개 화면에 출력을 다시 켜지 않는다.
