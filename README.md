# chart-ai-engine

미국 주식 차트 조건 스캔과 AI 차트 분석을 매일 돌리는 실행 코드.

이 저장소에는 **실행 코드와 워크플로만** 있다. 프롬프트 원문, 전략 수치, 결과·장부는 비공개 저장소(`chart-ai`)에 있고 실행할 때만 읽는다.

## 구조

| 위치 | 내용 |
|---|---|
| 이 저장소 | 파이썬 코드, GitHub Actions 워크플로, 테스트, 예시 값(`core.sample/`) |
| 비공개 저장소 `core/params.json` | 전략 수치·기준값 |
| 비공개 저장소 `core/prompts/*.txt` | AI 프롬프트 원문 |
| 비공개 저장소 나머지 | 설정, 결과, 실행 기록(`logs/`) |

## 실행 방식

1. 워크플로가 비공개 저장소를 받는다 (`CORE_REPO_TOKEN`, 그 저장소 하나만 읽고 쓰는 토큰).
2. 이 저장소를 그 안의 `.engine/` 에 받는다.
3. 비공개 저장소 폴더에서 `python .engine/<스크립트>` 를 돌린다. `CORE_DIR=core`.
4. 결과와 실행 기록을 비공개 저장소에 커밋한다.

단계 출력은 공개 실행 화면에 찍지 않는다(`tools/quiet.sh`). 화면에는 종료 코드만 남고, 내용은 비공개 저장소 `logs/` 에 저장된다.
예약 실행은 저장소 변수 `AUTORUN=true` 일 때만 돈다. 실행 여부는 미국 거래일 회차로 판정한다: 장 마감 뒤 다음 장 시작 전(실시간 창)에만, 회차마다 한 번만 처리하고, 창이 지난 회차는 소급하지 않는다 (`tools/gate.py`·`market_session.py`).

## 로컬 테스트

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests        # 예시 값만 사용, 비밀 없음
```

`CORE_DIR` 없이 스크립트를 돌리면 멈춘다. 예시 값으로 실전이 도는 일을 막기 위해서다.

## 필요한 Secrets / Variables

- Secrets: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_OWNER_CHAT_ID` (점검 알림용, `watchdog.yml`), `CORE_REPO_TOKEN`, `ANTHROPIC_API_KEY`
- Variables: `AUTORUN`
