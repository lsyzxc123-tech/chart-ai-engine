"""비공개 핵심 읽기 — 프롬프트 원문과 전략 수치는 이 저장소에 없다.

실행할 때 비공개 저장소의 core/ 폴더에서 읽는다 (환경변수 CORE_DIR).
CORE_DIR 이 없으면 멈춘다. 예시 값(core.sample/)으로 실전이 도는 일을 막기 위해서다.
테스트처럼 예시 값으로 돌려도 되는 경우에만 CORE_SAMPLE=1 을 준다.
"""
import json
import os

_HERE = os.path.dirname(os.path.abspath(__file__))


def _dir():
    d = os.getenv("CORE_DIR")
    if d:
        return d
    if os.getenv("CORE_SAMPLE") == "1":
        return os.path.join(_HERE, "core.sample")
    raise SystemExit("CORE_DIR 이 없습니다. 비공개 저장소의 core 폴더 경로를 CORE_DIR 로 주세요 "
                     "(예시 값으로 시험만 하려면 CORE_SAMPLE=1).")


DIR = _dir()
with open(os.path.join(DIR, "params.json"), encoding="utf-8") as _f:
    _PARAMS = json.load(_f)


def params(section):
    """params.json 의 한 묶음 (파일 이름별)"""
    return _PARAMS[section]


def prompt(name):
    """prompts/<name>.txt 원문 그대로 (줄바꿈 포함, 끝에 아무것도 덧붙이지 않음)"""
    with open(os.path.join(DIR, "prompts", name + ".txt"), encoding="utf-8", newline="") as f:
        return f.read()
