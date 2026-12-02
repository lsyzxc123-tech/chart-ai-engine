"""엔진 코드가 읽는 비공개 값이 core 폴더에 전부 있는지 확인한다 (값은 출력하지 않음).

실행 전에 돌려서, 빠진 값 때문에 중간에 멈추거나 일부만 저장되는 일을 막는다.
사용: CORE_DIR=core python .engine/tools/check_core.py
"""
import ast
import json
import os
import sys

ENGINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def references(path):
    """파일 하나가 읽는 (묶음, 키) 와 프롬프트 이름"""
    tree = ast.parse(open(path, encoding="utf-8").read())
    section, keys, prompts = None, set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "corecfg" and node.args \
                and isinstance(node.args[0], ast.Constant):
            if node.func.attr == "params":
                section = node.args[0].value
            elif node.func.attr == "prompt":
                prompts.add(node.args[0].value)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "_K" \
                and isinstance(node.slice, ast.Constant):
            keys.add(node.slice.value)
    return section, keys, prompts


def missing(core_dir):
    out = []
    try:
        params = json.load(open(os.path.join(core_dir, "params.json"), encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"params.json 을 읽지 못함: {type(e).__name__}"]
    for root, dirs, files in os.walk(ENGINE):
        dirs[:] = [d for d in dirs if d not in (".git", "tests", "tools", "core.sample", "__pycache__")]
        for f in files:
            if not f.endswith(".py") or f == "corecfg.py":
                continue
            section, keys, prompts = references(os.path.join(root, f))
            if keys and section not in params:
                out.append(f"{f}: params.json 에 '{section}' 묶음 없음")
            for k in sorted(keys):
                if section in params and k not in params[section]:
                    out.append(f"{f}: params.json {section}.{k} 없음")
            for p in sorted(prompts):
                if not os.path.isfile(os.path.join(core_dir, "prompts", p + ".txt")):
                    out.append(f"{f}: prompts/{p}.txt 없음")
    return out


if __name__ == "__main__":
    d = os.getenv("CORE_DIR") or sys.exit("CORE_DIR 이 없습니다")
    bad = missing(d)
    for line in bad:
        print("빠짐:", line)
    print("core 확인:", "통과" if not bad else f"{len(bad)}개 빠짐")
    sys.exit(1 if bad else 0)
