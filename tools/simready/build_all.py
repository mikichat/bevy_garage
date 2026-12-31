# SimReady USD 7개를 한 번에 게임용 GLB 로 바꾸는 드라이버
from __future__ import annotations

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
BLENDER = os.environ.get("BLENDER", r"C:/Program Files/Blender Foundation/Blender 5.3/blender.exe")
PYTHON = os.environ.get("SIMREADY_PYTHON", r"C:/Users/cmy/bevy_garage/target/npc_3d/venv/Scripts/python.exe")
SOURCE_ROOT = os.environ.get("SIMREADY_SOURCE", r"C:/Users/cmy/bevy_garage/assets/simready")
WORK_DIR = os.environ.get("SIMREADY_WORK", r"C:/Users/cmy/bevy_garage/target/simready/work")


def main() -> int:
    with open(os.path.join(HERE, "props.json"), encoding="utf-8") as handle:
        spec = json.load(handle)
    only = sys.argv[1:]
    failures = []
    for asset in spec["assets"]:
        if only and asset["name"] not in only:
            continue
        usd = os.path.join(SOURCE_ROOT, asset["source"], "simready_usd", asset["usd"])
        output = os.path.join(ROOT, asset["output"])
        if not os.path.isfile(usd):
            failures.append(f"{asset['name']}: 원본이 없다 {usd}")
            print(f"[simready] {asset['name']}: 원본이 없다 {usd}", flush=True)
            continue
        command = [BLENDER, "-b", "--factory-startup",
                   "-P", os.path.join(HERE, "convert_props.py"), "--",
                   usd, output, PYTHON, WORK_DIR]
        print(f"[simready] {asset['name']} 변환 시작", flush=True)
        result = subprocess.run(command)
        if result.returncode != 0:
            failures.append(f"{asset['name']}: 변환 실패 {result.returncode}")
    print("[simready] 전부 끝" + ("" if not failures else " 실패: " + ", ".join(failures)), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
