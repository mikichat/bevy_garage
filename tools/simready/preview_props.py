# SimReady 원본과 결과 GLB 를 같은 각도로 렌더해 한 장 비교 그림으로 합친다
from __future__ import annotations

import json
import os
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
BLENDER = os.environ.get("BLENDER", r"C:/Program Files/Blender Foundation/Blender 5.3/blender.exe")
RENDER_DIR = r"C:/Users/cmy/bevy_garage/target/simready/render"
SHEET = r"C:/Users/cmy/bevy_garage/target/simready/model_sheet.png"
TILE = 480
LABEL = 250


def font(size: int):
    for path in (r"C:/Windows/Fonts/segoeui.ttf", r"C:/Windows/Fonts/arial.ttf"):
        if os.path.isfile(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def main() -> int:
    only = sys.argv[1:]
    with open(os.path.join(HERE, "props.json"), encoding="utf-8") as handle:
        assets = json.load(handle)["assets"]
    os.makedirs(RENDER_DIR, exist_ok=True)
    command = [BLENDER, "-b", "--factory-startup", "-P", os.path.join(HERE, "render_props.py"),
               "--", os.path.join(HERE, "props.json"), RENDER_DIR] + only
    result = subprocess.run(command)
    if result.returncode != 0:
        raise SystemExit(f"렌더 실패 {result.returncode}")
    rows = []
    for asset in assets:
        if only and asset["name"] not in only:
            continue
        original = os.path.join(RENDER_DIR, f"{asset['name']}_original.png")
        made = os.path.join(RENDER_DIR, f"{asset['name']}_result.png")
        if not (os.path.isfile(original) and os.path.isfile(made)):
            print(f"[simready] 렌더 그림이 없다 {asset['name']}")
            continue
        rows.append((asset, Image.open(original).convert("RGB"), Image.open(made).convert("RGB")))
    width = LABEL + TILE * 2 + 12
    height = TILE * len(rows)
    sheet = Image.new("RGB", (width, height), (24, 25, 28))
    draw = ImageDraw.Draw(sheet)
    title_font = font(22)
    small_font = font(18)
    for index, (asset, original, made) in enumerate(rows):
        top = index * TILE
        sheet.paste(original.resize((TILE, TILE), Image.LANCZOS), (LABEL, top))
        sheet.paste(made.resize((TILE, TILE), Image.LANCZOS), (LABEL + TILE + 12, top))
        draw.text((12, top + 16), asset["name"], fill=(235, 235, 235), font=title_font)
        draw.text((12, top + 48), f"{asset['source']}", fill=(160, 160, 165), font=small_font)
        draw.text((12, top + 74), "X x Y x Z", fill=(150, 150, 155), font=small_font)
        draw.text((12, top + 96), " x ".join(f"{v:.3f}" for v in asset["size"]),
                  fill=(235, 235, 235), font=small_font)
        draw.text((12, top + 124), f"삼각형 {asset['max_triangles']} 이하", fill=(150, 150, 155), font=small_font)
        draw.text((LABEL + 12, top + 12), "원본 USD", fill=(220, 220, 220), font=small_font)
        draw.text((LABEL + TILE + 24, top + 12), "결과 GLB", fill=(220, 220, 220), font=small_font)
    sheet.save(SHEET)
    print(f"[simready] 비교 그림 {SHEET} {sheet.size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
