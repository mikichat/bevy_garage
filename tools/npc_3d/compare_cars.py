# 차종별 원본 3/4 사진과 모델 렌더(3/4, 옆, 뒤, 빨간 도색)를 나란히 놓은 대조 이미지를 만든다
"""차 대조 이미지 생성.

예: python tools/npc_3d/compare_cars.py --glb-dir <car glb 폴더> --art-dir <npc_art> --out cars_all.png
각 행은 차종 하나다. 열: 원본 3/4 사진, 모델 3/4, 옆(-X), 뒤(-Z), 빨간 도색 3/4.
"""
import argparse
import os
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from glb_reader import Glb  # noqa: E402
from render_preview import load_scene, orbit_eye, render_items, to_pil  # noqa: E402
from build_car import KINDS  # noqa: E402

PW, PH = 400, 260
LABELS = ["원본 3/4", "모델 3/4", "옆 (-X)", "뒤 (-Z)", "빨간 도색 3/4"]


def font(size=16):
    for name in ("malgun.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def fit(im, w, h, bg=(225, 225, 228)):
    im = im.convert("RGB")
    im.thumbnail((w, h))
    canvas = Image.new("RGB", (w, h), bg)
    canvas.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return canvas


def render_kind(glb_path, kind):
    L, W, H = KINDS[kind]["dims"]
    glb = Glb(glb_path)
    items, _, _ = load_scene(glb)
    target = (0.0, H * 0.45, 0.0)
    dist = max(2.2 * L, 3.5)
    views = [(38, 14, None), (-90, 6, None), (180, 8, None), (38, 14, (0.72, 0.10, 0.10))]
    out = []
    for az, el, tint in views:
        eye = orbit_eye(target, az, el, dist)
        img = to_pil(render_items(items, eye, target, (0, 1, 0), PW, PH, 30.0,
                                  paint_tint=tint, paint_material_name="car_paint"))
        out.append(img)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb-dir", required=True)
    ap.add_argument("--art-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kinds", default="")
    args = ap.parse_args()
    kinds = [k for k in args.kinds.split(",") if k] or list(KINDS)
    f = font(16)
    lab_w = 110
    rows = []
    for kind in kinds:
        glb_path = os.path.join(args.glb_dir, kind, f"car_{kind}.glb")
        if not os.path.exists(glb_path):
            glb_path = os.path.join(args.glb_dir, f"car_{kind}.glb")
        photo = Image.open(os.path.join(args.art_dir, "vehicles", f"{kind}_34.png"))
        cells = [fit(photo, PW, PH)] + render_kind(glb_path, kind)
        rows.append((kind, cells))
    head_h = 26
    total_w = lab_w + 5 * PW + 5 * 4
    total_h = head_h + sum(PH + 26 for _ in rows) + 4
    sheet = Image.new("RGB", (total_w, total_h), (250, 250, 250))
    d = ImageDraw.Draw(sheet)
    for i, lab in enumerate(LABELS):
        d.text((lab_w + i * (PW + 4) + 6, 6), lab, fill=(20, 20, 20), font=f)
    y = head_h
    for kind, cells in rows:
        d.text((8, y + PH // 2 - 8), kind, fill=(20, 20, 20), font=f)
        for i, im in enumerate(cells):
            sheet.paste(im, (lab_w + i * (PW + 4), y))
        y += PH + 26
    sheet.save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
