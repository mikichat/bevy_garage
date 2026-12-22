# 사람 여러 명의 원본 앞 컷아웃과 모델 렌더(앞, 3/4, 걷기 A)를 나란히 놓은 대조 이미지를 만든다
"""사람 대조 이미지 생성.

예: python tools/npc_3d/compare_people.py --glb-dir <person glb 폴더> --art-dir <npc_art> --out people_all.png --looks 0,1,2,3,4,5,6,7
열: 원본 앞 컷아웃, 모델 앞, 모델 3/4, 걷기 A. 행은 사람 한 명이다. 모델 파일은 person_{N}.glb.
"""
import argparse
import os
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from glb_reader import Glb  # noqa: E402
from render_preview import load_scene, orbit_eye, render_items, to_pil, pose_by_name, PERSON_POSE_A  # noqa: E402

PW, PH = 260, 380
LABELS = ["원본 앞 컷아웃", "모델 앞", "모델 3/4", "걷기 A"]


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


def render_person(glb_path):
    glb = Glb(glb_path)
    items, _, _ = load_scene(glb)
    target = (0.0, 0.92, 0.0)
    dist = 5.0
    out = []
    for az, el, pose in ((0, 6, None), (35, 12, None), (55, 8, PERSON_POSE_A)):
        its = items
        if pose:
            its, _, _ = load_scene(glb, pose=pose_by_name(glb.gltf, pose))
        eye = orbit_eye(target, az, el, dist)
        out.append(to_pil(render_items(its, eye, target, (0, 1, 0), PW, PH, 30.0)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb-dir", required=True)
    ap.add_argument("--art-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--looks", default="0,1,2,3,4,5,6,7")
    args = ap.parse_args()
    f = font(16)
    lab_w = 70
    looks = [int(x) for x in args.looks.split(",") if x != ""]
    rows = []
    for n in looks:
        glb_path = os.path.join(args.glb_dir, f"person_{n}.glb")
        if not os.path.exists(glb_path):
            continue
        cut = Image.open(os.path.join(args.art_dir, "cutouts", "people", f"look{n}_front.png"))
        rgb_cut = Image.new("RGB", cut.size, (225, 225, 228))
        rgb_cut.paste(cut, mask=cut.split()[-1] if cut.mode == "RGBA" else None)
        cells = [fit(rgb_cut, PW, PH)] + [fit(im, PW, PH) for im in render_person(glb_path)]
        rows.append((n, cells))
    head_h = 26
    total_w = lab_w + 4 * PW + 4 * 4
    total_h = head_h + len(rows) * (PH + 22) + 4
    sheet = Image.new("RGB", (total_w, total_h), (250, 250, 250))
    d = ImageDraw.Draw(sheet)
    for i, lab in enumerate(LABELS):
        d.text((lab_w + i * (PW + 4) + 6, 6), lab, fill=(20, 20, 20), font=f)
    y = head_h
    for n, cells in rows:
        d.text((8, y + PH // 2 - 8), f"person_{n}", fill=(20, 20, 20), font=f)
        for i, im in enumerate(cells):
            sheet.paste(im, (lab_w + i * (PW + 4), y))
        y += PH + 22
    sheet.save(args.out)
    print("saved", args.out, "rows", len(rows))


if __name__ == "__main__":
    main()
