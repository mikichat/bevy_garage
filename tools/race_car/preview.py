# 만든 레이스카 GLB(본체+바퀴 4개)를 소프트웨어 래스터라이저로 미리 보는 도구
"""Quick offline preview of race_car.glb + race_wheel.glb with four wheels placed
at the physics mounts (and optionally steered 45 degrees)."""
import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools", "npc_3d"))
from glb_reader import Glb  # noqa: E402
from render_preview import load_scene, render_items, to_pil, orbit_eye, contact_sheet  # noqa: E402

WHEEL_CENTERS = [
    (0.73, -0.06, 1.35, -1.0, True),   # front right
    (-0.73, -0.06, 1.35, 1.0, True),   # front left
    (0.73, -0.06, -1.35, -1.0, False), # rear right
    (-0.73, -0.06, -1.35, 1.0, False), # rear left
]
WHEEL_SCALE = np.array([0.7, 0.34, 0.7])
RADIUS = 0.35


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def transform_items(items, R, t, scale):
    out = []
    inv_s = 1.0 / np.asarray(scale)
    for it in items:
        pos = (it["pos"].astype(np.float64) * scale) @ R.T + t
        nrm = it["nrm"].astype(np.float64) * inv_s
        nrm = nrm @ R.T
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        n = dict(it)
        n["pos"] = pos.astype(np.float32)
        n["nrm"] = nrm.astype(np.float32)
        out.append(n)
    return out


def wheel_items(wheel_glb, steer_deg=0.0):
    base, _, _ = load_scene(wheel_glb)
    items = []
    for (cx, cy, cz, side, front) in WHEEL_CENTERS:
        steer = math.radians(steer_deg) if front else 0.0
        R = rot_y(steer) @ rot_z(side * math.pi * 0.5)
        t = np.array([cx, cy, cz])
        items += transform_items(base, R, t, WHEEL_SCALE)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", default=os.path.join(ROOT, "assets", "race_car.glb"))
    ap.add_argument("--wheel", default=os.path.join(ROOT, "assets", "race_wheel.glb"))
    ap.add_argument("--out", default=os.path.join("/tmp", "race_preview.png"))
    ap.add_argument("--only", default="")
    ap.add_argument("--w", type=int, default=760)
    ap.add_argument("--h", type=int, default=520)
    args = ap.parse_args()
    body_glb = Glb(args.body)
    body, _, _ = load_scene(body_glb)
    wheel = Glb(args.wheel)
    items = body + wheel_items(wheel, 0.0)
    items_steer = body + wheel_items(wheel, 45.0)
    target_up = (0.0, 0.05, 0.0)
    target_front = (0.0, -0.02, 0.0)
    dist = 8.6
    views = [
        ("front 3/4", items, 32.0, 14.0, (0.0, 0.02, 0.0), dist, False),
        ("rear 3/4", items, -145.0, 18.0, (0.0, 0.02, 0.0), dist, False),
        ("rear low", items, 180.0, 5.0, (0.0, 0.05, 0.0), dist, False),
        ("side", items, 90.0, 4.0, (0.0, 0.02, 0.0), dist, False),
        ("top", items, 180.0, 89.0, (0.0, 0.0, 0.0), 8.2, True),
        ("front steer 45", items_steer, 32.0, 16.0, (0.0, 0.0, 0.2), 7.6, False),
        ("front close", items, 28.0, 12.0, (0.0, 0.02, 0.85), 3.4, False),
        ("top rear close", items, 180.0, 89.9, (0.0, 0.45, -1.90), 1.9, True),
        ("chase", items, 180.0, 20.0, (0.0, 0.15, 0.0), 6.2, False),
        ("cockpit close", items, 38.0, 40.0, (0.0, 0.15, 0.25), 2.6, False),
        ("rear wing close", items, 158.0, 24.0, (0.0, 0.30, -1.9), 2.8, False),
        ("steer close", items_steer, 50.0, 18.0, (0.55, -0.05, 1.30), 2.6, False),
        ("rear low close", items, 180.0, 8.0, (0.0, 0.10, -1.65), 3.0, False),
    ]
    panels = []
    for label, its, az, el, tgt, d, is_top in views:
        if args.only and args.only not in label:
            continue
        if is_top:
            eye = np.array(tgt) + np.array([0.0, d, 0.0001])
            up = (0.0, 0.0, 1.0)
        else:
            eye = orbit_eye(tgt, az, el, d)
            up = (0.0, 1.0, 0.0)
        img = render_items(its, eye, tgt, up, args.w, args.h, 30.0, bg=(0.72, 0.80, 0.88))
        panels.append((label, to_pil(img)))
    sheet = contact_sheet(panels, 2, "race car preview (software rasterizer)", tile_bg=(225, 228, 232))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    sheet.save(args.out)
    print("saved", args.out, sheet.size)


if __name__ == "__main__":
    main()
