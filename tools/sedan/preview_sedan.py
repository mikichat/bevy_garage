# 완성된 세단 GLB를 6개 시점으로 소프트웨어 렌더링해 저장한다
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "tools" / "npc_3d"))

from glb_reader import Glb  # noqa: E402
from render_preview import load_scene, orbit_eye, render_items, to_pil  # noqa: E402


BODY = ROOT / "assets" / "sedan.glb"
WHEEL = ROOT / "assets" / "sedan_wheel.glb"
OUT = Path("C:/Users/cmy/bevy_garage/target/sedan/preview")
WHEEL_CENTERS = [
    (0.80, -0.065, 1.49, 1),
    (-0.80, -0.065, 1.49, -1),
    (0.80, -0.065, -1.49, 1),
    (-0.80, -0.065, -1.49, -1),
]
WHEEL_SCALE = np.array([0.69, 0.26, 0.69])


def rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def transform_items(items, rotation: np.ndarray, translation: np.ndarray):
    inverse_scale = 1.0 / WHEEL_SCALE
    result = []
    for item in items:
        positions = item["pos"].astype(np.float64) * WHEEL_SCALE
        normals = item["nrm"].astype(np.float64) * inverse_scale
        positions = positions @ rotation.T + translation
        normals = normals @ rotation.T
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.0e-12)
        new_item = dict(item)
        new_item["pos"] = positions.astype(np.float32)
        new_item["nrm"] = normals.astype(np.float32)
        result.append(new_item)
    return result


def wheel_items():
    base, _, _ = load_scene(Glb(str(WHEEL)))
    result = []
    for x, y, z, side in WHEEL_CENTERS:
        rotation = rot_z(-side * math.pi / 2.0)
        result.extend(transform_items(base, rotation, np.array([x, y, z])))
    return result


def render_view(items, name: str, azimuth: float, elevation: float, target, distance: float, fov: float = 35.0) -> None:
    eye = orbit_eye(target, azimuth, elevation, distance)
    image = to_pil(render_items(items, eye, target, (0.0, 1.0, 0.0), 960, 640, fov, bg=(0.72, 0.80, 0.88)))
    path = OUT / f"{name}.png"
    image.save(path)
    print("saved", path, image.size)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    body, _, _ = load_scene(Glb(str(BODY)))
    items = body + wheel_items()
    views = (
        ("01_front_three_quarter", 32.0, 14.0, (0.0, 0.22, -0.13), 7.0),
        ("02_rear_three_quarter", -145.0, 16.0, (0.0, 0.22, -0.13), 7.0),
        ("03_side", 90.0, 4.0, (0.0, 0.22, -0.13), 7.0),
        ("04_front_close", 18.0, 10.0, (0.0, 0.22, 1.95), 2.6),
        ("05_wheel_close", 42.0, 12.0, (0.82, -0.06, 1.60), 1.5),
        ("06_interior", 186.0, 8.0, (0.37, 0.58, 0.45), 0.95, 60.0),
    )
    for view in views:
        if only and only not in view[0]:
            continue
        render_view(items, *view)


if __name__ == "__main__":
    main()
