# 세단 GLB가 이름·원점·크기·정점 속성·면 방향·NaN·파일 크기 규약을 지키는지 검사한다
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "tools" / "npc_3d"))

from glb_reader import Glb  # noqa: E402


BODY = ROOT / "assets" / "sedan.glb"
WHEEL = ROOT / "assets" / "sedan_wheel.glb"


def attribute_problems(glb: Glb, label: str) -> list[str]:
    problems = []
    for mesh in glb.gltf["meshes"]:
        for pi, prim in enumerate(mesh["primitives"]):
            counts = {
                name: glb.gltf["accessors"][accessor]["count"]
                for name, accessor in prim["attributes"].items()
            }
            if len(set(counts.values())) != 1:
                problems.append(f"{label} {mesh.get('name', '?')}[{pi}] attribute counts differ: {counts}")
            indices = glb.accessor(prim["indices"]).reshape(-1)
            if int(indices.max()) >= min(counts.values()):
                problems.append(f"{label} {mesh.get('name', '?')}[{pi}] index out of range")
    return problems


def nan_problems(glb: Glb, label: str) -> list[str]:
    problems = []
    for mesh in glb.gltf["meshes"]:
        for pi, prim in enumerate(mesh["primitives"]):
            for name in ("POSITION", "NORMAL", "TANGENT"):
                if name not in prim["attributes"]:
                    continue
                values = glb.accessor(prim["attributes"][name])
                if not np.isfinite(values).all():
                    problems.append(f"{label} {mesh.get('name', '?')}[{pi}] has NaN/inf {name}")
    return problems


def flipped_pairs(glb: Glb) -> int:
    total = 0
    for mesh in glb.gltf["meshes"]:
        for prim in mesh["primitives"]:
            positions = glb.accessor(prim["attributes"]["POSITION"]).astype(np.float64)
            triangles = glb.accessor(prim["indices"]).reshape(-1, 3)
            a = positions[triangles[:, 0]]
            b = positions[triangles[:, 1]]
            c = positions[triangles[:, 2]]
            normals = np.cross(b - a, c - a)
            positive = np.sum(np.einsum("ij,ij->i", normals, normals) > 0.0)
            total += min(int(positive), int(len(triangles) - positive))
    return total


def bounds(glb: Glb) -> tuple[np.ndarray, np.ndarray]:
    minimum = np.array([np.inf] * 3)
    maximum = -minimum
    for mesh in glb.gltf["meshes"]:
        for prim in mesh["primitives"]:
            positions = glb.accessor(prim["attributes"]["POSITION"])
            minimum = np.minimum(minimum, positions.min(axis=0))
            maximum = np.maximum(maximum, positions.max(axis=0))
    return minimum, maximum


def main() -> int:
    problems: list[str] = []
    if not BODY.exists() or not WHEEL.exists():
        problems.append("assets/sedan.glb and assets/sedan_wheel.glb must both exist")
    else:
        if os.path.getsize(BODY) > 25 * 1024 * 1024:
            problems.append(f"sedan.glb is too large: {os.path.getsize(BODY)} bytes")
        if os.path.getsize(WHEEL) > 5 * 1024 * 1024:
            problems.append(f"sedan_wheel.glb is too large: {os.path.getsize(WHEEL)} bytes")
        body = Glb(str(BODY))
        wheel = Glb(str(WHEEL))
        names = {node.get("name") for node in body.gltf["nodes"]}
        required = {"sedan_body", "steering_wheel"}
        if not required.issubset(names):
            problems.append(f"sedan.glb is missing required nodes: {sorted(required - names)}")
        if {node.get("name") for node in wheel.gltf["nodes"]} != {"sedan_wheel"}:
            problems.append("sedan_wheel.glb must contain only sedan_wheel")
        materials = [material.get("name", "") for material in body.gltf["materials"]]
        bad_materials = [name for name in materials if not name.startswith("sedan_")]
        if bad_materials:
            problems.append(f"non-sedan_ material names: {bad_materials}")
        minimum, maximum = bounds(body)
        ground = float(minimum[1])
        # 바퀴가 없는 차체에서 가장 낮은 부품은 지면보다 위에 있을 수 있다.
        if ground < -0.415:
            problems.append(f"body extends below the wheel-contact plane: y={ground:.4f} < -0.41")
        print(
            "body bbox:",
            np.round(minimum, 4).tolist(),
            np.round(maximum, 4).tolist(),
            "size:",
            np.round(maximum - minimum, 4).tolist(),
        )
        wmin, wmax = bounds(wheel)
        radius_xz = max(float(wmax[0]), -float(wmin[0]), float(wmax[2]), -float(wmin[2]))
        width = float(wmax[1] - wmin[1])
        if not math.isclose(radius_xz, 0.5, abs_tol=0.005):
            problems.append(f"wheel XZ radius is {radius_xz:.4f}, expected 0.5")
        if not math.isclose(width, 1.0, abs_tol=0.005):
            problems.append(f"wheel width is {width:.4f}, expected 1.0")
        print("wheel bbox:", np.round(wmin, 4).tolist(), np.round(wmax, 4).tolist(), f"radius={radius_xz:.4f} width={width:.4f}")
        for label, glb in (("sedan.glb", body), ("sedan_wheel.glb", wheel)):
            problems += attribute_problems(glb, label)
            problems += nan_problems(glb, label)
        flips = flipped_pairs(body) + flipped_pairs(wheel)
        print(f"flipped-face balance: {flips}")
        if flips:
            problems.append(f"{flips} adjacent opposite-normal triangles detected")
    for problem in problems:
        print("FAIL:", problem)
    print("RESULT:", "FAIL" if problems else "PASS", f"({len(problems)} problems)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
