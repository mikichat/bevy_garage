# 세단 GLB의 규약 이름·원점·크기·정점 속성·면 방향·NaN·파일 크기를 검사한다
from __future__ import annotations

import collections
import io
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "tools" / "npc_3d"))

from glb_reader import Glb  # noqa: E402


BODY = ROOT / "assets" / "sedan.glb"
WHEEL = ROOT / "assets" / "sedan_wheel.glb"
LIGHTING = {"sedan_head", "sedan_tail", "sedan_brake", "sedan_signal_l", "sedan_signal_r"}


def primitive_problems(glb: Glb, label: str) -> list[str]:
    problems = []
    for mesh in glb.gltf["meshes"]:
        for pi, prim in enumerate(mesh["primitives"]):
            name = f"{label} {mesh.get('name', '?')}[{pi}]"
            counts = {
                attr: glb.gltf["accessors"][accessor]["count"]
                for attr, accessor in prim["attributes"].items()
            }
            if len(set(counts.values())) != 1:
                problems.append(f"{name} attribute counts differ: {counts}")
            if "indices" in prim:
                indices = glb.accessor(prim["indices"]).reshape(-1)
                if len(indices) == 0:
                    problems.append(f"{name} has no triangles")
                elif int(indices.max()) >= min(counts.values()):
                    problems.append(f"{name} index {int(indices.max())} >= vertex count {min(counts.values())}")
    return problems


def finite_problems(glb: Glb, label: str) -> list[str]:
    problems = []
    for mesh in glb.gltf["meshes"]:
        for pi, prim in enumerate(mesh["primitives"]):
            for attr in ("POSITION", "NORMAL", "TANGENT", "TEXCOORD_0"):
                if attr not in prim["attributes"]:
                    continue
                values = glb.accessor(prim["attributes"][attr])
                if not np.isfinite(values).all():
                    problems.append(f"{label} {mesh.get('name', '?')}[{pi}] has non-finite {attr}")
    return problems


def flipped_face_pairs(positions: np.ndarray, triangles: np.ndarray) -> int:
    """인접한 두 삼각형의 면 노멀이 거의 반대이면 뒤집힌 면으로 센다."""
    points = np.asarray(positions, dtype=np.float64)
    faces = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    face_normals = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    lengths = np.linalg.norm(face_normals, axis=1, keepdims=True)
    keep = lengths[:, 0] > 1.0e-15
    faces = faces[keep]
    face_normals = face_normals[keep] / lengths[keep]
    edges = collections.defaultdict(list)
    for face_index, (a, b, c) in enumerate(faces):
        for u, v in ((a, b), (b, c), (c, a)):
            edges[(min(u, v), max(u, v))].append(face_index)
    return sum(
        1
        for pair in edges.values()
        if len(pair) == 2 and float(np.dot(face_normals[pair[0]], face_normals[pair[1]])) < -0.9
    )


def flip_problems(glb: Glb, label: str) -> tuple[int, list[str]]:
    total = 0
    problems = []
    for mesh in glb.gltf["meshes"]:
        for pi, prim in enumerate(mesh["primitives"]):
            count = flipped_face_pairs(
                glb.accessor(prim["attributes"]["POSITION"]),
                glb.accessor(prim["indices"]).reshape(-1, 3),
            )
            if count:
                problems.append(f"{label} {mesh.get('name', '?')}[{pi}] has {count} flipped adjacent face pairs")
            total += count
    return total, problems


def bounds(glb: Glb, material_name: str | None = None, node_name: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    minimum = np.array([np.inf] * 3)
    maximum = -minimum
    material_indices = {
        index
        for index, material in enumerate(glb.gltf["materials"])
        if material_name is None or material.get("name") == material_name
    }
    node_indices = {
        index
        for index, node in enumerate(glb.gltf["nodes"])
        if node_name is None or node.get("name") == node_name
    }
    for node_index, node in enumerate(glb.gltf["nodes"]):
        if "mesh" not in node or node_index not in node_indices:
            continue
        for prim in glb.gltf["meshes"][node["mesh"]]["primitives"]:
            if prim.get("material") not in material_indices:
                continue
            positions = glb.accessor(prim["attributes"]["POSITION"])
            if node_name is None:
                positions = positions + np.asarray(node.get("translation", [0, 0, 0]), dtype=np.float64)
            minimum = np.minimum(minimum, positions.min(axis=0))
            maximum = np.maximum(maximum, positions.max(axis=0))
    return minimum, maximum


def texture_problems(glb: Glb, label: str) -> list[str]:
    problems = []
    for index, image in enumerate(glb.gltf.get("images", [])):
        mime = image.get("mimeType", "")
        if mime not in ("image/jpeg", "image/png"):
            problems.append(f"{label} image {index} uses {mime}, expected JPEG or PNG")
            continue
        data, _ = glb.image_bytes(index)
        with Image.open(io.BytesIO(data)) as opened:
            if max(opened.size) > 2048:
                problems.append(f"{label} image {index} is {opened.size}, larger than 2048")
    return problems


def main() -> int:
    problems: list[str] = []
    if not BODY.exists() or not WHEEL.exists():
        problems.append("assets/sedan.glb and assets/sedan_wheel.glb must both exist")
        print("RESULT: FAIL", f"({len(problems)} problems)")
        return 1

    body_size = os.path.getsize(BODY)
    wheel_size = os.path.getsize(WHEEL)
    print(f"file bytes: sedan.glb={body_size}, sedan_wheel.glb={wheel_size}")
    if body_size > 25 * 1024 * 1024:
        problems.append(f"sedan.glb is too large: {body_size} bytes")
    if wheel_size > 5 * 1024 * 1024:
        problems.append(f"sedan_wheel.glb is too large: {wheel_size} bytes")

    body = Glb(str(BODY))
    wheel = Glb(str(WHEEL))
    body_nodes = {node.get("name") for node in body.gltf["nodes"]}
    required_nodes = {"sedan_body", "steering_wheel", "caliper_FL", "caliper_FR"}
    if not required_nodes.issubset(body_nodes):
        problems.append(f"sedan.glb is missing required nodes: {sorted(required_nodes - body_nodes)}")
    if any(str(name).lower().startswith("wheel") for name in body_nodes):
        problems.append("sedan.glb must not contain wheel nodes")
    node_by_name = {node.get("name"): node for node in body.gltf["nodes"]}
    for name in ("steering_wheel", "caliper_FL", "caliper_FR"):
        node = node_by_name.get(name)
        if node and ("rotation" in node or "scale" in node):
            problems.append(f"{name} must use translation only so its local axis is the game axis")

    materials = [material.get("name", "") for material in body.gltf["materials"]]
    if any(not name.startswith("sedan_") for name in materials):
        problems.append(f"non-sedan_ material names: {[name for name in materials if not name.startswith('sedan_')]}")
    if any(name.startswith("car_") for name in materials):
        problems.append("legacy car_* material names remain")
    missing_lighting = LIGHTING - set(materials)
    if missing_lighting:
        problems.append(f"missing lighting materials: {sorted(missing_lighting)}")

    body_primitive_count = len(body.gltf["meshes"][node_by_name["sedan_body"]["mesh"]]["primitives"])
    wheel_primitive_count = len(wheel.gltf["meshes"][0]["primitives"])
    print(f"primitive counts: body={body_primitive_count}, wheel={wheel_primitive_count}")
    if body_primitive_count > 40:
        problems.append(f"body has {body_primitive_count} primitives, target is 40 or fewer")
    if wheel_primitive_count > 10:
        problems.append(f"wheel has {wheel_primitive_count} primitives, target is 10 or fewer")

    minimum, maximum = bounds(body, node_name="sedan_body")
    print(
        "body world bbox:",
        np.round(minimum, 4).tolist(),
        np.round(maximum, 4).tolist(),
        "size:",
        np.round(maximum - minimum, 4).tolist(),
    )
    if float(minimum[1]) < -0.415:
        problems.append(f"body extends below wheel-contact plane y=-0.41: {float(minimum[1]):.4f}")
    print("body z midpoint:", round(float((minimum[2] + maximum[2]) / 2.0), 4))

    steering = node_by_name.get("steering_wheel")
    if steering:
        translation = np.asarray(steering.get("translation", [0, 0, 0]))
        print("steering center:", np.round(translation, 4).tolist())
        if not np.allclose(translation, [0.37, 0.39, 0.21], atol=0.002):
            problems.append(f"steering center is {translation.tolist()}, expected [0.37, 0.39, 0.21]")
        local_minimum, local_maximum = bounds(body, node_name="steering_wheel")
        radius = max(float(local_maximum[0]), -float(local_minimum[0]), float(local_maximum[1]), -float(local_minimum[1]))
        print("steering local radius:", round(radius, 4))
        if not math.isclose(radius, 0.2015, abs_tol=0.010):
            problems.append(f"steering wheel radius is {radius:.4f}, expected about 0.2015")

    expected_calipers = {
        "caliper_FL": [0.80, -0.065, 1.49],
        "caliper_FR": [-0.80, -0.065, 1.49],
    }
    for name, expected in expected_calipers.items():
        node = node_by_name.get(name)
        if not node:
            continue
        translation = np.asarray(node.get("translation", [0, 0, 0]))
        print(f"{name} center:", np.round(translation, 4).tolist())
        if not np.allclose(translation, expected, atol=0.002):
            problems.append(f"{name} origin is {translation.tolist()}, expected {expected}")

    light_bounds = {name: bounds(body, material_name=name) for name in sorted(LIGHTING)}
    for name, (low, high) in light_bounds.items():
        if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)):
            problems.append(f"lighting material {name} has no geometry")
            continue
        center = (low + high) / 2.0
        print(name, "center:", np.round(center, 3).tolist(), "bbox:", np.round(low, 3).tolist(), np.round(high, 3).tolist())
        if name == "sedan_head" and center[2] < 1.5:
            problems.append("sedan_head is not at the front")
        if name in ("sedan_tail", "sedan_brake") and center[2] > -2.0:
            problems.append(f"{name} is not at the rear")
        if name == "sedan_signal_l" and center[0] <= 0.0:
            problems.append("sedan_signal_l is not on +X")
        if name == "sedan_signal_r" and center[0] >= 0.0:
            problems.append("sedan_signal_r is not on -X")

    paint_indices = [i for i, material in enumerate(body.gltf["materials"]) if material.get("name") == "sedan_paint"]
    if len(paint_indices) != 1:
        problems.append("sedan_paint material must occur exactly once")
    else:
        paint = body.gltf["materials"][paint_indices[0]]
        if "normalTexture" not in paint:
            problems.append("sedan_paint is missing its normal map")
        for prim in body.gltf["meshes"][node_by_name["sedan_body"]["mesh"]]["primitives"]:
            if prim.get("material") == paint_indices[0] and not {"TEXCOORD_0", "TANGENT"}.issubset(prim["attributes"]):
                problems.append("paint primitive is missing UV or tangent")

    wmin, wmax = bounds(wheel, node_name="sedan_wheel")
    radius_xz = max(float(wmax[0]), -float(wmin[0]), float(wmax[2]), -float(wmin[2]))
    width = float(wmax[1] - wmin[1])
    print("wheel bbox:", np.round(wmin, 4).tolist(), np.round(wmax, 4).tolist(), f"radius={radius_xz:.4f} width={width:.4f}")
    if not math.isclose(radius_xz, 0.5, abs_tol=0.005):
        problems.append(f"wheel XZ radius is {radius_xz:.4f}, expected 0.5")
    if not math.isclose(width, 1.0, abs_tol=0.005):
        problems.append(f"wheel width is {width:.4f}, expected 1.0")

    for label, glb in (("sedan.glb", body), ("sedan_wheel.glb", wheel)):
        problems += primitive_problems(glb, label)
        problems += finite_problems(glb, label)
        problems += texture_problems(glb, label)
        flip_count, flip_issues = flip_problems(glb, label)
        problems += flip_issues
        print(f"flipped-face pairs in {label}: {flip_count}")

    copyright_text = body.gltf.get("asset", {}).get("copyright", "")
    if "vinish.dev" not in copyright_text or "CC BY 4.0" not in copyright_text or "modified" not in copyright_text:
        problems.append("asset.copyright does not retain the source and modification notice")

    for problem in problems:
        print("FAIL:", problem)
    print("RESULT:", "FAIL" if problems else "PASS", f"({len(problems)} problems)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
