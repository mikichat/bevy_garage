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
ORIGINAL = Path("C:/Users/cmy/bevy_garage/target/sedan/dl/executive-sedan.glb")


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
    # 원본에도 있는 25 mm² 이하의 가는 조각은 접힌 면으로 세지 않는다.
    keep = lengths[:, 0] > 5.0e-5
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


def lost_triangle_problems(source: Glb, body: Glb) -> list[str]:
    """도장 삼각형이 원본보다 줄면 이음매와 창틀 둘레에 구멍이 난다."""

    def count(glb: Glb, name: str) -> int:
        return sum(
            glb.accessor(prim["indices"]).size // 3
            for mesh in glb.gltf["meshes"]
            for prim in mesh["primitives"]
            if glb.gltf["materials"][prim["material"]].get("name") == name
        )

    before = count(source, "Paint_Blue")
    after = count(body, "sedan_paint")
    print(f"paint triangles: source={before} output={after}")
    return [] if after >= before else [f"sedan_paint lost {before - after} triangles"]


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


def sample_normal_texture(texture: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    height, width = texture.shape[:2]
    x = np.mod(u, 1.0) * width
    y = np.mod(v, 1.0) * height
    x0 = np.floor(x).astype(np.int64) % width
    x1 = (x0 + 1) % width
    y0 = np.floor(y).astype(np.int64) % height
    y1 = (y0 + 1) % height
    fx = x - np.floor(x)
    fy = y - np.floor(y)
    top = (1.0 - fx)[:, None] * texture[y0, x0] + fx[:, None] * texture[y0, x1]
    bottom = (1.0 - fx)[:, None] * texture[y1, x0] + fx[:, None] * texture[y1, x1]
    return ((1.0 - fy)[:, None] * top + fy[:, None] * bottom) * 2.0 - 1.0


def normal_map_problems(glb: Glb, label: str) -> list[str]:
    """Bevy의 TBN 보간과 노멀 맵 적용을 흉내 내어 최종 법선 각도를 검사한다."""
    problems = []
    rng = np.random.default_rng(20261227)
    texture_cache = {}
    stats = {}
    for mesh in glb.gltf["meshes"]:
        for pi, prim in enumerate(mesh["primitives"]):
            material_index = prim.get("material")
            if material_index is None:
                continue
            material = glb.gltf["materials"][material_index]
            name = material.get("name", f"material{material_index}")
            normal_texture_entry = material.get("normalTexture")
            if not normal_texture_entry:
                continue
            required = {"POSITION", "NORMAL", "TEXCOORD_0", "TANGENT"}
            if not required.issubset(prim["attributes"]):
                problems.append(f"{label} {name}[{pi}] lacks normal-map attributes {sorted(required)}")
                continue
            texture_index = glb.gltf["textures"][normal_texture_entry["index"]]["source"]
            if texture_index not in texture_cache:
                data, _ = glb.image_bytes(texture_index)
                with Image.open(io.BytesIO(data)) as opened:
                    texture_cache[texture_index] = np.asarray(opened.convert("RGB"), dtype=np.float64) / 255.0
            texture = texture_cache[texture_index]
            scale = float(normal_texture_entry.get("scale", 1.0))
            positions = glb.accessor(prim["attributes"]["POSITION"]).astype(np.float64)
            normals = glb.accessor(prim["attributes"]["NORMAL"]).astype(np.float64)
            tangents = glb.accessor(prim["attributes"]["TANGENT"]).astype(np.float64)
            uvs = glb.accessor(prim["attributes"]["TEXCOORD_0"]).astype(np.float64)
            triangles = glb.accessor(prim["indices"]).reshape(-1, 3)
            if not len(triangles):
                continue
            bary = rng.dirichlet([0.6, 0.6, 0.6], size=(len(triangles), 3))
            weights = bary
            interpolated_normals = np.zeros((len(triangles), 3, 3))
            interpolated_tangents = np.zeros((len(triangles), 3, 4))
            interpolated_uvs = np.zeros((len(triangles), 3, 2))
            for corner in range(3):
                index = triangles[:, corner]
                weight = weights[:, :, corner:corner + 1]
                interpolated_normals += weight * normals[index][:, None, :]
                interpolated_tangents += weight * tangents[index][:, None, :]
                interpolated_uvs += weight * uvs[index][:, None, :]
            tangent_xyz = interpolated_tangents[..., :3]
            handedness = interpolated_tangents[..., 3]
            tangent_xyz /= np.maximum(np.linalg.norm(tangent_xyz, axis=2, keepdims=True), 1.0e-12)
            interpolated_normals /= np.maximum(np.linalg.norm(interpolated_normals, axis=2, keepdims=True), 1.0e-12)
            bitangent = np.cross(interpolated_normals, tangent_xyz) * handedness[..., None]
            sampled = sample_normal_texture(
                texture,
                interpolated_uvs[..., 0].reshape(-1),
                interpolated_uvs[..., 1].reshape(-1),
            ).reshape(interpolated_uvs[..., 0].shape + (3,))
            sampled *= scale
            mapped = (
                interpolated_normals
                + tangent_xyz * sampled[..., 0:1]
                + bitangent * sampled[..., 1:2]
            )
            mapped /= np.maximum(np.linalg.norm(mapped, axis=2, keepdims=True), 1.0e-12)
            cosine = np.clip(np.sum(mapped * interpolated_normals, axis=2), -1.0, 1.0)
            angles = np.degrees(np.arccos(cosine)).reshape(-1)
            previous = stats.get(name)
            stats[name] = np.concatenate([previous, angles]) if previous is not None else angles
            if not np.all(np.abs(np.abs(handedness) - 1.0) < 1.0e-3):
                problems.append(f"{label} {name}[{pi}] has non-unit TANGENT handedness")
            if name == "sedan_paint" and "COLOR_0" in prim["attributes"]:
                color = glb.accessor(prim["attributes"]["COLOR_0"]).astype(np.float64)
                if color[:, :3].std(axis=0).max() > 1.0 / 255.0 or color[:, :3].mean() < 250.0 / 255.0:
                    problems.append(f"paint COLOR_0 varies and can make visible blotches: min={color.min(0).tolist()}, max={color.max(0).tolist()}")
    for name, angles in sorted(stats.items()):
        mean = float(angles.mean())
        maximum = float(angles.max())
        print(f"normal-map deviation {name}: mean={mean:.4f}deg max={maximum:.4f}deg samples={len(angles)}")
        if mean > 1.0 or maximum > 3.0:
            problems.append(
                f"{label} {name} normal-map deviation is mean={mean:.4f}deg max={maximum:.4f}deg, limit is 1/3 degrees"
            )
    return problems


def plate_separation_problems(glb: Glb) -> list[str]:
    """앞번호판과 뒤판의 최대 바깥면 거리가 2 mm 이상인지 확인한다."""
    material_indices = {
        index for index, material in enumerate(glb.gltf["materials"]) if material.get("name") == "sedan_plate"
    }
    plate_points = []
    for node_index, node in enumerate(glb.gltf["nodes"]):
        if "mesh" not in node:
            continue
        for prim in glb.gltf["meshes"][node["mesh"]]["primitives"]:
            if prim.get("material") not in material_indices:
                continue
            positions = glb.accessor(prim["attributes"]["POSITION"])
            if node.get("translation"):
                positions = positions + np.asarray(node["translation"], dtype=np.float64)
            plate_points.append(positions[positions[:, 2] > 2.0])
    if not plate_points:
        return ["sedan_plate has no front geometry"]
    plate_points = np.vstack(plate_points)
    plate_low, plate_high = plate_points.min(axis=0), plate_points.max(axis=0)
    if not np.all(np.isfinite(plate_high)):
        return ["sedan_plate has no geometry"]
    plate_front_z = float(plate_high[2])
    backing_z = -np.inf
    backing_materials = {
        index
        for index, material in enumerate(glb.gltf["materials"])
        if material.get("name") == "sedan_dark_trim"
    }
    for node_index, node in enumerate(glb.gltf["nodes"]):
        if "mesh" not in node:
            continue
        for prim in glb.gltf["meshes"][node["mesh"]]["primitives"]:
            if prim.get("material") not in backing_materials:
                continue
            positions = glb.accessor(prim["attributes"]["POSITION"])
            if node.get("translation"):
                positions = positions + np.asarray(node["translation"], dtype=np.float64)
            candidate = positions[
                (positions[:, 0] >= float(plate_low[0]))
                & (positions[:, 0] <= float(plate_high[0]))
                & (positions[:, 1] >= float(plate_low[1]) - 0.005)
                & (positions[:, 1] <= float(plate_high[1]) + 0.005)
                & (positions[:, 2] > 2.0)
            ]
            if len(candidate):
                backing_z = max(backing_z, float(candidate[:, 2].max()))
    gap = plate_front_z - float(backing_z)
    print(f"front plate/backing z gap: {gap * 1000.0:.3f} mm")
    if gap < 0.002:
        return [f"front plate and backing gap is {gap * 1000.0:.3f} mm, minimum is 2 mm"]
    return []


def face_normal_deviation(glb: Glb, material_name: str) -> tuple[float, float] | None:
    """도장 정점 노멀이 연결된 면노멀 평균과 얼마나 어긋나는지 잰다."""
    material_index = next(
        (i for i, material in enumerate(glb.gltf["materials"]) if material.get("name") == material_name),
        None,
    )
    if material_index is None:
        return None
    angles = []
    for mesh in glb.gltf["meshes"]:
        for prim in mesh["primitives"]:
            if prim.get("material") != material_index:
                continue
            positions = glb.accessor(prim["attributes"]["POSITION"]).astype(np.float64)
            normals = glb.accessor(prim["attributes"]["NORMAL"]).astype(np.float64)
            triangles = glb.accessor(prim["indices"]).reshape(-1, 3)
            face_vectors = np.cross(
                positions[triangles[:, 1]] - positions[triangles[:, 0]],
                positions[triangles[:, 2]] - positions[triangles[:, 0]],
            )
            face_normals = face_vectors / np.maximum(np.linalg.norm(face_vectors, axis=1, keepdims=True), 1.0e-15)
            accumulated = np.zeros_like(positions)
            for corner in range(3):
                np.add.at(accumulated, triangles[:, corner], face_normals)
            groups = {}
            for index, position in enumerate(positions):
                groups.setdefault(tuple(np.round(position, 6)), []).append(index)
            for indices in groups.values():
                indices = np.asarray(indices, dtype=np.int64)
                face_average = accumulated[indices].sum(axis=0)
                face_average /= max(float(np.linalg.norm(face_average)), 1.0e-12)
                cosine = np.clip(normals[indices] @ face_average, -1.0, 1.0)
                angles.extend(np.degrees(np.arccos(cosine)).tolist())
    if not angles:
        return None
    values = np.asarray(angles)
    return float(values.mean()), float(values.max())


def paint_normal_smoothness_problems(glb: Glb) -> list[str]:
    problems = []
    if ORIGINAL.exists():
        original = face_normal_deviation(Glb(str(ORIGINAL)), "Paint_Blue")
        if original:
            print(f"paint vertex-normal deviation: original mean={original[0]:.4f}deg max={original[1]:.4f}deg")
    current = face_normal_deviation(glb, "sedan_paint")
    if current is None:
        return ["sedan_paint has no geometry for normal smoothness check"]
    mean, maximum = current
    print(f"paint vertex-normal deviation: current mean={mean:.4f}deg max={maximum:.4f}deg")
    if original and (mean > original[0] or maximum > original[1]):
        problems.append(
            f"paint vertex normals are not smoother than the source: current mean={mean:.4f}/max={maximum:.4f}, source mean={original[0]:.4f}/max={original[1]:.4f}"
        )
    return problems


def normal_data_type_problems(source: Glb, body: Glb, wheel: Glb) -> list[str]:
    problems = []
    for label, glb in (("source", source), ("sedan.glb", body), ("sedan_wheel.glb", wheel)):
        for mesh_index, mesh in enumerate(glb.gltf["meshes"]):
            for prim_index, prim in enumerate(mesh["primitives"]):
                accessor_index = prim["attributes"].get("NORMAL")
                if accessor_index is None:
                    continue
                accessor = glb.gltf["accessors"][accessor_index]
                if accessor["componentType"] != 5126 or accessor.get("normalized", False):
                    problems.append(
                        f"{label} {mesh.get('name', '?')}[{prim_index}] NORMAL must be unnormalized float32: "
                        f"componentType={accessor['componentType']}, normalized={accessor.get('normalized', False)}"
                    )
    print("NORMAL source data: unnormalized float32" if not problems else f"NORMAL source data issues: {len(problems)}")
    return problems


def source_normal_problems(body: Glb, wheel: Glb) -> list[str]:
    """현재 NORMAL이 원본 정점 값을 복사했는지 위치/재질로 짝지어 검사한다."""
    import build_sedan as builder

    source = Glb(str(ORIGINAL))
    source_normals = {}
    position_normals_exact = {}
    source_samples = {}
    base_samples = {}
    base_normals_exact = {}

    def add_sample(material: str, position: np.ndarray, normal: np.ndarray) -> None:
        key = (material, tuple(np.round(position, 3)))
        source_normals.setdefault(key, []).append(np.asarray(normal, dtype=np.float64))
        position_normals_exact.setdefault(tuple(np.round(position, 4)), []).append(np.asarray(normal, dtype=np.float64))
        source_samples.setdefault(material, []).append((np.asarray(position), np.asarray(normal)))

    def canonical_body_material(name: str, centroid: np.ndarray) -> str:
        if name == "Glass":
            if centroid[2] >= 0.0:
                return "sedan_glass_front"
            if abs(centroid[0]) >= 0.60 and centroid[2] >= -1.05:
                return "sedan_glass_side"
            return "sedan_glass_rear"
        if name == "LED_Red":
            return "sedan_brake" if centroid[1] > 0.906 else "sedan_tail"
        if name == "Lamp_Amber":
            return "sedan_signal_l" if centroid[0] > 0.0 else "sedan_signal_r"
        return builder.BODY_ALIAS[name]

    for prim in source.gltf["meshes"][0]["primitives"]:
        old_name = source.gltf["materials"][prim["material"]].get("name", "")
        positions = source.accessor(prim["attributes"]["POSITION"]).astype(np.float64)
        normals = source.accessor(prim["attributes"]["NORMAL"]).astype(np.float64)
        triangles = source.accessor(prim["indices"]).reshape(-1, 3)
        centroids = positions[triangles].mean(axis=1)
        # unreferenced 정점도 원본 값으로 복사되었는지 검사에 포함한다.
        for position, normal in zip(positions, normals):
            add_sample(builder.BODY_ALIAS[old_name], position, normal)
        for triangle_index, triangle in enumerate(triangles):
            material = canonical_body_material(old_name, centroids[triangle_index])
            for vertex_index in triangle:
                add_sample(material, positions[vertex_index], normals[vertex_index])
                base_samples.setdefault(old_name, []).append((positions[vertex_index], normals[vertex_index]))
                base_normals_exact.setdefault((old_name, tuple(np.round(positions[vertex_index], 3))), []).append(
                    np.asarray(normals[vertex_index], dtype=np.float64)
                )

    steering_mesh = source.gltf["meshes"][source.gltf["nodes"][5]["mesh"]]
    for prim in steering_mesh["primitives"]:
        material = builder.BODY_ALIAS[source.gltf["materials"][prim["material"]].get("name", "")]
        positions = source.accessor(prim["attributes"]["POSITION"]).astype(np.float64)
        normals = source.accessor(prim["attributes"]["NORMAL"]).astype(np.float64)
        for position, normal in zip(positions, normals):
            add_sample(material, position, normal)

    material_positions = {
        material: np.asarray([item[0] for item in samples], dtype=np.float64)
        for material, samples in source_samples.items()
    }
    material_normals = {
        material: np.asarray([item[1] for item in samples], dtype=np.float64)
        for material, samples in source_samples.items()
    }
    base_positions = {
        material: np.asarray([item[0] for item in samples], dtype=np.float64)
        for material, samples in base_samples.items()
    }
    base_normals = {
        material: np.asarray([item[1] for item in samples], dtype=np.float64)
        for material, samples in base_samples.items()
    }
    all_positions = np.vstack(list(material_positions.values()))
    all_normals = np.vstack(list(material_normals.values()))
    wheel_mesh = source.gltf["meshes"][source.gltf["nodes"][1]["mesh"]]
    source_wheel_positions = np.vstack(
        [source.accessor(p["attributes"]["POSITION"]).astype(np.float64) for p in wheel_mesh["primitives"]]
    )
    radial_scale = 0.5 / float(np.max(np.abs(source_wheel_positions[:, 1:])))
    axial_scale = 1.0 / float(source_wheel_positions[:, 0].max() - source_wheel_positions[:, 0].min())
    wheel_linear = np.array([[0.0, -radial_scale, 0.0], [axial_scale, 0.0, 0.0], [0.0, 0.0, radial_scale]])
    normal_linear = np.linalg.inv(wheel_linear).T
    for prim in wheel_mesh["primitives"]:
        old_name = source.gltf["materials"][prim["material"]].get("name", "")
        material = builder.materials_old_to_new(old_name)
        positions = source.accessor(prim["attributes"]["POSITION"]).astype(np.float64)
        normals = source.accessor(prim["attributes"]["NORMAL"]).astype(np.float64) @ normal_linear
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.0e-12)
        positions = positions @ wheel_linear.T
        for position, normal in zip(positions, normals):
            add_sample(material, position, normal)

    checked = 0
    missing = 0
    max_angle = 0.0
    sum_angle = 0.0
    worst = None
    missing_by_material = {}
    wheel_position_error = 0.0

    def compare(material: str, normal: np.ndarray, *positions: np.ndarray) -> None:
        nonlocal checked, missing, max_angle, sum_angle, worst
        candidates = None
        base_key = np.round(positions[0], 4)
        exact_position_candidates = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    key = tuple(base_key + np.array([dx, dy, dz]))
                    exact_position_candidates.extend(position_normals_exact.get(key, []))
        if exact_position_candidates:
            angles = [
                float(np.degrees(np.arccos(np.clip(float(normal @ candidate), -1.0, 1.0))))
                for candidate in exact_position_candidates
            ]
            angle = min(angles)
            checked += 1
            sum_angle += angle
            if angle > max_angle:
                max_angle = angle
                worst = (material, np.asarray(positions[0]).tolist(), angle)
            return
        for position in positions:
            candidates = source_normals.get((material, tuple(np.round(position, 3))))
            if candidates:
                break
        if candidates is None:
            base_for_material = {
                "sedan_glass_front": "Glass",
                "sedan_glass_side": "Glass",
                "sedan_glass_rear": "Glass",
                "sedan_dark_trim": None,
            }
            base_name = base_for_material.get(material)
            if base_name:
                candidates = base_normals_exact.get((base_name, tuple(np.round(position, 3))))
        if candidates is None or len(candidates) == 0:
            missing += 1
            missing_by_material[material] = missing_by_material.get(material, 0) + 1
            if missing_by_material[material] <= 2:
                print("missing", material, np.round(position, 6).tolist(), np.round(normal, 4).tolist())
            return
        angles = [float(np.degrees(np.arccos(np.clip(float(normal @ candidate), -1.0, 1.0)))) for candidate in candidates]
        angle = min(angles)
        checked += 1
        sum_angle += angle
        if angle > max_angle:
            max_angle = angle
            worst = (material, np.asarray(positions[-1]).tolist(), angle)

    for node_index, node in enumerate(body.gltf["nodes"]):
        if "mesh" not in node:
            continue
        node_name = node.get("name", "")
        for mesh in [body.gltf["meshes"][node["mesh"]]]:
            for prim in mesh["primitives"]:
                material = body.gltf["materials"][prim["material"]].get("name", "")
                positions = body.accessor(prim["attributes"]["POSITION"]).astype(np.float64)
                normals = body.accessor(prim["attributes"]["NORMAL"]).astype(np.float64)
                for position, normal in zip(positions, normals):
                    if (
                        material == "sedan_dark_trim"
                        and (np.isclose(position[2], 0.195) or np.isclose(position[2], 0.305))
                        and np.linalg.norm(position[:2] - np.array([0.37, 0.42])) <= 0.032
                    ):
                        continue
                    if node_name == "steering_wheel":
                        compare(material, normal, position)
                    elif node_name in builder.CALIPER_CENTERS_TARGET:
                        source_center = np.array([node["translation"][0], 0.345, 1.49])
                        compare(material, normal, position + source_center)
                    elif material in ("sedan_seat", "sedan_seat_insert", "sedan_belt_red"):
                        compare(
                            material,
                            normal,
                            position + np.array([0.0, 0.41, 0.0]) - builder.SEAT_SHIFT,
                            position + np.array([0.0, 0.41, 0.0]),
                        )
                    elif material == "sedan_plate":
                        compare(
                            material,
                            normal,
                            position + np.array([0.0, -builder.GROUND_SHIFT, -0.002]),
                            position + np.array([0.0, -builder.GROUND_SHIFT, 0.0]),
                        )
                    else:
                        compare(material, normal, position + np.array([0.0, -builder.GROUND_SHIFT, 0.0]))

    # 바퀴는 비균일 변환 뒤에도 source primitive와 vertex 순서가 같으므로 직접 짝짓는다.
    for source_prim in wheel_mesh["primitives"]:
        old_name = source.gltf["materials"][source_prim["material"]].get("name", "")
        material = builder.materials_old_to_new(old_name)
        output_prim = next(
            prim
            for prim in wheel.gltf["meshes"][0]["primitives"]
            if wheel.gltf["materials"][prim["material"]].get("name") == material
        )
        source_positions = source.accessor(source_prim["attributes"]["POSITION"]).astype(np.float64)
        expected_normals = source.accessor(source_prim["attributes"]["NORMAL"]).astype(np.float64) @ normal_linear
        expected_normals /= np.maximum(np.linalg.norm(expected_normals, axis=1, keepdims=True), 1.0e-12)
        output_positions = wheel.accessor(output_prim["attributes"]["POSITION"]).astype(np.float64)
        output_normals = wheel.accessor(output_prim["attributes"]["NORMAL"]).astype(np.float64)
        source_positions = source_positions @ wheel_linear.T
        position_error = float(np.max(np.linalg.norm(source_positions - output_positions, axis=1)))
        cosine = np.clip(np.sum(expected_normals * output_normals, axis=1), -1.0, 1.0)
        angles = np.degrees(np.arccos(cosine))
        checked += len(angles)
        sum_angle += float(angles.sum())
        wheel_max = float(angles.max())
        wheel_position_error = max(wheel_position_error, position_error)
        if wheel_max > max_angle:
            max_angle = wheel_max
            worst = (material, output_positions[int(angles.argmax())].tolist(), wheel_max)
        if position_error > 0.0005:
            problems_local = True
    # 생성된 스티어링 컬럼 연결관만 원본에 없다. 중복 가능성을 고려해 소량의 미매칭은 무시한다.
    if missing > 120:
        print("unmatched NORMAL materials:", sorted(missing_by_material.items(), key=lambda item: -item[1])[:20])
        return [f"{missing} NORMAL vertices could not be paired with the original GLB"]
    print(f"source NORMAL preservation: checked={checked}, unmatched_generated={missing}, mean={sum_angle / max(checked, 1):.6f}deg max={max_angle:.6f}deg")
    if worst:
        print("worst source NORMAL pair:", worst)
    problems = []
    if checked == 0 or max_angle > 0.5:
        problems.append(f"source NORMAL preservation max angle is {max_angle:.6f}deg, limit is 0.5deg")
    if wheel_position_error > 0.0005:
        problems.append(f"wheel vertices moved unexpectedly during NORMAL preservation pairing: {wheel_position_error:.8f} m")
    return problems


def material_problems(glb: Glb, wheel_glb: Glb) -> list[str]:
    problems = []
    materials = {material.get("name"): material for material in glb.gltf["materials"]}

    def specular_factor(name: str) -> float | None:
        return materials.get(name, {}).get("extensions", {}).get("KHR_materials_specular", {}).get("specularFactor")

    for name, expected in (("sedan_dark_trim", 0.20), ("sedan_grille", 0.15), ("sedan_chrome", 1.0)):
        actual = specular_factor(name)
        if actual is None or not math.isclose(actual, expected, abs_tol=0.001):
            problems.append(f"{name} specularFactor is {actual}, expected {expected}")

    chrome = materials.get("sedan_chrome", {}).get("pbrMetallicRoughness", {})
    if float(chrome.get("metallicFactor", 0.0)) != 1.0 or not 0.05 <= float(chrome.get("roughnessFactor", 1.0)) <= 0.10:
        problems.append(f"sedan_chrome must be metal 1 with roughness 0.05..0.10: {chrome}")
    grille = materials.get("sedan_grille", {})
    if grille.get("alphaMode") != "MASK" or float(grille.get("alphaCutoff", 1.0)) > 0.15 or "baseColorTexture" not in grille.get("pbrMetallicRoughness", {}):
        problems.append(f"sedan_grille alpha mask or base texture is missing: {grille}")
    else:
        texture_index = grille["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        image_index = glb.gltf["textures"][texture_index]["source"]
        data, _ = glb.image_bytes(image_index)
        with Image.open(io.BytesIO(data)) as opened:
            alpha = np.asarray(opened.convert("RGBA"))[..., 3]
        if float((alpha < 0.5).mean()) < 0.20:
            problems.append(f"sedan_grille texture has too few transparent texels: {float((alpha < 0.5).mean()):.4f}")

    paint = materials.get("sedan_paint", {})
    clearcoat = paint.get("extensions", {}).get("KHR_materials_clearcoat", {})
    if not math.isclose(float(clearcoat.get("clearcoatRoughnessFactor", -1.0)), 0.03, abs_tol=0.005):
        problems.append(f"sedan_paint clearcoatRoughnessFactor is {clearcoat}, expected about 0.03")
    if "COLOR_0" in next(
        prim["attributes"]
        for mesh in glb.gltf["meshes"]
        for prim in mesh["primitives"]
        if prim.get("material") == next(i for i, item in enumerate(glb.gltf["materials"]) if item.get("name") == "sedan_paint")
    ):
        problems.append("sedan_paint unexpectedly has COLOR_0")

    head = materials.get("sedan_head", {})
    strength = float(head.get("extensions", {}).get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 0.0))
    if strength < 2.0 or "emissiveTexture" in head or "baseColorTexture" in head.get("pbrMetallicRoughness", {}):
        problems.append(f"sedan_head must be a continuous uniform strip without sampled dashes: strength={strength}")

    for name in ("sedan_lens", "sedan_glass_front", "sedan_glass_side", "sedan_glass_rear"):
        pbr = materials.get(name, {}).get("pbrMetallicRoughness", {})
        color = pbr.get("baseColorFactor", [1, 1, 1, 1])
        specular = materials.get(name, {}).get("extensions", {}).get("KHR_materials_specular", {}).get("specularFactor")
        if max(color[:3]) > 0.02 or not 0.05 <= color[3] <= 0.24 or specular != 1.0:
            problems.append(f"{name} is not a dark specular-only transparent surface: color={color}, specular={specular}")

    colors = [
        glb.accessor(prim["attributes"]["COLOR_0"]).astype(np.float64)
        / (255.0 if glb.gltf["accessors"][prim["attributes"]["COLOR_0"]].get("normalized", False) else 1.0)
        for mesh in glb.gltf["meshes"]
        for prim in mesh["primitives"]
        if "COLOR_0" in prim["attributes"]
    ]
    if colors:
        minimum = min(float(value[:, :3].min()) for value in colors)
        if minimum < 0.55 - 1.0 / 255.0:
            problems.append(f"baked vertex-color AO is too dark: minimum={minimum:.6f}, minimum allowed is 0.55")
        print(f"baked vertex-color AO minimum: {minimum:.6f}")

    wheel_materials = {material.get("name"): material for material in wheel_glb.gltf["materials"]}
    for name in ("sedan_tyre", "sedan_tread", "sedan_sidewall"):
        pbr = wheel_materials.get(name, {}).get("pbrMetallicRoughness", {})
        if max(map(float, pbr.get("baseColorFactor", [1, 1, 1, 1])[:3])) > 0.07 or float(pbr.get("metallicFactor", 1.0)) > 0.01:
            problems.append(f"{name} is too bright or metallic: {pbr.get('baseColorFactor')}, metal={pbr.get('metallicFactor')}")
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
    source_glb = Glb(str(ORIGINAL)) if ORIGINAL.exists() else None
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
        if not np.allclose(translation, [0.37, 0.42, 0.16], atol=0.002):
            problems.append(f"steering center is {translation.tolist()}, expected [0.37, 0.42, 0.16]")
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
        problems += normal_map_problems(glb, label)
        if label == "sedan.glb":
            problems += plate_separation_problems(glb)
            if source_glb is None:
                problems.append("original Executive Sedan GLB is missing for NORMAL preservation check")
            else:
                problems += normal_data_type_problems(source_glb, glb, wheel)
                problems += source_normal_problems(glb, wheel)
                problems += lost_triangle_problems(source_glb, glb)
            problems += material_problems(glb, wheel)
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
