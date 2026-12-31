# SimReady 소품 GLB 의 크기·원점·삼각형·재질·텍스처·파일 크기·법선·접선을 규약과 대조한다
from __future__ import annotations

import io
import json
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

PROPS = HERE / "props.json"
SIZE_TOLERANCE = 0.01
ORIGIN_TOLERANCE = 0.01
FILE_LIMIT = 1.4 * 1024 * 1024
TOTAL_LIMIT = 5 * 1024 * 1024
TEXTURE_LIMIT = 1024
MAX_MATERIALS = 3


def load_spec() -> list[dict]:
    with open(PROPS, encoding="utf-8") as handle:
        return json.load(handle)["assets"]


def accessor_values(glb: Glb, accessor_index: int) -> np.ndarray:
    """정규화된 accessor 를 실제 값으로 되돌린다."""
    accessor = glb.gltf["accessors"][accessor_index]
    values = glb.accessor(accessor_index).astype(np.float64)
    if accessor.get("normalized", False):
        component = accessor["componentType"]
        if component == 5120:
            values = values / 127.0
        elif component == 5121:
            values = values / 255.0
        elif component == 5122:
            values = values / 32767.0
        elif component == 5123:
            values = values / 65535.0
    return values


def mesh_bounds(glb: Glb) -> tuple[np.ndarray, np.ndarray]:
    low = np.array([np.inf] * 3)
    high = -low
    for node in glb.gltf["nodes"]:
        if "mesh" not in node:
            continue
        offset = np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
        for prim in glb.gltf["meshes"][node["mesh"]]["primitives"]:
            positions = accessor_values(glb, prim["attributes"]["POSITION"])
            low = np.minimum(low, positions.min(axis=0) + offset)
            high = np.maximum(high, positions.max(axis=0) + offset)
    return low, high


def flipped_face_pairs(glb: Glb) -> int:
    """서로 이웃한 두 삼각형의 면 노멀이 거의 반대이면 뒤집힌 면으로 센다."""
    total = 0
    for mesh in glb.gltf["meshes"]:
        for prim in mesh["primitives"]:
            positions = accessor_values(glb, prim["attributes"]["POSITION"])
            indices = glb.accessor(prim["indices"]).reshape(-1, 3)
            if len(indices) == 0:
                continue
            a = positions[indices[:, 0]]
            b = positions[indices[:, 1]]
            c = positions[indices[:, 2]]
            normals = np.cross(b - a, c - a)
            lengths = np.linalg.norm(normals, axis=1, keepdims=True)
            keep = lengths[:, 0] > 1.0e-9
            normals = normals[keep] / lengths[keep]
            faces = indices[keep]
            edges: dict = {}
            for face_index, (x, y, z) in enumerate(faces):
                for u, v in ((x, y), (y, z), (z, x)):
                    key = (min(u, v), max(u, v))
                    edges.setdefault(key, []).append(face_index)
            for pair in edges.values():
                if len(pair) == 2 and float(np.dot(normals[pair[0]], normals[pair[1]])) < -0.9:
                    total += 1
    return total


def check_asset(asset: dict) -> tuple[list[str], dict]:
    problems: list[str] = []
    path = ROOT / asset["output"]
    info: dict = {}
    if not path.exists():
        return [f"{asset['output']} 이 없다"], info
    size_bytes = os.path.getsize(path)
    info["bytes"] = size_bytes
    if size_bytes > FILE_LIMIT:
        problems.append(f"파일 크기 {size_bytes} 바이트가 1.4 MB 를 넘는다")
    glb = Glb(str(path))
    nodes = glb.gltf.get("nodes", [])
    meshes = glb.gltf.get("meshes", [])
    materials = glb.gltf.get("materials", [])
    primitives = [prim for mesh in meshes for prim in mesh["primitives"]]
    info["nodes"] = len(nodes)
    info["meshes"] = len(meshes)
    info["materials"] = len(materials)
    info["primitives"] = len(primitives)
    if len(nodes) != 1:
        problems.append(f"노드가 {len(nodes)} 개다 (1 개여야 한다)")
    if len(meshes) != 1:
        problems.append(f"메시가 {len(meshes)} 개다 (1 개여야 한다)")
    if len(materials) > MAX_MATERIALS:
        problems.append(f"재질이 {len(materials)} 개다 (최대 {MAX_MATERIALS} 개)")
    if len(primitives) > MAX_MATERIALS:
        problems.append(f"프리미티브가 {len(primitives)} 개다 (최대 {MAX_MATERIALS} 개)")
    for node in nodes:
        if node.get("rotation") or node.get("scale") or node.get("translation"):
            problems.append("노드에 변환이 남아 있다 (메시에 구워 넣어야 한다)")

    triangles = 0
    for prim in primitives:
        indices = glb.accessor(prim["indices"]).reshape(-1)
        triangles += len(indices) // 3
        if len(indices) == 0:
            problems.append("삼각형이 없는 프리미티브가 있다")
        attributes = prim["attributes"]
        counts = {name: glb.gltf["accessors"][index]["count"]
                  for name, index in attributes.items()}
        if len(set(counts.values())) != 1:
            problems.append(f"정점 속성 개수가 다르다 {counts}")
        for name, index in attributes.items():
            values = accessor_values(glb, index)
            if not np.isfinite(values).all():
                problems.append(f"{name} 에 유한하지 않은 값이 있다")
        if "POSITION" not in attributes or "NORMAL" not in attributes:
            problems.append("POSITION 또는 NORMAL 이 없다")
        if "TEXCOORD_0" not in attributes:
            problems.append("UV(TEXCOORD_0) 가 없다")
        for key in ("POSITION", "NORMAL", "TANGENT", "TEXCOORD_0"):
            if key in attributes and glb.gltf["accessors"][attributes[key]]["componentType"] != 5126:
                problems.append(f"{key} 가 float32 가 아니라서 Bevy 가 버린다")
        if "TANGENT" not in attributes:
            problems.append("접선(TANGENT) 이 없다")
        if "NORMAL" in attributes:
            normals = accessor_values(glb, attributes["NORMAL"])
            lengths = np.linalg.norm(normals, axis=1)
            if len(lengths) and (np.abs(lengths - 1.0) > 0.02).any():
                worst = float(np.abs(lengths - 1.0).max())
                problems.append(f"법선 길이가 1 에서 {worst:.4f} 만큼 벗어난다")
            else:
                info["normal_length"] = (float(lengths.min()), float(lengths.max()))
        if "TANGENT" in attributes:
            tangents = accessor_values(glb, attributes["TANGENT"])
            xyz = tangents[:, :3]
            lengths = np.linalg.norm(xyz, axis=1)
            if len(lengths) and (np.abs(lengths - 1.0) > 0.02).any():
                problems.append(f"접선 길이가 1 이 아니다 (최대 오차 {float(np.abs(lengths - 1.0).max()):.4f})")
            handedness = tangents[:, 3]
            if len(handedness) and (np.abs(np.abs(handedness) - 1.0) > 0.01).any():
                problems.append("접선 handedness 가 ±1 이 아니다")
    info["triangles"] = triangles
    if triangles > asset["max_triangles"]:
        problems.append(f"삼각형 {triangles} 개가 상한 {asset['max_triangles']} 를 넘는다")

    low, high = mesh_bounds(glb)
    measured = high - low
    info["measured"] = measured.tolist()
    info["origin"] = low.tolist()
    target = np.asarray(asset["size"], dtype=np.float64)
    error = np.abs(measured - target)
    if (error > SIZE_TOLERANCE).any():
        problems.append(f"크기 {np.round(measured, 4).tolist()} 가 규약 {asset['size']} 와 {SIZE_TOLERANCE} m 넘게 다르다")
    if abs(float(low[1])) > ORIGIN_TOLERANCE:
        problems.append(f"바닥이 y={float(low[1]):.4f} 이다 (0 이어야 한다)")
    center_x = float((low[0] + high[0]) / 2.0)
    center_z = float((low[2] + high[2]) / 2.0)
    if abs(center_x) > ORIGIN_TOLERANCE:
        problems.append(f"X 중심이 {center_x:.4f} 이다 (0 이어야 한다)")
    if abs(center_z) > ORIGIN_TOLERANCE:
        problems.append(f"Z 중심이 {center_z:.4f} 이다 (0 이어야 한다)")

    flips = flipped_face_pairs(glb)
    info["flipped"] = flips
    if flips:
        problems.append(f"뒤집힌 면 이웃 쌍이 {flips} 개 있다")

    image_sizes = []
    for index, image in enumerate(glb.gltf.get("images", [])):
        data, mime = glb.image_bytes(index)
        with Image.open(io.BytesIO(data)) as opened:
            image_sizes.append((mime, opened.size))
            if max(opened.size) > TEXTURE_LIMIT:
                problems.append(f"텍스처 {index} 가 {opened.size} 로 1024 를 넘는다")
    info["textures"] = image_sizes
    for material in materials:
        mode = material.get("alphaMode", "OPAQUE")
        if mode not in ("OPAQUE", "MASK"):
            problems.append(f"재질 {material.get('name')} 의 alphaMode 가 {mode} 이다 (OPAQUE 또는 MASK 이어야 한다)")
        pbr = material.get("pbrMetallicRoughness", {})
        base = pbr.get("baseColorTexture")
        if base is not None:
            mime = glb.gltf["images"][glb.gltf["textures"][base["index"]]["source"]].get("mimeType", "")
            if mime != "image/jpeg" and mode == "OPAQUE":
                problems.append(f"기본색 텍스처가 {mime} 이다 (JPEG 이어야 한다)")
        normal = material.get("normalTexture")
        if normal is not None:
            mime = glb.gltf["images"][glb.gltf["textures"][normal["index"]]["source"]].get("mimeType", "")
            if mime not in ("image/jpeg", "image/png"):
                problems.append(f"노멀 텍스처가 {mime} 이다")
        if "metallicRoughnessTexture" not in pbr:
            problems.append(f"재질 {material.get('name')} 에 ORM 텍스처가 없다")
    return problems, info


def main() -> int:
    assets = load_spec()
    problems: list[str] = []
    total = 0
    print(f"{'소품':<20}{'삼각형':>8}{'정점':>8}{'재질':>5}{'KB':>8}  {'크기 X x Y x Z':<28}{'상태'}")
    for asset in assets:
        asset_problems, info = check_asset(asset)
        problems += [f"{asset['name']}: {problem}" for problem in asset_problems]
        total += info.get("bytes", 0)
        size = info.get("measured", [0.0, 0.0, 0.0])
        state = "FAIL" if asset_problems else "PASS"
        print(f"{asset['name']:<20}{info.get('triangles', 0):>8}{'':>8}{info.get('materials', 0):>5}"
              f"{info.get('bytes', 0) / 1024:>8.0f}  "
              f"{size[0]:.3f} x {size[1]:.3f} x {size[2]:.3f}".ljust(28) + f"  {state}")
        for problem in asset_problems:
            print(f"    FAIL {asset['name']}: {problem}")
    print(f"전체 파일 크기 {total / (1024 * 1024):.2f} MB (상한 5.00 MB)")
    if total > TOTAL_LIMIT:
        problems.append(f"전체 파일 크기 {total} 바이트가 5 MB 를 넘는다")
    for problem in problems:
        print("FAIL:", problem)
    print("RESULT:", "FAIL" if problems else "PASS", f"({len(problems)} problems)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
