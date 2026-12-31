# SimReady 중간 파일을 텍스처와 glTF 로 묶어 게임용 GLB 를 쓰는 2단계
from __future__ import annotations

import io
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "npc_3d"))

from glb_writer import GlbBuilder  # noqa: E402

FILE_LIMIT = 1.2 * 1024 * 1024


def log(message: str) -> None:
    print(f"[simready] {message}", flush=True)


def load_rgb(path: str) -> np.ndarray:
    """PNG/JPEG 를 위쪽이 0 행인 uint8 배열로 읽는다."""
    with Image.open(path) as opened:
        return np.asarray(opened.convert("RGB"), dtype=np.uint8)


def linear_to_srgb(values):
    values = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    return np.where(values <= 0.0031308, values * 12.92,
                    1.055 * np.power(values, 1.0 / 2.4) - 0.055)


def resize_square(array: np.ndarray, size: int) -> np.ndarray:
    image = Image.fromarray(array)
    if image.size != (size, size):
        image = image.resize((size, size), Image.LANCZOS)
    return np.asarray(image, dtype=np.uint8)


def resample(source: np.ndarray, out_h: int, out_w: int,
             u0: float, u1: float, v0: float, v1: float) -> np.ndarray:
    """텍스처 영역 [u0,u1]x[v0,v1] 를 out_w x out_h 로 늘여서 뽑는다(v=0 이 위)."""
    height, width = source.shape[:2]
    u = u0 + (np.arange(out_w) + 0.5) / out_w * (u1 - u0)
    v = v0 + (np.arange(out_h) + 0.5) / out_h * (v1 - v0)
    x = np.mod(u * width, width) - 0.5
    y = np.mod(v * height, height) - 0.5
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0)[None, :, None]
    fy = (y - y0)[:, None, None]
    x0m = x0 % width
    x1m = (x0 + 1) % width
    y0m = y0 % height
    y1m = (y0 + 1) % height
    top = source[y0m[:, None], x0m[None, :]] * (1.0 - fx) + source[y0m[:, None], x1m[None, :]] * fx
    bottom = source[y1m[:, None], x0m[None, :]] * (1.0 - fx) + source[y1m[:, None], x1m[None, :]] * fx
    return (top * (1.0 - fy) + bottom * fy).astype(np.uint8)


def encode(array: np.ndarray, fmt: str, quality: int) -> tuple[bytes, str]:
    buffer = io.BytesIO()
    image = Image.fromarray(array)
    if fmt == "jpeg":
        image.save(buffer, format="JPEG", quality=quality, subsampling=0)
        return buffer.getvalue(), "image/jpeg"
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue(), "image/png"


def build_atlas(slot, kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """슬롯에 모인 그룹들을 한 장의 아틀라스로 굽는다."""
    size = slot["size"]
    albedo = np.zeros((size, size, 3), dtype=np.uint8)
    orm = np.zeros((size, size, 3), dtype=np.uint8)
    normal = np.zeros((size, size, 3), dtype=np.uint8)
    for group in slot["groups"]:
        cell = group.get("cell")
        if cell is None:
            continue
        x, y = int(round(cell["x"])), int(round(cell["y"]))
        w, h = int(round(cell["w"])), int(round(cell["h"]))
        if group["albedo_path"]:
            source = load_rgb(group["albedo_path"])
            patch = resample(source, h, w, cell["src_u0"], cell["src_u1"],
                             cell["src_v0"], cell["src_v1"])
        else:
            color = np.round(linear_to_srgb(group["base_color"][:3]) * 255.0).astype(np.uint8)
            patch = np.tile(color, (h, w, 1))
        albedo[y:y + h, x:x + w] = patch
        if group["orm_path"]:
            source = load_rgb(group["orm_path"])
            orm[y:y + h, x:x + w] = resample(source, h, w, cell["src_u0"], cell["src_u1"],
                                             cell["src_v0"], cell["src_v1"])
        if group["normal_path"]:
            source = load_rgb(group["normal_path"])
            normal[y:y + h, x:x + w] = resample(source, h, w, cell["src_u0"], cell["src_u1"],
                                                 cell["src_v0"], cell["src_v1"])
    return albedo, orm, normal


def add_images(glb: GlbBuilder, arrays, quality: int, normal_format: str):
    """(기본색, ORM, 노멀) 배열을 GLB 에 넣고 텍스처 번호를 돌려준다."""
    indexes = []
    for array, kind in zip(arrays, ("albedo", "orm", "normal")):
        if array is None:
            indexes.append(None)
            continue
        if kind == "normal":
            fmt = normal_format
        else:
            fmt = "jpeg"
        data, mime = encode(array, fmt, quality)
        index = glb.add_image(data, mime, name=kind)
        texture = glb.add_texture(index)
        indexes.append(texture)
    return indexes


def make_primitive(glb: GlbBuilder, positions, normals, uvs, tangents, indices, material):
    """정점 속성 accessor 를 만들고 primitive dict 를 돌려준다."""
    positions = np.asarray(positions, dtype=np.float32)
    normals = np.asarray(normals, dtype=np.float32)
    uvs = np.asarray(uvs, dtype=np.float32)
    tangents = np.asarray(tangents, dtype=np.float32)
    indices = np.asarray(indices).reshape(-1)
    index_dtype = np.uint16 if len(positions) < 65535 else np.uint32
    normal_int = np.clip(np.round(normals * 32767.0), -32768, 32767).astype(np.int16)
    tangent_int = np.clip(np.round(tangents * 32767.0), -32768, 32767).astype(np.int16)
    attributes = {
        "POSITION": glb.add_accessor(positions, "VEC3", target=34962, minmax=True),
        "NORMAL": glb.add_accessor(normal_int, "VEC3", normalized=True, target=34962),
        "TANGENT": glb.add_accessor(tangent_int, "VEC4", normalized=True, target=34962),
        "TEXCOORD_0": glb.add_accessor(uvs, "VEC2", target=34962),
    }
    index_accessor = glb.add_accessor(indices.astype(index_dtype), "SCALAR", target=34963)
    return {"attributes": attributes, "indices": index_accessor, "material": int(material), "mode": 4}


def build(npz_path: str, manifest_path: str, output_path: str,
          normal_format: str = "png", quality: int = 88) -> bytes:
    with np.load(npz_path) as data:
        positions = data["positions"]
        normals = data["normals"]
        uvs = data["uvs"]
        tangents = data["tangents"]
        indices = data["indices"]
        face_slot = data["face_slot"]
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)

    glb = GlbBuilder()
    glb.gltf["asset"]["copyright"] = (
        "NVIDIA SimReady assets (CC BY 4.0), modified and converted for this project"
    )
    slot_of_group = {}
    for slot_index, slot in enumerate(manifest["slots"]):
        for group in slot["groups"]:
            slot_of_group[group["id"]] = slot_index

    materials = []
    for slot_index, slot in enumerate(manifest["slots"]):
        if slot["kind"] == "atlas":
            arrays = build_atlas(slot, slot["kind"])
        elif slot["kind"] == "constant":
            group = slot["groups"][0]
            albedo = None
            orm = resize_square(load_rgb(group["orm_path"]), slot["size"]) if group["orm_path"] else None
            normal = resize_square(load_rgb(group["normal_path"]), slot["size"]) if group["normal_path"] else None
            arrays = (albedo, orm, normal)
        else:
            group = slot["groups"][0]
            albedo = resize_square(load_rgb(group["albedo_path"]), slot["size"]) if group["albedo_path"] else None
            orm = resize_square(load_rgb(group["orm_path"]), slot["size"]) if group["orm_path"] else None
            normal = resize_square(load_rgb(group["normal_path"]), slot["size"]) if group["normal_path"] else None
            arrays = (albedo, orm, normal)
        wrap = 33071 if slot["kind"] == "atlas" else 10497
        sampler = glb.add_sampler(wrap_s=wrap, wrap_t=wrap)
        base_tex, orm_tex, normal_tex = add_images(glb, arrays, quality, normal_format)
        material = {
            "name": f"{manifest['name']}_{slot_index}",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 1.0,
                "roughnessFactor": 1.0,
            },
        }
        if slot["kind"] == "constant":
            material["pbrMetallicRoughness"]["baseColorFactor"] = list(slot["groups"][0]["base_color"][:3]) + [1.0]
        if base_tex is not None:
            material["pbrMetallicRoughness"]["baseColorTexture"] = {"index": base_tex}
        if orm_tex is not None:
            material["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": orm_tex}
            material["occlusionTexture"] = {"index": orm_tex}
        if normal_tex is not None:
            material["normalTexture"] = {"index": normal_tex}
        materials.append(glb.add_material(material))
        log(f"슬롯 {slot_index} {slot['kind']}: 텍스처 {base_tex}/{orm_tex}/{normal_tex}")

    primitives = []
    for slot_index in range(len(manifest["slots"])):
        faces = np.nonzero(face_slot == slot_index)[0]
        if len(faces) == 0:
            continue
        used = np.unique(indices[faces].reshape(-1))
        remap = np.full(len(positions), -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        primitives.append(make_primitive(
            glb,
            positions[used],
            normals[used],
            uvs[used],
            tangents[used],
            remap[indices[faces]],
            materials[slot_index],
        ))
        log(f"프리미티브 {slot_index}: 삼각형 {len(faces)} 정점 {len(used)}")

    mesh = glb.add_mesh(primitives, name=manifest["name"])
    node = glb.add_node({"mesh": mesh, "name": manifest["name"]})
    glb.gltf["scenes"][0]["nodes"].append(node)
    return glb.build()


def main() -> int:
    if len(sys.argv) < 4:
        raise SystemExit("사용법: build_glb.py <중간.npz> <manifest.json> <출력.glb>")
    npz_path, manifest_path, output_path = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    best = None
    fallback = None
    for normal_format, quality in (("png", 88), ("jpeg", 92), ("jpeg", 82), ("jpeg", 72)):
        data = build(npz_path, manifest_path, output_path, normal_format, quality)
        size = len(data)
        log(f"노멀 {normal_format} 품질 {quality}: {size} 바이트")
        if fallback is None or size < fallback[0]:
            fallback = (size, data, normal_format, quality)
        if size <= FILE_LIMIT:
            best = (size, data, normal_format, quality)
            break
    if best is None:
        best = fallback
    size, data, normal_format, quality = best
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "wb") as handle:
        handle.write(data)
    log(f"썼다 {output_path}: {size} 바이트 (노멀 {normal_format}, 품질 {quality})")
    if size > FILE_LIMIT:
        log(f"주의: {size} 바이트로 1.2 MB 제한을 넘었다")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
