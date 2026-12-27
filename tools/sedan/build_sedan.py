# 원본 세단 GLB를 게임 규약에 맞는 차체/바퀴 GLB로 변환하는 스크립트
from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "tools" / "npc_3d"))

from glb_reader import Glb  # noqa: E402
from glb_writer import GlbBuilder  # noqa: E402


SOURCE = Path("C:/Users/cmy/bevy_garage/target/sedan/dl/executive-sedan.glb")
BODY_OUT = ROOT / "assets" / "sedan.glb"
WHEEL_OUT = ROOT / "assets" / "sedan_wheel.glb"

# 원본 바닥 y=0을 물리 차체 중심 y=-0.41로 옮긴다.
GROUND_SHIFT = -0.41
WHEEL_CENTER = np.array([0.80, 0.345, 1.49], dtype=np.float64)


def rename_material(name: str) -> str:
    """임시 이름도 규약을 벗어나지 않게 sedan_ 접두어를 붙인다."""
    if name.startswith("sedan_"):
        return name
    if name == "LED":
        return "sedan_head"
    if name == "LED_Red":
        return "sedan_tail"
    if name == "Lamp_Amber":
        return "sedan_signal"
    return f"sedan_{name}"


def copy_resources(source: Glb, out: GlbBuilder) -> list[dict]:
    """이미지/텍스처/샘플러를 같은 순서로 복사해 재질 참조를 유지한다."""
    for sampler in source.gltf.get("samplers", []):
        out.gltf["samplers"].append(copy.deepcopy(sampler))
    for image in source.gltf.get("images", []):
        view = source.gltf["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        data = source.bin[start : start + view["byteLength"]]
        out.add_image(data, image.get("mimeType", "image/png"), image.get("name", "texture"))
    for texture in source.gltf.get("textures", []):
        out.add_texture(texture["source"], texture.get("sampler"))
    return [copy.deepcopy(item) for item in source.gltf["materials"]]


def copy_materials(source: Glb, out: GlbBuilder) -> dict[int, int]:
    mats = copy_resources(source, out)
    mapping = {}
    for old_index, material in enumerate(mats):
        new_material = copy.deepcopy(material)
        new_material["name"] = rename_material(new_material.get("name", f"material{old_index}"))
        mapping[old_index] = out.add_material(new_material)
    return mapping


def transform_normal(normals: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """비균일 스케일에서도 노멀 방향을 유지한다."""
    inverse_transpose = np.linalg.inv(matrix[:3, :3]).T
    out = normals @ inverse_transpose
    length = np.linalg.norm(out, axis=1, keepdims=True)
    return (out / np.maximum(length, 1.0e-12)).astype(np.float32)


def copy_primitive(
    source: Glb,
    out: GlbBuilder,
    prim: dict,
    material_index: int,
    position_matrix: np.ndarray | None = None,
    translation: np.ndarray | None = None,
) -> dict:
    """POSITION/NORMAL/TANGENT만 변환하고 나머지 정점 속성은 그대로 복사한다."""
    attrs: dict[str, int] = {}
    positions = source.accessor(prim["attributes"]["POSITION"]).astype(np.float64)
    linear = np.eye(3) if position_matrix is None else np.asarray(position_matrix)[:3, :3]
    positions = positions @ linear.T
    if translation is not None:
        positions = positions + np.asarray(translation, dtype=np.float64)
    attrs["POSITION"] = out.add_accessor(positions.astype(np.float32), "VEC3", target=34962, minmax=True)

    normals = source.accessor(prim["attributes"]["NORMAL"]).astype(np.float64)
    attrs["NORMAL"] = out.add_accessor(transform_normal(normals, linear), "VEC3", target=34962)

    for name in ("TEXCOORD_0", "COLOR_0", "JOINTS_0", "WEIGHTS_0"):
        if name in prim["attributes"]:
            values = source.accessor(prim["attributes"][name])
            source_accessor = source.gltf["accessors"][prim["attributes"][name]]
            attrs[name] = out.add_accessor(
                values,
                attribute_spec(name)[1],
                normalized=source_accessor.get("normalized", False),
                target=34962,
            )
    if "TANGENT" in prim["attributes"]:
        tangent = source.accessor(prim["attributes"]["TANGENT"]).astype(np.float64)
        xyz = tangent[:, :3] @ linear.T
        xyz /= np.maximum(np.linalg.norm(xyz, axis=1, keepdims=True), 1.0e-12)
        tangent[:, :3] = xyz
        attrs["TANGENT"] = out.add_accessor(tangent.astype(np.float32), "VEC4", target=34962)

    indices = source.accessor(prim["indices"]).reshape(-1).astype(np.uint32)
    index_accessor = out.add_accessor(indices, "SCALAR", target=34963)
    if "targets" in prim:
        raise ValueError("morph target이 있는 primitive는 이 변환에서 지원하지 않습니다")
    return {"attributes": attrs, "indices": index_accessor, "material": material_index, "mode": prim.get("mode", 4)}


def attribute_spec(name: str) -> tuple[type, str]:
    specs = {
        "TEXCOORD_0": (np.float32, "VEC2"),
        "COLOR_0": (np.uint8, "VEC4"),
        "JOINTS_0": (np.uint16, "VEC4"),
        "WEIGHTS_0": (np.float32, "VEC4"),
    }
    return specs[name]


def write_glb(path: Path, builder: GlbBuilder, name: str) -> int:
    builder.gltf["asset"] = {
        "version": "2.0",
        "generator": "bevy_garage tools/sedan/build_sedan.py",
        "copyright": (
            '"Executive Sedan" by vinish.dev (https://vinish.dev/free-3d-models/), '
            "CC BY 4.0; modified by bevy_garage"
        ),
        "extras": {
            "title": "Bevy Garage Sedan",
            "source": str(SOURCE),
            "license": "CC BY 4.0",
        },
    }
    data = builder.build()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print(f"wrote {path}: {len(data)} bytes, {name}")
    return len(data)


def build_body(source: Glb, primitives: list[dict]) -> GlbBuilder:
    out = GlbBuilder()
    materials = copy_materials(source, out)
    body_prims = [
        copy_primitive(source, out, prim, materials[prim["material"]], translation=[0.0, GROUND_SHIFT, 0.0])
        for prim in primitives
    ]
    mesh = out.add_mesh(body_prims, "sedan_body_mesh")
    body_node = out.add_node({"name": "sedan_body", "mesh": mesh})
    steering_mesh_index = source.gltf["nodes"][5]["mesh"]
    steering_prims = [
        copy_primitive(source, out, prim, materials[prim["material"]]) for prim in source.gltf["meshes"][steering_mesh_index]["primitives"]
    ]
    steering_mesh = out.add_mesh(steering_prims, "steering_wheel_mesh")
    steering_node = out.add_node(
        {"name": "steering_wheel", "mesh": steering_mesh, "translation": [0.37, 0.80 + GROUND_SHIFT, 0.27]}
    )
    out.gltf["scenes"][0]["nodes"] = [body_node, steering_node]
    return out


def build_wheel(source: Glb) -> tuple[GlbBuilder, int]:
    out = GlbBuilder()
    materials = copy_materials(source, out)
    mesh_index = source.gltf["nodes"][1]["mesh"]
    old_positions = np.vstack(
        [source.accessor(p["attributes"]["POSITION"]).astype(np.float64) for p in source.gltf["meshes"][mesh_index]["primitives"]]
    )
    axial = float(old_positions[:, 0].max() - old_positions[:, 0].min())
    radius = float(max(old_positions[:, 1].max(), -old_positions[:, 1].min(), old_positions[:, 2].max(), -old_positions[:, 2].min()))
    radial_scale = 0.5 / radius
    axial_scale = 1.0 / axial
    # 원본 왼쪽 바퀴의 +X 바깥면을 단위 바퀴의 +Y로 회전한다.
    linear = np.array(
        [
            [0.0, -radial_scale, 0.0],
            [axial_scale, 0.0, 0.0],
            [0.0, 0.0, radial_scale],
        ],
        dtype=np.float64,
    )
    prims = [
        copy_primitive(source, out, prim, materials[prim["material"]], position_matrix=linear)
        for prim in source.gltf["meshes"][mesh_index]["primitives"]
    ]
    mesh = out.add_mesh(prims, "sedan_wheel_mesh")
    node = out.add_node({"name": "sedan_wheel", "mesh": mesh})
    out.gltf["scenes"][0]["nodes"] = [node]
    return out, len(prims)


def main() -> None:
    source = Glb(str(SOURCE))
    source_meshes = source.gltf["meshes"]
    body_builder = build_body(source, source_meshes[0]["primitives"])
    wheel_builder, wheel_primitive_count = build_wheel(source)
    extensions = set(source.gltf.get("extensionsUsed", []))
    if extensions:
        body_builder.gltf["extensionsUsed"] = sorted(extensions)
        wheel_builder.gltf["extensionsUsed"] = sorted(extensions)
    write_glb(BODY_OUT, body_builder, "body")
    write_glb(WHEEL_OUT, wheel_builder, f"wheel ({wheel_primitive_count} primitives)")


if __name__ == "__main__":
    main()
