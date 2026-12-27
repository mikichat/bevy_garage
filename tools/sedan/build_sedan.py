# 원본 세단 GLB를 실사에 가깝게 손질하고 게임 규약 GLB 두 개로 만든다
from __future__ import annotations

import copy
import io
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "tools" / "npc_3d"))

from glb_reader import Glb  # noqa: E402
from glb_writer import GlbBuilder  # noqa: E402


SOURCE = Path("C:/Users/cmy/bevy_garage/target/sedan/dl/executive-sedan.glb")
BODY_OUT = ROOT / "assets" / "sedan.glb"
WHEEL_OUT = ROOT / "assets" / "sedan_wheel.glb"

GROUND_SHIFT = -0.41
SEAT_SHIFT = np.array([0.0, -0.03, 0.10], dtype=np.float64)
DRIVER_SEAT_MIN = np.array([0.10, -10.0, -0.65])
DRIVER_SEAT_MAX = np.array([0.65, 10.0, 0.06])
STEERING_CENTER_TARGET = np.array([0.37, 0.39, 0.21])
CALIPER_CENTERS_TARGET = {
    "caliper_FL": np.array([0.80, -0.065, 1.49]),
    "caliper_FR": np.array([-0.80, -0.065, 1.49]),
}

COPYRIGHT = (
    '"Executive Sedan" by vinish.dev (https://vinish.dev/free-3d-models/), '
    "CC BY 4.0; modified by bevy_garage"
)


@dataclass
class Prepared:
    """GLB accessor를 만들기 전에 같은 재질끼리 합칠 수 있는 primitive 데이터."""

    positions: np.ndarray
    normals: np.ndarray
    triangles: np.ndarray
    material: str
    source_material: str
    translation: np.ndarray
    linear: np.ndarray
    uv: np.ndarray | None = None
    tangent: np.ndarray | None = None
    colors: np.ndarray | None = None


def copy_resources(source: Glb, out: GlbBuilder) -> dict[str, dict]:
    """원본 이미지와 텍스처 참조를 같은 순서로 복사한다."""
    for sampler in source.gltf.get("samplers", []):
        out.gltf["samplers"].append(copy.deepcopy(sampler))
    for image in source.gltf.get("images", []):
        view = source.gltf["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        data = source.bin[start : start + view["byteLength"]]
        out.add_image(data, image.get("mimeType", "image/png"), image.get("name", "texture"))
    for texture in source.gltf.get("textures", []):
        out.add_texture(texture["source"], texture.get("sampler"))
    return {m.get("name", f"material{i}"): copy.deepcopy(m) for i, m in enumerate(source.gltf["materials"])}


def add_image(out: GlbBuilder, image: Image.Image, name: str, jpeg: bool = False) -> int:
    """결정적으로 다시 만들 수 있는 PNG/JPEG 텍스처를 GLB에 넣는다."""
    stream = io.BytesIO()
    if jpeg:
        image.convert("RGB").save(stream, "JPEG", quality=92, optimize=False, subsampling=0)
        mime = "image/jpeg"
    else:
        image.save(stream, "PNG", optimize=False, compress_level=6)
        mime = "image/png"
    image_index = out.add_image(stream.getvalue(), mime, name)
    sampler_index = out.add_sampler(wrap_s=10497, wrap_t=10497)
    return out.add_texture(image_index, sampler_index)


def paint_normal_image(size: int = 512) -> Image.Image:
    """도장이 이어져 보이도록 주기성을 갖는 잔물결/금속 입자 노멀 맵을 만든다."""
    rng = np.random.default_rng(20261227)
    grid = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float64)
    x, y = np.meshgrid(grid, grid)
    height = np.zeros((size, size), dtype=np.float64)
    for _ in range(42):
        fx = int(rng.integers(2, 19))
        fy = int(rng.integers(2, 19))
        amplitude = float(rng.uniform(0.0007, 0.0021))
        phase = float(rng.uniform(0.0, math.tau))
        height += amplitude * np.sin(math.tau * (fx * x + fy * y) + phase)
    flakes = rng.random((size, size))
    rolled = sum(np.roll(np.roll(flakes, dy, axis=0), dx, axis=1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9.0
    height += 0.0008 * (rolled - 0.5)
    dy, dx = np.gradient(height)
    normal = np.stack([-dx * 4.5, -dy * 4.5, np.ones_like(height)], axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    return Image.fromarray(((normal * 0.5 + 0.5) * 255).astype(np.uint8), "RGB")


def lens_image(kind: str) -> Image.Image:
    """전조등/후미등 렌즈 안쪽 반사판과 줄무늬 텍스처를 만든다."""
    width, height = 256, 128
    image = Image.new("RGBA", (width, height), (12, 12, 14, 255))
    draw = ImageDraw.Draw(image)
    if kind == "head":
        base = (232, 238, 248, 255)
        for x in range(8, width, 18):
            draw.line((x, 18, x, height - 18), fill=base, width=4)
        for y in range(24, height - 16, 18):
            draw.arc((-70, y, width + 70, y + 54), 0, 180, fill=(185, 198, 215, 255), width=3)
        draw.rounded_rectangle((4, 4, width - 5, height - 5), radius=14, outline=(70, 76, 86, 255), width=3)
    else:
        base = (198, 14, 18, 255)
        for x in range(10, width, 16):
            draw.line((x, 14, x, height - 14), fill=base, width=5)
        draw.rounded_rectangle((4, 4, width - 5, height - 5), radius=12, outline=(90, 5, 8, 255), width=3)
        draw.line((width // 2, 10, width // 2, height - 10), fill=(245, 72, 70, 255), width=3)
    return image


def plate_image() -> Image.Image:
    """한국형 흰색 긴 번호판을 무발급 문자열 000가 0000으로 그린다."""
    width, height = 512, 100
    image = Image.new("RGB", (width, height), (248, 249, 250))
    draw = ImageDraw.Draw(image)
    draw.rectangle((2, 2, width - 3, height - 3), outline=(18, 18, 18), width=4)
    font = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 59)
    text = "000가 0000"
    box = draw.textbbox((0, 0), text, font=font)
    draw.text(((width - box[2] + box[0]) / 2 - box[0], (height - box[3] + box[1]) / 2 - box[1]), text, font=font, fill=(12, 12, 12))
    return image


def sidewall_image() -> Image.Image:
    """상표 없이 규격 표기만 반복하는 타이어 옆면 텍스처를 만든다."""
    width, height = 1024, 256
    image = Image.new("RGB", (width, height), (20, 20, 21))
    draw = ImageDraw.Draw(image)
    draw.line((0, 28, width, 28), fill=(42, 42, 44), width=2)
    draw.line((0, height - 29, width, height - 29), fill=(38, 38, 40), width=2)
    font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 48)
    text = "225/45 R19 94W"
    box = draw.textbbox((0, 0), text, font=font)
    for x in (80, 592):
        draw.text((x, (height - box[3] + box[1]) / 2 - box[1]), text, font=font, fill=(108, 108, 110))
    return image


def disc_images(size: int = 512) -> tuple[Image.Image, Image.Image]:
    """브레이크 디스크의 동심원 마모 결을 색과 노멀 텍스처로 만든다."""
    yy, xx = np.mgrid[:size, :size]
    center = (size - 1) / 2.0
    radius = np.sqrt((xx - center) ** 2 + (yy - center) ** 2) / center
    rings = 0.5 + 0.5 * np.sin(radius * math.tau * 31.0)
    value = 84 + rings * 18 + (1.0 - radius) * 35
    color = np.stack([value, value * 0.98, value * 0.94], axis=2).clip(0, 255).astype(np.uint8)
    radial = np.gradient(rings)[0] * 55.0
    normal = np.stack([-radial, -radial, np.ones_like(radial)], axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    normal_image = ((normal * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(color, "RGB"), Image.fromarray(normal_image, "RGB")


def set_texture(material: dict, slot: str, texture_index: int, scale: float | None = None) -> None:
    entry = {"index": texture_index}
    if scale is not None:
        entry["scale"] = scale
    if slot == "baseColor":
        material.setdefault("pbrMetallicRoughness", {})["baseColorTexture"] = entry
    elif slot == "normal":
        material["normalTexture"] = entry
    elif slot == "emissive":
        material["emissiveTexture"] = entry


def set_specular(material: dict, factor: float) -> None:
    """Bevy 0.20은 KHR_materials_specular.specularFactor를 reflectance=factor*0.5로 읽는다."""
    material.setdefault("extensions", {})["KHR_materials_specular"] = {"specularFactor": factor}


def wheel_names() -> tuple[tuple[str, str, float], ...]:
    return (
        ("Bolt", "sedan_wheel_bolt", 0.35),
        ("Alloy", "sedan_wheel_alloy", 0.28),
        ("Alloy_Dark", "sedan_wheel_alloy_dark", 0.40),
        ("Cap", "sedan_wheel_cap", 0.25),
        ("Disc", "sedan_wheel_disc", 0.48),
        ("Disc_Hat", "sedan_wheel_disc_hat", 0.52),
        ("Dark", "sedan_wheel_dark", 0.45),
        ("Tyre", "sedan_tyre", 0.95),
        ("Tread_Car", "sedan_tread", 0.94),
        ("Sidewall", "sedan_sidewall", 0.90),
    )


def build_body_materials(out: GlbBuilder, source_materials: dict[str, dict]) -> dict[str, int]:
    textures = {
        "paint_normal": add_image(out, paint_normal_image(), "sedan_paint_normal"),
        "plate": add_image(out, plate_image(), "sedan_plate_000ga0000", jpeg=True),
        "head_lens": add_image(out, lens_image("head"), "sedan_head_lens"),
        "tail_lens": add_image(out, lens_image("tail"), "sedan_tail_lens"),
    }

    def based(name: str, fallback: str) -> dict:
        return copy.deepcopy(source_materials.get(name, source_materials.get(fallback, {})))

    def material(name: str, base: str, fallback: str, **pbr) -> None:
        item = based(base, fallback)
        item["name"] = name
        rough = item.get("pbrMetallicRoughness", {})
        rough.update(pbr)
        item["pbrMetallicRoughness"] = rough
        materials[name] = out.add_material(item)

    materials: dict[str, int] = {}
    material("sedan_paint", "Paint_Blue", "Paint_Blue", roughnessFactor=0.17, metallicFactor=0.75)
    paint = out.gltf["materials"][materials["sedan_paint"]]
    paint["extensions"] = {"KHR_materials_clearcoat": {"clearcoatFactor": 1.0, "clearcoatRoughnessFactor": 0.03}}
    set_texture(paint, "normal", textures["paint_normal"], 0.16)

    material("sedan_dark_trim", "Gap", "Gap", baseColorFactor=[0.021, 0.021, 0.023, 1.0], roughnessFactor=0.84, metallicFactor=0.0)
    material("sedan_chassis_metal", "Steel", "Steel", baseColorFactor=[0.20, 0.22, 0.24, 1.0], roughnessFactor=0.46, metallicFactor=0.88)
    material("sedan_piano", "Piano", "Gap", roughnessFactor=0.07, metallicFactor=0.12)
    material("sedan_plastic", "Plastic", "Gap", roughnessFactor=0.60, metallicFactor=0.0)
    material("sedan_chrome", "Chrome", "Chrome", baseColorFactor=[0.86, 0.89, 0.94, 1.0], roughnessFactor=0.07, metallicFactor=1.0)
    material("sedan_glass_front", "Glass", "Glass", baseColorFactor=[0.04, 0.05, 0.06, 0.10], roughnessFactor=0.015, metallicFactor=0.05)
    material("sedan_glass_side", "Glass", "Glass", baseColorFactor=[0.04, 0.05, 0.06, 0.25], roughnessFactor=0.02, metallicFactor=0.05)
    material("sedan_glass_rear", "Glass", "Glass", baseColorFactor=[0.03, 0.04, 0.05, 0.34], roughnessFactor=0.02, metallicFactor=0.05)
    for name in ("sedan_glass_front", "sedan_glass_side", "sedan_glass_rear"):
        item = out.gltf["materials"][materials[name]]
        item["alphaMode"] = "BLEND"
        item["doubleSided"] = True
    material("sedan_frit", "Frit", "Gap", roughnessFactor=0.24, metallicFactor=0.0)
    material("sedan_lens", "Lens", "Glass", baseColorFactor=[0.86, 0.91, 0.97, 0.12], roughnessFactor=0.030, metallicFactor=0.0)
    material("sedan_lens_red", "Lens_Red", "Lens", baseColorFactor=[0.42, 0.02, 0.03, 0.36], roughnessFactor=0.05, metallicFactor=0.0)
    for name in ("sedan_lens", "sedan_lens_red"):
        item = out.gltf["materials"][materials[name]]
        item["alphaMode"] = "BLEND"
        item["doubleSided"] = True
    set_texture(out.gltf["materials"][materials["sedan_lens_red"]], "baseColor", textures["tail_lens"])
    material("sedan_lamp_housing", "Lamp_Black", "Gap", baseColorFactor=[0.018, 0.020, 0.023, 1.0], roughnessFactor=0.28, metallicFactor=0.35)
    material("sedan_head", "LED", "LED", baseColorFactor=[1.0, 0.99, 0.94, 1.0], roughnessFactor=0.16, metallicFactor=0.0)
    material("sedan_tail", "LED_Red", "LED_Red", baseColorFactor=[0.75, 0.03, 0.03, 1.0], roughnessFactor=0.22, metallicFactor=0.0)
    material("sedan_brake", "LED_Red", "LED_Red", baseColorFactor=[0.86, 0.03, 0.03, 1.0], roughnessFactor=0.20, metallicFactor=0.0)
    material("sedan_signal_l", "Lamp_Amber", "Lamp_Amber", roughnessFactor=0.18, metallicFactor=0.0)
    material("sedan_signal_r", "Lamp_Amber", "Lamp_Amber", roughnessFactor=0.18, metallicFactor=0.0)
    for name, color, strength in (
        ("sedan_head", [1.0, 0.98, 0.91], 3.0),
        ("sedan_tail", [0.72, 0.012, 0.012], 1.7),
        ("sedan_brake", [0.88, 0.015, 0.015], 3.2),
        ("sedan_signal_l", [0.72, 0.20, 0.004], 1.9),
        ("sedan_signal_r", [0.72, 0.20, 0.004], 1.9),
    ):
        item = out.gltf["materials"][materials[name]]
        item["emissiveFactor"] = color
        item["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": strength}}
    set_texture(out.gltf["materials"][materials["sedan_head"]], "baseColor", textures["head_lens"])
    set_texture(out.gltf["materials"][materials["sedan_head"]], "emissive", textures["head_lens"])
    for name in ("sedan_tail", "sedan_brake"):
        set_texture(out.gltf["materials"][materials[name]], "baseColor", textures["tail_lens"])
        set_texture(out.gltf["materials"][materials[name]], "emissive", textures["tail_lens"])
    material("sedan_projector", "Projector", "Chrome", baseColorFactor=[0.075, 0.085, 0.098, 1.0], roughnessFactor=0.08, metallicFactor=1.0)
    material("sedan_reflector", "Reflector", "Lens_Red", baseColorFactor=[0.42, 0.03, 0.03, 1.0], roughnessFactor=0.24, metallicFactor=0.0)
    material("sedan_grille", "Mesh_Square", "Plastic", baseColorFactor=[0.10, 0.11, 0.12, 1.0], roughnessFactor=0.08, metallicFactor=1.0)
    grille = out.gltf["materials"][materials["sedan_grille"]]
    grille["alphaMode"] = "MASK"
    grille["alphaCutoff"] = 0.5
    grille["doubleSided"] = True
    material("sedan_mirror", "Mirror", "Chrome", baseColorFactor=[0.88, 0.91, 0.95, 1.0], roughnessFactor=0.05, metallicFactor=1.0)
    material("sedan_plate", "Plate", "Plastic", baseColorFactor=[1.0, 1.0, 1.0, 1.0], roughnessFactor=0.42, metallicFactor=0.0)
    set_texture(out.gltf["materials"][materials["sedan_plate"]], "baseColor", textures["plate"])
    material("sedan_trim", "Trim", "Plastic", roughnessFactor=0.72, metallicFactor=0.0)
    material("sedan_skin", "Skin", "Trim", roughnessFactor=0.75, metallicFactor=0.0)
    material("sedan_carpet", "Carpet", "Gap", baseColorFactor=[0.016, 0.017, 0.019, 1.0], roughnessFactor=1.0, metallicFactor=0.0)
    material("sedan_headliner", "Headliner", "Plastic", roughnessFactor=1.0, metallicFactor=0.0)
    material("sedan_seat", "Seat", "Plastic", roughnessFactor=0.58, metallicFactor=0.0)
    material("sedan_seat_insert", "Seat_Insert", "Seat", roughnessFactor=0.68, metallicFactor=0.0)
    material("sedan_wood", "Wood", "Piano", roughnessFactor=0.20, metallicFactor=0.0)
    material("sedan_screens", "Screens", "Plastic", roughnessFactor=0.10, metallicFactor=0.0)
    material("sedan_speaker", "Speaker", "Gap", roughnessFactor=0.72, metallicFactor=0.35)
    material("sedan_belt", "Belt", "Gap", roughnessFactor=0.90, metallicFactor=0.0)
    material("sedan_belt_red", "Belt_Red", "Belt", roughnessFactor=0.60, metallicFactor=0.0)
    material("sedan_pedal", "Pedal", "Steel", roughnessFactor=0.38, metallicFactor=0.90)
    material("sedan_caliper", "Caliper_Grey", "Steel", baseColorFactor=[0.48, 0.045, 0.05, 1.0], roughnessFactor=0.34, metallicFactor=0.70)
    # 원본 노멀 맵은 Bevy 기준으로 지나치게 세므로 공통으로 눈에 안 띄는 세기로 낮춘다.
    for material_index in materials.values():
        item = out.gltf["materials"][material_index]
        if "normalTexture" in item:
            item["normalTexture"]["scale"] = 0.045
    out.gltf["materials"][materials["sedan_paint"]]["normalTexture"]["scale"] = 0.16
    for name, factor in (
        ("sedan_dark_trim", 0.20),
        ("sedan_chassis_metal", 0.22),
        ("sedan_grille", 0.15),
        ("sedan_chrome", 1.0),
        ("sedan_mirror", 1.0),
    ):
        set_specular(out.gltf["materials"][materials[name]], factor)
    # LED 지오메트리가 가는 점선이므로 텍스처 줄무늬 없이 이어진 균일 띠로 만든다.
    head = out.gltf["materials"][materials["sedan_head"]]
    head["pbrMetallicRoughness"].pop("baseColorTexture", None)
    head.pop("emissiveTexture", None)
    return materials


def build_wheel_materials(out: GlbBuilder, source_materials: dict[str, dict]) -> dict[str, int]:
    sidewall = add_image(out, sidewall_image(), "sedan_tyre_sidewall")
    disc_base, disc_normal = disc_images()
    disc_base_index = add_image(out, disc_base, "sedan_brake_disc")
    disc_normal_index = add_image(out, disc_normal, "sedan_brake_disc_normal")

    materials = {}
    for old, new, rough in wheel_names():
        item = copy.deepcopy(source_materials[old])
        item["name"] = new
        pbr = item.setdefault("pbrMetallicRoughness", {})
        pbr["roughnessFactor"] = rough
        if new in ("sedan_tyre", "sedan_tread", "sedan_sidewall"):
            pbr["baseColorFactor"] = [0.045, 0.047, 0.050, 1.0]
            pbr["metallicFactor"] = 0.0
            set_specular(item, 0.15)
        materials[old] = out.add_material(item)
    set_texture(out.gltf["materials"][materials["Sidewall"]], "baseColor", sidewall)
    set_texture(out.gltf["materials"][materials["Disc"]], "baseColor", disc_base_index)
    set_texture(out.gltf["materials"][materials["Disc"]], "normal", disc_normal_index, 0.045)
    for material_index in materials.values():
        item = out.gltf["materials"][material_index]
        if "normalTexture" in item:
            item["normalTexture"]["scale"] = 0.045
    out.gltf["materials"][materials["Disc"]]["normalTexture"]["scale"] = 0.018
    return materials


def transform_normals(normals: np.ndarray, linear: np.ndarray) -> np.ndarray:
    inverse_transpose = np.linalg.inv(linear).T
    values = normals @ inverse_transpose
    length = np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1.0e-12)
    return (values / length).astype(np.float32)


def compute_tangents(positions: np.ndarray, normals: np.ndarray, uvs: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """삼각형 접선을 정점별로 평균해 glTF TANGENT를 만든다."""
    tangents = np.zeros_like(positions, dtype=np.float64)
    counts = np.zeros(len(positions), dtype=np.int32)
    p = positions[triangles]
    t = uvs[triangles]
    e1 = p[:, 1] - p[:, 0]
    e2 = p[:, 2] - p[:, 0]
    duv1 = t[:, 1] - t[:, 0]
    duv2 = t[:, 2] - t[:, 0]
    denominator = duv1[:, 0] * duv2[:, 1] - duv2[:, 0] * duv1[:, 1]
    valid = np.abs(denominator) > 1.0e-12
    tangent = np.zeros_like(e1)
    tangent[valid] = (e1[valid] * duv2[valid, 1, None] - e2[valid] * duv1[valid, 1, None]) / denominator[valid, None]
    for corner in range(3):
        index = triangles[:, corner]
        for axis in range(3):
            tangents[:, axis] += np.bincount(index, weights=tangent[:, axis], minlength=len(tangents))
        np.add.at(counts, index, 1)
    tangents /= np.maximum(counts[:, None], 1)
    tangents -= normals * np.sum(tangents * normals, axis=1, keepdims=True)
    fallback = np.cross(normals, np.array([0.0, 0.0, 1.0]))
    small = np.linalg.norm(tangents, axis=1) < 1.0e-8
    tangents[small] = fallback[small]
    length = np.maximum(np.linalg.norm(tangents, axis=1), 1.0e-12)
    tangents /= length[:, None]
    return np.column_stack([tangents, np.ones(len(tangents))]).astype(np.float32)


def paint_uv(positions: np.ndarray) -> np.ndarray:
    """한 방향 투영으로 도장 UV를 이어 주고 타일 경계를 피한다."""
    return np.column_stack([0.5 + positions[:, 0] * 0.025, 0.5 + positions[:, 2] * 0.025]).astype(np.float32)


def lens_uv(positions: np.ndarray) -> np.ndarray:
    return np.column_stack([0.5 + positions[:, 0] * 2.2, 0.5 + positions[:, 1] * 2.2]).astype(np.float32)


def light_uv(positions: np.ndarray) -> np.ndarray:
    return np.column_stack([0.5 + positions[:, 0] * 4.0, 0.5 + positions[:, 1] * 5.0]).astype(np.float32)


def plate_uv(positions: np.ndarray) -> np.ndarray:
    """앞/뒤 두 번호판 쿼드를 새로 그린 판 이미지 전체에 대응시킨다."""
    minimum = positions.min(axis=0)
    maximum = positions.max(axis=0)
    u = (positions[:, 0] - minimum[0]) / max(maximum[0] - minimum[0], 1.0e-9)
    v = np.empty(len(positions), dtype=np.float64)
    front = positions[:, 2] > 0.0
    front_positions = positions[front]
    rear_positions = positions[~front]
    if len(front_positions):
        front_height = max(float(front_positions[:, 1].max() - front_positions[:, 1].min()), 1.0e-9)
        v[front] = (front_positions[:, 1].max() - front_positions[:, 1]) / front_height
    if len(rear_positions):
        rear_height = max(float(rear_positions[:, 1].max() - rear_positions[:, 1].min()), 1.0e-9)
        v[~front] = (rear_positions[:, 1].max() - rear_positions[:, 1]) / rear_height
    return np.column_stack([u, v]).astype(np.float32)


def disc_uv(positions: np.ndarray) -> np.ndarray:
    radius = np.sqrt(positions[:, 1] ** 2 + positions[:, 2] ** 2)
    angle = np.arctan2(positions[:, 2], positions[:, 1]) / math.tau + 0.5
    low, high = float(radius.min()), float(radius.max())
    v = (radius - low) / max(high - low, 1.0e-6)
    return np.column_stack([angle, v]).astype(np.float32)


def uv_for_material(material: str, positions: np.ndarray) -> np.ndarray:
    if material == "sedan_paint":
        return paint_uv(positions)
    if material in ("sedan_lens", "sedan_lens_red"):
        return lens_uv(positions)
    if material in ("sedan_head", "sedan_tail", "sedan_brake"):
        return light_uv(positions)
    if material == "sedan_wheel_disc":
        return disc_uv(positions)
    return np.column_stack([positions[:, 0], positions[:, 1]]).astype(np.float32)


UV_MATERIALS = {
    "sedan_paint",
    "sedan_lens",
    "sedan_lens_red",
    "sedan_head",
    "sedan_tail",
    "sedan_brake",
    "sedan_plate",
    "sedan_plastic",
    "sedan_trim",
    "sedan_skin",
    "sedan_seat",
    "sedan_seat_insert",
    "sedan_wood",
    "sedan_screens",
    "sedan_grille",
    "sedan_sidewall",
    "sedan_tread",
    "sedan_tyre",
    "sedan_wheel_disc",
}
COLOR_MATERIALS = {
    "sedan_dark_trim",
    "sedan_chassis_metal",
    "sedan_carpet",
    "sedan_grille",
}


def ambient_occlusion(source_material: str, positions: np.ndarray) -> np.ndarray:
    """바퀴집·하부·문틈·그릴·실내 바닥 AO를 정점색으로 굽는다."""
    gray = np.ones(len(positions), dtype=np.float32)
    y = positions[:, 1]
    if source_material == "Gap":
        gray.fill(0.58)
    elif source_material == "Arch":
        gray.fill(0.76)
        centers = ((0.8, 1.49), (-0.8, 1.49), (0.8, -1.49), (-0.8, -1.49))
        for cx, cz in centers:
            distance = np.sqrt((positions[:, 0] - cx) ** 2 + (positions[:, 2] - cz) ** 2)
            near = (distance < 0.55) & (y < 0.78)
            gray[near] = np.minimum(gray[near], 0.44 + 0.55 * distance[near] / 0.55)
    elif source_material in ("Under", "Chassis", "Exhaust", "Cast", "Pad", "Bolt", "Steel", "Spring", "Damper"):
        gray[:] = np.clip(0.74 - (y - 0.15) * 0.90, 0.44, 0.78)
    elif source_material in ("Mesh_Square", "Grille_Frame"):
        gray[:] = np.clip(0.70 - (0.42 - y) * 0.70, 0.48, 0.72)
    elif source_material == "Carpet":
        gray[:] = np.clip(0.82 - (y - 0.19) * 0.65, 0.58, 0.82)
    else:
        gray.fill(0.68)
    color = np.repeat(gray[:, None], 4, axis=1)
    color[:, 3] = 255
    return np.rint(color * 255).astype(np.uint8)


def extract_record(
    source: Glb,
    prim: dict,
    material: str,
    source_material: str | None,
    translation,
    linear: np.ndarray | None = None,
    triangle_mask: np.ndarray | None = None,
    make_uv: bool = False,
    bake_color: bool = False,
) -> Prepared:
    """원본 primitive를 선택적으로 추출·변환해 합치기 전 데이터로 만든다."""
    positions = source.accessor(prim["attributes"]["POSITION"]).astype(np.float64)
    indices = source.accessor(prim["indices"]).reshape(-1)
    if triangle_mask is None:
        triangles = indices.reshape(-1, 3).astype(np.int32)
        selected = np.arange(len(positions), dtype=np.int32)
    else:
        triangles = indices.reshape(-1, 3)[triangle_mask]
        selected, inverse = np.unique(triangles, return_inverse=True)
        triangles = inverse.reshape(-1, 3).astype(np.int32)

    old_positions = positions[selected]
    normals = source.accessor(prim["attributes"]["NORMAL"]).astype(np.float64)[selected]
    if material == "sedan_plate":
        uv = plate_uv(old_positions)
    elif "TEXCOORD_0" in prim["attributes"] and material != "sedan_wheel_disc":
        uv = source.accessor(prim["attributes"]["TEXCOORD_0"]).astype(np.float32)[selected]
    elif make_uv or material in UV_MATERIALS:
        uv = uv_for_material(material, old_positions)
    else:
        uv = None
    tangent = None
    if "TANGENT" in prim["attributes"]:
        tangent = source.accessor(prim["attributes"]["TANGENT"]).astype(np.float64)[selected].copy()

    linear = np.eye(3) if linear is None else np.asarray(linear, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64)
    positions = old_positions @ linear.T + translation
    normals = transform_normals(normals, linear)
    if tangent is not None:
        tangent[:, :3] = tangent[:, :3] @ linear.T
        tangent[:, :3] /= np.maximum(np.linalg.norm(tangent[:, :3], axis=1, keepdims=True), 1.0e-12)
        tangent = tangent.astype(np.float32)
    colors = ambient_occlusion(source_material or material, old_positions) if bake_color else None
    return Prepared(
        positions=positions.astype(np.float32),
        normals=normals,
        triangles=triangles,
        material=material,
        source_material=source_material,
        translation=translation,
        linear=linear,
        uv=uv,
        tangent=tangent,
        colors=colors,
    )


BODY_ALIAS = {
    "Paint_Blue": "sedan_paint",
    "Gap": "sedan_dark_trim",
    "Arch": "sedan_dark_trim",
    "Under": "sedan_dark_trim",
    "Seal": "sedan_dark_trim",
    "Plastic": "sedan_plastic",
    "Piano": "sedan_piano",
    "Wiper": "sedan_dark_trim",
    "Handle_Cup": "sedan_dark_trim",
    "Glass": "sedan_glass_front",
    "Frit": "sedan_frit",
    "Chrome": "sedan_chrome",
    "Steel": "sedan_chassis_metal",
    "Bolt": "sedan_chassis_metal",
    "Cast": "sedan_chassis_metal",
    "Exhaust": "sedan_chassis_metal",
    "Chassis": "sedan_chassis_metal",
    "Spring": "sedan_chassis_metal",
    "Damper": "sedan_chassis_metal",
    "Pad": "sedan_chassis_metal",
    "Caliper_Grey": "sedan_caliper",
    "Dark": "sedan_dark_trim",
    "Lens": "sedan_lens",
    "Lens_Red": "sedan_lens_red",
    "Lamp_Black": "sedan_lamp_housing",
    "Lamp_Wall": "sedan_lamp_housing",
    "Lamp_RedDark": "sedan_lamp_housing",
    "LED": "sedan_head",
    "LED_Red": "sedan_tail",
    "Lamp_Amber": "sedan_signal_l",
    "Projector": "sedan_projector",
    "Reflector": "sedan_reflector",
    "Grille_Frame": "sedan_chrome",
    "Mesh_Square": "sedan_grille",
    "Mirror": "sedan_mirror",
    "Mirror_Case": "sedan_dark_trim",
    "Plate": "sedan_plate",
    "Plate_Back": "sedan_dark_trim",
    "Trim": "sedan_trim",
    "Skin": "sedan_skin",
    "Carpet": "sedan_carpet",
    "Headliner": "sedan_headliner",
    "Seat": "sedan_seat",
    "Seat_Insert": "sedan_seat_insert",
    "Wood": "sedan_wood",
    "Screens": "sedan_screens",
    "Screen_Edge": "sedan_dark_trim",
    "Speaker": "sedan_speaker",
    "Belt": "sedan_belt",
    "Belt_Red": "sedan_belt_red",
    "Pedal": "sedan_pedal",
}


def split_material(source_material: str, centroid: np.ndarray) -> str:
    if source_material == "Glass":
        x, z = centroid[0], centroid[2]
        if z >= 0.0:
            return "sedan_glass_front"
        if abs(x) >= 0.60 and z >= -1.05:
            return "sedan_glass_side"
        return "sedan_glass_rear"
    if source_material == "LED_Red":
        return "sedan_brake" if centroid[1] > 0.906 else "sedan_tail"
    if source_material == "Lamp_Amber":
        return "sedan_signal_l" if centroid[0] > 0.0 else "sedan_signal_r"
    return BODY_ALIAS[source_material]


def split_labels(source: Glb, prim: dict, classify) -> tuple[np.ndarray, np.ndarray]:
    positions = source.accessor(prim["attributes"]["POSITION"])
    triangles = source.accessor(prim["indices"]).reshape(-1, 3)
    centroids = positions[triangles].mean(axis=1)
    labels = np.array([classify(center) for center in centroids])
    return labels, centroids


def cylinder_record(material: str, center: np.ndarray, radius: float, z0: float, z1: float, segments: int = 36) -> Prepared:
    """운전대를 뽑은 뒤 기둥 빈틈을 메는 짧은 연결관을 만든다."""
    theta = np.linspace(0.0, math.tau, segments, endpoint=True)
    ring = np.column_stack([np.cos(theta), np.sin(theta)])
    bottom = center[:2] + ring * radius
    top = bottom.copy()
    positions = np.vstack(
        [
            np.column_stack([bottom, np.full(segments, z0)]),
            np.column_stack([top, np.full(segments, z1)]),
            [center[0], center[1], z0],
            [center[0], center[1], z1],
        ]
    )
    triangles = []
    for i in range(segments):
        j = (i + 1) % segments
        triangles += [[i, j, segments + i], [j, segments + j, segments + i]]
    bottom_center = 2 * segments
    top_center = 2 * segments + 1
    for i in range(segments):
        j = (i + 1) % segments
        triangles += [[bottom_center, j, i], [top_center, segments + i, segments + j]]
    radial = np.zeros_like(positions)
    radial[:-2, :2] = positions[:-2, :2] - center[:2]
    radial[:-2] /= np.maximum(np.linalg.norm(radial[:-2], axis=1, keepdims=True), 1.0e-12)
    radial[bottom_center] = [0.0, 0.0, -1.0]
    radial[top_center] = [0.0, 0.0, 1.0]
    colors = np.full((len(positions), 4), 255, dtype=np.uint8)
    colors[:, :3] = 160
    return Prepared(
        positions=positions.astype(np.float32),
        normals=radial.astype(np.float32),
        triangles=np.asarray(triangles, dtype=np.int32),
        material=material,
        source_material="Generated",
        translation=np.zeros(3),
        linear=np.eye(3),
        colors=colors,
    )


def smooth_patch_normals(positions: np.ndarray, triangles: np.ndarray, source_normals: np.ndarray) -> np.ndarray:
    """도장 삼각형 연결로 면적 가중 평균 노멀을 만들어 원본의 울퉁불퉁한 정점 노멀을 완화한다."""
    face_vectors = np.cross(
        positions[triangles[:, 1]] - positions[triangles[:, 0]],
        positions[triangles[:, 2]] - positions[triangles[:, 0]],
    )
    face_normals = face_vectors / np.maximum(np.linalg.norm(face_vectors, axis=1, keepdims=True), 1.0e-15)
    accumulated = np.zeros_like(positions, dtype=np.float64)
    groups = {}
    for corner in range(3):
        np.add.at(accumulated, triangles[:, corner], face_normals)
    # UV 패치 경계에서 복제된 정점도 같은 위치끼리 묶어 노멀은 한 번에 매끈하게 만든다.
    for index, position in enumerate(positions):
        groups.setdefault(tuple(np.round(position, 6)), []).append(index)
    for indices in groups.values():
        indices = np.asarray(indices, dtype=np.int64)
        average = accumulated[indices].sum(axis=0)
        length = np.linalg.norm(average)
        if length > 1.0e-12:
            accumulated[indices] = average / length
    lengths = np.linalg.norm(accumulated, axis=1)
    smooth = np.where(lengths[:, None] > 1.0e-12, accumulated / np.maximum(lengths[:, None], 1.0e-12), source_normals)
    smooth /= np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1.0e-12)
    return smooth.astype(np.float32)


def patch_paint_record(record: Prepared) -> Prepared:
    """도장을 삼각형 단위 패치로 투영하고, 경계 정점은 복제하되 노멀은 유지한다."""
    positions = record.positions.astype(np.float64)
    normals = record.normals.astype(np.float64)
    triangles = record.triangles.astype(np.int32)
    face_normals = np.cross(
        positions[triangles[:, 1]] - positions[triangles[:, 0]],
        positions[triangles[:, 2]] - positions[triangles[:, 0]],
    )
    face_normals /= np.maximum(np.linalg.norm(face_normals, axis=1, keepdims=True), 1.0e-15)
    axes = np.argmax(np.abs(face_normals), axis=1)
    welded: dict[tuple, int] = {}
    new_positions = []
    new_normals = []
    new_uvs = []
    new_tangents = []
    new_triangles = []
    uv_scale = 0.8
    axis_vectors = {
        0: (np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])),
        1: (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        2: (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
    }
    for triangle in triangles:
        axis = int(axes[len(new_triangles)])
        vertex_indices = []
        for old_index in triangle:
            position = positions[old_index]
            normal = normals[old_index]
            # 같은 패치 안의 공유 정점은 다시 잇는다. 패치가 다르면 경계에서 복제된다.
            key = (axis, tuple(np.round(position, 6)), tuple(np.round(normal, 5)))
            if key not in welded:
                welded[key] = len(new_positions)
                world_u, world_v = axis_vectors[axis]
                tangent = world_u - normal * np.dot(normal, world_u)
                length = np.linalg.norm(tangent)
                if length < 1.0e-8:
                    tangent = np.cross(normal, world_v)
                    length = np.linalg.norm(tangent)
                tangent /= max(length, 1.0e-12)
                bitangent = np.cross(normal, tangent)
                handedness = 1.0 if np.dot(bitangent, world_v) >= 0.0 else -1.0
                new_positions.append(position)
                new_normals.append(normal)
                new_tangents.append(np.concatenate([tangent, [handedness]]))
                new_uvs.append([0.0, 0.0])
            vertex_indices.append(welded[key])
        new_triangles.append(vertex_indices)

    new_positions = np.asarray(new_positions, dtype=np.float64)
    new_normals = np.asarray(new_normals, dtype=np.float64)
    new_tangents = np.asarray(new_tangents, dtype=np.float64)
    new_uvs = np.asarray(new_uvs, dtype=np.float64)
    all_axes = np.asarray([key[0] for key in welded], dtype=np.int32)
    new_normals = smooth_patch_normals(new_positions, np.asarray(new_triangles, dtype=np.int32), new_normals).astype(np.float64)
    for vertex_index, axis in enumerate(all_axes):
        world_u, world_v = axis_vectors[int(axis)]
        tangent = world_u - new_normals[vertex_index] * np.dot(new_normals[vertex_index], world_u)
        length = np.linalg.norm(tangent)
        if length < 1.0e-8:
            tangent = np.cross(new_normals[vertex_index], world_v)
            length = np.linalg.norm(tangent)
        tangent /= max(float(length), 1.0e-12)
        bitangent = np.cross(new_normals[vertex_index], tangent)
        handedness = 1.0 if np.dot(bitangent, world_v) >= 0.0 else -1.0
        new_tangents[vertex_index] = np.concatenate([tangent, [handedness]])
    for axis in range(3):
        selected = all_axes == axis
        if not selected.any():
            continue
        selected_positions = new_positions[selected]
        minimum = selected_positions.min(axis=0)
        if axis == 0:
            new_uvs[selected, 0] = (selected_positions[:, 2] - minimum[2]) * uv_scale + 0.001
            new_uvs[selected, 1] = (selected_positions[:, 1] - minimum[1]) * uv_scale + 0.001
        elif axis == 1:
            new_uvs[selected, 0] = (selected_positions[:, 2] - minimum[2]) * uv_scale + 0.001
            new_uvs[selected, 1] = (selected_positions[:, 0] - minimum[0]) * uv_scale + 0.001
        else:
            new_uvs[selected, 0] = (selected_positions[:, 0] - minimum[0]) * uv_scale + 0.001
            new_uvs[selected, 1] = (selected_positions[:, 1] - minimum[1]) * uv_scale + 0.001
    return Prepared(
        positions=new_positions.astype(np.float32),
        normals=new_normals.astype(np.float32),
        triangles=np.asarray(new_triangles, dtype=np.int32),
        material=record.material,
        source_material=record.source_material,
        translation=record.translation,
        linear=record.linear,
        uv=new_uvs.astype(np.float32),
        tangent=new_tangents.astype(np.float32),
        colors=record.colors,
    )


def split_tangent_seams(record: Prepared) -> Prepared:
    """UV/탄젠트 부호가 바뀌는 곳만 정점을 복제하고 매끈한 노멀은 유지한다."""
    if record.uv is None or record.tangent is None:
        return record
    positions = record.positions.astype(np.float64)
    normals = record.normals.astype(np.float64)
    uvs = record.uv.astype(np.float64)
    tangents = record.tangent.astype(np.float64)
    welded = {}
    new_positions = []
    new_normals = []
    new_uvs = []
    new_tangents = []
    new_triangles = []
    for triangle in record.triangles:
        # 한 삼각형 안에서 w가 섞이지 않게, 경계 삼각형은 자신의 부호로 세 정점을 복제한다.
        triangle_signs = np.rint(tangents[triangle, 3])
        chosen_sign = 1.0 if float(np.sum(triangle_signs >= 0.0)) >= len(triangle) / 2.0 else -1.0
        result = []
        for old_index in triangle:
            corner_tangent = tangents[old_index].copy()
            corner_tangent[3] = chosen_sign
            key = (
                tuple(np.round(positions[old_index], 6)),
                tuple(np.round(normals[old_index], 5)),
                tuple(np.round(uvs[old_index], 6)),
                tuple(np.round(corner_tangent, 6)),
            )
            if key not in welded:
                welded[key] = len(new_positions)
                new_positions.append(positions[old_index])
                new_normals.append(normals[old_index])
                new_uvs.append(uvs[old_index])
                new_tangents.append(tangents[old_index])
                new_tangents[-1] = corner_tangent
            result.append(welded[key])
        new_triangles.append(result)
    return Prepared(
        positions=np.asarray(new_positions, dtype=np.float32),
        normals=np.asarray(new_normals, dtype=np.float32),
        triangles=np.asarray(new_triangles, dtype=np.int32),
        material=record.material,
        source_material=record.source_material,
        translation=record.translation,
        linear=record.linear,
        uv=np.asarray(new_uvs, dtype=np.float32),
        tangent=np.asarray(new_tangents, dtype=np.float32),
        colors=record.colors,
    )


def normalize_and_emit(records: list[Prepared], builder: GlbBuilder, material_index: dict[str, int]) -> list[dict]:
    groups: dict[str, list[Prepared]] = {}
    for record in records:
        groups.setdefault(record.material, []).append(record)
    prims = []
    for material_name in sorted(groups):
        group = groups[material_name]
        for record in group:
            if material_name in UV_MATERIALS and record.uv is None:
                record.uv = uv_for_material(material_name, record.positions.astype(np.float64))
            if material_name in COLOR_MATERIALS and record.colors is None:
                record.colors = np.full((len(record.positions), 4), 255, dtype=np.uint8)
        has_uv = any(record.uv is not None for record in group)
        has_tangent = material_name in UV_MATERIALS or any(record.tangent is not None for record in group)
        has_color = any(record.colors is not None for record in group)
        positions = []
        normals = []
        uvs = []
        tangents = []
        colors = []
        indices = []
        offset = 0
        for record in group:
            count = len(record.positions)
            # 렌즈 몰딩에 남는 1 mm² 미만의 양면 잔여 삼각형은 시각적으로 불필요하고 면 검사를 방해한다.
            face_area = np.linalg.norm(
                np.cross(
                    record.positions[record.triangles[:, 1]] - record.positions[record.triangles[:, 0]],
                    record.positions[record.triangles[:, 2]] - record.positions[record.triangles[:, 0]],
                ),
                axis=1,
            )
            record.triangles = record.triangles[face_area >= 5.0e-5]
            positions.append(record.positions)
            normals.append(record.normals)
            if has_uv:
                if record.uv is None:
                    record.uv = np.zeros((count, 2), dtype=np.float32)
                uvs.append(record.uv)
            if has_tangent:
                if record.tangent is None:
                    if record.uv is None:
                        record.uv = np.zeros((count, 2), dtype=np.float32)
                    record.tangent = compute_tangents(
                        record.positions.astype(np.float64),
                        record.normals.astype(np.float64),
                        record.uv.astype(np.float64),
                        record.triangles,
                    )
                tangents.append(record.tangent)
            if has_color:
                if record.colors is None:
                    record.colors = np.full((count, 4), 255, dtype=np.uint8)
                colors.append(record.colors)
            indices.append(record.triangles.astype(np.int64) + offset)
            offset += count
        positions = np.vstack(positions).astype(np.float32)
        normals = np.vstack(normals).astype(np.float32)
        triangles = np.vstack(indices).astype(np.uint32)
        attrs = {
            "POSITION": builder.add_accessor(positions, "VEC3", target=34962, minmax=True),
            "NORMAL": builder.add_accessor(normals, "VEC3", target=34962),
        }
        if has_uv:
            attrs["TEXCOORD_0"] = builder.add_accessor(np.vstack(uvs).astype(np.float32), "VEC2", target=34962)
        if has_tangent:
            attrs["TANGENT"] = builder.add_accessor(np.vstack(tangents).astype(np.float32), "VEC4", target=34962)
        if has_color:
            attrs["COLOR_0"] = builder.add_accessor(np.vstack(colors).astype(np.uint8), "VEC4", normalized=True, target=34962)
        prims.append(
            {
                "attributes": attrs,
                "indices": builder.add_accessor(triangles.reshape(-1), "SCALAR", target=34963),
                "material": material_index[material_name],
                "mode": 4,
            }
        )
    return prims


def finish_asset(builder: GlbBuilder, title: str) -> None:
    builder.gltf["asset"] = {
        "version": "2.0",
        "generator": "bevy_garage tools/sedan/build_sedan.py",
        "copyright": COPYRIGHT,
        "extras": {"title": title, "source": str(SOURCE), "license": "CC BY 4.0"},
    }
    extensions = set(builder.gltf.get("extensionsUsed", []))
    for item in builder.gltf["materials"]:
        extensions.update(item.get("extensions", {}).keys())
    if extensions:
        builder.gltf["extensionsUsed"] = sorted(extensions)


def build_body(source: Glb) -> GlbBuilder:
    out = GlbBuilder()
    source_materials = copy_resources(source, out)
    materials = build_body_materials(out, source_materials)
    body_prims = source.gltf["meshes"][0]["primitives"]
    records: list[Prepared] = []
    caliper_records: dict[str, list[Prepared]] = {name: [] for name in CALIPER_CENTERS_TARGET}

    for prim in body_prims:
        old_name = source.gltf["materials"][prim["material"]].get("name", "")
        if old_name not in BODY_ALIAS:
            raise ValueError(f"원본에 새 재질이 추가되었습니다: {old_name}")
        positions = source.accessor(prim["attributes"]["POSITION"])
        triangles = source.accessor(prim["indices"]).reshape(-1, 3)
        centroids = positions[triangles].mean(axis=1)

        if old_name == "Caliper_Grey":
            rear = np.ones(len(triangles), dtype=bool)
            for label, center in CALIPER_CENTERS_TARGET.items():
                mask = (np.sign(centroids[:, 0]) == np.sign(center[0])) & (centroids[:, 2] > 1.45)
                if mask.any():
                    translation = np.array([-center[0], -0.345, -1.49])
                    caliper_records[label].append(
                        extract_record(
                            source,
                            prim,
                            "sedan_caliper",
                            old_name,
                            translation,
                            triangle_mask=mask,
                            bake_color=True,
                        )
                    )
                rear &= ~mask
            if rear.any():
                records.append(
                    extract_record(
                        source,
                        prim,
                        "sedan_caliper",
                        old_name,
                        [0.0, GROUND_SHIFT, 0.0],
                        triangle_mask=rear,
                        bake_color=True,
                    )
                )
            continue

        if old_name in ("Seat", "Seat_Insert", "Belt_Red"):
            driver = (centroids >= DRIVER_SEAT_MIN).all(axis=1) & (centroids <= DRIVER_SEAT_MAX).all(axis=1)
            records.append(extract_record(source, prim, BODY_ALIAS[old_name], old_name, [0.0, GROUND_SHIFT, 0.0], triangle_mask=~driver))
            records.append(extract_record(source, prim, BODY_ALIAS[old_name], old_name, [0.0, GROUND_SHIFT, 0.0] + SEAT_SHIFT, triangle_mask=driver))
            continue

        if old_name in ("Glass", "LED_Red", "Lamp_Amber"):
            labels, _ = split_labels(source, prim, lambda center: split_material(old_name, center))
            for label in np.unique(labels):
                mask = labels == label
                material = split_material(old_name, centroids[mask].mean(axis=0))
                records.append(extract_record(source, prim, material, old_name, [0.0, GROUND_SHIFT, 0.0], triangle_mask=mask, make_uv=True))
            continue

        if old_name == "Plate":
            front = centroids[:, 2] > 0.0
            records.append(
                extract_record(
                    source,
                    prim,
                    "sedan_plate",
                    old_name,
                    [0.0, GROUND_SHIFT, 0.002],
                    triangle_mask=front,
                    make_uv=True,
                )
            )
            records.append(
                extract_record(
                    source,
                    prim,
                    "sedan_plate",
                    old_name,
                    [0.0, GROUND_SHIFT, 0.0],
                    triangle_mask=~front,
                    make_uv=True,
                )
            )
            continue

        material = BODY_ALIAS[old_name]
        records.append(
            extract_record(
                source,
                prim,
                material,
                old_name,
                [0.0, GROUND_SHIFT, 0.0],
                make_uv=material in UV_MATERIALS,
                bake_color=material in COLOR_MATERIALS,
            )
        )

    records.append(cylinder_record("sedan_dark_trim", STEERING_CENTER_TARGET, 0.031, 0.195, 0.305))
    records = [patch_paint_record(record) if record.material == "sedan_paint" else record for record in records]
    records = [split_tangent_seams(record) if record.material in UV_MATERIALS else record for record in records]

    body_prims_out = normalize_and_emit(records, out, materials)
    body_mesh = out.add_mesh(body_prims_out, "sedan_body_mesh")
    body_node = out.add_node({"name": "sedan_body", "mesh": body_mesh})

    steering_mesh_index = source.gltf["nodes"][5]["mesh"]
    steering_records = []
    for prim in source.gltf["meshes"][steering_mesh_index]["primitives"]:
        old_name = source.gltf["materials"][prim["material"]].get("name", "")
        steering_records.append(
            extract_record(
                source,
                prim,
                BODY_ALIAS[old_name],
                old_name,
                np.zeros(3),
                make_uv=BODY_ALIAS[old_name] in UV_MATERIALS,
            )
        )
    steering_prims = normalize_and_emit(steering_records, out, materials)
    steering_mesh = out.add_mesh(steering_prims, "steering_wheel_mesh")
    steering_node = out.add_node({"name": "steering_wheel", "mesh": steering_mesh, "translation": STEERING_CENTER_TARGET.tolist()})

    caliper_nodes = []
    for label, center in CALIPER_CENTERS_TARGET.items():
        prims = normalize_and_emit(caliper_records[label], out, materials)
        mesh = out.add_mesh(prims, f"{label}_mesh")
        caliper_nodes.append(out.add_node({"name": label, "mesh": mesh, "translation": center.tolist()}))
    out.gltf["scenes"][0]["nodes"] = [body_node, steering_node, *caliper_nodes]
    finish_asset(out, "Bevy Garage Sedan")
    return out


def build_wheel(source: Glb) -> tuple[GlbBuilder, int]:
    out = GlbBuilder()
    source_materials = copy_resources(source, out)
    materials = build_wheel_materials(out, source_materials)
    mesh_index = source.gltf["nodes"][1]["mesh"]
    all_positions = np.vstack(
        [source.accessor(p["attributes"]["POSITION"]).astype(np.float64) for p in source.gltf["meshes"][mesh_index]["primitives"]]
    )
    axial_width = float(all_positions[:, 0].max() - all_positions[:, 0].min())
    radius = float(np.max(np.abs(all_positions[:, 1:])))
    radial_scale = 0.5 / radius
    axial_scale = 1.0 / axial_width
    linear = np.array(
        [
            [0.0, -radial_scale, 0.0],
            [axial_scale, 0.0, 0.0],
            [0.0, 0.0, radial_scale],
        ]
    )
    records = []
    for prim in source.gltf["meshes"][mesh_index]["primitives"]:
        old_name = source.gltf["materials"][prim["material"]].get("name", "")
        records.append(
            extract_record(
                source,
                prim,
                materials_old_to_new(old_name),
                old_name,
                np.zeros(3),
                linear,
                make_uv=True,
            )
        )
    records = [split_tangent_seams(record) if record.material in UV_MATERIALS else record for record in records]
    material_index = {new: materials[old] for old, new, _ in wheel_names()}
    prims = normalize_and_emit(records, out, material_index)
    mesh = out.add_mesh(prims, "sedan_wheel_mesh")
    node = out.add_node({"name": "sedan_wheel", "mesh": mesh})
    out.gltf["scenes"][0]["nodes"] = [node]
    finish_asset(out, "Bevy Garage Sedan Wheel")
    return out, len(prims)


def materials_old_to_new(old: str) -> str:
    return {item[0]: item[1] for item in wheel_names()}[old]


def write_glb(path: Path, builder: GlbBuilder, label: str) -> int:
    data = builder.build()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print(f"wrote {path}: {len(data)} bytes, {label}, {len(builder.gltf['meshes'])} meshes, {len(builder.gltf['materials'])} materials")
    return len(data)


def main() -> None:
    source = Glb(str(SOURCE))
    body = build_body(source)
    wheel, wheel_primitive_count = build_wheel(source)
    write_glb(BODY_OUT, body, f"body ({len(body.gltf['meshes'][0]['primitives'])} body primitives)")
    write_glb(WHEEL_OUT, wheel, f"wheel ({wheel_primitive_count} primitives)")


if __name__ == "__main__":
    main()
