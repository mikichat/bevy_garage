# SimReady USD를 게임용 GLB로 바꾸는 1단계(Blender): 형상과 재질 그룹을 뽑아 중간 파일에 쓴다
from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC_PATH = os.path.join(HERE, "props.json")
DEFAULT_PYTHON = r"C:/Users/cmy/bevy_garage/target/npc_3d/venv/Scripts/python.exe"
DEFAULT_WORK = r"C:/Users/cmy/bevy_garage/target/simready/work"

# 원본 USD 는 Z 가 위다. 게임은 Y 가 위라서 (x, y, z) -> (x, z, -y) 로 눕힌 뒤 세운다.
UPRIGHT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)


def log(message: str) -> None:
    print(f"[simready] {message}", flush=True)


def load_spec() -> dict:
    with open(SPEC_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def find_asset(spec: dict, usd_path: str) -> dict:
    folder = os.path.basename(os.path.dirname(os.path.dirname(usd_path)))
    for asset in spec["assets"]:
        if asset["source"] == folder:
            return asset
    raise SystemExit(f"props.json 에 {folder} 규약이 없다")


def chain(socket):
    """소켓 뒤를 따라가서 텍스처 이미지와 MAPPING 노드를 찾는다."""
    mapping = None
    node = socket
    for _ in range(10):
        links = getattr(node, "links", None)
        if not links:
            return None, mapping
        nxt = links[0].from_node
        if nxt.type == "TEX_IMAGE":
            vector = nxt.inputs["Vector"]
            if vector.links and vector.links[0].from_node.type == "MAPPING":
                mapping = vector.links[0].from_node
            return nxt.image, mapping
        if nxt.type == "MAPPING":
            if mapping is None:
                mapping = nxt
            node = nxt.inputs["Vector"]
        elif nxt.type in ("SEPARATE_COLOR", "SEPARATE_RGB"):
            node = nxt.inputs["Color"] if "Color" in nxt.inputs else nxt.inputs["Image"]
        elif nxt.type == "NORMAL_MAP":
            node = nxt.inputs["Color"]
        elif nxt.type == "TEX_COORD":
            node = nxt.inputs["UV"] if "UV" in nxt.inputs else nxt.inputs["Generated"]
        elif nxt.type == "UV_MAP":
            node = nxt.inputs["UV"]
        else:
            return None, mapping
    return None, mapping


def material_info(material) -> dict:
    """재질에서 기본색/ORM/노멀 텍스처와 MAPPING 배율, 상수색을 뽑는다."""
    info = {"name": material.name, "albedo": None, "orm": None, "normal": None,
            "base_color": [1.0, 1.0, 1.0, 1.0], "scale": (1.0, 1.0)}
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return info
    bsdf = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return info
    info["base_color"] = [float(v) for v in bsdf.inputs["Base Color"].default_value]
    albedo_img, albedo_map = chain(bsdf.inputs["Base Color"])
    rough_img, rough_map = chain(bsdf.inputs["Roughness"])
    metal_img, metal_map = chain(bsdf.inputs["Metallic"])
    normal_img, normal_map = chain(bsdf.inputs["Normal"])
    info["albedo"] = albedo_img
    info["orm"] = rough_img or metal_img
    info["normal"] = normal_img
    scales = []
    for mapping in (albedo_map, rough_map or metal_map, normal_map):
        if mapping is not None:
            value = mapping.inputs["Scale"].default_value
            scales.append((round(float(value[0]), 6), round(float(value[1]), 6)))
    if scales:
        first = scales[0]
        if any(other != first for other in scales):
            raise SystemExit(f"{material.name}: 텍스처마다 MAPPING 배율이 다르다 {scales}")
        info["scale"] = first
    return info


def image_path(image) -> str:
    return os.path.normpath(bpy.path.abspath(image.filepath))


def mesh_triangles(mesh):
    """다각형을 부채꼴 삼각형으로 나눠 정점 번호와 UV 루프 번호를 준다."""
    count = len(mesh.polygons)
    loop_start = np.empty(count, dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", loop_start)
    loop_total = np.empty(count, dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", loop_total)
    poly_verts = np.empty(int(loop_total.sum()), dtype=np.int32)
    mesh.polygons.foreach_get("vertices", poly_verts)
    poly_material = np.empty(count, dtype=np.int32)
    mesh.polygons.foreach_get("material_index", poly_material)
    poly_offset = np.concatenate([[0], np.cumsum(loop_total)[:-1]]).astype(np.int64)
    keep = np.nonzero(loop_total >= 3)[0]
    if len(keep) == 0:
        return (np.zeros((0, 3), dtype=np.int32), np.zeros((0, 3), dtype=np.int32),
                np.zeros(0, dtype=np.int32))
    counts = loop_total[keep].astype(np.int64) - 2
    repeat = np.repeat(np.arange(len(keep)), counts)
    offset = np.repeat(np.cumsum(counts) - counts, counts)
    corner = np.arange(counts.sum()) - offset
    base = poly_offset[keep][repeat]
    base_loop = loop_start[keep].astype(np.int64)[repeat]
    tris = np.stack([poly_verts[base], poly_verts[base + corner + 1],
                           poly_verts[base + corner + 2]], axis=1).astype(np.int32)
    loops = np.stack([base_loop, base_loop + corner + 1, base_loop + corner + 2], axis=1).astype(np.int32)
    return tris, loops, poly_material[keep][repeat].astype(np.int32)


def connected_parts(tri: np.ndarray, nverts: int) -> np.ndarray:
    """삼각형의 연결 성분 번호를 돌려준다. 정점을 공유하면 같은 조각으로 본다."""
    parent = list(range(nverts))

    def find(node: int) -> int:
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != root:
            parent[node], node = root, parent[node]
        return root

    left = tri.reshape(-1).tolist()
    right = tri[:, [1, 2, 0]].reshape(-1).tolist()
    for a, b in zip(left, right):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb
    labels = np.array([find(v) for v in range(nverts)], dtype=np.int64)
    return labels[tri[:, 0]]


def part_gauge(co: np.ndarray, tri: np.ndarray, part: np.ndarray):
    """연결 조각마다 삼각형 수와 굵기(가장 짧은 축 길이)를 잰다."""
    uniq = np.unique(part)
    counts = np.zeros(len(uniq), dtype=np.int64)
    gauge = np.zeros(len(uniq), dtype=np.float64)
    for index, label in enumerate(uniq):
        selected = np.nonzero(part == label)[0]
        counts[index] = len(selected)
        verts = np.unique(tri[selected].reshape(-1))
        points = co[verts]
        gauge[index] = float((points.max(axis=0) - points.min(axis=0)).min())
    return uniq, counts, gauge


def collect_geometry(dropped: set, part_rules=()):
    """의존 그래프의 모든 메시 인스턴스를 삼각형 묶음으로 모은다."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    chunks = []
    material_names: list[str] = []
    material_slot: dict[str, int] = {}
    vertex_offset = 0
    for instance in depsgraph.object_instances:
        obj = instance.object
        if obj.type != "MESH":
            continue
        mesh = obj.to_mesh()
        mesh.calc_loop_triangles()
        slots = [m.name if m else "" for m in obj.data.materials]
        lookup = np.empty(len(slots), dtype=np.int32)
        for index, name in enumerate(slots):
            if name not in material_slot:
                material_slot[name] = len(material_names)
                material_names.append(name)
            lookup[index] = material_slot[name]
        tri, tri_loop, tri_material = mesh_triangles(mesh)
        tri = tri + vertex_offset
        keep = np.array([slots[m] not in dropped for m in tri_material], dtype=bool)
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        # 재질마다 연결 조각을 나눠 굵고 촘촘한 직조망만 버린다.
        for rule in part_rules:
            if rule["material"] not in slots:
                continue
            target = slots.index(rule["material"])
            selected = np.nonzero(tri_material == target)[0]
            if len(selected) == 0:
                continue
            local_tri = tri[selected] - vertex_offset
            part = connected_parts(local_tri, len(mesh.vertices))
            uniq, counts, gauge = part_gauge(co.astype(np.float64), local_tri, part)
            thin = (counts >= rule["min_triangles"]) & (gauge >= rule["min_gauge"])
            dropped_parts = set(uniq[thin].tolist())
            if dropped_parts:
                flags = np.array([p in dropped_parts for p in part.tolist()], dtype=bool)
                keep[selected] = ~flags
                log(f"  {rule['material']}: 조각 {len(uniq)}개 중 {len(dropped_parts)}개 버림 "
                    f"(삼각형>={rule['min_triangles']}, 굵기>={rule['min_gauge']})")
        if not keep.any():
            vertex_offset += len(co)
            obj.to_mesh_clear()
            continue
        vertex_offset += len(co)
        nor = np.empty(len(mesh.corner_normals) * 3, dtype=np.float32)
        mesh.corner_normals.foreach_get("vector", nor)
        nor = nor.reshape(-1, 3)
        uv = np.empty(len(mesh.loops) * 2, dtype=np.float32)
        mesh.uv_layers[0].data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
        matrix = np.array(instance.matrix_world, dtype=np.float64)
        linear = matrix[:3, :3]
        co = co.astype(np.float64) @ linear.T + matrix[:3, 3]
        nor = nor.astype(np.float64) @ np.linalg.inv(linear).T
        nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1.0e-12)
        chunks.append({"co": co, "nor": nor, "uv": uv.astype(np.float64), "tri": tri,
                       "tri_loop": tri_loop, "tri_material": lookup[tri_material], "keep": keep,
                       "offset": vertex_offset})
        obj.to_mesh_clear()
    if not chunks:
        raise SystemExit("사용할 메시를 찾지 못했다")
    co = np.concatenate([c["co"] for c in chunks])
    nor = np.concatenate([c["nor"] for c in chunks])
    uv = np.concatenate([c["uv"] for c in chunks])
    tri = np.concatenate([c["tri"] for c in chunks])
    tri_loop = np.concatenate([c["tri_loop"] for c in chunks])
    tri_material = np.concatenate([c["tri_material"] for c in chunks])
    keep = np.concatenate([c["keep"] for c in chunks])
    tri, tri_loop, tri_material = tri[keep], tri_loop[keep], tri_material[keep]
    used = np.unique(tri.reshape(-1))
    remap = np.full(len(co), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    co = co[used]
    tri = remap[tri]
    corner = tri_loop
    return {"co": co, "nor": nor, "tri": tri, "tri_material": tri_material,
            "corner_uv": uv[corner.reshape(-1)].reshape(-1, 3, 2),
            "material_names": material_names}


def build_object(geometry: dict):
    """삼각형을 하나의 메시로 만들어 Blender 장면에 둔다."""
    mesh = bpy.data.meshes.new("prop")
    mesh.from_pydata(geometry["co"].tolist(), [], geometry["tri"].tolist())
    mesh.update()
    for name in geometry["material_names"]:
        material = bpy.data.materials.get(name)
        if material is None:
            material = bpy.data.materials.new(name)
        mesh.materials.append(material)
    mesh.polygons.foreach_set("material_index", geometry["tri_material"])
    layer = mesh.uv_layers.new(name="UVMap")
    layer.data.foreach_set("uv", geometry["corner_uv"].reshape(-1).astype(np.float32))
    mesh.update()
    obj = bpy.data.objects.new("prop", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def count_triangles(obj) -> int:
    obj.data.calc_loop_triangles()
    return len(obj.data.loop_triangles)


def apply_modifier(obj, kind: str, **settings) -> None:
    obj.modifiers.clear()
    modifier = obj.modifiers.new(kind.lower(), kind)
    for key, value in settings.items():
        setattr(modifier, key, value)
    if kind == "DECIMATE":
        log(f"  디케이메이트 배율 {settings.get('ratio'):.5f} 구분자 {sorted(modifier.delimit)}")
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=modifier.name)


def material_counts(obj) -> np.ndarray:
    """재질 슬롯별 삼각형 수를 센다."""
    mesh = obj.data
    mesh.calc_loop_triangles()
    _, _, tri_material = mesh_triangles(mesh)
    counts = np.zeros(len(mesh.materials), dtype=np.int64)
    for index in range(len(mesh.materials)):
        counts[index] = int((tri_material == index).sum())
    return counts


def decimate_to(obj, target: int) -> np.ndarray:
    """삼각형 수가 상한 이하가 될 때까지 비율을 찾고 재질별 삼각형 수를 돌려준다."""
    original = obj.data.copy()
    start = count_triangles(obj)
    if start <= target:
        return material_counts(obj)
    low, high = 0.0, 1.0
    best = None
    for _ in range(11):
        mid = (low + high) / 2.0
        obj.data = original.copy()
        apply_modifier(obj, "DECIMATE", decimate_type="COLLAPSE", ratio=mid,
                      delimit={"SEAM", "MATERIAL", "SHARP", "UV"})
        triangles = count_triangles(obj)
        if triangles <= target:
            best = (mid, triangles)
            low = mid
        else:
            high = mid
    if best is None:
        best = (0.0005, None)
    obj.data = original.copy()
    apply_modifier(obj, "DECIMATE", decimate_type="COLLAPSE", ratio=best[0],
                  delimit={"SEAM", "MATERIAL", "SHARP", "UV"})
    bpy.data.meshes.remove(original)
    final = count_triangles(obj)
    log(f"삼각형 {start} -> {final} (목표 {target} 이하, 비율 {best[0]:.4f})")
    return material_counts(obj)


def material_stats(geometry: dict):
    """재질별 삼각형 수와 표면적을 잰다."""
    co = geometry["co"]
    tri = geometry["tri"]
    names = geometry["material_names"]
    tri_material = geometry["tri_material"]
    p0, p1, p2 = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    counts = np.zeros(len(names), dtype=np.int64)
    areas = np.zeros(len(names), dtype=np.float64)
    for index in range(len(names)):
        selected = tri_material == index
        counts[index] = int(selected.sum())
        areas[index] = float(area[selected].sum())
    return counts, areas


def build_part(co, tri, corner_uv, material_name: str):
    """재질 하나만 담은 임시 오브젝트를 만든다."""
    used = np.unique(tri.reshape(-1))
    remap = np.full(len(co), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    mesh = bpy.data.meshes.new("part")
    mesh.from_pydata(co[used].tolist(), [], remap[tri].tolist())
    mesh.update()
    material = bpy.data.materials.get(material_name)
    if material is None:
        material = bpy.data.materials.new(material_name)
    mesh.materials.append(material)
    layer = mesh.uv_layers.new(name="UVMap")
    layer.data.foreach_set("uv", corner_uv.reshape(-1).astype(np.float32))
    mesh.update()
    obj = bpy.data.objects.new("part", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def adjust_budgets(counts, used, total: int, floor: int = 128) -> np.ndarray:
    """재질별 삼각형 예산을 정한다.
    전체 디케이메이트로 얻은 배분을 기준으로 하되, 조각마다 최소 floor 개는 남기고
    합이 상한을 넘으면 여유가 있는 조각부터 비율로 줄인다."""
    floor = np.minimum(counts, floor)
    budget = np.maximum(used, floor)
    if budget.sum() <= total:
        return budget
    extra = budget - floor
    target = total - int(floor.sum())
    if extra.sum() > 0 and target > 0:
        extra = np.floor(extra * (target / extra.sum())).astype(np.int64)
    else:
        extra = np.zeros_like(extra)
    return floor + extra


def join_parts(parts):
    """재질별로 나눈 오브젝트를 하나로 합친다."""
    bpy.ops.object.select_all(action="DESELECT")
    for obj in parts:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    return bpy.context.view_layer.objects.active


def decimate_by_material(geometry: dict, budgets):
    """재질별로 삼각형 예산을 나눠 디케이메이트하고 하나로 합친다.
    작은 조각(반사띠, 뚜껑, 바퀴)이 통째로 뭉개지는 것을 막는다."""
    co = geometry["co"]
    tri = geometry["tri"]
    corner_uv = geometry["corner_uv"]
    tri_material = geometry["tri_material"]
    names = geometry["material_names"]
    parts = []
    for index, budget in enumerate(budgets):
        selected = np.nonzero(tri_material == index)[0]
        if len(selected) == 0:
            continue
        obj = build_part(co, tri[selected], corner_uv[selected], names[index])
        decimate_to(obj, int(budget))
        smooth_by_angle(obj)
        parts.append(obj)
    return join_parts(parts)


def correct_size(obj, size) -> None:
    """디케이메이트가 윤곽을 줄였으므로 규약 크기로 다시 맞춘다."""
    mesh = obj.data
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    low = co.min(axis=0)
    high = co.max(axis=0)
    scale = np.asarray(size, dtype=np.float64) / np.maximum(high - low, 1.0e-12)
    matrix = np.eye(4)
    matrix[0, 0], matrix[1, 1], matrix[2, 2] = scale
    mesh.transform(matrix)
    low = (co * scale).min(axis=0)
    high = (co * scale).max(axis=0)
    shift = np.array([(low[0] + high[0]) / 2.0, low[1], (low[2] + high[2]) / 2.0])
    # Blender 의 Mesh.transform 은 행벡터 방식이라 평행을 마지막 행에 둔다.
    matrix = np.eye(4)
    matrix[3, :3] = shift
    mesh.transform(matrix)


def smooth_by_angle(obj, degrees: float = 35.0) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(degrees))
    for modifier in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=modifier.name)


def extract_faces(obj):
    """디케이메이트 뒤의 메시를 삼각형 단위로 뽑는다."""
    mesh = obj.data
    mesh.calc_loop_triangles()
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    nor = np.empty(len(mesh.corner_normals) * 3, dtype=np.float32)
    mesh.corner_normals.foreach_get("vector", nor)
    nor = nor.reshape(-1, 3)
    uv = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    mesh.uv_layers[0].data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    tri, tri_loop, tri_material = mesh_triangles(mesh)
    corner = tri_loop
    return {"co": co.astype(np.float64), "nor": nor.astype(np.float64),
            "uv": uv[corner.reshape(-1)].reshape(-1, 3, 2).astype(np.float64),
            "tri": tri, "tri_loop": corner, "tri_material": tri_material}


def split_vertices(faces: dict, face_group: np.ndarray):
    """하드 엣지에서 정점을 쪼개고 glTF 용 배열로 정리한다."""
    corner_index = faces["tri"].reshape(-1)
    corner_pos = faces["co"][corner_index]
    corner_nor = faces["nor"][faces["tri_loop"]].reshape(-1, 3)
    corner_uv = faces["uv"].reshape(-1, 3, 2).reshape(-1, 2).copy()
    corner_uv[:, 1] = 1.0 - corner_uv[:, 1]
    corner_group = np.repeat(face_group, 3)
    key = np.concatenate([corner_pos, corner_nor, corner_uv,
                          corner_group[:, None].astype(np.float64)], axis=1).astype(np.float32)
    _, inverse = np.unique(key, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    count = int(inverse.max()) + 1
    positions = np.zeros((count, 3), dtype=np.float32)
    normals = np.zeros((count, 3), dtype=np.float32)
    uvs = np.zeros((count, 2), dtype=np.float32)
    groups = np.zeros(count, dtype=np.int32)
    positions[inverse] = corner_pos
    normals[inverse] = corner_nor
    uvs[inverse] = corner_uv
    groups[inverse] = corner_group
    indices = inverse.reshape(-1, 3).astype(np.uint32)
    return positions, normals, uvs, indices, groups


def compute_tangents(positions, normals, uvs, indices):
    """정점 접선을 삼각형에서 모아 정규화와 handedness 를 계산한다."""
    p0, p1, p2 = positions[indices[:, 0]], positions[indices[:, 1]], positions[indices[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    u0, u1, u2 = uvs[indices[:, 0]], uvs[indices[:, 1]], uvs[indices[:, 2]]
    du1, du2 = u1 - u0, u2 - u0
    det = du1[:, 0] * du2[:, 1] - du2[:, 0] * du1[:, 1]
    safe = np.where(np.abs(det) < 1.0e-14, 1.0, det)
    reciprocal = np.where(np.abs(det) < 1.0e-14, 0.0, 1.0 / safe)
    tangent = (e1 * du2[:, 1:2] - e2 * du1[:, 1:2]) * reciprocal[:, None]
    bitangent = (e2 * du1[:, 0:1] - e1 * du2[:, 0:1]) * reciprocal[:, None]
    acc_t = np.zeros_like(positions, dtype=np.float64)
    acc_b = np.zeros_like(positions, dtype=np.float64)
    for column in range(3):
        np.add.at(acc_t, indices[:, column], tangent)
        np.add.at(acc_b, indices[:, column], bitangent)
    acc_t -= normals * np.sum(normals * acc_t, axis=1, keepdims=True)
    length = np.linalg.norm(acc_t, axis=1, keepdims=True)
    fallback = np.zeros_like(acc_t)
    fallback[:, 0] = 1.0
    tangent = np.where(length > 1.0e-12, acc_t / np.maximum(length, 1.0e-12), fallback)
    handedness = np.sign(np.sum(np.cross(normals, tangent) * acc_b, axis=1))
    handedness = np.where(handedness == 0.0, 1.0, handedness)
    return np.concatenate([tangent, handedness[:, None]], axis=1).astype(np.float32)


def fit_to_spec(positions, normals, size):
    """규약 크기와 원점에 맞춘다: 축마다 size, 바닥 y=0, X·Z 중앙 0."""
    rotated = positions @ UPRIGHT.T
    low = rotated.min(axis=0)
    high = rotated.max(axis=0)
    scale = np.asarray(size, dtype=np.float64) / np.maximum(high - low, 1.0e-12)
    scaled = rotated * scale
    low = scaled.min(axis=0)
    high = scaled.max(axis=0)
    out = scaled.copy()
    out[:, 0] -= (low[0] + high[0]) / 2.0
    out[:, 2] -= (low[2] + high[2]) / 2.0
    out[:, 1] -= low[1]
    linear = np.diag(scale)
    inverse = np.linalg.inv(linear).T
    new_normals = (normals @ UPRIGHT.T) @ inverse.T
    new_normals /= np.maximum(np.linalg.norm(new_normals, axis=1, keepdims=True), 1.0e-12)
    return out, new_normals, scale, (high - low) * scale


def build_groups(material_infos, dropped):
    """같은 텍스처를 쓰는 재질을 한 그룹으로 묶는다."""
    groups: dict = {}
    for info in material_infos:
        if info["name"] in dropped:
            continue
        key = (info["albedo"].name if info["albedo"] else "",
               info["orm"].name if info["orm"] else "",
               info["normal"].name if info["normal"] else "", info["scale"])
        group = groups.setdefault(key, {
            "albedo": info["albedo"], "orm": info["orm"], "normal": info["normal"],
            "scale": info["scale"], "base_color": info["base_color"], "materials": [],
        })
        group["materials"].append(info["name"])
    ordered = []
    for key, group in groups.items():
        group["id"] = len(ordered)
        group["albedo_name"] = key[0]
        ordered.append(group)
    return ordered


def slot_plan(asset, groups):
    """규약의 슬롯 목록을 그룹에 배정한다."""
    by_albedo = {group["albedo_name"]: group for group in groups}
    by_material = {}
    for group in groups:
        for name in group["materials"]:
            by_material[name] = group
    slots = []
    taken = set()
    for spec in asset["slots"]:
        if spec["kind"] == "constant":
            group = by_material.get(spec["material"])
            if group is None:
                raise SystemExit(f"상수색 슬롯에 해당 재질이 없다 {spec['material']}")
            members = [group]
        elif spec["group"] == "*":
            members = [g for g in groups if g["id"] not in taken]
        else:
            group = by_albedo.get(spec["group"])
            if group is None:
                raise SystemExit(f"슬롯에 해당 그룹이 없다 {spec['group']}")
            members = [group]
        for group in members:
            taken.add(group["id"])
        slots.append({"kind": spec["kind"], "size": spec["size"], "groups": members})
    left = [g["id"] for g in groups if g["id"] not in taken]
    if left:
        raise SystemExit(f"슬롯에 배정되지 않은 그룹이 있다 {left}")
    return slots


def atlas_cells(count: int, size: int):
    """아틀라스 격자: 가로 세로 칸 수와 각 칸의 픽셀 크기."""
    columns = int(math.ceil(math.sqrt(count)))
    rows = int(math.ceil(count / columns))
    cell_w = size // columns
    cell_h = size // rows
    cells = []
    for index in range(count):
        column = index % columns
        row = index // columns
        cells.append((column * cell_w, row * cell_h, cell_w, cell_h))
    return cells


def fit_rect(source_aspect: float, cell_w: int, cell_h: int):
    """셀 안에서 종횡비를 지키는 영역을 잡는다."""
    if source_aspect >= cell_w / cell_h:
        width = cell_w
        height = max(1, int(round(cell_w / source_aspect)))
    else:
        height = cell_h
        width = max(1, int(round(cell_h * source_aspect)))
    return (cell_w - width) / 2.0, (cell_h - height) / 2.0, width, height


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) < 2:
        raise SystemExit("사용법: blender -b -P convert_props.py -- <입력.usd> <출력.glb> [python] [작업폴더]")
    usd_path = os.path.abspath(argv[0])
    output_path = os.path.abspath(argv[1])
    python_exe = argv[2] if len(argv) > 2 else DEFAULT_PYTHON
    work_dir = argv[3] if len(argv) > 3 else DEFAULT_WORK
    asset = find_asset(load_spec(), usd_path)
    log(f"{asset['name']}: {usd_path}")
    os.makedirs(work_dir, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(filepath=usd_path, import_guide=False, import_proxy=False,
                          import_render=True)
    dropped = set(asset.get("drop_materials", []))
    infos = [material_info(m) for m in bpy.data.materials]
    groups = build_groups(infos, dropped)
    slots = slot_plan(asset, groups)
    for group in groups:
        log(f"그룹 {group['id']}: 재질={group['materials']} "
            f"기본색={group['albedo_name'] or '상수색'} 배율={group['scale']}")
    if dropped:
        log(f"버리는 재질: {sorted(dropped)}")

    geometry = collect_geometry(dropped, asset.get("drop_parts", []))
    positions, normals, scale, measured = fit_to_spec(geometry["co"], geometry["nor"], asset["size"])
    geometry["co"] = positions
    geometry["nor"] = normals
    log(f"규약 크기 {asset['size']} 원본 축별 {np.round(measured, 4).tolist()} "
        f"배율 {np.round(scale, 5).tolist()}")

    counts, areas = material_stats(geometry)
    log(f"재질별 삼각형 {counts.tolist()} 면적 {np.round(areas, 5).tolist()}")
    obj = build_object(geometry)
    log(f"메시 만들었다 정점 {len(obj.data.vertices)} 면 {len(obj.data.polygons)}")
    used = decimate_to(obj, asset["max_triangles"])
    budgets = adjust_budgets(counts, used, asset["max_triangles"])
    log(f"재질별 예산 {budgets.tolist()}")
    bpy.data.objects.remove(obj, do_unlink=True)
    obj = decimate_by_material(geometry, budgets)
    log(f"재질별 디케이메이트 뒤 정점 {len(obj.data.vertices)} 면 {len(obj.data.polygons)}")
    correct_size(obj, asset["size"])
    log("디케이메이트 끝")
    faces = extract_faces(obj)
    log("면 뽑았다")

    group_of_material = {}
    for group in groups:
        for name in group["materials"]:
            group_of_material[name] = group["id"]
    slot_names = [material.name for material in obj.data.materials]
    face_group = np.array([group_of_material[slot_names[m]] for m in faces["tri_material"]], dtype=np.int32)

    positions, normals, uvs, indices, vertex_group = split_vertices(faces, face_group)
    log(f"최종 정점 {len(positions)} 삼각형 {len(indices)}")

    manifest_slots = []
    face_slot = np.zeros(len(indices), dtype=np.int32)
    for slot_index, slot in enumerate(slots):
        members = slot["groups"]
        if slot["kind"] == "atlas":
            cells = atlas_cells(len(members), slot["size"])
            for cell_index, group in enumerate(members):
                selected = vertex_group == group["id"]
                face_slot[face_group == group["id"]] = slot_index
                if not selected.any():
                    continue
                uv_used = uvs[selected]
                u0, u1 = float(uv_used[:, 0].min()), float(uv_used[:, 0].max())
                v0, v1 = float(uv_used[:, 1].min()), float(uv_used[:, 1].max())
                cx, cy, cw, ch = cells[cell_index]
                aspect = ((u1 - u0) * group["scale"][0]) / max((v1 - v0) * group["scale"][1], 1.0e-9)
                fx, fy, fw, fh = fit_rect(aspect, cw, ch)
                slot_u = (cx + fx) / slot["size"]
                slot_v = (cy + fy) / slot["size"]
                span_u = fw / slot["size"]
                span_v = fh / slot["size"]
                uvs[selected, 0] = slot_u + (uv_used[:, 0] - u0) / max(u1 - u0, 1.0e-9) * span_u
                uvs[selected, 1] = slot_v + (uv_used[:, 1] - v0) / max(v1 - v0, 1.0e-9) * span_v
                group["cell"] = {
                    "x": cx + fx, "y": cy + fy, "w": fw, "h": fh,
                    "src_u0": u0 * group["scale"][0], "src_u1": u1 * group["scale"][0],
                    "src_v0": v0 * group["scale"][1], "src_v1": v1 * group["scale"][1],
                }
                log(f"아틀라스 칸 {cell_index}: {group['materials']} "
                    f"uv[{u0:.3f},{u1:.3f}]x[{v0:.3f},{v1:.3f}] -> {fw}x{fh}")
        else:
            group = members[0]
            selected = vertex_group == group["id"]
            face_slot[face_group == group["id"]] = slot_index
            uvs[selected] *= np.array([group["scale"][0], group["scale"][1]], dtype=np.float64)
            log(f"슬롯 {slot_index} {slot['kind']}: {group['materials']} 배율 {group['scale']}")
        manifest_slots.append({
            "kind": slot["kind"], "size": slot["size"],
            "groups": [{"id": g["id"], "albedo": g["albedo_name"],
                        "albedo_path": image_path(g["albedo"]) if g["albedo"] else "",
                        "orm_path": image_path(g["orm"]) if g["orm"] else "",
                        "normal_path": image_path(g["normal"]) if g["normal"] else "",
                        "base_color": g["base_color"], "scale": list(g["scale"]),
                        "cell": g.get("cell")} for g in members],
        })

    tangents = compute_tangents(positions, normals, uvs, indices)
    np.savez_compressed(
        os.path.join(work_dir, asset["name"] + ".npz"),
        positions=positions, normals=normals, uvs=uvs,
        tangents=tangents, indices=indices, face_slot=face_slot,
    )
    manifest = {"name": asset["name"], "output": output_path, "size": asset["size"],
                "max_triangles": asset["max_triangles"], "slots": manifest_slots,
                "triangles": int(len(indices)), "vertices": int(len(positions))}
    manifest_path = os.path.join(work_dir, asset["name"] + ".json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=1)

    command = [python_exe, os.path.join(HERE, "build_glb.py"),
               os.path.join(work_dir, asset["name"] + ".npz"), manifest_path, output_path]
    log("2단계 실행: " + " ".join(command))
    result = subprocess.run(command)
    if result.returncode != 0:
        raise SystemExit(f"2단계 실패 {result.returncode}")
    log(f"완료 {output_path} ({os.path.getsize(output_path)} 바이트)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
