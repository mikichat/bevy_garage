# SimReady 원본 USD 와 결과 GLB 를 같은 각도로 렌더해 비교 그림을 만든다 (Blender)
from __future__ import annotations

import json
import math
import os
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import convert_props as cp  # noqa: E402

TILE = 480
SAMPLES = 24


def aim(obj, target) -> None:
    """월드 Y 가 위인 장면에서 물체를 향하게 회전 행렬을 만든다."""
    from mathutils import Matrix, Vector
    location = Vector(obj.location)
    forward = (Vector(target) - location).normalized()
    right = forward.cross(Vector((0.0, 1.0, 0.0)))
    if right.length < 1.0e-6:
        right = Vector((1.0, 0.0, 0.0))
    right.normalize()
    up = right.cross(forward).normalized()
    obj.matrix_world = Matrix.Translation(location) @ Matrix((right, up, -forward)).transposed().to_4x4()


def setup_world() -> None:
    scene = bpy.context.scene
    world = bpy.data.worlds.new("preview")
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (0.045, 0.047, 0.052, 1.0)
    background.inputs["Strength"].default_value = 1.0
    scene.world = world


def setup_lights(size) -> None:
    scene = bpy.context.scene
    span = max(size)
    key_data = bpy.data.lights.new("key", type="SUN")
    key_data.energy = 3.2
    key_data.angle = math.radians(12.0)
    key = bpy.data.objects.new("key", key_data)
    scene.collection.objects.link(key)
    key.rotation_euler = (math.radians(52.0), 0.0, math.radians(38.0))
    fill_data = bpy.data.lights.new("fill", type="AREA")
    fill_data.energy = 60.0 * span * span
    fill_data.size = span * 1.6
    fill = bpy.data.objects.new("fill", fill_data)
    scene.collection.objects.link(fill)
    fill.location = (-span * 1.3, span * 0.9, span * 1.1)
    aim(fill, (0.0, size[1] * 0.5, 0.0))
    rim_data = bpy.data.lights.new("rim", type="AREA")
    rim_data.energy = 40.0 * span * span
    rim_data.size = span * 1.2
    rim = bpy.data.objects.new("rim", rim_data)
    scene.collection.objects.link(rim)
    rim.location = (span * 1.2, span * 1.0, -span * 1.4)
    aim(rim, (0.0, size[1] * 0.5, 0.0))


def setup_camera(size) -> None:
    scene = bpy.context.scene
    span = max(size)
    distance = span * 2.35
    azimuth = math.radians(34.0)
    elevation = math.radians(22.0)
    target = (0.0, size[1] * 0.46, 0.0)
    camera_data = bpy.data.cameras.new("camera")
    camera_data.lens = 62.0
    camera = bpy.data.objects.new("camera", camera_data)
    scene.collection.objects.link(camera)
    camera.location = (
        target[0] + distance * math.cos(elevation) * math.sin(azimuth),
        target[1] + distance * math.sin(elevation),
        target[2] + distance * math.cos(elevation) * math.cos(azimuth),
    )
    aim(camera, target)
    scene.camera = camera


def setup_render(path: str) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = SAMPLES
    scene.cycles.use_denoising = False
    scene.render.resolution_x = TILE
    scene.render.resolution_y = TILE
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = path
    scene.render.film_transparent = False


def build_source(usd_path: str, size):
    """원본 USD 를 한 메시로 합쳐 같은 크기와 원점에 맞춘다."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(filepath=usd_path, import_guide=False, import_proxy=False,
                          import_render=True)
    dropped = set()
    geometry = cp.collect_geometry(dropped)
    positions, normals, _, _ = cp.fit_to_spec(geometry["co"], geometry["nor"], size)
    geometry["co"] = positions
    geometry["nor"] = normals
    obj = cp.build_object(geometry)
    # USD 재질의 UV Map 노드가 가리키는 층 이름에 맞춰 맞춘다.
    layer_name = obj.data.uv_layers[0].name
    for material in bpy.data.materials:
        if not material.use_nodes:
            continue
        for node in material.node_tree.nodes:
            if node.type == "UVMAP" and node.uv_map not in obj.data.uv_layers:
                node.uv_map = layer_name
    # 원본 USD 장면(컬렉션 인스턴스 등)을 지워 built mesh 하나만 남긴다.
    for other in list(bpy.context.scene.objects):
        if other is not obj:
            bpy.data.objects.remove(other, do_unlink=True)
    cp.correct_size(obj, size)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(35.0))
    for modifier in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=modifier.name)
    return obj


def build_result(glb_path: str, size):
    """결과 GLB 를 불러와 같은 크기와 원점에 맞춘다."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb_path)
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise SystemExit(f"결과 GLB 에 메시가 없다 {glb_path}")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = "result"
    # Blender 는 Z 위다. glTF 는 Y 위라서 읽으면 눕혀 들어오니 다시 세운다.
    upright = np.eye(4)
    upright[:3, :3] = cp.UPRIGHT
    # Mesh.transform 은 행벡터 방식이므로 전치를 넣는다.
    obj.data.transform(upright.T)
    cp.correct_size(obj, size)
    return obj


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) < 2:
        raise SystemExit("사용법: blender -b -P render_props.py -- <props.json> <출력폴더> [소품이름...]")
    spec_path, out_dir = argv[0], argv[1]
    only = argv[2:]
    with open(spec_path, encoding="utf-8") as handle:
        assets = json.load(handle)["assets"]
    os.makedirs(out_dir, exist_ok=True)
    root = os.path.abspath(os.path.join(HERE, "..", ".."))
    for asset in assets:
        if only and asset["name"] not in only:
            continue
        size = asset["size"]
        usd = os.path.join(r"C:/Users/cmy/bevy_garage/assets/simready", asset["source"],
                           "simready_usd", asset["usd"])
        glb = os.path.join(root, asset["output"])
        build_source(usd, size)
        setup_world()
        setup_lights(size)
        setup_camera(size)
        setup_render(os.path.join(out_dir, f"{asset['name']}_original.png"))
        bpy.ops.render.render(write_still=True)
        build_result(glb, size)
        setup_world()
        setup_lights(size)
        setup_camera(size)
        setup_render(os.path.join(out_dir, f"{asset['name']}_result.png"))
        bpy.ops.render.render(write_still=True)
        print(f"[simready] 렌더 완료 {asset['name']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
