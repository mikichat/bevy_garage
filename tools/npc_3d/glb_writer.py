"""작은 glTF 2.0 바이너리(.glb) 작성기.

 numpy 배열 -> accessor/bufferView를 직접 만들고, 이미지(JPEG/PNG)를 버퍼에 넣는다.
 사람(스킨드 메시)과 차(재질 2개, 바퀴 노드 분리) 모두 이 작성기를 쓴다.
"""
import json
import struct

import numpy as np

COMPONENT_TYPE = {
    np.dtype("float32"): 5126,
    np.dtype("uint32"): 5125,
    np.dtype("uint16"): 5123,
    np.dtype("uint8"): 5121,
    np.dtype("int16"): 5122,
}
TYPE_COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def normalize_colors(arr):
    """0..1 float RGB/RGBA -> uint8"""
    return (np.clip(arr, 0, 1) * 255.0 + 0.5).astype(np.uint8)


class GlbBuilder:
    def __init__(self):
        self.gltf = {
            "asset": {"version": "2.0", "generator": "bevy_garage tools/npc_3d/glb_writer.py"},
            "scene": 0,
            "scenes": [{"nodes": []}],
            "nodes": [],
            "meshes": [],
            "materials": [],
            "textures": [],
            "images": [],
            "samplers": [],
            "accessors": [],
            "bufferViews": [],
            "buffers": [],
        }
        self._bin = bytearray()

    # --- binary ---
    def _add_view(self, data: bytes, target=None):
        while len(self._bin) % 4:
            self._bin.append(0)
        off = len(self._bin)
        self._bin.extend(data)
        view = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        self.gltf["bufferViews"].append(view)
        return len(self.gltf["bufferViews"]) - 1

    def add_accessor(self, array, type_name, normalized=False, target=None, minmax=False):
        arr = np.ascontiguousarray(array)
        if arr.dtype == np.float64:
            arr = arr.astype(np.float32)
        comp = COMPONENT_TYPE[arr.dtype]
        ncomp = TYPE_COUNT[type_name]
        if arr.ndim == 1:
            arr = arr.reshape(-1, ncomp) if ncomp == 1 else arr.reshape(-1)
        if arr.ndim == 2 and arr.shape[1] != ncomp:
            raise ValueError(f"shape {arr.shape} != {type_name}")
        view = self._add_view(arr.tobytes(), target=target)
        acc = {
            "bufferView": view,
            "componentType": comp,
            "count": int(arr.reshape(-1, ncomp).shape[0]) if ncomp > 1 else int(arr.size),
            "type": type_name,
        }
        if normalized:
            acc["normalized"] = True
        if minmax:
            flat = arr.reshape(-1, ncomp, order="C") if arr.ndim == 2 else arr.reshape(-1, 1)
            acc["min"] = [float(x) for x in flat.min(axis=0)]
            acc["max"] = [float(x) for x in flat.max(axis=0)]
        self.gltf["accessors"].append(acc)
        return len(self.gltf["accessors"]) - 1

    def add_image(self, image_bytes: bytes, mime_type: str, name: str = "texture"):
        view = self._add_view(image_bytes)
        self.gltf["images"].append({"bufferView": view, "mimeType": mime_type, "name": name})
        return len(self.gltf["images"]) - 1

    def add_sampler(self, wrap_s=10497, wrap_t=10497, min_filter=9987, mag_filter=9729):
        self.gltf["samplers"].append({
            "magFilter": mag_filter, "minFilter": min_filter,
            "wrapS": wrap_s, "wrapT": wrap_t,
        })
        return len(self.gltf["samplers"]) - 1

    def add_texture(self, image_index, sampler_index=None):
        t = {"source": image_index}
        if sampler_index is not None:
            t["sampler"] = sampler_index
        self.gltf["textures"].append(t)
        return len(self.gltf["textures"]) - 1

    def add_material(self, mat: dict):
        self.gltf["materials"].append(mat)
        return len(self.gltf["materials"]) - 1

    def add_mesh(self, primitives: list, name: str):
        self.gltf["meshes"].append({"name": name, "primitives": primitives})
        return len(self.gltf["meshes"]) - 1

    def add_node(self, node: dict):
        self.gltf["nodes"].append(node)
        return len(self.gltf["nodes"]) - 1

    def build(self) -> bytes:
        while len(self._bin) % 4:
            self._bin.append(0)
        self.gltf["buffers"] = [{"byteLength": len(self._bin)}]
        json_bytes = json.dumps(self.gltf, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        while len(json_bytes) % 4:
            json_bytes += b" "
        bin_bytes = bytes(self._bin)
        total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
        out = bytearray()
        out += struct.pack("<4sII", b"glTF", 2, total)
        out += struct.pack("<I4s", len(json_bytes), b"JSON")
        out += json_bytes
        out += struct.pack("<I4s", len(bin_bytes), b"BIN\x00")
        out += bin_bytes
        return bytes(out)


def make_primitive(glb: GlbBuilder, positions, normals, uvs, indices, material,
                   joints=None, weights=None, colors=None):
    """정점/UV/인덱스(필요 시 스킨·정점색) accessor를 만들고 primitive dict 반환."""
    positions = np.asarray(positions, dtype=np.float32)
    normals = np.asarray(normals, dtype=np.float32)
    uvs = np.asarray(uvs, dtype=np.float32)
    indices = np.asarray(indices).reshape(-1)
    idx_dtype = np.uint16 if len(positions) < 65535 else np.uint32
    attrs = {
        "POSITION": glb.add_accessor(positions, "VEC3", target=34962, minmax=True),
        "NORMAL": glb.add_accessor(normals, "VEC3", target=34962),
        "TEXCOORD_0": glb.add_accessor(uvs, "VEC2", target=34962),
    }
    if joints is not None and weights is not None:
        attrs["JOINTS_0"] = glb.add_accessor(np.asarray(joints, dtype=np.uint16), "VEC4", target=34962)
        attrs["WEIGHTS_0"] = glb.add_accessor(np.asarray(weights, dtype=np.float32), "VEC4", target=34962)
    if colors is not None:
        attrs["COLOR_0"] = glb.add_accessor(np.asarray(colors, dtype=np.uint8), "VEC4", normalized=True, target=34962)
    idx_acc = glb.add_accessor(indices.astype(idx_dtype), "SCALAR", target=34963)
    prim = {"attributes": attrs, "indices": idx_acc, "material": int(material), "mode": 4}
    return prim
