"""GLB 다시 읽기/검사용 최소 리더 (외부 glTF 라이브러리 없이 표준 라이브러리+numpy/PIL만 사용)."""
import json
import struct

import numpy as np

COMP = {
    5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32,
}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class Glb:
    def __init__(self, path):
        self.path = path
        raw = open(path, "rb").read()
        magic, version, total = struct.unpack_from("<4sII", raw, 0)
        if magic != b"glTF" or version != 2:
            raise ValueError("not glb v2")
        if total != len(raw):
            raise ValueError(f"header length {total} != file {len(raw)}")
        off = 12
        self.gltf = None
        self.bin = b""
        while off + 8 <= len(raw):
            clen, ctype = struct.unpack_from("<I4s", raw, off)
            off += 8
            chunk = raw[off:off + clen]
            off += clen
            if ctype == b"JSON":
                self.gltf = json.loads(chunk.decode("utf-8"))
            elif ctype == b"BIN\x00":
                self.bin = chunk
        if self.gltf is None:
            raise ValueError("no JSON chunk")

    def accessor(self, idx):
        acc = self.gltf["accessors"][idx]
        bv = self.gltf["bufferViews"][acc["bufferView"]]
        dtype = np.dtype(COMP[acc["componentType"]])
        n = NCOMP[acc["type"]]
        count = acc["count"]
        start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = bv.get("byteStride")
        if stride and stride != dtype.itemsize * n:
            out = np.zeros((count, n), dtype=dtype)
            for i in range(count):
                out[i] = np.frombuffer(self.bin, dtype=dtype, count=n, offset=start + i * stride)
        else:
            out = np.frombuffer(self.bin, dtype=dtype, count=count * n, offset=start).reshape(count, n)
        return out

    def image_bytes(self, idx):
        img = self.gltf["images"][idx]
        bv = self.gltf["bufferViews"][img["bufferView"]]
        off = bv.get("byteOffset", 0)
        return self.bin[off:off + bv["byteLength"]], img.get("mimeType", "image/png")


def node_local_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    T = np.eye(4)
    if "translation" in node:
        T[:3, 3] = node["translation"]
    R = np.eye(4)
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        R[:3, :3] = quat_to_mat(x, y, z, w)
    elif "scale" in node:
        pass
    M = T @ R
    if "scale" in node:
        M = M @ np.diag(list(node["scale"]) + [1.0])
    return M


def node_local_matrix_pose(node, pose_rot=None):
    """pose_rot: {node_index: (axis 'x'|'y'|'z', angle_rad)} rest 회전에 추가로 로컬 회전."""
    M = node_local_matrix(node)
    if pose_rot and pose_rot[0] is not None:
        axis, ang = pose_rot
        R = np.eye(4)
        R[:3, :3] = axis_angle_mat(axis, ang)
        M = M @ R
    return M


def quat_to_mat(x, y, z, w):
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array([
        [1 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1 - (xx + yy)],
    ])


def axis_angle_mat(axis, angle):
    c, s = np.cos(angle), np.sin(angle)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    raise ValueError(axis)


def global_matrices(gltf, pose=None):
    nodes = gltf["nodes"]
    parents = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parents[c] = i
    pose = pose or {}
    cache = {}

    def rec(i):
        if i in cache:
            return cache[i]
        loc = node_local_matrix_pose(nodes[i], pose.get(i))
        if i in parents:
            m = rec(parents[i]) @ loc
        else:
            m = loc
        cache[i] = m
        return m
    return {i: rec(i) for i in range(len(nodes))}, parents


def node_name_to_index(gltf):
    return {n.get("name", f"node_{i}"): i for i, n in enumerate(gltf["nodes"])}
