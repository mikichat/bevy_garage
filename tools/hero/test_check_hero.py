# check_hero.py를 작은 GLB로 시험한다. 정상 모델은 통과하고, 일부러 망가뜨린 모델은 잡아내야 한다.
"""실행: python -m unittest tools/hero/test_check_hero.py (venv의 python으로 돌린다)."""

import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_hero as ch  # noqa: E402

NPC = HERE.parents[1] / "assets" / "npc" / "person_0.glb"
MATS = ch.MATERIALS

# 기본 자세의 관절 위치 (m). 왼쪽은 +X. 오른쪽은 x를 뒤집는다.
JOINT_POS = {
    "pelvis": (0, 0.95, 0), "spine": (0, 1.10, 0), "neck": (0, 1.50, 0), "head": (0, 1.56, 0),
    "upper_arm_L": (0.20, 1.40, 0), "lower_arm_L": (0.22, 1.15, 0), "hand_L": (0.22, 0.92, 0),
    "upper_leg_L": (0.10, 0.92, 0), "lower_leg_L": (0.10, 0.50, 0), "foot_L": (0.10, 0.08, 0),
}


def mirror(p):
    return (-p[0], p[1], p[2])


def joint_at(name):
    """관절 이름의 기본 위치. _R 관절은 _L의 거울상이다."""
    if name in JOINT_POS:
        return np.array(JOINT_POS[name], float)
    return np.array(mirror(JOINT_POS[name.replace("_R", "_L")]), float)


def make_boxes():
    """(재질, 관절, 가운데, 크기) 목록. 피부 상자는 옷 상자 안에 1 cm 여유로 들어간다."""
    boxes = [
        ("skin", "head", (0, 1.67, 0), (0.16, 0.22, 0.18)),
        ("skin", "neck", (0, 1.50, 0), (0.08, 0.08, 0.08)),
        ("skin", "spine", (0, 1.20, 0), (0.30, 0.36, 0.16)),
        ("skin", "pelvis", (0, 0.95, 0), (0.28, 0.12, 0.16)),
        ("outfit", "spine", (0, 1.20, 0), (0.32, 0.38, 0.18)),
        ("outfit", "pelvis", (0, 0.95, 0), (0.30, 0.14, 0.18)),
        ("eyes", "head", (0.035, 1.68, 0.095), (0.03, 0.02, 0.01)),
        ("eyes", "head", (-0.035, 1.68, 0.095), (0.03, 0.02, 0.01)),
        ("eyelashes", "head", (0, 1.70, 0.095), (0.08, 0.005, 0.01)),
        ("teeth", "head", (0, 1.60, 0.08), (0.06, 0.02, 0.04)),
        ("hair", "head", (0, 1.75, -0.01), (0.18, 0.06, 0.2)),
    ]
    for side in ("L", "R"):
        sx = 1 if side == "L" else -1
        boxes += [
            ("skin", f"upper_arm_{side}", (0.20 * sx, 1.27, 0), (0.08, 0.26, 0.08)),
            ("skin", f"lower_arm_{side}", (0.22 * sx, 1.03, 0), (0.07, 0.24, 0.07)),
            ("skin", f"hand_{side}", (0.22 * sx, 0.85, 0), (0.08, 0.12, 0.04)),
            ("skin", f"upper_leg_{side}", (0.10 * sx, 0.71, 0), (0.11, 0.42, 0.11)),
            ("skin", f"lower_leg_{side}", (0.10 * sx, 0.29, 0), (0.09, 0.42, 0.09)),
            ("skin", f"foot_{side}", (0.10 * sx, 0.05, 0.03), (0.08, 0.07, 0.2)),
            ("outfit", f"upper_arm_{side}", (0.20 * sx, 1.27, 0), (0.10, 0.28, 0.10)),
            ("outfit", f"lower_arm_{side}", (0.22 * sx, 1.065, 0), (0.09, 0.19, 0.09)),
            ("outfit", f"upper_leg_{side}", (0.10 * sx, 0.71, 0), (0.13, 0.44, 0.13)),
            ("outfit", f"lower_leg_{side}", (0.10 * sx, 0.29, 0), (0.11, 0.44, 0.11)),
            ("shoes", f"foot_{side}", (0.10 * sx, 0.045, 0.03), (0.10, 0.09, 0.24)),
        ]
    return boxes


def box(center, size):
    """상자 하나: 면마다 정점 4개(면 법선 포함), 삼각형 12개."""
    c, h = np.asarray(center, float), np.asarray(size, float) / 2
    pos, nrm, uv, tri = [], [], [], []
    for ax in range(3):
        for sgn in (-1, 1):
            n = np.zeros(3)
            n[ax] = sgn
            o1, o2 = [a for a in range(3) if a != ax]
            base = len(pos)
            for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = c.copy()
                p[ax] += sgn * h[ax]
                p[o1] += u * h[o1]
                p[o2] += v * h[o2]
                pos.append(p)
                nrm.append(n)
            uv += [(0, 0), (1, 0), (1, 1), (0, 1)]
            tri += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    return np.array(pos), np.array(nrm), np.array(uv, float), np.array(tri)


class Builder:
    """GLB 바이너리 덩어리와 접근자를 차례로 쌓는다."""

    def __init__(self):
        self.bin = bytearray()
        self.views, self.accs = [], []

    def view(self, data):
        self.bin += b"\0" * ((-len(self.bin)) % 4)
        self.views.append({"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)})
        self.bin += data
        return len(self.views) - 1

    def acc(self, arr, ctype, typ):
        dt = {5126: "<f4", 5125: "<u4", 5121: "<u1"}[ctype]
        data = np.ascontiguousarray(arr, dtype=dt)
        self.accs.append({"bufferView": self.view(data.tobytes()), "componentType": ctype,
                          "count": len(data), "type": typ})
        return len(self.accs) - 1


def make_glb(path, *, weight_sum=False, negative_weight=False, nan_pos=False, drop_joint=None,
             outfit_scale=1.0):
    """작은 정상 모델을 쓴다. 옵션을 켜면 그 한 가지만 망가뜨린다.
    outfit_scale을 1보다 작게 주면 옷이 몸보다 작아져 피부가 옷 밖으로 나온다."""
    skin_list = [j for j in ch.JOINTS if j != drop_joint]
    jidx = {n: i for i, n in enumerate(skin_list)}

    def joint_index(name):  # 빠진 관절에 붙은 정점은 부모 관절에 붙인다
        while name not in jidx:
            name = ch.PARENT[name]
        return jidx[name]

    parts = {m: [] for m in MATS}
    for mat, joint, center, size in make_boxes():
        if mat == "outfit":
            size = tuple(s * outfit_scale for s in size)
        pos, nrm, uv, tri = box(center, size)
        parts[mat].append((pos, nrm, uv, tri, joint_index(joint)))

    b = Builder()
    prims, mat_list, tex_list, img_list = [], [], [], []
    for mi, mat in enumerate(MATS):
        pos, nrm, uv, tri, jn, wt, off = [], [], [], [], [], [], 0
        for p, n, u, t, j in parts[mat]:
            pos.append(p); nrm.append(n); uv.append(u); tri.append(t + off)
            jn.append(np.tile([j, 0, 0, 0], (len(p), 1)))
            wt.append(np.tile([1.0, 0, 0, 0], (len(p), 1)))
            off += len(p)
        pos, nrm, uv = np.concatenate(pos), np.concatenate(nrm), np.concatenate(uv)
        tri, jn, wt = np.concatenate(tri), np.concatenate(jn), np.concatenate(wt)
        if mat == "skin":
            if weight_sum:
                wt[0] = [0.5, 0, 0, 0]
            if negative_weight:
                wt[0] = [1.2, -0.2, 0, 0]
            if nan_pos:
                pos[0, 0] = float("nan")
        prims.append({"attributes": {"POSITION": b.acc(pos, 5126, "VEC3"),
                                     "NORMAL": b.acc(nrm, 5126, "VEC3"),
                                     "TEXCOORD_0": b.acc(uv, 5126, "VEC2"),
                                     "JOINTS_0": b.acc(jn, 5121, "VEC4"),
                                     "WEIGHTS_0": b.acc(wt, 5126, "VEC4")},
                      "indices": b.acc(tri.reshape(-1), 5125, "SCALAR"), "material": mi})
        alpha = mat in ch.ALPHA_MATS
        base = Image.new("RGBA" if alpha else "RGB", (8, 8), (180, 140, 120, 255) if alpha else (180, 140, 120))
        normal = Image.new("RGB", (8, 8), (128, 128, 255))
        orm = Image.new("RGB", (8, 8), (255, 128, 0))
        for im in (base, normal, orm):
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            img_list.append({"bufferView": b.view(buf.getvalue()), "mimeType": "image/png"})
        k = 3 * mi
        tex_list += [{"source": k}, {"source": k + 1}, {"source": k + 2}]
        mat_list.append({"name": mat, "alphaMode": "OPAQUE",
                         "pbrMetallicRoughness": {"baseColorTexture": {"index": k},
                                                  "metallicRoughnessTexture": {"index": k + 2}},
                         "normalTexture": {"index": k + 1},
                         "occlusionTexture": {"index": k + 2}})

    # 관절 노드: 0은 뿌리, 1~16은 관절, 17은 스킨 메시 노드
    node_of = {n: i + 1 for i, n in enumerate(ch.JOINTS)}
    nodes = [{"name": "hero", "children": [node_of["pelvis"], 17]}]
    for name in ch.JOINTS:
        parent = ch.PARENT.get(name)
        ppos = np.zeros(3) if parent is None else joint_at(parent)
        node = {"name": name, "translation": list(joint_at(name) - ppos)}
        kids = [node_of[c] for c in ch.JOINTS if ch.PARENT.get(c) == name]
        if kids:
            node["children"] = kids
        nodes.append(node)
    nodes.append({"name": "hero_mesh", "mesh": 0, "skin": 0})

    ibm = []
    for name in skin_list:
        m = np.eye(4)
        m[:3, 3] = -joint_at(name)
        ibm.append(m.T.reshape(16))
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": nodes,
        "meshes": [{"name": "hero_mesh", "primitives": prims}],
        "skins": [{"joints": [node_of[n] for n in skin_list],
                   "inverseBindMatrices": b.acc(np.array(ibm), 5126, "MAT4")}],
        "materials": mat_list,
        "textures": tex_list,
        "images": img_list,
        "accessors": b.accs,
        "bufferViews": b.views,
        "buffers": [{"byteLength": len(b.bin)}],
    }
    js = json.dumps(doc).encode()
    js += b" " * ((-len(js)) % 4)
    bn = bytes(b.bin) + b"\0" * ((-len(b.bin)) % 4)
    total = 12 + 8 + len(js) + 8 + len(bn)
    Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, total)
                           + struct.pack("<II", len(js), 0x4E4F534A) + js
                           + struct.pack("<II", len(bn), 0x004E4942) + bn)
    return path


class CheckHeroTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def run_on(self, **kw):
        path = make_glb(self.tmp / "hero.glb", **kw)
        return ch.run(path)

    @staticmethod
    def failed(res):
        return {label: detail for ok, label, detail in res if not ok}

    def test_good_model_passes_every_check(self):
        res, poses = self.run_on()
        self.assertEqual(self.failed(res), {}, res)
        self.assertEqual(len(poses), 4)
        for p in poses:
            self.assertEqual(p["옷 밖 피부 정점"], 0, p)
            self.assertEqual(p["늘어난 모서리"], 0, p)

    def test_skin_poking_out_of_outfit_is_measured(self):
        res, poses = self.run_on(outfit_scale=0.9)
        stand = poses[0]
        self.assertEqual(stand["자세"], "서기")
        self.assertGreater(stand["옷 밖 피부 정점"], 0, stand)
        self.assertGreater(stand["최대 깊이 m"], 0.0, stand)
        self.assertLessEqual(stand["최대 깊이 m"], ch.RAY, stand)

    def test_weight_sum_broken_is_caught(self):
        res, _ = self.run_on(weight_sum=True)
        labels = [k for k in self.failed(res) if k.startswith("가중치")]
        self.assertEqual(len(labels), 1, res)

    def test_negative_weight_is_caught(self):
        res, _ = self.run_on(negative_weight=True)
        self.assertTrue(any(k.startswith("가중치") for k in self.failed(res)), res)

    def test_missing_joint_is_caught_by_name(self):
        res, _ = self.run_on(drop_joint="hand_L")
        detail = self.failed(res).get("관절 이름", "")
        self.assertIn("hand_L", detail, res)

    def test_nan_position_is_caught(self):
        res, _ = self.run_on(nan_pos=True)
        self.assertIn("NaN과 무한대", self.failed(res), res)

    def test_npc_model_reads_and_reports_missing_joints(self):
        res, poses = ch.run(NPC)
        detail = self.failed(res).get("관절 이름", "")
        self.assertIn("neck", detail, res)
        self.assertIn("재질 이름", self.failed(res), res)
        self.assertEqual(len(poses), 4)

    def test_exit_codes_from_command_line(self):
        good = make_glb(self.tmp / "good.glb")
        bad = make_glb(self.tmp / "bad.glb", weight_sum=True)
        script = str(HERE / "check_hero.py")
        ok = subprocess.run([sys.executable, script, good], capture_output=True, text=True, encoding="utf-8")
        ng = subprocess.run([sys.executable, script, bad], capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        self.assertEqual(ng.returncode, 1, ng.stdout + ng.stderr)
        self.assertRegex(ng.stdout, r"결과: 실패 [1-9]\d*개")


if __name__ == "__main__":
    unittest.main()
