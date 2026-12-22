# 사람 GLB 검사: 삼각형 수, 파일 크기, 발바닥 높이, 걷기 자세에서 변 길이가 2.5배를 넘는 삼각형 수
"""사람 GLB 검사 (person_N.glb, person_N_far.glb).

예: python tools/npc_3d/check_people.py assets/npc/person_0.glb assets/npc/person_0_far.glb
- 걷기 자세(PERSON_POSE_A, PERSON_POSE_B)에서 변 길이가 팔을 내린 기본 자세 대비 2.5배를 넘는 삼각형 수
- 팔을 내린 자세의 같은 수는 build_person.py의 보고서 longedge_lowered에 있다.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from glb_reader import Glb  # noqa: E402
from render_preview import load_scene, pose_by_name, PERSON_POSE_A, PERSON_POSE_B  # noqa: E402
from person_fit import long_edge_count  # noqa: E402


def body(glb, pose=None):
    items, _, _ = load_scene(glb, pose=pose_by_name(glb.gltf, pose) if pose else None)
    pos_list, idx_list, off = [], [], 0
    for it in items:
        pos_list.append(it["pos"].astype(np.float64))
        idx_list.append(it["idx"] + off)
        off += len(it["pos"])
    return np.concatenate(pos_list), np.concatenate(idx_list)


def check(path):
    glb = Glb(path)
    pos, idx = body(glb)
    size = os.path.getsize(path)
    row = {
        "file": os.path.basename(path),
        "tris": int(len(idx)),
        "bytes": size,
        "min_y": round(float(pos[:, 1].min()), 4),
        "height": round(float(pos[:, 1].max() - pos[:, 1].min()), 4),
    }
    for name, pose in (("walkA", PERSON_POSE_A), ("walkB", PERSON_POSE_B)):
        pw, _ = body(glb, pose)
        n, mx = long_edge_count(pos, pw, idx)
        row[f"long_{name}"] = n
        row[f"max_{name}"] = round(mx, 2)
    return row


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(check(p))
