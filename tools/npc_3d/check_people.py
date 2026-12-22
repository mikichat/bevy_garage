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


def floating_pieces(pos, idx, tol=0.01):
    """본체와 떨어진 면 조각 수. 연결 성분 사이 가장 가까운 정점 거리가 tol(m)보다 큰 성분을 센다.

    다리는 절단선에서 정점이 같은 위치로 복제되어 거리가 0이므로 떠 있는 조각으로 세지 않는다.
    반환: (조각 수, [(면 수, 최소 거리, 중심 x, y, z), ...]).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    n = len(pos)
    used = np.unique(idx)
    rows = np.concatenate([idx[:, 0], idx[:, 1], idx[:, 2]])
    cols = np.concatenate([idx[:, 1], idx[:, 2], idx[:, 0]])
    nc, lab = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
    face_lab = lab[idx[:, 0]]
    comps = [c for c in np.unique(face_lab)]
    if len(comps) <= 1:
        return 0, []
    pieces = []
    for c in comps:
        vs = used[lab[used] == c]
        others = used[lab[used] != c]
        d, _ = cKDTree(pos[others]).query(pos[vs], k=1)
        mind = float(d.min())
        if mind > tol:
            cen = pos[vs].mean(0)
            pieces.append((int((face_lab == c).sum()), round(mind, 4), *[round(float(x), 3) for x in cen]))
    return len(pieces), pieces


def detached_outer(glb):
    """팔 높이(y 0.55~1.0 m)에서 몸 바깥(|x|>0.28)인데 주 관절이 몸통·다리인 정점 수.

    팔이 몸에서 떨어진 손 조각은 팔을 내릴 때 회전하지 않고 A자 위치에 남아 여기 걸린다.
    """
    node = next(n for n in glb.gltf["nodes"] if "mesh" in n)
    prim = glb.gltf["meshes"][node["mesh"]]["primitives"][0]
    J = glb.accessor(prim["attributes"]["JOINTS_0"]).astype(np.int64)
    W = glb.accessor(prim["attributes"]["WEIGHTS_0"]).astype(np.float64)
    pos = glb.accessor(prim["attributes"]["POSITION"]).astype(np.float64)
    skin = glb.gltf["skins"][node["skin"]]
    names = [glb.gltf["nodes"][j]["name"] for j in skin["joints"]]
    dom = J[np.arange(len(J)), np.argmax(W, axis=1)]
    body_joints = {i for i, nm in enumerate(names) if nm in ("pelvis", "spine", "head") or "leg" in nm}
    sel = (np.abs(pos[:, 0]) > 0.28) & (pos[:, 1] > 0.55) & (pos[:, 1] < 1.0)
    return int(sum(1 for v in np.where(sel)[0] if int(dom[v]) in body_joints))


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
    row["detached_outer"] = detached_outer(glb)
    nf, pieces = floating_pieces(pos, idx)
    row["floating"] = nf
    if pieces:
        row["floating_pieces"] = pieces[:4]
    for name, pose in (("walkA", PERSON_POSE_A), ("walkB", PERSON_POSE_B)):
        pw, _ = body(glb, pose)
        n, mx = long_edge_count(pos, pw, idx)
        row[f"long_{name}"] = n
        row[f"max_{name}"] = round(mx, 2)
    return row


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(check(p))
