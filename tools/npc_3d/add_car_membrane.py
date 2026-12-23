# 근거리 차 안쪽에 어두운 막 (껍데기를 안쪽으로 줄인 것)을 넣어 그림자 빛샘을 막는다
"""근거리 차에 안쪽 막을 붙인다 (그림자 빛샘 방지).

예: python tools/npc_3d/add_car_membrane.py --src assets/npc/car_sedan.glb --shell <작업 루트>/vehicles/sedan/sedan_shell.npz --out assets/npc/car_sedan.glb

막: 닫힌 껍데기를 MEMBRANE_MAX 면 (차체 + 막 총 면 수 NEAR_TRIS_MAX 이하)으로 줄인 뒤, 정점을 법선 반대로 inset 만큼 안으로 민다.
  바퀴 아치 안 (바퀴 중심에서 ARCH_CLEAR x 반지름, 폭 절반 + ARCH_HALF_EXTRA) 면은 뺀다.
  막은 car_body_mesh에 car_trim 재질 (어두운 색, 텍스처 없음)의 프리미티브로 붙는다. 재질에 extras.membrane = true를 달아
  원거리 굽기 (build_car_far.py)가 막을 건너뛰게 한다.
검사: 열 방향에서 막이 보이는데 차체 실루엣 (차체 프리미티브의 그림자 밖)에 걸리면 안쪽으로 더 민다 (INSET_STEPS).
입력 GLB는 원거리 빌드 전 근거리여야 한다 (막이 원거리 굽기에 섞이지 않게 make_all 순서를 지킨다).
"""
import argparse
import os
import shutil
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from glb_reader import Glb, global_matrices  # noqa: E402
from glb_writer import GlbBuilder, make_primitive  # noqa: E402
import build_car_far as far  # noqa: E402

MEMBRANE_MAX = 600          # 막 면 수 상한
MEMBRANE_MIN_FACES = 50     # 이보다 적은 여유면 막을 넣지 않는다 (근거리 GLB를 그대로 복사)
NEAR_TRIS_MAX = 14000       # 근거리 차 전체 삼각형 수 상한 (고유 메시 기준, 막 포함). 넘으면 막 면을 먼저 줄인다
INSET_STEPS = (0.015, 0.025, 0.040)   # 막을 안쪽으로 미는 거리 (m). 1.5 cm에서 시작해 실루엣 밖이 보이면 키운다
ARCH_CLEAR = 1.25           # 바퀴 아치 제외 반지름 배수 (바퀴 반지름 x)
ARCH_HALF_EXTRA = 0.10      # 바퀴 폭 절반에 더하는 여유 (m)
NEAR_GAP_M = 0.03           # 막 면의 원래 껍데기 자리 (무게중심)에서 가장 가까운 근거리 삼각형까지 이보다 멀면 뺀다 (차체 구멍 뒤에 막이 보이지 않게)
MEMBRANE_RGB = [0.06, 0.06, 0.06, 1.0]
RENDER_PX = 256
PRUNE_ROUNDS = 8            # 실루엣 밖에 보이는 막 정점을 미는 최대 반복 수
PUSH_STEP_M = 0.01          # 한 번에 안쪽으로 미는 거리 (m)


def wheel_arches(g):
    """바퀴 노드마다 (중심 x, y, z, 반지름, 폭 절반) (월드 좌표, 바퀴 축은 x)."""
    gl = g.gltf
    mats, _ = global_matrices(gl)
    out = []
    for ni, node in enumerate(gl["nodes"]):
        if not str(node.get("name", "")).startswith("wheel_") or "mesh" not in node:
            continue
        pts = []
        for p in gl["meshes"][node["mesh"]]["primitives"]:
            pos = np.asarray(g.accessor(p["attributes"]["POSITION"]), dtype=np.float64)
            pts.append(pos @ mats[ni][:3, :3].T + mats[ni][:3, 3])
        pts = np.concatenate(pts)
        c = pts.mean(axis=0)
        rad = np.hypot(pts[:, 1] - c[1], pts[:, 2] - c[2]).max()
        half = (pts[:, 0].max() - pts[:, 0].min()) / 2
        out.append((c[0], c[1], c[2], rad, half))
    return out


def in_arch(pts, arches):
    """점이 어느 바퀴 아치 안에 있으면 True."""
    hit = np.zeros(len(pts), dtype=bool)
    for cx, cy, cz, rad, half in arches:
        near_x = np.abs(pts[:, 0] - cx) <= half + ARCH_HALF_EXTRA
        radial = np.hypot(pts[:, 1] - cy, pts[:, 2] - cz) <= ARCH_CLEAR * rad
        hit |= near_x & radial
    return hit


def membrane(sv, sf, inset, budget, arches, near, ntree):
    """안쪽으로 민 막 정점과 면. 아치 안 면과 근거리 차체 표면에서 NEAR_GAP_M보다 먼 면은 뺀다."""
    pos, faces = far.simplify_mesh(sv, sf, budget)
    faces = far.orient_faces(faces, pos)
    vn = far.vertex_normals(pos, faces)
    mpos = pos - vn * inset
    _, gap = far.nearest_tri(pos[faces].mean(axis=1), near, ntree, k=16)   # 안쪽으로 밀기 전 껍데기 면으로 잰다
    keep = ~in_arch(pos[faces].mean(axis=1), arches) & (gap <= NEAR_GAP_M)
    return mpos, faces[keep]


def fit_membrane(sv, sf, inset, budget, arches, near, ntree):
    """막 면 수가 budget 이하가 될 때까지 간략화 목표를 줄인다 (fast_simplification은 닫힌 껍데기를 약 300면 아래로 줄이지 못하고 목표보다 면을 더 남긴다).
    맞추지 못하면 None."""
    target = budget
    for _ in range(8):
        if target < MEMBRANE_MIN_FACES:
            return None
        mpos, mfaces = membrane(sv, sf, inset, target, arches, near, ntree)
        if len(mfaces) <= budget:
            return mpos, mfaces
        target -= len(mfaces) - budget
    return None


def near_tris(g):
    """근거리 GLB의 모든 삼각형을 노드 변환을 적용해 월드 좌표로 (바퀴 포함, 막 제외 전)."""
    gl = g.gltf
    mats, _ = global_matrices(gl)
    out = []
    for ni, node in enumerate(gl["nodes"]):
        if "mesh" not in node:
            continue
        for p in gl["meshes"][node["mesh"]]["primitives"]:
            pos = np.asarray(g.accessor(p["attributes"]["POSITION"]), dtype=np.float64)
            idx = np.asarray(g.accessor(p["indices"]), dtype=np.int64).reshape(-1, 3)
            out.append(pos[idx] @ mats[ni][:3, :3].T + mats[ni][:3, 3])
    return np.concatenate(out)


def visible_outside(sil, mtris, W=RENDER_PX, H=RENDER_PX):
    """막이 차 실루엣 (바퀴 포함) 밖에 보이는 픽셀 수 (10방향 합). 실루엣에 안 든 픽셀은 바퀴 아치 안처럼 차가 비어 있는 곳이다."""
    count = 0
    for az, el in far.VIEWS:
        d, r, u = far.view_basis(az, el)
        frame = far.make_frame(sil, d, r, u, W, H)
        tb, _, _ = far.rasterize(sil, d, r, u, frame, W, H)
        tm, _, _ = far.rasterize(mtris, d, r, u, frame, W, H)
        count += int(((tm >= 0) & (tb < 0)).sum())
    return count


def push_visible(sil, mpos, mfaces, rounds=PRUNE_ROUNDS, W=RENDER_PX, H=RENDER_PX):
    """실루엣 밖에 보이는 막 면의 정점을 안쪽으로 PUSH_STEP_M씩 민다 (면은 빼지 않는다). 반환: 정점, 남은 픽셀 수, 민 정점 수."""
    pushed = 0
    bad = 0
    for _ in range(rounds):
        drop = np.zeros(len(mfaces), dtype=bool)
        bad = 0
        for az, el in far.VIEWS:
            d, r, u = far.view_basis(az, el)
            frame = far.make_frame(sil, d, r, u, W, H)
            tb, _, _ = far.rasterize(sil, d, r, u, frame, W, H)
            tm, _, _ = far.rasterize(mpos[mfaces], d, r, u, frame, W, H)
            hit = (tm >= 0) & (tb < 0)
            bad += int(hit.sum())
            drop[np.unique(tm[hit])] = True
        if not bad:
            break
        verts = np.unique(mfaces[drop])
        vn = far.vertex_normals(mpos, mfaces)
        mpos[verts] -= vn[verts] * PUSH_STEP_M
        pushed += len(verts)
    return mpos, bad, pushed


def write_glb(g, mpos, mfaces, out_path):
    """근거리 GLB를 그대로 다시 쓰고 car_body_mesh에 막 프리미티브를 붙인다."""
    gl = g.gltf
    out = GlbBuilder()
    for i, im in enumerate(gl.get("images", [])):
        data, mime = g.image_bytes(i)
        out.add_image(bytes(data), mime, im.get("name", "texture"))
    out.gltf["samplers"] = [dict(s) for s in gl.get("samplers", [])]
    out.gltf["textures"] = [dict(t) for t in gl.get("textures", [])]
    out.gltf["materials"] = [dict(m) for m in gl["materials"]]
    memb_mat = len(out.gltf["materials"])
    out.gltf["materials"].append({"name": "car_trim", "pbrMetallicRoughness": {
        "baseColorFactor": MEMBRANE_RGB, "metallicFactor": 0.0, "roughnessFactor": 0.9},
        "extras": {"membrane": True}})
    for m in gl["meshes"]:
        prims = []
        for p in m["primitives"]:
            attrs = p["attributes"]
            if set(attrs) - {"POSITION", "NORMAL", "TEXCOORD_0"}:
                raise ValueError(f"{m['name']}: 지원하지 않는 정점 속성 {sorted(attrs)}")
            pos = np.asarray(g.accessor(attrs["POSITION"]), dtype=np.float64)
            nrm = np.asarray(g.accessor(attrs["NORMAL"]), dtype=np.float64)
            uv = np.asarray(g.accessor(attrs["TEXCOORD_0"]), dtype=np.float64) if "TEXCOORD_0" in attrs else np.zeros((len(pos), 2))
            idx = np.asarray(g.accessor(p["indices"]), dtype=np.int64).reshape(-1)
            prims.append(make_primitive(out, pos, nrm, uv, idx, p.get("material", 0)))
        if m["name"] == "car_body_mesh":
            nrm = far.vertex_normals(mpos, mfaces)
            prims.append(make_primitive(out, mpos[mfaces].reshape(-1, 3), nrm[mfaces].reshape(-1, 3),
                                        np.zeros((3 * len(mfaces), 2)), np.arange(3 * len(mfaces)), memb_mat))
        out.add_mesh(prims, m["name"])
    out.gltf["nodes"] = [dict(n) for n in gl["nodes"]]
    out.gltf["scene"] = gl.get("scene", 0)
    out.gltf["scenes"] = [dict(s) for s in gl["scenes"]]
    out.gltf["asset"] = dict(gl["asset"])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as fh:
        fh.write(out.build())


def add_membrane(src, shell, out, near_max=NEAR_TRIS_MAX):
    """근거리 GLB에 막을 붙인다. 반환: (막 면 수, 근거리 전체 삼각형 수, 쓴 inset (m), 보이는 바깥 픽셀 수)."""
    g = Glb(src)
    gl = g.gltf
    near_total = 0
    for m in gl["meshes"]:
        for p in m["primitives"]:
            near_total += len(g.accessor(p["indices"])) // 3
    budget = min(MEMBRANE_MAX, near_max - near_total)
    d = np.load(shell)
    sv, sf = d["verts"].astype(np.float64), d["faces"].astype(np.int64)
    arches = wheel_arches(g)
    sil = near_tris(g)
    ntree = cKDTree(sil.mean(axis=1))
    mpos = None
    for inset in INSET_STEPS:
        fit = fit_membrane(sv, sf, inset, budget, arches, sil, ntree)
        if fit is None:
            break
        mpos, mfaces = fit
        bad = visible_outside(sil, mpos[mfaces])
        if bad == 0:
            break
    if mpos is None:
        if near_total > near_max:
            raise ValueError(f"막 없이도 근거리 삼각형 {near_total}개가 상한 {near_max}개를 넘는다 (바퀴 등 다른 부품을 줄여야 한다)")
        print(f"  막 여유 {budget}면 (근거리 {near_total} 삼각형, 상한 {near_max})으로는 막을 넣지 못해 막 없이 복사한다", flush=True)
        if os.path.abspath(src) != os.path.abspath(out):
            os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
            shutil.copyfile(src, out)
        return 0, near_total, 0.0, 0
    if near_total + len(mfaces) > near_max:
        raise ValueError(f"막을 넣은 뒤 근거리 삼각형 {near_total + len(mfaces)}개가 상한 {near_max}개를 넘는다")
    pushed = 0
    if bad:
        mpos, bad, pushed = push_visible(sil, mpos, mfaces)
    if bad:
        print(f"  경고: 안쪽으로 밀어도 실루엣 밖에 보이는 막 픽셀 {bad}개가 남는다 (정점은 평행 투영에서 움직이지 않는다)", flush=True)
    write_glb(g, mpos, mfaces, out)
    print(f"  구멍 뒤 막 정점 {pushed}개를 안쪽으로 밈", flush=True)
    return len(mfaces), near_total + len(mfaces), inset, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="근거리 GLB (막이 없는 것)")
    ap.add_argument("--shell", required=True, help="<차종>_shell.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--near-tris-max", type=int, default=NEAR_TRIS_MAX, help="근거리 전체 삼각형 상한 (막 포함)")
    args = ap.parse_args()
    faces, total, inset, bad = add_membrane(args.src, args.shell, args.out, args.near_tris_max)
    print(f"{os.path.basename(args.out)}: 막 {faces} 면, 근거리 전체 {total} 삼각형, inset {inset * 100:.1f} cm, 바깥 보이는 픽셀 {bad}")


if __name__ == "__main__":
    main()
