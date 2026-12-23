"""TripoSR 원시 메시 -> 게임용 사람 GLB (person_0.glb, person_0_far.glb).

파이프라인
 1. TripoSR 원시 메시(Y-up, +Z 정면) 정리: 최대 연결 요소만 유지(부유 조각 제거),
    법선 정리, 양손 높이로 좌우 자세(요) 보정, 발목 중심 원점, 키 1.7 m로 정규화.
 2. fast_simplification(쿼드릭 축약)으로 ~4000 삼각형(먼 LOD는 ~800).
 3. 앞/뒤 잘라낸 사진을 정사영 투영해 2차트 평면 UV 아틀라스(1024x1024)에 텍스처 베이킹.
    앞면 차트(|n_z|>0 삼각형)는 왼쪽 절반, 뒷면 차트는 오른쪽 절반.
    옆면 경계(정점 노멀 n_z~0)는 앞/뒤 두 사진을 부드럽게 섞어 늘어짐 아티팩트를 완화한다.
 4. 관절 11개(골반, 척추, 머리, 양팔 위/아래, 양다리 위/아래) 위치를 메시에서 추정하고
    구간 거리 기반 가중치를 직접 계산.
 5. A자 팔을 옆으로 자연스럽게 내린 자세를 기본(bind) 자세로 베이크(약 30도 회전).
 6. 스킨드 GLB 작성(JOINTS_0, WEIGHTS_0, inverseBindMatrices, JPEG 텍스처 내장).
"""
import argparse
import io
import json
import math
import os
import sys

import numpy as np
import trimesh
import fast_simplification
from PIL import Image
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix, identity, diags
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glb_writer import GlbBuilder, make_primitive  # noqa: E402
from person_fit import fit_proportions, fit_depth, head_silhouette, smooth_head, fill_crotch_holes, fill_crotch_apex, fill_small_holes, fill_open_boundaries, relax_long_edges, long_edge_count, drop_slivers, drop_islands, drop_foot_outliers  # noqa: E402

JOINT_ORDER = [
    "pelvis", "spine", "head",
    "upper_arm_L", "lower_arm_L", "upper_arm_R", "lower_arm_R",
    "upper_leg_L", "lower_leg_L", "upper_leg_R", "lower_leg_R",
]
JOINT_INDEX = {n: i for i, n in enumerate(JOINT_ORDER)}


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def rot_between(u, v):
    """u를 v로 돌리는 회전행렬 (Rodrigues)."""
    u = np.asarray(u, dtype=np.float64); v = np.asarray(v, dtype=np.float64)
    u /= np.linalg.norm(u); v /= np.linalg.norm(v)
    c = float(np.dot(u, v))
    ax = np.cross(u, v)
    s = float(np.linalg.norm(ax))
    if s < 1e-9:
        return np.eye(3), math.degrees(math.acos(np.clip(c, -1, 1)))
    ax /= s
    ang = math.atan2(s, c)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    R = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)
    return R, math.degrees(ang)


def load_largest_component(raw_npz):
    d = np.load(raw_npz)
    v = d["vertices"].astype(np.float64)
    f = d["faces"].astype(np.int64)
    m = trimesh.Trimesh(vertices=v, faces=f, process=True)  # 정점 병합/퇴화 면 제거
    parts = m.split(only_watertight=False)
    stats = sorted([(len(p.faces), round(float(p.area), 4)) for p in parts], reverse=True)
    big = max(parts, key=lambda p: (p.area, len(p.faces)))
    big = trimesh.Trimesh(vertices=np.asarray(big.vertices), faces=np.asarray(big.faces), process=True)
    if big.volume < 0:
        big.invert()
    trimesh.repair.fix_normals(big)
    return big, stats


def normalize_person(v, height):
    v = v.copy()
    # --- 좌우 자세 보정: 양손 끝의 z(깊이) 차이를 없애도록 Y축 회전 ---
    order = np.argsort(v[:, 0])
    li = order[-25:]; ri = order[:25]
    dz = float(v[li, 2].mean() - v[ri, 2].mean())
    dx = float(v[li, 0].mean() - v[ri, 0].mean())
    yaw = math.atan2(dz, dx)
    c, s = math.cos(yaw), math.sin(yaw)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    v = v @ Ry.T
    hand_z_after = [float(v[li, 2].mean()), float(v[ri, 2].mean())]

    # --- 원점: 발 사이(발목 띠의 중심), 바닥 y=0 ---
    ymin, ymax = float(v[:, 1].min()), float(v[:, 1].max())
    H0 = ymax - ymin
    ank = v[(v[:, 1] > ymin + 0.06 * H0) & (v[:, 1] < ymin + 0.14 * H0)]
    x0 = float(ank[:, 0].mean()); z0 = float(ank[:, 2].mean())
    v[:, 0] -= x0; v[:, 2] -= z0; v[:, 1] -= ymin
    sc = height / H0
    v *= sc
    info = {
        "yaw_correction_deg": round(math.degrees(yaw), 3),
        "hand_z_after_yaw": [round(x, 4) for x in hand_z_after],
        "ankle_center_xz_pre_norm": [round(x0, 4), round(z0, 4)],
        "uniform_scale": round(sc, 4),
        "height": height,
    }
    return v, info


def simplify(v, f, target_count):
    vs, fs = fast_simplification.simplify(
        np.ascontiguousarray(v, dtype=np.float32), np.ascontiguousarray(f, dtype=np.int64),
        target_count=int(target_count), agg=7,
    )
    return np.asarray(vs, dtype=np.float64), np.asarray(fs, dtype=np.int64)


def detect_joints(v, height):
    def torso_z(y, half=0.025, xlim=0.2):
        b = v[(np.abs(v[:, 1] - y) < half) & (np.abs(v[:, 0]) < xlim)]
        return float(b[:, 2].mean()) if len(b) else 0.0

    def leg_c(y, side, half=0.03, xlim=0.22):
        b = v[(np.abs(v[:, 1] - y) < half) & (v[:, 0] * side > 0.005) & (np.abs(v[:, 0]) < xlim)]
        return float(b[:, 0].mean()), float(b[:, 2].mean())

    k = height / 1.75
    hip_y = 0.93 * k
    waist_y = 1.06 * k
    neck_y = 1.49 * k
    sh_y = 1.40 * k
    sh_x = 0.18 * k

    J = {}
    hipzs = []
    arms = {}
    for side, sfx in ((+1, "L"), (-1, "R")):
        hx, hz = leg_c(0.88 * k, side)
        kx, kz = leg_c(0.50 * k, side)
        ax, az = leg_c(0.11 * k, side)
        J[f"upper_leg_{sfx}"] = np.array([side * max(abs(hx), 0.085 * k), hip_y, hz])
        J[f"lower_leg_{sfx}"] = np.array([kx, 0.50 * k, kz])
        J[f"ankle_{sfx}"] = np.array([ax, 0.10 * k, az])
        hipzs.append(hz)

        # 팔 띠 PCA -> 어깨에서 손끝까지 방향과 길이
        a = v[(v[:, 0] * side > 0.22 * k) & (v[:, 1] > 0.55 * k) & (v[:, 1] < 1.55 * k)]
        cen = a.mean(0)
        _, _, vt = np.linalg.svd(a - cen, full_matrices=False)
        axis = vt[0]
        if axis[0] * side < 0:
            axis = -axis
        axis /= np.linalg.norm(axis)
        shoulder = np.array([side * sh_x, sh_y, torso_z(sh_y, xlim=0.22)])
        t = (a - shoulder) @ axis
        arm_len = float(np.percentile(t, 99.5))
        elbow = shoulder + axis * (0.42 * arm_len)
        wrist = shoulder + axis * (0.74 * arm_len)
        J[f"upper_arm_{sfx}"] = shoulder
        J[f"lower_arm_{sfx}"] = elbow
        arms[sfx] = {"direction": axis, "length": arm_len, "wrist": wrist,
                     "tip": shoulder + axis * arm_len}
    J["pelvis"] = np.array([0.0, hip_y, float(np.mean(hipzs))])
    J["spine"] = np.array([0.0, waist_y, torso_z(waist_y)])
    J["head"] = np.array([0.0, neck_y, torso_z(neck_y - 0.02)])
    return J, arms, {"hip_y": hip_y, "waist_y": waist_y, "neck_y": neck_y, "sh_y": sh_y, "sh_x": sh_x}


def split_legs_geometry(v, f, cut_y, half_width=0.014, clip_membrane=True):
    """아래쪽 면을 좌/우 다리로 나눠 좌우 다리가 서로 늘어나지 않게 분리한다.

    예전에는 cut_y 아래 정점을 모두 (정점, 쪽) 키로 복제해 골반-다리 연결까지 끊었고,
    그 열린 이음매를 fill_open_boundaries 평면 삼각분할로 막았다. 그 막이 걷기 자세에서
    골반 옆 삼각형과 가랑이 구멍의 원인이었다.
    이제 아래쪽 면은 무게중심 x 부호로 쪽을 주되, 왼/오른쪽 아래 면에 모두 쓰이는
    접합부 정점만 복제하고 나머지는 원래 정점을 그대로 쓴다. 골반-다리 연결이 유지된다.
    clip_membrane이면 x=0을 가로지르는 면 중 발목~종아리 띠(다리 두 개가 x=0에서 맞붙은
    닫힌 고리)만 x=0 평면으로 잘라 좌/우 조각을 각 다리에 나눠 준다. 삭제도, 통째 유지도
    하지 않아 걷기 자세에서 종아리 윤곽에 가시가 생기지 않고 안쪽 벽도 막힌다
    (열린 절단 고리는 close_leg_cut_caps가 다리별 평면 캡으로 막는다).
    허벅지 위쪽 막(5be99e3에서 합격한 골반·가랑이 모양)은 그대로 둔다.
    반환값 마지막은 절단으로 새로 생긴 면 표시(조각 삼각형 제거에서 뺀다).
    """
    f = np.asarray(f, dtype=np.int64)
    n = len(v)
    n_faces0 = len(f)
    trip = v[f]
    mean_y = trip[:, :, 1].mean(1)
    cx = trip[:, :, 0].mean(1)
    lower = mean_y < cut_y
    lab0 = np.where(lower, np.where(cx >= 0, 1, -1), 0)
    has_l0 = np.zeros(n, dtype=bool)
    has_r0 = np.zeros(n, dtype=bool)
    has_u0 = np.zeros(n, dtype=bool)
    for c in range(3):
        vi = f[:, c]
        np.logical_or.at(has_l0, vi, lab0 == 1)
        np.logical_or.at(has_r0, vi, lab0 == -1)
        np.logical_or.at(has_u0, vi, lab0 == 0)
    # 가랑이 접합부: 좌우 아래 면에 모두 쓰이고 위(골반) 면에도 붙은 정점.
    # x=0 절단 전에 찾아야 가랑이 막 위치가 그대로 유지된다.
    seam_orig = np.where(has_l0 & has_r0)[0]
    seam_info = {"pos": v[seam_orig], "attach": has_u0[seam_orig]}
    xmin_c = trip[:, :, 0].min(1); xmax_c = trip[:, :, 0].max(1)
    eps = 1e-9
    cross = lower & (xmin_c < -eps) & (xmax_c > eps)
    # x=0을 가로지르는 면 중 발목~종아리 띠만 자른다. 이 띠는 x=0 단면에서 혼자 떨어진 닫힌 고리라
    # x=0 평면 캡으로 깔끔히 막힌다. 허벅지 위쪽 막은 예전처럼 무게중심 쪽에 통째로 둔다
    # (골반·가랑이 연결과 모양을 그대로 유지). 두 띠는 x=0을 가로지르는 변을 공유하지 않아
    # 교차 변 연결만 따라가면 발목~종아리 띠가 정확히 갈린다.
    k_h = (cut_y + 0.10) / 0.93
    seeds = cross & (mean_y < 0.37 * k_h)
    clip_mask = np.zeros(len(f), dtype=bool)
    if not clip_membrane:
        seeds = np.zeros(0, dtype=bool)
    if seeds.any() and cross.any():
        edge_faces = {}
        for fi in np.where(cross)[0]:
            fa = f[fi]
            for a_, b_ in ((0, 1), (1, 2), (2, 0)):
                ia, ib = int(fa[a_]), int(fa[b_])
                if (v[ia, 0] < -eps and v[ib, 0] > eps) or (v[ia, 0] > eps and v[ib, 0] < -eps):
                    edge_faces.setdefault((min(ia, ib), max(ia, ib)), []).append(int(fi))
        stack = [int(i) for i in np.where(seeds)[0]]
        clip_mask[stack] = True
        while stack:
            fi = stack.pop()
            fa = f[fi]
            for a_, b_ in ((0, 1), (1, 2), (2, 0)):
                ia, ib = int(fa[a_]), int(fa[b_])
                if (v[ia, 0] < -eps and v[ib, 0] > eps) or (v[ia, 0] > eps and v[ib, 0] < -eps):
                    for gj in edge_faces.get((min(ia, ib), max(ia, ib)), []):
                        if not clip_mask[gj]:
                            clip_mask[gj] = True
                            stack.append(gj)
    pos = {}
    for i in range(n):
        pos[("v", int(i))] = v[i]
    clip_cache = {}

    def edge_key(a, b):
        ia, ib = int(a), int(b)
        if v[ia, 0] == 0.0:
            return ("v", ia)
        if v[ib, 0] == 0.0:
            return ("v", ib)
        key = ("i", min(ia, ib), max(ia, ib))
        if key not in clip_cache:
            t = -v[ia, 0] / (v[ib, 0] - v[ia, 0])
            p = v[ia] + t * (v[ib] - v[ia])
            p[0] = 0.0
            clip_cache[key] = p
            pos[key] = p
        return key

    def clip_tri(face, side):
        out = []
        for c in range(3):
            a = int(face[c]); b = int(face[(c + 1) % 3])
            xa = v[a, 0]; xb = v[b, 0]
            ina = (xa >= 0.0) if side > 0 else (xa <= 0.0)
            inb = (xb >= 0.0) if side > 0 else (xb <= 0.0)
            if ina:
                out.append(("v", a))
            if ina != inb:
                out.append(edge_key(a, b))
        if len(out) > 1:
            ded = [out[0]]
            for k in out[1:]:
                if k != ded[-1]:
                    ded.append(k)
            if len(ded) > 1 and ded[0] == ded[-1]:
                ded.pop()
            out = ded
        if len(out) < 3:
            return []
        return [[out[0], out[i], out[i + 1]] for i in range(1, len(out) - 1)]

    face_keys = []
    face_lab = []
    face_clip = []
    for fi in range(len(f)):
        if clip_mask[fi]:
            for side in (1, -1):
                for tri in clip_tri(f[fi], side):
                    face_keys.append(tri)
                    face_lab.append(side)
                    face_clip.append(True)
        else:
            s = int(lab0[fi])
            face_keys.append([("v", int(f[fi, 0])), ("v", int(f[fi, 1])), ("v", int(f[fi, 2]))])
            face_lab.append(s)
            face_clip.append(False)
    face_lab = np.array(face_lab, dtype=np.int8)
    # 잘라낸 면의 x=0 교점 정점과 원래 x=0에 있던 정점은 항상 쪽별로 복제한다.
    forced = set()
    for tri in face_keys:
        for k in tri:
            if k[0] == "i":
                forced.add(k)
            elif k[0] == "v" and v[k[1], 0] == 0.0:
                forced.add(k)
    has_l = {}
    has_r = {}
    for tri, s in zip(face_keys, face_lab):
        if s == 0:
            continue
        d = has_l if s > 0 else has_r
        for k in tri:
            d[k] = True
    keys = {}
    src = []  # (key, side)
    protect = []  # x=0 절단으로 새로 생긴 면(조각 삼각형 제거 대상에서 뺀다)
    src_pos = []
    new_faces = []
    for tri, s, is_clip in zip(face_keys, face_lab, face_clip):
        ridx = []
        for k in tri:
            both = (k in has_l) and (k in has_r)
            use_side = int(s) if (both or (k in forced and s != 0)) else 0
            kk = (k, use_side)
            if kk not in keys:
                keys[kk] = len(src)
                src.append(kk)
                src_pos.append(pos[k])
            ridx.append(keys[kk])
        a_, b_, c_ = ridx
        p0, p1, p2 = src_pos[a_], src_pos[b_], src_pos[c_]
        if np.linalg.norm(np.cross(p1 - p0, p2 - p0)) < 1e-12:
            continue
        new_faces.append(ridx)
        protect.append(is_clip)
    v2 = np.array(src_pos, dtype=np.float64)
    f2 = np.array(new_faces, dtype=np.int64)
    side_hint = np.array([kk[1] for kk in src], dtype=np.int8)
    protect = np.array(protect, dtype=bool)
    stats = {"clipped_membrane_faces": int(clip_mask.sum()),
             "kept_cross_faces": int(cross.sum() - clip_mask.sum()),
             "split_vertices": int(len(v2) - n),
             "seam_vertices": int(len(seam_orig)),
             "faces_before": int(n_faces0), "faces_after": int(len(f2))}
    return v2, f2, side_hint, stats, seam_info, protect



    stats = {"removed_membrane_faces": int(membrane.sum()), "split_vertices": int(len(v2) - n),
             "seam_vertices": int(len(seam_orig)),
             "faces_before": int(n_faces0), "faces_after": int(len(f2))}
    return v2, f2, side_hint, stats, seam_info



def close_leg_cut_caps(v, f, side_hint, tol=1e-6):
    """x=0 절단으로 열린 다리 안쪽 경계를 x=0 평면 캡으로 막는다.

    다리별 경계 반변 중 x=0 위에 있는 것만 모아 (y,z) 평면 다각형으로 삼각분할한다.
    각 캡은 자기 쪽 다리 정점(side_hint)만 쓴다. 반환: (v, f, side_hint, info).
    """
    from shapely.geometry import LineString, Polygon
    from shapely.ops import polygonize, triangulate
    v2 = np.asarray(v, dtype=np.float64)
    f2 = np.asarray(f, dtype=np.int64)
    sh2 = np.asarray(side_hint, dtype=np.int8)
    he = set()
    for a, b, c in f2:
        he.add((int(a), int(b))); he.add((int(b), int(c))); he.add((int(c), int(a)))
    cut0 = v2[:, 0]
    info = {"cap_tris": 0, "cap_new_verts": 0, "cap_sides": {}}
    new_pts = []
    new_sides = []
    new_faces = []
    for side in (1, -1):
        edges = []
        for (u, w) in he:
            if (w, u) in he:
                continue
            if abs(cut0[u]) > tol or abs(cut0[w]) > tol:
                continue
            su = int(sh2[u]); sw = int(sh2[w])
            if (su != 0 and su != side) or (sw != 0 and sw != side):
                continue
            if su != side and sw != side:
                continue
            edges.append((u, w))
        if len(edges) < 3:
            continue
        lines = [LineString([(float(v2[u, 1]), float(v2[u, 2])), (float(v2[w, 1]), float(v2[w, 2]))]) for u, w in edges]
        polys = [p for p in polygonize(lines) if p.area > 1e-9]
        if not polys:
            continue
        pt_map = {}
        for i in np.where(np.abs(cut0) <= tol)[0]:
            s_i = int(sh2[i])
            if s_i == side:
                pt_map.setdefault((round(float(v2[i, 1]), 6), round(float(v2[i, 2]), 6)), int(i))
        count = 0
        for poly in polys:
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.geom_type != "Polygon" or poly.area <= 1e-9:
                continue
            for t in triangulate(poly):
                if not poly.contains(t.representative_point()):
                    continue
                cs = list(t.exterior.coords)[:3]
                idx = []
                for cy, cz in cs:
                    key = (round(float(cy), 6), round(float(cz), 6))
                    if key not in pt_map:
                        pt_map[key] = len(v2) + len(new_pts)
                        new_pts.append([0.0, float(cy), float(cz)])
                        new_sides.append(int(side))
                        info["cap_new_verts"] += 1
                    idx.append(pt_map[key])
                if len(set(idx)) < 3:
                    continue
                p0, p1, p2 = [v2[i] if i < len(v2) else np.array(new_pts[i - len(v2)]) for i in idx]
                nrm = np.cross(p1 - p0, p2 - p0)
                if np.linalg.norm(nrm) < 1e-12:
                    continue
                want = -1.0 if side > 0 else 1.0
                if nrm[0] * want < 0.0:
                    idx = [idx[0], idx[2], idx[1]]
                new_faces.append(idx)
                count += 1
        info["cap_sides"][int(side)] = int(count)
        info["cap_tris"] += count
    if not new_faces:
        return v2, f2, sh2, info
    if new_pts:
        v3 = np.vstack([v2, np.array(new_pts, dtype=np.float64)])
        sh3 = np.concatenate([sh2, np.array(new_sides, dtype=np.int8)])
    else:
        v3 = v2
        sh3 = sh2
    f3 = np.vstack([f2, np.array(new_faces, dtype=np.int64)])
    return v3, f3, sh3, info


def mesh_graph(v, faces):
    """정점 연결 그래프 (변 길이 가중치). 메시 위 측지 거리 계산용."""
    n = len(v)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    rows = np.concatenate([e[:, 0], e[:, 1]])
    cols = np.concatenate([e[:, 1], e[:, 0]])
    return csr_matrix((np.concatenate([w, w]), (rows, cols)), shape=(n, n))


def geodesic_from(G, seeds):
    """씨앗 정점 집합까지 메시 위 최단 거리. 닿지 않는 정점은 10 m로 둔다."""
    d = dijkstra(G, directed=False, indices=seeds, min_only=True)
    return np.where(np.isfinite(d), d, 10.0)


def compute_weights(v, faces, J, arms, meta, side_hint=None, geo_margin=0.03, sh_blend=(-0.04, 0.07), smooth_iters=0):
    """관절 가중치. 팔은 A자 원본 자세에서 팔 축 선분 거리와 메시 측지 거리로 몸통과 나눈다.

    팔 씨앗: 팔 축 선분에 가까운 정점. 몸통 씨앗: 가슴 중앙 정점.
    정점이 팔 씨앗에 측지적으로 더 가까우면 팔이다. 경계는 측지 거리차 ±0.03 m에서 부드럽게 섞는다.
    """
    n = len(v)
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    W = np.zeros((n, len(JOINT_ORDER)), dtype=np.float64)
    side = np.where(x >= 0, 1, -1)
    if side_hint is not None:
        side = np.where(side_hint != 0, side_hint, side)
    hip_y = meta["hip_y"]; waist_y = meta["waist_y"]; neck_y = meta["neck_y"]
    k = hip_y / 0.93
    G = mesh_graph(v, faces)
    torso_seeds = np.where((np.abs(x) < 0.06 * k) & (y > 0.98 * k) & (y < 1.22 * k))[0]
    tg = geodesic_from(G, torso_seeds)
    # --- 팔: 측지 거리로 팔 씨앗과 몸통 씨앗을 비교 ---
    wA_total = np.zeros(n)
    arm_parts = []
    for s in (+1, -1):
        sfx = "L" if s > 0 else "R"
        sh = J[f"upper_arm_{sfx}"]
        d = arms[sfx]["direction"]; L = arms[sfx]["length"]
        rel = v - sh
        t = rel @ d
        radial = np.linalg.norm(rel - t[:, None] * d[None, :], axis=1)
        seeds = np.where((radial < 0.06) & (t > 0.25 * L) & (t < 0.85 * L) & (x * s > 0.12))[0]
        ag = geodesic_from(G, seeds) if len(seeds) else np.full(n, 10.0)
        reach = (ag < 9.99).astype(np.float64)  # 팔 씨앗에 닿지 않는 정점(다리 등)은 팔이 아니다
        wA = smoothstep(-geo_margin, geo_margin, tg - ag) * (side == s) * reach
        # 메시가 팔과 끊어진 손 조각: 측지 거리로는 팔이 안 잡히므로 팔 축 가까이 있는 바깥 정점을 팔로 준다
        loose = (ag >= 9.99) & (radial < 0.18) & (t > -0.05) & (t < 1.10 * L) & (x * s > 0.28) & (y > 0.5 * k)
        wA = np.maximum(wA, loose.astype(np.float64) * (side == s))
        wA_total += wA
        arm_parts.append((sfx, wA, t, L))
    wA_total = np.clip(wA_total, 0.0, 1.0)
    for sfx, wA, t, L in arm_parts:
        sb = smoothstep(sh_blend[0], sh_blend[1], t)  # 어깨 경계: 몸통 <-> 팔
        elbow_t = 0.42 * L
        up = 1.0 - smoothstep(elbow_t - 0.055, elbow_t + 0.055, t)  # 팔꿈치 경계
        low = 1.0 - up
        W[:, JOINT_INDEX[f"upper_arm_{sfx}"]] += wA * sb * up
        W[:, JOINT_INDEX[f"lower_arm_{sfx}"]] += wA * sb * low
        W[:, JOINT_INDEX["spine"]] += wA * (1.0 - sb)
    # --- 몸통·다리 가중치 (팔이 아닌 정도만큼 곱한다) ---
    Wb = np.zeros_like(W)
    leg_region = y < hip_y + 0.06
    a = smoothstep(hip_y + 0.02, hip_y - 0.15, y)  # 0 골반 -> 1 다리
    lat = smoothstep(0.005, 0.06, np.abs(x))
    a = np.where(y > hip_y - 0.15, a * lat, a)
    kb = smoothstep(0.50 - 0.07, 0.50 + 0.07, y)  # 1 허벅지, 0 아래다리
    for s, sfx in ((+1, "L"), (-1, "R")):
        m = leg_region & (side == s)
        Wb[m, JOINT_INDEX[f"upper_leg_{sfx}"]] += (a * kb)[m]
        Wb[m, JOINT_INDEX[f"lower_leg_{sfx}"]] += (a * (1 - kb))[m]
        Wb[m, JOINT_INDEX["pelvis"]] += (1 - a)[m]
    torso = ~leg_region
    sb = smoothstep(waist_y - 0.09, waist_y + 0.09, y)
    hb = smoothstep(neck_y - 0.025, neck_y + 0.06, y)
    Wb[torso, JOINT_INDEX["pelvis"]] += (1 - sb)[torso]
    Wb[torso, JOINT_INDEX["spine"]] += (sb * (1 - hb))[torso]
    Wb[torso, JOINT_INDEX["head"]] += (sb * hb)[torso]
    W += (1.0 - wA_total)[:, None] * Wb
    s = W.sum(1)
    bad = s < 1e-9
    if bad.any():
        W[bad, JOINT_INDEX["pelvis"]] = 1.0
        s = W.sum(1)
    W /= s[:, None]
    if smooth_iters > 0:
        # 메시 위에서 가중치를 이웃과 섞어 경계의 기울기를 완만하게 한다 (관절 회전 시 삼각형 늘어짐 완화)
        adj = (G != 0).astype(np.float64) + identity(n, format="csr")
        P = diags(1.0 / np.asarray(adj.sum(1)).ravel()) @ adj
        for _ in range(smooth_iters):
            W = 0.5 * W + 0.5 * (P @ W)
        W /= W.sum(1, keepdims=True)
    idx = np.argsort(-W, axis=1)[:, :4]
    vals = np.take_along_axis(W, idx, axis=1)
    vals /= vals.sum(1, keepdims=True)
    return idx.astype(np.uint16), vals.astype(np.float32)


def lower_arms(v, jidx, jw, J, arms, tilt=0.17):
    """A자 팔을 아래로 내린 기본 자세로 정점을 베이크하고 관절 위치/회전각을 갱신."""
    v = v.copy()
    J2 = {k: np.array(val, dtype=np.float64) for k, val in J.items()}
    info = {}
    for s, sfx in ((+1, "L"), (-1, "R")):
        sh = J[f"upper_arm_{sfx}"]
        target = np.array([tilt * s, -1.0, 0.0])
        R, ang = rot_between(arms[sfx]["direction"], target)
        w_arm = np.zeros(len(v))
        for nm in (f"upper_arm_{sfx}", f"lower_arm_{sfx}"):
            j = JOINT_INDEX[nm]
            w_arm += np.where(jidx == j, jw, 0.0).sum(1)
        p_rot = (v - sh) @ R.T + sh
        v = v + w_arm[:, None] * (p_rot - v)
        J2[f"lower_arm_{sfx}"] = sh + R @ (J[f"lower_arm_{sfx}"] - sh)
        info[sfx] = {"lower_angle_deg": round(ang, 2),
                     "rest_direction": [round(float(x), 4) for x in arms[sfx]["direction"]]}
    return v, J2, info


def assign_planar_charts(vA, nrmA, faces, height, tex_size):
    """2차트 평면 UV: 앞면 차트=왼쪽 절반, 뒷면 차트=오른쪽 절반. 차트 경계 정점은 복제."""
    xmin, xmax = float(vA[:, 0].min()), float(vA[:, 0].max())
    # 면 법선 z 부호로 차트 결정 (앞 = 0, 뒤 = 1)
    p0, p1, p2 = vA[faces[:, 0]], vA[faces[:, 1]], vA[faces[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    chart = np.where(fn[:, 2] >= 0, 0, 1)
    fx = np.clip((vA[:, 0] - xmin) / (xmax - xmin), 0.0, 1.0)
    pad = 0.01
    vv = pad + (1.0 - vA[:, 1] / height) * (1.0 - 2 * pad)
    # 앞면 차트를 조금 더 넓게(얼굴 해상도 우선): 앞 [0.006, 0.578], 뒤 [0.588, 0.994]
    u_front = 0.006 + fx * 0.572
    u_back = 0.588 + fx * 0.406
    n = len(vA)
    # 차트별 정점 키 (원정점, 차트) -> 새 인덱스. 원정점의 차트 0/1 모두 쓰이면 복제.
    new_index = {}
    src = []
    f_new = np.zeros_like(faces)

    def get_idx(vi, ch):
        key = (int(vi), int(ch))
        if key not in new_index:
            new_index[key] = len(src)
            src.append(key)
        return new_index[key]

    for fi in range(len(faces)):
        ch = int(chart[fi])
        for c in range(3):
            f_new[fi, c] = get_idx(faces[fi, c], ch)
    src = np.array(src, dtype=np.int64)
    orig = src[:, 0]
    chs = src[:, 1]
    uv = np.stack([np.where(chs == 0, u_front[orig], u_back[orig]), vv[orig]], axis=1).astype(np.float32)
    return orig, uv, f_new


def find_leg_gap_background(mask, rgb, bbox):
    """다리 사이에 배경이 그대로 채워진 픽셀을 찾는다.

    refine_cutout의 구멍 메우기(binary_fill_holes)가 다리 사이 배경(밝은 회색)을 몸 안으로 만든다.
    그 픽셀이 텍스처에 구워지면 다리 안쪽과 절단면에 흰 줄·흰 테두리가 된다.
    조건: 밝고 채도 낮은 픽셀이 몸통 중심선 근처에서 아래쪽(엉덩이 아래)에 세로로 길고 좁게 이어진 영역.
    """
    h, w = mask.shape
    x0, y0, x1, y1 = bbox
    Hp = max(y1 - y0, 1); Wb = max(x1 - x0, 1); cx = 0.5 * (x0 + x1)
    sat = (rgb.max(-1) - rgb.min(-1)) * 255.0
    lum = rgb.mean(-1) * 255.0
    bgl = mask & (sat < 22.0) & (lum > 150.0)
    lab, nl = ndi.label(bgl)
    gap = np.zeros((h, w), dtype=bool)
    for c in range(1, nl + 1):
        m = lab == c
        if int(m.sum()) < 12:
            continue
        yy, xx = np.where(m)
        ww = int(xx.max() - xx.min() + 1); hh = int(yy.max() - yy.min() + 1)
        yfc = (float(yy.mean()) - y0) / Hp
        if (0.45 < yfc < 0.98 and abs(0.5 * (xx.min() + xx.max()) - cx) < 0.12 * Wb
                and ww < 0.20 * Wb and hh > 2 * ww):
            gap |= m
    return gap


def load_cutout(path, rim_px=4.0):
    """컷아웃을 읽고 텍스처 투영용으로 가장자리를 정리한다.

    - 다리 사이 배경 픽셀은 알파에서 뺀다 (투영 시 안쪽 옷 색으로 채워진다).
    - 실루엣 가장자리 rim_px 안쪽 띠의 RGB는 더 안쪽 픽셀 색으로 바꾼다.
      사진 경계에 섞인 배경색(흰 테두리)이 옷 가장자리에 구워지지 않게 한다.
      bbox와 알파 모양은 그대로 두어 모델-사진 대응이 바뀌지 않는다.
    """
    im = Image.open(path).convert("RGBA")
    a = np.asarray(im).astype(np.float32) / 255.0
    rgb = a[..., :3].copy(); alpha = a[..., 3].copy()
    mask0 = alpha > 0.5
    ys, xs = np.where(mask0)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    gap = find_leg_gap_background(mask0, rgb, bbox)
    mask = mask0 & ~gap
    stats = {"gap_px": int(gap.sum())}
    if rim_px > 0 and mask.any():
        dist_in = ndi.distance_transform_edt(mask)
        core = dist_in > rim_px
        if not core.any():
            core = mask
        idx = ndi.distance_transform_edt(~core, return_distances=False, return_indices=True)
        rgb_in = rgb[idx[0], idx[1]]
        rim = mask & ~core
        rgb = np.where(rim[..., None], rgb_in, rgb)
        stats["rim_px_replaced"] = int(rim.sum())
    alpha = np.where(mask, alpha, 0.0).astype(np.float32)
    return {"rgb": rgb, "alpha": alpha, "bbox": bbox, "size": im.size, "path": path, "stats": stats}


def bilinear_sample(img, alpha, col, row):
    h, w = alpha.shape
    col = np.clip(col, 0, w - 1.001); row = np.clip(row, 0, h - 1.001)
    x0 = np.floor(col).astype(np.int64); y0 = np.floor(row).astype(np.int64)
    fx = (col - x0)[..., None]; fy = (row - y0)[..., None]
    c00 = img[y0, x0]; c10 = img[y0, x0 + 1]; c01 = img[y0 + 1, x0]; c11 = img[y0 + 1, x0 + 1]
    rgb = (c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy
    a00 = alpha[y0, x0]; a10 = alpha[y0, x0 + 1]; a01 = alpha[y0 + 1, x0]; a11 = alpha[y0 + 1, x0 + 1]
    al = ((a00 * (1 - fx[..., 0]) + a10 * fx[..., 0]) * (1 - fy[..., 0])
          + (a01 * (1 - fx[..., 0]) + a11 * fx[..., 0]) * fy[..., 0])
    return rgb, al


def add_crotch_gusset(v, f, seam_info, height, drop=0.040, width=0.024):
    """가랑이 맨 위 경계를 잇는 작은 면을 아래로 4 cm 처지게 만든다.

    두 다리 안쪽 맨 위(접합부) 높이에서 좌우 폭 2*width, 아래로 drop 인 작은 수직 판을
    가랑이 안쪽 깊이(z)에 둔다. 새 정점은 빌드 단계에서 골반 뼈 가중 1로 고정하므로
    걷기 자세에서 다리가 벌어져도 제자리에 남아 가랑이 위쪽 틈을 가린다.
    """
    pos = seam_info["pos"]
    att = seam_info.get("attach")
    pts = pos[att] if (att is not None and att.any()) else pos
    if len(pts) == 0:
        return v, f, None
    k = height / 1.62
    y_top = float(pts[:, 1].max())
    z_c = float(np.clip(np.mean(pts[:, 2]), -0.02 * k, 0.04 * k))
    hw = width * k
    d = drop * k
    top = np.array([[-hw, y_top, z_c], [hw, y_top, z_c]])
    bot = np.array([[-hw, y_top - d, z_c - 0.004 * k], [hw, y_top - d, z_c - 0.004 * k]])
    base = len(v)
    new_v = np.vstack([top, bot])
    faces = [(base + 0, base + 2, base + 3), (base + 0, base + 3, base + 1)]
    v2 = np.vstack([v, new_v])
    f2 = np.vstack([np.asarray(f, dtype=np.int64), np.array(faces, dtype=np.int64)])
    info = {"verts": int(len(new_v)), "tris": int(len(faces)), "v_start": int(base), "f_start": int(len(f)),
            "drop": round(float(d), 4), "width": round(float(2 * hw), 4), "y_top": round(y_top, 4), "z": round(z_c, 4)}
    return v2, f2, info

def bake_texture(vA, nrmA, uv, faces, front, back, size, neck_y=None, head_blend="z", gusset_faces=None):
    """uv(정점별, 차트 분리됨)로 텍셀별 3D 위치/노멀을 래스터라이즈해 사진을 투영한다."""
    pos_buf = np.zeros((size, size, 3), dtype=np.float32)
    nrm_buf = np.zeros((size, size, 3), dtype=np.float32)
    cov = np.zeros((size, size), dtype=bool)
    px = uv[:, 0].astype(np.float64) * size - 0.5
    py = uv[:, 1].astype(np.float64) * size - 0.5
    override = np.zeros((size, size), dtype=bool)
    gset = set(int(i) for i in np.where(gusset_faces)[0]) if gusset_faces is not None else set()
    for fi in range(len(faces)):
        a, b, c = faces[fi]
        x0, y0_, x1, y1, x2, y2 = px[a], py[a], px[b], py[b], px[c], py[c]
        minx = max(int(math.floor(min(x0, x1, x2))), 0)
        maxx = min(int(math.ceil(max(x0, x1, x2))), size - 1)
        miny = max(int(math.floor(min(y0_, y1, y2))), 0)
        maxy = min(int(math.ceil(max(y0_, y1, y2))), size - 1)
        if minx > maxx or miny > maxy:
            continue
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0_ - y2)
        if abs(den) < 1e-9:
            continue
        xs = np.arange(minx, maxx + 1, dtype=np.float64)
        ys = np.arange(miny, maxy + 1, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys)
        b0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / den
        b1 = ((y2 - y0_) * (gx - x2) + (x0 - x2) * (gy - y2)) / den
        b2 = 1.0 - b0 - b1
        m = (b0 >= -1e-4) & (b1 >= -1e-4) & (b2 >= -1e-4)
        if not m.any():
            continue
        rows = gy[m].astype(np.int64); cols = gx[m].astype(np.int64)
        bb = np.stack([b0[m], b1[m], b2[m]], axis=1).astype(np.float32)
        pos_buf[rows, cols] = bb[:, 0:1] * vA[a] + bb[:, 1:2] * vA[b] + bb[:, 2:3] * vA[c]
        nrm_buf[rows, cols] = bb[:, 0:1] * nrmA[a] + bb[:, 1:2] * nrmA[b] + bb[:, 2:3] * nrmA[c]
        cov[rows, cols] = True
        if fi in gset:
            override[rows, cols] = True
    P = pos_buf
    N = nrm_buf
    Nn = N / (np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9)

    xmin, xmax = float(vA[:, 0].min()), float(vA[:, 0].max())
    ymax = float(vA[:, 1].max()); ymin = float(vA[:, 1].min())

    def sample_photo(photo, mirror, rgb_src=None):
        x0b, y0b, x1b, y1b = photo["bbox"]
        fx = (P[..., 0] - xmin) / (xmax - xmin)
        fy = (ymax - P[..., 1]) / (ymax - ymin)
        if mirror:
            col = x1b - fx * (x1b - x0b)
        else:
            col = x0b + fx * (x1b - x0b)
        row = y0b + fy * (y1b - y0b)
        return bilinear_sample(photo["rgb"] if rgb_src is None else rgb_src, photo["alpha"], col, row)

    frgb, fa = sample_photo(front, mirror=False)
    brgb, ba = sample_photo(back, mirror=True)
    nz = Nn[..., 2]
    # 옆면(nz~0)일수록 앞/뒤를 50:50으로 섞는다. (앞면=1, 뒷면=0)
    wf = smoothstep(-0.42, 0.42, nz)
    head = np.zeros(cov.shape)
    cz_head = 0.0
    if neck_y is not None:
        # 머리는 앞 사진을 우선한다. 뒤 사진의 머리카락이 볼·턱 옆면에 섞여 어두운 얼룩이 되는 것을 막는다.
        # 앞/뒤 선택은 면 노멀(nz)이 아니라 머리 중심에서의 z 위치로 한다.
        # 노멀은 저해상도 삼각형마다 튀어서 옆머리에 삼각형 톱니가 생겼다. 위치 기반은 연속이라 매끈하다.
        head = smoothstep(neck_y - 0.05, neck_y, P[..., 1])
        top_a = float(vA[:, 1].max())
        yc_a = 0.5 * (top_a + neck_y)
        ry_a = 0.5 * (top_a - neck_y)
        hb = np.abs(vA[:, 1] - yc_a) < 0.3 * ry_a
        cz_head = float(np.median(vA[hb, 2])) if hb.any() else 0.0
        if head_blend == "base":
            # 이전 방식: 노멀 기준 앞/뒤 선택. 얼굴 3/4이 나빠지는 사람만 쓴다.
            wf_head = smoothstep(-0.75, -0.15, nz)
        else:
            wf_head = smoothstep(cz_head - 0.045, cz_head + 0.045, P[..., 2])
        wf = wf * (1 - head) + wf_head * head
    # 사진 가장자리의 반투명 픽셀은 배경 회색이 섞여 흰 줄이 되므로 알파 0.9 이상만 쓴다
    vf = (fa > 0.9).astype(np.float64)
    vb = (ba > 0.9).astype(np.float64)
    wf_eff = wf * vf
    wb_eff = (1 - wf) * vb
    ssum = wf_eff + wb_eff
    valid = (ssum > 1e-3) & cov
    col_valid = (wf_eff[..., None] * frgb + wb_eff[..., None] * brgb) / np.maximum(ssum[..., None], 1e-9)
    # 사진이 닿지 않는 텍셀(실루엣 밖, 차트 여백)은 가장 가까운 유효 텍셀의 옷 색으로 채운다.
    col = col_valid
    if (~valid).any() and valid.any():
        # 사진이 닿지 않는 텍셀(실루엣 바로 밖, 차트 여백)을 채운다.
        # 경계에 가까운 곳은 가장 가까운 유효 텍셀 색을 그대로 이어 붙인다(edge extend).
        # 가우시안 평균은 밝은 피부·하이라이트를 섞어 실루엣 바깥을 밝게 만들어 흰 테두리로 보였다.
        # 사진이 닿지 않는 텍셀(차트 여백 등)은 가까운 유효 텍셀의 가우시안 평균으로 채운다.
        # (가장 가까운 색 복사나 inpaint는 줄무늬가 생겨 소매에 가로 줄이 그어졌다)
        w = valid.astype(np.float64)
        wc = col_valid * w[..., None]
        fill = np.zeros_like(col_valid)
        done = np.zeros(valid.shape, dtype=bool)
        for sig in (size / 64.0, size / 16.0):
            den = ndi.gaussian_filter(w, sig)
            num = ndi.gaussian_filter(wc, sigma=(sig, sig, 0))
            ok = (den > 1e-3) & ~done
            fill[ok] = (num / np.maximum(den, 1e-6)[..., None])[ok]
            done |= ok
        mean_col = wc.sum((0, 1)) / max(float(w.sum()), 1.0)
        fill[~done] = mean_col
        col = np.where(valid[..., None], col_valid, fill)
    # 음영 완화는 머리 밖에만 적용한다 (얼굴은 앞 사진 색을 그대로 쓴다).
    toned = tone_down_shading(col, valid, strength=0.3, sigma=size / 20.0)
    col = np.where((head > 0.5)[..., None], col, toned)
    # 음영 완화로 어두워진 평균 밝기를 원본 사진 샘플 평균에 맞춘다.
    lum_w = np.array([0.299, 0.587, 0.114])
    m = valid
    if m.any():
        gain = float((col_valid @ lum_w)[m].mean()) / max(float((col @ lum_w)[m].mean()), 1e-6)
        col = col * gain
    # 앞을 보는 텍셀은 앞 사진 색을 그대로 쓴다 (음영 완화·밝기 보정 제외)
    front_only = valid & (wf > 0.98) & (vf > 0.5)
    col = np.where(front_only[..., None], frgb, col)
    if head_blend == "base":
        # 이전 방식: 옆면(노멀이 옆)을 넓은 가우시안 평균색으로 흐린다.
        side = smoothstep(0.55, 0.15, np.abs(nz)) * head * valid
        if side.any():
            sig = size / 24.0
            wv = valid.astype(np.float64)
            blur = ndi.gaussian_filter(col * wv[..., None], sigma=(sig, sig, 0)) / np.maximum(
                ndi.gaussian_filter(wv, sig), 1e-6)[..., None]
            col = col * (1 - side[..., None]) + blur * side[..., None]
    # 머리 옆·뒤(얼굴 평면보다 z가 작은 부분)는 앞/뒤 사진의 실루엣 열이 늘어져 톱니처럼 번진다.
    # 얼굴 앞면(z가 큰 쪽)은 사진을 그대로 두고, 옆·뒤 머리카락만 머리카락 색들의 넓은 평균으로 바꾼다.
    if neck_y is not None and head_blend != "base":
        side_hair = head * smoothstep(cz_head + 0.065, cz_head + 0.015, P[..., 2]) * valid
        if side_hair.any():
            sig = size / 20.0
            sw = side_hair.astype(np.float64)
            den = ndi.gaussian_filter(sw, sig)
            num = ndi.gaussian_filter(col * sw[..., None], sigma=(sig, sig, 0))
            hair = num / np.maximum(den, 1e-6)[..., None]
            fallback = (col * valid[..., None]).sum((0, 1)) / max(float(valid.sum()), 1.0)
            hair = np.where((den > 1e-4)[..., None], hair, fallback)
            col = col * (1 - side_hair[..., None]) + hair * side_hair[..., None]
    if gset:
        gm = (valid & (P[..., 1] > 0.68) & (P[..., 1] < 0.82) & (wf > 0.6)
              & (np.abs(P[..., 0]) > 0.05) & (np.abs(P[..., 0]) < 0.17))
        jeans_col = np.median(col_valid[gm], axis=0) if gm.any() else col_valid[valid].mean(0)
        if override.any():
            col = np.where(override[..., None], jeans_col[None, None, :], col)
    col = np.clip(col, 0, 1).astype(np.float32)
    bad_sample = cov & (~valid)
    return col, {"front_weight_mean": float(wf[cov].mean()), "covered_ratio": float(cov.mean()),
                 "bad_sample_ratio": float(bad_sample.sum() / max(cov.sum(), 1))}


def tone_down_shading(col, valid, strength, sigma):
    """구워진 음영(사진 조명) 완화: 휘도의 저주파 평균 쪽으로 대비만 줄이고 색비율은 유지한다."""
    w = valid.astype(np.float64)
    L = col @ np.array([0.299, 0.587, 0.114])
    Lp = ndi.gaussian_filter(L * w, sigma) / np.maximum(ndi.gaussian_filter(w, sigma), 1e-6)
    Lnew = Lp + (L - Lp) * (1.0 - strength)
    ratio = np.clip(Lnew / np.maximum(L, 1e-4), 0.0, 3.0)
    return np.where(valid[..., None], col * ratio[..., None], col)


def encode_jpeg(rgb_float, quality, path=None):
    arr = (np.clip(rgb_float, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    bio = io.BytesIO()
    Image.fromarray(arr, "RGB").save(bio, format="JPEG", quality=quality, subsampling=1, optimize=True)
    data = bio.getvalue()
    if path:
        with open(path, "wb") as f:
            f.write(data)
    return data, arr.shape[1], arr.shape[0]


def soften_under_chin_normals(v, nrm, neck_y, height, top_y):
    """턱 아래 검은 선: 턱밑-목 이음매의 아래를 향한 정점 법선이 방향광을 못 받아
    게임에서 검은 띠로 보이는 것을, 앞·위를 향하는 법선으로 부드럽게 기울인다.
    (기하·실루엣·가중치는 그대로, 셰이딩 법선만 바꾼다)
    """
    n = nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9)
    yc = 0.5 * (top_y + neck_y)
    ry = 0.5 * (top_y - neck_y)
    hb = np.abs(v[:, 1] - yc) < 0.3 * ry
    cz = float(np.median(v[hb, 2])) if hb.any() else 0.0
    band = ((np.abs(v[:, 0]) < 0.056 * height) & (v[:, 1] > neck_y + 0.004) & (v[:, 1] < neck_y + 0.062)
            & (v[:, 2] > cz + 0.014) & (n[:, 1] < -0.05))
    moved = int(band.sum())
    if moved:
        w = np.clip(-n[band, 1] / 0.45, 0.0, 1.0)[:, None]
        up = np.array([0.0, 1.15, 0.62])
        nn = n[band] + w * up[None, :]
        n[band] = nn / (np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9)
    return n, moved


def build_person_glb(v_bind, nrm_bind, uv, jidx, jw, faces, J, tex_jpeg, name):
    glb = GlbBuilder()
    img_i = glb.add_image(tex_jpeg, "image/jpeg", name=name + "_albedo")
    samp_i = glb.add_sampler(wrap_s=33071, wrap_t=33071)
    tex_i = glb.add_texture(img_i, samp_i)
    mat_i = glb.add_material({
        "name": name + "_mat",
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": tex_i},
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.85,
        },
        "alphaMode": "OPAQUE",
        "doubleSided": True,
    })
    prim = make_primitive(glb, v_bind, nrm_bind, uv, faces.reshape(-1), mat_i, joints=jidx, weights=jw)
    mesh_i = glb.add_mesh([prim], name + "_mesh")

    parent_of = {
        "pelvis": None, "spine": "pelvis", "head": "spine",
        "upper_arm_L": "spine", "lower_arm_L": "upper_arm_L",
        "upper_arm_R": "spine", "lower_arm_R": "upper_arm_R",
        "upper_leg_L": "pelvis", "lower_leg_L": "upper_leg_L",
        "upper_leg_R": "pelvis", "lower_leg_R": "upper_leg_R",
    }
    children_of = {n: [] for n in JOINT_ORDER}
    for n, p in parent_of.items():
        if p:
            children_of[p].append(n)

    joint_node = {}
    for n in JOINT_ORDER:
        pos = J[n]
        p = parent_of[n]
        local = pos - (J[p] if p else np.zeros(3))
        joint_node[n] = glb.add_node({"name": n, "translation": [float(x) for x in local]})
    for n in JOINT_ORDER:
        ch = children_of[n]
        if ch:
            glb.gltf["nodes"][joint_node[n]]["children"] = [joint_node[c] for c in ch]

    # IBM = inverse(bind global) = T(-J[n])  (glTF는 열 우선 16개)
    ibm = np.zeros((len(JOINT_ORDER), 16), dtype=np.float32)
    for i, n in enumerate(JOINT_ORDER):
        T = np.eye(4); T[:3, 3] = -J[n]
        ibm[i] = T.T.reshape(-1)
    ibm_acc = glb.add_accessor(ibm, "MAT4")
    glb.gltf.setdefault("skins", []).append({
        "name": name + "_skin",
        "joints": [joint_node[n] for n in JOINT_ORDER],
        "inverseBindMatrices": ibm_acc,
        "skeleton": joint_node["pelvis"],
    })
    skin_i = 0
    mesh_node = glb.add_node({"name": name + "_mesh_node", "mesh": mesh_i, "skin": skin_i})
    root_i = glb.add_node({"name": name, "children": [mesh_node, joint_node["pelvis"]]})
    glb.gltf["scenes"] = [{"name": "scene", "nodes": [root_i]}]
    return glb.build()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="run_triposr.py의 raw.npz")
    ap.add_argument("--front", required=True, help="앞모습 잘라낸 RGBA PNG")
    ap.add_argument("--back", required=True, help="뒷모습 잘라낸 RGBA PNG")
    ap.add_argument("--out", required=True, help="person_0.glb 경로")
    ap.add_argument("--far-out", required=True, help="person_0_far.glb 경로")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--height", type=float, default=1.7)
    ap.add_argument("--tris", type=int, default=4000)
    ap.add_argument("--far-tris", type=int, default=800)
    ap.add_argument("--tex-size", type=int, default=1024)
    ap.add_argument("--far-tex-size", type=int, default=512)
    ap.add_argument("--tilt", type=float, default=0.17)
    ap.add_argument("--arm-margin", type=float, default=0.03, help="팔/몸통 측지 거리 전이 폭 (m)")
    ap.add_argument("--weight-smooth", type=int, default=60, help="관절 가중치 이웃 평균 반복 횟수")
    ap.add_argument("--min-faces", type=int, default=30, help="이보다 면이 적은 떠 있는 조각 제거")
    ap.add_argument("--min-edge", type=float, default=0.003, help="이보다 짧은 변을 가진 조각 삼각형 제거 (m)")
    ap.add_argument("--leg-gap", type=float, default=0.007, help="다리 분리에서 잘라낼 안쪽 막의 반폭 (m)")
    ap.add_argument("--crotch-max-loop", type=int, default=40, help="사타구니·골반 높이에서 메울 열린 경계 루프의 최대 정점 수")
    ap.add_argument("--sh-blend-lo", type=float, default=-0.04)
    ap.add_argument("--sh-blend-hi", type=float, default=0.07)
    ap.add_argument("--rim-px", type=float, default=4.0, help="컷아웃 가장자리에서 안쪽 색으로 바꿀 띠 두께 (px)")
    ap.add_argument("--close-open", type=int, default=1, help="다리 분리로 생긴 열린 절단면을 막는다")
    ap.add_argument("--head-blend", choices=["z", "base"], default="z", help="머리 색 혼합 방식 (z: 머리 중심 위치 기준, base: 이전 노멀 기준 + 옆면 흐림, 얼굴 회귀가 있는 사람용)")
    args = ap.parse_args()
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    os.makedirs(os.path.dirname(args.far_out), exist_ok=True)

    report = {"args": vars(args)}
    big, comp_stats = load_largest_component(args.raw)
    report["components_raw"] = comp_stats[:6]
    report["clean_vertices"] = int(len(big.vertices)); report["clean_faces"] = int(len(big.faces))
    report["clean_watertight"] = bool(big.is_watertight)

    v_norm, norm_info = normalize_person(np.asarray(big.vertices), args.height)
    f = np.asarray(big.faces).astype(np.int64)
    report["normalize"] = norm_info

    front = load_cutout(args.front, rim_px=args.rim_px)
    back = load_cutout(args.back, rim_px=args.rim_px)
    report["front_bbox"] = front["bbox"]; report["back_bbox"] = back["bbox"]
    report["cutout_clean"] = {"front": front.get("stats"), "back": back.get("stats")}

    # 사진 실루엣에 맞춰 어깨·허리·골반 폭을 맞추고, 몸통 두께가 얇으면 z를 늘린다
    v_norm, fit_info = fit_proportions(v_norm, f, args.front)
    v_norm, depth_info = fit_depth(v_norm, f)
    report["proportion_fit"] = fit_info
    report["depth_fit"] = depth_info

    J_A, arms_A, meta = detect_joints(v_norm, args.height)
    # 목 위 머리를 매끈한 타원체 표면으로 옮긴다 (얼굴 찢어짐과 귀 조각 제거)
    # 앞·뒤 사진 실루엣 폭으로 머리 높이별 폭을 정한다 (머리카락 부피)
    xmin_n, xmax_n = float(v_norm[:, 0].min()), float(v_norm[:, 0].max())
    ymin_n, ymax_n = float(v_norm[:, 1].min()), float(v_norm[:, 1].max())
    ys_sil = np.linspace(meta["neck_y"], ymax_n, 48)
    fpos, fneg = head_silhouette(front["alpha"], front["bbox"], xmin_n, xmax_n, ymin_n, ymax_n, False, ys_sil)
    bpos, bneg = head_silhouette(back["alpha"], back["bbox"], xmin_n, xmax_n, ymin_n, ymax_n, True, ys_sil)
    sil = {"ys": ys_sil, "fpos": fpos, "fneg": fneg, "bpos": bpos, "bneg": bneg}
    v_norm, head_info = smooth_head(v_norm, f, meta["neck_y"], sil=sil)
    report["head_smooth"] = head_info
    report["joints_apose"] = {k: [round(float(x), 4) for x in val] for k, val in J_A.items()}
    report["arm_info"] = {k: {"direction": [round(float(x), 4) for x in a["direction"]],
                              "length": round(a["length"], 4)} for k, a in arms_A.items()}

    def build_lod(tris, tex_size, jpeg_quality, glb_path, tex_path, suffix):
        v_s, f_s = simplify(v_norm, f, tris)
        # 다리 안쪽 벽을 좌/우 다리로 나눈다 (골반-다리 연결은 유지).
        # 근거리 모델만 발목~종아리 x=0 막을 잘라 캡으로 막는다. 원거리(512 텍스처, 먼 거리)는
        # 예전처럼 막을 통째로 두어 삼각형 수와 모양을 그대로 유지한다.
        v_s, f_s, side_hint, leg_stats, seam_info, clip_protect = split_legs_geometry(
            v_s, f_s, meta["hip_y"] - 0.10, half_width=args.leg_gap, clip_membrane=(tris >= 1500))
        # x=0 절단으로 생긴 면은 조각 삼각형 제거 대상에서 뺀다 (다리 안쪽 절단 경계가 찢어지지 않게).
        f_plain = f_s[~clip_protect]
        f_plain, leg_stats["slivers_removed"] = drop_slivers(v_s, f_plain, args.min_edge)
        f_s = np.vstack([f_plain, f_s[clip_protect]]) if clip_protect.any() else f_plain
        f_s, leg_stats["islands_removed"] = drop_islands(v_s, f_s, args.min_faces)
        f_s, leg_stats["foot_outliers_removed"] = drop_foot_outliers(v_s, f_s, 0.10 * meta["hip_y"] / 0.93 + 0.02)
        fw = trimesh.Trimesh(vertices=v_s, faces=f_s, process=False)
        trimesh.repair.fix_winding(fw)
        f_s = np.asarray(fw.faces, dtype=np.int64)
        n_before = len(v_s)
        v_s, f_s, n_small = fill_small_holes(v_s, f_s)
        leg_stats["small_holes_filled"] = n_small
        leg_stats["crotch_loops_filled"] = 0
        leg_stats["crotch_apex_filled"] = 0
        if len(v_s) > n_before:
            side_hint = np.concatenate([side_hint, np.zeros(len(v_s) - n_before, dtype=side_hint.dtype)])
        # 다리 안쪽 x=0 절단면을 다리별 평면 캡으로 막는다.
        v_s, f_s, side_hint, cap_info = close_leg_cut_caps(v_s, f_s, side_hint)
        leg_stats["leg_cut_caps"] = cap_info
        n_open = 0
        if args.close_open:
            n_open = len(v_s)
            v_s, f_s, open_info = fill_open_boundaries(v_s, f_s)
            leg_stats["open_boundaries"] = open_info
            if len(v_s) > n_open:
                side_hint = np.concatenate([side_hint, np.where(v_s[n_open:, 0] >= 0, 1, -1).astype(side_hint.dtype)])
        # 가랑이 맨 위 경계에 3~4 cm 처지는 작은 막(골반 가중)을 추가한다.
        v_s, f_s, gusset_info = add_crotch_gusset(v_s, f_s, seam_info, args.height)
        leg_stats["crotch_gusset"] = gusset_info
        if gusset_info is not None:
            side_hint = np.concatenate([side_hint, np.zeros(gusset_info["verts"], dtype=side_hint.dtype)])
        fw = trimesh.Trimesh(vertices=v_s, faces=f_s, process=False)
        trimesh.repair.fix_winding(fw)
        f_s = np.asarray(fw.faces, dtype=np.int64)
        m = trimesh.Trimesh(vertices=v_s, faces=f_s, process=False)
        if m.volume < 0:
            f_s = f_s[:, ::-1].copy()
            m = trimesh.Trimesh(vertices=v_s, faces=f_s, process=False)
        nrm_s = np.asarray(m.vertex_normals)
        faces = f_s.astype(np.int64)
        # 2차트 평면 UV
        orig, uv, f_split = assign_planar_charts(v_s, nrm_s, faces, args.height, tex_size)
        vA_split = v_s[orig]; nrmA_split = nrm_s[orig]
        gusset_faces = None
        if gusset_info is not None:
            gusset_faces = np.zeros(len(f_split), dtype=bool)
            gusset_faces[gusset_info["f_start"]:gusset_info["f_start"] + gusset_info["tris"]] = True
        col, tinfo = bake_texture(vA_split, nrmA_split, uv, f_split, front, back, tex_size,
                                  neck_y=meta["neck_y"], head_blend=args.head_blend,
                                  gusset_faces=gusset_faces)
        jpeg, tw, th = encode_jpeg(col, jpeg_quality, tex_path)
        # 가중치 & 팔 내리기
        jidx, jw = compute_weights(v_s, faces, J_A, arms_A, meta, side_hint=side_hint,
                                   geo_margin=args.arm_margin, sh_blend=(args.sh_blend_lo, args.sh_blend_hi),
                                   smooth_iters=args.weight_smooth)
        if gusset_info is not None:
            gv = slice(gusset_info["v_start"], gusset_info["v_start"] + gusset_info["verts"])
            jidx[gv] = 0
            jidx[gv, 1:] = 0
            jw[gv] = 0.0
            jw[gv, 0] = 1.0
        v_bind, J_bind, lower_info = lower_arms(v_s, jidx, jw, J_A, arms_A, tilt=args.tilt)
        v_bind = relax_long_edges(v_s, v_bind, faces)
        n_long, max_long = long_edge_count(v_s, v_bind, faces)
        mb = trimesh.Trimesh(vertices=v_bind, faces=faces, process=False)
        f_bind = faces.copy()
        if mb.volume < 0:
            f_bind = f_bind[:, ::-1].copy()
            mb = trimesh.Trimesh(vertices=v_bind, faces=f_bind, process=False)
        nrm_bind = np.asarray(mb.vertex_normals)
        nrm_bind, chin_fixed = soften_under_chin_normals(
            v_bind, nrm_bind, meta["neck_y"], args.height, float(v_bind[:, 1].max()))
        lower_info["chin_normals_softened"] = chin_fixed
        # 차트 분리 인덱스 재매핑 (f_split의 정점 순서는 orig 순서와 동일)
        v_bind2 = v_bind[orig]; nrm_bind2 = nrm_bind[orig]
        jidx2 = jidx[orig]; jw2 = jw[orig]
        glb_bytes = build_person_glb(v_bind2, nrm_bind2, uv, jidx2, jw2, f_split, J_bind, jpeg, suffix)
        with open(glb_path, "wb") as fh:
            fh.write(glb_bytes)
        return {
            "tris": int(len(f_split)), "verts": int(len(v_bind2)), "leg_split": leg_stats,
            "chart_duplicated_verts": int(len(v_bind2) - len(v_bind)),
            "bbox_min": [round(float(x), 4) for x in v_bind2.min(0)],
            "bbox_max": [round(float(x), 4) for x in v_bind2.max(0)],
            "texture": {"size": [tw, th], "bytes": len(jpeg), "path": tex_path},
            "glb_bytes": len(glb_bytes),
            "lower": lower_info, "texture_info": tinfo,
            "longedge_lowered": {"tris_over_2p5x": n_long, "max_ratio": round(max_long, 3)},
            "joints_bind": {k: [round(float(x), 4) for x in val] for k, val in J_bind.items()},
            "weight_stats": {"max_influences": int((jw2 > 0).sum(1).max()),
                             "min_weight_sum": round(float(jw2.sum(1).min()), 5),
                             "joints_used": sorted(set(int(x) for x in np.unique(jidx2[jw2 > 0])))},
        }

    report["person_0"] = build_lod(args.tris, args.tex_size, 90, args.out,
                                   os.path.join(args.work_dir, "person_0_tex.jpg"), "person_0")
    report["person_0_far"] = build_lod(args.far_tris, args.far_tex_size, 85, args.far_out,
                                       os.path.join(args.work_dir, "person_0_far_tex.jpg"), "person_0_far")
    rp = os.path.join(args.work_dir, "person_report.json")
    with open(rp, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
