# 주캐릭터 형상·골격·GLB를 MakeHuman CC0 자료로 한 번에 만드는 빌드 스크립트
"""주캐릭터(가상 인물, 20대 후반 한국인 남성) GLB 를 만든다.

실행: C:/Users/cmy/bevy_garage/target/npc_3d/venv/Scripts/python.exe tools/hero/build_hero.py
      옵션 --hair short02|short04 (기본 short02), --out 경로 (기본 assets/hero/hero.glb)

형상 값은 아래 표 하나에 모은다. 같은 입력이면 같은 GLB 가 나온다 (sha256 으로 확인).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "tools" / "npc_3d"))

import geometry as G  # noqa: E402
import rig as RG  # noqa: E402
import glb_writer as GW  # noqa: E402
from scipy import sparse  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

PACKS = Path("C:/Users/cmy/bevy_garage/target/hero/packs")
DATA = PACKS / "mpfb" / "data"
ASSETS = PACKS / "makehuman_system_assets"
TEX_DIR = Path("C:/Users/cmy/bevy_garage/target/hero/tex")
DEFAULT_OUT = REPO / "assets" / "hero" / "hero.glb"

# ---- 형상 값 표 (이 블록만 고친다) ----
MACRO = {
    "race_asian": 1.0,    # 아시아계 가중 (asian-male-young)
    "gender": 1.0,        # 1.0 = 남성
    "age": 0.5,           # 0.5 = 젊음 (25살 기준). 이 빌드는 0.5 만 지원
    "muscle": 0.6,        # 0.5 평균, 1.0 최대 근육. 0.6 = 근육 약간
    "weight": 0.5,        # 0.5 평균 체중
    "height": 0.6,        # 0.5 기본, 1.0 최대 키
    "proportions": 0.7,   # 0.5 기본, 1.0 이상적 비율
}
FACE_TARGETS = {          # 얼굴 세부 값 (작게 섞어 평균 얼굴을 벗어난다)
    "head-oval": 0.2,
    "head-scale-depth-incr": 0.1,
    "nose-hump-decr": 0.2,
    "nose-nostrils-width-decr": 0.1,
    "nose-compression-compress": 0.1,
    "l-cheek-bones-incr": 0.15,
    "r-cheek-bones-incr": 0.1,
    "chin-prominent-decr": 0.15,
    "chin-width-decr": 0.1,
    "mouth-lowerlip-volume-decr": 0.1,
    "mouth-scale-horiz-decr": 0.05,
    "l-eye-epicanthus-in": 0.15,
    "r-eye-epicanthus-in": 0.1,
}
ASYM_TARGETS = {          # 좌우를 조금 다르게 (완전 대칭 방지)
    "asym-cheek-1-l": 0.2,
    "asym-cheek-1-r": 0.05,
    "asym-eye-1-l": 0.15,
    "asym-eye-1-r": 0.05,
}
TARGET_HEIGHT_M = 1.78    # 신발 포함 키
ARM_OUT_DEG = 7.0         # bind 자세에서 위팔을 몸 바깥으로 벌린 각 (수직에서, 5~8도)
ANKLE_X_DM = 1.0          # 두 발목 중심 사이 거리의 절반 (dm). 발 중심 간격 약 0.2 m
FINGER_CURL_DEG = 25.0    # 손가락 굽힘 (마디 배율 1, 1.6, 1.2)
CLEAR_TOL_DM = 0.02       # 옷이 몸을 뚫었다고 볼 깊이 (dm, 0.2 mm)
TEX_SIZE = 1024           # 기본 텍스처 한 변 (재질 안의 base·normal·orm 은 같은 크기, GLB 12 MB 상한)
TEX_SIZES = {"skin": 2048, "outfit": 2048}  # 피부·옷은 2048 (검사 규칙상 세 장 모두 같은 크기)
NORMAL_STRENGTH = 0.5     # 법선 맵의 XY 세기 배율 (1 = 원본)
SHOULDER_DOUT_DM = 0.12        # 어깨 띠에서 몸 표면보다 이만큼 이상 솟은 옷 면을 조각 후보로 본다 (dm)
SHOULDER_PIECE_MAX_FACES = 40  # 후보 조각 중 면이 이 수 이하인 것(견장 끈·플랩·단추·소매 옆 돌출)을 뺀다
WRIST_KEEP_DM = 0.3           # 소매 끝 안쪽으로 남기는 손목 피부 (dm, 3 cm)
NECK_BAND = (1.2, 6.2, 7.6)   # 목 띠 (|x| 한계, y 아래, y 위): 옷이 덮어도 피부를 남긴다
STRIP_NEAR_DM = 0.3          # 뚫림 검사는 남은 피부 띠에서 이 거리 안의 옷 정점만 센다 (dm, 3 cm)
SHOULDER_SMOOTH = 12      # 어깨 띠 가중치를 이웃과 섞는 횟수
BROW_RAISE_DM = 0.2       # 눈 중심에서 눈썹 무게중심까지 높이 (dm, 약 2 cm)
BROW_OFFSET_DM = 0.012    # 눈썹을 피부 법선 방향으로 띄우는 양 (dm, 약 1.2 mm)
BROW_STROKE_V = {1.0: (0.473, 0.590), -1.0: (0.131, 0.258)}  # 눈썹 아틀라스 위·아래 줄기의 v 범위 (x 부호별)
HAIR_VARIANT = "short02"  # 머리 모델 이름 (--hair 와 같게 맞춘다)
MOTION_POSES = ["stand", "walk", "run", "jump_arms"]
MATERIAL_ORDER = ["skin", "eyes", "eyelashes", "teeth", "hair", "outfit", "shoes"]
ALPHA_MATERIALS = {"hair", "eyelashes", "eyes"}
METALLIC = {"skin": 0.0, "hair": 0.0, "eyes": 0.0, "eyelashes": 0.0, "teeth": 0.0, "shoes": 0.0}  # 나머지(옷)는 1.0 유지
ROUGHNESS = {"skin": 0.55, "eyes": 0.15, "eyelashes": 0.5, "teeth": 0.4,
             "hair": 0.5, "outfit": 0.75, "shoes": 0.6}


def find_target_files():
    """target 이름 -> 파일 경로 색인."""
    idx = {}
    for p in sorted((DATA / "targets").rglob("*.target.gz")):
        idx.setdefault(p.name[: -len(".target.gz")], p)
    return idx


def macro_target_list(m):
    """MakeHuman 조합 식으로 (타깃 이름, 가중치) 목록을 만든다. 남성·젊음 조합만 쓴다."""
    assert m["age"] == 0.5, "젊음(0.5) 이외 나이는 이 빌드에서 지원하지 않는다"
    g = float(m["gender"])
    tm = (m["muscle"] - 0.5) / 0.5      # 0 = averagemuscle, 1 = maxmuscle
    tw = (m["weight"] - 0.5) / 0.5      # 0 = averageweight, 1 = maxweight
    th = (m["height"] - 0.5) / 0.5      # 0 = 기본 키, 1 = maxheight
    tp = (m["proportions"] - 0.5) / 0.5  # 0 = 기본 비율, 1 = idealproportions
    assert 0.0 <= min(tm, tw, th, tp) and max(tm, tw, th, tp) <= 1.0, "매크로 값은 0.5~1.0"
    out = [("asian-male-young", float(m["race_asian"]) * g)]
    for mk, mw in (("averagemuscle", 1 - tm), ("maxmuscle", tm)):
        for wk, ww in (("averageweight", 1 - tw), ("maxweight", tw)):
            out.append((f"universal-male-young-{mk}-{wk}", g * mw * ww))
            out.append((f"male-young-{mk}-{wk}-maxheight", mw * ww * th))
            out.append((f"male-young-{mk}-{wk}-idealproportions", mw * ww * tp))
    return [(n, w) for n, w in out if w != 0.0]


def build_body_shape(base, tindex):
    """기본 몸(dm)에 매크로·얼굴·좌우 차이 타깃을 더한다."""
    V = base.v.copy()
    cache = {}
    macro = macro_target_list(MACRO)
    for name, w in macro + list(FACE_TARGETS.items()) + list(ASYM_TARGETS.items()):
        if name not in tindex:
            raise KeyError(f"타깃 없음: {name}")
        if name not in cache:
            cache[name] = G.load_target(tindex[name])
        idx, d = cache[name]
        G.apply_target(V, idx, d, w)
    return V, macro


def dense_from_top4(idx, w, nj):
    """상위 4 가중치 (n,4) 를 (n,nj) 밀집 행렬로 펼친다 (GLB 에 들어가는 값 그대로)."""
    out = np.zeros((len(idx), nj))
    rows = np.repeat(np.arange(len(idx)), idx.shape[1])
    np.add.at(out, (rows, idx.ravel()), w.ravel())
    return out


def occluded_faces(V, BF, reach=2.0, eps=2e-3, chunk=64):
    """몸 안쪽에 묻힌 면을 찾는다: 면 중심에서 바깥 법선으로 쏜 광선이 몸의 다른 면에 막히면 True.

    팔 뿌리는 몸통 안으로 들어가 있어 겨드랑이에 안쪽 면이 생긴다. 그런 면은 옷 뚫림 기준에서 뺀다.
    계산은 팔 뿌리 띠(|x| 0.6~2.6 dm, y 3~6.8 dm)의 면 중심만 검사한다.
    """
    A, B, C = V[BF[:, 0]], V[BF[:, 1]], V[BF[:, 2]]
    e1, e2 = B - A, C - A
    fn = np.cross(e1, e2)
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-18)
    cen = (A + B + C) / 3.0
    band = (np.abs(cen[:, 0]) > 0.6) & (np.abs(cen[:, 0]) < 2.6) & (cen[:, 1] > 3.0) & (cen[:, 1] < 6.8)
    occ = np.zeros(len(BF), dtype=bool)
    cand = np.nonzero(band)[0]
    for s0 in range(0, len(cand), chunk):
        ids = cand[s0:s0 + chunk]
        O = cen[ids] + eps * fn[ids]
        D = fn[ids]
        P = np.cross(D[:, None, :], e2[None, :, :])
        det = np.sum(e1[None] * P, axis=-1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        T = O[:, None, :] - A[None]
        u = np.sum(T * P, axis=-1) * inv
        Q = np.cross(T, e1[None])
        v = np.sum(D[:, None, :] * Q, axis=-1) * inv
        t = np.sum(e2[None] * Q, axis=-1) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6) & (t < reach)
        occ[ids] = hit.any(axis=1)
    return occ


def body_samples(P, BF):
    """몸 표면 샘플: 면마다 꼭짓점·변 중점·무게중심과 면 법선 (몸 메시 감김 방향 = 바깥). 점-면 거리를 근사한다.

    몸 메시는 닫힌 다양체이고 감김 방향이 일관되므로 면 법선을 그대로 쓴다.
    팔 뿌리처럼 몸 안에 겹친 내부 면은 가까운 샘플로 잡힐 수 있다 (남은 문제는 보고서에 적는다).
    """
    A, B, C = P[BF[:, 0]], P[BF[:, 1]], P[BF[:, 2]]
    fn = np.cross(B - A, C - A)
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-18)
    pts = [A, B, C, (A + B) * 0.5, (B + C) * 0.5, (C + A) * 0.5, (A + B + C) / 3.0]
    return np.concatenate(pts), np.tile(fn, (7, 1))


def penetration(clo_pts, S, Sn):
    """옷 정점마다 가장 가까운 몸 표면 샘플 기준 법선 방향 깊이 d (음수 = 몸 안쪽)와 샘플 번호."""
    tree = cKDTree(S)
    _, k = tree.query(clo_pts, k=1)
    d = np.sum((clo_pts - S[k]) * Sn[k], axis=1)
    return d, k


def penetration_map(kinds, parts, base_V, W16_base, BF, J16):
    """자세마다 옷 정점의 최소 깊이를 구한다. 돌려주는 값은 (정점별 최소 깊이, 자세별 뚫린 정점 수)."""
    worst = {p["name"]: np.zeros(len(p["pos"])) for p in parts}
    counts = {k: {} for k in kinds}
    for kind in kinds:
        L = RG.motion_locals16(kind)
        body = RG.lbs_pose(base_V, W16_base, L, J16)
        S, Sn = body_samples(body, BF)
        for p in parts:
            cp = RG.lbs_pose(p["pos"], p["W"], L, J16)
            d, k = penetration(cp, S, Sn)
            near = np.linalg.norm(cp - S[k], axis=1) < STRIP_NEAR_DM
            worst[p["name"]] = np.minimum(worst[p["name"]], np.where(near, d, 0.0))
            bad = (d < -CLEAR_TOL_DM) & near
            counts[kind][p["name"]] = (int(bad.sum()), round(float(d[near].min()) if near.any() else 0.0, 4))
    return worst, counts


def final_clearance(final, res):
    """세분·상위 4 가중치까지 끝난 GLB 기준 옷 뚫림 (dm, 자세별 뚫린 정점 수와 최소 깊이)."""
    base_V, W16_base, BF, J16 = res["Vcut"], res["Wcut"], res["Fcut"], res["J16"]
    out = {}
    for kind in MOTION_POSES:
        L = RG.motion_locals16(kind)
        body = RG.lbs_pose(base_V, W16_base, L, J16)
        S, Sn = body_samples(body, BF)
        out[kind] = {}
        for mat in ("outfit", "shoes", "hair"):
            m = final[mat]
            cp = RG.lbs_pose(m["pos"], dense_from_top4(m["joints"], m["weights"], 16), L, J16)
            d, k = penetration(cp, S, Sn)
            near = np.linalg.norm(cp - S[k], axis=1) < STRIP_NEAR_DM
            out[kind][mat] = (int(((d < -CLEAR_TOL_DM) & near).sum()), round(float(d[near].min()) if near.any() else 0.0, 4))
    return out


def clothes_definitions(hair):
    """맞출 mhclo 목록. mat 은 glTF 재질, sub 은 한 단계 세분 여부."""
    A = ASSETS
    return [
        dict(name="outfit", mat="outfit", mh=A / "clothes/male_casualsuit05/male_casualsuit05.mhclo", sub=True),
        dict(name="shoes", mat="shoes", mh=A / "clothes/shoes05/shoes05.mhclo", sub=False),
        dict(name="hair", mat="hair", mh=A / f"hair/{hair}/{hair}.mhclo", sub=True),
        dict(name="eyes", mat="eyes", mh=A / "eyes/high-poly/high-poly.mhclo", sub=False),
        dict(name="teeth", mat="teeth", mh=A / "teeth/teeth_base/teeth_base.mhclo", sub=False),
        dict(name="eyelashes", mat="eyelashes", mh=A / "eyelashes/eyelashes01/eyelashes01.mhclo", sub=False),
        dict(name="eyebrow", mat="eyelashes", mh=A / "eyebrows/eyebrow001/eyebrow001.mhclo", sub=False),
    ]


def top4_dense(W):
    """가중치를 GLB 와 같이 정점당 상위 4개·합 1 로 맞춘 밀집 행렬 (n,16)."""
    idx, w = RG.top4(W)
    return dense_from_top4(idx, w, W.shape[1])


def smooth_band_weights(W16, V, BF, band, iters=SHOULDER_SMOOTH):
    """어깨 띠 정점의 관절 가중치를 이웃과 섞어 부드럽게 한다 (팔을 올릴 때 늘어나는 모서리를 줄인다)."""
    n = len(V)
    e = np.concatenate([BF[:, [0, 1]], BF[:, [1, 2]], BF[:, [2, 0]]])
    rows = np.concatenate([e[:, 0], e[:, 1]])
    cols = np.concatenate([e[:, 1], e[:, 0]])
    A = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    deg = np.maximum(np.asarray(A.sum(axis=1)).reshape(-1), 1.0)
    W = W16.copy()
    for _ in range(iters):
        avg = (A @ W) / deg[:, None]
        W[band] = 0.5 * W[band] + 0.5 * avg[band]
    return W / np.maximum(W.sum(axis=1, keepdims=True), 1e-12)


def keep_faces(pos, UV, F, FT, W, keep):
    """keep 인 면만 남기고, 더 쓰이지 않는 정점과 UV 를 뺀다. 면 색인은 새 번호로 다시 매긴다."""
    uv_ids, FT2 = np.unique(FT[keep], return_inverse=True)
    v_ids, F2 = np.unique(F[keep], return_inverse=True)
    return pos[v_ids], UV[uv_ids], F2.reshape(-1, 3), FT2.reshape(-1, 3), W[v_ids]


def shoulder_small_pieces(rest, F, S, Sn):
    """어깨 띠(|x|>1.0, y>5.8)에서 몸 표면보다 SHOULDER_DOUT_DM 넘게 솟은 면을 잇고, 면 수가 SHOULDER_PIECE_MAX_FACES 이하인 조각을 고른다.
    돌려주는 값은 (버릴 면 마스크, 조각 목록 [(면 수, 무게중심 [x, y, z])])."""
    _, k = penetration(rest, S, Sn)
    dout = np.sum((rest - S[k]) * Sn[k], axis=1)
    band = (np.abs(rest[:, 0]) > 1.0) & (rest[:, 1] > 5.8)
    sel = np.all(band[F], axis=1) & (np.max(dout[F], axis=1) > SHOULDER_DOUT_DM)
    ids = np.nonzero(sel)[0]
    par = {}

    def root(a):
        while par.setdefault(a, a) != a:
            a = par[a]
        return a

    for fi in ids:
        a, b, c = F[fi]
        for u, v in ((a, b), (b, c)):
            ru, rv = root(u), root(v)
            if ru != rv:
                par[ru] = rv
    pieces = {}
    for fi in ids:
        pieces.setdefault(root(F[fi][0]), []).append(fi)
    drop = np.zeros(len(F), dtype=bool)
    info = []
    for fs in pieces.values():
        if len(fs) <= SHOULDER_PIECE_MAX_FACES:
            drop[fs] = True
            info.append((len(fs), np.round(rest[np.unique(F[fs])].mean(axis=0), 2).tolist()))
    return drop, info


def push_strip_skin(Vb, Fs, clothes_pos, margin=0.01, cap=0.15, passes=5):
    """남은 피부 띠(목·손목) 면 Fs 가 옷 점을 파고들면 옷은 그대로 두고, 뚫린 샘플의 면 꼭짓점을 몸 안쪽(-법선)으로 민다.
    뚫림 검사와 같은 샘플(penetration·body_samples)을 쓴다. 최대 passes 회, 정점당 누적 이동은 cap 이내."""
    V2 = Vb.copy()
    tot = np.zeros(len(Vb))
    nF = len(Fs)
    for _ in range(passes):
        S, Sn = body_samples(V2, Fs)
        d, k = penetration(clothes_pos, S, Sn)
        near = np.linalg.norm(clothes_pos - S[k], axis=1) < STRIP_NEAR_DM
        bad = near & (d < -CLEAR_TOL_DM)
        if not bad.any():
            break
        f = k[bad] % nF
        push = np.zeros(len(Vb))
        np.maximum.at(push, Fs[f].ravel(), np.repeat(-d[bad] + margin, 3))
        N = G.smooth_normals(V2, Fs)
        step = np.minimum(push, cap - tot)
        V2 -= N * step[:, None]
        tot += step
    return V2


def covered_body(Vb_all, nrm_b, outfit_pos, cand):
    """소매가 덮은 몸 정점: 몸 법선 쪽 0.35 dm 안에 옷 정점이 있으면 가려진 것으로 본다 (손목 쪽 피부가 소매 밖으로 나오지 않게)."""
    tree = cKDTree(outfit_pos)
    covered = np.zeros(len(Vb_all), dtype=bool)
    for i in np.nonzero(cand)[0]:
        nb = tree.query_ball_point(Vb_all[i], 0.35)
        if not nb:
            continue
        q = outfit_pos[nb] - Vb_all[i]
        dist = np.linalg.norm(q, axis=1)
        cos = (q @ nrm_b[i]) / np.maximum(dist, 1e-9)
        covered[i] = bool(np.any((cos > 0.8) & (dist > 0.08)))
    return covered


def build_model(hair):
    """형상·골격·옷 맞춤·세분·뚫림 보정을 거쳐 부분 메시 목록을 돌려준다 (단위 dm, 아직 m 로 바꾸지 않음)."""
    tindex = find_target_files()
    base = G.parse_obj(DATA / "3dobjs" / "base.obj")
    sel = base.fg == base.group_names.index("body")
    BF, BFT = base.fv[sel], base.ft[sel]
    V, macro = build_body_shape(base, tindex)

    srig = RG.load_std_rig(DATA / "rigs/standard/rig.default.json",
                           DATA / "rigs/standard/weights.default.json", base, V)
    locals_bind = RG.bind_locals(srig, ARM_OUT_DEG, FINGER_CURL_DEG, ANKLE_X_DM)
    Rb, Pb = RG.fk(srig, locals_bind)
    J16 = np.stack([Pb[srig.index[RG.JOINT_SRC_BONE[j]]] for j in RG.JOINTS])
    W_full = srig.W
    W16_raw, unmapped = RG.joint_weights(W_full, srig)
    Vbind_all = RG.dqs_pose(V, W_full, srig, Rb, Pb)
    # 어깨 띠 가중치 부드럽게 (몸과 옷이 같은 가중치를 쓴다)
    xb, yb = np.abs(Vbind_all[:, 0]), Vbind_all[:, 1]
    band_w = (xb > 1.2) & (xb < 2.6) & (yb > 4.4) & (yb < 6.6)
    W16_base = top4_dense(smooth_band_weights(W16_raw, Vbind_all, BF, band_w))
    occ = occluded_faces(Vbind_all, BF)
    BFr = BF[~occ]

    S_rest, Sn_rest = body_samples(V, BF)
    removed = []
    clo = []
    for d in clothes_definitions(hair):
        mh = G.parse_mhclo(d["mh"])
        o = G.parse_obj(mh.obj_file)
        assert (o.ft >= 0).all(), f"UV 없는 면: {d['name']}"
        rest = G.fit_mhclo(mh, V)
        bind = RG.dqs_pose(rest, G.transfer_mhclo(mh, W_full), srig, Rb, Pb)
        Wc = top4_dense(G.transfer_mhclo(mh, W16_base))
        uv = o.vt.copy()
        if d["name"] == "eyelashes":
            uv[:, 0] *= 0.5                      # 속눈썹은 아틀라스 왼쪽 절반
        elif d["name"] == "eyebrow":
            uv[:, 0] = 0.5 + 0.5 * uv[:, 0]      # 눈썹은 아틀라스 오른쪽 절반
        F_o, FT_o = o.fv, o.ft
        if d["name"] == "outfit":
            # 어깨 위의 작은 조각(견장 끈·플랩·단추·소매 옆 돌출)은 면째 뺀다. 번호 대신 면 수와 무게중심을 기록한다
            drop, pieces = shoulder_small_pieces(rest, o.fv, S_rest, Sn_rest)
            removed += pieces
            bind, uv, F_o, FT_o, Wc = keep_faces(bind, uv, o.fv, o.ft, Wc, ~drop)
        clo.append(dict(d, pos=bind, UV=uv, F=F_o, FT=FT_o, W=Wc, delete=mh.delete_verts))

    # 몸 피부: 옷(겉옷·신발)이 덮은 정점은 전부 지운다. 남기는 곳은 목 띠와 소매 끝 안쪽 WRIST_KEEP_DM 이내 손목 피부다
    outfit_pos = next(c["pos"] for c in clo if c["name"] == "outfit")
    shoes_pos = next(c["pos"] for c in clo if c["name"] == "shoes")
    nrm_b = G.smooth_normals(Vbind_all, BF)
    cov = covered_body(Vbind_all, nrm_b, np.vstack([outfit_pos, shoes_pos]), np.ones(len(Vbind_all), dtype=bool))
    xa, ya = np.abs(Vbind_all[:, 0]), Vbind_all[:, 1]
    cuff = {}
    for s_ in (1.0, -1.0):
        sl = (np.sign(outfit_pos[:, 0]) == s_) & (np.abs(outfit_pos[:, 0]) > 2.4) & (outfit_pos[:, 1] < 3.0)
        cuff[s_] = outfit_pos[sl, 1].min()
    cuff_v = np.where(Vbind_all[:, 0] > 0, cuff[1.0], cuff[-1.0])
    wrist = (xa > 2.0) & (ya > cuff_v - 0.5) & (ya <= cuff_v + WRIST_KEEP_DM)
    neck = (xa < NECK_BAND[0]) & (ya > NECK_BAND[1]) & (ya < NECK_BAND[2])
    del_cov = cov & ~wrist & ~neck
    del_all = np.unique(np.concatenate([c["delete"] for c in clo if c["name"] in ("outfit", "shoes")]
                                       + [np.nonzero(del_cov)[0]]))
    Vb, UVb, Fb, FTb, used = G.cut_body(Vbind_all, base.vt, BF, BFT, del_all)
    # 남은 피부 기준 뚫림 검사용 참조: 삭제된 면과 가려진 면을 뺀 몸 면을 새 번호로 바꾼다
    remap = np.full(len(Vbind_all), -1, dtype=np.int64)
    remap[np.nonzero(used)[0]] = np.arange(int(used.sum()))
    keep_ref = ~np.isin(BFr, del_all).any(axis=1)
    Fref = remap[BFr[keep_ref]]
    strip = (neck | wrist)[used]
    Fstrip = Fref[np.all(strip[Fref], axis=1)]
    Vb = push_strip_skin(Vb, Fstrip, outfit_pos)
    body = dict(name="skin", mat="skin", sub=True, pos=Vb, UV=UVb, F=Fb, FT=FTb, W=W16_base[used])

    # 세분(머리·손·옷) 또는 glTF 정점 형식 변환. 뚫림 보정은 세분된 최종 표면에서 한다.
    parts = []
    for p in [body] + clo:
        if p["sub"]:
            Vf, UVf, Ff, Wf = G.loop_subdivide(p["pos"], p["UV"], p["F"], p["FT"], p["W"])
        else:
            Vf, UVf, Ff, Wf = G.corner_mesh(p["pos"], p["UV"], p["F"], p["FT"], p["W"])
        parts.append(dict(name=p["name"], mat=p["mat"], pos=Vf, UV=UVf, F=Ff, W=top4_dense(Wf)))

    # 눈썹: 세분된 피부 위로 옮긴다 (눈 중심 위 2 cm, 피부에서 1.2 mm 띄움)
    skin_p = next(p for p in parts if p["name"] == "skin")
    eyes_p = next(p for p in parts if p["name"] == "eyes")
    for p in parts:
        if p["name"] == "eyebrow":
            p["pos"], p["UV"] = place_brows(p["pos"], p["UV"], skin_p, eyes_p)
    fit_parts = [p for p in parts if p["name"] in ("outfit", "shoes", "hair")]
    _, clip = penetration_map(MOTION_POSES, fit_parts, Vb, W16_base[used], Fstrip, J16)
    return dict(V=V, macro=macro, srig=srig, J16=J16, parts=parts, fit_parts=fit_parts,
                clip=clip, unmapped=unmapped, removed=removed,
                Vcut=Vb, Wcut=W16_base[used], Fcut=Fstrip, occluded=int(occ.sum()),
                covered=int(del_cov.sum()))


def place_brows(pos, uv, skin, eyes):
    """눈썹을 좌우 따로 눈 중심 위 BROW_RAISE_DM 에 맞춘 뒤, 세분된 피부 삼각형 위 법선 방향 BROW_OFFSET_DM 에 붙인다.
    눈썹 UV 는 아틀라스 눈썹 줄기 두 개 중 하나로 옮긴다 (x>0 은 위 줄기, x<0 은 아래 줄기)."""
    pos = pos.copy()
    for s in (1.0, -1.0):
        m = np.sign(pos[:, 0]) == s
        ec = eyes["pos"][np.sign(eyes["pos"][:, 0]) == s].mean(axis=0)
        pos[m, 1] += ec[1] + BROW_RAISE_DM - pos[m, 1].mean()
    SP, SF = skin["pos"], skin["F"]
    SN = G.smooth_normals(SP, SF)
    _, near = cKDTree(SP).query(pos, k=12)
    VF = sparse.csr_matrix((np.ones(SF.size), (SF.ravel(), np.repeat(np.arange(len(SF)), 3))),
                           shape=(len(SP), len(SF)))
    out = np.empty_like(pos)
    for i, p in enumerate(pos):
        faces = np.unique(VF[near[i]].indices)
        a, b, c = SP[SF[faces, 0]], SP[SF[faces, 1]], SP[SF[faces, 2]]
        nf = np.cross(b - a, c - a)
        nf /= np.linalg.norm(nf, axis=1, keepdims=True) + 1e-18
        dist = np.sum(nf * (p - a), axis=1)
        q = p - dist[:, None] * nf
        v0, v1, v2 = b - a, c - a, q - a
        d00, d01, d11 = np.sum(v0 * v0, 1), np.sum(v0 * v1, 1), np.sum(v1 * v1, 1)
        d20, d21 = np.sum(v2 * v0, 1), np.sum(v2 * v1, 1)
        den = d00 * d11 - d01 * d01
        den = np.where(np.abs(den) < 1e-30, 1e-30, den)
        v = (d11 * d20 - d01 * d21) / den
        w = (d00 * d21 - d01 * d20) / den
        u = 1.0 - v - w
        inside = (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6)
        if inside.any():
            j = np.nonzero(inside)[0][np.argmin(np.abs(dist[inside]))]
            bary = np.array([u[j], v[j], w[j]])
            ids = SF[faces[j]]
            surf = bary @ SP[ids]
            nrm = bary @ SN[ids]
        else:
            surf, nrm = SP[near[i, 0]], SN[near[i, 0]]
        out[i] = surf + BROW_OFFSET_DM * nrm / np.linalg.norm(nrm)
    uv = uv.copy()
    for s, (lo, hi) in BROW_STROKE_V.items():
        m = np.sign(pos[:, 0]) == s
        v = uv[m, 1]
        uv[m, 1] = lo + (v - v.min()) / max(v.max() - v.min(), 1e-9) * (hi - lo)
    return out, uv


def finalize_parts(parts):
    """부분 메시마다 법선·탄젠트를 만들고 재질별로 합친다 (단위 dm)."""
    by_mat = {m: [] for m in MATERIAL_ORDER}
    for p in parts:
        N = G.smooth_normals(p["pos"], p["F"])
        UVg = np.stack([p["UV"][:, 0], 1.0 - p["UV"][:, 1]], axis=1)
        T = G.tangents(p["pos"], UVg, p["F"], N)
        by_mat[p["mat"]].append((p["pos"], N, T, UVg, p["F"], p["W"]))
    out = {}
    for mat in MATERIAL_ORDER:
        chunks = by_mat[mat]
        if not chunks:
            continue
        pos, nrm, tan, uv, fs, ws = [], [], [], [], [], []
        off = 0
        for P, N, T, UVg, F, W in chunks:
            pos.append(P); nrm.append(N); tan.append(T); uv.append(UVg); fs.append(F + off); ws.append(W)
            off += len(P)
        W = np.concatenate(ws)
        idx, w4 = RG.top4(W)
        out[mat] = dict(pos=np.concatenate(pos), nrm=np.concatenate(nrm), tan=np.concatenate(tan),
                        uv=np.concatenate(uv), idx=np.concatenate(fs), joints=idx, weights=w4, W=W)
    return out


def to_meters(final, J16):
    """dm -> m 로 바꾸고, 두 발바닥 가운데를 원점으로, 신발 포함 키를 TARGET_HEIGHT_M 로 맞춘다."""
    allp = np.concatenate([m["pos"] for m in final.values()]) * 0.1
    ymin, ymax = allp[:, 1].min(), allp[:, 1].max()
    k = TARGET_HEIGHT_M / (ymax - ymin)
    sole = final["shoes"]["pos"]
    bottom = sole[sole[:, 1] * 0.1 < ymin + 0.02]  # 신발 바닥 2 cm 안의 정점
    origin = np.array([bottom[:, 0].mean() * 0.1, ymin, bottom[:, 2].mean() * 0.1])
    for m in final.values():
        m["pos"] = (m["pos"] * 0.1 - origin) * k
    Jm = (J16 * 0.1 - origin) * k
    return Jm, k, origin


def texture_sources(hair):
    """재질별 원본 자료 (diffuse, normal, ao, 알파 필요 여부)."""
    A = ASSETS
    return {
        "skin": (A / "skins/young_asian_male/young_lightskinned_male_diffuse3.png", None, None, False),
        "eyes": (A / "eyes/materials/brown_eye.png", None, None, True),
        "eyelashes": (A / "eyelashes/eyelashes01/eyelashes01.png", None, None, True),
        "teeth": (A / "teeth/teeth_base/teeth.png", None, None, False),
        "hair": (A / f"hair/{hair}/{hair}_diffuse.png",
                 A / f"hair/{hair}/{hair}_normal.png" if (A / f"hair/{hair}/{hair}_normal.png").exists() else None,
                 None, True),
        "outfit": (A / "clothes/male_casualsuit05/male_casualsuit05_diffuse.png",
                   A / "clothes/male_casualsuit05/male_casualsuit05_normal.png",
                   A / "clothes/male_casualsuit05/male_casualsuit05_ao.png", False),
        "shoes": (A / "clothes/shoes05/shoes05_diffuse.png", None, None, False),
    }


def _encode(im):
    buf = io.BytesIO()
    if im.mode == "RGBA":
        im.save(buf, format="PNG")
        return buf.getvalue(), "image/png"
    im.convert("RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue(), "image/jpeg"


def _load_tex(kind, mat, fallback):
    """tex 폴더의 H2 결과 한 장 (png 우선, 없으면 jpg). 없으면 fallback 원본 경로 (있으면)."""
    for ext in ("png", "jpg"):
        p = TEX_DIR / f"{mat}_{kind}.{ext}"
        if p.exists():
            return Image.open(io.BytesIO(p.read_bytes())), "H2"
    if fallback is not None and Path(fallback).exists():
        return Image.open(fallback), "원본"
    return None, None


def _fit(im, size, keep_alpha):
    """정사각 size 로 맞춘다. 알파는 원하면 유지한다."""
    if im is None:
        return None
    im = im.convert("RGBA" if keep_alpha else "RGB").resize(size, Image.LANCZOS)
    return im


def _normal_strength(im, s):
    """법선 맵의 XY 세기를 s 배로 한다 (Z 는 그대로). 1 이면 원본."""
    a = np.asarray(im.convert("RGB")).astype(np.float32) / 255.0
    a[..., :2] = 0.5 + (a[..., :2] - 0.5) * s
    return Image.fromarray(np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8), "RGB")


def _orm(ao_im, size, mat):
    """ORM: R=AO, G=거칠기, B=금속성 (0). AO 가 없으면 1."""
    a = ao_im.convert("L") if ao_im is not None else Image.new("L", size, 255)
    g = Image.new("L", size, int(round(ROUGHNESS[mat] * 255)))
    b = Image.new("L", size, 0)
    return Image.merge("RGB", (a, g, b))


def eyelash_images():
    """속눈썹과 눈썹을 한 아틀라스 (왼쪽 속눈썹, 오른쪽 눈썹). 두 칸 모두 TEX_SIZE 정사각."""
    S = (TEX_SIZE, TEX_SIZE)
    A = ASSETS
    lash, s1 = _load_tex("base", "eyelashes", A / "eyelashes/eyelashes01/eyelashes01.png")
    brow, s2 = _load_tex("base", "eyebrows", A / "eyebrows/eyebrow001/eyebrow001.png")
    ln, _ = _load_tex("normal", "eyelashes", None)
    lo, _ = _load_tex("orm", "eyelashes", None)
    lash = _fit(lash, S, True)
    brow = _fit(brow, S, True)
    base = Image.new("RGBA", (2 * S[0], S[1]))
    base.paste(lash, (0, 0))
    base.paste(brow, (S[0], 0))
    nrm = _fit(ln, S, False) if ln is not None else Image.new("RGB", S, (128, 128, 255))
    nrm_atlas = Image.new("RGB", (2 * S[0], S[1]))
    nrm_atlas.paste(nrm, (0, 0))
    nrm_atlas.paste(nrm, (S[0], 0))
    ao = _fit(lo, S, False) if lo is not None else None
    orm_one = _orm(ao, S, "eyelashes")
    orm_atlas = Image.new("RGB", (2 * S[0], S[1]))
    orm_atlas.paste(orm_one, (0, 0))
    orm_atlas.paste(orm_one, (S[0], 0))
    src = f"속눈썹 {s1 or '기본'}, 눈썹 {s2 or '기본'}"
    return {"base": _encode(base), "normal": _encode(nrm_atlas), "orm": _encode(orm_atlas)}, True, src


def material_images(mat, src):
    """재질 텍스처 세 장 (모두 TEX_SIZE 정사각). H2 결과가 있으면 그것, 없으면 원본 자료로 만든다."""
    if mat == "eyelashes":
        return eyelash_images()
    diffuse, normal, ao, alpha_wanted = src
    prefix = mat
    if mat == "hair" and HAIR_VARIANT == "short04" and any(TEX_DIR.glob("hair04_base.*")):
        prefix = "hair04"  # short04 전용 H2 결과가 있으면 그것을 쓴다
    S = (TEX_SIZES.get(mat, TEX_SIZE),) * 2
    bim, bsrc = _load_tex("base", prefix, diffuse)
    if bim is None:
        raise FileNotFoundError(f"기본 텍스처 없음: {mat}")
    has_alpha = "A" in bim.mode or "transparency" in bim.info
    keep = bool(has_alpha and alpha_wanted)
    base_im = _fit(bim, S, keep)
    nim, nsrc = _load_tex("normal", prefix, normal)
    if nim is None:
        nim, nsrc = Image.new("RGB", S, (128, 128, 255)), "평평"
    nim = _normal_strength(_fit(nim, S, False), NORMAL_STRENGTH)
    oim, osrc = _load_tex("orm", prefix, ao)
    orm_im = _orm(_fit(oim, S, False) if oim is not None else None, S, mat) if oim is None else _fit(oim, S, False)
    src_note = {"base": bsrc, "normal": nsrc, "orm": osrc or "기본"}
    alpha = bool(keep and mat in ALPHA_MATERIALS)
    return {"base": _encode(base_im), "normal": _encode(nim), "orm": _encode(orm_im)}, alpha, src_note


def write_glb(final, Jm, textures, out_path):
    """GLB 를 쓴다. 재질 7개 프리미티브, 뼈 16개, inverseBindMatrices, 탄젠트."""
    gb = GW.GlbBuilder()
    samp = gb.add_sampler()

    def tex(data_mime, name):
        data, mime = data_mime
        return gb.add_texture(gb.add_image(data, mime, name), samp)

    for mi, mat in enumerate(MATERIAL_ORDER):
        tx = textures[mat]
        tb = tex(tx["base"], f"{mat}_base")
        tn = tex(tx["normal"], f"{mat}_normal")
        to = tex(tx["orm"], f"{mat}_orm")
        m = {
            "name": mat,
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": tb},
                "metallicRoughnessTexture": {"index": to},
                "metallicFactor": METALLIC.get(mat, 1.0),
                "roughnessFactor": 1.0,
            },
            "normalTexture": {"index": tn},
            "occlusionTexture": {"index": to},
            "doubleSided": False,
        }
        if tx["alpha"]:
            m["alphaMode"] = "MASK"
            m["alphaCutoff"] = 0.5
        gb.add_material(m)

    joint_nodes = []
    for j, name in enumerate(RG.JOINTS):
        par = RG.JOINT_PARENT.get(name)
        t = Jm[j] - (Jm[RG.JOINT_INDEX[par]] if par else 0.0)
        joint_nodes.append(gb.add_node({"name": name, "translation": [float(x) for x in t]}))
    for j, name in enumerate(RG.JOINTS):
        par = RG.JOINT_PARENT.get(name)
        if par:
            gb.gltf["nodes"][RG.JOINT_INDEX[par]].setdefault("children", []).append(joint_nodes[j])
    M = np.tile(np.eye(4), (16, 1, 1))
    M[:, :3, 3] = -Jm
    ibm = np.transpose(M, (0, 2, 1)).reshape(16, 16).astype(np.float32)
    ibm_acc = gb.add_accessor(ibm, "MAT4")
    gb.gltf["skins"] = [{"joints": joint_nodes, "inverseBindMatrices": ibm_acc, "skeleton": joint_nodes[0]}]

    prims = []
    for mi, mat in enumerate(MATERIAL_ORDER):
        if mat not in final:
            continue
        m = final[mat]
        prim = GW.make_primitive(gb, m["pos"], m["nrm"], m["uv"], m["idx"], material=mi,
                                 joints=m["joints"], weights=m["weights"])
        prim["attributes"]["TANGENT"] = gb.add_accessor(m["tan"].astype(np.float32), "VEC4", target=34962)
        prims.append(prim)
    mesh_i = gb.add_mesh(prims, "hero")
    mesh_node = gb.add_node({"name": "hero", "mesh": mesh_i, "skin": 0})
    gb.gltf["scenes"][0]["nodes"] = [joint_nodes[0], mesh_node]
    data = gb.build()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)
    return data


def main():
    global HAIR_VARIANT, TEX_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--hair", choices=["short02", "short04"], default="short02")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--tex", default=str(TEX_DIR), help="H2 텍스처 폴더 (고정된 복사본을 주면 같은 결과가 나온다)")
    args = ap.parse_args()

    HAIR_VARIANT = args.hair
    TEX_DIR = Path(args.tex)
    h2 = hashlib.sha256()
    for f in sorted(TEX_DIR.glob("*_*.*")):
        h2.update(f.name.encode() + f.read_bytes())
    print("H2 텍스처 묶음 sha256", h2.hexdigest()[:16], "폴더", TEX_DIR)
    res = build_model(args.hair)
    final = finalize_parts(res["parts"])
    clip_final = final_clearance(final, res)
    Jm, k, origin = to_meters(final, res["J16"])
    srcs = texture_sources(args.hair)
    textures, notes = {}, {}
    for mat in MATERIAL_ORDER:
        images, alpha, note = material_images(mat, srcs[mat])
        textures[mat] = dict(base=images["base"], normal=images["normal"], orm=images["orm"], alpha=alpha)
        notes[mat] = note
    data = write_glb(final, Jm, textures, Path(args.out))

    # 보고: 관절, 재질, 크기, 삼각형, 뚫림, 텍스처 출처
    print("관절 16:", " ".join(RG.JOINTS))
    print(f"매크로 타깃 {len(res['macro'])}개: " + ", ".join(f"{n}={w:.3f}" for n, w in res["macro"]))
    print(f"미대응 표준 뼈 {len(res['unmapped'])}개 (버림): {' '.join(res['unmapped'][:12])}")
    tot_tris = 0
    for mat in MATERIAL_ORDER:
        if mat not in final:
            continue
        m = final[mat]
        tris = len(m["idx"])
        tot_tris += tris
        print(f"재질 {mat:9s} 정점 {len(m['pos']):6d} 삼각형 {tris:6d} 텍스처 {notes[mat]} 알파 {textures[mat]['alpha']}")
    allp = np.concatenate([m["pos"] for m in final.values()])
    print(f"삼각형 합계 {tot_tris} (상한 120000)")
    print(f"키 {allp[:, 1].max() - allp[:, 1].min():.4f} m, bbox min {np.round(allp.min(0), 4).tolist()} max {np.round(allp.max(0), 4).tolist()}")
    print(f"발 원점 x,z 보정 {np.round(origin, 4).tolist()}, 축척 {k:.5f}")
    wsum = np.abs(np.concatenate([m["weights"] for m in final.values()]).sum(1) - 1.0).max()
    print(f"가중치 합 오차 최대 {wsum:.2e}, 정점당 최대 4개")
    for title, src in (("옷 뚫림 (세분 전, 남은 피부 기준)", res["clip"]),
                       ("옷 뚫림 최종 (세분·상위4 가중치 후, GLB 기준)", clip_final)):
        print(f"{title} (자세: {{재질: (뚫린 정점 수, 최소 깊이 dm)}}):")
        for kind, v in src.items():
            print(" ", kind, v)
    print("GLB 바이트", len(data), "MB", round(len(data) / 1e6, 2), "sha256", hashlib.sha256(data).hexdigest())
    print("출력", args.out)


if __name__ == "__main__":
    main()
