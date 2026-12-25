# 스킨: young_asian_male diffuse에서 굽은 그늘을 줄이고 모공·잔주름 노멀과 부위별 거칠기를 만든다.
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

import tex_common as C


NAME = "skin"
SKIN_DIR = C.ASSETS / "skins" / "young_asian_male"
F_DIFF = SKIN_DIR / "young_lightskinned_male_diffuse3.png"
BASE_OBJ = C.HERO / "packs" / "mpfb" / "data" / "3dobjs" / "base.obj"
HAIR_OBJ = C.ASSETS / "hair" / "short02" / "short02.obj"
BLEED_PX = 16

SEED = 20261225
# 얼굴 UV 는 원본에서 90도 돌아가 있다. 이 상자만 세로로 세워서 쓴다.
FX0, FY0, FX1, FY1 = 1280, 350, 2048, 1560
# base 머리 정점에서 머리카락 메시까지의 거리가 이보다 작으면 두피가 덮인 것으로 본다 (base 단위)
SCALP_DIST = 0.8


def _nconv(vals, valid, sigma):
    """유효한 픽셀의 평균으로 빈 곳을 채운다 (정규화 합성곱, 3채널)."""
    num = np.stack([C.blur(vals[..., c] * valid, sigma) for c in range(3)], axis=-1)
    den = C.blur(valid.astype(np.float32), sigma)[..., None] + 1e-6
    return num / den


def _ellipse(xx, yy, cx, cy, rx, ry, feather=0.2):
    d = 1.0 - ((xx - cx) / rx) ** 2 - ((yy - cy) / ry) ** 2
    return C.smoothstep(-feather, feather, d).astype(np.float32)


def _up_to_full(mask_u):
    out = np.zeros((2048, 2048), dtype=np.float32)
    out[FY0:FY1, FX0:FX1] = np.rot90(mask_u, 1)
    return out


def _read_mesh(obj_path):
    V, VT, F = [], [], []
    with open(obj_path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                a = line.split()
                V.append((float(a[1]), float(a[2]), float(a[3])))
            elif line.startswith("vt "):
                a = line.split()
                VT.append((float(a[1]), float(a[2])))
            elif line.startswith("f "):
                ids = []
                for tok in line.split()[1:]:
                    p = tok.split("/")
                    ids.append((int(p[0]) - 1, int(p[1]) - 1 if len(p) > 1 and p[1] else -1))
                if len(ids) >= 3 and all(t >= 0 for _, t in ids):
                    F.append(ids)
    return np.asarray(V, dtype=np.float32), np.asarray(VT, dtype=np.float32), F


def _scalp_mask(H, W):
    """머리카락 메시가 덮는 base 머리 면을 스킨 UV에 구운 부드러운 마스크."""
    V, vts, F = _read_mesh(BASE_OBJ)
    hair_v, _, _ = _read_mesh(HAIR_OBJ)
    d, _ = cKDTree(hair_v).query(V)
    cov = d < SCALP_DIST
    # 정수리 위쪽은 머리카락 메시에 구멍이 있어도 두피로 둔다
    cov |= V[:, 1] > 7.6
    # 이마와 얼굴 앞쪽은 머리카락이 덮어도 피부로 둔다 (검은 얼룩이 내려오지 않게)
    cov &= ~((V[:, 2] > 0.9) & (V[:, 1] < 7.55))
    polys, polys_lo = [], []
    for f in F:
        if all(cov[v] for v, _ in f):
            vi = [v for v, _ in f]
            ym = float(V[vi, 1].mean())
            xm = float(np.abs(V[vi, 0]).mean())
            # 귀(옆면, 턱선 가까이)는 피부색으로 둔다
            if xm > 0.65 and ym < 7.5:
                continue
            uv = vts[[t for _, t in f]]
            pts = np.stack([uv[:, 0] * W, (1.0 - uv[:, 1]) * H], axis=1)
            pp = np.round(pts).astype(np.int32)
            # 이마 쪽 머리선 근처는 옅게 (짧은 머리카락 그늘)
            (polys if ym >= 7.7 else polys_lo).append(pp)
    m = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(m, polys + polys_lo, 1)
    m_hi = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(m_hi, polys, 1)
    # 머리 섬 밖에 흩어진 작은 조각(다른 UV 섬에 닿은 면)은 버린다
    n, lbl, st, cen = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros(n, dtype=bool)
    # 머리 섬 근처(세로 위치 250~1650)에 있는 조각만 남긴다
    keep[1:] = (st[1:, cv2.CC_STAT_AREA] >= 200) & (cen[1:, 1] > 250) & (cen[1:, 1] < 1650)
    m = keep[lbl].astype(np.uint8)
    # 면과 면 사이의 틈(정수리·뒤통수 이음매)을 메운다
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)).astype(np.float32)
    wgt = np.where(m_hi > 0, 1.0, 0.4).astype(np.float32)  # 머리선 근처(이마 쪽)는 0.4
    print("skin: scalp faces", len(polys), "of", len(F), "islands kept", int(keep.sum()))
    # 머리카락 끝처럼 옅어지도록 경계를 넓게 흐린다
    # 경계에 짧은 머리카락 결을 섞어 다각형 모양이 드러나지 않게 한다
    soft = C.blur(m, 16.0)
    edge = 4.0 * soft * (1.0 - soft)  # 이진 마스크의 경계에서만 값이 커진다
    noise = C.spectral_noise(H, W, SEED + 41, 0.04, 0.02)
    wgt_s = C.blur(wgt, 14.0)  # 강도 경계도 흐려서 다각형 톱니가 보이지 않게 한다
    return np.clip((soft + 0.10 * noise * edge) * wgt_s, 0.0, 1.0)


def build() -> list:
    C.ensure_dirs()
    diff = C.to_f32(C.load_rgb(F_DIFF))
    H, W = diff.shape[:2]
    lum = C.luma(diff)

    # ---- 1) diffuse 에 이미 구워진 강한 그늘을 줄인다 (저주파 휘도 압축) ----
    low = C.blur(lum, 48.0)
    med = float(np.median(low))
    gain = np.clip(med / (low + 1e-6), 0.55, 2.2) ** 0.42
    base = np.clip(diff * gain[..., None], 0.0, 1.0)

    # 얼굴 상자 (원본 좌표) -> 세운 얼굴 배열 (768 x 1210)
    u = np.rot90(base[FY0:FY1, FX0:FX1], 3).copy()
    uw, uh = u.shape[1], u.shape[0]
    yy, xx = np.mgrid[0:uh, 0:uw].astype(np.float32)
    ul = C.luma(u)

    # 부위 마스크 (세운 얼굴 좌표). 경계는 부드럽게.
    m_forehead = _ellipse(xx, yy, 555, 350, 215, 62)
    m_nose = _ellipse(xx, yy, 500, 498, 56, 72)
    m_cheek_l = _ellipse(xx, yy, 372, 520, 95, 82)
    m_cheek_r = _ellipse(xx, yy, 640, 520, 95, 82)
    m_lips = _ellipse(xx, yy, 500, 588, 62, 42)
    m_chin = _ellipse(xx, yy, 500, 682, 125, 78)
    m_eyes = np.maximum(_ellipse(xx, yy, 428, 432, 74, 44), _ellipse(xx, yy, 585, 432, 74, 44))
    m_face_geo = _ellipse(xx, yy, 505, 520, 300, 290)
    # 밝은 피부만: 눈·눈썹·머리카락은 뺀다
    m_skin = C.smoothstep(0.45, 0.58, ul)
    m_face = m_face_geo * m_skin
    m_cheeks = np.maximum(m_cheek_l, m_cheek_r) * m_face
    m_forehead = m_forehead * m_face
    m_nose = m_nose * m_face
    m_lips = m_lips * m_face
    m_chin = m_chin * m_face
    m_eyes = m_eyes * m_face

    # ---- 2) 두피: 머리카락 메시가 덮는 면만 짙게 칠한다 ----
    scalp = _scalp_mask(H, W)
    # 노란 얼룩: 턱·볼의 색차(크로마)를 낮은 주파수로 고르게 하고, 초록을 조금 빼 노란 기를 줄인다
    # 피부 영역 안에서만 크로마를 부드럽게 골라 붉은 얼룩을 줄인다 (입술은 제외)
    skin_w = C.smoothstep(0.02, 0.10, C.blur(lum, 4.0)).astype(np.float32)
    lips_full = _up_to_full(m_lips)
    eyes_full = _up_to_full(m_eyes)
    mf = _up_to_full(m_face)
    L = C.luma(base)
    chroma = base - L[..., None]
    den = C.blur(skin_w, 14.0)[..., None] + 1e-6
    chroma_s = np.stack([C.blur(chroma[..., c] * skin_w, 14.0) for c in range(3)], axis=-1) / den
    wsm = (skin_w * (1.0 - lips_full))[..., None] * 0.6 + (mf * (1.0 - lips_full))[..., None] * 0.15
    chroma = chroma * (1.0 - wsm) + chroma_s * wsm
    base = np.clip(L[..., None] + chroma, 0.0, 1.0)
    # 붉은 점 얼룩: 주변보다 특히 붉은 점을 찾아 주변 피부색으로 채운다 (입술 제외)
    rd = base[..., 0] - base[..., 1]
    valid_s = (skin_w > 0.5) & (lips_full < 0.05)
    rd_loc = C.blur(rd * valid_s, 14.0) / (C.blur(valid_s.astype(np.float32), 14.0) + 1e-6)
    L_loc = C.blur(L * valid_s, 14.0) / (C.blur(valid_s.astype(np.float32), 14.0) + 1e-6)
    spot = ((rd - rd_loc > 0.03) & (L_loc - L > 0.07)) & valid_s
    spot = cv2.dilate(spot.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & valid_s
    fill = _nconv(base, valid_s & ~spot, 6.0)
    base = np.where(spot[..., None], fill, base)
    print("skin: red spot px", int(spot.sum()))
    # 자연스러운 피부색: 얼굴 평균을 목표 sRGB 약 (222, 181, 148)에 맞추되 보정은 ±8% 이내
    face_ok = (mf > 0.8) & (lips_full < 0.2) & (eyes_full < 0.2)
    fmean = base[face_ok].mean(axis=0) + 1e-6
    gain = np.clip(np.array([222, 181, 148], np.float32) / 255.0 / fmean, 0.92, 1.08)
    base = np.clip(base * (1.0 + (gain - 1.0)[None, None, :] * skin_w[..., None]), 0.0, 1.0)
    # 눈꺼풀과 눈 밑의 붉은 기를 줄인다
    # 눈 둘레는 채도만 살짝 낮춘다 (초록빛이 뜨지 않게 색 비율은 그대로)
    gray_e = C.luma(base)[..., None]
    base = gray_e + (base - gray_e) * (1.0 - 0.10 * eyes_full * skin_w)[..., None]
    print("skin: face mean sRGB before", (fmean * 255).round().astype(int).tolist(), "gain", gain.round(3).tolist())
    scalp_tint = np.array([0.07, 0.05, 0.04], dtype=np.float32)
    base = base * (1.0 - 0.9 * scalp[..., None]) + scalp_tint[None, None, :] * (0.9 * scalp[..., None])

    # ---- 3) 면도 자국: 턱·윗입술에 아주 옅은 짧은 점자국 ----
    rng = np.random.default_rng(SEED + 31)
    stub = (rng.random((uh, uw)) < 0.006).astype(np.float32)
    stub = C.blur(stub, 0.65)
    stub = np.clip(stub / (stub.max() + 1e-6) * 1.8, 0.0, 1.0)
    m_stub_zone = np.clip(m_chin + 0.7 * _ellipse(xx, yy, 500, 540, 58, 20), 0, 1)
    stub_w = stub * m_stub_zone * m_face
    stub_full = _up_to_full(stub_w)
    base = base * (1.0 - 0.03 * stub_full[..., None])

    # ---- 4) 노멀용 높이맵 ----
    # 모공: 불규칙한 작은 알갱이 (무작위 점을 흐려서 만든다. 격자 무늬 없음)
    rng_p = np.random.default_rng(SEED + 11)
    dots = (rng_p.random((H, W)) < 0.010).astype(np.float32) * rng_p.random((H, W)).astype(np.float32)
    pore = C.blur(dots, 0.8)
    pore = np.clip(pore / (np.percentile(pore, 99.5) + 1e-9), 0.0, 1.0)

    # 얼굴 전역의 미세 거칠기 (등방)
    iso = C.spectral_noise(H, W, SEED + 4, 0.19, 0.09)

    # 잔주름은 이마, 눈가, 입술, 손마디에서만 아주 약하게 (방향성 빗금 없음)
    w_forehead = _up_to_full(m_forehead)
    w_eyes = _up_to_full(m_eyes)
    w_lips = _up_to_full(m_lips)
    w_face = _up_to_full(m_face)
    wr_forehead = C.spectral_noise(H, W, SEED + 5, 0.050, 0.030, angle_deg=0.0, anisotropy=2.0)
    wr_eyes = C.spectral_noise(H, W, SEED + 6, 0.090, 0.040, angle_deg=0.0, anisotropy=1.0)
    wr_lips = C.spectral_noise(H, W, SEED + 7, 0.070, 0.030, angle_deg=90.0, anisotropy=2.5)

    # 손마디: 손 상자 안의 피부만, 가장자리를 넓게 흐려 사각형 경계를 없앤다
    hw = np.zeros((H, W), dtype=np.float32)
    hw[1640:2048, 20:430] = 1.0
    hw[1600:2048, 840:1240] = 1.0
    hw = C.blur(hw, 24.0) * C.smoothstep(0.15, 0.35, C.blur(lum, 6.0))
    wr_hand = C.spectral_noise(H, W, SEED + 9, 0.060, 0.030, angle_deg=25.0, anisotropy=4.0)

    # diffuse 에서 뽑은 낮은 세기의 굴곡 (저주파를 뺀 밝기)
    hp = lum - C.blur(lum, 7.0)
    hp = C.blur(hp, 0.8)

    hgt = np.zeros((H, W), dtype=np.float32)
    # 노멀은 1 m에서 매끈하고 가까이서만 보이도록 약하게 (모공은 2~4 px 알갱이, 세기 1/5)
    hgt += 0.03 * iso
    hgt -= 0.11 * pore
    hgt += 0.06 * wr_forehead * w_forehead
    hgt += 0.05 * wr_eyes * w_eyes
    hgt += 0.05 * wr_lips * w_lips
    hgt += 0.08 * wr_hand * hw
    hgt += 0.3 * hp

    nrm = C.height_to_normal(hgt, 1.0)
    nout = C.encode_normal(nrm)

    # ---- 5) 거칠기: 기본 0.47 한 값에서 시작해 부위만 조금 다르게 (사각형 경계 없음) ----
    rough = np.full((H, W), 0.47, dtype=np.float32)

    def blend(arr, w, val):
        return arr * (1.0 - w) + val * w

    rough = blend(rough, w_face, 0.455)
    rough = blend(rough, _up_to_full(m_cheeks) * 0.9, 0.455)
    rough = blend(rough, _up_to_full(m_forehead) * 0.95, 0.365)
    rough = blend(rough, _up_to_full(m_nose) * 0.95, 0.335)
    rough = blend(rough, w_lips, 0.265)
    rough = blend(rough, _up_to_full(m_chin), 0.47)
    rough = blend(rough, scalp, 0.62)
    rough = np.clip(rough + 0.010 * iso - 0.04 * pore, 0.20, 0.72)

    # ---- 6) AO: 미세 요철의 cavity만 아주 약하게 ----
    ao = np.clip(1.0 - 0.18 * pore - 0.02 * np.clip(iso, 0, None), 0.0, 1.0)

    # ---- 7) 섬 바깥 16 px 까지 가까운 피부 값으로 채운다 (밉맵 테두리 방지) ----
    skin_m = C.blur(lum, 4.0) > 0.08
    base = C.bleed(base, skin_m, BLEED_PX, np.zeros(3, dtype=np.float32))
    nout = C.bleed(nout.astype(np.float32), skin_m, BLEED_PX, np.array([128, 128, 255], dtype=np.float32))
    ao = C.bleed(ao, skin_m, BLEED_PX, 1.0)
    rough = C.bleed(rough, skin_m, BLEED_PX, 0.47)

    orm = np.zeros((H, W, 3), dtype=np.float32)
    orm[..., 0] = ao
    orm[..., 1] = rough
    orm[..., 2] = 0.0
    base8 = np.round(np.clip(base, 0, 1) * 255.0).astype(np.uint8)
    orm8 = np.round(orm * 255.0).astype(np.uint8)
    nout8 = np.clip(np.round(nout), 0, 255).astype(np.uint8)

    C.save_jpg(C.TEX / "skin_base.jpg", base8, quality=90, subsampling=2)
    C.save_jpg(C.TEX / "skin_normal.jpg", nout8, quality=80, subsampling=0)
    C.save_jpg(C.TEX / "skin_orm.jpg", orm8, quality=90, subsampling=0)

    # ---- 8) 비교 그림 ----
    orig8 = np.round(diff * 255.0).astype(np.uint8)
    o = cv2.resize(orig8, (600, 600), interpolation=cv2.INTER_AREA)
    r = cv2.resize(base8, (600, 600), interpolation=cv2.INTER_AREA)
    uo = np.rot90(orig8[FY0:FY1, FX0:FX1], 3)
    ur = np.rot90(base8[FY0:FY1, FX0:FX1], 3)
    un = np.rot90(nout8[FY0:FY1, FX0:FX1], 3)
    scalp8 = (scalp * 255).astype(np.uint8)
    rows = [
        ("전체: 원본 diffuse 대 결과 base", [("원본", o, 600), ("결과 base", r, 600)]),
        ("얼굴 100% (세워서, 400x400)", [("원본", uo[310:710, 380:780], 400), ("결과", ur[310:710, 380:780], 400)]),
        ("손등 100% (400x400)", [("원본", orig8[1640:2040, 20:420], 400), ("결과", base8[1640:2040, 20:420], 400)]),
        ("두피(머리카락 덮힘) 100%: 원본 대 결과 (400x400)", [("원본", orig8[300:700, 1280:1680], 400), ("결과", base8[300:700, 1280:1680], 400)]),
        ("보조: 얼굴 normal 100% · 거칠기 전체", [
            ("결과 normal", un[310:710, 380:780], 400),
            ("거칠기", cv2.resize(orm8[..., 1], (600, 600), interpolation=cv2.INTER_AREA), 400),
        ]),
    ]
    C.write_preview(C.PREVIEW / "tex_skin.png", "skin: 스킨 텍스처 비교", rows)

    print("skin: normal xy rms", float(np.sqrt(nrm[..., 0] ** 2 + nrm[..., 1] ** 2).mean()).__round__(4))
    print("skin: rough min/max", int(orm8[..., 1].min()), int(orm8[..., 1].max()), "face med", float(np.median(rough[w_face > .5])))
    return ["skin_base.jpg", "skin_normal.jpg", "skin_orm.jpg"]


if __name__ == "__main__":
    build()
