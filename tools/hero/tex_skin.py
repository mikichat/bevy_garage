# 스킨: young_asian_male diffuse에서 굽은 그늘을 줄이고 모공·잔주름 노멀과 부위별 거칠기를 만든다.
from __future__ import annotations

import cv2
import numpy as np

import tex_common as C


NAME = "skin"
SKIN_DIR = C.ASSETS / "skins" / "young_asian_male"
F_DIFF = SKIN_DIR / "young_lightskinned_male_diffuse3.png"

SEED = 20261225
# 얼굴 UV 는 원본에서 90도 돌아가 있다. 이 상자만 세로로 세워서 쓴다.
FX0, FY0, FX1, FY1 = 1280, 350, 2048, 1560


def _ellipse(xx, yy, cx, cy, rx, ry, feather=0.2):
    d = 1.0 - ((xx - cx) / rx) ** 2 - ((yy - cy) / ry) ** 2
    return C.smoothstep(-feather, feather, d).astype(np.float32)


def _up_to_full(mask_u):
    out = np.zeros((2048, 2048), dtype=np.float32)
    out[FY0:FY1, FX0:FX1] = np.rot90(mask_u, 1)
    return out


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
    m_face_geo = _ellipse(xx, yy, 505, 520, 300, 290)
    # 밝은 피부만: 눈·눈썹·머리카락은 뺀다
    m_skin = C.smoothstep(0.45, 0.58, ul)
    m_face = m_face_geo * m_skin
    m_cheeks = np.maximum(m_cheek_l, m_cheek_r) * m_face
    m_forehead = m_forehead * m_face
    m_nose = m_nose * m_face
    m_lips = m_lips * m_face
    m_chin = m_chin * m_face

    # ---- 2) 두피: 머리카락이 덮은 어두운 영역을 찾아 짙게 칠한다 ----
    # (밝기 문턱만 쓰면 모발이 섞인 중간 밝기에서 거의 발동하지 않는다)
    lb = C.blur(ul, 12.0)
    m_scalp = 1.0 - C.smoothstep(0.50, 0.60, lb)
    eye_l = _ellipse(xx, yy, 428, 432, 46, 22)
    eye_r = _ellipse(xx, yy, 585, 432, 46, 22)
    lips_geo = _ellipse(xx, yy, 500, 588, 70, 50)
    m_scalp = np.clip(m_scalp * (1.0 - lips_geo) * (1.0 - np.maximum(eye_l, eye_r)), 0.0, 1.0).astype(np.float32)
    scalp_tint = np.array([0.16, 0.11, 0.075], dtype=np.float32)
    u = u * (1.0 - 0.78 * m_scalp[..., None]) + scalp_tint[None, None, :] * (0.30 * m_scalp[..., None])

    # ---- 3) 면도 자국: 턱·윗입술에 아주 옅은 짧은 점자국 ----
    rng = np.random.default_rng(SEED + 31)
    stub = (rng.random((uh, uw)) < 0.006).astype(np.float32)
    stub = C.blur(stub, 0.65)
    stub = np.clip(stub / (stub.max() + 1e-6) * 1.8, 0.0, 1.0)
    m_stub_zone = np.clip(m_chin + 0.7 * _ellipse(xx, yy, 500, 540, 58, 20) + 0.4 * m_cheek_l + 0.4 * m_cheek_r, 0, 1)
    stub_w = stub * m_stub_zone * m_face
    u = u * (1.0 - 0.055 * stub_w[..., None])

    base[FY0:FY1, FX0:FX1] = np.rot90(u, 1)

    # ---- 4) 노멀용 높이맵 ----
    # pore field: 작은 움푹 들어간 모공 (Worley)
    pd = C.worley(1024, 1024, SEED + 1, 62000)
    pd = cv2.resize(pd, (W, H), interpolation=cv2.INTER_CUBIC)
    pden = np.percentile(pd, 92.0)
    pore = np.clip(1.0 - pd / (pden + 1e-6), 0.0, 1.0) ** 1.7
    pore = C.blur(pore, 0.5)

    # 얼굴 전역의 미세 거칠기 (등방)
    iso = C.spectral_noise(H, W, SEED + 4, 0.19, 0.09)

    # 방향성 잔주름: 이마는 가로, 볼은 사선, 입술은 세로, 손등은 손등 결 방향
    w_forehead = _up_to_full(m_forehead)
    w_cheeks = _up_to_full(m_cheeks)
    w_nose = _up_to_full(m_nose)
    w_lips = _up_to_full(m_lips)
    w_face = _up_to_full(m_face)
    w_chin = _up_to_full(m_chin)

    wr_forehead = C.spectral_noise(H, W, SEED + 5, 0.035, 0.020, angle_deg=0.0, anisotropy=24.0)
    wr_cheek = C.spectral_noise(H, W, SEED + 6, 0.070, 0.040, angle_deg=52.0, anisotropy=9.0)
    wr_lips = C.spectral_noise(H, W, SEED + 7, 0.060, 0.035, angle_deg=90.0, anisotropy=14.0)
    wr_nose = C.spectral_noise(H, W, SEED + 8, 0.080, 0.040, angle_deg=78.0, anisotropy=8.0)

    # 손등 영역: 원본 좌표 아래쪽 (대략 x 20..420, y 1640..2048) 및 다른 손 (x 860..1200, y 1600..2048)
    hw = np.zeros((H, W), dtype=np.float32)
    hw[1640:2048, 20:430] = 1.0
    hw[1600:2048, 840:1240] = 1.0
    hw = C.blur(hw, 6.0)
    w_hand = hw
    wr_hand = C.spectral_noise(H, W, SEED + 9, 0.050, 0.030, angle_deg=25.0, anisotropy=10.0)

    # diffuse 에서 뽑은 낮은 세기의 굴곡 (저주파를 뺀 밝기)
    hp = lum - C.blur(lum, 7.0)
    hp = C.blur(hp, 0.8)

    hgt = np.zeros((H, W), dtype=np.float32)
    hgt += 0.20 * iso
    hgt -= 0.62 * pore
    hgt += 0.55 * wr_forehead * w_forehead
    hgt += 0.50 * wr_cheek * (w_cheeks + 0.7 * w_chin)
    hgt += 0.55 * wr_lips * w_lips
    hgt += 0.45 * wr_nose * w_nose
    hgt += 0.50 * wr_hand * w_hand
    hgt += 1.9 * hp

    nrm = C.height_to_normal(hgt, 1.0)
    nout = C.encode_normal(nrm)

    # ---- 5) 거칠기: 이마·코 약간 번들, 볼 보통, 입술 더 낮게 ----
    rough = np.full((H, W), 0.50, dtype=np.float32)

    def blend(arr, w, val):
        return arr * (1.0 - w) + val * w

    rough = blend(rough, w_face, 0.455)
    rough = blend(rough, w_cheeks * 0.9, 0.455)
    rough = blend(rough, w_forehead * 0.95, 0.365)
    rough = blend(rough, w_nose * 0.95, 0.335)
    rough = blend(rough, w_lips, 0.265)
    rough = blend(rough, w_chin, 0.47)
    rough = blend(rough, w_hand, 0.455)
    rough = blend(rough, _up_to_full(m_scalp), 0.62)
    rough = np.clip(rough + 0.012 * iso - 0.05 * pore, 0.20, 0.72)

    # ---- 6) AO: 미세 요철의 cavity만 아주 약하게 ----
    ao = np.clip(1.0 - 0.18 * pore - 0.02 * np.clip(iso, 0, None), 0.0, 1.0)

    orm = np.zeros((H, W, 3), dtype=np.float32)
    orm[..., 0] = ao
    orm[..., 1] = rough
    orm[..., 2] = 0.0
    base8 = np.round(np.clip(base, 0, 1) * 255.0).astype(np.uint8)
    orm8 = np.round(orm * 255.0).astype(np.uint8)

    C.save_jpg(C.TEX / "skin_base.jpg", base8, quality=90, subsampling=2)
    C.save_jpg(C.TEX / "skin_normal.jpg", nout, quality=82, subsampling=0)
    C.save_jpg(C.TEX / "skin_orm.jpg", orm8, quality=88, subsampling=2)

    # ---- 7) 비교 그림 ----
    orig8 = np.round(diff * 255.0).astype(np.uint8)
    o = cv2.resize(orig8, (600, 600), interpolation=cv2.INTER_AREA)
    r = cv2.resize(base8, (600, 600), interpolation=cv2.INTER_AREA)
    uo = np.rot90(orig8[FY0:FY1, FX0:FX1], 3)
    ur = np.rot90(base8[FY0:FY1, FX0:FX1], 3)
    un = np.rot90(nout[FY0:FY1, FX0:FX1], 3)
    rows = [
        ("전체: 원본 diffuse 대 결과 base", [("원본", o, 600), ("결과 base", r, 600)]),
        ("얼굴 100% (세워서, 400x400)", [("원본", uo[310:710, 380:780], 400), ("결과", ur[310:710, 380:780], 400)]),
        ("손등 100% (400x400)", [("원본", orig8[1640:2040, 20:420], 400), ("결과", base8[1640:2040, 20:420], 400)]),
        ("보조: 얼굴 normal 100% · 거칠기(얼굴)", [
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
