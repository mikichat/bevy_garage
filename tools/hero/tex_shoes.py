# 신발: shoes05에서 옆 줄무늬와 초록 장식을 지우고 흰색 가죽 운동화에 어두운 밑창·회색 양말을 만든다.
from __future__ import annotations

import cv2
import numpy as np

import tex_common as C


NAME = "shoes"
SHOE = C.ASSETS / "clothes" / "shoes05"
F_DIFF = SHOE / "shoes05_diffuse.png"

SEED = 20261225
BLEED_PX = 8  # 1024 해상도 기준 (2048 기준 16 px)
WHITE = np.array([0.90, 0.90, 0.88], dtype=np.float32)
SOLE_DARK = np.array([0.17, 0.17, 0.18], dtype=np.float32)
SOCK_DARK = np.array([0.23, 0.23, 0.25], dtype=np.float32)


def _nconv(vals, valid, sigma):
    """유효한 픽셀만 평균내어 빈 곳을 메운다 (정규화 합성곱)."""
    num = C.blur(vals * valid[..., None], sigma)
    den = C.blur(valid.astype(np.float32), sigma)[..., None] + 1e-6
    return num / den


def build() -> list:
    C.ensure_dirs()
    d = C.to_f32(C.load_rgb(F_DIFF))
    H, W = d.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    R, G, B = d[..., 0], d[..., 1], d[..., 2]
    lum = C.luma(d)
    island = d.max(axis=-1) > 0.05

    sock = (xx >= 780) & (yy >= 868) & island  # 회색 양말 (UV 오른쪽 아래 상자)
    green = (G - np.maximum(R, B) > 0.06) & island  # 옆 줄무늬·로고·끈의 초록 장식
    sole_top = (yy < 300) & island
    # 흰 가죽: 밝은 픽셀 (초록 장식과 양말은 뺀다)
    white_src = island & (lum > 0.45) & ~green & ~sock & (yy >= 480) & (xx >= 130) & (xx <= 890)
    white_src = white_src & ~sole_top

    # 굵은 검은 줄무늬: 흰 가죽에 둘러싸인 큰 어두운 덩어리만 (작은 구멍 무늬는 남긴다)
    dark = (lum < 0.28) & island
    n, lbl, st, _ = cv2.connectedComponentsWithStats((dark & ~sock).astype(np.uint8), 8)
    near_white = C.blur(white_src.astype(np.float32), 12.0)
    big = np.zeros((H, W), dtype=bool)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 150 and float(near_white[lbl == i].mean()) >= 0.25:
            big |= lbl == i
    # 줄무늬 가장자리의 어두운 테두리까지 함께 지운다
    stripe = cv2.dilate(big.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    big = stripe

    # 흰 가죽 명암: 원본 명암을 살리고 색은 중립 흰색으로
    wl = float(np.median(lum[white_src])) + 1e-6
    fill_col = _nconv(d, white_src, 10.0)  # 줄무늬·초록 자리를 메울 흰 가죽 색
    fill_lum = C.luma(fill_col)
    base = d.copy()
    shade_w = np.clip(lum / wl, 0.6, 1.1)
    base = np.where(white_src[..., None], WHITE[None, None, :] * shade_w[..., None], base)
    rep = stripe | (green & ~sole_top & island)
    shade_f = np.clip(fill_lum / wl, 0.6, 1.1)
    base = np.where(rep[..., None], WHITE[None, None, :] * shade_f[..., None], base)
    base = np.where((green & sole_top)[..., None], SOLE_DARK[None, None, :], base)

    # 밑창: 조금 때 묻게 (어두운 얼룩과 밝은 먼지)
    sole = ((sole_top | (yy >= 860)) & island & ~sock & ~white_src & (lum < 0.5))
    dirt = C.spectral_noise(H, W, SEED + 1, 0.05, 0.04)
    dirt = np.clip(0.5 + 0.25 * dirt, 0.0, 1.0)
    sf = sole[..., None].astype(np.float32)
    base = base * (1.0 - 0.22 * dirt[..., None] * sf)
    base = base + 0.03 * np.clip(dirt - 0.6, 0, 1)[..., None] * sf

    # 양말: 어두운 회색 니트
    ls = C.blur(lum, 6.0)
    sock_shade = np.clip(ls / (float(np.median(lum[sock])) + 1e-6), 0.85, 1.15)
    knit = 1.0 + 0.04 * C.spectral_noise(H, W, SEED + 2, 0.25, 0.08, angle_deg=90.0, anisotropy=3.0)
    base = np.where(sock[..., None], SOCK_DARK[None, None, :] * (sock_shade * knit)[..., None], base)
    base = np.clip(base, 0.0, 1.0)

    # 노멀: 구멍 무늬는 얕게 파고, 가죽 알갱이는 아주 약하게
    small_holes = dark & ~big & ~sock & (near_white > 0.3)
    holes = C.blur(small_holes.astype(np.float32), 1.2)
    grain = C.spectral_noise(H, W, SEED + 3, 0.30, 0.10)
    hgt = -0.9 * holes + 0.06 * grain
    nout8 = C.encode_normal(C.height_to_normal(hgt, 1.0))

    # ORM: AO는 구멍 안쪽만, 거칠기는 흰 가죽 0.42 · 밑창 0.72 · 양말 0.9 · 나머지 0.6
    rough = np.full((H, W), 0.60, dtype=np.float32)
    rough = np.where(white_src | rep, 0.42 + 0.02 * grain, rough)
    rough = np.where(sole, 0.72, rough)
    rough = np.where(sock, 0.90, rough)
    ao = np.clip(1.0 - 0.35 * holes, 0.0, 1.0)

    isl = island | sock
    base8 = np.round(base * 255.0).astype(np.uint8)
    base8 = C.bleed(base8, isl, BLEED_PX, np.array([0, 0, 0], dtype=np.uint8))
    nout8 = C.bleed(nout8, isl, BLEED_PX, np.array([128, 128, 255], dtype=np.uint8))
    ao = C.bleed(ao.astype(np.float32), isl, BLEED_PX, 1.0)
    rough = C.bleed(rough.astype(np.float32), isl, BLEED_PX, 0.6)
    orm = np.stack([ao, rough, np.zeros_like(ao)], axis=-1)
    orm8 = np.round(np.clip(orm, 0, 1) * 255.0).astype(np.uint8)

    C.save_jpg(C.TEX / "shoes_base.jpg", base8, quality=90, subsampling=2)
    C.save_jpg(C.TEX / "shoes_normal.jpg", nout8, quality=90, subsampling=0)
    C.save_jpg(C.TEX / "shoes_orm.jpg", orm8, quality=88, subsampling=2)

    # 비교 그림
    o8 = np.round(d * 255.0).astype(np.uint8)
    rows = [
        ("전체: 원본 diffuse 대 결과 base (1024)", [("원본", o8, 720), ("결과 base", base8, 720)]),
        ("윗부분 100% (줄무늬 자리, 400x400)", [("원본", o8[480:880, 200:600], 400), ("결과", base8[480:880, 200:600], 400)]),
        ("밑창·초록 장식 100% (400x300)", [("원본", o8[20:320, 300:700], 400), ("결과", base8[20:320, 300:700], 400)]),
        ("양말 100% (244x156)", [("원본", o8[868:1024, 780:1024], 244), ("결과", base8[868:1024, 780:1024], 244)]),
        ("보조: 노멀 · 거칠기(G)", [
            ("결과 normal", nout8, 480),
            ("G=거칠기", orm8[..., 1], 480),
        ]),
    ]
    C.write_preview(C.PREVIEW / "tex_shoes.png", "shoes: 신발 텍스처 비교", rows)

    print("shoes: stripe px", int(stripe.sum()), "green px", int(green.sum()), "sock px", int(sock.sum()), "white px", int(white_src.sum()))
    print("shoes: rough min/max", int(orm8[..., 1].min()), int(orm8[..., 1].max()), "metal", int(orm8[..., 2].max()))
    return ["shoes_base.jpg", "shoes_normal.jpg", "shoes_orm.jpg"]


if __name__ == "__main__":
    build()
