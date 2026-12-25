# 신발: shoes05에서 옆 줄무늬·밑창 상표·혀 하트와 초록 잔상을 지우고 흰 가죽 운동화에 어두운 밑창·회색 양말을 만든다.
from __future__ import annotations

import cv2
import numpy as np

import tex_common as C


NAME = "shoes"
SHOE = C.ASSETS / "clothes" / "shoes05"
F_DIFF = SHOE / "shoes05_diffuse.png"

SEED = 20261225
BLEED_PX = 8  # 1024 해상도 기준 (2048 기준 16 px)
WHITE = np.array([0.87, 0.87, 0.85], dtype=np.float32)  # sRGB 약 222: 최대 225 이하
SOLE_DARK = np.array([0.17, 0.17, 0.18], dtype=np.float32)
SOCK_DARK = np.array([0.23, 0.23, 0.25], dtype=np.float32)
LOGO_BOX = (265, 155, 330, 225)  # 밑창 왼쪽 끝 삼각형 상표 (x0, y0, x1, y1)
HEART_BOX = (458, 516, 540, 562)  # 혀의 초록 하트 로고


def _nconv(vals, valid, sigma):
    """유효한 픽셀만 평균내어 빈 곳을 메운다 (정규화 합성곱)."""
    num = C.blur(vals * valid[..., None], sigma)
    den = C.blur(valid.astype(np.float32), sigma)[..., None] + 1e-6
    return num / den


def _box(H, W, b):
    m = np.zeros((H, W), dtype=bool)
    x0, y0, x1, y1 = b
    m[y0:y1, x0:x1] = True
    return m


def build() -> list:
    C.ensure_dirs()
    d = C.to_f32(C.load_rgb(F_DIFF))
    H, W = d.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    R, G, B = d[..., 0], d[..., 1], d[..., 2]
    lum = C.luma(d)
    island = d.max(axis=-1) > 0.05

    sock = (xx >= 780) & (yy >= 868) & island  # 회색 양말 (UV 오른쪽 아래 상자)
    logo = _box(H, W, LOGO_BOX) & island
    heart = _box(H, W, HEART_BOX) & island
    # 초록 잔상: 초록이 남은 모든 픽셀 (끈, 밑창 줄, 하트 가장자리)
    green = (G - np.maximum(R, B) > 0.03) & island
    sole_top = (yy < 300) & island
    # 흰 가죽: 밝은 픽셀 (초록·상표·양말은 뺀다)
    white_src = island & (lum > 0.45) & ~green & ~sock & ~logo & ~heart & (yy >= 480) & (xx >= 130) & (xx <= 890) & ~sole_top
    sole_src = island & sole_top & (lum < 0.45) & ~green & ~logo

    # 굵은 검은 줄무늬: 흰 가죽에 둘러싸인 큰 어두운 덩어리 (작은 구멍 무늬는 남긴다)
    dark = (lum < 0.28) & island
    n, lbl, st, _ = cv2.connectedComponentsWithStats((dark & ~sock).astype(np.uint8), 8)
    near_white = C.blur(white_src.astype(np.float32), 12.0)
    big = np.zeros((H, W), dtype=bool)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 150 and float(near_white[lbl == i].mean()) >= 0.25:
            big |= lbl == i
    # 줄무늬 가장자리의 어두운 테두리와 흐린 띠까지 함께 지운다
    stripe = cv2.dilate(big.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & island & ~sock & ~sole_top
    stripe &= (yy >= 480) & (yy <= 900)

    # 채움 대상: 흰 가죽 영역 안의 줄무늬·하트·초록 / 밑창 쪽의 상표·초록
    fill_white = (stripe | heart | (green & ~sole_top)) & island & ~sock
    fill_sole = (logo | (green & sole_top)) & island & ~fill_white

    wl = float(np.median(lum[white_src])) + 1e-6
    sl = float(np.median(lum[sole_src])) + 1e-6
    fw = _nconv(d, white_src, 10.0)
    fs = _nconv(d, sole_src, 8.0)
    base = d.copy()
    base = np.where(white_src[..., None], WHITE[None, None, :] * np.clip(lum / wl, 0.6, 1.0)[..., None], base)
    base = np.where(fill_white[..., None], WHITE[None, None, :] * np.clip(C.luma(fw) / wl, 0.6, 1.0)[..., None], base)
    base = np.where(fill_sole[..., None], SOLE_DARK[None, None, :] * np.clip(C.luma(fs) / sl, 0.7, 1.15)[..., None], base)

    # 밑창: 조금 때 묻게 (어두운 얼룩과 밝은 먼지)
    sole = ((sole_top | (yy >= 860)) & island & ~sock & ~white_src & ~fill_white & (lum < 0.5)) | fill_sole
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

    # 노멀: 작은 구멍만 얇게 파고, 지운 자리(줄무늬·상표·하트)는 평평하게
    erased = cv2.dilate((stripe | heart | logo).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    small_holes = dark & ~big & ~sock & ~erased & (near_white > 0.3)
    holes = C.blur(small_holes.astype(np.float32), 1.2)
    grain = C.spectral_noise(H, W, SEED + 3, 0.30, 0.10)
    hgt = (-0.9 * holes + 0.06 * grain) * (~erased)
    nout8 = C.encode_normal(C.height_to_normal(hgt, 1.0))

    # ORM: AO는 구멍 안쪽만, 거칠기는 흰 가죽 0.42 · 밑창 0.72 · 양말 0.9 · 나머지 0.6
    rough = np.full((H, W), 0.60, dtype=np.float32)
    rough = np.where(white_src | fill_white, 0.42 + 0.02 * grain, rough)
    rough = np.where(sole | fill_sole, 0.72, rough)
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
    # ORM은 B(금속성)가 정확히 0이어야 하므로 PNG로 저장한다 (JPEG 번짐 방지)
    C.save_png(C.TEX / "shoes_orm.png", orm8)

    # 비교 그림
    o8 = np.round(d * 255.0).astype(np.uint8)
    rows = [
        ("전체: 원본 diffuse 대 결과 base (1024)", [("원본", o8, 720), ("결과 base", base8, 720)]),
        ("윗부분 100% (줄무늬 자리, 400x400)", [("원본", o8[480:880, 200:600], 400), ("결과", base8[480:880, 200:600], 400)]),
        ("상표·하트·초록 자리 100% (400x400)", [("원본", o8[120:560, 200:600], 400), ("결과", base8[120:560, 200:600], 400)]),
        ("양말 100% (244x156)", [("원본", o8[868:1024, 780:1024], 244), ("결과", base8[868:1024, 780:1024], 244)]),
        ("보조: 노멀 · 거칠기(G)", [
            ("결과 normal", nout8, 480),
            ("G=거칠기", orm8[..., 1], 480),
        ]),
    ]
    C.write_preview(C.PREVIEW / "tex_shoes.png", "shoes: 신발 텍스처 비교", rows)

    print("shoes: stripe px", int(stripe.sum()), "green px", int(green.sum()), "logo px", int(logo.sum()), "heart px", int(heart.sum()), "white px", int(white_src.sum()))
    print("shoes: rough min/max", int(orm8[..., 1].min()), int(orm8[..., 1].max()), "metal max", int(orm8[..., 2].max()), "base max", int(base8.max()))
    return ["shoes_base.jpg", "shoes_normal.jpg", "shoes_orm.png"]


if __name__ == "__main__":
    build()
