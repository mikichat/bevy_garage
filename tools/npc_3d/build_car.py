# 옆·앞·뒤 사진으로 차종별 단일 메시 차량 GLB를 만든다 (텍스처 1장, 재질 1개, 바퀴 노드는 표의 축만)
"""차량 빌더 (차종 6종: sedan, hatchback, suv, van, bus, truck).

입력: 옆(side), 앞(front), 뒤(rear) 사진 (배경 회색, 또는 알파가 있는 컷아웃).
방법:
  1. 실루엣: 테두리 밝기를 배경으로 보고 배경과 차이가 큰 픽셀을 차로 본다. 열림으로 거울·안테나를 지운다.
  2. 바퀴 축: 옆 사진에서 타이어 원(어두운 링)을 템플릿으로 찾아 앞축·뒤축 픽셀 열을 얻는다.
     사진 축의 z 위치는 vehicle.rs 표의 축 위치로 구간별 선형 변환한다 (앞 범퍼, 앞축, 뒤축, 뒤 범퍼 네 점).
     따라서 사진의 바퀴와 휠 아치가 노드 바퀴 위치에 온다. 트럭은 뒤축 사진 바퀴를 표의 뒤축 두 개의 가운데에 두고 지운다.
  3. 폭 w(y): 앞 실루엣의 높이별 반폭. 문 하단~벨트(높이 0.35~1.0 m)는 최대 폭의 95% 이상, 하부는 90% 이상으로 둔다.
     위로 갈수록 좁아지는 방향만 허용하고(아래로 갈수록 넓어지지 않음), 버스·트럭은 상자형이라 거의 일정하게 둔다.
  4. z마다 14점 고리(바닥, 문 하단, 벨트, 지붕 모서리, 지붕 중앙)로 차체 메시를 만든다. 앞뒤 끝은 0.5 m 평면 모서리로 둥글린다.
  5. 텍스처 하나(1024): 텍셀마다 위치·법선을 구하고 옆·앞·뒤 사진을 법선 가중치(|nx|^4, nz^4, -nz^4)로 섞는다.
     사진마다 자기 차체 밝기 95% 분위수로 정규화해 앞·옆·뒤 밝기를 맞춘다. 사진 가장자리 3 px는 쓰지 않는다.
  6. 재질은 car_paint 하나 (텍스처 x baseColorFactor). 바퀴 노드 4개 (트럭은 뒤축 2개 추가 = 6개), 바퀴 바깥 면은 차체 벽보다 2 cm 나온다.
"""
import argparse
import io
import json
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from glb_writer import GlbBuilder, make_primitive  # noqa: E402
from car_parts import (arch_liner_prim, arch_span, box_corners, carve_arches, closest_on_mesh,  # noqa: E402
                        ellipsoid_prim)
import car_decals  # noqa: E402
import car_wheels  # noqa: E402
import car_mirrors  # noqa: E402
import car_paint  # noqa: E402

# 차종별 치수 (길이 Z, 폭 X, 높이 Y), 앞축 z, 뒤축 z 목록, 바퀴 반지름·폭 (world/src/vehicle.rs와 같은 값).
# side_front: 옆 사진에서 앞쪽이 있는 쪽. 옆 사진 마스크는 load_side가 맡는다 (차종별 임계값 없음).
KINDS = {
    "sedan": {"dims": (4.6, 1.8, 1.45), "front_z": 1.40, "rear_zs": (-1.45,), "radius": 0.33, "width": 0.22, "side_front": "left"},
    "hatchback": {"dims": (3.9, 1.75, 1.5), "front_z": 1.15, "rear_zs": (-1.25,), "radius": 0.31, "width": 0.20, "side_front": "left"},
    "suv": {"dims": (4.8, 1.95, 1.8), "front_z": 1.45, "rear_zs": (-1.48,), "radius": 0.39, "width": 0.24, "side_front": "left"},
    "van": {"dims": (5.2, 2.0, 2.3), "front_z": 1.65, "rear_zs": (-1.70,), "radius": 0.40, "width": 0.24, "side_front": "right"},
    "bus": {"dims": (11.5, 2.5, 3.2), "front_z": 3.60, "rear_zs": (-3.40,), "radius": 0.50, "width": 0.30, "side_front": "right"},
    "truck": {"dims": (7.5, 2.4, 3.0), "front_z": 2.35, "rear_zs": (-1.35, -2.55), "radius": 0.48, "width": 0.30, "side_front": "left"},
}

N_ST = 80
N_ST_KIND = {"suv": 64, "van": 64, "bus": 60, "truck": 64}   # 큰 차는 길이 방향 단면을 줄여 삼각형 8000개 이하를 지킨다
S_LEVELS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9, 1.0)   # 옆 단면 높이 (바닥~지붕 비율), 아치·지붕 모서리용으로 촘촘하게
LOOP = 2 * len(S_LEVELS) + 4                                            # 고리 점 수: 오른쪽 n + 지붕 3 + 왼쪽 모서리 1 + 왼쪽 n-1 + 바닥 1
ROOF_FILLET = 0.05  # 지붕 가장자리 둥글림 반지름 (m)
FILLET_S0 = 0.8     # 이 높이 비율 위에서 지붕 모서리를 깎는다
CORNER_R = 0.5      # 앞뒤 모서리 구간 길이 (m)
CORNER_I = 0.15     # 앞뒤 끝에서 줄이는 폭 (m)
SILL = 0.22
ATLAS = 2048
BODY_V = 0.75
WHEEL_TEX = 256
WHEEL_HALF = 1.08
ARCH_SCALE = 1.08
WHEEL_CYL_SCALE = 1.05      # 바퀴 원통 반지름 배율 (이 안의 차체 삼각형은 버린다)
FRONT_STEER_M = 0.12        # 앞바퀴 조향 30도를 위한 폭 양쪽 여유 (m)
ROOF_NY = 0.7               # 지붕 면: 면 법선 y가 이보다 크고
ROOF_HEIGHT_FRAC = 0.70     # 높이가 차 높이의 이 비율보다 위인 도색 텍셀은 지붕 색으로 바꾼다 (0.75에서는 검은 띠 4개가 빠졌다)
ROOF_TOL = 0.10             # 지붕에 고정한 텍셀의 밝기가 보닛·문 중앙값에서 이 비율을 넘으면 빌드를 실패시킨다
ROOF_BLEND_M = 0.10         # 지붕 색으로 바꾸는 높이 경계는 텍셀 단위로 이 거리(m) 동안 부드럽게 섞는다
ROOF_Y_REF_FRAC = {"truck": 0.88}   # 지붕 색으로 바꾸는 높이 기준 (차 높이 비율). 트럭은 지붕 가장자리 도색 외곽선을 덮는다
SIGNAL_SIDE = {"car_signal_l": 1.0, "car_signal_r": -1.0}   # 방향지시등 재질의 쪽 (x 부호)
WHEEL_OUT = 0.02            # 바퀴 바깥 면이 차체 벽보다 나오는 양 (m)
PAINT_DEFAULT = (1.0, 1.0, 1.0)
EDGE_TRIM = 3               # 사진 가장자리 제외 폭 (px)
SIDE_TRIM = 6               # 옆 사진 가장자리 제외 폭 (px): 지붕선 검은 점선 제거
WHITE_TARGET = 225 / 255    # 차체 흰색 중앙값 목표 (sRGB 약 225)

# 앞·뒤 사진의 높이 표. rows는 사진 행, ys는 같은 자리의 모델 y (m, 옆 사진에서 읽은 값).
# bottom: 이 행 아래는 타이어 열만 남긴다 (바닥 그림자 제거). tyre_cols: 타이어 열 범위.
# cols: 차체 좌우 끝 열 (거울 제외). 표에 없는 차종은 사진 bbox로 맞춘다.
PHOTO_TABLE = {
    "front": {
        "hatchback": {"rows": [820, 790, 752, 470, 350, 328], "ys": [0.0, 0.13, 0.279, 1.05, 1.406, 1.5],
                      "cols": (210, 815), "bottom": 752, "tyre_cols": [(210, 292), (730, 816)]},
        "van": {"rows": [838, 778, 518, 362, 268], "ys": [0.0, 0.289, 1.339, 1.89, 2.3],
                "cols": (275, 750), "bottom": 778, "tyre_cols": [(275, 335), (688, 750)]},
        "truck": {"rows": [888, 800, 548, 368, 225], "ys": [0.0, 0.42, 1.45, 2.3, 3.0],
                  "cols": (255, 765), "bottom": 800, "tyre_cols": [(265, 335), (650, 752)]},
    },
    "rear": {
        "suv": {"rows": [865, 245], "ys": [0.0, 1.8], "cols": (168, 858),
                "bottom": 765, "tyre_cols": [(160, 270), (745, 865)]},
        "van": {"rows": [838, 250], "ys": [0.0, 2.3], "cols": (272, 750),
                "bottom": 790, "tyre_cols": [(270, 340), (650, 750)]},
    },
}


# 앞 사진 마스크 임계값 (기본 0.14). 해치백 앞 범퍼는 흰색이 배경과 대비 0.14 아래라 0.07로 낮춘다 (빠지면 밝은 판으로 채워진다).
FRONT_THR = {"hatchback": 0.07}

# 뒤 사진 마스크 임계값 (기본 0.14). SUV 뒤 사진은 흰 차체와 배경 대비가 0.07이라 0.14이면 차체가 빠진다.
REAR_THR = {"suv": 0.05}

# 뒤 사진에서 읽은 뒤쪽 반폭 표 (y m, 반폭 m). 앞 사진 폭과 다르면 뒤쪽 단면을 이 표로 맞춘다 (SUV 뒤 덮개 모양).
# 거울은 뺀다: 뒤 사진 행 380~430의 거울 폭을 쓰지 않고 몸통 가장자리만 읽었다.
REAR_HALF_W = {
    "suv": ([0.0, 0.2, 0.7, 1.15, 1.38, 1.75, 1.8], [0.97, 0.98, 0.97, 0.95, 0.68, 0.63, 0.59]),
}

# 앞 사진의 앞 등 상자 (x0, y0, x1, y1), 1024 px 기준. 헤드라이트 자리를 회색으로 낮춘다.
HEAD_BOX = {
    "sedan": [(228, 622, 350, 692), (670, 622, 797, 692)],
    "hatchback": [(240, 545, 360, 615), (665, 545, 785, 615)],
    "suv": [(232, 485, 362, 538), (657, 485, 790, 538)],
    "van": [(300, 550, 395, 615), (630, 550, 725, 615)],
    "bus": [(280, 655, 385, 700), (640, 655, 745, 700)],
    "truck": [(290, 605, 375, 715), (650, 605, 735, 715)],
}
GLASS_SRGB = 30 / 255                              # 유리·그릴·하부: 어둡게 (도색 색을 곱해도 검게 보인다)
FRONT_LIGHT_SRGB = 128 / 255                       # 앞 등: 회색
REAR_LIGHT_SRGB = np.array([0.36, 0.06, 0.06])     # 뒤 등: 어두운 빨강


def stylize(rgb, head_boxes=None):
    """어두운 부분(유리·그릴·하부)은 GLASS_SRGB로, 빨간 부분(뒤 등)은 어두운 빨강으로, 앞 등 상자는 회색으로 바꾼다. 경계는 부드럽게 섞는다."""
    lum = rgb @ np.array([0.299, 0.587, 0.114])
    dark_w = np.clip((0.45 - lum) / 0.15, 0, 1)
    out = rgb * (1 - dark_w[..., None]) + GLASS_SRGB * dark_w[..., None]
    red = rgb[..., 0] - np.maximum(rgb[..., 1], rgb[..., 2])
    red_w = np.clip((red - 0.15) / 0.15, 0, 1)
    out = out * (1 - red_w[..., None]) + REAR_LIGHT_SRGB * red_w[..., None]
    if head_boxes:
        # 앞 등: 사진의 렌즈 무늬를 살린다. 상자 안은 어둡게 뭉개지 않고 명암을 펴서 (2~98 분위수) 무늬가 보이게 한다
        box = np.zeros(lum.shape, dtype=bool)
        for x0, y0, x1, y1 in head_boxes:
            box[y0:y1, x0:x1] = True
        w = np.clip(ndi.gaussian_filter(box.astype(float), 4.0) * 1.8, 0, 1)
        if box.any():
            lo, hi = np.percentile(lum[box], 2), np.percentile(lum[box], 98)
            st = np.clip((rgb - lo) / max(hi - lo, 1e-3), 0, 1) * 0.8 + 0.12
            out = out * (1 - w[..., None]) + st * w[..., None]
    return out


def disk(r):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= r * r


def clean_mask(m, r=4):
    m = ndi.binary_opening(m, structure=disk(r))
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    return ndi.binary_fill_holes(m)


SIDE_LIGHT = 0.08   # 옆 사진: 배경보다 이만큼 밝은 픽셀은 흰 차체
SIDE_DARK = 0.30    # 옆 사진: 이보다 어두운 픽셀은 타이어·유리·하부. 그 사이 중간 밝기(바닥 그림자)는 뺀다


def load_side(path, H):
    """옆 사진 실루엣. 흰 차체와 어두운 부분은 차다. 음영 있는 중간 밝기 차체는 문 아래·펜더처럼
    바닥(SILL 높이)보다 위에 있는 것만 차로 본다. 바닥 그림자는 바닥 높이 아래라 빠진다."""
    arr = np.asarray(Image.open(path).convert("RGBA"))
    rgb = arr[..., :3].astype(np.float64) / 255.0
    if arr[..., 3].min() < 128:
        return rgb, clean_mask(arr[..., 3] > 127)
    lum = rgb @ np.array([0.299, 0.587, 0.114])
    bg = float(np.median(np.concatenate([lum[:24].ravel(), lum[-24:].ravel()])))
    white = lum > bg + SIDE_LIGHT
    dark = lum < SIDE_DARK
    ys, xs = np.where(white | dark)
    top, ground0 = int(ys.min()), int(ys.max())
    sill_row = int(round(ground0 - SILL * (ground0 - top) / H))
    # 바퀴 열: 휠 아치의 어두운 띠가 있는 열만 바닥 높이 아래의 어두운 픽셀을 남긴다 (접지 그림자 제거)
    arch = dark[max(top, sill_row - 70):max(top, sill_row - 5)].mean(axis=0) > 0.3
    rows = np.arange(lum.shape[0])[:, None]
    below = rows > sill_row
    shaded = (np.abs(lum - bg) > 0.05) & (lum < bg + SIDE_LIGHT) & (rows >= top) & (rows <= sill_row)
    raw = white | (dark & (~below | arch[None, :]))
    m = ndi.binary_closing(raw | shaded, structure=disk(6))
    return rgb, clean_mask(m)


def load_photo(path, thr):
    """사진(rgb 0..1)과 차 실루엣 마스크. 알파 컷아웃이면 알파를 쓰고, 아니면 테두리 밝기 대비로 가른다."""
    arr = np.asarray(Image.open(path).convert("RGBA"))
    rgb = arr[..., :3].astype(np.float64) / 255.0
    if arr[..., 3].min() < 128:
        return rgb, clean_mask(arr[..., 3] > 127)
    lum = rgb @ np.array([0.299, 0.587, 0.114])
    bg = float(np.median(np.concatenate([lum[:24].ravel(), lum[-24:].ravel()])))
    m = ndi.binary_closing(np.abs(lum - bg) > thr, structure=disk(6))
    return rgb, clean_mask(m)


def bbox_of(mask):
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def photo_table(mask, view, kind, H):
    """앞·뒤 사진의 행 표. 표가 없으면 사진 bbox를 바닥~높이 H에 맞춘다 (rows는 ys와 같은 순서)."""
    tab = PHOTO_TABLE[view].get(kind)
    if tab is not None:
        return tab
    x0, y0, x1, y1 = bbox_of(mask)
    return {"rows": [y1, y0], "ys": [0.0, H], "cols": (x0, x1)}


def cut_below(mask, tab):
    """바닥 그림자 제거: bottom 행 아래에서는 타이어 열만 남긴다."""
    if "bottom" not in tab:
        return mask
    keep = np.zeros_like(mask)
    keep[: tab["bottom"] + 1] = True
    for c0, c1 in tab["tyre_cols"]:
        keep[tab["bottom"] + 1:, c0:c1 + 1] = True
    return mask & keep


def ring_offsets(r, width_frac=0.3):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    d = np.sqrt(xx * xx + yy * yy)
    ring = (d <= r) & (d >= r * (1 - width_frac))
    return np.stack(np.where(ring), axis=1) - r


def detect_axles(rgb, mask, cfg, H):
    """옆 사진에서 타이어 링 템플릿으로 앞·뒤 축 두 개를 찾는다. 반환: ([x 픽셀], 반지름 px, 점수)."""
    x0, y0, x1, y1 = bbox_of(mask)
    lum = rgb @ np.array([0.299, 0.587, 0.114])
    dark = ((lum < 0.30) & mask).astype(float)
    r0 = cfg["radius"] / H * (y1 - y0)
    best = None
    for f in np.linspace(0.85, 1.15, 13):
        r = int(round(r0 * f))
        off = ring_offsets(r)
        cy = int(round(y1 - r))
        xs = np.arange(x0 - r, x1 + r)
        score = np.zeros(len(xs))
        for dy, dx in off:
            yy = cy + dy
            if yy < 0 or yy >= dark.shape[0]:
                continue
            cols = xs + dx
            ok = (cols >= 0) & (cols < dark.shape[1])
            s = np.zeros(len(xs))
            s[ok] = dark[yy, cols[ok]]
            score += s
        score /= len(off)
        if best is None or score.max() > best[0]:
            best = (float(score.max()), r, xs, score)
    sc, r, xs, score = best
    peaks = []
    for i in np.argsort(-score):
        if all(abs(xs[i] - p) > 0.25 * (x1 - x0) for p in peaks):
            peaks.append(int(xs[i]))
        if len(peaks) == 2:
            break
    return sorted(peaks), r, sc


class AxleMap:
    """사진 열 <-> 모델 z 구간별 선형 변환. 앞 범퍼, 앞축, 뒤축, 뒤 범퍼 네 점을 표 위치에 맞춘다."""

    def __init__(self, x0, x1, xf, xr, L, front_z, rear_z):
        self.cols = np.array([x0, xf, xr, x1], dtype=float)
        self.zs = np.array([L / 2, front_z, rear_z, -L / 2], dtype=float)

    def z_of_col(self, c):
        return np.interp(c, self.cols, self.zs)

    def col_of_z(self, z):
        return np.interp(z, self.zs[::-1], self.cols[::-1])


def front_width(mask, W, H, kind):
    """앞 실루엣의 높이별 반폭 w(y) (m). 좌우 평균, 아래로 갈수록 넓어지지 않게 하고, 문 하단~벨트는 95% 이상."""
    tab = photo_table(mask, "front", kind, H)
    xl, xr = tab["cols"]
    rows = np.arange(min(tab["rows"]), max(tab["rows"]) + 1)
    half = np.full(len(rows), np.nan)
    for i, r in enumerate(rows):
        xs = np.where(mask[r, xl:xr + 1])[0]
        if len(xs):
            half[i] = (xs.max() - xs.min() + 1) / 2.0
    good = ~np.isnan(half)
    half = np.interp(np.arange(len(rows)), np.where(good)[0], half[good])
    hm = half * (W / (xr - xl + 1))
    y_m = np.interp(rows, np.asarray(tab["rows"], float)[::-1], np.asarray(tab["ys"], float)[::-1])
    o = np.argsort(y_m)
    # 중앙값 후 완만하게: 벨트 높이 근처의 좁은 폭 튐이 뒤 모서리에 뾰족한 정점을 만든다
    ys, hs = y_m[o], ndi.gaussian_filter1d(hm[o], 6.0, mode="nearest")
    wmax = float(hs.max())
    floor = np.where(ys < 0.35, 0.90 * wmax, np.where(ys <= 1.0, 0.95 * wmax, 0.0))
    hs = np.maximum(hs, floor)
    if kind in ("bus", "truck"):
        hs = np.full_like(hs, 0.97 * wmax)           # 상자형: 거의 일정한 폭
    if kind == "van":
        hs = np.maximum(hs, 0.85 * wmax)             # 승합차: 지붕 쪽도 최대 폭의 85% 이상 (상자형)
    hs = np.minimum(hs, wmax)
    low = ys <= 1.0                                  # 벨트 아래: 아래로 갈수록 넓어지지 않음 (지붕 쪽은 그대로)
    hs[low] = np.minimum.accumulate(hs[low][::-1])[::-1]
    return ys, hs


def side_profile(mask, amap, H, ground_px, top_px, hpx, wheel_cols, wheel_r_px, rear_min_col_frac=0.0):
    """옆 실루엣의 top(z), bot(z) (m). z 오름차순.
    rear_min_col_frac > 0이면 뒤쪽 끝에서 세로 칸 높이가 최대의 이 비율보다 낮은 열은 지붕 윤곽에서 뺀다
    (버스 뒤 끝의 둥근 바닥 모서리만 남은 열이 지붕을 뒤로 끌어내리지 않게)."""
    x0, y0, x1, y1 = bbox_of(mask)
    cols = np.arange(x0, x1 + 1)
    top_row = np.full(len(cols), np.nan)
    bot_row = np.full(len(cols), np.nan)
    col_h = np.zeros(len(cols))
    for i, c in enumerate(cols):
        rows = np.where(mask[:, c])[0]
        if len(rows):
            top_row[i] = rows.min()
            bot_row[i] = rows.max()
            col_h[i] = len(rows)
    if rear_min_col_frac > 0:
        rear = np.arange(len(cols)) > 0.85 * len(cols)
        top_row[rear & (col_h < rear_min_col_frac * col_h.max())] = np.nan
    on_wheel = np.zeros(len(cols), dtype=bool)
    for wc in wheel_cols:
        on_wheel |= np.abs(cols - wc) < 1.15 * wheel_r_px
    bot_row[on_wheel] = np.nan
    ok_t = ~np.isnan(top_row)
    ok_b = ~np.isnan(bot_row)
    top_row = np.interp(cols, cols[ok_t], top_row[ok_t])
    bot_row = np.interp(cols, cols[ok_b], bot_row[ok_b])
    top_row = ndi.gaussian_filter1d(top_row, 3.0, mode="nearest")
    bot_row = ndi.gaussian_filter1d(bot_row, 3.0, mode="nearest")
    H_m = lambda r: (ground_px - r) / hpx * H
    top_m = H_m(top_row)
    bot_m = np.clip(H_m(bot_row), SILL * 0.6, None)
    z = amap.z_of_col(cols)
    o = np.argsort(z)
    return z[o], top_m[o], bot_m[o]


def halfwidth(hh, z, wfun, L):
    w = float(wfun(hh))
    d = abs(z) - (L / 2 - CORNER_R)
    if d <= 0:
        return w
    if z > 0:
        # 앞 모서리: e6f8abc와 같은 원형 모서리 (폭을 CORNER_R만큼 줄인다)
        corner = (w - CORNER_R) + math.sqrt(max(0.0, CORNER_R ** 2 - d ** 2))
        return max(0.02, min(w, corner))
    t = min(d / CORNER_R, 1.0)
    # 뒤 모서리: 타원 (폭을 CORNER_I만큼만 줄여 끝 정점이 뾰족하게 튀지 않게)
    return max(0.02, w - CORNER_I * (1.0 - math.sqrt(max(0.0, 1.0 - t * t))))


def roof_inset(s):
    """지붕 가장자리 둥글림: 높이 비율 s가 FILLET_S0을 넘으면 옆면을 안쪽으로 원호만큼 깎는다 (m)."""
    if s <= FILLET_S0:
        return 0.0
    t = min((s - FILLET_S0) / (1 - FILLET_S0), 1.0)
    return ROOF_FILLET * (1 - math.sqrt(max(0.0, 1 - t * t)))


def build_rings(zs, tops, bots, wfun, L, wfun_r=None, clamps=()):
    n = len(S_LEVELS)
    rings = np.zeros((len(zs), LOOP, 3))
    insets = np.asarray([roof_inset(s) for s in S_LEVELS])
    for i, (z, top, bot) in enumerate(zip(zs, tops, bots)):
        wz = wfun
        if wfun_r is not None and z < 0:
            s = min(-z / (L / 2), 1.0)                 # 앞에서 뒤 끝까지 선형으로 뒤쪽 폭으로 옮긴다
            wz = (lambda hh, s=s: (1 - s) * wfun(hh) + s * wfun_r(hh))
        hs = bot + (top - bot) * np.asarray(S_LEVELS)
        ws = [halfwidth(h, z, wz, L) - insets[k] for k, h in enumerate(hs)]
        for zc, outer, rad in clamps:                  # 바퀴 구간: 차체 벽이 바퀴 바깥 면보다 안쪽이 되게 자른다
            if abs(z - zc) <= rad:
                ws = [min(w, outer) if h <= 2 * rad + 0.05 else w for w, h in zip(ws, hs)]
        wt = ws[-1]                                    # 지붕 폭은 지붕 모서리 폭과 같다
        pts = [(ws[k], hs[k], z) for k in range(n)]
        for t in (0.5, 0.0, -0.5):
            pts.append((t * wt, top + 0.02 * (1 - 4 * t * t), z))
        pts.append((-wt, top, z))
        pts += [(-ws[k], hs[k], z) for k in range(n - 2, -1, -1)]
        pts.append((0.0, bot, z))
        rings[i] = np.asarray(pts, dtype=np.float64)
    return rings


def grid_with_seam(rings):
    return np.concatenate([rings, rings[:, :1, :]], axis=1)


def grid_normals(grid, center):
    a = grid[:-1, :-1]; b = grid[:-1, 1:]; c = grid[1:, 1:]; d = grid[1:, :-1]
    n1 = np.cross(b - a, c - a)
    n2 = np.cross(c - a, d - a)
    acc = np.zeros_like(grid)
    acc[:-1, :-1] += n1 + n2
    acc[:-1, 1:] += n1
    acc[1:, 1:] += n1 + n2
    acc[1:, :-1] += n2
    acc[:, 0] += acc[:, -1]
    acc[:, -1] = acc[:, 0]
    sign = np.sign(np.einsum("ijk,ijk->ij", acc, grid - np.asarray(center)))
    sign[sign == 0] = 1.0
    acc = acc * sign[..., None]
    n = acc / np.maximum(np.linalg.norm(acc, axis=-1, keepdims=True), 1e-12)
    # 바닥 옆 모서리 정점(j=0, j=LOOP-2) 법선은 옆면 방향 수평으로 둔다.
    # 옆면과 바닥면을 평균한 사선 법선은 아래로 뾰족한 어두운 삼각 톱니를 만든다 (승합차 밑단).
    for j in (0, LOOP - 2):
        vx = n[:, j, 0].copy(); vz = n[:, j, 2].copy()
        ln = np.maximum(np.hypot(vx, vz), 1e-12)
        n[:, j, 0] = vx / ln; n[:, j, 1] = 0.0; n[:, j, 2] = vz / ln
    n[:, -1] = n[:, 0]
    return n


def sample_channels(img, rows, cols):
    return np.stack([ndi.map_coordinates(img[..., c], [rows, cols], order=1, mode="nearest")
                     for c in range(img.shape[-1])], axis=-1)


def shade(P, Nn, photos, L, W, H, cap=False):
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    nx, ny, nz = Nn[:, 0], Nn[:, 1], Nn[:, 2]
    ws = np.abs(nx) ** 4
    wf = np.maximum(nz, 0) ** 4
    wr = np.maximum(-nz, 0) ** 4
    wt = np.maximum(ny, 0) ** 4 * (1 - np.clip(4 * np.abs(nz), 0, 1))
    tilt = (np.abs(nz) > 0.25) & (ny > 0.15)
    wf = np.where(tilt & (nz > 0), wf * 4, wf)
    wr = np.where(tilt & (nz < 0), wr * 4, wr)
    ws = np.where(tilt, ws * 0.2, ws)
    wt = np.where(tilt, 0.0, wt)
    # 지붕면 (거의 수평): 앞·뒤 사진의 유리 테두리 검은 선이 지붕에 번지지 않게 지붕 흰색만 쓴다
    roof = ny > 0.93
    wf = np.where(roof, 0.0, wf)
    wr = np.where(roof, 0.0, wr)
    wt = np.where(roof, 1.0, wt)
    if cap:
        ws = np.zeros_like(ws); wt = np.zeros_like(wt)
        wf = (nz > 0).astype(float); wr = (nz < 0).astype(float)

    rgb_s, msk_s = photos["side"][0], photos["side"][1]
    rows_s, cols_s = photo_px("side", P, photos, W, H)
    cs = sample_channels(rgb_s, rows_s, cols_s)
    ws = ws * ndi.map_coordinates(msk_s.astype(float), [rows_s, cols_s], order=0, mode="nearest")
    side_face_t = np.abs(nx) > 0.5
    side_only = side_face_t & (ws > 1e-3)            # 옆 사진이 있는 옆면(창 포함)은 옆 사진만 쓴다: 지붕 색 번짐과 가장자리 검은 점선 차단
    # 옆면인데 옆 사진 마스크 밖(지붕선 검은 외곽선 제거 포함)인 텍셀은 앞·뒤·지붕 사진을 쓰지 않는다. 비워 두면 이웃 색으로 채워진다.
    wf = np.where(side_face_t, 0.0, wf)
    wr = np.where(side_face_t, 0.0, wr)
    wt = np.where(side_face_t, 0.0, wt)
    # 앞 모서리: 옆 사진 비중을 z 0.7 m~0.2 m 앞 구간에서 앞 사진으로 넘긴다 (급격히 바꾸면 버스 앞 무늬가 어긋난다)
    fade = np.clip((z - (L / 2 - 0.7)) / 0.5, 0, 1)
    # 뒤 모서리: 뒤 사진 비중도 같은 방식으로 줄인다 (뒤 사진의 검은 창이 뒤 옆 모서리에 번지던 원인). 뒤 덮개는 제외한다
    if not cap:
        rfade = np.clip((-z - (L / 2 - 0.7)) / 0.5, 0, 1)
        wr = wr * (1 - rfade)
    wf = np.where(side_only, wf + ws * fade, wf)
    ws = np.where(side_only, ws * (1 - fade), ws)

    rgb_f, msk_f = photos["front"][0], photos["front"][1]
    rows_f, cols_f = photo_px("front", P, photos, W, H)
    cf = sample_channels(rgb_f, rows_f, cols_f)
    wf = wf * ndi.map_coordinates(msk_f.astype(float), [rows_f, cols_f], order=0, mode="nearest")

    rgb_r, msk_r = photos["rear"][0], photos["rear"][1]
    rows_r, cols_r = photo_px("rear", P, photos, W, H)
    cr = sample_channels(rgb_r, rows_r, cols_r)
    wr = wr * ndi.map_coordinates(msk_r.astype(float), [rows_r, cols_r], order=0, mode="nearest")

    tot = ws + wf + wr + wt
    col = ws[:, None] * cs + wf[:, None] * cf + wr[:, None] * cr + wt[:, None] * 1.0
    col = col / np.maximum(tot, 1e-9)[:, None]
    return col, tot > 1e-4


# 재질 번호 (텍셀 재질 지도의 값). 이름은 GLB 재질 이름 계약이다.
MAT_NAMES = ["car_paint", "car_glass", "car_light_front", "car_light_rear", "car_signal_l", "car_signal_r", "car_trim"]
MAT_PAINT, MAT_GLASS, MAT_LIGHT_F, MAT_LIGHT_R, MAT_SIG_L, MAT_SIG_R, MAT_TRIM = range(7)
# 아틀라스 자유 영역 (u, v 중심): 흰 패치(번호판·사이드미러)와 어두운 패치(손잡이)
WHITE_UV = (0.57, 0.85)
DARK_UV = (0.71, 0.85)
AMBER_UV = (0.85, 0.85)                     # 방향지시등 타원체 (다각형이 없을 때)의 호박색 패치
AMBER_RGB = np.array([1.0, 0.55, 0.12])


def row_to_y(row, rows, ys):
    """사진 행 -> 모델 y (m). rows와 ys는 같은 순서의 표이다 (순서가 뒤집혀 있어도 된다)."""
    r = np.asarray(rows, float)
    yv = np.asarray(ys, float)
    o = np.argsort(r)
    return np.interp(row, r[o], yv[o])


REGION_FILE = os.path.join(HERE, "car_regions.json")   # 사람이 찍은 덮개 다각형 (car-lights 워커가 만든다)


def photo_px(view, P, photos, W, H):
    """3D 점 -> 사진 (행, 열) 좌표. shade와 같은 대응을 쓴다 (옆: 열은 z, 행은 y / 앞·뒤: 열은 x, 행은 y)."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    if view == "side":
        rgb_s, _, s_top, s_gnd, amap = photos["side"]
        cols = np.clip(amap.col_of_z(z), 0, rgb_s.shape[1] - 1)
        rows = s_top + np.clip(1 - y / H, 0, 1) * (s_gnd - s_top)
    elif view == "front":
        _, _, fys, frows, (fxl, fxr) = photos["front"]
        cols = fxl + np.clip((x + W / 2) / W, 0, 1) * (fxr - fxl)
        rows = np.interp(y, fys, frows)
    else:
        _, _, rys, rrows, (rxl, rxr) = photos["rear"]
        cols = rxl + np.clip((W / 2 - x) / W, 0, 1) * (rxr - rxl)
        rows = np.interp(y, rys, rrows)
    return rows, cols


B_PILLAR_LINEAR = 0.02   # B필러 덮개 색: 선형 0.02 하나 (사진의 밝은 도색·문 틈 픽셀을 모두 이 색으로 바꾼다)


def paint_b_pillar_dark(rgb, pts_list):
    """B필러 덮개 다각형 안 사진 색을 어두운 색 하나 (선형 0.02)로 바꾼다. rgb: (H, W, 3) sRGB 0..1 (새 배열을 돌려준다)."""
    srgb = 1.055 * B_PILLAR_LINEAR ** (1 / 2.4) - 0.055
    out = rgb.copy()
    for pts in pts_list:
        m = Image.new("L", (out.shape[1], out.shape[0]), 0)
        ImageDraw.Draw(m).polygon([(float(x), float(y)) for x, y in pts], fill=1)
        out[np.asarray(m, dtype=bool)] = srgb
    return out


def side_zones_from_regions(path, kind, rgb_s, amap, ground, hpx, H):
    """옆 사진의 창·등·사이드미러 다각형을 차체 (z, y) 좌표 (m)로 바꾼다 (car_paint의 채움·선 구역). 뒤집힌 옆 사진 (side_front right)은 열을 뒤집는다.
    반환에 차종의 채움 범위 목록 (car_paint.FILL_BOX_M, 없으면 빈 목록)을 넣는다."""
    fill_boxes = car_paint.FILL_BOX_M.get(kind, [])
    if not os.path.exists(path):
        return {"windows": {}, "lamps": [], "mirror": [], "fill_boxes": fill_boxes}
    with open(path, encoding="utf-8") as fh:
        regs = json.load(fh).get(kind, {}).get("side", {}).get("regions", [])
    flip = KINDS[kind]["side_front"] == "right"
    wpx = rgb_s.shape[1]
    def to_zy(pts):
        p = np.asarray(pts, dtype=np.float64)
        if flip:
            p = np.column_stack([wpx - 1 - p[:, 0], p[:, 1]])
        return np.column_stack([amap.z_of_col(p[:, 0]), (ground - p[:, 1]) / hpx * H])
    zones = {"windows": {}, "lamps": [], "mirror": [], "fill_boxes": fill_boxes}
    for r in regs:
        name = r["name"]
        if name in ("front_window", "rear_window", "quarter_window"):
            zones["windows"][name] = to_zy(r["points"])
        elif name.startswith(("headlight", "taillight", "signal")):
            zones["lamps"].append(to_zy(r["points"]))
        elif name == "mirror":
            zones["mirror"].append(to_zy(r["points"]))
    return zones


def pick_clean_uv(atlas, cand_uv, hood_uv, door_uv):
    """최종 아틀라스에서 지붕에 쓸 도색 텍셀을 고른다. 후보는 옆 중간 높이 문 삼각형의 UV 상자 안 텍셀이다.
    밝기가 보닛 중앙값과 문 중앙값에서 모두 ROOF_TOL 안인 텍셀 가운데 주변 9x9 밝기 편차가 가장 작은 것을 고른다.
    반환: (u, v), 정보. 그런 텍셀이 없으면 SystemExit."""
    S = atlas.shape[0]
    lum = atlas.mean(axis=2)
    m1 = ndi.uniform_filter(lum, 9)
    m2 = ndi.uniform_filter(lum * lum, 9)
    std = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))

    def texel(uv):
        return (np.clip((uv[:, 0] * S).astype(np.int64), 0, S - 1),
                np.clip((uv[:, 1] * S).astype(np.int64), 0, S - 1))
    hc, hr = texel(hood_uv)
    dc, dr = texel(door_uv)
    ref_hood = float(np.median(lum[hr, hc]))
    ref_door = float(np.median(lum[dr, dc]))
    lo = max(ref_hood * (1 - ROOF_TOL), ref_door * (1 - ROOF_TOL))
    hi = min(ref_hood * (1 + ROOF_TOL), ref_door * (1 + ROOF_TOL))
    c0, r0 = dc.min(), dr.min()
    c1, r1 = dc.max(), dr.max()
    grid_c, grid_r = np.meshgrid(np.arange(c0, c1 + 1, 2), np.arange(r0, r1 + 1, 2))
    cc, cr = grid_c.reshape(-1), grid_r.reshape(-1)
    cl, cs = lum[cr, cc], std[cr, cc]
    ok = (cl >= lo) & (cl <= hi)
    info = {"hood_median": round(ref_hood, 4), "door_median": round(ref_door, 4), "band": [round(lo, 4), round(hi, 4)]}
    mid = 0.5 * (lo + hi)
    if not ok.any():
        # 보닛과 문의 밝기가 서로 달라 허용 구간에 텍셀이 없으면 (승합차: 보닛이 어두운 사진), 문 밝기에 가장 가까운 텍셀을 쓴다
        ok = np.ones(cl.shape, dtype=bool)
        mid = ref_door
        info["fallback"] = "door_lum"
    idx = np.nonzero(ok)[0]
    j = idx[np.argmin(cs[idx] + 1e-3 * np.abs(cl[idx] - mid))]
    info.update({"texel": [int(cc[j]), int(cr[j])], "lum": round(float(cl[j]), 4), "std9": round(float(cs[j]), 4)})
    return np.array([(cc[j] + 0.5) / S, (cr[j] + 0.5) / S]), info


def bake_atlas(grid, nrm, zs, L, W, H, photos, arch, erase):
    """차체 텍스처 한 장을 굽는다. 차체는 전부 도색이다 (재질 분류 없음). 덮개 밑 메우기는 build_car에서 한다."""
    S = ATLAS
    px, py = np.meshgrid(np.arange(S), np.arange(S))
    u = (px + 0.5) / S
    v = (py + 0.5) / S
    out = np.zeros((S, S, 3))
    valid = np.zeros((S, S), dtype=bool)
    nst = grid.shape[0]

    body = v < BODY_V
    fi = np.clip(u[body] * (nst - 1), 0, nst - 1 - 1e-6)
    fj = np.clip(v[body] / BODY_V * LOOP, 0, LOOP - 1e-6)
    i0 = np.floor(fi).astype(int); ti = (fi - i0)[:, None]
    j0 = np.floor(fj).astype(int); tj = (fj - j0)[:, None]

    def bil(arr):
        return (arr[i0, j0] * (1 - ti) * (1 - tj) + arr[i0 + 1, j0] * ti * (1 - tj)
                + arr[i0, j0 + 1] * (1 - ti) * tj + arr[i0 + 1, j0 + 1] * ti * tj)

    P = bil(grid)
    Nb = bil(nrm)
    Nb = Nb / np.maximum(np.linalg.norm(Nb, axis=1, keepdims=True), 1e-9)
    col_b, ok_b = shade(P, Nb, photos, L, W, H)
    side_face = np.abs(Nb[:, 0]) > 0.4
    dark = np.zeros(len(P), dtype=bool)
    light = np.zeros(len(P), dtype=bool)
    for zc, yc, r in arch:                      # 표의 축: 검은 바퀴 자리
        dark |= side_face & (((P[:, 2] - zc) ** 2 + (P[:, 1] - yc) ** 2) < (ARCH_SCALE * r) ** 2)
    for zc, yc, r in erase:                     # 표에 없는 축: 차체 색으로 지운다
        light |= side_face & (((P[:, 2] - zc) ** 2 + (P[:, 1] - yc) ** 2) < (ARCH_SCALE * r) ** 2)
    under = col_b[side_face & (P[:, 1] < 0.35) & ~dark & ~light & ok_b]
    under_col = np.median(under, axis=0) if len(under) else np.full(3, 0.8)   # 남는 바퀴 자리: 하부 색
    col_b[dark] = 0.03
    col_b[light & ~dark] = under_col
    col_b[(~ok_b) & (P[:, 1] < 0.2) & ~dark & ~light] = 0.12   # 사진이 없는 차체 바닥: 어두운 하부 색 (흰 판 방지)
    valid[body] = ok_b | dark | light | ((~ok_b) & (P[:, 1] < 0.2))
    out[body] = col_b

    fr = (v >= BODY_V) & (u < 0.25)
    rr = (v >= BODY_V) & (u >= 0.25) & (u < 0.5)
    yf_ = H * (1 - (v[fr] - BODY_V) / (1 - BODY_V))
    yr_ = H * (1 - (v[rr] - BODY_V) / (1 - BODY_V))
    Pf = np.stack([(u[fr] / 0.25) * 2 * W - W, yf_, np.full(fr.sum(), zs[0])], axis=1)
    Pr = np.stack([W - ((u[rr] - 0.25) / 0.25) * 2 * W, yr_, np.full(rr.sum(), zs[-1])], axis=1)
    cf_, okf = shade(Pf, np.tile([0.0, 0.0, 1.0], (len(Pf), 1)), photos, L, W, H, cap=True)
    cr_, okr = shade(Pr, np.tile([0.0, 0.0, -1.0], (len(Pr), 1)), photos, L, W, H, cap=True)
    # 사진 밖 앞·뒤 덮개 텍셀: 가까운 색을 번지게 하지 않고 고정색으로 채운다 (아래는 어두운 하부, 위는 차체 흰색)
    cf_ = np.where(okf[:, None], cf_, np.where((yf_ < 0.3)[:, None], 0.12, 0.88))
    cr_ = np.where(okr[:, None], cr_, np.where((yr_ < 0.3)[:, None], 0.12, 0.88))
    out[fr] = cf_; valid[fr] = True
    out[rr] = cr_; valid[rr] = True

    if (~valid).any() and valid.any():
        ind = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        out = out[ind[0], ind[1]]
    # 자유 영역 패치: 번호판·사이드미러는 흰 패치, 손잡이는 어두운 패치, 방향지시등 대체 (호박색)
    for (cu, cv), val in ((WHITE_UV, 0.92), (DARK_UV, 0.10)):
        m = (np.abs(u - cu) < 0.03) & (np.abs(v - cv) < 0.04)
        out[m] = val
    m = (np.abs(u - AMBER_UV[0]) < 0.03) & (np.abs(v - AMBER_UV[1]) < 0.04)
    out[m] = AMBER_RGB
    return np.clip(out, 0.0, 1.0)


def blend_roof_band(atlas, grid, roof_rgb, y_ref, H, band_m=ROOF_BLEND_M):
    """지붕 UV 고정을 삼각형이 아니라 픽셀(텍셀) 단위로 한다. 높이 y_ref 위의 차체·앞뒤 덮개 텍셀은
    지붕 색 하나로 두고, y_ref 아래 band_m 구간은 텍셀의 3D 높이에 따라 원래 색에서 지붕 색으로 부드럽게 섞는다.
    삼각형 중심 높이로 가르면 경계 삼각형이 번갈아 고정돼 세로 줄무늬가 생긴다 (승합차 옆면 창 뒤)."""
    S = ATLAS
    px, py = np.meshgrid(np.arange(S), np.arange(S))
    u = (px + 0.5) / S
    v = (py + 0.5) / S
    nst = grid.shape[0]
    out = atlas.copy()
    roof = np.asarray(roof_rgb, dtype=np.float64)

    def mix(mask, y):
        w = np.clip((y - (y_ref - band_m)) / band_m, 0, 1)
        w = w * w * (3 - 2 * w)
        out[mask] = out[mask] * (1 - w[:, None]) + roof[None, :] * w[:, None]

    body = v < BODY_V
    fi = np.clip(u[body] * (nst - 1), 0, nst - 1 - 1e-6)
    fj = np.clip(v[body] / BODY_V * LOOP, 0, LOOP - 1e-6)
    i0 = np.floor(fi).astype(int); ti = fi - i0
    j0 = np.floor(fj).astype(int); tj = fj - j0
    y = (grid[i0, j0, 1] * (1 - ti) * (1 - tj) + grid[i0 + 1, j0, 1] * ti * (1 - tj)
         + grid[i0, j0 + 1, 1] * (1 - ti) * tj + grid[i0 + 1, j0 + 1, 1] * ti * tj)
    mix(body, y)
    # 앞·뒤 덮개 (u < 0.5, v >= BODY_V)도 같은 높이 기준으로 섞는다. 자유 영역 패치 (u >= 0.5)는 건드리지 않는다
    cap = (v >= BODY_V) & (u < 0.5)
    mix(cap, H * (1 - (v[cap] - BODY_V) / (1 - BODY_V)))
    return np.clip(out, 0.0, 1.0)


PARTS = {
    # mirror: 도색 정리 (car_paint)가 사진 속 미러 자리를 채울 때 쓰는 (z, y) 표 값. 미러 모델은 car_mirrors가 사진 다각형에서 만든다.
    "sedan": {"mirror": (0.90, 1.05), "plate_y": 0.43},
    "hatchback": {"mirror": (0.70, 1.05), "plate_y": 0.43},
    "suv": {"mirror": (0.95, 1.12), "plate_y": 0.45},
    "van": {"mirror": (1.25, 1.55), "plate_y": 0.55},
    "bus": {"mirror": (4.70, 2.30), "plate_y": 0.85},
    "truck": {"mirror": (2.90, 2.00), "plate_y": 0.60},
}


def build_car(args, report):
    kind = args.kind
    cfg = KINDS[kind]
    L, W, H = cfg["dims"]
    os.makedirs(args.work_dir, exist_ok=True)

    rgb_s, msk_s = load_side(args.side, H)
    rgb_f, msk_f = load_photo(args.front, FRONT_THR.get(kind, 0.14))   # 흰 범퍼가 배경과 대비 0.14 아래면 임계값을 낮춘다
    rgb_r, msk_r = load_photo(args.rear, REAR_THR.get(kind, 0.14))   # 흰 차체와 밝은 배경의 대비가 낮으면 임계값을 낮춘다
    if cfg["side_front"] == "right":
        rgb_s = rgb_s[:, ::-1].copy(); msk_s = msk_s[:, ::-1].copy()
    msk_f = cut_below(msk_f, photo_table(msk_f, "front", kind, H))   # 앞 사진 바닥 그림자 제거
    msk_r = cut_below(msk_r, photo_table(msk_r, "rear", kind, H))    # 뒤 사진 바닥 그림자 제거

    x0, y0, x1, y1 = bbox_of(msk_s)
    hpx = float(y1 - y0)
    ground = float(y1)

    # 바퀴 축: 사진 검출 -> 표 위치로 매핑 (점수가 낮으면 표 위치를 bbox에 비례 배치)
    peaks, r_det, score = detect_axles(rgb_s, msk_s, cfg, H)
    rear_table = float(np.mean(cfg["rear_zs"]))
    if score >= 0.6 and len(peaks) == 2:
        xf, xr = peaks
        method = "photo"
    else:
        xf = x0 + (L / 2 - cfg["front_z"]) / L * (x1 - x0)
        xr = x0 + (L / 2 - cfg["rear_zs"][0]) / L * (x1 - x0)
        method = "table"
    amap = AxleMap(x0, x1, xf, xr, L, cfg["front_z"], rear_table if kind == "truck" else cfg["rear_zs"][0])
    r_px = cfg["radius"] / H * hpx
    report["wheel_px"] = {"front": [round(float(xf), 1), round(float(ground - r_px), 1), round(float(r_px), 1)],
                          "rear": [round(float(xr), 1), round(float(ground - r_px), 1), round(float(r_px), 1)],
                          "ground_px": ground}

    zc, top_m, bot_m = side_profile(msk_s, amap, H, ground, y0, hpx, [xf, xr], r_px,
                                    rear_min_col_frac=0.55 if kind == "bus" else 0.0)
    yf, hf = front_width(msk_f, W, H, kind)
    wfun = lambda hh: np.interp(hh, yf, hf)
    wfun_r = None
    if kind in REAR_HALF_W:
        yr_t, hr_t = REAR_HALF_W[kind]
        wfun_r = lambda hh: np.interp(hh, yr_t, hr_t)

    n_st = N_ST_KIND.get(kind, N_ST)
    zs = np.linspace(L / 2, -L / 2, n_st)
    # 지붕 윤곽: 중앙값 필터로 튀는 정점을 없앤 뒤 완만하게 한다 (뒤 모서리의 뾰족한 조각 원인)
    tops = np.clip(ndi.gaussian_filter1d(ndi.median_filter(np.interp(zs, zc, top_m), size=7, mode="nearest"), 2.0, mode="nearest"), SILL + 0.3, H)
    bots = np.clip(np.interp(zs, zc, bot_m), SILL * 0.6, SILL + 0.1)
    if kind in ("bus", "van"):
        # 바퀴 그림자·바퀴 열 보간으로 꺼진 밑선을 편다 (버스 문 아래·앞바퀴 뒤 물결, 승합차 밑단 노치)
        bots = np.maximum(bots, SILL * 0.95)
        bots = ndi.gaussian_filter1d(bots, 1.2, mode="nearest")
    e_rear = np.clip((-zs - (L / 2 - 0.35)) / 0.35, 0, 1)      # 뒤 끝 아래 모서리를 올려 상자 바닥을 둥글린다 (뒤쪽만)
    bots = bots + 0.10 * e_rear ** 2

    # 바퀴 노드의 바깥 면 x = 차체 벽(앞 폭) + WHEEL_OUT. 바퀴 구간의 차체 벽은 이 값을 넘지 않는다.
    wheel_outer = float(wfun(cfg["radius"])) + WHEEL_OUT - 0.01   # 차체 벽은 바퀴 바깥 면보다 1 cm 안쪽
    clamps = [(z_ax, wheel_outer, cfg["radius"]) for z_ax in [cfg["front_z"]] + list(cfg["rear_zs"])]
    rings = build_rings(zs, tops, bots, wfun, L, wfun_r, clamps)
    rings = ndi.median_filter(rings, size=(5, 1, 1), mode="nearest")   # 단면 사이 한 칸짜리 튐 제거 (정점 방향)
    grid = grid_with_seam(rings)
    center = np.array([0.0, 0.6, 0.0])
    # 정점 검사: 이웃 단면 사이 이동량이 튀는 곳을 report에 남긴다
    # 2차 차분이 튀는 정점 = 뾰족한 조각 (단순 기울기는 실제 지붕 경사이므로 제외)
    d2 = np.linalg.norm(grid[2:, :LOOP] - 2 * grid[1:-1, :LOOP] + grid[:-2, :LOOP], axis=2)
    flat = np.argsort(-d2.ravel())[:6]
    report["ring_curv_med_m"] = round(float(np.median(d2)), 4)
    report["ring_curv_top"] = [[round(float(zs[i // LOOP + 1]), 2), int(i % LOOP), round(float(d2.ravel()[i]), 3)] for i in flat]
    si, sj = divmod(int(flat[0]), LOOP)
    report["curv_debug"] = [[round(float(zs[s]), 3), round(float(grid[s, sj, 0]), 3), round(float(grid[s, sj, 1]), 3), round(float(grid[s, sj, 2]), 3)] for s in range(max(si, 0), min(si + 4, grid.shape[0]))]
    nrm = grid_normals(grid, center)

    # 표의 축(검은 자리), 표에 없는 사진 축(지움)
    table_axles = [cfg["front_z"]] + list(cfg["rear_zs"])
    arch = [(z, cfg["radius"], cfg["radius"]) for z in table_axles]
    erase = []
    if kind == "truck":
        erase.append((rear_table, cfg["radius"], cfg["radius"]))

    # 사진 정규화: 차체 밝기 95% 분위수를 1로 두고, 사진마다 따로 한다. 가장자리 3 px는 쓰지 않는다.
    def norm_photo(rgb, msk, trim):
        """흰 차체(밝기 0.6 초과)의 중앙값을 WHITE_TARGET(sRGB 약 225)으로 맞춘다. 가장자리 trim px는 쓰지 않는다."""
        lum = rgb @ np.array([0.299, 0.587, 0.114])
        white = msk & (lum > 0.6)
        m = float(np.median(lum[white]))
        inner = ndi.binary_erosion(msk, structure=disk(trim))
        return np.clip(rgb * (WHITE_TARGET / max(m, 1e-3)), 0, 1), inner, m

    # 옆 사진 윗부분 가장자리의 어두운 외곽선 픽셀은 샘플에서 뺀다 (지붕선 검은 점선 원인)
    lum_s = rgb_s @ np.array([0.299, 0.587, 0.114])
    band = msk_s & ~ndi.binary_erosion(msk_s, structure=disk(20))
    upper = np.arange(msk_s.shape[0])[:, None] < (y0 + 25)
    msk_s_samp = msk_s & ~(band & upper & (lum_s < 0.45))
    rgb_s_n, msk_s_in, ref_s = norm_photo(rgb_s, msk_s_samp, SIDE_TRIM)
    rgb_f_n, msk_f_in, ref_f = norm_photo(rgb_f, msk_f, EDGE_TRIM)
    rgb_r_n, msk_r_in, ref_r = norm_photo(rgb_r, msk_r, EDGE_TRIM)
    tf = photo_table(msk_f, "front", kind, H)
    tr = photo_table(msk_r, "rear", kind, H)
    # 덮개 다각형 밑 사진 색은 주변 도색으로 바꾼다 (차체 텍스처에 유리·등화·트림 색이 번지지 않게). 덮개 쪽은 원래 사진을 쓴다
    decals, plates = car_decals.load_decals(args.regions or REGION_FILE, kind)
    if cfg["side_front"] == "right":   # 옆 사진을 뒤집었으니 옆 덮개 다각형의 열도 (너비 - 1 - 열)로 뒤집는다
        for d in decals:
            if d["view"] == "side":
                d["pts"] = np.column_stack([rgb_s.shape[1] - 1 - d["pts"][:, 0], d["pts"][:, 1]])
    mirror_px = car_decals.load_mirrors(args.regions or REGION_FILE, kind).get("side")   # 옆 미러 다각형 (혹 펴기용, 덮개와 같은 방향)
    if mirror_px is not None and cfg["side_front"] == "right":
        mirror_px = np.column_stack([rgb_s.shape[1] - 1 - mirror_px[:, 0], mirror_px[:, 1]])
    # 사진 좌우 중심은 짝 덮개 (등화, 방향지시등)의 중심 평균으로 두고, 반폭은 마스크 양 끝에서 재어 대칭으로 둔다
    cx_f = car_decals.photo_centre(decals, "front")
    cx_r = car_decals.photo_centre(decals, "rear")
    if cx_f is not None:
        tf = {**tf, "cols": car_decals.sym_cols(msk_f, cx_f)}
    if cx_r is not None:
        tr = {**tr, "cols": car_decals.sym_cols(msk_r, cx_r)}
    polys = {v: [d["pts"] for d in decals if d["view"] == v] for v in ("front", "side", "rear")}
    # 유리·등화 색 규칙은 텍스처 샘플에만 쓴다 (바퀴 원판은 원래 사진 색을 쓴다)
    photos = {
        "side": (stylize(car_decals.paint_fill(rgb_s_n, polys["side"])), msk_s_in, y0, ground, amap),
        "front": (stylize(car_decals.paint_fill(rgb_f_n, polys["front"]), HEAD_BOX[kind]), msk_f_in, np.asarray(tf["ys"], float), np.asarray(tf["rows"], float), tuple(tf["cols"])),
        "rear": (stylize(car_decals.paint_fill(rgb_r_n, polys["rear"])), msk_r_in, np.asarray(tr["ys"], float), np.asarray(tr["rows"], float), tuple(tr["cols"])),
    }
    # 앞 등 상자를 사진 좌표에서 3D (x, y)로 옮긴다 (shade와 같은 대응: 열 -> x, 행 -> y)
    fxl_, fxr_ = tf["cols"]
    head3d = []
    for hx0, hy0, hx1, hy1 in HEAD_BOX[kind]:
        xa = (hx0 - fxl_) / (fxr_ - fxl_) * W - W / 2
        xb = (hx1 - fxl_) / (fxr_ - fxl_) * W - W / 2
        ya = row_to_y(hy0, tf["rows"], tf["ys"])
        yb = row_to_y(hy1, tf["rows"], tf["ys"])
        head3d.append((min(xa, xb), max(xa, xb), min(ya, yb), max(ya, yb)))
    atlas = bake_atlas(grid, nrm, zs, L, W, H, photos, arch, erase)
    nst = n_st
    verts = [grid.reshape(-1, 3)]
    norms = [nrm.reshape(-1, 3)]
    ii, jj = np.meshgrid(np.arange(nst), np.arange(LOOP + 1), indexing="ij")
    uv_grid = np.stack([ii / (nst - 1), BODY_V * jj / LOOP], axis=-1).reshape(-1, 2)
    idx = []

    def gid(i, j):
        return i * (LOOP + 1) + j
    for i in range(nst - 1):
        for j in range(LOOP):
            a, b, c, d = gid(i, j), gid(i, j + 1), gid(i + 1, j + 1), gid(i + 1, j)
            idx += [a, b, c, a, c, d]
    base = nst * (LOOP + 1)
    cap_verts, cap_norms, cap_uvs, cap_idx = [], [], [], []
    for i, sgn in ((0, 1.0), (nst - 1, -1.0)):
        ctr = np.array([0.0, float(grid[i, :LOOP, 1].mean()), zs[i]])
        nvec = np.array([0.0, 0.0, sgn])

        def capuv(p):
            if sgn > 0:
                return (0.25 * (p[0] + W) / (2 * W), BODY_V + (1 - BODY_V) * (1 - p[1] / H))
            return (0.25 + 0.25 * (W - p[0]) / (2 * W), BODY_V + (1 - BODY_V) * (1 - p[1] / H))
        # 덮개: 중심 부채꼴 + 중간 고리 + 바깥 고리. 중간 고리가 있어야 경계 분할이 큰 부채꼴 삼각형을 자르지 않는다
        mids = [ctr + 0.5 * (grid[i, j] - ctr) for j in range(LOOP)]
        pts = [ctr] + mids + [grid[i, j] for j in range(LOOP)]
        start = base + len(cap_verts)
        for p in pts:
            cap_verts.append(p); cap_norms.append(nvec); cap_uvs.append(capuv(p))
        for j in range(LOOP):
            a, b = start + 1 + j, start + 1 + (j + 1) % LOOP
            cap_idx += [start, b, a] if sgn > 0 else [start, a, b]
        for j in range(LOOP):
            m0, m1 = start + 1 + j, start + 1 + (j + 1) % LOOP
            o0, o1 = start + 1 + LOOP + j, start + 1 + LOOP + (j + 1) % LOOP
            cap_idx += [m0, o0, o1, m0, o1, m1]
    all_v = np.concatenate([verts[0], np.asarray(cap_verts)])
    all_n = np.concatenate([norms[0], np.asarray(cap_norms)])
    all_uv = np.concatenate([uv_grid, np.asarray(cap_uvs)])
    all_i = np.asarray(idx + cap_idx, dtype=np.int64)
    tri_view = all_i.reshape(-1, 3)
    p0, p1, p2 = all_v[tri_view[:, 0]], all_v[tri_view[:, 1]], all_v[tri_view[:, 2]]
    cen = (p0 + p1 + p2) / 3
    n_ = np.cross(p1 - p0, p2 - p0)
    # 감김 방향: 삼각형 면 법선이 정점 법선 평균과 같은 쪽을 보게 한다 (중심 기준 판정은 지붕 모서리에서 뒤집혔다)
    flip = np.einsum("ij,ij->i", n_, (all_n[tri_view[:, 0]] + all_n[tri_view[:, 1]] + all_n[tri_view[:, 2]])) < 0
    tri_view[flip] = tri_view[flip][:, [0, 2, 1]]
    tri_mat = np.zeros(len(tri_view), dtype=np.int64)     # 모든 삼각형은 도색에서 시작한다. 재질은 아래 경계 분할로 정한다
    tri_pos = all_v[tri_view]
    tri_nrm = all_n[tri_view]
    tri_uvv = all_uv[tri_view]
    # 옆면 판정은 면 법선으로 한다 (바닥면 삼각형은 yz 투영 면적이 0이라 아치 자르기에서 빼야 한다)
    fn0 = np.cross(tri_pos[:, 1] - tri_pos[:, 0], tri_pos[:, 2] - tri_pos[:, 0])
    fn0 = fn0 / np.maximum(np.linalg.norm(fn0, axis=1, keepdims=True), 1e-12)
    side_t = np.abs(fn0[:, 0]) > 0.5
    # 측면 아치: 아치 원 (32각형)으로 자른다. 삼각형 단위 톱니를 없앤다
    tri_pos, tri_nrm, tri_uvv, tri_mat, side_t = carve_arches(
        tri_pos, tri_nrm, tri_uvv, tri_mat, side_t, [(zc, yc, r) for zc, yc, r in arch], ARCH_SCALE, M=32)
    # 바퀴 원통 (반지름 WHEEL_CYL_SCALE x r, 앞바퀴는 조향 30도를 위해 폭 양쪽 FRONT_STEER_M 여유) 안에 모두 든 차체 삼각형은 버린다.
    # 바퀴살 사이로 붉은 차체 조각이 보이지 않고 어두운 라이너만 남는다
    x_wheel_out = float(wfun(cfg["radius"])) + WHEEL_OUT
    drop_wheel = np.zeros(len(tri_pos), dtype=bool)
    for zc, yc, r in arch:
        margin = FRONT_STEER_M if zc == cfg["front_z"] else 0.0
        x_lo, x_hi = x_wheel_out - cfg["width"] - margin, x_wheel_out + margin
        rad = np.hypot(tri_pos[:, :, 1] - yc, tri_pos[:, :, 2] - zc)
        xa = np.abs(tri_pos[:, :, 0])
        drop_wheel |= ((rad < WHEEL_CYL_SCALE * r) & (xa >= x_lo) & (xa <= x_hi)).all(axis=1)
    keep_wheel = ~drop_wheel
    tri_pos, tri_nrm, tri_uvv, tri_mat, side_t = (a[keep_wheel] for a in (tri_pos, tri_nrm, tri_uvv, tri_mat, side_t))
    # 덮개: 재질 영역마다 얇은 면을 차체에 투사한다 (차체 삼각형은 자르지 않는다)
    def front_to_model(c, r):
        return (c - fxl_) / (fxr_ - fxl_) * W - W / 2, row_to_y(r, tf["rows"], tf["ys"])

    def rear_to_model(c, r):
        rxl_, rxr_ = tr["cols"]
        return W / 2 - (c - rxl_) / (rxr_ - rxl_) * W, row_to_y(r, tr["rows"], tr["ys"])

    zg = np.linspace(-L / 2, L / 2, 4001)
    cg = np.asarray(amap.col_of_z(zg), float)
    cg_order = np.argsort(cg)

    def side_to_model(c, r):
        return H * (1 - (r - y0) / (ground - y0)), np.interp(c, cg[cg_order], zg[cg_order])

    views = {
        "front": {"plane": "xy", "sides": [(1.0, (0.0, 0.0, 1.0))], "to_model": front_to_model,
                  "ppm": (fxr_ - fxl_) / W},
        "rear": {"plane": "xy", "sides": [(-1.0, (0.0, 0.0, -1.0))], "to_model": rear_to_model,
                 "ppm": (tr["cols"][1] - tr["cols"][0]) / W},
        "side": {"plane": "yz", "sides": [(1.0, (1.0, 0.0, 0.0)), (-1.0, (-1.0, 0.0, 0.0))],
                 "to_model": side_to_model, "ppm": abs(cg[-1] - cg[0]) / L},
    }
    shapes = {"front": rgb_f_n.shape[:2], "side": rgb_s_n.shape[:2], "rear": rgb_r_n.shape[:2]}
    dimg, dlayout, DW, DH = car_decals.make_decal_atlas(
        {"front": (car_decals.edge_fill(rgb_f_n, polys["front"]), msk_f),
         "side": (car_decals.edge_fill(paint_b_pillar_dark(rgb_s_n, [d["pts"] for d in decals if d["view"] == "side" and d["name"] == "b_pillar"]), polys["side"]), msk_s),
         "rear": (car_decals.edge_fill(rgb_r_n, polys["rear"]), msk_r)})
    # 덮개 경계에서 차체 삼각형을 자른다 (덮개 밑 차체 조각은 띠에 든 것만 버린다)
    car_decals.SPACING_SCALE = args.spacing_scale
    decal_geo, (tri_pos, tri_nrm, tri_uvv, tri_mat, side_t), regions, covered, pre_body = car_decals.project_decals(
        decals, views, shapes, lambda view, c, r: car_decals.decal_uv(dlayout, DW, DH, view, c, r),
        tri_pos, tri_nrm, tri_uvv, tri_mat, side_t, mirror=mirror_px)
    # 원거리 모델의 바탕: 누른 뒤 닫힌 차체 껍데기 (자르기 전 껍데기 정점마다 누르기 전후 가장 가까운 차체 정점의 이동을 옮긴다).
    # build_car_far.py가 읽는다
    np.savez(os.path.join(args.work_dir, f"{args.kind}_shell.npz"),
             verts=car_decals.transfer_shell(all_v, pre_body[0], tri_pos).astype(np.float64),
             faces=tri_view.astype(np.int64))
    # 방향지시등 면은 제 쪽에만 둔다 (car_signal_l은 x > 0, car_signal_r은 x < 0). 반대쪽 헤드라이트 자리에 섞인 삼각형은 뺀다
    for sig_mat, sig_sx in SIGNAL_SIDE.items():
        if sig_mat not in decal_geo:
            continue
        sp, sn, su = decal_geo[sig_mat]
        keep = sp.mean(axis=1)[:, 0] * sig_sx > 0
        report.setdefault("signal_wrong_side_dropped", {})[sig_mat] = int((~keep).sum())
        if keep.any():
            decal_geo[sig_mat] = (sp[keep], sn[keep], su[keep])
        else:
            del decal_geo[sig_mat]
    # 지붕 UV 고정: 도색 삼각형 중 높이가 ROOF_HEIGHT_FRAC x H보다 위인 것은 옆 중간 높이의 깨끗한 도색 텍셀 한 점으로 고정한다.
    # 기준은 높이 하나다. 법선으로 가르면 옆면과 지붕이 만나는 띠에서 삼각형마다 번갈아 적용돼 톱니 줄무늬가 생긴다 (승합차).
    # (옆 사진 윗부분의 검은 에어컨·몰딩 픽셀이 지붕에 번지는 것을 막는다. 텍스처는 그대로 둔다)
    tri_n_avg = tri_nrm.mean(axis=1)
    tri_n_avg = tri_n_avg / np.maximum(np.linalg.norm(tri_n_avg, axis=1, keepdims=True), 1e-12)
    tri_cy = tri_pos[:, :, 1].mean(axis=1)
    tri_cz = tri_pos[:, :, 2].mean(axis=1)
    mid_side = (tri_mat == MAT_PAINT) & side_t & (np.abs(tri_n_avg[:, 0]) > 0.9) & \
        (np.abs(tri_cy - 0.5 * H) < 0.05 * H) & (np.abs(tri_cz) < 0.25 * L)
    roof = (tri_mat == MAT_PAINT) & (tri_cy > ROOF_HEIGHT_FRAC * H)
    # 보닛: 앞쪽 위 도색 (지붕 UV 고정 텍셀의 밝기 기준)
    hood = (tri_mat == MAT_PAINT) & (tri_n_avg[:, 1] > ROOF_NY) & (tri_cz > 0.25 * L) & (tri_cy < 0.8 * H)
    mid_side, roof, hood = mid_side & ~covered, roof & ~covered, hood & ~covered   # 덮개 밑 차체는 샘플에서 뺀다
    # 차체 영역 (v < BODY_V)의 넓은 어두운 면만 올린다. 자유 영역 (표시등 색 칸)은 건드리지 않는다
    body_rows = np.zeros(atlas.shape[:2], dtype=bool)
    body_rows[: int(round(BODY_V * atlas.shape[0]))] = True
    side_zones = side_zones_from_regions(args.regions or REGION_FILE, kind, rgb_s, amap, ground, hpx, H)
    atlas = car_paint.clean_paint_atlas(atlas, body_rows, grid, arch, kind, side_zones=side_zones)
    # 지붕 UV 고정: 최종 아틀라스(도색 정리 뒤)에서 옆 중간 높이 도색 텍셀 하나를 고른다 (정리 뒤에 골라야 밝기가 맞다)
    roof_uv = None
    if mid_side.any() and roof.any():
        if kind == "truck":
            # 트럭은 보닛이 없어 문 밝기(0.878)가 지붕 흰색(1.0)과 다르다. 지붕 삼각형의 밝은 텍셀을 그대로 지붕 색으로 쓴다.
            ruv = tri_uvv[roof].reshape(-1, 2)
            tc = np.clip((ruv[:, 0] * ATLAS).astype(int), 0, ATLAS - 1)
            tr_ = np.clip((ruv[:, 1] * ATLAS).astype(int), 0, ATLAS - 1)
            rcol = atlas[tr_, tc]
            rlum = rcol.mean(axis=1)
            hi = rlum >= np.median(rlum)
            roof_rgb = np.median(rcol[hi], axis=0)
            ri = np.nonzero(hi)[0][int(np.argmin(np.abs(rlum[hi] - float(np.median(rlum[hi])))))]
            roof_uv = ruv[ri]
            roof_info = {"roof_median": round(float(np.median(rlum[hi])), 4), "texels": int(len(ruv))}
        else:
            door_uv = tri_uvv[mid_side].reshape(-1, 2)
            roof_uv, roof_info = pick_clean_uv(atlas, door_uv, tri_uvv[hood].reshape(-1, 2), door_uv)
            roof_rgb = atlas[int(roof_uv[1] * ATLAS), int(roof_uv[0] * ATLAS)]
        # 지붕 색은 텍셀 높이로 부드럽게 섞어 칠한다 (삼각형 UV 고정을 쓰지 않는다: 경계 삼각형 톱니 줄무늬 방지)
        atlas = blend_roof_band(atlas, grid, roof_rgb, ROOF_Y_REF_FRAC.get(kind, ROOF_HEIGHT_FRAC) * H, H)
        report["roof_uv"] = roof_info
    report["decal_cover_pct"] = car_decals.cover_check(regions, tri_pos)
    report["decal_check"] = car_decals.decal_summary(regions)
    report["symmetry_mm"] = car_decals.pair_check(regions)
    report["photo_cols"] = {"front": [float(v) for v in tf["cols"]], "rear": [float(v) for v in tr["cols"]]}
    buf = io.BytesIO()
    Image.fromarray((atlas * 255 + 0.5).astype(np.uint8), "RGB").save(buf, format="JPEG", quality=92, subsampling=0)
    atlas_jpeg = buf.getvalue()
    dbuf_d = io.BytesIO()
    Image.fromarray((dimg * 255 + 0.5).astype(np.uint8), "RGB").save(dbuf_d, format="JPEG", quality=92, subsampling=0)
    decal_jpeg = dbuf_d.getvalue()

    glb = GlbBuilder()
    samp = glb.add_sampler(wrap_s=33071, wrap_t=33071)
    body_tex = glb.add_texture(glb.add_image(atlas_jpeg, "image/jpeg", name="car_albedo"), samp)
    decal_tex = glb.add_texture(glb.add_image(decal_jpeg, "image/jpeg", name="car_decal_albedo"), samp)
    # 재질 7개는 아틀라스 한 장을 공유한다. 도색 색은 car_paint에만 곱한다 (유리·등화·트림은 사진 색 그대로).
    def body_material(name, factor, rough, metal, tex=None):
        return glb.add_material({
            "name": name,
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": body_tex if tex is None else tex},
                "baseColorFactor": factor,
                "metallicFactor": metal,
                "roughnessFactor": rough,
            },
        })
    one = [1.0, 1.0, 1.0, 1.0]
    glb_mats = {
        "car_paint": body_material("car_paint", [float(x) for x in args.paint] + [1.0], 0.4, 0.2),
        "car_glass": body_material("car_glass", one, 0.3, 0.0, decal_tex),       # 거칠기 0.3 이상으로 둔다. 반사 값은 게임 점등 쪽에서 정한다 (세단 뒤 창 흰 번짐 원인 후보)
        "car_light_front": body_material("car_light_front", one, 0.2, 0.0, decal_tex),
        "car_light_rear": body_material("car_light_rear", one, 0.25, 0.0, decal_tex),
        "car_signal_l": body_material("car_signal_l", one, 0.3, 0.0, decal_tex),
        "car_signal_r": body_material("car_signal_r", one, 0.3, 0.0, decal_tex),
        "car_trim": body_material("car_trim", one, 0.7, 0.0, decal_tex),
    }
    mat_paint = glb_mats["car_paint"]
    mat_trim = body_material("car_trim", one, 0.7, 0.0)     # 부품 (번호판·손잡이·아치 라이너)은 차체 아틀라스를 쓴다
    # 바퀴 텍스처·재질: car_wheels가 차종별 512 아틀라스(고무 트레드·옆면, 금속 살·허브, 브레이크)를 만든다.
    # 트레드 무늬가 둘레로 이어지도록 repeat 샘플러를 쓴다.
    wheel_samp = glb.add_sampler(wrap_s=10497, wrap_t=10497)
    wheel_tex = glb.add_texture(glb.add_image(car_wheels.wheel_texture_jpeg(kind), "image/jpeg", name="wheel_albedo"), wheel_samp)
    wheel_mat = glb.add_material({
        "name": "wheel",
        "pbrMetallicRoughness": {"baseColorTexture": {"index": wheel_tex},
                                 "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                 "metallicFactor": 0.0, "roughnessFactor": 0.8},
    })
    # 금속 부분 (살·림·허브·볼트·철제 판)과 어두운 부분 (안쪽 통·차단판), 브레이크 디스크는 텍스처 없는 재질이다
    # 장면에 환경 반사가 없어 금속도가 높으면 어두운 회색이 된다. 그래서 승용차 알로이는 밝은 은색을 금속도 낮게 준다
    alloy = car_wheels.STYLES[kind]["type"] == "alloy"
    metal_rgb, metal_m, metal_r = (((0.80, 0.81, 0.83), 0.15, 0.30) if alloy
                                   else ((0.55, 0.55, 0.55), 0.10, 0.45))
    wheel_mats = {"tire": wheel_mat}
    for tag, name, rgb, metal, rough in (("metal", "wheel_metal", metal_rgb, metal_m, metal_r),
                                         ("dark", "wheel_dark", (0.006, 0.006, 0.006), 0.0, 0.9),
                                         ("disc", "wheel_disc", (0.06, 0.06, 0.06), 0.2, 0.5)):
        wheel_mats[tag] = glb.add_material({
            "name": name,
            "pbrMetallicRoughness": {"baseColorFactor": [rgb[0], rgb[1], rgb[2], 1.0],
                                     "metallicFactor": metal, "roughnessFactor": rough},
        })

    body_prims = []
    tri_by_mat = {}
    for mi, mname in enumerate(MAT_NAMES):
        sel = tri_mat == mi
        cnt = int(sel.sum())
        tri_by_mat[mname] = cnt
        if cnt == 0:
            continue
        body_prims.append(make_primitive(glb, tri_pos[sel].reshape(-1, 3), tri_nrm[sel].reshape(-1, 3),
                                         tri_uvv[sel].reshape(-1, 2), np.arange(cnt * 3), glb_mats[mname]))

    # 부품: 차체 표면에 스냅한다 (목표 점에서 가장 가까운 차체 점을 찾는다). 거리 검사는 부품 점을 차체와 잰다.
    pp = PARTS[kind]
    body_tris = all_v[tri_view]
    body_fn = np.cross(body_tris[:, 1] - body_tris[:, 0], body_tris[:, 2] - body_tris[:, 0])
    body_fn = body_fn / np.maximum(np.linalg.norm(body_fn, axis=1, keepdims=True), 1e-12)

    def snap(target):
        d, pt, fid = closest_on_mesh(np.asarray(target, dtype=np.float64)[None], body_tris)
        return pt[0], body_fn[fid[0]]

    gaps = {}

    def add_gap(name, pts):
        d, _, _ = closest_on_mesh(np.asarray(pts, dtype=np.float64), body_tris)
        gaps.setdefault(name, []).append((float(d.min()), float(d.max())))

    extra = []
    wall_w = float(wfun(cfg["radius"])) + WHEEL_OUT - 0.01
    for zc, yc, r in arch:                           # 아치 안쪽 라이너 (차체 색 아닌 어두운 트림), 차체 아랫선 위쪽만
        y_min = float(np.interp(zc, zs[::-1], bots[::-1]))
        half = arch_span(yc, ARCH_SCALE * r, y_min)
        for sx in (1.0, -1.0):
            prim = arch_liner_prim(glb, sx, wall_w, yc, zc, ARCH_SCALE * r, DARK_UV, mat_trim, y_min=y_min)
            if prim is not None:
                extra.append(prim)
            if half is not None:
                ang = np.linspace(-half, half, 25)
                ring = np.stack([np.full(25, sx * (wall_w + 0.01)), yc + ARCH_SCALE * r * np.cos(ang),
                                 zc + ARCH_SCALE * r * np.sin(ang)], axis=1)
                add_gap("arch_liner", ring)
    # 사이드미러와 문 손잡이: car_regions.json의 mirror(정면·옆·후면)·handle 다각형으로 입체 부품을 만든다 (car_mirrors.py)
    mir_prims, mir_info = car_mirrors.mirror_handle_prims(
        glb, kind, cfg, args.regions or REGION_FILE,
        {"amap": amap, "ground": ground, "hpx": hpx, "H": H, "L": L, "W": W, "side_w": rgb_s.shape[1],
         "fcols": (fxl_, fxr_), "frows": tf["rows"], "fys": tf["ys"],
         "rcols": tuple(tr["cols"]), "rrows": tr["rows"], "rys": tr["ys"],
         "decal_layout": dlayout, "decal_size": (DW, DH)},
        {"paint": mat_paint, "trim": mat_trim, "glass": glb_mats["car_glass"]},
        body_tris, WHITE_UV, DARK_UV)
    extra += mir_prims
    if mir_info["mirror_pts"]:
        add_gap("mirror", np.asarray(mir_info["mirror_pts"], dtype=np.float64))
        report["mirror_z_m"] = round(float(mir_info["mirror_z_m"]), 3)
    if mir_info["handle_pts"]:
        add_gap("handle", np.asarray(mir_info["handle_pts"], dtype=np.float64))
    report["mirror_handle"] = mir_info["report"]
    # 번호판 (글자 없는 흰 판): 다각형이 있으면 그 중심과 크기를 쓴다, 없으면 표 값이다
    def plate_box_of(pts, view):
        c, r = pts[:, 0], pts[:, 1]
        if view == "front":
            x = (c - fxl_) / (fxr_ - fxl_) * W - W / 2
            y = row_to_y(r, tf["rows"], tf["ys"])
        else:
            rxl_, rxr_ = tr["cols"]
            x = W / 2 - (c - rxl_) / (rxr_ - rxl_) * W
            y = row_to_y(r, tr["rows"], tr["ys"])
        return (float((x.min() + x.max()) / 2), float((y.min() + y.max()) / 2),
                float(x.max() - x.min()), float(y.max() - y.min()))
    # 방향지시등 렌즈: 앞 등 상자의 바깥쪽 아래와 뒤 등 옆, 차체 표면에 스냅한 타원체
    sig_specs = []
    for x0, x1, y0_, y1_ in head3d:
        sx = 1.0 if x0 >= 0 else -1.0
        sig_specs.append((sx, (sx * (max(abs(x0), abs(x1)) - 0.03), y0_ + 0.3 * (y1_ - y0_), L / 2 + 0.15)))
    for sx in (1.0, -1.0):
        m_r = (tri_mat == MAT_LIGHT_R)
        if m_r.any():
            cen_r = tri_pos[m_r].mean(axis=1)
            side_r = cen_r[:, 0] * sx > 0
            if side_r.any():
                cx, cy = cen_r[side_r, 0].mean(), cen_r[side_r, 1].mean()
            else:
                cx, cy = sx * 0.7 * float(wfun(0.5 * H)), 0.55 * H
        else:
            cx, cy = sx * 0.7 * float(wfun(0.5 * H)), 0.55 * H
        sig_specs.append((sx, (cx * 0.95, cy, -L / 2 - 0.15)))
    poly_sig_sides = {sx for sx, name in ((1.0, "car_signal_l"), (-1.0, "car_signal_r")) if name in decal_geo}
    for sx, target in sig_specs:
        if sx in poly_sig_sides:                 # 다각형 면이 있으면 타원체 부품 대신 면을 쓴다
            continue
        P, N_s = snap(target)
        mat_sig = glb_mats["car_signal_l"] if sx > 0 else glb_mats["car_signal_r"]
        radii = (0.035, 0.02, 0.02)
        ctr = P + N_s * 0.008
        extra.append(ellipsoid_prim(glb, ctr, radii, AMBER_UV, mat_sig, seg=8, rings=4))
        add_gap("signal", box_corners(ctr, radii))
    report["part_gap_m"] = {k: [round(min(a for a, _ in v), 4), round(max(b for _, b in v), 4)] for k, v in gaps.items()}
    # 지붕 가장자리로 감싸 올라간 덮개 삼각형은 지우면 차체를 눌러 만든 홈이 드러난다.
    # 같은 자리를 차체 도색(깨끗한 지붕 텍셀)으로 다시 칠해 덮는다 (재질은 car_paint, 아틀라스는 차체 것).
    wrap_parts = []
    if roof_uv is not None:
        from scipy.spatial import cKDTree
        bk = grid[:, :LOOP, :].reshape(-1, 3)
        bn = nrm[:, :LOOP, :].reshape(-1, 3)
        kd = cKDTree(bk)

        def wrap_sel(dp, dn):
            tri = dp
            cen = tri.mean(axis=1)
            fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
            vn = dn.mean(axis=1)
            sg = np.sign(np.einsum("ij,ij->i", fn, vn)); sg[sg == 0] = 1.0
            fn = fn * sg[:, None]
            _, bi = kd.query(cen)
            bny = bn[bi, 1]; bnx = np.abs(bn[bi, 0])
            x, y, z = cen[:, 0], cen[:, 1], cen[:, 2]
            if kind == "bus":        # 지붕 앞뒤 돔으로 넘어온 유리 덮개
                return (fn[:, 1] > 0.45) & (y > 0.72 * H)
            if kind == "van":        # 앞유리 상단(지붕 앞 능선) + 옆 유리 상단 지붕 모서리
                return ((fn[:, 1] > 0.50) & (z > 0.9) & (y > 0.77 * H)) | \
                       ((np.abs(fn[:, 0]) > 0.50) & (fn[:, 1] > 0.20) & (y > 0.79 * H))
            if kind == "sedan":      # 지붕 가장자리 재도색은 창문을 지워 흰 구멍이 생겨 제외한다
                return np.zeros(len(y), dtype=bool)
            if kind == "truck":      # 트럭은 지붕 가장자리 도색만 섞는다 (앞유리 검은 테두리는 그대로 둔다)
                return np.zeros(len(y), dtype=bool)
            return np.zeros(len(y), dtype=bool)

        for mat_name in list(decal_geo.keys()):
            if mat_name not in ("car_glass", "car_trim"):
                continue
            dp, dn, du = decal_geo[mat_name]
            if len(dp) == 0:
                continue
            sel = wrap_sel(dp, dn)
            if sel.any():
                wrap_parts.append((dp[sel], dn[sel]))
                if (~sel).any():
                    decal_geo[mat_name] = (dp[~sel], dn[~sel], du[~sel])
                else:
                    del decal_geo[mat_name]
        if wrap_parts:
            wp = np.concatenate([p for p, _ in wrap_parts])
            # 법선은 덮개 것을 쓰지 않고 차체 격자 법선을 다시 찾는다 (유리 평면 법선은 어둡게 음영된다)
            _, wi = kd.query(wp.reshape(-1, 3))
            wn = bn[wi].reshape(wp.shape)
            wu = np.tile(roof_uv, (len(wp) * 3, 1))
            extra.append(make_primitive(glb, wp.reshape(-1, 3), wn.reshape(-1, 3), wu,
                                        np.arange(len(wp) * 3), mat_paint))
            report["decal_roof_repaint"] = int(len(wp))
    for mat_name, (dp, dn, du) in decal_geo.items():
        if mat_name in SIGNAL_SIDE and (dp.mean(axis=1)[:, 0] * SIGNAL_SIDE[mat_name] <= 0).any():
            raise SystemExit(f"{mat_name} 삼각형이 제 쪽(x 부호)에 없다")
        k = len(dp)
        extra.append(make_primitive(glb, dp.reshape(-1, 3), dn.reshape(-1, 3), du.reshape(-1, 2),
                                    np.arange(k * 3), glb_mats[mat_name]))
    body_mesh = glb.add_mesh(body_prims + extra, "car_body_mesh")
    body_node = glb.add_node({"name": "car_body", "mesh": body_mesh})

    wprims = car_wheels.wheel_prims(glb, cfg["radius"], cfg["width"], wheel_mats, kind)
    mesh_l = glb.add_mesh(wprims["L"], "wheel_L_mesh")
    mesh_r = glb.add_mesh(wprims["R"], "wheel_R_mesh")

    tags = ["F"] + [("R" if i == 0 else f"R{i + 1}") for i in range(len(cfg["rear_zs"]))]
    nodes = []
    report["wheel_nodes"] = []
    for ai, z_ax in enumerate([cfg["front_z"]] + list(cfg["rear_zs"])):
        y_w = cfg["radius"]
        wall_w = float(wfun(y_w))
        for side_name, sgn, mesh_i in (("L", 1, mesh_l), ("R", -1, mesh_r)):
            xn = sgn * (wall_w + WHEEL_OUT - cfg["width"] / 2)
            name = f"wheel_{tags[ai]}{side_name}"
            nodes.append(glb.add_node({"name": name, "mesh": mesh_i,
                                       "translation": [float(xn), float(y_w), float(z_ax)]}))
            report["wheel_nodes"].append({"name": name, "x": round(float(xn), 3),
                                          "y": round(float(y_w), 3), "z": round(float(z_ax), 3)})
    root = glb.add_node({"name": f"car_{kind}", "children": [body_node] + nodes})
    glb.gltf["scenes"] = [{"name": "scene", "nodes": [root]}]
    glb_bytes = glb.build()
    with open(args.out, "wb") as fh:
        fh.write(glb_bytes)

    report.update({
        "kind": kind,
        "dims_m": [L, W, H],
        "axle_method": method,
        "axle_score": round(score, 3),
        "axle_cols_px": [round(float(xf), 1), round(float(xr), 1)],
        "axle_map_z": [round(float(z), 3) for z in amap.zs],
        "table_axles_z": table_axles,
        "triangles_body_by_material": tri_by_mat,
        "triangles_total": int(sum(glb.gltf["accessors"][pr["indices"]]["count"] // 3
                                   for m in glb.gltf["meshes"] for pr in m["primitives"])),
        "materials": [m["name"] for m in glb.gltf["materials"]],
        "glb_bytes": len(glb_bytes),
        "paint_rgb": [float(x) for x in args.paint],
        "photo_ref_lum": [round(ref_s, 3), round(ref_f, 3), round(ref_r, 3)],
        "front_width_m": [round(float(hf.min()), 3), round(float(hf.max()), 3)],
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=sorted(KINDS), default="sedan")
    ap.add_argument("--side", required=True)
    ap.add_argument("--front", required=True)
    ap.add_argument("--rear", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--regions", default=None, help="재질 다각형 JSON (기본: tools/npc_3d/car_regions.json, 차종 항목이 없으면 휴리스틱)")
    ap.add_argument("--spacing-scale", type=float, default=1.0, help="덮개 격자 간격 배율 (삼각형 수 조절)")
    ap.add_argument("--paint", default=",".join(str(x) for x in PAINT_DEFAULT),
                    help="도색 baseColorFactor RGB (선형, 쉼표 구분). 흰 차체는 이 색이 된다.")
    args = ap.parse_args()
    args.paint = [float(x) for x in args.paint.split(",")]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    report = {"args": {k: (list(v) if isinstance(v, list) else v) for k, v in vars(args).items()}}
    build_car(args, report)
    with open(os.path.join(args.work_dir, "car_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
