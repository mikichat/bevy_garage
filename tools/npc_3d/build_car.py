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
from PIL import Image
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from glb_writer import GlbBuilder, make_primitive  # noqa: E402
from car_parts import (arch_liner_prim, box_corners, carve_arches, closest_on_mesh, ellipsoid_prim,  # noqa: E402
                        handle_prim, mirror_parts, plate_prim, split_by_field, wheel_prims, wiper_prim)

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
N_ST_KIND = {"suv": 64, "van": 64, "bus": 64, "truck": 64}   # 큰 차는 길이 방향 단면을 줄여 삼각형 8000개 이하를 지킨다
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


def side_profile(mask, amap, H, ground_px, top_px, hpx, wheel_cols, wheel_r_px):
    """옆 실루엣의 top(z), bot(z) (m). z 오름차순."""
    x0, y0, x1, y1 = bbox_of(mask)
    cols = np.arange(x0, x1 + 1)
    top_row = np.full(len(cols), np.nan)
    bot_row = np.full(len(cols), np.nan)
    for i, c in enumerate(cols):
        rows = np.where(mask[:, c])[0]
        if len(rows):
            top_row[i] = rows.min()
            bot_row[i] = rows.max()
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
    return acc / np.maximum(np.linalg.norm(acc, axis=-1, keepdims=True), 1e-12)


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
# 유리 아래 경계 (m): 이보다 낮은 어두운 부분은 그릴·범퍼 하단·문턱 몰딩이라 car_trim이다. 차종마다 창 아래 끝이 다르다.
GLASS_Y0 = {"sedan": 0.72, "hatchback": 0.72, "suv": 0.80, "van": 0.95, "bus": 1.00, "truck": 1.20}
# 수직 앞면에 앞 유리가 있는 차종: (x 반폭 비율, 유리 아래 y, 유리 위 y, 모서리 반지름). 이 상자 안의 앞면 텍셀만 유리다.
FRONT_GLASS = {"bus": (0.78, 1.55, 2.55, 0.25), "van": (0.80, 1.20, 1.90, 0.20), "truck": (0.80, 1.45, 2.40, 0.20)}
# 아틀라스 자유 영역 (u, v 중심): 흰 패치(번호판·사이드미러)와 어두운 패치(손잡이·와이퍼)
WHITE_UV = (0.57, 0.85)
DARK_UV = (0.71, 0.85)


def row_to_y(row, rows, ys):
    """사진 행 -> 모델 y (m). rows와 ys는 같은 순서의 표이다 (순서가 뒤집혀 있어도 된다)."""
    r = np.asarray(rows, float)
    yv = np.asarray(ys, float)
    o = np.argsort(r)
    return np.interp(row, r[o], yv[o])


def classify_texels(P, col, Nb, L, H, kind, head_boxes):
    """텍셀 재질 번호. P 위치, col 색(0..1), Nb 법선. head_boxes는 앞 등 3D 상자 (x0, x1, y0, y1) 목록이다."""
    lum = col @ np.array([0.299, 0.587, 0.114])
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    mat = np.full(len(P), MAT_PAINT, dtype=np.int64)
    dark = lum < 0.2
    red = (col[:, 0] - np.maximum(col[:, 1], col[:, 2])) > 0.15
    front = z > L / 2 - 0.9
    rear = z < -L / 2 + 0.9
    lamp_f = np.zeros(len(P), dtype=bool)
    for x0, x1, y0, y1 in head_boxes:
        lamp_f |= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    lamp_f &= front
    glass = dark & (y > GLASS_Y0[kind]) & ~front
    mat[dark] = MAT_TRIM
    mat[glass] = MAT_GLASS
    if kind in FRONT_GLASS:
        frac, y0g, y1g, rr = FRONT_GLASS[kind]
        hx = frac * KINDS[kind]["dims"][1] / 2
        qx = np.abs(x) - (hx - rr)
        qy = np.abs(y - (y0g + y1g) / 2) - ((y1g - y0g) / 2 - rr)
        sdf_w = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - rr
        mat[front & (sdf_w <= 0)] = MAT_GLASS
    mat[lamp_f] = MAT_LIGHT_F
    lamp_r = red & rear
    mat[lamp_r] = MAT_LIGHT_R
    sig = np.zeros(len(P), dtype=bool)
    for x0, x1, y0, y1 in head_boxes:
        w_ = x1 - x0
        if x0 >= 0:                                  # 차 왼쪽 (+X): 안쪽은 x가 작은 쪽
            sx0, sx1 = x0, x0 + 0.4 * w_
        else:                                        # 차 오른쪽 (-X): 안쪽은 x가 큰 쪽
            sx0, sx1 = x1 - 0.4 * w_, x1
        sig |= (x >= sx0) & (x <= sx1) & (y >= y0) & (y <= y0 + 0.5 * (y1 - y0))
    sig &= lamp_f
    mat[sig] = np.where(x[sig] > 0, MAT_SIG_L, MAT_SIG_R)
    return mat


REGION_FILE = os.path.join(HERE, "car_regions.json")   # 사람이 찍은 재질 다각형 (car-lights 워커가 만든다)
POLY_MATS = (MAT_GLASS, MAT_TRIM, MAT_LIGHT_F, MAT_LIGHT_R)   # 다각형으로 정하는 재질 (칠하는 순서)
VIEW_NAMES = ("side", "front", "rear")                 # 텍셀 소속 사진 번호 0, 1, 2


def load_regions(path, kind):
    """car_regions.json에서 차종의 사진별 재질 다각형을 읽는다. 차종 항목이 없으면 None (휴리스틱 재질을 쓴다).
    점은 사진 원본 픽셀 좌표다 (왼쪽 위가 원점, 픽셀 인덱스 좌표). 옆 사진 다각형은 좌우 차체가 같이 쓴다."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if kind not in data:
        return None
    out = {}
    for view in VIEW_NAMES:
        spec = data[kind].get(view)
        if spec is None:
            continue
        regs = []
        for r in spec["regions"]:
            name = r["material"]
            if name not in MAT_NAMES:
                raise ValueError(f"알 수 없는 재질 이름: {name}")
            m = MAT_NAMES.index(name)
            if m not in POLY_MATS:
                print(f"경고: {kind} {view} {r.get('name', '')} ({name})는 다각형 재질이 아니라서 무시한다", file=sys.stderr)
                continue
            regs.append((m, np.asarray(r["points"], float)))
        out[view] = (tuple(spec["size"]), regs)
    return out


def region_sdfs(spec, shape):
    """사진 한 장의 재질별 부호거리장 (안쪽 양수, 사진 px). 같은 재질의 다각형들은 합집합이다."""
    import cv2
    size, regs = spec
    assert (shape[1], shape[0]) == tuple(size), f"다각형 사진 크기 {size}와 사진 {shape[1]}x{shape[0]}가 다르다"
    out = {}
    for m in sorted({m for m, _ in regs}):
        canvas = np.zeros(shape, np.uint8)
        for mm, pts in regs:
            if mm == m:
                cv2.fillPoly(canvas, [np.round(pts * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
        inside = canvas.astype(bool)
        out[m] = ndi.distance_transform_edt(inside) - ndi.distance_transform_edt(~inside)
    return out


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


def dominant_view(Nn):
    """텍셀이 따를 사진 번호: 옆(|nx|가 큼) 0, 앞 1, 뒤 2. 지붕 (수평)은 -1 (사진 다각형 없음)."""
    flat = Nn[:, 1] > 0.93
    side = (np.abs(Nn[:, 0]) > np.abs(Nn[:, 2])) & ~flat
    lab = np.full(len(Nn), -1)
    lab[side] = 0
    lab[(~side) & (Nn[:, 2] > 0) & ~flat] = 1
    lab[(~side) & (Nn[:, 2] < 0) & ~flat] = 2
    return lab


def polygon_fields(P, lab, sdfs, photos, W, H):
    """텍셀마다 소속 사진의 다각형 거리장을 사진 좌표에서 샘플한다. 소속 사진에 다각형이 없으면 -1 (도색)이다."""
    out = {m: np.full(len(P), -1.0) for m in POLY_MATS}
    for vi, view in enumerate(VIEW_NAMES):
        sel = lab == vi
        if view not in sdfs or not sel.any():
            continue
        rows, cols = photo_px(view, P[sel], photos, W, H)
        for m, fld in sdfs[view].items():
            if m in out:
                out[m][sel] = ndi.map_coordinates(fld, [rows, cols], order=1, mode="nearest")
    return out


def swap_raw_glass(col, fb, raw_col):
    """유리·트림 다각형 안 텍셀은 사진 원색을 쓴다 (stylize가 어두운 무늬를 평평하게 만들기 때문이다)."""
    gt = (fb[MAT_GLASS] >= 0) | (fb[MAT_TRIM] >= 0)
    return np.where(gt[:, None], raw_col, col)


def bake_atlas(grid, nrm, zs, L, W, H, photos, arch, erase, kind, head_boxes, regions=None, photos_raw=None):
    """텍스처 한 장과 재질 지도를 굽는다. regions (차종의 다각형)가 있으면 재질은 다각형으로 정하고 텍셀 거리장 field_atlas를 돌려준다.
    없으면 사진 색 휴리스틱 (classify_texels)을 쓰고 field_atlas는 None이다."""
    S = ATLAS
    px, py = np.meshgrid(np.arange(S), np.arange(S))
    u = (px + 0.5) / S
    v = (py + 0.5) / S
    out = np.zeros((S, S, 3))
    matmap = np.zeros((S, S), dtype=np.int64)
    valid = np.zeros((S, S), dtype=bool)
    nst = grid.shape[0]
    field_atlas = None
    if regions is not None:
        sdfs = {vw: region_sdfs(regions[vw], photos[vw][0].shape[:2]) for vw in regions}
        field_atlas = {m: np.full((S, S), -1.0, dtype=np.float32) for m in POLY_MATS}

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
    if regions is None:
        out[body] = col_b
        matmap[body] = classify_texels(P, col_b, Nb, L, H, kind, head_boxes)
    else:
        fb = polygon_fields(P, dominant_view(Nb), sdfs, photos, W, H)
        raw_b, _ = shade(P, Nb, photos_raw, L, W, H)
        out[body] = swap_raw_glass(col_b, fb, raw_b)
        for m in POLY_MATS:
            field_atlas[m][body] = fb[m]

    fr = (v >= BODY_V) & (u < 0.25)
    rr = (v >= BODY_V) & (u >= 0.25) & (u < 0.5)
    yf_ = H * (1 - (v[fr] - BODY_V) / (1 - BODY_V))
    yr_ = H * (1 - (v[rr] - BODY_V) / (1 - BODY_V))
    Pf = np.stack([(u[fr] / 0.25) * 2 * W - W, yf_, np.full(fr.sum(), zs[0])], axis=1)
    Pr = np.stack([W - ((u[rr] - 0.25) / 0.25) * 2 * W, yr_, np.full(rr.sum(), zs[-1])], axis=1)
    cf_, okf = shade(Pf, np.tile([0.0, 0.0, 1.0], (len(Pf), 1)), photos, L, W, H, cap=True)
    cr_, okr = shade(Pr, np.tile([0.0, 0.0, -1.0], (len(Pr), 1)), photos, L, W, H, cap=True)
    # 사진 밖 앞·뒤 덮개 텍셀: 가까운 색을 번지게 하지 않고 고정색으로 채운다 (아래는 어두운 하부, 위는 차체 흰색)
    # 번진 밝은 색이 해치백 앞 판과 SUV 뒤 쐐기가 된 원인이었다
    cf_ = np.where(okf[:, None], cf_, np.where((yf_ < 0.3)[:, None], 0.12, 0.88))
    cr_ = np.where(okr[:, None], cr_, np.where((yr_ < 0.3)[:, None], 0.12, 0.88))
    if regions is not None:
        ff = polygon_fields(Pf, np.full(len(Pf), 1), sdfs, photos, W, H)
        fr_r = polygon_fields(Pr, np.full(len(Pr), 2), sdfs, photos, W, H)
        raw_f, _ = shade(Pf, np.tile([0.0, 0.0, 1.0], (len(Pf), 1)), photos_raw, L, W, H, cap=True)
        raw_r, _ = shade(Pr, np.tile([0.0, 0.0, -1.0], (len(Pr), 1)), photos_raw, L, W, H, cap=True)
        cf_ = swap_raw_glass(cf_, ff, np.where(okf[:, None], raw_f, cf_))
        cr_ = swap_raw_glass(cr_, fr_r, np.where(okr[:, None], raw_r, cr_))
        for m in POLY_MATS:
            field_atlas[m][fr] = ff[m]
            field_atlas[m][rr] = fr_r[m]
    out[fr] = cf_; valid[fr] = True
    out[rr] = cr_; valid[rr] = True
    if regions is None:
        matmap[fr] = classify_texels(Pf, cf_, np.tile([0.0, 0.0, 1.0], (len(Pf), 1)), L, H, kind, head_boxes)
        matmap[rr] = classify_texels(Pr, cr_, np.tile([0.0, 0.0, -1.0], (len(Pr), 1)), L, H, kind, head_boxes)

    if (~valid).any() and valid.any():
        ind = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        out = out[ind[0], ind[1]]
        matmap = matmap[ind[0], ind[1]]
    # 자유 영역 패치: 번호판·사이드미러는 흰 패치, 손잡이·와이퍼는 어두운 패치를 쓴다 (채움 뒤에 그린다)
    for (cu, cv), val in ((WHITE_UV, 0.92), (DARK_UV, 0.10)):
        m = (np.abs(u - cu) < 0.03) & (np.abs(v - cv) < 0.04)
        out[m] = val
    if regions is not None:
        matmap = np.zeros((S, S), dtype=np.int64)
        for m in reversed(POLY_MATS):           # 앞에 칠한 재질이 우선이다 (split_materials 순서와 같다)
            matmap[field_atlas[m] >= 0] = m
    return np.clip(out, 0.0, 1.0), matmap, field_atlas


PARTS = {
    "sedan": {"mirror": (0.90, 1.05), "handles": (1.00, [0.85, -0.55]), "plate_y": 0.43, "wiper": (1.20, 1.00)},
    "hatchback": {"mirror": (0.70, 1.05), "handles": (1.00, [0.55, -0.60]), "plate_y": 0.43, "wiper": (0.95, 1.00)},
    "suv": {"mirror": (0.95, 1.12), "handles": (1.10, [0.95, -0.65]), "plate_y": 0.45, "wiper": (1.30, 1.15)},
    "van": {"mirror": (1.25, 1.55), "handles": (1.20, [0.90, -0.20]), "plate_y": 0.55, "wiper": (2.00, 1.50)},
    "bus": {"mirror": (4.70, 2.30), "handles": (1.30, [4.60]), "plate_y": 0.85, "wiper": (5.15, 2.00)},
    "truck": {"mirror": (2.90, 2.00), "handles": (1.20, [2.10]), "plate_y": 0.60, "wiper": (3.35, 1.90)},
}


def _chaikin(p):
    """닫힌 다각선을 Chaikin 방식으로 한 번 깎아 매끈하게 한다."""
    q = 0.75 * p + 0.25 * np.roll(p, -1, axis=0)
    r = 0.25 * p + 0.75 * np.roll(p, -1, axis=0)
    out = np.empty((2 * len(p), 2))
    out[0::2] = q
    out[1::2] = r
    return out


def smooth_sdf(mask):
    """재질 마스크의 윤곽을 등고선으로 뽑고 단순화 (Douglas-Peucker, 허용 1.2 텍셀)와 Chaikin 평활 3회를 거친 뒤,
    그 다각형의 부호거리장을 돌려준다 (안쪽 양수, 텍셀 단위). 등고선 점을 그대로 쓰지 않으려는 것이다."""
    import cv2
    from skimage import measure
    field = ndi.gaussian_filter(mask.astype(np.float64), 3.0)
    canvas = np.zeros(mask.shape, dtype=bool)
    for c in measure.find_contours(field, 0.5):
        if len(c) < 8:
            continue
        poly = measure.approximate_polygon(c, tolerance=1.2)
        if len(poly) < 4:
            continue
        for _ in range(3):
            poly = _chaikin(poly)
        pts = np.round(poly[:, ::-1] * 16).astype(np.int32)     # (x=열, y=행), 1/16 텍셀 정밀도
        tmp = np.zeros(mask.shape, dtype=np.uint8)
        cv2.fillPoly(tmp, [pts], 1, lineType=cv2.LINE_8, shift=4)
        canvas ^= tmp.astype(bool)                               # 홀은 짝수 규칙으로 뺀다
    if not canvas.any():
        return np.full(mask.shape, -1.0)
    din = ndi.distance_transform_edt(canvas)
    dout = ndi.distance_transform_edt(~canvas)
    return din - dout


def trim_texture(atlas, sdf_g, sdf_t):
    """차 트림·유리가 함께 쓰는 1024 텍스처. 두 재질 영역 안은 사진 색을 쓰고, 그 안의 밝은 차체 픽셀은 0.55배로 누른다.
    영역 밖은 가장 가까운 영역 색으로 채운다 (도색 흰색이 번지지 않게). 자유 패치 (흰, 어두운)는 같은 자리에 다시 그린다."""
    S = ATLAS // 2
    reg = (sdf_g > 0) | (sdf_t > 0)
    col = atlas.reshape(S, 2, S, 2, 3).mean(axis=(1, 3))
    regd = reg.reshape(S, 2, S, 2).mean(axis=(1, 3)) >= 0.5
    lum = col @ np.array([0.299, 0.587, 0.114])
    col = np.where((regd & (lum > 0.7))[..., None], col * 0.55, col)
    idx = ndi.distance_transform_edt(~regd, return_distances=False, return_indices=True)
    out = col[idx[0], idx[1]]
    uu = (np.arange(S)[None, :] + 0.5) / S
    vv = (np.arange(S)[:, None] + 0.5) / S
    for (cu, cv), val in ((WHITE_UV, 0.92), (DARK_UV, 0.10)):
        m = (np.abs(uu - cu) < 0.03) & (np.abs(vv - cv) < 0.04)
        out[m] = val
    return np.clip(out, 0.0, 1.0)


def split_materials(pos, nrm, uv, mat, matmap, fields=None):
    """재질 경계로 삼각형을 나눈다. fields가 있으면 다각형 거리장 (텍셀 기준 부호거리), 없으면 재질 마스크의 평활 거리장을 쓴다.
    재질 0 (도색)에서 시작해 유리, 트림, 등화 순서로 칠한다."""
    pos_l, nrm_l, uv_l, mat_l = list(pos), list(nrm), list(uv), list(mat)
    for m in (MAT_GLASS, MAT_TRIM, MAT_LIGHT_F, MAT_LIGHT_R):
        field = fields[m] if fields is not None else smooth_sdf(matmap == m)
        nP, nN, nU, nM = [], [], [], []
        for k in range(len(pos_l)):
            if mat_l[k] != MAT_PAINT:
                nP.append(pos_l[k]); nN.append(nrm_l[k]); nU.append(uv_l[k]); nM.append(mat_l[k])
                continue
            f = ndi.map_coordinates(field, [uv_l[k][:, 1] * ATLAS - 0.5, uv_l[k][:, 0] * ATLAS - 0.5],
                                    order=1, mode="nearest")
            if (f >= 0).all():
                nP.append(pos_l[k]); nN.append(nrm_l[k]); nU.append(uv_l[k]); nM.append(m)
            elif (f < 0).all():
                nP.append(pos_l[k]); nN.append(nrm_l[k]); nU.append(uv_l[k]); nM.append(MAT_PAINT)
            else:
                ins, outs = split_by_field(pos_l[k], nrm_l[k], uv_l[k], f)
                for pp_, nn_, uu_ in ins:
                    nP.append(pp_); nN.append(nn_); nU.append(uu_); nM.append(m)
                for pp_, nn_, uu_ in outs:
                    nP.append(pp_); nN.append(nn_); nU.append(uu_); nM.append(MAT_PAINT)
        pos_l, nrm_l, uv_l, mat_l = nP, nN, nU, nM
    return np.asarray(pos_l), np.asarray(nrm_l), np.asarray(uv_l), np.asarray(mat_l)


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

    zc, top_m, bot_m = side_profile(msk_s, amap, H, ground, y0, hpx, [xf, xr], r_px)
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
    # 유리·등화 색 규칙은 텍스처 샘플에만 쓴다 (바퀴 원판은 원래 사진 색을 쓴다)
    photos = {
        "side": (stylize(rgb_s_n), msk_s_in, y0, ground, amap),
        "front": (stylize(rgb_f_n, HEAD_BOX[kind]), msk_f_in, np.asarray(tf["ys"], float), np.asarray(tf["rows"], float), tuple(tf["cols"])),
        "rear": (stylize(rgb_r_n), msk_r_in, np.asarray(tr["ys"], float), np.asarray(tr["rows"], float), tuple(tr["cols"])),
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
    regions = load_regions(args.regions or REGION_FILE, kind)
    photos_raw = None if regions is None else {
        "side": (rgb_s_n, msk_s_in, y0, ground, amap),
        "front": (rgb_f_n, msk_f_in, np.asarray(tf["ys"], float), np.asarray(tf["rows"], float), tuple(tf["cols"])),
        "rear": (rgb_r_n, msk_r_in, np.asarray(tr["ys"], float), np.asarray(tr["rows"], float), tuple(tr["cols"])),
    }
    atlas, matmap, fields = bake_atlas(grid, nrm, zs, L, W, H, photos, arch, erase, kind, head3d, regions, photos_raw)
    # 디버그: 재질 지도 (색 = 재질 번호) 를 작업 폴더에 남긴다
    pal = np.array([[0.85, 0.85, 0.85], [0.2, 0.6, 1.0], [1.0, 1.0, 0.3], [1.0, 0.2, 0.2],
                    [1.0, 0.6, 0.0], [0.6, 1.0, 0.0], [0.1, 0.1, 0.1]])
    Image.fromarray((pal[matmap] * 255).astype(np.uint8)).save(os.path.join(args.work_dir, "mat_map.png"))
    buf = io.BytesIO()
    Image.fromarray((atlas * 255 + 0.5).astype(np.uint8), "RGB").save(buf, format="JPEG", quality=92, subsampling=0)
    atlas_jpeg = buf.getvalue()

    # 바퀴 원판: 앞축 사진 자리에서 자른다 (반지름은 표 값 비율)
    half = WHEEL_HALF * r_px
    gx = np.linspace(-half, half, WHEEL_TEX)
    GX, GY = np.meshgrid(gx, gx)
    disc = np.clip(sample_channels(rgb_s_n, (ground - r_px) + GY, xf + GX), 0, 1)
    disc[-12:, -12:] = 0.0
    dbuf = io.BytesIO()
    Image.fromarray((disc * 255 + 0.5).astype(np.uint8), "RGB").save(dbuf, format="JPEG", quality=92)
    disc_jpeg = dbuf.getvalue()

    glb = GlbBuilder()
    samp = glb.add_sampler(wrap_s=33071, wrap_t=33071)
    body_tex = glb.add_texture(glb.add_image(atlas_jpeg, "image/jpeg", name="car_albedo"), samp)
    # 트림·유리 텍스처: 다각형이 없는 차종만 쓴다 (반해상도 한 장, 두 재질이 공유). 다각형이 있으면 유리·트림은 아틀라스 원색을 쓴다
    if fields is None:
        sdf_g_all = smooth_sdf(matmap == MAT_GLASS)
        sdf_t_all = smooth_sdf(matmap == MAT_TRIM)
        tbuf = io.BytesIO()
        Image.fromarray((trim_texture(atlas, sdf_g_all, sdf_t_all) * 255 + 0.5).astype(np.uint8), "RGB").save(
            tbuf, format="JPEG", quality=92, subsampling=0)
        trim_tex = glb.add_texture(glb.add_image(tbuf.getvalue(), "image/jpeg", name="car_trim_albedo"), samp)
        gt_tex = trim_tex
    else:
        gt_tex = body_tex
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
    AMBER = [1.0, 0.55, 0.12, 1.0]                  # 방향지시등 렌즈 색 (렌즈 UV는 흰 패치)
    glb_mats = {
        "car_paint": body_material("car_paint", [float(x) for x in args.paint] + [1.0], 0.4, 0.2),
        "car_glass": body_material("car_glass", one, 0.3, 0.0, gt_tex),       # 거칠기 0.3 이상으로 둔다. 반사 값은 게임 점등 쪽에서 정한다 (세단 뒤 창 흰 번짐 원인 후보)
        "car_light_front": body_material("car_light_front", one, 0.2, 0.0),
        "car_light_rear": body_material("car_light_rear", one, 0.25, 0.0),
        "car_signal_l": body_material("car_signal_l", AMBER, 0.3, 0.0),
        "car_signal_r": body_material("car_signal_r", AMBER, 0.3, 0.0),
        "car_trim": body_material("car_trim", one, 0.7, 0.0, gt_tex),
    }
    mat_paint = glb_mats["car_paint"]
    mat_trim = glb_mats["car_trim"]
    wheel_tex = glb.add_texture(glb.add_image(disc_jpeg, "image/jpeg", name="wheel_albedo"), samp)
    wheel_mat = glb.add_material({
        "name": "wheel",
        "pbrMetallicRoughness": {"baseColorTexture": {"index": wheel_tex},
                                 "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                 "metallicFactor": 0.0, "roughnessFactor": 0.8},
    })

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
    side_t = np.abs(tri_nrm.mean(axis=1)[:, 0]) > 0.5
    # 측면 아치: 아치 원 (32각형)으로 자른다. 삼각형 단위 톱니를 없앤다
    tri_pos, tri_nrm, tri_uvv, tri_mat, side_t = carve_arches(
        tri_pos, tri_nrm, tri_uvv, tri_mat, side_t, [(zc, yc, r) for zc, yc, r in arch], ARCH_SCALE, M=32)
    # 재질 경계: 부드럽게 흐린 재질 마스크의 0 등고선을 따라 삼각형을 자른다 (선형 보간, 경계는 매끈한 선)
    tri_pos, tri_nrm, tri_uvv, tri_mat = split_materials(tri_pos, tri_nrm, tri_uvv, tri_mat, matmap, fields)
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
    for zc, yc, r in arch:                           # 아치 안쪽 라이너 (차체 색 아닌 어두운 트림)
        for sx in (1.0, -1.0):
            extra.append(arch_liner_prim(glb, sx, wall_w, yc, zc, ARCH_SCALE * r, DARK_UV, mat_trim))
            ang = np.linspace(0, 2 * math.pi, 25)
            ring = np.stack([np.full(25, sx * (wall_w + 0.01)), yc + ARCH_SCALE * r * np.cos(ang),
                             zc + ARCH_SCALE * r * np.sin(ang)], axis=1)
            add_gap("arch_liner", ring)
    # 사이드미러: 앞 유리 앞 열 뒤쪽 (앞문 앞 모서리), 차체 표면에 스냅
    mz, my = pp["mirror"]
    report["mirror_z_m"] = round(float(mz), 3)
    for sx in (1.0, -1.0):
        P, _ = snap((sx * (float(wfun(my)) + 0.25), my, mz))
        prims, pts = mirror_parts(glb, sx, P, WHITE_UV, mat_paint)
        extra += prims
        add_gap("mirror", pts)
    # 번호판 (글자 없는 흰 판)
    for zf, sgn in ((L / 2 + 0.009, 1.0), (-L / 2 - 0.009, -1.0)):
        extra.append(plate_prim(glb, pp["plate_y"], zf, WHITE_UV, mat_trim))
        add_gap("plate", box_corners([0.0, pp["plate_y"], zf], [0.26, 0.055, 0.006]))
    # 문 손잡이
    hy, hz_list = pp["handles"]
    for hz in hz_list:
        for sx in (1.0, -1.0):
            hw_ = float(wfun(hy))
            extra.append(handle_prim(glb, sx, hw_, hy, hz, DARK_UV, mat_trim))
            add_gap("handle", box_corners([sx * (hw_ + 0.01), hy, hz], [0.01, 0.012, 0.06]))
    # 앞 와이퍼: 차체 표면에 눕힌다
    wz, wy = pp["wiper"]
    for sx in (1.0, -1.0):
        Pw, Nw = snap((sx * 0.24, wy, wz))
        ctr = Pw + Nw * 0.008
        extra.append(wiper_prim(glb, float(ctr[0]), float(ctr[1]), float(ctr[2]), DARK_UV, mat_trim))
        add_gap("wiper", box_corners(ctr, [0.23, 0.008, 0.012]))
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
    for sx, target in sig_specs:
        P, N_s = snap(target)
        mat_sig = glb_mats["car_signal_l"] if sx > 0 else glb_mats["car_signal_r"]
        radii = (0.035, 0.02, 0.02)
        ctr = P + N_s * 0.008
        extra.append(ellipsoid_prim(glb, ctr, radii, WHITE_UV, mat_sig, seg=8, rings=4))
        add_gap("signal", box_corners(ctr, radii))
    report["part_gap_m"] = {k: [round(min(a for a, _ in v), 4), round(max(b for _, b in v), 4)] for k, v in gaps.items()}
    body_mesh = glb.add_mesh(body_prims + extra, "car_body_mesh")
    body_node = glb.add_node({"name": "car_body", "mesh": body_mesh})

    wprims = wheel_prims(glb, cfg["radius"], cfg["width"], wheel_mat)
    mesh_l = glb.add_mesh([wprims["L"]], "wheel_L_mesh")
    mesh_r = glb.add_mesh([wprims["R"]], "wheel_R_mesh")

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
