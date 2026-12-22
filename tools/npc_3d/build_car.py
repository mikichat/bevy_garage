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

N_ST = 56
LOOP = 14
S_LEVELS = (0.0, 0.3, 0.6, 0.85, 1.0)
CORNER_R = 0.5      # 앞뒤 모서리 구간 길이 (m)
CORNER_I = 0.15     # 앞뒤 끝에서 줄이는 폭 (m)
SILL = 0.22
ATLAS = 1024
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
        # 앞 등: 사진의 전조등 명암을 그대로 쓰되 어두운 렌즈 범위로 낮춰 도색이 물들지 않게 한다
        box = np.zeros(lum.shape)
        for x0, y0, x1, y1 in head_boxes:
            box[y0:y1, x0:x1] = 1.0
        w = np.clip(ndi.gaussian_filter(box, 4.0) * 1.8, 0, 1)
        lens = 0.08 + 0.25 * np.clip(lum / 0.9, 0, 1)
        out = out * (1 - w[..., None]) + lens[..., None] * w[..., None]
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


def build_rings(zs, tops, bots, wfun, L, wfun_r=None, clamps=()):
    rings = np.zeros((len(zs), LOOP, 3))
    for i, (z, top, bot) in enumerate(zip(zs, tops, bots)):
        wz = wfun
        if wfun_r is not None and z < 0:
            s = min(-z / (L / 2), 1.0)                 # 앞에서 뒤 끝까지 선형으로 뒤쪽 폭으로 옮긴다
            wz = (lambda hh, s=s: (1 - s) * wfun(hh) + s * wfun_r(hh))
        hs = bot + (top - bot) * np.asarray(S_LEVELS)
        ws = [halfwidth(h, z, wz, L) for h in hs]
        for zc, outer, rad in clamps:                  # 바퀴 구간: 차체 벽이 바퀴 바깥 면보다 안쪽이 되게 자른다
            if abs(z - zc) <= rad:
                ws = [min(w, outer) if h <= 2 * rad + 0.05 else w for w, h in zip(ws, hs)]
        wt = halfwidth(top, z, wz, L)
        pts = [(ws[k], hs[k], z) for k in range(5)]
        for t in (0.5, 0.0, -0.5):
            pts.append((t * wt, top + 0.02 * (1 - 4 * t * t), z))
        pts.append((-wt, top, z))
        pts += [(-ws[k], hs[k], z) for k in (3, 2, 1, 0)]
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
    if cap:
        ws = np.zeros_like(ws); wt = np.zeros_like(wt)
        wf = (nz > 0).astype(float); wr = (nz < 0).astype(float)

    rgb_s, msk_s, s_top, s_gnd, amap = photos["side"]
    cols_s = np.clip(amap.col_of_z(z), 0, rgb_s.shape[1] - 1)
    rows_s = s_top + np.clip(1 - y / H, 0, 1) * (s_gnd - s_top)
    cs = sample_channels(rgb_s, rows_s, cols_s)
    ws = ws * ndi.map_coordinates(msk_s.astype(float), [rows_s, cols_s], order=0, mode="nearest")
    side_only = (np.abs(nx) > 0.5) & (ws > 1e-3)     # 옆 사진이 있는 옆면(창 포함)은 옆 사진만 쓴다: 지붕 색 번짐과 가장자리 검은 점선 차단
    wf = np.where(side_only, 0.0, wf)
    wr = np.where(side_only, 0.0, wr)
    wt = np.where(side_only, 0.0, wt)
    front_corner = side_only & (z > L / 2 - 0.35)     # 앞 모서리: 옆 사진 대신 앞 사진만 써서 헤드라이트 이중 표시를 막는다
    wf = np.where(front_corner, ws, wf)
    ws = np.where(front_corner, 0.0, ws)

    rgb_f, msk_f, fys, frows, (fxl, fxr) = photos["front"]
    cols_f = fxl + np.clip((x + W / 2) / W, 0, 1) * (fxr - fxl)
    rows_f = np.interp(y, fys, frows)
    cf = sample_channels(rgb_f, rows_f, cols_f)
    wf = wf * ndi.map_coordinates(msk_f.astype(float), [rows_f, cols_f], order=0, mode="nearest")

    rgb_r, msk_r, rys, rrows, (rxl, rxr) = photos["rear"]
    cols_r = rxl + np.clip((W / 2 - x) / W, 0, 1) * (rxr - rxl)
    rows_r = np.interp(y, rys, rrows)
    cr = sample_channels(rgb_r, rows_r, cols_r)
    wr = wr * ndi.map_coordinates(msk_r.astype(float), [rows_r, cols_r], order=0, mode="nearest")

    tot = ws + wf + wr + wt
    col = ws[:, None] * cs + wf[:, None] * cf + wr[:, None] * cr + wt[:, None] * 1.0
    col = col / np.maximum(tot, 1e-9)[:, None]
    return col, tot > 1e-4


def bake_atlas(grid, nrm, zs, L, W, H, photos, arch, erase):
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
    out[body] = col_b
    valid[body] = ok_b | dark | light | ((~ok_b) & (P[:, 1] < 0.2))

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
    out[fr] = cf_; valid[fr] = True
    out[rr] = cr_; valid[rr] = True

    if (~valid).any() and valid.any():
        ind = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        out = out[ind[0], ind[1]]
    return np.clip(out, 0.0, 1.0)


def wheel_prims(glb, radius, width, material):
    seg = 24
    ang = np.linspace(0, 2 * math.pi, seg + 1)
    hw = width / 2
    k = 2 * WHEEL_HALF * radius
    prims = {}
    for name, sgn in (("L", 1.0), ("R", -1.0)):
        tris, uvs = [], []

        def pt(xv, a):
            return np.array([xv, radius * math.cos(a), radius * math.sin(a)])

        def disc_uv(p):
            uu = 0.5 - p[2] / k if sgn > 0 else 0.5 + p[2] / k
            return (float(np.clip(uu, 0.02, 0.96)), float(np.clip(0.5 - p[1] / k, 0.02, 0.96)))

        for s in range(seg):
            a0, a1 = ang[s], ang[s + 1]
            for t in ((pt(-hw, a0), pt(hw, a0), pt(hw, a1)), (pt(-hw, a0), pt(hw, a1), pt(-hw, a1))):
                tris.append(t); uvs.append([(0.985, 0.985)] * 3)
        for sx in (hw, -hw):
            c = np.array([sx, 0.0, 0.0])
            for s in range(seg):
                a0, a1 = ang[s], ang[s + 1]
                t = (c, pt(sx, a0), pt(sx, a1))
                tris.append(t); uvs.append([disc_uv(p) for p in t])
        tri = np.asarray(tris, dtype=np.float64)
        uv = np.asarray(uvs, dtype=np.float64)
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        flip = np.einsum("ij,ij->i", n, tri.mean(1)) < 0
        tri[flip] = tri[flip][:, [0, 2, 1]]
        uv[flip] = uv[flip][:, [0, 2, 1]]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        prims[name] = make_primitive(glb, tri.reshape(-1, 3), np.repeat(n, 3, axis=0),
                                     uv.reshape(-1, 2), np.arange(len(tri) * 3), material)
    return prims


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

    zs = np.linspace(L / 2, -L / 2, N_ST)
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
    atlas = bake_atlas(grid, nrm, zs, L, W, H, photos, arch, erase)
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
    body_mat = glb.add_material({
        "name": "car_paint",
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": body_tex},
            "baseColorFactor": [float(x) for x in args.paint] + [1.0],
            "metallicFactor": 0.2,
            "roughnessFactor": 0.4,
        },
    })
    wheel_tex = glb.add_texture(glb.add_image(disc_jpeg, "image/jpeg", name="wheel_albedo"), samp)
    wheel_mat = glb.add_material({
        "name": "wheel",
        "pbrMetallicRoughness": {"baseColorTexture": {"index": wheel_tex},
                                 "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                 "metallicFactor": 0.0, "roughnessFactor": 0.8},
    })

    nst = N_ST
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
        pts = [ctr] + [grid[i, j] for j in range(LOOP)]
        start = base + len(cap_verts)
        for p in pts:
            cap_verts.append(p); cap_norms.append(nvec); cap_uvs.append(capuv(p))
        for j in range(LOOP):
            a, b = start + 1 + j, start + 1 + (j + 1) % LOOP
            cap_idx += [start, b, a] if sgn > 0 else [start, a, b]
    all_v = np.concatenate([verts[0], np.asarray(cap_verts)])
    all_n = np.concatenate([norms[0], np.asarray(cap_norms)])
    all_uv = np.concatenate([uv_grid, np.asarray(cap_uvs)])
    all_i = np.asarray(idx + cap_idx, dtype=np.int64)
    tri_view = all_i.reshape(-1, 3)
    p0, p1, p2 = all_v[tri_view[:, 0]], all_v[tri_view[:, 1]], all_v[tri_view[:, 2]]
    cen = (p0 + p1 + p2) / 3
    n_ = np.cross(p1 - p0, p2 - p0)
    flip = np.einsum("ij,ij->i", n_, cen - center) < 0
    tri_view[flip] = tri_view[flip][:, [0, 2, 1]]
    body_prim = make_primitive(glb, all_v, all_n, all_uv, tri_view.reshape(-1), body_mat)
    body_mesh = glb.add_mesh([body_prim], "car_body_mesh")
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
        "triangles_body": int(len(all_i) // 3),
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
