# 옆·앞·뒤 사진의 실루엣과 바퀴 위치로 차종별 단일 메시 차량 GLB를 만드는 빌더 (텍스처 1장, 재질 1개, 바퀴 노드 4개 이상)
"""차량 빌더 (차종 6종: sedan, hatchback, suv, van, bus, truck).

입력: 옆(side), 앞(front), 뒤(rear) 사진 (배경 회색, 또는 알파가 있는 컷아웃).
방법:
  1. 옆 사진에서 위 윤곽 top(z)과 아래 윤곽 bot(z)을, 앞 사진에서 높이별 반폭 w(y)를 뽑는다.
     거울·안테나는 열림(opening)으로 지우고, 앞 사진 반폭은 좌우 평균을 쓴다.
     옆 사진의 어두운 타이어 덩어리 두 개로 바퀴 중심·반지름을 찾는다.
  2. z 방향 N개 단면마다 14점 고리를 만든다: 바닥, 문 하단, 벨트, 지붕 모서리, 지붕 중앙.
     반폭 = w(y)를 평면 모서리(반지름 0.5 m)로 줄여 앞뒤 끝을 둥글게 만든다. 앞뒤 끝은 덮개로 막는다.
  3. 텍스처 하나(1024): 텍셀마다 표면 위치와 법선을 구하고, 옆(z,y)·앞(x,y)·뒤(x,y) 사진을 정사영으로 읽는다.
     가중치는 |nx|^4, max(nz,0)^4, max(-nz,0)^4이고 기운 유리면은 앞·뒤 사진을 우선한다.
     거의 위를 보는 면은 흰 차체 색으로 채운다. 사진 색은 흰 차체가 1이 되게 정규화한다. 바퀴 자리는 검은 원이다.
  4. 재질은 하나다. base_color는 텍스처 x baseColorFactor(도색 색)다. 흰 차체는 도색 색, 유리·타이어는 검게 남는다.
  5. 바퀴는 노드 4개다. 텍스처는 옆 사진의 바퀴 원판을 잘라 쓰고 타이어는 검은 구석을 쓴다.
     바퀴는 차체 벽보다 2.5 cm 바깥에 둔다.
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
from make_cutout import make_matte  # noqa: E402

# 차종별 치수 (길이 Z, 폭 X, 높이 Y), 앞축 z, 뒤축 z 목록, 바퀴 반지름·폭 (world/src/vehicle.rs와 같은 값).
# side_front: 옆 사진에서 앞쪽이 있는 쪽 (left = 이미지 왼쪽).
KINDS = {
    "sedan": {"dims": (4.6, 1.8, 1.45), "front_z": 1.40, "rear_zs": (-1.45,), "radius": 0.33, "width": 0.22, "side_front": "left"},
    "hatchback": {"dims": (3.9, 1.75, 1.5), "front_z": 1.15, "rear_zs": (-1.25,), "radius": 0.31, "width": 0.20, "side_front": "left"},
    "suv": {"dims": (4.8, 1.95, 1.8), "front_z": 1.45, "rear_zs": (-1.48,), "radius": 0.39, "width": 0.24, "side_front": "left"},
    "van": {"dims": (5.2, 2.0, 2.3), "front_z": 1.65, "rear_zs": (-1.70,), "radius": 0.40, "width": 0.24, "side_front": "right"},
    "bus": {"dims": (11.5, 2.5, 3.2), "front_z": 3.60, "rear_zs": (-3.40,), "radius": 0.50, "width": 0.30, "side_front": "right"},
    "truck": {"dims": (7.5, 2.4, 3.0), "front_z": 2.35, "rear_zs": (-1.35, -2.55), "radius": 0.48, "width": 0.30, "side_front": "left"},
}

N_ST = 56                                 # z 방향 단면 수
LOOP = 14                                 # 단면 고리 점 수 (바닥 중앙 포함)
S_LEVELS = (0.0, 0.3, 0.6, 0.85, 1.0)     # 바닥 -> 문 하단 -> 벨트 -> 지붕 모서리 (높이 비율)
CORNER_R = 0.5                            # 평면 모서리 반지름 (m)
SILL = 0.22                               # 차체 하단 높이 (m)
ATLAS = 1024
BODY_V = 0.75                             # 아틀라스 위쪽 0..0.75는 차체, 아래쪽은 앞·뒤 덮개
WHEEL_TEX = 256
WHEEL_HALF = 1.08                         # 바퀴 원판 자르기 반경 배수
ARCH_SCALE = 1.08                         # 차체 바퀴 자리 검은 원 반경 배수
WHEEL_GAP = 0.025                         # 차체 벽에서 바퀴 안쪽 면까지 거리 (m)
PAINT_DEFAULT = (1.0, 1.0, 1.0)


def disk(r):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= r * r


def clean_mask(m, r=4):
    """열림으로 안테나·거울 같은 얇은 돌출을 지우고, 가장 큰 덩어리만 남긴다."""
    m = ndi.binary_opening(m, structure=disk(r))
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    return ndi.binary_fill_holes(m)


def load_silhouette(path, work_dir, tag, lumdist=False):
    """사진과 차 실루엣 마스크를 돌려준다 (rgb 0..1, mask). 알파가 없으면 make_matte로 배경을 뺀다."""
    arr = np.asarray(Image.open(path).convert("RGBA"))
    rgb = arr[..., :3].astype(np.float64) / 255.0
    if arr[..., 3].min() < 128:
        m = arr[..., 3] > 127
    else:
        lum = rgb @ np.array([0.299, 0.587, 0.114])
        if lumdist:
            # 앞 사진: 테두리 밝기(배경)와 차이가 큰 픽셀을 차로 본다 (흰 차체와 어두운 유리·타이어 모두 잡힌다)
            bg = float(np.median(np.concatenate([lum[:24].ravel(), lum[-24:].ravel()])))
            m = np.abs(lum - bg) > 0.14
            m = ndi.binary_closing(m, structure=disk(6))
        else:
            out = os.path.join(work_dir, f"{tag}_matte.png")
            make_matte(path, out)
            m = np.asarray(Image.open(out).convert("RGBA"))[..., 3] > 127
    return rgb, clean_mask(m)


def bbox_of(mask):
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def find_wheels(rgb, mask, cfg, L, H):
    """바퀴 축 목록 (중심 x, 중심 y, 반지름 px)과 방법.

    사진: 차 아랫부분의 어두운 픽셀 열 분포에서 두 봉우리를 찾아 앞·뒤 바퀴 중심 x로 쓴다 (2축 차만).
    실패하면 vehicle.rs 표의 축 위치를 bbox에 비례해 놓는다 (method = table).
    반지름은 표 값을 쓴다. 바닥은 bbox 아랫변이다."""
    x0, y0, x1, y1 = bbox_of(mask)
    hpx = float(y1 - y0)
    r_px = cfg["radius"] / H * hpx
    zs_axle = [cfg["front_z"]] + list(cfg["rear_zs"])
    if len(zs_axle) == 2:
        lum = rgb @ np.array([0.299, 0.587, 0.114])
        band = int(y0 + 0.78 * hpx)
        prof = ndi.gaussian_filter1d(((lum < 0.25) & mask)[band:y1 + 1].sum(0).astype(float), 6)
        peaks = []
        for c in np.argsort(-prof):
            if all(abs(c - q) > 0.2 * (x1 - x0) for q in peaks):
                peaks.append(int(c))
            if len(peaks) == 2:
                break
        if len(peaks) == 2:
            peaks.sort()
            zs_photo = [L / 2 - (q - x0) / (x1 - x0) * L for q in peaks]
            if all(abs(zp - zt) < 0.3 for zp, zt in zip(zs_photo, zs_axle)):
                return [(float(q), float(y1 - r_px), float(r_px)) for q in peaks], "profile"
    out = []
    for z in zs_axle:
        cx = x0 + (L / 2 - z) / L * (x1 - x0)
        out.append((float(cx), float(y1 - r_px), float(r_px)))
    return out, "table"


def side_profiles(mask, wheels, L, H):
    """옆 실루엣의 top(z), bot(z) (m). 반환: z 오름차순 배열과 축척 정보."""
    x0, y0, x1, y1 = bbox_of(mask)
    ground = float(np.mean([cy + r for _, cy, r in wheels]))
    hpx = ground - y0
    cols = np.arange(x0, x1 + 1)
    top_row = np.full(len(cols), np.nan)
    bot_row = np.full(len(cols), np.nan)
    for i, c in enumerate(cols):
        rows = np.where(mask[:, c])[0]
        if len(rows):
            top_row[i] = rows.min()
            bot_row[i] = rows.max()
    on_wheel = np.zeros(len(cols), dtype=bool)
    for cx, _, r in wheels:
        on_wheel |= np.abs(cols - cx) < 1.15 * r
    bot_row[on_wheel] = np.nan
    top_row = np.interp(cols, cols[~np.isnan(top_row)], top_row[~np.isnan(top_row)])
    bot_row = np.interp(cols, cols[~np.isnan(bot_row)], bot_row[~np.isnan(bot_row)])
    top_row = ndi.gaussian_filter1d(top_row, 3.0, mode="nearest")
    bot_row = ndi.gaussian_filter1d(bot_row, 3.0, mode="nearest")
    top_m = (ground - top_row) / hpx * H
    bot_m = np.clip((ground - bot_row) / hpx * H, SILL * 0.6, None)
    z_of_col = L / 2 - (cols - x0) / (x1 - x0) * L
    o = np.argsort(z_of_col)
    return z_of_col[o], top_m[o], bot_m[o], {"ground_px": ground, "top_px": float(y0), "hpx": hpx,
                                             "bbox": (x0, y0, x1, y1)}


def front_profile(mask, W, H):
    """앞 실루엣의 높이별 반폭 w(y) (m). 좌우 평균, y 오름차순. 반환: (y, w, bbox)."""
    x0, y0, x1, y1 = bbox_of(mask)
    rows = np.arange(y0, y1 + 1)
    cc = (x0 + x1) / 2.0
    half = np.full(len(rows), np.nan)
    for i, r in enumerate(rows):
        xs = np.where(mask[r])[0]
        if len(xs):
            half[i] = ((xs.max() - cc) + (cc - xs.min())) / 2.0
    good = ~np.isnan(half)
    half = np.interp(np.arange(len(rows)), np.where(good)[0], half[good])
    half_m = half * (W / (x1 - x0 + 1))
    y_m = (y1 - rows) / (y1 - y0) * H
    o = np.argsort(y_m)
    ys, hs = y_m[o], ndi.gaussian_filter1d(half_m[o], 6.0, mode="nearest")
    return ys, hs, (x0, y0, x1, y1)


def halfwidth(hh, z, wfun, L):
    """높이 hh, 위치 z의 반폭. 앞뒤 끝 CORNER_R 구간은 평면 모서리 원호로 줄인다."""
    w = float(wfun(hh))
    d = abs(z) - (L / 2 - CORNER_R)
    if d <= 0:
        return w
    corner = (w - CORNER_R) + math.sqrt(max(0.0, CORNER_R ** 2 - d ** 2))
    return max(0.02, min(w, corner))


def build_rings(zs, tops, bots, wfun, L):
    """(N, 14, 3) 단면 고리. 순서: 오른쪽 바닥->지붕 모서리, 지붕 안쪽 3점, 왼쪽 모서리->바닥 위 한 점, 바닥 중앙."""
    rings = np.zeros((len(zs), LOOP, 3))
    for i, (z, top, bot) in enumerate(zip(zs, tops, bots)):
        hs = bot + (top - bot) * np.asarray(S_LEVELS)
        ws = [halfwidth(h, z, wfun, L) for h in hs]
        wt = halfwidth(top, z, wfun, L)
        pts = [(ws[k], hs[k], z) for k in range(5)]
        for t in (0.5, 0.0, -0.5):
            pts.append((t * wt, top + 0.02 * (1 - 4 * t * t), z))
        pts.append((-wt, top, z))
        pts += [(-ws[k], hs[k], z) for k in (3, 2, 1, 0)]
        pts.append((0.0, bot, z))
        rings[i] = np.asarray(pts, dtype=np.float64)
    return rings


def grid_with_seam(rings):
    """고리 14점 뒤에 첫 점을 복제해 (N, 15, 3) 격자로 만든다 (UV 이음매용)."""
    return np.concatenate([rings, rings[:, :1, :]], axis=1)


def grid_normals(grid, center):
    """격자 정점 법선 (바깥 방향). 인접 사각형의 면 법선을 더한다."""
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
    """(H, W, C) 이미지를 (rows, cols) 좌표에서 쌍선형 보간한다."""
    return np.stack([ndi.map_coordinates(img[..., c], [rows, cols], order=1, mode="nearest")
                     for c in range(img.shape[-1])], axis=-1)


def shade(P, Nn, photos, L, W, H, cap=False):
    """표면 위치와 법선에서 사진 색을 가중 평균한다. 반환: (색 N x 3, 유효 여부 N)."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    nx, ny, nz = Nn[:, 0], Nn[:, 1], Nn[:, 2]
    ws = np.abs(nx) ** 4
    wf = np.maximum(nz, 0) ** 4
    wr = np.maximum(-nz, 0) ** 4
    wt = np.maximum(ny, 0) ** 4 * (1 - np.clip(4 * np.abs(nz), 0, 1))
    tilt = (np.abs(nz) > 0.25) & (ny > 0.15)          # 기운 유리면: 앞·뒤 사진 우선
    wf = np.where(tilt & (nz > 0), wf * 4, wf)
    wr = np.where(tilt & (nz < 0), wr * 4, wr)
    ws = np.where(tilt, ws * 0.2, ws)
    wt = np.where(tilt, 0.0, wt)
    if cap:
        ws = np.zeros_like(ws); wt = np.zeros_like(wt)
        wf = (nz > 0).astype(float); wr = (nz < 0).astype(float)

    rgb_s, msk_s, (sx0, sy0, sx1, sy1), s_top, s_gnd = photos["side"]
    cols_s = sx0 + np.clip((L / 2 - z) / L, 0, 1) * (sx1 - sx0)
    rows_s = s_top + np.clip(1 - y / H, 0, 1) * (s_gnd - s_top)
    cs = sample_channels(rgb_s, rows_s, cols_s)
    ws = ws * ndi.map_coordinates(msk_s.astype(float), [rows_s, cols_s], order=0, mode="nearest")

    rgb_f, msk_f, (fx0, fy0, fx1, fy1) = photos["front"]
    cols_f = fx0 + np.clip((x + W / 2) / W, 0, 1) * (fx1 - fx0)
    rows_f = fy0 + np.clip(1 - y / H, 0, 1) * (fy1 - fy0)
    cf = sample_channels(rgb_f, rows_f, cols_f)
    wf = wf * ndi.map_coordinates(msk_f.astype(float), [rows_f, cols_f], order=0, mode="nearest")

    rgb_r, msk_r, (rx0, ry0, rx1, ry1) = photos["rear"]
    cols_r = rx0 + np.clip((W / 2 - x) / W, 0, 1) * (rx1 - rx0)
    rows_r = ry0 + np.clip(1 - y / H, 0, 1) * (ry1 - ry0)
    cr = sample_channels(rgb_r, rows_r, cols_r)
    wr = wr * ndi.map_coordinates(msk_r.astype(float), [rows_r, cols_r], order=0, mode="nearest")

    tot = ws + wf + wr + wt
    col = ws[:, None] * cs + wf[:, None] * cf + wr[:, None] * cr + wt[:, None] * 1.0
    col = col / np.maximum(tot, 1e-9)[:, None]
    return col, tot > 1e-4


def bake_atlas(grid, nrm, zs, L, W, H, photos, arch, ref):
    """1024 아틀라스. 위쪽(v<BODY_V)은 차체 격자를 보간해 텍셀마다 위치·법선을 얻고, 아래쪽은 앞·뒤 덮개다."""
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
    hit = np.zeros(len(P), dtype=bool)
    for zc, yc, r in arch:
        hit |= (np.abs(Nb[:, 0]) > 0.4) & (((P[:, 2] - zc) ** 2 + (P[:, 1] - yc) ** 2) < (ARCH_SCALE * r) ** 2)
    col_b[hit] = 0.03
    out[body] = col_b
    valid[body] = ok_b | hit

    fr = (v >= BODY_V) & (u < 0.25)
    rr = (v >= BODY_V) & (u >= 0.25) & (u < 0.5)
    yf_ = H * (1 - (v[fr] - BODY_V) / (1 - BODY_V))
    yr_ = H * (1 - (v[rr] - BODY_V) / (1 - BODY_V))
    Pf = np.stack([(u[fr] / 0.25) * 2 * W - W, yf_, np.full(fr.sum(), zs[0])], axis=1)
    Pr = np.stack([W - ((u[rr] - 0.25) / 0.25) * 2 * W, yr_, np.full(rr.sum(), zs[-1])], axis=1)
    cf_, okf = shade(Pf, np.tile([0.0, 0.0, 1.0], (len(Pf), 1)), photos, L, W, H, cap=True)
    cr_, okr = shade(Pr, np.tile([0.0, 0.0, -1.0], (len(Pr), 1)), photos, L, W, H, cap=True)
    out[fr] = cf_; valid[fr] = okf
    out[rr] = cr_; valid[rr] = okr

    if (~valid).any() and valid.any():
        ind = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        out = out[ind[0], ind[1]]
    return np.clip(out / ref, 0.0, 1.0)


def wheel_prims(glb, radius, width, material):
    """바퀴 메시 두 개(왼쪽용·오른쪽용). 트레드는 검은 구석을 쓰고, 양면은 원판 텍스처를 쓴다."""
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
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        flip = np.einsum("ij,ij->i", n, tri.mean(1)) < 0          # 중심 밖으로 향하게
        tri[flip] = tri[flip][:, [0, 2, 1]]
        uv = np.asarray(uvs, dtype=np.float64)
        uv[flip] = uv[flip][:, [0, 2, 1]]
        prims[name] = make_primitive(glb, tri.reshape(-1, 3), np.repeat(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), 3, axis=0) / np.maximum(np.repeat(
            np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1), 3)[:, None], 1e-12),
            uv.reshape(-1, 2), np.arange(len(tri) * 3), material)
    return prims


def build_car(args, report):
    kind = args.kind
    cfg = KINDS[kind]
    L, W, H = cfg["dims"]
    os.makedirs(args.work_dir, exist_ok=True)

    rgb_s, msk_s = load_silhouette(args.side, args.work_dir, "side")
    rgb_f, msk_f = load_silhouette(args.front, args.work_dir, "front", lumdist=True)
    rgb_r, msk_r = load_silhouette(args.rear, args.work_dir, "rear")
    if cfg["side_front"] == "right":                       # 앞이 오른쪽에 있으면 좌우를 뒤집어 앞을 왼쪽으로 맞춘다
        rgb_s = rgb_s[:, ::-1].copy(); msk_s = msk_s[:, ::-1].copy()
    wheels, wheel_method = find_wheels(rgb_s, msk_s, cfg, L, H)  # x 오름차순 = 왼쪽(앞) 먼저

    zc, top_m, bot_m, sp = side_profiles(msk_s, wheels, L, H)
    yf, hf, fbox = front_profile(msk_f, W, H)
    wfun = lambda hh: np.interp(hh, yf, hf)

    zs = np.linspace(L / 2, -L / 2, N_ST)
    tops = np.clip(ndi.gaussian_filter1d(np.interp(zs, zc, top_m), 1.5, mode="nearest"), SILL + 0.3, H)
    bots = np.clip(np.interp(zs, zc, bot_m), SILL * 0.6, SILL + 0.1)

    rings = build_rings(zs, tops, bots, wfun, L)
    grid = grid_with_seam(rings)
    center = np.array([0.0, 0.6, 0.0])
    nrm = grid_normals(grid, center)

    # 바퀴 축과 반지름 (사진 기준), 바퀴 자리 검은 원
    x0s, _, x1s, _ = sp["bbox"]
    axles = []
    for cx, cy, r_px in wheels:
        z_w = L / 2 - (cx - x0s) / (x1s - x0s) * L
        r_m = r_px / sp["hpx"] * H
        axles.append({"z": float(z_w), "radius": float(r_m)})
    arch = [(a["z"], a["radius"], a["radius"]) for a in axles]
    radius = float(np.mean([a["radius"] for a in axles]))

    # 사진 정보 묶음과 색 기준 (차체 흰색 95% 분위수를 1로 둔다)
    lum_s = rgb_s @ np.array([0.299, 0.587, 0.114])
    ref = max(float(np.percentile(lum_s[msk_s], 95)), 0.5)
    xs_f = bbox_of(msk_f); xs_r = bbox_of(msk_r)
    photos = {
        "side": (rgb_s, msk_s, sp["bbox"], sp["top_px"], sp["ground_px"]),
        "front": (rgb_f, msk_f, fbox),
        "rear": (rgb_r, msk_r, xs_r),
    }
    atlas = bake_atlas(grid, nrm, zs, L, W, H, photos, arch, ref)
    buf = io.BytesIO()
    Image.fromarray((atlas * 255 + 0.5).astype(np.uint8), "RGB").save(buf, format="JPEG", quality=92, subsampling=0)
    atlas_jpeg = buf.getvalue()

    # 바퀴 원판 (앞 바퀴 사진을 잘라 씀, 타이어 구석은 검게)
    cxs, cys, rpx = wheels[0]
    half = WHEEL_HALF * rpx
    gx = np.linspace(-half, half, WHEEL_TEX)
    GX, GY = np.meshgrid(gx, gx)
    disc = np.clip(sample_channels(rgb_s, cys + GY, cxs + GX) / ref, 0, 1)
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

    # 몸체 메시: 격자(N x 15) + 앞뒤 덮개(평면 UV). 정점은 격자 순서대로 쌓는다.
    nst = N_ST
    verts = [grid.reshape(-1, 3)]
    norms = [nrm.reshape(-1, 3)]
    uv_list = []
    ii, jj = np.meshgrid(np.arange(nst), np.arange(LOOP + 1), indexing="ij")
    uv_list.append(np.stack([ii / (nst - 1), BODY_V * jj / LOOP], axis=-1).reshape(-1, 2))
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
        zfix = zs[i]
        ctr = np.array([0.0, float(grid[i, :LOOP, 1].mean()), zfix])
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
            tri = (start, b, a) if sgn > 0 else (start, a, b)
            cap_idx += list(tri)
    all_v = np.concatenate([verts[0], np.asarray(cap_verts)])
    all_n = np.concatenate([norms[0], np.asarray(cap_norms)])
    all_uv = np.concatenate([uv_list[0], np.asarray(cap_uvs)])
    all_i = np.asarray(idx + cap_idx, dtype=np.int64)
    # 격자 삼각형 방향을 바깥쪽으로 맞춘다 (덮개는 위에서 맞춰 넣었다)
    tri_view = all_i.reshape(-1, 3)
    p0, p1, p2 = all_v[tri_view[:, 0]], all_v[tri_view[:, 1]], all_v[tri_view[:, 2]]
    cen = (p0 + p1 + p2) / 3
    n_ = np.cross(p1 - p0, p2 - p0)
    flip = np.einsum("ij,ij->i", n_, cen - center) < 0
    tri_view[flip] = tri_view[flip][:, [0, 2, 1]]
    all_i = tri_view.reshape(-1)
    body_prim = make_primitive(glb, all_v, all_n, all_uv, all_i, body_mat)
    body_mesh = glb.add_mesh([body_prim], "car_body_mesh")
    body_node = glb.add_node({"name": "car_body", "mesh": body_mesh})

    wprims = wheel_prims(glb, radius, cfg["width"], wheel_mat)
    mesh_l = glb.add_mesh([wprims["L"]], "wheel_L_mesh")
    mesh_r = glb.add_mesh([wprims["R"]], "wheel_R_mesh")

    tags = ["F"] + [("R" if i == 0 else f"R{i + 1}") for i in range(len(cfg["rear_zs"]))]
    axle_z = [axles[0]["z"]] + [a["z"] for a in axles[1:]]
    nodes = []
    report["wheel_nodes"] = []
    for ai, z_ax in enumerate(axle_z):
        y_w = radius
        wall_w = float(wfun(y_w))
        for side_name, sgn, mesh_i in (("L", 1, mesh_l), ("R", -1, mesh_r)):
            xn = sgn * (wall_w + WHEEL_GAP + cfg["width"] / 2)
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
        "stations": nst,
        "loop_points": LOOP,
        "triangles_body": int(len(all_i) // 3),
        "glb_bytes": len(glb_bytes),
        "paint_rgb": [float(x) for x in args.paint],
        "texture_size": ATLAS,
        "photo_ref_lum": round(ref, 4),
        "wheels_px": [[round(float(a), 1), round(float(b), 1), round(float(c), 1)] for a, b, c in wheels],
        "wheel_method": wheel_method,
        "axles_from_photo": axles,
        "table_axles": {"front_z": cfg["front_z"], "rear_zs": list(cfg["rear_zs"]), "radius": cfg["radius"],
                        "half_track": round(W / 2 - cfg["width"] / 2 - 0.02, 3)},
        "front_halfwidth_m": [round(float(hf.min()), 3), round(float(hf.max()), 3)],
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
    report = {"args": {k: (v if not isinstance(v, list) else list(v)) for k, v in vars(args).items()}}
    build_car(args, report)
    with open(os.path.join(args.work_dir, "car_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
