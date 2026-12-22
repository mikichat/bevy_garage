# 옆·앞·뒤 사진 실루엣으로 차종 치수에 맞는 차량 GLB를 만드는 빌더 (도색·유리·등화·하부 재질, 바퀴 노드 4개)
"""차량 빌더 (기본 차종: sedan, 치수 4.6 x 1.8 x 1.45 m).

입력: 옆(side), 앞(front), 뒤(rear) 사진. 배경 제거는 make_cutout.make_matte로 한다.
방법:
  1. 옆 실루엣의 위 윤곽 top(z)과 앞·뒤 실루엣의 폭 W(y)를 치수에 맞게 정규화한다.
  2. z 단면마다 "폭 W(y), 높이 sill..top(z)"의 고리를 만들어 이어 붙인다.
     옆모습을 폭 방향으로 밀고, 위로 갈수록 W(y)만큼 좁힌 형태다. 앞·뒤 끝은 덮개로 막는다.
  3. 면을 재질로 나눈다: 도색(옆·지붕·보닛·앞뒤), 유리(창·앞뒤 유리), 등화(앞·뒤 quad), 하부(밑면·휠 아치·범퍼 하단).
  4. 도색 텍스처는 휘도만 담은 회색조이고, 색은 도색 재질의 baseColorFactor로 준다.
     옆·앞·뒤 사진을 UV 영역(옆 0..0.9 x 0..0.5, 앞 0..0.5 x 0.5..1, 뒤 0.5..1 x 0.5..1)에 투영한다.
     지붕·보닛은 흰 패치(u 0.9..1)를 써서 도색 색으로 채운다.
  5. 바퀴는 노드 4개(타이어 + 휠 디스크 2장), 노드 원점은 축 중심, 바닥 y=0이다.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glb_writer import GlbBuilder, make_primitive  # noqa: E402
from make_cutout import make_matte  # noqa: E402

# 차종별 치수 (길이 Z, 폭 X, 높이 Y)과 바퀴 (앞축 z, 뒤축 z 목록, 반지름, 폭).
# 값은 world/src/vehicle.rs의 VehicleKind::dims, wheel_layout과 같다.
# half_track = 폭/2 - 바퀴폭/2 - 0.02 (vehicle.rs와 같은 규칙).
KINDS = {
    "sedan": {"dims": (4.6, 1.8, 1.45), "front_z": 1.40, "rear_zs": (-1.45,), "radius": 0.33, "width": 0.22},
    "hatchback": {"dims": (3.9, 1.75, 1.5), "front_z": 1.15, "rear_zs": (-1.25,), "radius": 0.31, "width": 0.20},
    "suv": {"dims": (4.8, 1.95, 1.8), "front_z": 1.45, "rear_zs": (-1.48,), "radius": 0.39, "width": 0.24},
    "van": {"dims": (5.2, 2.0, 2.3), "front_z": 1.65, "rear_zs": (-1.70,), "radius": 0.40, "width": 0.24},
    "bus": {"dims": (11.5, 2.5, 3.2), "front_z": 3.60, "rear_zs": (-3.40,), "radius": 0.50, "width": 0.30},
    "truck": {"dims": (7.5, 2.4, 3.0), "front_z": 2.35, "rear_zs": (-1.35, -2.55), "radius": 0.48, "width": 0.30},
}

SIDE_U = 0.9        # 옆면 영역의 가로 비율 (atlas u 0..0.9)
ROOF_U = 0.95       # 지붕·보닛용 흰 패치 (atlas u 0.9..1, v 0..0.5)
SEG_WHEEL = 24
PAINT_DEFAULT = (0.82, 0.82, 0.84)


def bbox_of(mask):
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def load_matte(src, work_dir, tag):
    """이미 알파가 있는 컷아웃이면 그 알파를, 아니면 make_matte로 배경을 뺀 마스크를 쓴다."""
    im = Image.open(src).convert("RGBA")
    a = np.asarray(im)[..., 3]
    if a.min() < 128:
        return a > 127
    out = os.path.join(work_dir, f"{tag}_matte.png")
    make_matte(src, out)
    alpha = np.asarray(Image.open(out).convert("RGBA"))[..., 3]
    return alpha > 127


def load_bright_matte(src, work_dir, tag, hi=226.0, lo=120.0):
    """흰 차체와 밝은 회색 배경이 가까울 때 쓰는 밝기 마스크 (밝기 > hi 또는 < lo의 가장 큰 덩어리)."""
    rgba = np.asarray(Image.open(src).convert("RGBA"))
    if rgba[..., 3].min() < 128:
        m = rgba[..., 3] > 127
    else:
        L = rgba[..., :3].astype(np.float64).mean(2)
        m = (L > hi) | (L < lo)
    m = ndi.binary_closing(m, iterations=3)
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
        keep = np.flatnonzero(sizes >= 0.002 * m.size) + 1   # 작은 조각(잡음)만 버린다
        m = np.isin(lab, keep)
    Image.fromarray((m * 255).astype(np.uint8)).save(os.path.join(work_dir, f"{tag}_matte.png"))
    return m


def side_top_profile(mask, length, height, zs):
    """옆 실루엣의 위 윤곽을 z 위치(앞 +L/2)의 높이 m로 바꾼다."""
    x0, y0, x1, y1 = bbox_of(mask)
    cols = np.arange(x0, x1 + 1)
    top_row = np.array([np.where(mask[:, c])[0].min() if mask[:, c].any() else y1 for c in cols],
                       dtype=np.float64)
    top_row = ndi.median_filter(top_row, size=9)
    c_of_z = x0 + (length / 2 - zs) / length * (x1 - x0)
    row = np.interp(c_of_z, cols, top_row)
    return (y1 - row) / (y1 - y0) * height


def width_profile(mask, width, height):
    """앞(또는 뒤) 실루엣의 반폭 W(y)를 y 오름차순 배열로 돌려준다 (m)."""
    x0, y0, x1, y1 = bbox_of(mask)
    sx = (x1 - x0 + 1) / width
    rows = np.arange(y0, y1 + 1)
    half = []
    for r in rows:
        xs = np.where(mask[r])[0]
        half.append((xs.max() - xs.min() + 1) / 2 / sx if len(xs) else 0.0)
    half = ndi.median_filter(np.asarray(half), size=7)
    y = (y1 - rows) / (y1 - y0) * height
    # 범퍼·그릴 사이의 밝은 띠처럼 마스크가 비는 행은 위아래 값으로 메운다 (지붕 끝 y>1.3은 그대로 둔다).
    order = np.argsort(y)
    ys, hs = y[order], half[order]
    gap = (hs < 0.2) & (ys < 1.3)
    if gap.any() and (~gap).any():
        hs = hs.copy()
        hs[gap] = np.interp(ys[gap], ys[~gap], hs[~gap])
    hs = ndi.gaussian_filter1d(hs, 15.0, mode="nearest")
    return ys, hs


def build_rings(zs, tops, W, sill, K=5, R=6):
    """z 단면 고리. 오른쪽 옆(아래→위), 지붕 안쪽, 왼쪽 위 모서리, 왼쪽 옆(위→아래) 순서. (N, 2K+R+1, 3)."""
    rings = []
    for z, top in zip(zs, tops):
        yk = sill + (top - sill) * np.arange(K + 1) / K
        wk = W(yk)
        wt = float(W(np.array([top]))[0])
        pts = [(wk[k], yk[k], z) for k in range(K + 1)]
        pts += [(wt * (1 - 2 * m / R), top, z) for m in range(1, R)]
        pts.append((-wt, top, z))
        pts += [(-wk[k], yk[k], z) for k in range(K - 1, -1, -1)]
        rings.append(pts)
    return np.asarray(rings, dtype=np.float64)


def ring_triangles(rings):
    N, L, _ = rings.shape
    tris = []
    for i in range(N - 1):
        for j in range(L):
            j2 = (j + 1) % L
            a, b, c, d = rings[i, j], rings[i, j2], rings[i + 1, j2], rings[i + 1, j]
            tris.append((a, b, c))
            tris.append((a, c, d))
    for i in (0, N - 1):
        c0 = rings[i].mean(0)
        for j in range(L):
            tris.append((c0, rings[i, j], rings[i, (j + 1) % L]))
    return np.asarray(tris, dtype=np.float64)


def orient_outward(tris, center):
    """삼각형 법선이 center 바깥을 향하도록 정점 순서를 맞춘다."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    n = np.cross(b - a, c - a)
    g = (a + b + c) / 3.0
    flip = np.einsum("ij,ij->i", n, g - np.asarray(center)) < 0
    out = tris.copy()
    out[flip] = tris[flip][:, [0, 2, 1]]
    return out


def face_normals(tris):
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def classify(n, g, top_fn, wheel_zs, sill, sz=1.0, sy=1.0):
    nx, ny, nz = n
    cx, cy, cz = g
    if ny < -0.5:
        return "trim"
    # 창·유리 구간은 세단 기준 값을 차 길이(sz)와 높이(sy) 비율로 늘린다.
    if nz > 0.35 and ny > 0.2 and 0.2 * sz <= cz <= 1.3 * sz and cy > 0.9 * sy:
        return "glass"
    if nz < -0.35 and ny > 0.2 and -1.4 * sz <= cz <= -0.6 * sz and cy > 0.9 * sy:
        return "glass"
    if abs(nx) > 0.5 and -1.25 * sz <= cz <= 0.6 * sz and 0.98 * sy <= cy <= top_fn(cz) - 0.07 * sy:
        return "glass"
    if abs(nx) > 0.5 and cy < sill + 0.5 and min(abs(cz - wz) for wz in wheel_zs) < 0.40:
        return "trim"
    if abs(nz) > 0.5 and cy < 0.35:
        return "trim"
    if ny > 0.5:
        return "roof"
    if abs(nx) > 0.5:
        return "side"
    if nz > 0.5:
        return "front"
    if nz < -0.5:
        return "rear"
    # 경계 면(어깨·앞뒤 모서리)은 가장 큰 법선 성분의 축으로 정한다.
    ax = int(np.argmax(np.abs(n)))
    if ax == 0:
        return "side"
    if ax == 1:
        return "roof"
    return "front" if nz > 0 else "rear"


def uv_of(kind, p, L, W, H):
    x, y, z = p
    if kind == "side":
        u = (L / 2 - z) / L * SIDE_U
        v = 0.5 * (1 - y / H)
    elif kind == "roof":
        u, v = ROOF_U, 0.25
    elif kind == "front":
        u = (x + W / 2) / W * 0.5
        v = 0.5 + 0.5 * (1 - y / H)
    elif kind == "rear":
        u = 0.5 + (W / 2 - x) / W * 0.5
        v = 0.5 + 0.5 * (1 - y / H)
    else:
        u, v = 0.5, 0.5
    return (min(max(u, 0.0), 0.9999), min(max(v, 0.0), 0.9999))


def sample_photo(gray, bbox, col_f, row_f):
    x0, y0, x1, y1 = bbox
    cols = x0 + np.clip(col_f, 0, 1) * (x1 - x0)
    rows = y0 + np.clip(row_f, 0, 1) * (y1 - y0)
    return ndi.map_coordinates(gray, [rows, cols], order=1, mode="nearest")


def bake_paint_atlas(size, photos, L, W, H):
    """회색조 도색 atlas. photos = {side, front, rear: (gray 0..1, bbox)}."""
    S = size
    px, py = np.meshgrid(np.arange(S), np.arange(S))
    u = (px + 0.5) / S
    v = (py + 0.5) / S
    out = np.full((S, S), 0.5)
    side_g, side_b = photos["side"]
    front_g, front_b = photos["front"]
    rear_g, rear_b = photos["rear"]
    m = (u < SIDE_U) & (v < 0.5)
    out[m] = sample_photo(side_g, side_b, (u / SIDE_U)[m], (v / 0.5)[m])
    m = (u >= SIDE_U) & (v < 0.5)
    out[m] = 1.0
    m = (u < 0.5) & (v >= 0.5)
    out[m] = sample_photo(front_g, front_b, (u / 0.5)[m], ((v - 0.5) / 0.5)[m])
    m = (u >= 0.5) & (v >= 0.5)
    out[m] = sample_photo(rear_g, rear_b, ((u - 0.5) / 0.5)[m], ((v - 0.5) / 0.5)[m])
    return out


def gray_normalized(rgb, mask, pct=97):
    lum = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    p = np.percentile(lum[mask], pct)
    return np.clip(lum / max(p, 1e-6), 0.0, 1.0)


def wheel_triangles(radius, width, segs=SEG_WHEEL):
    """축을 X로 둔 타이어(트레드+양면) 와 휠 디스크 2장. 원점은 축 중심."""
    tyre, rim = [], []
    ang = np.linspace(0, 2 * math.pi, segs + 1)

    def P(x, a, r):
        return np.array([x, r * math.cos(a), r * math.sin(a)])

    hw = width / 2
    for s in range(segs):
        a0, a1 = ang[s], ang[s + 1]
        tyre.append((P(-hw, a0, radius), P(hw, a0, radius), P(hw, a1, radius)))
        tyre.append((P(-hw, a0, radius), P(hw, a1, radius), P(-hw, a1, radius)))
        for sx in (-hw, hw):
            tyre.append((np.array([sx, 0.0, 0.0]), P(sx, a0, radius), P(sx, a1, radius)))
        for sx in (-hw - 0.004, hw + 0.004):
            rim.append((np.array([sx, 0.0, 0.0]), P(sx, a0, radius * 0.6), P(sx, a1, radius * 0.6)))
    return orient_outward(np.asarray(tyre), (0, 0, 0)), orient_outward(np.asarray(rim), (0, 0, 0))


def prim_from_tris(glb, tris, uvs, material):
    tris = np.asarray(tris, dtype=np.float64)
    nrm = face_normals(tris)
    pos = tris.reshape(-1, 3)
    normals = np.repeat(nrm, 3, axis=0)
    uv = np.asarray(uvs, dtype=np.float64).reshape(-1, 2)
    idx = np.arange(len(pos))
    return make_primitive(glb, pos, normals, uv, idx, material)


def flat_material(glb, name, rgba, metallic=0.0, roughness=0.8):
    return glb.add_material({
        "name": name,
        "pbrMetallicRoughness": {
            "baseColorFactor": list(rgba),
            "metallicFactor": metallic,
            "roughnessFactor": roughness,
        },
    })


def build_car(args, report):
    length, width, height = KINDS[args.kind]["dims"]
    wh = KINDS[args.kind]
    wheel_zs = (wh["front_z"],) + tuple(wh["rear_zs"])
    half_track = width * 0.5 - wh["width"] * 0.5 - 0.02
    os.makedirs(args.work_dir, exist_ok=True)

    side_mask = load_matte(args.side, args.work_dir, "side")
    # 앞 사진은 흰 차체와 밝은 회색 배경이 비슷해서 밝기 마스크를 쓴다 (make_matte는 흰 차체를 놓친다).
    front_mask = load_bright_matte(args.front, args.work_dir, "front")
    rear_mask = load_matte(args.rear, args.work_dir, "rear")
    report["bbox_px"] = {"side": bbox_of(side_mask), "front": bbox_of(front_mask), "rear": bbox_of(rear_mask)}

    N = args.stations
    zs = np.linspace(length / 2, -length / 2, N)
    tops = side_top_profile(side_mask, length, height, zs)
    tops = np.clip(ndi.gaussian_filter1d(tops, 3.0, mode="nearest"), args.sill + 0.2, height)
    yf, hf = width_profile(front_mask, width, height)
    yr, hr = width_profile(rear_mask, width, height)

    def W(y):
        return 0.5 * (np.interp(y, yf, hf) + np.interp(y, yr, hr))

    rings = build_rings(zs, tops, W, args.sill)
    tris = ring_triangles(rings)
    tris = orient_outward(tris, (0.0, 0.6, 0.0))
    nrm = face_normals(tris)
    centroid = tris.mean(1)

    z_asc = zs[::-1]
    t_asc = tops[::-1]

    def top_fn(z):
        return float(np.interp(z, z_asc, t_asc))

    cls = [classify(nrm[i], centroid[i], top_fn, wheel_zs, args.sill, length / 4.6, height / 1.45)
           for i in range(len(tris))]
    cls = np.asarray(cls)

    # 사진 atlas (도색 휘도)
    def photo(path, mask):
        rgb = np.asarray(Image.open(path).convert("RGB")).astype(np.float64)
        return gray_normalized(rgb, mask), bbox_of(mask)

    photos = {"side": photo(args.side, side_mask), "front": photo(args.front, front_mask),
              "rear": photo(args.rear, rear_mask)}
    atlas = bake_paint_atlas(args.tex_size, photos, length, width, height)
    buf = io.BytesIO()
    Image.fromarray((atlas * 255 + 0.5).astype(np.uint8), "L").convert("RGB").save(
        buf, format="JPEG", quality=92, subsampling=0)
    tex_jpeg = buf.getvalue()
    with open(os.path.join(args.work_dir, "car_paint_tex.jpg"), "wb") as fh:
        fh.write(tex_jpeg)

    tri_by_mat = {"paint": [], "glass": [], "trim": [], "head": [], "tail": []}
    uv_by_mat = {"paint": [], "glass": [], "trim": [], "head": [], "tail": []}
    for i, k in enumerate(cls):
        mat = "paint" if k in ("side", "roof", "front", "rear") else k
        tri = tris[i]
        tri_by_mat[mat].append(tri)
        if mat == "paint":
            uv_by_mat[mat].append([uv_of(k, p, length, width, height) for p in tri])
        else:
            uv_by_mat[mat].append([(0.0, 0.0)] * 3)

    # 등화 quad (앞 덮개 위, 뒤 덮개 뒤쪽)
    zf = length / 2 + 0.004
    zr = -length / 2 - 0.004

    def quad(x0, x1, y0, y1, z, facing):
        a = np.array([x0, y0, z]); b = np.array([x1, y0, z]); c = np.array([x1, y1, z]); d = np.array([x0, y1, z])
        t = [(a, b, c), (a, c, d)]
        if facing < 0:
            t = [(a, c, b), (a, d, c)]
        return t

    for xc in (-0.55, 0.55):
        tri_by_mat["head"] += quad(xc - 0.22, xc + 0.22, 0.60, 0.72, zf, +1)
        uv_by_mat["head"] += [[(0, 0)] * 3] * 2
    for xc in (-0.6, 0.6):
        tri_by_mat["tail"] += quad(xc - 0.25, xc + 0.25, 0.70, 0.82, zr, -1)
        uv_by_mat["tail"] += [[(0, 0)] * 3] * 2
    tri_by_mat["trim"] += quad(-0.45, 0.45, 0.28, 0.46, zf, +1)
    uv_by_mat["trim"] += [[(0, 0)] * 3] * 2

    glb = GlbBuilder()
    img_i = glb.add_image(tex_jpeg, "image/jpeg", name="car_paint_albedo")
    samp_i = glb.add_sampler(wrap_s=33071, wrap_t=33071)
    tex_i = glb.add_texture(img_i, samp_i)
    paint_rgb = [float(x) for x in args.paint]
    mats = {
        "paint": glb.add_material({
            "name": "body_paint",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": tex_i},
                "baseColorFactor": paint_rgb + [1.0],
                "metallicFactor": 0.2,
                "roughnessFactor": 0.4,
            },
        }),
        "glass": flat_material(glb, "glass", (0.04, 0.06, 0.08, 1.0), 0.0, 0.1),
        "trim": flat_material(glb, "underbody_trim", (0.05, 0.05, 0.055, 1.0), 0.0, 0.8),
        "head": flat_material(glb, "light_head", (1.0, 0.96, 0.85, 1.0), 0.0, 0.3),
        "tail": flat_material(glb, "light_tail", (0.75, 0.04, 0.03, 1.0), 0.0, 0.3),
        "tyre": flat_material(glb, "tyre", (0.02, 0.02, 0.025, 1.0), 0.0, 0.9),
        "rim": flat_material(glb, "rim", (0.72, 0.72, 0.74, 1.0), 0.8, 0.3),
    }

    body_prims = []
    for key in ("paint", "glass", "trim", "head", "tail"):
        if not tri_by_mat[key]:
            continue
        body_prims.append(prim_from_tris(glb, np.asarray(tri_by_mat[key]),
                                         np.asarray(uv_by_mat[key]), mats[key]))
    body_mesh = glb.add_mesh(body_prims, "car_body_mesh")
    body_node = glb.add_node({"name": "car_body", "mesh": body_mesh})

    tyre_t, rim_t = wheel_triangles(wh["radius"], wh["width"])
    wheel_nodes = []
    axles = [("F", wh["front_z"])] + [("R" if i == 0 else f"R{i + 1}", z) for i, z in enumerate(wh["rear_zs"])]
    wheel_specs = [(f"wheel_{tag}{side}", side_x * half_track, z)
                   for tag, z in axles for side, side_x in (("L", 1), ("R", -1))]
    for name, x, z in wheel_specs:
        tyre_uv = np.zeros((len(tyre_t), 3, 2))
        rim_uv = np.zeros((len(rim_t), 3, 2))
        prims = [prim_from_tris(glb, tyre_t, tyre_uv, mats["tyre"]),
                 prim_from_tris(glb, rim_t, rim_uv, mats["rim"])]
        mesh = glb.add_mesh(prims, f"{name}_mesh")
        wheel_nodes.append(glb.add_node({"name": name, "mesh": mesh,
                                         "translation": [float(x), float(wh["radius"]), float(z)]}))

    root = glb.add_node({"name": f"car_{args.kind}", "children": [body_node] + wheel_nodes})
    glb.gltf["scenes"] = [{"name": "scene", "nodes": [root]}]
    glb_bytes = glb.build()
    with open(args.out, "wb") as fh:
        fh.write(glb_bytes)

    tri_counts = {k: len(v) for k, v in tri_by_mat.items()}
    tri_counts["wheels_total"] = 4 * (len(tyre_t) + len(rim_t))
    report.update({
        "kind": args.kind,
        "dims_m": [length, width, height],
        "stations": N,
        "top_m_min_max": [round(float(tops.min()), 3), round(float(tops.max()), 3)],
        "half_width_m_range": [round(float(min(hf.min(), hr.min())), 3), round(float(max(hf.max(), hr.max())), 3)],
        "triangles_by_material": tri_counts,
        "triangles_total": int(sum(len(t) for t in tri_by_mat.values()) + tri_counts["wheels_total"]),
        "class_counts": {k: int((cls == k).sum()) for k in np.unique(cls)},
        "glb_bytes": len(glb_bytes),
        "paint_rgb": paint_rgb,
        "texture_size": args.tex_size,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=sorted(KINDS), default="sedan")
    ap.add_argument("--side", required=True, help="옆모습 원본 사진 (배경은 회색)")
    ap.add_argument("--front", required=True, help="앞모습 원본 사진")
    ap.add_argument("--rear", required=True, help="뒷모습 원본 사진")
    ap.add_argument("--out", required=True, help="출력 GLB 경로")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--paint", default=",".join(str(x) for x in PAINT_DEFAULT),
                    help="도색 baseColorFactor RGB (선형, 쉼표 구분)")
    ap.add_argument("--sill", type=float, default=0.22, help="차체 하단 높이 (m)")
    ap.add_argument("--stations", type=int, default=45)
    ap.add_argument("--tex-size", type=int, default=1024)
    args = ap.parse_args()
    args.paint = [float(x) for x in args.paint.split(",")]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    report = {"args": {k: v for k, v in vars(args).items()}}
    build_car(args, report)
    rp = os.path.join(args.work_dir, "car_report.json")
    with open(rp, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
