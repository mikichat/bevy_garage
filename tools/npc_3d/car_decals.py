# 차체 정점을 덮개 아래로 누르고 (자르지 않는다), 재질 영역마다 얇은 덮개 면을 차체 위에 얹는다
"""차체를 자르지 않고 덮개 아래로 누른다. 덮개 얇은 면은 누른 차체 바깥에 얹는다.

  1. 영역 (다각형을 MARGIN_M 넓힌 것)마다 차체 바깥 면의 부드러운 깊이를 구한다. 별도 부품 (바깥 PART_M 이상)과 구멍 점은 평활에서 뺀다.
  2. 덮개 꼭짓점 깊이 = 부드러운 깊이 + OFFSET_M (정면·후면 3 mm, 측면 1.5 mm).
  3. 차체 정점은 투영 축 방향으로만 움직인다. 덮개 다각형을 PRESS_PAD_M 넓힌 안은 덮개 깊이보다 PRESS_M 안쪽으로 누른다 (이미 더 안쪽이면 그대로).
     그 바깥은 PRESS_FADE_M 동안 이동량을 0으로 줄인다.
  4. 가림 검사: 영역 안을 축 방향으로 쏘아 덮개보다 바깥에 맞는 차체 비율을 잰다. 0이어야 한다.
"""
import json
import os

import numpy as np
import shapely
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
from car_parts import closest_on_mesh
from scipy import ndimage as ndi
from scipy.spatial import Delaunay
from shapely.geometry import Polygon, box

DECAL_MATS = ("car_glass", "car_trim", "car_light_front", "car_light_rear", "car_signal_l", "car_signal_r")
VIEW_ORDER = ("front", "side", "rear")
SPACING_M = {"car_glass": 0.11}   # 덮개 삼각분할 간격 (m). 없는 재질은 SPACING_DEFAULT_M
SPACING_DEFAULT_M = 0.075
OFFSET_M = {"front": 0.003, "rear": 0.003, "side": 0.0015}   # 덮개를 부드러운 깊이에서 바깥으로 띄우는 거리
MARGIN_M = 0.004       # 덮개 영역은 다각형보다 이만큼 넓다 (구멍 방지)
PART_M = 0.05          # 부드러운 깊이보다 이만큼 바깥의 점은 별도 부품으로 보고 평활에서 뺀다
PRESS_M = 0.0125       # 차체를 덮개 면보다 이만큼 안쪽으로 누른다 (1.0~1.5 cm의 가운데)
PRESS_PAD_M = 0.03     # 덮개 다각형을 이만큼 넓힌 안의 차체 정점은 이동량이 전부다
PRESS_FADE_M = 0.03    # 그 바깥 이 거리 동안 이동량을 0으로 줄인다 (다각형 가장자리 바깥 6 cm까지)
PRESS_SIMPLIFY_M = 0.02  # 누르기 경계 다각형의 허용 오차 (분할 정점 수를 줄인다)
PRESS_GROW_M = 0.01    # 누르기 경계는 덮개 다각형보다 이만큼 넓다 (가장자리 proud 방지)
MIRROR_FADE_M = 0.05   # 사이드미러 자리 혹을 펴는 범위: 다각형 안은 전부, 바깥 이 거리에서 0 (m)
MIRROR_REF_M = (0.05, 0.12)   # 주변 높이 기준 띠 (미러 다각형 바깥 거리 범위, m)
GRID_PX = 4           # 부드러운 깊이 격자 간격 (사진 px)
SMOOTH_SIGMA = 1.5     # 부드러운 깊이 평활 (격자 칸)
GLASS_PLANE_MIX = 0.7  # 유리 덮개 법선 = 최소제곱 평면 법선 0.7 + 차체 법선 0.3
DEPTH_LIM_M = 0.08    # 이웃·부위 기준보다 이만큼 안쪽으로 꺼진 덮개 깊이 점은 고친다
DIST_LIM_M = 0.03    # 덮개 꼭짓점은 원래 차체 표면에서 이보다 멀면 안 된다 (고정 취소 또는 삼각형 버림)
NO_LONG_CHECK = {"windshield", "rear_window", "plate"}   # 기울어진 유리·번호판 면은 긴 변 삼각형 제거에서 뺀다
SIDE_LAMP_SKIP = {("van", "headlight"), ("suv", "headlight"), ("suv", "taillight"), ("bus", "taillight"), ("bus", "headlight")}   # 정면·후면 덮개가 이미 덮는 옆 등화: 옆 덮개를 투사하지 않고 차체 도색으로 둔다
LONG_EDGE_M = 0.6   # 이보다 긴 변을 가진 덮개 삼각형은 버린다 (등화 안쪽 삼각형은 0.5 m 안팎, 본넷으로 늘어난 것은 0.6 m 넘음)
ROW_COS = float(np.cos(np.radians(75.0)))   # 행 자르기: 법선이 투영 축과 이보다 작게 cos 하면 (75도 넘게 기운) 그 행은 불합격
STEEP_COS = float(np.cos(np.radians(80.0)))   # 투영 축과 이보다 작게 cos 하면 80도 넘게 기운 면
EDGE_FILL_PX = 8       # 덮개 다각형 밖 이 픽셀은 안쪽 색으로 채운다
SPACING_SCALE = 1.0      # 덮개 격자 배율 (build_car --spacing-scale로 바꾼다)
PLANE = {"xy": ((0, 1), 2), "yz": ((1, 2), 0)}   # 평면: (가로·세로 좌표 열), 깊이 열


def load_decals(path, kind):
    """car_regions.json에서 차종의 덮개 다각형을 읽는다. 차종 항목이 없으면 ([], {})다.
    점은 사진 원본 픽셀 좌표다 (왼쪽 위가 원점). 번호판 (plate)은 판의 위치와 크기만 준다. 미러는 load_mirrors가 읽는다."""
    if not os.path.exists(path):
        return [], {}
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if kind not in data:
        return [], {}
    decals, plates = [], {}
    for view in VIEW_ORDER:
        spec = data[kind].get(view)
        if spec is None:
            continue
        for r in spec["regions"]:
            name = r.get("name", "")
            if name == "mirror":
                continue
            pts = np.asarray(r["points"], float)
            if name == "plate":
                plates[view] = pts
                decals.append({"view": view, "mat": "car_trim", "pts": pts, "name": name})
                continue
            if r["material"] not in DECAL_MATS:
                raise ValueError(f"덮개 재질이 아니다: {r['material']} ({kind} {view} {name})")
            decals.append({"view": view, "mat": r["material"], "pts": pts, "name": name,
                           "row_cut": view == "rear" and name == "rear_window",
                           "skip": view == "side" and (kind, name) in SIDE_LAMP_SKIP})
    return decals, plates


def load_mirrors(path, kind):
    """차종의 사이드미러 다각형 (뷰 -> 점, 사진 원본 픽셀 좌표). 없으면 {}다. 미러는 덮개가 아니라 부품 위치·크기에만 쓴다."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    out = {}
    for view in VIEW_ORDER:
        for r in data.get(kind, {}).get(view, {}).get("regions", []):
            if r.get("name") == "mirror":
                out[view] = np.asarray(r["points"], float)
    return out


def make_decal_atlas(photos):
    """사진마다 차 영역만 잘라 한 장에 나란히 놓는다. photos: 뷰 -> (rgb 0..1, 실루엣 마스크).
    반환: (이미지, 뷰 -> (가로 시작, 잘린 x0, 잘린 y0), 가로, 세로)."""
    crops = {}
    for view in VIEW_ORDER:
        rgb, msk = photos[view]
        ys, xs = np.nonzero(msk)
        y0 = max(int(ys.min()) - 4, 0)
        y1 = min(int(ys.max()) + 5, rgb.shape[0])
        x0 = max(int(xs.min()) - 4, 0)
        x1 = min(int(xs.max()) + 5, rgb.shape[1])
        crops[view] = (rgb[y0:y1, x0:x1], x0, y0)
    AH = max(c.shape[0] for c, _, _ in crops.values())
    AW = sum(c.shape[1] for c, _, _ in crops.values())
    img = np.zeros((AH, AW, 3))
    layout = {}
    ox = 0
    for view in VIEW_ORDER:
        c, x0, y0 = crops[view]
        img[:c.shape[0], ox:ox + c.shape[1]] = c
        layout[view] = (ox, x0, y0)
        ox += c.shape[1]
    return img, layout, AW, AH


def decal_uv(layout, AW, AH, view, c, r):
    """사진 픽셀 (열 c, 행 r)을 덮개 아틀라스 UV로 바꾼다."""
    ox, x0, y0 = layout[view]
    return (np.asarray(c, float) - x0 + ox + 0.5) / AW, (np.asarray(r, float) - y0 + 0.5) / AH


def _disk(r):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= r * r


def _poly_mask(pts, shape):
    import cv2
    canvas = np.zeros(shape, np.uint8)
    cv2.fillPoly(canvas, [np.round(pts * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
    return canvas.astype(bool)


def _nearest_ind(bad):
    """bad가 True인 칸마다 가장 가까운 bad가 아닌 칸의 인덱스 (bad가 아닌 칸은 자기 자신). 반환: (2, h, w)."""
    if not bad.any():
        return np.indices(bad.shape)
    return ndi.distance_transform_edt(bad, return_distances=False, return_indices=True)


def _at(a, ind):
    """_nearest_ind 결과로 배열 a를 다시 채운다 (a의 뒤 차원은 그대로 둔다)."""
    return a[ind[0], ind[1]]


def _polys(geom):
    """shapely 기하에서 넓이가 있는 다각형만 꺼낸다."""
    if geom.is_empty:
        return []
    parts = [geom] if geom.geom_type == "Polygon" else [g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon"]
    return [g for g in parts if g.area > 1e-12]


def _cdt(poly):
    """다각형을 제약 들로네 삼각분할한다. 반환: 삼각형 꼭짓점 (k,3,2)."""
    tris = [np.asarray(g.exterior.coords)[:3] for g in shapely.constrained_delaunay_triangles(poly).geoms]
    return np.asarray(tris, float).reshape(-1, 3, 2)


def cast(q, A, B, C, W3, sign, chunk=96):
    """평면 점 q (n,2)를 삼각형 (A, B, C 각 (T,2))에 쏜다. 여러 개 맞으면 sign>0은 꼭짓점 w가 가장 큰 것, sign<0은 가장 작은 것.
    W3 (T,3)은 꼭짓점의 w다. 반환: 삼각형 번호 (n,), 무게 (n,3) = (A, B, C), 맞음 (n,)."""
    v0 = B - A
    v1 = C - A
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    good = np.abs(den) > 1e-12
    den_s = np.where(good, den, 1.0)
    n = len(q)
    tri = np.zeros(n, dtype=np.int64)
    bary = np.zeros((n, 3))
    ok = np.zeros(n, dtype=bool)
    for s in range(0, n, chunk):
        p = q[s:s + chunk]
        v2 = p[:, None, :] - A[None, :, :]
        u = (v2[..., 0] * v1[None, :, 1] - v1[None, :, 0] * v2[..., 1]) / den_s[None, :]
        vv = (v0[None, :, 0] * v2[..., 1] - v2[..., 0] * v0[None, :, 1]) / den_s[None, :]
        inside = good[None, :] & (u >= -1e-7) & (vv >= -1e-7) & (u + vv <= 1 + 1e-7)
        wz = (1 - u - vv) * W3[None, :, 0] + u * W3[None, :, 1] + vv * W3[None, :, 2]
        best = np.argmax(np.where(inside, sign * wz, -np.inf), axis=1)
        rows = np.arange(len(p))
        ub = u[rows, best]
        vb = vv[rows, best]
        tri[s:s + chunk] = best
        bary[s:s + chunk] = np.stack([1 - ub - vb, ub, vb], axis=1)
        ok[s:s + chunk] = inside[rows, best]
    return tri, bary, ok


def _to_xyz(plane, a, b, w):
    if plane == "xy":
        return np.stack([a, b, w], axis=-1)
    return np.stack([w, a, b], axis=-1)


def _orient(pos, nrm, uv):
    """삼각형 감김 방향을 정점 법선 평균 쪽으로 맞춘다 (세 배열을 같은 순서로 바꾼다)."""
    cross = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    flip = np.einsum("ij,ij->i", cross, nrm.mean(axis=1)) < 0
    perm = np.where(flip[:, None], np.array([0, 2, 1]), np.array([0, 1, 2]))
    rows = np.arange(len(pos))[:, None]
    return pos[rows, perm], nrm[rows, perm], uv[rows, perm]


def _smooth_grid(region, view, tri2, w3, nrm, sign, shape):
    """영역 격자 (GRID_PX)에서 차체 바깥 면 깊이 (부호 공간)를 구하고, 별도 부품·구멍 점을 뺀 뒤 평활한다.
    반환: {S: 평활 깊이 (ny,nx), NN: 법선 (ny,nx,3), x0, y0}. 차체가 없으면 None."""
    h, w = shape
    x0, y0, x1, y1 = region.bounds
    x0 = max(int(np.floor(x0)) - 2, 0)
    y0 = max(int(np.floor(y0)) - 2, 0)
    x1 = min(int(np.ceil(x1)) + 2, w - 1)
    y1 = min(int(np.ceil(y1)) + 2, h - 1)
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1, GRID_PX, dtype=float), np.arange(y0, y1 + 1, GRID_PX, dtype=float))
    inside = shapely.contains_xy(region, gx.ravel(), gy.ravel()).reshape(gx.shape)
    if not inside.any():
        return None
    ca, cb = view["to_model"](gx[inside], gy[inside])
    ti, bary, ok = cast(np.stack([ca, cb], axis=1), tri2[:, 0], tri2[:, 1], tri2[:, 2], w3, sign)
    raw = np.full(gx.shape, np.nan)
    raw[inside] = np.where(ok, sign * (bary * w3[ti]).sum(axis=1), np.nan)
    nn_in = (bary[:, :, None] * nrm[ti]).sum(axis=1)
    nn = np.zeros(gx.shape + (3,))
    nn[inside] = nn_in / np.maximum(np.linalg.norm(nn_in, axis=1, keepdims=True), 1e-12)
    valid = np.isfinite(raw)
    if not valid.any():
        return None
    ind = _nearest_ind(~valid)
    r1 = _at(raw, ind)
    n1 = _at(nn, ind)
    med = ndi.median_filter(r1, size=5)
    out = r1 - med > PART_M     # 바깥 5 cm 이상은 별도 부품으로 뺀다 (안쪽으로 꺾인 차체 모서리는 뺀다)
    ind2 = _nearest_ind(out)
    S = ndi.gaussian_filter(_at(r1, ind2), SMOOTH_SIGMA)
    return {"S": S, "NN": _at(n1, ind2), "x0": x0, "y0": y0}


def _decal_mesh(region, spacing_px):
    """영역 (px)을 빈틈없이 덮는 삼각형 (k,3,2) px를 만든다. 경계점 + 안쪽 격자로 들로네 삼각분할한 뒤,
    각 삼각형을 영역으로 잘라 조각을 제약 삼각분할한다 (들로네 삼각형의 합집합이 영역을 덮으므로 빈틈이 생기지 않는다)."""
    b = np.asarray(region.exterior.coords)[:-1]
    bnd = []
    for p, q in zip(b, np.roll(b, -1, axis=0)):    # 경계는 격자 간격 이하로 나눈다 (긴 변은 덮개 삼각형을 늘인다)
        n = max(int(np.ceil(np.linalg.norm(q - p) / spacing_px)), 1)
        bnd.append(p[None, :] + (np.arange(n) / n)[:, None] * (q - p)[None, :])
    bnd = np.vstack(bnd)
    x0, y0, x1, y1 = region.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1, spacing_px), np.arange(y0, y1 + 1, spacing_px))
    g = np.stack([gx.ravel(), gy.ravel()], axis=1)
    dist = shapely.distance(region.exterior, shapely.points(g))
    keep = shapely.contains_xy(region, g[:, 0], g[:, 1]) & (dist > 0.5 * spacing_px)
    P = np.unique(np.vstack([bnd, g[keep]]), axis=0)
    tri = Delaunay(P).simplices
    pieces = shapely.intersection(shapely.polygons(P[tri]), region)
    out = []
    for geom in pieces:
        for piece in _polys(geom):
            out.append(_cdt(piece))
    return np.concatenate(out) if out else np.zeros((0, 3, 2))


def _bary(tri2, p2):
    """2D 삼각형 tri2 (3,2) 안의 점 p2 (n,2)의 무게 (n,3)."""
    a, b, c = tri2
    v0 = b - a
    v1 = c - a
    v2 = p2 - a
    den = v0[0] * v1[1] - v1[0] * v0[1]
    u = (v2[:, 0] * v1[1] - v1[0] * v2[:, 1]) / den
    v = (v0[0] * v2[:, 1] - v2[:, 0] * v0[1]) / den
    return np.stack([1 - u - v, u, v], axis=1)


def _split_body(body, pname, pm):
    """덮개 다각형 경계 pm을 가로지르는 차체 삼각형을 2D (투영 평면)에서 다시 삼각분할한다.
    조각은 원래 삼각형 위에 있어 위치·법선·UV를 무게 보간으로 옮긴다. 경계를 가로지르지 않는 삼각형은 그대로 둔다.
    이렇게 해야 덮개 안 삼각형의 정점이 모두 이동 비율 1을 받는다 (큰 삼각형이 가장자리 정점과 안쪽 정점을 섞지 않는다)."""
    pos, nrm, uv, mat, side = body
    ab, _ = PLANE[pname]
    p2 = pos[:, :, list(ab)]
    bx0, by0, bx1, by1 = pm.bounds
    near = (p2.max(axis=1)[:, 0] >= bx0) & (p2.min(axis=1)[:, 0] <= bx1) & \
           (p2.max(axis=1)[:, 1] >= by0) & (p2.min(axis=1)[:, 1] <= by1)
    drop = np.zeros(len(pos), dtype=bool)
    new_tri2, new_src = [], []
    for bidx in np.nonzero(near)[0]:
        b2 = p2[bidx]
        area2 = (b2[1, 0] - b2[0, 0]) * (b2[2, 1] - b2[0, 1]) - (b2[2, 0] - b2[0, 0]) * (b2[1, 1] - b2[0, 1])
        if abs(area2) < 1e-12:
            continue
        B = Polygon(b2)
        if not B.intersects(pm.boundary):
            continue
        pieces = _polys(B.intersection(pm)) + _polys(B.difference(pm))
        if not pieces:
            continue
        drop[bidx] = True
        for piece in pieces:
            for tri2 in _cdt(piece):
                new_tri2.append(tri2)
                new_src.append(bidx)
    keep = ~drop
    if not new_tri2:
        return pos[keep], nrm[keep], uv[keep], mat[keep], side[keep]
    T2 = np.asarray(new_tri2)
    src = np.asarray(new_src)
    flat = T2.reshape(-1, 2)
    srcr = np.repeat(src, 3)
    wts = np.zeros((len(flat), 3))
    for j in np.unique(src):
        m = srcr == j
        wts[m] = _bary(p2[j], flat[m])
    bcw = wts.reshape(-1, 3, 3)
    np_pos = np.einsum("kij,kjd->kid", bcw, pos[src])
    np_nrm = np.einsum("kij,kjd->kid", bcw, nrm[src])
    np_nrm = np_nrm / np.maximum(np.linalg.norm(np_nrm, axis=2, keepdims=True), 1e-12)
    np_uv = np.einsum("kij,kjd->kid", bcw, uv[src])
    np_pos, np_nrm, np_uv = _orient(np_pos, np_nrm, np_uv)
    return (np.concatenate([pos[keep], np_pos]), np.concatenate([nrm[keep], np_nrm]),
            np.concatenate([uv[keep], np_uv]), np.concatenate([mat[keep], mat[src]]),
            np.concatenate([side[keep], side[src]]))


def _flatten_mirror(body, mirror_model):
    """사이드미러 자리의 차체 혹을 주변 차체 면 높이로 편다. 옆 뷰 (yz)의 미러 다각형 mirror_model (모델 좌표) 안은 주변 높이까지 누르고,
    그 바깥 MIRROR_FADE_M 동안 이동량을 0으로 줄인다. 주변 높이는 미러 바깥 MIRROR_REF_M 사이 정점의 깊이 중앙값이다 (부호마다 따로)."""
    pos, nrm, uv, mat, side = body
    mp = Polygon(mirror_model).buffer(0)
    a = pos[:, :, 1]
    b = pos[:, :, 2]
    dist = shapely.distance(mp, shapely.points(a.ravel(), b.ravel())).reshape(a.shape)
    weight = np.clip((MIRROR_FADE_M - dist) / MIRROR_FADE_M, 0.0, 1.0)
    ring = (dist >= MIRROR_REF_M[0]) & (dist <= MIRROR_REF_M[1])
    out = pos.copy()
    for sign in (1.0, -1.0):
        d = sign * out[:, :, 0]
        outer = d > 0.3
        ref_m = ring & outer
        if not ref_m.any():
            continue
        d_ref = float(np.median(d[ref_m]))
        hit = (weight > 0) & outer
        new_d = np.where(hit, d - weight * np.maximum(0.0, d - d_ref), d)
        out[:, :, 0] = sign * new_d
    return out, nrm, uv, mat, side


def _press_weight(pm):
    """정점 (a, b)의 이동 비율. 덮개 다각형 pm (모델 좌표)에서 PRESS_PAD_M 안쪽은 1, 그 바깥 PRESS_FADE_M 동안 0으로 줄어든다."""
    def weight(a, b):
        dist = shapely.distance(pm, shapely.points(a.ravel(), b.ravel())).reshape(a.shape)
        return np.clip((PRESS_PAD_M + PRESS_FADE_M - dist) / PRESS_FADE_M, 0.0, 1.0)
    return weight


def _press_target(pts, vals):
    """덮개 면의 깊이 (부호 공간) vals를 덮개 점 pts (모델 좌표)에서 선형 보간하고 PRESS_M 안쪽을 목표로 한다.
    덮개 점 밖은 가장 가까운 덮개 점의 깊이를 쓴다 (다각형 가장자리 바깥 차체도 같은 높이로 이어진다)."""
    lin = LinearNDInterpolator(pts, vals)
    near = cKDTree(pts)

    def target(a, b):
        q = np.column_stack([a.ravel(), b.ravel()])
        out = lin(q)
        miss = np.isnan(out)
        if miss.any():
            _, idx = near.query(q[miss])
            out[miss] = vals[idx]
        return (out - PRESS_M).reshape(a.shape)
    return target


def _press_body(body, pname, sign, weight, target):
    """차체 정점을 투영 축 방향으로 누른다. 부호 있는 깊이 d = sign * (축 좌표)가 목표보다 바깥이면 이동 비율만큼 목표 쪽으로 옮긴다.
    안쪽 정점은 그대로 둔다. 자르지 않으므로 삼각형 수와 모양 (정점 수)은 그대로다. body: (위치, 법선, UV, 재질, 옆면)."""
    pos, nrm, uv, mat, side = body
    ab, wi = PLANE[pname]
    a = pos[:, :, ab[0]]
    b = pos[:, :, ab[1]]
    wgt = weight(a, b)
    hit = wgt > 0
    d = sign * pos[:, :, wi]
    tgt = np.where(hit, target(a, b), d)
    new_d = np.where(hit, d - wgt * np.maximum(0.0, d - tgt), d)
    out = pos.copy()
    out[:, :, wi] = sign * new_d
    return out, nrm, uv, mat, side


def _fill_bad(s, P, bad):
    """bad인 점의 깊이를 가장 가까운 정상 점의 깊이로 바꾼다. 반환: 새 깊이, 바꾼 점 수."""
    if not bad.any() or bad.all():
        return s, 0
    good = ~bad
    _, idx = cKDTree(P[good]).query(P[bad])
    out = s.copy()
    out[bad] = s[good][idx]
    return out, int(bad.sum())


def _local_median(P, s, k=8):
    """각 점의 가까운 이웃 k개 깊이의 중앙값."""
    _, idx = cKDTree(P).query(P, k=k + 1)
    return np.median(s[idx[:, 1:]], axis=1)


def _edge_max(tris):
    """삼각형 (k,3,3)의 가장 긴 변 길이 (k,)."""
    e = np.stack([tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 1], tris[:, 0] - tris[:, 2]], axis=1)
    return np.linalg.norm(e, axis=2).max(axis=1)


def _row_cut_pts(d, vname, view, grid, pos, tri2, w3, sign, direction, pname):
    """뒤창 윗변 행 자르기: 격자 점마다 (축 방향 보정 뒤) 차체 표면 DIST_LIM_M 이내이고 법선이 투영 축과 75도 이하로 기울었는지 본다.
    아래에서부터 연속으로 통과하는 행까지만 남긴 다각형을 돌려준다. 자를 행이 없으면 None. 톱니 삼각형을 버리지 않으려는 것이다."""
    S, NN = grid["S"], grid["NN"]
    ny, nx = S.shape
    ii, jj = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    cols = (grid["x0"] + jj * GRID_PX).astype(float)
    rows = (grid["y0"] + ii * GRID_PX).astype(float)
    inside = shapely.contains_xy(Polygon(d["pts"]).buffer(0), cols.ravel(), rows.ravel()).reshape(ny, nx)
    if not inside.any():
        return None
    ci, cj = ii[inside], jj[inside]
    ca, cb = view["to_model"](cols[inside], rows[inside])
    p3 = _to_xyz(pname, ca, cb, sign * (S[ci, cj] + OFFSET_M[vname]))
    dist, _, _ = closest_on_mesh(p3, pos)
    far = np.nonzero(dist > DIST_LIM_M)[0]
    if len(far):
        ti, bary, okc = cast(np.stack([ca[far], cb[far]], axis=1), tri2[:, 0], tri2[:, 1], tri2[:, 2], w3, sign)
        s_ax = sign * (bary * w3[ti]).sum(axis=1)
        hit = far[okc]
        p3[hit] = _to_xyz(pname, ca[hit], cb[hit], sign * (s_ax[okc] + OFFSET_M[vname]))
        dist, _, _ = closest_on_mesh(p3, pos)
    n = NN[ci, cj]
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    ok = (dist <= DIST_LIM_M) & (np.abs(n @ np.asarray(direction, float)) >= ROW_COS)
    bad = np.zeros(ny, dtype=bool)
    bad[np.unique(ci[~ok])] = True
    i = ny - 1
    if bad[i]:
        return None
    while i >= 0 and not bad[i]:
        i -= 1
    if i < 0:
        return None
    y_cut = grid["y0"] + (i + 1) * GRID_PX
    poly = Polygon(d["pts"]).buffer(0).intersection(box(-1e6, y_cut, 1e6, 1e6))
    if poly.is_empty:
        return None
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    return np.asarray(poly.exterior.coords)[:-1]


def project_decals(decals, views, shapes, uv_of, pos, nrm, uv, mat, side, mirror=None):
    """덮개 삼각형을 만들고 차체 정점을 덮개 아래로 누른다 (자르지 않는다).
    views: 뷰 -> {"plane": "xy" 또는 "yz", "sides": [(부호, 투영 방향)], "to_model": (열, 행) -> 평면 좌표, "ppm": 픽셀/m}.
    shapes: 뷰 -> 사진 (높이, 너비). uv_of(뷰, 열, 행) -> (u, v). 차체 삼각형: pos, nrm, uv, mat, side (K 개).
    깊이 규칙 (안쪽으로 DEPTH_LIM_M 넘게 꺼진 점은 고친다):
      옆 유리: 유리 평면 맞춤에서, 옆 다른 덮개: 부위의 깊이 중앙값에서, 정면·후면: 이웃 8점 중앙값에서 판정.
      고친 점은 가장 가까운 정상 점의 깊이로 바꾼다 (옆 유리는 평면 값).
    반환: (재질 -> (위치, 법선, UV) 덮개 삼각형, 누른 차체 (pos, nrm, uv, mat, side), 영역 목록 (검사용), 덮개 밑 차체 마스크)."""
    body_orig = (pos, nrm, uv, mat, side)
    regions = []
    press_polys = {}
    press_src = {}
    deco = {}
    # 1) 모든 영역의 부드러운 깊이와 덮개 삼각형은 자르기 전 차체로 구한다
    recut = {}
    for d in decals:
        if d.get("skip"):
            continue
        vname = d["view"]
        view = views[vname]
        h, w = shapes[vname]
        pname = view["plane"]
        ab, wi = PLANE[pname]
        tri2 = pos[:, :, list(ab)]
        w3 = pos[:, :, wi]
        inner = Polygon(d["pts"]).buffer(0)
        region = inner.buffer(MARGIN_M * view["ppm"], quad_segs=4)
        spacing_m = SPACING_M.get(d["mat"], SPACING_DEFAULT_M) * SPACING_SCALE
        spacing = spacing_m * view["ppm"]
        inner_mask = _poly_mask(d["pts"], (h, w))
        for sign, direction in view["sides"]:
            grid = _smooth_grid(region, view, tri2, w3, nrm, sign, (h, w))
            if grid is None:
                continue
            if d.get("row_cut"):
                cut = _row_cut_pts(d, vname, view, grid, pos, tri2, w3, sign, direction, pname)
                if cut is not None:
                    recut[id(d)] = cut
                    break
            tris_px = _decal_mesh(region, spacing)
            if len(tris_px) == 0:
                continue
            P = tris_px.reshape(-1, 2)
            tg = np.arange(len(P)).reshape(-1, 3)
            S = grid["S"]
            gi = np.clip((P[:, 1] - grid["y0"]) / GRID_PX, 0, S.shape[0] - 1)
            gj = np.clip((P[:, 0] - grid["x0"]) / GRID_PX, 0, S.shape[1] - 1)
            s_sm = ndi.map_coordinates(S, [gi, gj], order=1, mode="nearest")
            near = (np.round(gi).astype(int), np.round(gj).astype(int))
            n_v = grid["NN"][near]
            n_v = n_v / np.maximum(np.linalg.norm(n_v, axis=1, keepdims=True), 1e-12)
            ca, cb = view["to_model"](P[:, 0], P[:, 1])
            s0 = s_sm + OFFSET_M[vname]          # 부호 공간 깊이 (바깥이 크다)
            if vname == "side" and d["mat"] == "car_glass":
                A = np.column_stack([np.ones(len(P)), ca, cb])
                fit = A @ np.linalg.lstsq(A, s0, rcond=None)[0]
                bad = s0 - fit < -DEPTH_LIM_M
                s1, nfix = np.where(bad, fit, s0), int(bad.sum())
            elif vname == "side":
                s1, nfix = _fill_bad(s0, P, s0 < np.median(s0) - DEPTH_LIM_M)
            else:
                s1, nfix = _fill_bad(s0, P, s0 < _local_median(P, s0) - DEPTH_LIM_M)
            p3 = _to_xyz(pname, ca, cb, sign * s1)
            # 원래 표면에서 DIST_LIM_M 넘게 떨어진 꼭짓점은 같은 축의 표면 깊이로 고친다. 축에 표면이 없으면 가장 가까운 표면 점의 깊이를 쓴다
            dist, qpt, _ = closest_on_mesh(p3, pos)
            far = np.nonzero(dist > DIST_LIM_M)[0]
            if len(far):
                ti_f, bary_f, ok_f = cast(np.stack([ca[far], cb[far]], axis=1), tri2[:, 0], tri2[:, 1], tri2[:, 2], w3, sign)
                s_ax = sign * (bary_f * w3[ti_f]).sum(axis=1)
                s1[far[ok_f]] = s_ax[ok_f] + OFFSET_M[vname]
                miss = far[~ok_f]
                s1[miss] = sign * qpt[miss, wi] + OFFSET_M[vname]
                p3 = _to_xyz(pname, ca, cb, sign * s1)
                dist, qpt, _ = closest_on_mesh(p3, pos)
            press_src.setdefault((vname, sign), []).append((np.stack([ca, cb], axis=1), s1))
            bad_t = (dist[tg] > DIST_LIM_M).any(axis=1)
            discarded = int(bad_t.sum())
            tg = tg[~bad_t]
            if len(tg) == 0:
                continue
            # 가장 긴 변이 3 간격을 넘는 삼각형은 덮개로 쓰지 않는다. 자르지 않으니 그 밑 차체 색이 남는다 (등화 면이 본넷·범퍼로 늘어나는 것을 막음)
            long_drop = 0
            if d["name"] not in NO_LONG_CHECK:
                long_ok = _edge_max(p3[tg]) <= LONG_EDGE_M
                long_drop = int((~long_ok).sum())
                tg = tg[long_ok]
                if len(tg) == 0:
                    continue
            dist_max = float(dist[tg].max())
            if d["mat"] == "car_glass":
                X = p3[tg].reshape(-1, 3)
                Xc = X - X.mean(axis=0)
                plane_n = np.linalg.svd(Xc, full_matrices=False)[2][-1]
                if plane_n @ np.asarray(direction, float) < 0:
                    plane_n = -plane_n
                n_v = GLASS_PLANE_MIX * plane_n[None, :] + (1 - GLASS_PLANE_MIX) * n_v
                n_v = n_v / np.maximum(np.linalg.norm(n_v, axis=1, keepdims=True), 1e-12)
            edge = _edge_max(p3[tg])
            steep = int((np.abs(_face_normals(p3[tg]) @ np.asarray(direction, float)) < STEEP_COS).sum())
            Puv = P.copy()
            rr = np.clip(np.round(P[:, 1]).astype(int), 0, h - 1)
            cc = np.clip(np.round(P[:, 0]).astype(int), 0, w - 1)
            outside = ~inner_mask[rr, cc]
            if outside.any():
                ind = _nearest_ind(~inner_mask)
                Puv[outside, 0] = ind[1][rr, cc][outside]
                Puv[outside, 1] = ind[0][rr, cc][outside]
            uvv = np.stack(uv_of(vname, Puv[tg][:, :, 0], Puv[tg][:, :, 1]), axis=-1)
            P3, N3, U3 = _orient(p3[tg], n_v[tg], uvv)
            deco.setdefault(d["mat"], []).append((P3, N3, U3))
            press_polys.setdefault(vname, {})[id(d)] = d["pts"]
            regions.append({"key": f"{vname}/{d['name'] or d['mat']}", "plane": pname, "sign": sign,
                            "inner": inner, "to_model": view["to_model"], "S": S,
                            "x0": grid["x0"], "y0": grid["y0"],
                            "xc": None if vname == "side" else float(ca[tg].mean()),
                            "fixed": nfix, "edge_max": float(edge.max()),
                            "long": long_drop,
                            "faces": len(tg), "steep": steep, "dist_max": dist_max, "discarded": discarded})
    if recut:   # 자른 다각형으로 한 번 더 투영한다 (자른 뒤에는 row_cut을 끈다)
        for d in decals:
            if id(d) in recut:
                d["pts"] = recut[id(d)]
                d["row_cut"] = False
        return project_decals(decals, views, shapes, uv_of, pos, nrm, uv, mat, side, mirror)
    # 2) 덮개 경계와 띠 경계에서 차체 삼각형을 다시 나눈 뒤 정점을 덮개 아래로 누른다 (앞·뒤 먼저, 옆은 나중).
    #    목표는 실제 덮개 점의 깊이 - PRESS_M이다
    order = sorted(press_polys, key=lambda v: v == "side")
    pms = {}
    for vname in order:
        polys = list(press_polys[vname].values())
        pms[vname] = shapely.union_all([Polygon(np.column_stack(views[vname]["to_model"](p[:, 0], p[:, 1]))).buffer(0)
                                        for p in polys]).buffer(PRESS_GROW_M).simplify(PRESS_SIMPLIFY_M)
    body = body_orig
    for vname in order:
        pm = pms[vname]
        body = _split_body(body, views[vname]["plane"], pm)
    if mirror is not None:   # 사이드미러 자리 혹은 주변 높이로 편다 (옆 뷰 mirror 다각형, 사진 픽셀)
        body = _flatten_mirror(body, np.column_stack(views["side"]["to_model"](mirror[:, 0], mirror[:, 1])))
    covered = _covered(body, views, pms, order)
    for vname in order:
        view = views[vname]
        for sign, _ in view["sides"]:
            src = press_src.get((vname, sign))
            if not src:
                continue
            pts = np.concatenate([q for q, _ in src])
            vals = np.concatenate([s for _, s in src])
            body = _press_body(body, view["plane"], sign, _press_weight(pms[vname]), _press_target(pts, vals))
    deco_out = {m: tuple(np.concatenate([part[i] for part in parts]) for i in range(3)) for m, parts in deco.items()}
    return deco_out, body, regions, covered


def _covered(body, views, pms, order):
    """차체 삼각형 중 무게중심이 덮개 다각형 안에 있고 면이 투영 축을 향한 것 (덮개 밑 차체). 앞·뒤 뷰는 덮개 쪽 (부호)만 본다.
    옆 뷰는 양쪽이다. 보닛·지붕처럼 축과 수직인 면은 덮개 밑이 아니다. 지붕·보닛·문 샘플에서 뺀다
    (옛 방식이 띠 안 조각을 버려 샘플에서 빠진 것과 같다)."""
    pos, nrm = body[0], body[1]
    cen = pos.mean(axis=1)
    facing_n = nrm.mean(axis=1)
    cov = np.zeros(len(pos), dtype=bool)
    for vname in order:
        view = views[vname]
        ab, wi = PLANE[view["plane"]]
        inside = shapely.contains_xy(pms[vname], cen[:, ab[0]], cen[:, ab[1]])
        inside &= np.abs(facing_n[:, wi]) > 0.7
        if len(view["sides"]) == 1:
            sign = view["sides"][0][0]
            inside &= sign * cen[:, wi] > 0
        cov |= inside
    return cov


def edge_fill(rgb, polys, px=EDGE_FILL_PX):
    """덮개 다각형 밖 px 픽셀을 가장 가까운 안쪽 색으로 채운다 (덮개의 여유 4 mm가 차체 흰 픽셀을 쓰지 않게)."""
    h, w = rgb.shape[:2]
    m = np.zeros((h, w), dtype=bool)
    for p in polys:
        m |= _poly_mask(p, (h, w))
    if not m.any():
        return rgb
    ring = ndi.binary_dilation(m, structure=_disk(px)) & ~m
    ind = _nearest_ind(~m)
    out = rgb.copy()
    out[ring] = rgb[ind[0][ring], ind[1][ring]]
    return out


def _face_normals(tris):
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def decal_summary(regions):
    """덮개 검사: 고친 깊이 점 수, 가장 긴 변 (m), 격자 3배 넘는 면 수, 부위별 80도 넘게 기운 면 수 / 전체 면 수."""
    steep, long_k, faces, long_f, fixed, emax = {}, {}, 0, 0, 0, 0.0
    dmax, discarded = {}, 0
    for r in regions:
        dmax[r["key"]] = max(dmax.get(r["key"], 0.0), r["dist_max"])
        discarded += r["discarded"]
        a, b = steep.get(r["key"], [0, 0])
        steep[r["key"]] = [a + r["steep"], b + r["faces"]]
        long_k[r["key"]] = long_k.get(r["key"], 0) + r["long"]
        faces += r["faces"]
        long_f += r["long"]
        fixed += r["fixed"]
        emax = max(emax, r["edge_max"])
    return {"fixed_points": fixed, "edge_max_m": round(emax, 3), "long_faces": long_f, "faces": faces,
            "steep_faces": steep, "long_by_key": {k: v for k, v in long_k.items() if v},
            "dist_max_mm": {k: round(1000 * v, 1) for k, v in dmax.items()}, "discarded_faces": discarded}


CENTRE_NAMES = {"windshield", "rear_window", "grille", "plate", "intake_center"}


def pair_check(regions):
    """짝 덮개 (_l, _r)의 |x| 차이와 가운데 부위의 |x| (mm). 앞·뒤 덮개만 본다."""
    xs = {}
    for r in regions:
        if r["xc"] is not None:
            xs.setdefault(r["key"], []).append(r["xc"])
    xm = {k: float(np.mean(v)) for k, v in xs.items()}
    out = {}
    for k, x in xm.items():
        view, name = k.split("/", 1)
        if name.endswith("_l") and f"{view}/{name[:-2]}_r" in xm:
            other = xm[f"{view}/{name[:-2]}_r"]
            out[f"{view}/{name[:-2]}"] = round(1000 * abs(abs(x) - abs(other)), 1)
        elif name in CENTRE_NAMES:
            out[k] = round(1000 * abs(x), 1)
    return out


def photo_centre(decals, view):
    """사진 한 장의 좌우 중심 열 (px): 같은 뷰 짝 덮개 (_l, _r) 중심 열의 평균. 짝이 없으면 None."""
    cen = {d["name"]: float(d["pts"][:, 0].mean()) for d in decals if d["view"] == view}
    vals = [(cen[n[:-2] + "_l"] + cen[n[:-2] + "_r"]) / 2 for n in cen
            if n.endswith("_l") and n[:-2] + "_r" in cen]
    return float(np.mean(vals)) if vals else None


def sym_cols(msk, cx):
    """사진 마스크 열 분포로 반폭을 재고, 중심 cx에 대칭인 (왼쪽, 오른쪽) 열을 돌려준다. 바깥 끝은 열 개수가 최대의 2%를 넘는 곳이다."""
    cs = msk.sum(axis=0)
    cols = np.nonzero(cs > 0.02 * cs.max())[0]
    half = min(cx - cols.min(), cols.max() - cx)
    return (float(cx - half), float(cx + half))


def paint_fill(rgb, polys, px=8):
    """차체 사진에서 덮개 다각형 (px 넓힘) 안 픽셀을 주변 도색 픽셀로 바꾼다 (덮개 밑 유리·등화·트림 색이 차체에 번지지 않게)."""
    h, w = rgb.shape[:2]
    m = np.zeros((h, w), dtype=bool)
    for p in polys:
        m |= _poly_mask(p, (h, w))
    m = ndi.binary_dilation(m, structure=_disk(px))
    if not m.any():
        return rgb
    return _at(rgb, _nearest_ind(m))


def soften_dark(atlas, body_mask, frac=0.75, radius=6):
    """차체 텍스처의 넓은 어두운 면을 도색 중앙 밝기의 frac 이상으로 올린다. 가는 선 (문 이음선)은 그대로 둔다.
    body_mask: 차체 영역 (True). 아직 칠하지 않은 칸 (밝기 0)은 중앙값 계산에서 뺀다."""
    lum = atlas @ np.array([0.299, 0.587, 0.114])
    paint = body_mask & (lum > 0.02)
    target = frac * np.median(lum[paint])
    dark = body_mask & (lum < target)
    large = ndi.binary_opening(dark, structure=_disk(radius)) & dark
    out = atlas.copy()
    scale = target / np.maximum(lum, 1e-3)
    out[large] = np.clip(atlas[large] * scale[large][:, None], 0.0, 1.0)
    return out


def cover_check(regions, body_pos, decal_pos, step=4):
    """영역 안을 축 방향으로 쏘아 재는 가림 검사 (%). 가장 바깥에 맞는 면이 덮개여야 정상이다.
    반환: 키 -> {decal (덮개가 보임), proud (덮개 삼각형이 있는데 차체가 덮개보다 바깥: 가림, 0이어야 한다),
    bare (덮개 구멍이라 차체가 보임), none (맞는 면 없음: 원래 차체 구멍), rays}."""
    allpos = np.concatenate([body_pos, decal_pos])
    is_dec = np.r_[np.zeros(len(body_pos), dtype=bool), np.ones(len(decal_pos), dtype=bool)]
    nd = len(body_pos)
    planes = {}
    stats = {}
    for r in regions:
        pname = r["plane"]
        if pname not in planes:
            ab, wi = PLANE[pname]
            planes[pname] = (allpos[:, :, list(ab)], allpos[:, :, wi])
        tri2, w3 = planes[pname]
        inner = r["inner"]
        x0, y0, x1, y1 = inner.bounds
        gx, gy = np.meshgrid(np.arange(np.floor(x0), np.ceil(x1) + 1, step, dtype=float),
                             np.arange(np.floor(y0), np.ceil(y1) + 1, step, dtype=float))
        inside = shapely.contains_xy(inner, gx.ravel(), gy.ravel())
        if not inside.any():
            continue
        px = gx.ravel()[inside]
        py = gy.ravel()[inside]
        ca, cb = r["to_model"](px, py)
        q = np.stack([ca, cb], axis=1)
        ti, _, ok = cast(q, tri2[:, 0], tri2[:, 1], tri2[:, 2], w3, r["sign"])
        _, _, dok = cast(q, tri2[nd:, 0], tri2[nd:, 1], tri2[nd:, 2], w3[nd:], r["sign"])
        body_out = ok & ~is_dec[ti]
        c = stats.setdefault(r["key"], np.zeros(5, dtype=np.int64))
        c += np.array([len(px), (ok & is_dec[ti]).sum(), (body_out & dok).sum(), (body_out & ~dok).sum(), (~ok).sum()])
    out = {}
    for k, (n, dec, proud, bare, none) in stats.items():
        den = max(int(n), 1)
        out[k] = {"decal": round(100.0 * dec / den, 2), "proud": round(100.0 * proud / den, 2),
                  "bare": round(100.0 * bare / den, 2), "none": round(100.0 * none / den, 2), "rays": int(n)}
    return out
