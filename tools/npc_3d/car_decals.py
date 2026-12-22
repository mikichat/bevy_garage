# 사진 다각형을 차체 위 얇은 덮개 면으로 바꾼다 (덮개 아틀라스, 광선 투사, 덮개 삼각분할)
"""차체 삼각형은 자르지 않는다. 재질 영역마다 덮개 면을 따로 만들어 차체 위에 얹는다.

  1. 다각형을 사진 픽셀 좌표에서 촘촘히 삼각분할한다 (경계점 유지, 안쪽 격자 SPACING_M).
  2. 각 점을 사진의 투영 방향으로 차체에 쏜다 (앞·뒤는 z축, 옆은 x축). 처음 만나는 면을 쓴다.
  3. 덮개는 차체 법선 쪽으로 OFFSET만큼 띄운다. UV는 그 사진 픽셀 좌표 그대로다 (사진 혼합 없음).
  4. 투영 방향과 60도 넘게 벌어진 덮개 삼각형은 버린다 (유리는 예외). 유리 법선은 평면 법선과 차체 법선을 섞는다.
"""
import json
import os

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import Delaunay

DECAL_MATS = ("car_glass", "car_trim", "car_light_front", "car_light_rear", "car_signal_l", "car_signal_r")
VIEW_ORDER = ("front", "side", "rear")
OFFSET = 0.003          # 덮개를 차체 법선 쪽으로 띄우는 거리 (m)
SPACING_M = 0.05        # 덮개 안쪽 격자 간격 (m)
MAX_EDGE_M = 0.25       # 덮개 삼각형 모서리가 이보다 길면 버린다 (다른 차체 조각으로 튄 것)
COS_LIMIT = 0.5         # 투영 방향과 60도 이내 (cos 0.5 이상)
GLASS_PLANE_MIX = 0.7   # 유리 덮개 법선 = 평면 법선 0.7 + 차체 법선 0.3


def load_decals(path, kind):
    """car_regions.json에서 차종의 덮개 다각형을 읽는다. 차종 항목이 없으면 ([], {})다.
    점은 사진 원본 픽셀 좌표다 (왼쪽 위가 원점). 번호판 (plate)은 판의 위치와 크기만 준다. 미러는 쓰지 않는다."""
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
                continue
            if r["material"] not in DECAL_MATS:
                raise ValueError(f"덮개 재질이 아니다: {r['material']} ({kind} {view} {name})")
            decals.append({"view": view, "mat": r["material"], "pts": pts, "name": name})
    return decals, plates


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


def triangulate(pts, shape, spacing):
    """사진 픽셀 다각형을 삼각분할한다: 경계점 (spacing/2 간격) + 안쪽 격자. 반환: 점 (n,2) = (열, 행), 삼각형 (m,3)."""
    import cv2
    h, w = shape
    canvas = np.zeros((h, w), np.uint8)
    cv2.fillPoly(canvas, [np.round(pts * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
    inside = canvas.astype(bool)
    dist_in = ndi.distance_transform_edt(inside)
    step = 0.5 * spacing
    bnd = []
    for p, q in zip(pts, np.roll(pts, -1, axis=0)):
        n = max(int(np.ceil(np.linalg.norm(q - p) / step)), 1)
        t = np.arange(n) / n
        bnd.append(p[None, :] + t[:, None] * (q - p)[None, :])
    bnd = np.vstack(bnd)
    x0, y0 = np.floor(pts.min(axis=0))
    x1, y1 = pts.max(axis=0)
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1, spacing), np.arange(y0, y1 + 1, spacing))
    g = np.stack([gx.ravel(), gy.ravel()], axis=1)
    gi = np.clip(np.round(g[:, ::-1]).astype(int), 0, [h - 1, w - 1])
    keep = inside[gi[:, 0], gi[:, 1]] & (dist_in[gi[:, 0], gi[:, 1]] > 0.5 * spacing)
    P = np.unique(np.vstack([bnd, g[keep]]), axis=0)
    tri = Delaunay(P).simplices
    cen = P[tri].mean(axis=1)
    ci = np.clip(np.round(cen[:, ::-1]).astype(int), 0, [h - 1, w - 1])
    return P, tri[inside[ci[:, 0], ci[:, 1]]]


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


def project_decals(decals, views, shapes, uv_of, pos, nrm):
    """덮개 삼각형을 만든다. 반환: 재질 이름 -> (위치 (k,3,3), 법선 (k,3,3), UV (k,3,2)), 덮개가 덮은 차체 삼각형 번호 배열.
    views: 뷰 -> {"plane": "xy" 또는 "yz", "sides": [(부호, 투영 방향)], "to_model": (열, 행) -> 평면 좌표, "ppm": 픽셀/m}.
    shapes: 뷰 -> 사진 (높이, 너비). uv_of(뷰, 열, 행) -> (u, v). pos, nrm: 차체 삼각형 꼭짓점 (T,3,3)."""
    planes = {"xy": (pos[:, :, [0, 1]], pos[:, :, 2]), "yz": (pos[:, :, [1, 2]], pos[:, :, 0])}
    out = {}
    covered = []
    for d in decals:
        view = views[d["view"]]
        pts, tri = triangulate(d["pts"], shapes[d["view"]], SPACING_M * view["ppm"])
        if len(tri) == 0:
            continue
        a, b = view["to_model"](pts[:, 0], pts[:, 1])
        q = np.stack([a, b], axis=1)
        tri2, w3 = planes[view["plane"]]
        glass = d["mat"] == "car_glass"
        for sign, dirv in view["sides"]:
            dirv = np.asarray(dirv, float)
            ti, bary, ok = cast(q, tri2[:, 0], tri2[:, 1], tri2[:, 2], w3, sign)
            P3 = (bary[:, :, None] * pos[ti]).sum(axis=1)
            N3 = (bary[:, :, None] * nrm[ti]).sum(axis=1)
            N3 = N3 / np.maximum(np.linalg.norm(N3, axis=1, keepdims=True), 1e-12)
            good = ok[tri].all(axis=1)
            pt = P3[tri]
            edge = np.max(np.linalg.norm(pt - np.roll(pt, -1, axis=1), axis=2), axis=1)
            good &= edge <= MAX_EDGE_M
            if not glass:
                cosv = (N3[tri].mean(axis=1) @ dirv)
                good &= cosv >= COS_LIMIT
            if not good.any():
                continue
            if glass:
                X = pt[good].reshape(-1, 3)
                Xc = X - X.mean(axis=0)
                plane_n = np.linalg.svd(Xc, full_matrices=False)[2][-1]
                if plane_n @ dirv < 0:
                    plane_n = -plane_n
                N3 = GLASS_PLANE_MIX * plane_n[None, :] + (1 - GLASS_PLANE_MIX) * N3
                N3 = N3 / np.maximum(np.linalg.norm(N3, axis=1, keepdims=True), 1e-12)
            tg = tri[good]
            vpos = P3[tg] + N3[tg] * OFFSET
            vnrm = N3[tg]
            cc = pts[tg][:, :, 0]
            rr = pts[tg][:, :, 1]
            u, v = uv_of(d["view"], cc, rr)
            vuv = np.stack([u, v], axis=-1)
            out.setdefault(d["mat"], []).append((vpos, vnrm, vuv))
            covered.append(np.unique(ti[tg].ravel()))
    merged = {}
    for mat, parts in out.items():
        merged[mat] = tuple(np.concatenate([p[k] for p in parts]) for k in range(3))
    cov = np.unique(np.concatenate(covered)) if covered else np.zeros(0, dtype=np.int64)
    return merged, cov


def fill_under(atlas, uv_tris):
    """덮개 밑 차체 텍스처를 주변 도색 색으로 메운다. 덮은 차체 삼각형의 UV 영역을 5 px 넓혀서 채운다."""
    import cv2
    S = atlas.shape[0]
    mask = np.zeros((S, S), np.uint8)
    for t in uv_tris:
        cv2.fillPoly(mask, [np.round(t * S).astype(np.int32)], 1)
    m = ndi.binary_dilation(mask.astype(bool), structure=_disk(5))
    if not m.any():
        return atlas
    ind = ndi.distance_transform_edt(m, return_distances=False, return_indices=True)
    out = atlas.copy()
    out[m] = atlas[ind[0][m], ind[1][m]]
    return out
