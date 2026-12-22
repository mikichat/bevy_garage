# 사진 다각형을 차체 위 얇은 덮개 면으로 바꾼다 (덮개 아틀라스, 광선 투사, 덮개 깊이 격자, 도색 비율 측정)
"""차체 삼각형은 자르지 않는다. 재질 영역마다 덮개 면을 따로 만들어 차체 위에 얹는다.

  1. 다각형 안을 사진 픽셀 격자 (GRID_PX)로 덮고, 각 격자점을 투영 방향으로 차체에 쏜다 (첫 면).
  2. 빗나간 점과 이웃보다 크게 튀는 점은 이웃 값으로 채운 뒤 부드럽게 만든다 (부드러운 깊이).
  3. 덮개 깊이는 부드러운 깊이와 실제 차체 표면 중 바깥쪽에 OFFSET을 더한 값이다. 다각형 안 삼각형은 버리지 않는다.
  4. UV는 그 사진 픽셀 좌표 그대로다. 정면·후면 등화 덮개와 겹치는 옆 등화 덮개 삼각형만 버린다.
"""
import json
import os

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import Delaunay

DECAL_MATS = ("car_glass", "car_trim", "car_light_front", "car_light_rear", "car_signal_l", "car_signal_r")
VIEW_ORDER = ("front", "side", "rear")
OFFSET = 0.003          # 덮개를 차체 바깥쪽으로 띄우는 거리 (m)
SPACING_M = 0.05        # 덮개 삼각분할의 안쪽 격자 간격 (m)
GRID_PX = 4            # 덮개 깊이 격자 간격 (사진 px)
OUTLIER_M = 0.004      # 이웃 중앙값보다 이만큼 튀는 빗나간 점은 이웃 값으로 채운다 (m)
SMOOTH_SIGMA = 1.5     # 부드러운 깊이의 평활 (격자 칸)
GLASS_PLANE_MIX = 0.7  # 유리 덮개 법선 = 최소제곱 평면 법선 0.7 + 차체 법선 0.3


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


def triangulate(pts, shape, spacing):
    """사진 픽셀 다각형을 삼각분할한다: 경계점 (spacing/2 간격) + 안쪽 격자. 반환: 점 (n,2) = (열, 행), 삼각형 (m,3)."""
    h, w = shape
    inside = _poly_mask(pts, shape)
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


def _to_xyz(plane, a, b, w):
    if plane == "xy":
        return np.stack([a, b, w], axis=-1)
    return np.stack([w, a, b], axis=-1)


def _planes(pos):
    return {"xy": (pos[:, :, [0, 1]], pos[:, :, 2]), "yz": (pos[:, :, [1, 2]], pos[:, :, 0])}


def _refine(P, a, b, s, n_v, ti_v, tri, tri2, w3, nrm, sign, rounds=3):
    """차체가 덮개 삼각형 가운데를 뚫으면 (무게중심의 차체 깊이가 덮개보다 바깥) 그 무게중심에 꼭짓점을 넣고 세 조각으로 나눈다.
    어느 삼각형도 버리지 않고, 나눈 조각은 이웃과 같은 꼭짓점을 쓴다. 새 꼭짓점의 깊이는 차체 실제 깊이 + OFFSET이다."""
    for _ in range(rounds):
        cs = s[tri].mean(axis=1)
        ca = a[tri].mean(axis=1)
        cb = b[tri].mean(axis=1)
        ti, bary, ok = cast(np.stack([ca, cb], axis=1), tri2[:, 0], tri2[:, 1], tri2[:, 2], w3, sign)
        act = np.where(ok, sign * (bary * w3[ti]).sum(axis=1), -np.inf)
        bad = np.nonzero(act > cs - 0.5 * OFFSET)[0]
        if len(bad) == 0:
            break
        m = len(a) + np.arange(len(bad))
        nb = (bary[bad][:, :, None] * nrm[ti[bad]]).sum(axis=1)
        nb = nb / np.maximum(np.linalg.norm(nb, axis=1, keepdims=True), 1e-12)
        P = np.vstack([P, P[tri[bad]].mean(axis=1)])
        a = np.concatenate([a, ca[bad]])
        b = np.concatenate([b, cb[bad]])
        s = np.concatenate([s, act[bad] + OFFSET])
        n_v = np.vstack([n_v, nb])
        ti_v = np.concatenate([ti_v, ti[bad]])
        tb = tri[bad]
        tri = np.vstack([np.delete(tri, bad, axis=0),
                         np.stack([tb[:, 0], tb[:, 1], m], axis=1),
                         np.stack([tb[:, 1], tb[:, 2], m], axis=1),
                         np.stack([tb[:, 2], tb[:, 0], m], axis=1)])
    return P, a, b, s, n_v, ti_v, tri


def project_decals(decals, views, shapes, uv_of, pos, nrm):
    """덮개 삼각형을 만든다. 반환: 재질 이름 -> (위치 (k,3,3), 법선 (k,3,3), UV (k,3,2)), 덮개가 덮은 차체 삼각형 번호.
    views: 뷰 -> {"plane": "xy" 또는 "yz", "sides": [(부호, 투영 방향)], "to_model": (열, 행) -> 평면 좌표, "ppm": 픽셀/m}.
    shapes: 뷰 -> 사진 (높이, 너비). uv_of(뷰, 열, 행) -> (u, v). pos, nrm: 차체 삼각형 꼭짓점 (T,3,3)."""
    planes = _planes(pos)
    out = {}
    covered = []
    lamp_hits = set()
    # 정면·후면을 먼저 처리한다: 옆 등화 덮개가 같은 면을 덮으면 정면·후면 쪽을 남긴다
    for d in sorted(decals, key=lambda d: d["view"] == "side"):
        view = views[d["view"]]
        h, w = shapes[d["view"]]
        pts = d["pts"]
        x0 = int(max(np.floor(pts[:, 0].min()) - 2, 0))
        x1 = int(min(np.ceil(pts[:, 0].max()) + 2, w - 1))
        y0 = int(max(np.floor(pts[:, 1].min()) - 2, 0))
        y1 = int(min(np.ceil(pts[:, 1].max()) + 2, h - 1))
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1, GRID_PX, dtype=float), np.arange(y0, y1 + 1, GRID_PX, dtype=float))
        mask = _poly_mask(pts, (h, w))
        inside = mask[np.clip(np.round(gy).astype(int), 0, h - 1), np.clip(np.round(gx).astype(int), 0, w - 1)]
        if not inside.any():
            continue
        cpts = np.stack([gx[inside], gy[inside]], axis=1)
        ca, cb = view["to_model"](cpts[:, 0], cpts[:, 1])
        q = np.stack([ca, cb], axis=1)
        tri2, w3 = planes[view["plane"]]
        glass = d["mat"] == "car_glass"
        for sign, direction in view["sides"]:
            ti, bary, ok = cast(q, tri2[:, 0], tri2[:, 1], tri2[:, 2], w3, sign)
            if not ok.any():
                continue
            s_pt = np.where(ok, sign * (bary * w3[ti]).sum(axis=1), np.nan)
            n_pt = (bary[:, :, None] * nrm[ti]).sum(axis=1)
            n_pt = n_pt / np.maximum(np.linalg.norm(n_pt, axis=1, keepdims=True), 1e-12)
            S = np.full(gx.shape, np.nan)
            S[inside] = s_pt
            TI = np.zeros(gx.shape, dtype=np.int64)
            TI[inside] = ti
            NN = np.zeros(gx.shape + (3,))
            NN[inside] = n_pt
            # 빗나간 점 채우기 -> 이웃보다 크게 튀는 점은 이웃 값으로 바꾸기 -> 부드러운 깊이
            ind = _nearest_ind(np.isnan(S))
            S1 = _at(S, ind)
            TI1 = _at(TI, ind)
            NN1 = _at(NN, ind)
            med = ndi.median_filter(S1, size=5)
            spike = np.abs(S1 - med) > OUTLIER_M
            ind2 = _nearest_ind(spike)
            S2 = _at(S1, ind2)
            TI2 = _at(TI1, ind2)
            NN2 = _at(NN1, ind2)
            sm = ndi.gaussian_filter(S2, SMOOTH_SIGMA)
            S_dec = np.maximum(sm, S2)
            # 삼각분할 점 (사진 px): 덮개 깊이와 법선을 격자에서 읽는다
            P, tri = triangulate(pts, (h, w), SPACING_M * view["ppm"])
            if len(tri) == 0:
                continue
            gi = np.clip((P[:, 1] - y0) / GRID_PX, 0, S_dec.shape[0] - 1)
            gj = np.clip((P[:, 0] - x0) / GRID_PX, 0, S_dec.shape[1] - 1)
            s_v = ndi.map_coordinates(S_dec, [gi, gj], order=1, mode="nearest")
            near = (np.round(gi).astype(int), np.round(gj).astype(int))
            ti_v = TI2[near]
            n_v = NN2[near]
            n_v = n_v / np.maximum(np.linalg.norm(n_v, axis=1, keepdims=True), 1e-12)
            a, b = view["to_model"](P[:, 0], P[:, 1])
            # 꼭짓점마다 차체 실제 표면을 다시 쏜다: 격자 보간은 지붕·유리 모서리처럼 가파른 곳에서 차체를 뚫는다
            ti_p, bary_p, ok_p = cast(np.stack([a, b], axis=1), tri2[:, 0], tri2[:, 1], tri2[:, 2], w3, sign)
            act = np.where(ok_p, sign * (bary_p * w3[ti_p]).sum(axis=1), -np.inf)
            s_v = np.maximum(s_v, act) + OFFSET
            P, a, b, s_v, n_v, ti_v, tg = _refine(P, a, b, s_v, n_v, ti_v, tri, tri2, w3, nrm, sign)
            pos3 = _to_xyz(view["plane"], a, b, sign * s_v)
            if glass:
                X = pos3[tg].reshape(-1, 3)
                Xc = X - X.mean(axis=0)
                plane_n = np.linalg.svd(Xc, full_matrices=False)[2][-1]
                if plane_n @ np.asarray(direction, float) < 0:
                    plane_n = -plane_n
                n_v = GLASS_PLANE_MIX * plane_n[None, :] + (1 - GLASS_PLANE_MIX) * n_v
                n_v = n_v / np.maximum(np.linalg.norm(n_v, axis=1, keepdims=True), 1e-12)
            keep = np.ones(len(tg), dtype=bool)
            if d["view"] == "side" and d["mat"] in ("car_light_front", "car_light_rear") and lamp_hits:
                keep = ~np.isin(ti_v[tg], list(lamp_hits)).any(axis=1)
            tk = tg[keep]
            if len(tk) == 0:
                continue
            if d["view"] != "side" and d["mat"] in ("car_light_front", "car_light_rear"):
                lamp_hits.update(np.unique(ti_v[tk]).tolist())
            vpos = pos3[tk]
            vnrm = n_v[tk]
            cc = P[tk][:, :, 0]
            rr = P[tk][:, :, 1]
            u, v = uv_of(d["view"], cc, rr)
            vuv = np.stack([u, v], axis=-1)
            out.setdefault(d["mat"], []).append((vpos, vnrm, vuv))
            covered.append(np.unique(ti_v[tk].ravel()))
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
    return _at(atlas, _nearest_ind(m))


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


def paint_ratio(decals, views, shapes, body_pos, decal_pos, step=4):
    """덮개 다각형 안을 축 방향으로 쏘아, 맨 앞 면이 차체 도색인 비율 (%)을 부위별로 돌려준다. 맞는 면이 없으면 도색으로 센다."""
    allpos = np.concatenate([body_pos, decal_pos])
    is_dec = np.concatenate([np.zeros(len(body_pos), dtype=bool), np.ones(len(decal_pos), dtype=bool)])
    planes = _planes(allpos)
    counts = {}
    for d in decals:
        view = views[d["view"]]
        h, w = shapes[d["view"]]
        mask = _poly_mask(d["pts"], (h, w))
        ys, xs = np.nonzero(mask[::step, ::step])
        if len(xs) == 0:
            continue
        cpts = np.stack([xs * step, ys * step], axis=1).astype(float)
        a, b = view["to_model"](cpts[:, 0], cpts[:, 1])
        q = np.stack([a, b], axis=1)
        tri2, w3 = planes[view["plane"]]
        key = f"{d['view']}/{d['name'] or d['mat']}"
        for sign, _ in view["sides"]:
            ti, bary, ok = cast(q, tri2[:, 0], tri2[:, 1], tri2[:, 2], w3, sign)
            paint = (~ok) | (~is_dec[ti])
            c = counts.setdefault(key, [0, 0])
            c[0] += int(paint.sum())
            c[1] += int(len(paint))
    return {k: round(100.0 * p / max(n, 1), 2) for k, (p, n) in counts.items()}
