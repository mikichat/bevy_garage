# 원본 앞 사진의 실루엣에 맞춰 사람 메시의 어깨·허리·골반 폭과 몸 두께를 높이별로 맞추는 보조 함수
"""사람 메시 비례 맞춤 (build_person.py에서 가져다 쓴다).

- silhouette: 정면 투영 실루엣 마스크 (행 0 = 정수리, 마지막 행 = 발바닥)
- photo_run_width / model_run_width: 같은 높이 비율에서 중심을 포함하는 연속 구간 폭 (키 대비)
- fit_proportions: 어깨·허리·골반 높이에서 사진 폭/모델 폭 비를 구해 x를 높이별로 곱한다
- fit_depth: 가슴·허리·골반 높이에서 몸 두께(z 폭)/너비가 0.66 미만이면 z를 늘린다
- smooth_head: 목 위 머리 정점을 매끈한 타원체 표면으로 옮겨 얼굴 찢어짐을 줄인다

높이 비율 f는 발바닥 0, 정수리 1이다. 중심 연속 구간은 팔과 몸통이 붙은 행에서는 팔까지 포함할 수 있다.
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ANCHOR_SHOULDER = 0.80
ANCHOR_WAIST = 0.606
ANCHOR_HIP = 0.531
DEPTH_BANDS = (0.714, 0.606, 0.531)
DEPTH_MIN = 0.66
RES = 1024


def _run_bounds(row, center):
    """center 열 (또는 가장 가까운 True 열)을 포함하는 연속 구간의 (왼쪽, 오른쪽) 인덱스."""
    xs = np.where(row)[0]
    if len(xs) == 0:
        return None
    c = int(round(center))
    if not row[c]:
        c = int(xs[np.argmin(np.abs(xs - c))])
    lo = c
    while lo - 1 >= 0 and row[lo - 1]:
        lo -= 1
    hi = c
    while hi + 1 < len(row) and row[hi + 1]:
        hi += 1
    return lo, hi


def silhouette(v, f, rows=RES):
    """정면(+Z 방향에서 본) 실루엣. 반환: (마스크, sx, sy, xmin, ymin, H)."""
    xmin, xmax = float(v[:, 0].min()), float(v[:, 0].max())
    ymin, ymax = float(v[:, 1].min()), float(v[:, 1].max())
    H = ymax - ymin
    sy = (rows - 1) / H
    cols = int(round(rows * (xmax - xmin) / H)) + 4
    sx = (cols - 4) / (xmax - xmin)
    img = Image.new("L", (cols, rows), 0)
    d = ImageDraw.Draw(img)
    px = (v[:, 0] - xmin) * sx + 2
    py = (ymax - v[:, 1]) * sy
    for a, b, c in np.asarray(f):
        d.polygon([(px[a], py[a]), (px[b], py[b]), (px[c], py[c])], fill=255)
    return np.asarray(img) > 0, sx, sy, xmin, ymin, H


def model_run_width(v, f, frac):
    """모델 실루엣의 높이 frac에서 중심 연속 구간 폭 (키 대비 비율)."""
    mask, sx, sy, xmin, ymin, H = silhouette(v, f)
    xmax = xmin + (mask.shape[1] - 4) / sx
    center = ((xmin + xmax) / 2 - xmin) * sx + 2
    row = int(round((1.0 - frac) * (mask.shape[0] - 1)))
    b = _run_bounds(mask[row], center)
    if b is None:
        return 0.0
    return (b[1] - b[0] + 1) / sx / H


def photo_run_width(alpha_path, frac):
    """원본 컷아웃 알파의 높이 frac에서 중심 연속 구간 폭 (키 대비, 사진 픽셀 비율은 등방)."""
    a = np.asarray(Image.open(alpha_path).convert("RGBA"))[..., 3] > 127
    ys, xs = np.where(a)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    Hpx = y1 - y0 + 1
    row = int(round(y1 - frac * (Hpx - 1)))
    b = _run_bounds(a[row], (x0 + x1) / 2.0)
    if b is None:
        return 0.0
    return (b[1] - b[0] + 1) / Hpx


def _interp_profile(v, pts):
    """높이 비율 pts=[(f, k), ...]을 정점 y에 선형 보간한 배율 (f 구간 밖은 가장자리 값)."""
    ymin, H = float(v[:, 1].min()), float(v[:, 1].max() - v[:, 1].min())
    fs = np.array([p[0] for p in pts])
    ks = np.array([p[1] for p in pts])
    return np.interp((v[:, 1] - ymin) / H, fs, ks)


def fit_proportions(v, f, alpha_path, clamp=(0.84, 1.15)):
    """사진 중심 폭과 모델 중심 폭의 비를 어깨·허리·골반 높이에 맞춰 x 배율로 쓴다.

    반환: (맞춘 정점, 정보). 정보에는 높이별 사진/모델 폭과 적용 배율을 담는다.
    """
    info = {}
    ratios = {}
    for name, fr in (("shoulder", ANCHOR_SHOULDER), ("waist", ANCHOR_WAIST), ("hip", ANCHOR_HIP)):
        pw = photo_run_width(alpha_path, fr)
        mw = model_run_width(v, f, fr)
        r = float(np.clip(pw / max(mw, 1e-6), *clamp)) if mw > 1e-6 and pw > 1e-6 else 1.0
        ratios[name] = r
        info[name] = {"frac": fr, "photo_w": round(pw, 4), "model_w_before": round(mw, 4), "scale_x": round(r, 4)}
    pts = [
        (0.0, 1.0), (0.40, 1.0), (ANCHOR_HIP, ratios["hip"]), (ANCHOR_WAIST, ratios["waist"]),
        (ANCHOR_SHOULDER, ratios["shoulder"]), (0.90, 1.0), (1.0, 1.0),
    ]
    v2 = np.asarray(v, dtype=np.float64).copy()
    v2[:, 0] *= _interp_profile(v2, pts)
    # 적용 후 확인값
    for name, fr in (("shoulder", ANCHOR_SHOULDER), ("waist", ANCHOR_WAIST), ("hip", ANCHOR_HIP)):
        info[name]["model_w_after"] = round(model_run_width(v2, f, fr), 4)
    return v2, info


def drop_slivers(v, f, min_edge=0.003):
    """가장 짧은 변이 min_edge보다 짧은 조각 삼각형을 뺀다 (관절 회전 때 배율이 튀는 원인). 반환: (면, 제거 수)."""
    f = np.asarray(f)
    e = np.stack([np.linalg.norm(v[f[:, i]] - v[f[:, j]], axis=1) for i, j in ((0, 1), (1, 2), (2, 0))], 1)
    keep = e.min(1) >= min_edge
    return f[keep], int((~keep).sum())


def drop_islands(v, f, min_faces=30):
    """면 수가 min_faces보다 적은 떠 있는 연결 요소를 뺀다 (손끝 조각이 팔과 끊기면 A자 위치에 남는다). 반환: (면, 제거 면 수)."""
    f = np.asarray(f)
    n = len(v)
    rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    _, lab = connected_components(A, directed=False)
    face_lab = lab[f[:, 0]]
    counts = np.bincount(face_lab, minlength=lab.max() + 1)
    keep = counts[face_lab] >= min_faces
    return f[keep], int((~keep).sum())


def drop_foot_outliers(v, f, y_cut, margin=0.03):
    """발목 아래(y_cut 미만)에서 정강이 열 바깥으로 여유 margin 넘게 나간 정점을 가진 면을 뺀다.

    정강이 열은 y 0.25~0.35 구간에서 좌우 각각 1~99 백분위 x로 잰다. 정상 발은 열 바깥으로 약 2 cm만 나가고,
    바닥 그림자가 형태로 들어간 뾰족한 조각은 그보다 훨씬 멀리 나간다. 반환: (면, 제거 수).
    """
    f = np.asarray(f)
    band = (v[:, 1] > 0.25) & (v[:, 1] < 0.35)
    r = band & (v[:, 0] > 0.01)
    l = band & (v[:, 0] < -0.01)
    r_hi = np.percentile(v[r, 0], 99) if r.any() else np.inf
    l_lo = np.percentile(v[l, 0], 1) if l.any() else -np.inf
    cen = v[f].mean(1)
    fx = v[f, 0]
    out_r = (fx > r_hi + margin).any(1)
    out_l = (fx < l_lo - margin).any(1)
    bad = (cen[:, 1] < y_cut) & (((cen[:, 0] > 0) & out_r) | ((cen[:, 0] <= 0) & out_l))
    return f[~bad], int(bad.sum())


def long_edge_count(pa, pb, faces, limit=2.5):
    """pb에서 변 길이가 pa 대비 limit배를 넘는 삼각형 수와 최대 배율 (pa는 기준 자세)."""
    faces = np.asarray(faces)
    ratios = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        la = np.linalg.norm(pa[faces[:, i]] - pa[faces[:, j]], axis=1)
        lb = np.linalg.norm(pb[faces[:, i]] - pb[faces[:, j]], axis=1)
        ratios.append(lb / np.maximum(la, 1e-9))
    r = np.stack(ratios, axis=1)
    return int((r > limit).any(1).sum()), float(r.max())


def fit_depth(v, f, lo=DEPTH_MIN, hi=1.25):
    """몸통 높이에서 몸 두께(z 폭)/너비가 lo보다 작으면 z를 늘린다 (최대 hi배, 발바닥 y=0은 그대로)."""
    info = {}
    pts = [(0.0, 1.0), (0.40, 1.0)]
    for fr in DEPTH_BANDS:
        w = model_run_width(v, f, fr)
        ymin = float(v[:, 1].min()); H = float(v[:, 1].max() - v[:, 1].min())
        y = ymin + fr * H
        m = (np.abs(v[:, 1] - y) < 0.01) & (np.abs(v[:, 0]) < 0.5 * w * H)
        dz = float(v[m, 2].max() - v[m, 2].min()) if m.sum() >= 5 else 0.0
        ratio = dz / max(w * H, 1e-6)
        k = float(np.clip(lo / ratio, 1.0, hi)) if ratio > 1e-6 and ratio < lo else 1.0
        info[f"{fr}"] = {"width": round(w * H, 4), "depth": round(dz, 4), "d_over_w": round(ratio, 3), "scale_z": round(k, 4)}
        pts.append((fr, k))
    pts += [(0.90, 1.0), (1.0, 1.0)]
    pts.sort(key=lambda p: p[0])
    v2 = np.asarray(v, dtype=np.float64).copy()
    v2[:, 2] *= _interp_profile(v2, pts)
    return v2, info


def head_silhouette(alpha, bbox, xmin, xmax, ymin, ymax, mirror, ys):
    """사진 알파에서 높이 ys마다 x=0 중심의 실루엣 반폭(+x쪽, -x쪽, 미터)을 구한다.

    사진 열 매핑은 build_person.bake_texture와 같다 (mirror면 뒷사진, 영상 왼쪽이 +x).
    """
    x0b, y0b, x1b, y1b = [int(t) for t in bbox]
    H_, W_ = alpha.shape
    mpp = (xmax - xmin) / max(x1b - x0b, 1)
    fx0 = (0.0 - xmin) / (xmax - xmin)
    col0 = (x1b - fx0 * (x1b - x0b)) if mirror else (x0b + fx0 * (x1b - x0b))
    c = int(min(max(round(col0), 0), W_ - 1))
    pos, neg = [], []
    for y in ys:
        fy = (ymax - y) / (ymax - ymin)
        row = int(min(max(round(y0b + fy * (y1b - y0b)), 0), H_ - 1))
        if alpha[row, c] < 0.5:
            pos.append(0.0); neg.append(0.0)
            continue
        l = c
        while l - 1 >= 0 and alpha[row, l - 1] >= 0.5:
            l -= 1
        r = c
        while r + 1 < W_ and alpha[row, r + 1] >= 0.5:
            r += 1
        left_m = (c - l) * mpp
        right_m = (r - c) * mpp
        if mirror:
            pos.append(left_m); neg.append(right_m)
        else:
            pos.append(right_m); neg.append(left_m)
    return np.array(pos), np.array(neg)


def smooth_head(v, f, neck_y, sil=None, blend=0.06, iters=8):
    """목 위 머리 정점을 매끈한 타원체 표면으로 옮긴 뒤, 앞·뒤 사진 실루엣 폭에 맞춰 옆으로 키운다.

    TripoSR 머리는 면이 적고 입·턱·귀 부근에 뾰족한 돌출과 찢어진 조각이 있어 옆 보기에서 얼굴이 일그러진다.
    정수리~목 사이 높이를 세로 반지름으로 하는 타원체를 머리의 기준으로 쓴다.
    sil(head_silhouette 결과)가 있으면 높이별 실루엣 폭을 따라 x·z를 늘려 머리카락 부피를 살린다.
    목과 맞닿는 띠(neck_y ~ neck_y+blend)는 원래 위치와 섞어 이음새가 끊기지 않게 한다.
    """
    v2 = np.asarray(v, dtype=np.float64).copy()
    top = float(v2[:, 1].max())
    yc = 0.5 * (top + neck_y)
    ry = 0.5 * (top - neck_y)
    band = np.abs(v2[:, 1] - yc) < 0.3 * ry
    xs = v2[band, 0]; zs = v2[band, 2]
    cx, cy = 0.0, yc
    cz = float(np.median(zs))
    rx = 0.5 * float(np.percentile(xs, 99) - np.percentile(xs, 1))
    rz = 0.5 * float(np.percentile(zs, 99) - np.percentile(zs, 1))
    c = np.array([cx, cy, cz])
    r = np.array([rx, ry, rz])
    t = np.clip((v2[:, 1] - neck_y) / blend, 0.0, 1.0)
    w = (t * t * (3.0 - 2.0 * t))[:, None]
    d = (v2 - c) / r
    s = 1.0 / np.maximum(np.linalg.norm(d, axis=1), 1e-6)
    e = c + (v2 - c) * s[:, None]
    info = {"center": [round(cx, 4), round(cy, 4), round(cz, 4)],
            "radii": [round(rx, 4), round(ry, 4), round(rz, 4)], "top": round(top, 4)}
    if sil is not None:
        ys = sil["ys"]
        yq = np.clip(v2[:, 1], ys[0], ys[-1])
        fp = np.interp(yq, ys, sil["fpos"]); fn = np.interp(yq, ys, sil["fneg"])
        bp = np.interp(yq, ys, sil["bpos"]); bn = np.interp(yq, ys, sil["bneg"])
        side = v2[:, 0] >= 0
        wf = np.where(side, fp, fn); wb = np.where(side, bp, bn)
        wz = np.clip((v2[:, 2] - cz) / 0.04 + 0.5, 0.0, 1.0)
        wsel = wz * wf + (1.0 - wz) * wb
        well = rx * np.sqrt(np.maximum(1.0 - ((yq - yc) / ry) ** 2, 0.02))
        k = np.clip(wsel / np.maximum(well, 1e-3), 0.75, 1.6)
        e[:, 0] = cx + (e[:, 0] - cx) * k
        e[:, 2] = cz + (e[:, 2] - cz) * k
        info["silhouette_scale"] = [round(float(k.min()), 3), round(float(k.max()), 3)]
    out = (1.0 - w) * v2 + w * e
    # 턱·입 부근의 뾰족한 웨지를 없애려고 머리 정점을 이웃 평균으로 몇 번 펴고, 기준 표면(타원체 또는 실루엣 타원체)에 다시 올린다
    n = len(v2)
    fa = np.asarray(f, dtype=np.int64)
    rows = np.concatenate([fa[:, 0], fa[:, 1], fa[:, 2], fa[:, 1], fa[:, 2], fa[:, 0]])
    cols = np.concatenate([fa[:, 1], fa[:, 2], fa[:, 0], fa[:, 0], fa[:, 1], fa[:, 2]])
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1.0)
    head = w[:, 0] >= 0.99
    for _ in range(iters):
        nb = (A @ out) / deg[:, None]
        out[head] = 0.5 * out[head] + 0.5 * nb[head]
        if sil is None:
            dd = (out - c) / r
            ss = 1.0 / np.maximum(np.linalg.norm(dd, axis=1), 1e-6)
            out[head] = (c + (out - c) * ss[:, None])[head]
    return out, info


def fill_crotch_holes(v, f, hip_y, cut_y, max_n=12):
    """사타구니·골반 높이에 걸친 열린 경계 루프만 중심점 부채꼴로 메운다.

    루프가 cut_y(다리 분리 높이) 위까지 올라오고 hip_y-0.30 ~ hip_y+0.12 안에 있을 때만 메운다.
    다리 사이 아래쪽 틈과 발바닥 같은 열린 경계는 그대로 둔다. 걸을 때 셔츠 밑단과 바지 사이의 흰·검은 틈을 막는다.
    정점을 추가하므로 (v, f)를 돌려준다.
    """
    v2 = np.asarray(v, dtype=np.float64)
    f2 = np.asarray(f, dtype=np.int64)
    he = set()
    for a, b, c in f2:
        he.add((a, b)); he.add((b, c)); he.add((c, a))
    succ = {}
    for p, q in he:
        if (q, p) not in he:
            if p in succ:
                succ[p] = None  # 한 정점에서 경계가 갈라지면 제외
            else:
                succ[p] = q
    used = set()
    new_pts, new_faces = [], []
    n0 = len(v2)
    for start in list(succ.keys()):
        if succ.get(start) is None or start in used:
            continue
        loop = [start]
        cur = succ[start]
        ok = True
        while cur != start:
            if cur in used or cur not in succ or succ[cur] is None or len(loop) > max_n:
                ok = False
                break
            loop.append(cur)
            cur = succ[cur]
        if not ok or len(loop) < 3:
            continue
        used.update(loop)
        ys = v2[loop, 1]
        if not (ys.max() >= cut_y and ys.min() >= hip_y - 0.30 and ys.max() <= hip_y + 0.12):
            continue
        ci = n0 + len(new_pts)
        new_pts.append(v2[loop].mean(0))
        L = len(loop)
        for k in range(L):
            p, q = loop[k], loop[(k + 1) % L]
            new_faces.append((q, p, ci))
    if not new_faces:
        return v2, f2, 0
    v3 = np.vstack([v2, np.array(new_pts)])
    f3 = np.vstack([f2, np.array(new_faces, dtype=np.int64)])
    return v3, f3, len(new_pts)


def relax_long_edges(pa, pb, faces, limit=2.5, iters=20):
    """팔을 내린 뒤 기준 자세 대비 변이 limit배를 넘는 정점만 이웃 평균 쪽으로 옮겨 긴 삼각형을 줄인다.

    pa는 기준 자세, pb는 팔을 내린 자세다. 조정은 pb(휴지 자세 정점)에만 적용하고 가중치는 그대로 둔다.
    """
    faces = np.asarray(faces, dtype=np.int64)
    out = np.asarray(pb, dtype=np.float64).copy()
    n = len(out)
    rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
    cols = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1.0)
    for _ in range(iters):
        bad = np.zeros(len(faces), dtype=bool)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            la = np.linalg.norm(pa[faces[:, i]] - pa[faces[:, j]], axis=1)
            lb = np.linalg.norm(out[faces[:, i]] - out[faces[:, j]], axis=1)
            bad |= lb > limit * np.maximum(la, 1e-9)
        if not bad.any():
            break
        vi = np.unique(faces[bad].ravel())
        nb = (A @ out) / deg[:, None]
        out[vi] = 0.5 * out[vi] + 0.5 * nb[vi]
    return out


def boundary_loops(f):
    """면 방향을 따라 열린 경계 루프를 찾는다. 각 루프는 경계 반변의 방향 순서 정점 목록이다."""
    f2 = np.asarray(f, dtype=np.int64)
    he = set()
    for a, b, c in f2:
        he.add((a, b)); he.add((b, c)); he.add((c, a))
    succ = {}
    for p, q in he:
        if (q, p) not in he:
            succ[p] = None if p in succ else q
    loops, used = [], set()
    for start in list(succ.keys()):
        if succ.get(start) is None or start in used:
            continue
        loop, cur, ok = [start], succ[start], True
        while cur != start:
            if cur in used or cur not in succ or succ[cur] is None:
                ok = False
                break
            loop.append(cur)
            cur = succ[cur]
        used.update(loop)
        if ok and len(loop) >= 3:
            loops.append(loop)
    return loops


def fill_crotch_apex(v, f, cut_y, depth=0.06, max_chain=60):
    """열린 경계 루프에서 cut_y - depth 위로 올라온 구간만 중심점 부채꼴로 메운다.

    사타구니 꼭짓점 부근의 열린 틈을 막고, 그 아래 다리 사이 틈은 그대로 둔다. 정점을 추가하므로 (v, f, 추가 수)를 돌려준다.
    """
    v2 = np.asarray(v, dtype=np.float64)
    f2 = np.asarray(f, dtype=np.int64)
    n0 = len(v2)
    new_pts, new_faces = [], []
    for loop in boundary_loops(f2):
        L = len(loop)
        mask = np.array([v2[p, 1] >= cut_y - depth for p in loop])
        if not mask.any() or mask.all():
            continue
        k0 = int(np.argmin(mask))  # 첫 False 위치에서 시작하면 구간이 감기지 않는다
        loop_r = loop[k0:] + loop[:k0]
        mask_r = np.roll(mask, -k0)
        i = 0
        while i < L:
            if not mask_r[i]:
                i += 1
                continue
            j = i
            while j + 1 < L and mask_r[j + 1]:
                j += 1
            chain = loop_r[i:j + 1]
            i = j + 1
            if len(chain) < 3 or len(chain) > max_chain:
                continue
            ci = n0 + len(new_pts)
            new_pts.append(v2[chain].mean(0))
            for a, b in zip(chain[:-1], chain[1:]):
                new_faces.append((b, a, ci))
            new_faces.append((chain[0], chain[-1], ci))
    if not new_faces:
        return v2, f2, 0
    v3 = np.vstack([v2, np.array(new_pts)])
    f3 = np.vstack([f2, np.array(new_faces, dtype=np.int64)])
    return v3, f3, len(new_pts)


def fill_small_holes(v, f, max_n=6):
    """정점 max_n개 이하의 작은 열린 구멍을 중심점 부채꼴로 막는다 (다리 옆 흰 선 같은 얇은 틈)."""
    v2 = np.asarray(v, dtype=np.float64)
    f2 = np.asarray(f, dtype=np.int64)
    n0 = len(v2)
    new_pts, new_faces = [], []
    for loop in boundary_loops(f2):
        if len(loop) > max_n:
            continue
        ci = n0 + len(new_pts)
        new_pts.append(v2[loop].mean(0))
        L = len(loop)
        for k in range(L):
            p, q = loop[k], loop[(k + 1) % L]
            new_faces.append((q, p, ci))
    if not new_faces:
        return v2, f2, 0
    v3 = np.vstack([v2, np.array(new_pts)])
    f3 = np.vstack([f2, np.array(new_faces, dtype=np.int64)])
    return v3, f3, len(new_pts)


def drop_tiny_faces(v, f, eps=1e-10):
    """면적이 eps보다 작은(사실상 찌그러진) 삼각형을 뺀다. 반환: (면, 제거 수)."""
    f = np.asarray(f, dtype=np.int64)
    v = np.asarray(v, dtype=np.float64)
    a = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) * 0.5
    keep = a > eps
    return f[keep], int((~keep).sum())


def fill_open_boundaries(v, f, max_n=400, min_face_area=1e-8, skip_paired=True):
    """남은 열린 경계(다리 분리 절단면 같은 슬릿)를 평면 삼각분할로 막는다. 반환: (v, f, info).

    경계 루프의 정점만 써서 면을 만들므로 새 정점은 원칙적으로 생기지 않는다.
    평면 투영이 단순 다각형이 아니면 중심점 부채꼴로 대신 막는다.
    새 삼각형의 방향은 기존 경계 반변과 반대가 되도록 맞춘다.
    """
    from shapely.geometry import Polygon
    from shapely.ops import triangulate

    v2 = np.asarray(v, dtype=np.float64)
    f2 = np.asarray(f, dtype=np.int64)
    he = set()
    for a, b, c in f2:
        he.add((int(a), int(b))); he.add((int(b), int(c))); he.add((int(c), int(a)))
    loops = boundary_loops(f2)
    paired = set()
    if skip_paired and loops:
        # 다리 분리로 생긴 좌우 대칭 절단 루프는 같은 위치 집합이 두 개(왼/오른쪽) 존재한다.
        # 이 절단면은 실제 구멍이 아니라 맞붙은 다리 경계이므로 삼각분할로 막지 않는다.
        sigs = {}
        for li, lp in enumerate(loops):
            sig = tuple(sorted((round(float(v2[p, 0]), 5), round(float(v2[p, 1]), 5), round(float(v2[p, 2]), 5)) for p in lp))
            sigs.setdefault(sig, []).append(li)
        for ids in sigs.values():
            if len(ids) > 1:
                paired.update(ids)
    new_faces = []
    new_pts = []
    info = {"loops": len(loops), "filled_loops": 0, "filled_tris": 0, "fan_loops": 0,
            "skipped_seam_loops": len(paired)}
    for li, loop in enumerate(loops):
        L = len(loop)
        if li in paired:
            continue
        if L < 3 or L > max_n:
            continue
        pts = v2[loop]
        cen = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - cen, full_matrices=False)
        e1 = vt[0]; e2 = vt[1]
        p2 = np.stack([(pts - cen) @ e1, (pts - cen) @ e2], axis=1)
        tris = []
        try:
            poly = Polygon(p2)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_valid and poly.area > 1e-7 and poly.geom_type == "Polygon":
                key = {}
                for i, p in enumerate(p2):
                    key[(round(float(p[0]), 7), round(float(p[1]), 7))] = loop[i]
                for t in triangulate(poly):
                    if poly.contains(t.representative_point()):
                        cs = list(t.exterior.coords)[:3]
                        idx = []
                        ok = True
                        for c in cs:
                            k = (round(float(c[0]), 7), round(float(c[1]), 7))
                            if k not in key:
                                ok = False; break
                            idx.append(key[k])
                        if ok and len(set(idx)) == 3:
                            a_, b_, c_ = idx
                            area = 0.5 * np.linalg.norm(np.cross(v2[b_] - v2[a_], v2[c_] - v2[a_]))
                            if area > min_face_area:
                                tris.append([a_, b_, c_])
        except Exception:
            tris = []
        if tris:
            bdir = set((loop[i], loop[(i + 1) % L]) for i in range(L))
            edge_tris = {}
            for ti, (a_, b_, c_) in enumerate(tris):
                for u_, w_ in ((a_, b_), (b_, c_), (c_, a_)):
                    edge_tris.setdefault((min(u_, w_), max(u_, w_)), []).append(ti)

            def has_dir(t, u_, w_):
                a_, b_, c_ = t
                return (a_, b_) == (u_, w_) or (b_, c_) == (u_, w_) or (c_, a_) == (u_, w_)

            def flip(t):
                return [t[0], t[2], t[1]]

            start = None
            for ti, t in enumerate(tris):
                for u_, w_ in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                    if (u_, w_) in bdir:
                        start = ti; break
                    if (w_, u_) in bdir:
                        tris[ti] = flip(t); start = ti; break
                if start is not None:
                    break
            oriented = [None] * len(tris)
            if start is not None:
                stack = [start]
                while stack:
                    ti = stack.pop()
                    if oriented[ti] is not None:
                        continue
                    t = tris[ti]
                    oriented[ti] = t
                    for u_, w_ in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                        for tj in edge_tris.get((min(u_, w_), max(u_, w_)), []):
                            if tj == ti or oriented[tj] is not None:
                                continue
                            t2 = tris[tj]
                            if not has_dir(t2, w_, u_):
                                t2 = flip(t2)
                            tris[tj] = t2
                            stack.append(tj)
            for t in oriented:
                if t is not None:
                    new_faces.append(t)
            info["filled_loops"] += 1
        else:
            ci = len(v2) + len(new_pts)
            new_pts.append(cen)
            for i in range(L):
                p, q = loop[i], loop[(i + 1) % L]
                new_faces.append([q, p, ci])
            info["fan_loops"] += 1
            info["filled_loops"] += 1
    if not new_faces:
        return v2, f2, info
    fixed = 0
    for t in new_faces:
        for u_, w_ in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            if (u_, w_) in he:
                t[0], t[1], t[2] = t[0], t[2], t[1]
                fixed += 1
                break
    f3 = np.vstack([f2, np.array(new_faces, dtype=np.int64)])
    v3 = np.vstack([v2, np.array(new_pts, dtype=np.float64)]) if new_pts else v2
    info["filled_tris"] = int(len(new_faces))
    info["new_verts"] = int(len(new_pts))
    info["feedback_flips"] = fixed
    return v3, f3, info
