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


def smooth_head(v, f, neck_y, blend=0.06, iters=8):
    """목 위 머리 정점을 매끈한 타원체 표면으로 옮긴다.

    TripoSR 머리는 면이 적고 입·턱·귀 부근에 뾰족한 돌출과 찢어진 조각이 있어, 옆과 3/4 보기에서 얼굴이 일그러진다.
    정수리~목 사이 높이를 세로 반지름으로 하는 타원체를 머리 띠의 폭·깊이 분위기로 잡고, 정점을 중심에서의 방향대로 표면에 옮긴다.
    목과 맞닿는 띠(neck_y ~ neck_y+blend)는 원래 위치와 선형으로 섞어 이음새가 끊기지 않게 한다.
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
    out = (1.0 - w) * v2 + w * e
    # 턱·입 부근의 뾰족한 웨지를 없애려고 머리 정점을 이웃 평균으로 몇 번 펴고 다시 타원체 표면에 올린다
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
        dd = (out - c) / r
        ss = 1.0 / np.maximum(np.linalg.norm(dd, axis=1), 1e-6)
        out[head] = (c + (out - c) * ss[:, None])[head]
    return out, {"center": [round(cx, 4), round(cy, 4), round(cz, 4)],
                 "radii": [round(rx, 4), round(ry, 4), round(rz, 4)], "top": round(top, 4)}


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
