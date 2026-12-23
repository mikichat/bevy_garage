# NPC 차의 사이드미러(둥근 앞·평평한 뒤 거울면 하우징, 차체에 닿는 팔)와 입체 문 손잡이를 만든다
"""car_regions.json의 mirror(정면·옆·후면)와 handle(옆) 다각형으로 사이드미러와 문 손잡이를 만든다.

- 미러 하우징: 뒤(-Z)는 평평하고 앞(+Z)은 둥근 껍데기. 평평한 뒤면에 car_glass 거울면을 얹는다.
  하우징 재질은 car_paint, 버스·트럭은 사진처럼 검은 car_trim이다. 팔은 car_trim이다.
- 팔: 차체 표면 점(car_parts.closest_on_mesh)에서 하우징 안쪽 옆면까지 가로로 잇는다. 팔의 두 끝은
  각각 차체 안과 하우징 안으로 ARM_DEPTH(2.5 cm)씩 들어간다. 팔은 하우징 안쪽 면에서 나와 거울면을 가리지 않는다.
  버스는 앞 유리 위쪽 모서리에서 내려오는 긴 팔이다.
- 문 손잡이: handle 다각형의 길이·기울기를 따르는 납작한 고리(타원 단면)다. 가운데는 차체에서 2.25 cm 뜨고
  양 끝은 차체 안으로 말려 들어간다. 사진이 밝은 차종은 car_paint, 어두운 차종은 car_trim이다.
  차 창 아래에 있지 않은 handle 다각형(트럭 앞 검은 사각형)은 문 손잡이가 아니므로 버린다.
- 위치·크기는 다각형에서 읽는다. 앞 사진 다각형의 x가 차체 벽보다 안쪽이면(모델 옆벽이 사진의 창 기둥보다 넓다)
  차체 벽 바깥으로 HOUSING_GAP만큼 밀어 하우징이 차체에 파묻히지 않게 한다.
  승용차는 높이 14~18 cm, 앞뒤 길이 20~25 cm로 맞추고, 승합차는 앞뒤 길이를 높이의 0.8배 이하로 줄인다.
- 반환: (prim 목록, 정보 dict). 정보에는 검사용 팔 끝 점과 부품별 삼각형 수, 대칭·접촉 거리 보고가 들어 있다.
"""
import json
import math

import numpy as np

from glb_writer import make_primitive
import car_decals
from car_parts import closest_on_mesh

STATION_T = (0.0, 0.28, 0.50, 0.68, 0.83, 0.93)   # 하우징 z 단면 위치 (0 뒤 ~ 1 앞)
STATION_S = (1.0, 1.0, 0.95, 0.85, 0.68, 0.46)    # 단면 배율 (뒤 절반은 그대로, 앞은 둥글게 줄인다)
SEG = 16                                          # 단면 점 수 (4의 배수: 축 위에 점이 온다)
SUPER_P = 3.2                                     # 하우징 단면 초타원 지수
GLASS_P = 2.4                                     # 거울면 단면 초타원 지수
HOUSING_GAP = 0.025        # 하우징 안쪽 면과 차체 옆벽 사이 (m)
ARM_DEPTH = 0.025          # 팔 양 끝을 차체 안과 하우징 안에 박는 깊이 (m, 2 cm 이상)
ARM_HALF_VERT = 0.020      # 팔 단면 반높이 (m)
ARM_HALF_DEPTH = 0.032     # 팔 단면 반깊이 (z, m)
ARM_HALF_LAT = 0.016       # 팔 단면 반두께 (x, m)
BUS_ARM_HALF = 0.014       # 버스 긴 팔 단면 반폭 (m)
HANDLE_HALF_X = 0.0105     # 문 손잡이 단면 반두께 (x, m): 두께 2.1 cm
HANDLE_HALF_S = 0.0085     # 문 손잡이 단면 반폭 (옆, m)
HANDLE_MID_GAP = 0.0225    # 손잡이 가운데와 차체 사이 뜬 거리 (m, 2~2.5 cm)
HANDLE_END_IN = 0.012      # 손잡이 양 끝 중심을 차체 안으로 묻는 깊이 (m)
HANDLE_RING = 8            # 손잡이 길이 방향 점 수 (구간 7개)
HANDLE_SEC = 6             # 손잡이 단면 점 수 (삼각형: 구간 x 단면 x 2)
HANDLE_STYLE = {"sedan": "paint", "hatchback": "paint", "suv": "paint", "van": "trim", "truck": "trim"}
HOUSING_TRIM_KINDS = ("bus", "truck")
PASSENGER_KINDS = ("sedan", "hatchback", "suv")
PASSENGER_HY = (0.14, 0.18)  # 승용차 하우징 높이 범위 (m)
PASSENGER_D = (0.20, 0.25)   # 승용차 하우징 앞뒤 길이 범위 (m)
VAN_D_RATIO = 0.8            # 승합차 하우징 앞뒤 길이 / 높이 상한
DOOR_WINDOWS = ("front_window", "rear_window", "quarter_window")  # 문 손잡이는 이 창 아래에 있다
WINDOW_MARGIN_PX = 5         # 창 가로 범위 밖으로 허용하는 여유 (사진 픽셀)


class _Mesher:
    """재질 키(paint/trim/glass)별로 정점·법선·인덱스를 모아 마지막에 primitive로 만든다."""

    def __init__(self):
        self.parts = {}
        self.groups = {}

    def _get(self, key):
        return self.parts.setdefault(key, {"v": [], "n": [], "i": [], "count": 0})

    def _count(self, group, n):
        self.groups[group] = self.groups.get(group, 0) + int(n)

    def add_flat(self, key, tris, group):
        tris = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)
        if len(tris) == 0:
            return
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        d = self._get(key)
        base = d["count"]
        d["v"].append(tris.reshape(-1, 3))
        d["n"].append(np.repeat(n, 3, axis=0))
        d["i"].append(np.arange(base, base + len(tris) * 3))
        d["count"] = base + len(tris) * 3
        self._count(group, len(tris))

    def add_indexed(self, key, V, N, tris, group):
        V = np.asarray(V, dtype=np.float64)
        N = np.asarray(N, dtype=np.float64)
        tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
        d = self._get(key)
        base = d["count"]
        d["v"].append(V)
        d["n"].append(N)
        d["i"].append(tris.reshape(-1) + base)
        d["count"] = base + len(V)
        self._count(group, len(tris))

    def prims(self, glb, mat_of, uv_of):
        out = []
        for key, d in self.parts.items():
            P = np.concatenate(d["v"])
            N = np.concatenate(d["n"])
            I = np.concatenate(d["i"])
            uv = np.tile(np.asarray(uv_of[key], dtype=np.float64), (len(P), 1))
            out.append(make_primitive(glb, P, N, uv, I, mat_of[key]))
        return out


def _row_to_y(row, rows, ys):
    """사진 행 -> 모델 y (m). rows와 ys는 같은 순서의 표다."""
    r = np.asarray(rows, float)
    yv = np.asarray(ys, float)
    o = np.argsort(r)
    return np.interp(row, r[o], yv[o])


def _section(cx, cy, z, hx, hy, scale, n=SEG, p=SUPER_P):
    """x-y 초타원 단면 점 n개 (z 평면)."""
    th = 2.0 * math.pi * np.arange(n) / n
    ct, st = np.cos(th), np.sin(th)
    x = hx * scale * np.sign(ct) * np.abs(ct) ** (2.0 / p)
    y = hy * scale * np.sign(st) * np.abs(st) ** (2.0 / p)
    return np.column_stack([cx + x, cy + y, np.full(n, z)])


def _orient(V, tris, ref_point=None, normal=None):
    """삼각형을 ref_point 기준 바깥 또는 normal 방향으로 감는다."""
    tris = np.asarray(tris, dtype=np.int64).copy()
    p0, p1, p2 = V[tris[:, 0]], V[tris[:, 1]], V[tris[:, 2]]
    n = np.cross(p1 - p0, p2 - p0)
    if normal is not None:
        bad = (n @ np.asarray(normal, float)) < 0
    else:
        cen = (p0 + p1 + p2) / 3.0
        bad = np.einsum("ij,ij->i", n, cen - np.asarray(ref_point, float)) < 0
    tris[bad] = tris[bad][:, [0, 2, 1]]
    return tris


def _box_tris(center, axes, half):
    """임의 축 직육면체 12 삼각형. 각 면은 바깥을 본다."""
    center = np.asarray(center, dtype=np.float64)
    tris = []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        for s in (1.0, -1.0):
            fc = center + s * half[i] * axes[i]
            n = s * axes[i]
            corners = [fc + sj * half[j] * axes[j] + sk * half[k] * axes[k]
                       for sj, sk in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            for idx in ((0, 1, 2), (0, 2, 3)):
                t = np.asarray([corners[q] for q in idx], dtype=np.float64)
                nn = np.cross(t[1] - t[0], t[2] - t[0])
                if float(np.dot(nn, n)) < 0:
                    t = t[[0, 2, 1]]
                tris.append(t)
    return np.asarray(tris)


def _beam_tris(p0, p1, half_vert=ARM_HALF_VERT, half_depth=ARM_HALF_DEPTH, half_lat=ARM_HALF_LAT):
    """p0 -> p1 막대 상자. 단면 반치수는 축 방향(x/y/z)에 따라 고른다."""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    d = p1 - p0
    ln = float(np.linalg.norm(d))
    if ln < 1e-9:
        return np.zeros((0, 3, 3))
    u = d / ln
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.8 else np.array([1.0, 0.0, 0.0])
    a = np.cross(ref, u)
    a = a / np.linalg.norm(a)
    b = np.cross(u, a)
    b = b / np.linalg.norm(b)

    def half_of(ax):
        k = int(np.argmax(np.abs(ax)))
        return (half_lat, half_vert, half_depth)[k]

    return _box_tris(0.5 * (p0 + p1), [u, a, b], [0.5 * ln, half_of(a), half_of(b)])


def _snap(body_tris, Q):
    """점 Q에서 가장 가까운 차체 표면 점, 바깥 법선, 거리."""
    Q = np.asarray(Q, dtype=np.float64).reshape(1, 3)
    d, pt, tid = closest_on_mesh(Q, body_tris)
    tri = np.asarray(body_tris, dtype=np.float64)[int(tid[0])]
    n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    ln = float(np.linalg.norm(n))
    n = n / ln if ln > 1e-12 else np.array([1.0, 0.0, 0.0])
    if float(np.dot(n, Q[0] - pt[0])) < 0:
        n = -n
    return pt[0].copy(), n, float(d[0])


def _inner_face_x(xc, hx, s, yc, hy, y):
    """하우징 단면(초타원, 배율 s)의 차체 쪽 면 |x|. y 높이에 면이 없으면 None."""
    v = (y - yc) / (s * hy)
    if abs(v) >= 1.0:
        return None
    return xc - s * hx * (1.0 - abs(v) ** SUPER_P) ** (1.0 / SUPER_P)


def _ray_hit(P, D, tris, index=False):
    """점 P에서 방향 D로 쏜 광선이 처음 맞는 차체 삼각형까지의 거리 (m). 맞는 것이 없으면 None.
    index=True면 (거리, 삼각형 번호)를 돌려준다. tris는 (T,3,3)."""
    P = np.asarray(P, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)
    D = D / np.linalg.norm(D)
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    e1, e2 = v1 - v0, v2 - v0
    h = np.cross(D[None, :], e2)
    a = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(a) > 1e-12
    f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
    s = P[None, :] - v0
    u = f * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = f * (q @ D)
    t = f * np.einsum("ij,ij->i", e2, q)
    hit = ok & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > 1e-6)
    if not hit.any():
        return (None, None) if index else None
    k = int(np.where(hit, t, np.inf).argmin())
    return (float(t[k]), k) if index else float(t[k])


def _orient_vn(V, N, tris):
    """삼각형 감는 방향을 정점 법선 평균과 같은 쪽으로 맞춘다."""
    tris = np.asarray(tris, dtype=np.int64).copy()
    fn = np.cross(V[tris[:, 1]] - V[tris[:, 0]], V[tris[:, 2]] - V[tris[:, 0]])
    avg = N[tris].sum(axis=1)
    bad = np.einsum("ij,ij->i", fn, avg) < 0
    tris[bad] = tris[bad][:, [0, 2, 1]]
    return tris


def _tube(C, ax, asd, M=HANDLE_SEC):
    """중심선 C (n,3)을 따라 타원 단면(반지름 ax 는 x 방향, asd 는 옆 방향)을 쓸어 만든 고리. 끝 뚜껑 없음."""
    C = np.asarray(C, dtype=np.float64)
    n = len(C)
    T = np.gradient(C, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    X = np.array([1.0, 0.0, 0.0])
    N1 = X[None, :] - (T @ X)[:, None] * T
    N1 /= np.linalg.norm(N1, axis=1, keepdims=True)
    N2 = np.cross(T, N1)
    N2 /= np.linalg.norm(N2, axis=1, keepdims=True)
    th = 2.0 * math.pi * np.arange(M) / M
    ct, st = np.cos(th), np.sin(th)
    V = (C[:, None, :] + ax * ct[None, :, None] * N1[:, None, :] + asd * st[None, :, None] * N2[:, None, :])
    Nr = (ct[None, :, None] * N1[:, None, :] / ax + st[None, :, None] * N2[:, None, :] / asd)
    V = V.reshape(-1, 3)
    Nr = Nr.reshape(-1, 3)
    Nr /= np.linalg.norm(Nr, axis=1, keepdims=True)
    tris = []
    for i in range(n - 1):
        for j in range(M):
            a = i * M + j
            b = i * M + (j + 1) % M
            c = (i + 1) * M + (j + 1) % M
            d = (i + 1) * M + j
            tris.append([a, b, c])
            tris.append([a, c, d])
    return V, Nr, _orient_vn(V, Nr, tris)


def _skin_hit(y, z, W, body_tris):
    """(y, z)에서 바깥(+X)에서 안쪽으로 쏜 광선이 처음 맞는 차체 겉면 점과 바깥 법선 (왼쪽 기준). 빗나가면 None.
    가장 가까운 점(_snap)은 옆 부품을 집을 수 있어서, 같은 높이의 겉면을 광선으로 찾는다."""
    X0 = W / 2.0 + 0.5
    bt = np.asarray(body_tris, dtype=np.float64)
    t, k = _ray_hit([X0, y, z], [-1.0, 0.0, 0.0], bt, index=True)
    if t is None:
        return None
    tri = bt[k]
    n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    if n[0] < 0.0:
        n = -n
    return np.array([X0 - t, y, z]), n


def _skin_x(y, z, W, body_tris):
    """(y, z)의 차체 겉면 |x|. 광선이 빗나가면 가장 가까운 차체 점을 쓴다."""
    hit = _skin_hit(y, z, W, body_tris)
    if hit is not None:
        return abs(float(hit[0][0]))
    return abs(_snap(body_tris, [W / 2.0 + 0.5, y, z])[0][0])


def _near_window(poly_px, win_spans):
    """사진 가로 중심이 어떤 옆 창의 가로 범위(여유 포함) 안에 있는지. 창 아래 손잡이만 문 손잡이로 본다."""
    cx = float(poly_px[:, 0].mean())
    return any(lo - WINDOW_MARGIN_PX <= cx <= hi + WINDOW_MARGIN_PX for lo, hi in win_spans)


def _add_housing(mesher, mat_key, sx, xc, yc, z_lo, z_hi, hx, hy, glass_s):
    """돌아온 배열 [껍데기 V, 뒤판 V, 거울면 V]."""
    cx = sx * xc
    cz = 0.5 * (z_lo + z_hi)
    D = z_hi - z_lo
    rings = np.asarray([_section(cx, yc, z_lo + t * D, hx, hy, s) for t, s in zip(STATION_T, STATION_S)])
    K = len(STATION_T)
    apex = np.array([[cx, yc, z_hi]])
    V = np.vstack([rings.reshape(-1, 3), apex])
    tris = []
    for i in range(K - 1):
        for j in range(SEG):
            a = i * SEG + j
            b = i * SEG + (j + 1) % SEG
            c = (i + 1) * SEG + (j + 1) % SEG
            d = (i + 1) * SEG + j
            tris.append([a, b, c])
            tris.append([a, c, d])
    ai = K * SEG
    base = (K - 1) * SEG
    for j in range(SEG):
        tris.append([base + j, base + (j + 1) % SEG, ai])
    tris = _orient(V, tris, ref_point=[cx, yc, cz])
    p0, p1, p2 = V[tris[:, 0]], V[tris[:, 1]], V[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, tris[:, k], fn)
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    mesher.add_indexed(mat_key, V, N, tris, "mirror")
    # 뒤판 (평평한 -Z 면, 거울 둘레 테두리로 보인다)
    ring_rear = _section(cx, yc, z_lo, hx, hy, 1.0)
    Vr = np.vstack([ring_rear, [[cx, yc, z_lo]]])
    tr = np.asarray([[SEG, j, (j + 1) % SEG] for j in range(SEG)], dtype=np.int64)
    tr = _orient(Vr, tr, normal=[0.0, 0.0, -1.0])
    Nr = np.tile(np.array([0.0, 0.0, -1.0]), (len(Vr), 1))
    mesher.add_indexed(mat_key, Vr, Nr, tr, "mirror")
    # 거울면 (뒤판보다 2.5 mm 뒤로 띄워 겹침을 막는다)
    zg = z_lo - 0.0025
    ring_g = _section(cx, yc, zg, hx * glass_s[0], hy * glass_s[1], 1.0, n=SEG, p=GLASS_P)
    Vg = np.vstack([ring_g, [[cx, yc, zg]]])
    tg = np.asarray([[SEG, j, (j + 1) % SEG] for j in range(SEG)], dtype=np.int64)
    tg = _orient(Vg, tg, normal=[0.0, 0.0, -1.0])
    Ng = np.tile(np.array([0.0, 0.0, -1.0]), (len(Vg), 1))
    mesher.add_indexed("glass", Vg, Ng, tg, "mirror")
    return [V, Vr, Vg]


def _glass_uv(regs_side, flipped, side_w, ctx):
    """옆 유리 다각형 중심의 사진 픽셀을 덮개 아틀라스 UV로 바꾼다 (거울면 car_glass 색)."""
    cand = None
    for pref in ("front_window", "rear_window", "quarter_window"):
        for name, pts in regs_side:
            if name == pref:
                cand = pts
                break
        if cand is not None:
            break
    if cand is None:
        for name, pts in regs_side:
            if "window" in name:
                cand = pts
                break
    if cand is None:
        return (0.5, 0.5)
    c = 0.5 * float(cand[:, 0].min() + cand[:, 0].max())
    r = 0.5 * float(cand[:, 1].min() + cand[:, 1].max())
    if flipped:
        c = side_w - 1.0 - c
    layout, (AW, AH) = ctx["decal_layout"], ctx["decal_size"]
    u, v = car_decals.decal_uv(layout, AW, AH, "side", c, r)
    return (float(u), float(v))


def _symmetry(verts_by_side):
    """좌우 부품 정점 집합의 최대 대칭 오차 (m). 오른쪽(-x)을 +x로 뒤집어 가장 가까운 정점까지 잰다."""
    a = verts_by_side.get(1.0, [])
    b = verts_by_side.get(-1.0, [])
    if not a or not b or len(a) != len(b):
        return None
    pa = np.concatenate([np.asarray(v, float).reshape(-1, 3) for v in a])
    pb = np.concatenate([np.asarray(v, float).reshape(-1, 3) for v in b])
    if len(pa) != len(pb) or len(pa) == 0:
        return None
    mb = pb * np.array([-1.0, 1.0, 1.0])
    dist = np.sqrt(((pa[:, None, :] - mb[None, :, :]) ** 2).sum(axis=-1))
    return float(max(dist.min(axis=1).max(), dist.min(axis=0).max()))


def mirror_handle_prims(glb, kind, cfg, regions_path, ctx, mats, body_tris, white_uv, dark_uv):
    """사이드미러 2개와 문 손잡이를 만들어 (prim 목록, 정보 dict)로 돌려준다.
    ctx: amap, ground, hpx, H, L, W, side_w, fcols, frows, fys, rcols, rrows, rys, decal_layout, decal_size
    mats: paint(car_paint), trim(부품용 car_trim), glass(car_glass) 재질 색인. body_tris는 차체 삼각형 (T,3,3).
    """
    with open(regions_path, encoding="utf-8") as fh:
        data = json.load(fh)
    spec = data.get(kind, {})
    regs = {v: [(r.get("name", ""), np.asarray(r["points"], float)) for r in spec.get(v, {}).get("regions", [])]
            for v in ("front", "side", "rear")}
    side_w = int(ctx["side_w"])
    W, L, H = float(ctx["W"]), float(ctx["L"]), float(ctx["H"])
    flipped = cfg["side_front"] == "right"
    amap = ctx["amap"]
    ground, hpx = float(ctx["ground"]), float(ctx["hpx"])
    f0, f1 = ctx["fcols"]
    frows, fys = ctx["frows"], ctx["fys"]
    r0, r1 = ctx["rcols"]
    rrows, rys = ctx["rrows"], ctx["rys"]

    def side_to_model(p):
        p = np.asarray(p, dtype=np.float64)
        c = side_w - 1.0 - p[:, 0] if flipped else p[:, 0]
        return np.column_stack([amap.z_of_col(c), (ground - p[:, 1]) / hpx * H])

    def front_to_model(p):
        p = np.asarray(p, dtype=np.float64)
        return np.column_stack([(p[:, 0] - f0) / (f1 - f0) * W - W / 2.0, _row_to_y(p[:, 1], frows, fys)])

    def rear_to_model(p):
        p = np.asarray(p, dtype=np.float64)
        return np.column_stack([W / 2.0 - (p[:, 0] - r0) / (r1 - r0) * W, _row_to_y(p[:, 1], rrows, rys)])

    side_mirror_raw = [p for name, p in regs["side"] if name == "mirror"]
    front_mirror_raw = [p for name, p in regs["front"] if name == "mirror"]
    rear_mirror_raw = [p for name, p in regs["rear"] if name == "mirror"]
    if not side_mirror_raw or not front_mirror_raw:
        return [], {"mirror_pts": [], "handle_pts": [], "mirror_z_m": 0.0,
                    "report": {"mirror_error": "mirror 다각형이 없다"}}

    glass_uv = _glass_uv(regs["side"], flipped, side_w, ctx)
    win = None
    for name, p in regs["side"]:
        if name == "front_window":
            win = side_to_model(p)
            break
    z_win_hi = float(win[:, 0].max()) if win is not None else None
    ws_top = None
    for name, p in regs["front"]:
        if name == "windshield":
            ws_top = float(front_to_model(p)[:, 1].max())
            break

    sm = side_to_model(side_mirror_raw[0])
    z_lo, z_hi = float(sm[:, 0].min()), float(sm[:, 0].max())
    y_lo, y_hi = float(sm[:, 1].min()), float(sm[:, 1].max())
    zc, D = 0.5 * (z_lo + z_hi), z_hi - z_lo
    yc, Hy = 0.5 * (y_lo + y_hi), max(y_hi - y_lo, 0.03)
    # 실제 크기 맞춤: 승용차는 높이 14~18 cm, 앞뒤 20~25 cm. 승합차는 앞뒤 길이를 높이의 0.8배 이하로 한다.
    if kind in PASSENGER_KINDS:
        Hy = float(np.clip(Hy, *PASSENGER_HY))
        D = float(np.clip(D, *PASSENGER_D))
    elif kind == "van":
        D = min(D, VAN_D_RATIO * Hy)
    z_lo, z_hi = zc - 0.5 * D, zc + 0.5 * D
    y_lo, y_hi = yc - 0.5 * Hy, yc + 0.5 * Hy
    fpolys = []
    for p in front_mirror_raw:
        fm = front_to_model(p)
        if fm[:, 0].mean() < 0:
            fm = fm * np.array([-1.0, 1.0])
        fpolys.append(fm)
    fm = max(fpolys, key=lambda a: float(a[:, 0].mean()))
    fx_lo, fx_hi = float(fm[:, 0].min()), float(fm[:, 0].max())
    Wx = max(fx_hi - fx_lo, 0.04)
    glass_ratio = [0.86, 0.82]
    if rear_mirror_raw:
        rpolys = []
        for p in rear_mirror_raw:
            rm = rear_to_model(p)
            if rm[:, 0].mean() < 0:
                rm = rm * np.array([-1.0, 1.0])
            rpolys.append(rm)
        rm = max(rpolys, key=lambda a: float(a[:, 0].mean()))
        gx = float(rm[:, 0].max() - rm[:, 0].min())
        gy = float(rm[:, 1].max() - rm[:, 1].min())
        glass_ratio = [float(np.clip(gx / Wx, 0.72, 0.88)), float(np.clip(gy / Hy, 0.72, 0.88))]

    hmat = "trim" if kind in HOUSING_TRIM_KINDS else "paint"
    mesher = _Mesher()
    mirror_pts = []
    handle_pts = []
    mirror_verts = {1.0: [], -1.0: []}
    handle_verts = {1.0: [], -1.0: []}
    arm_gap_center = {}
    arm_gap_contact = {}
    root_pt = {}
    sunk_pt = {}
    sunk_n = {}
    housing_pt = {}
    target_yz = {}
    wall_x = {}
    housing_x = {}
    handle_lines = []   # 왼쪽 손잡이 중심선 (구간 점 수, 3)

    # 왼쪽(+X)에서만 차체 표면을 찾고 오른쪽(-X)은 그 거울상으로 만든다
    # (차체 삼각형 대각선 차이로 생기는 좌우 스냅 오차를 없애고 좌우 대칭을 정확히 맞춘다)
    bx = _skin_x(yc, zc, W, body_tris)
    if fx_lo >= bx + 0.005:
        x_in, x_out = fx_lo, fx_hi
        x_src = "polygon"
    else:
        x_in, x_out = bx + HOUSING_GAP, bx + HOUSING_GAP + Wx
        x_src = "shifted"
    xc, hx = 0.5 * (x_in + x_out), 0.5 * (x_out - x_in)
    if kind == "bus":
        y_att = (ws_top - 0.05) if ws_top is not None else 0.90 * H
        z_att = (z_win_hi + 0.05) if z_win_hi is not None else z_lo - 0.2
    else:
        # 팔은 하우징 가운데 높이·앞뒤 위치의 차체에서 나온다. 하우징이 그 자리에서 차체와 2.5 cm 떨어지도록 잡았다.
        # (창 아래 모서리 쪽은 차체가 굽어 있어서 팔이 하우징 안쪽 면과 어긋나거나 하우징 속에 묻힌다)
        y_att, z_att = yc, zc
    mirror_sign = np.array([-1.0, 1.0, 1.0])
    # 팔 뿌리: 왼쪽 차체 겉면을 재고 오른쪽은 거울상으로 만든다 (좌우 대칭 오차를 0으로 둔다).
    # 차체 겉면은 좌우가 조금 다를 수 있어서 (승용차·해치백은 오른쪽이 약 2 cm 바깥) 오른쪽 팔은 더 깊이 묻힌다 (보고서 참조).
    skin = _skin_hit(y_att, z_att, W, body_tris)
    if skin is None:
        P_, N_, _ = _snap(body_tris, [W / 2.0 + 0.5, y_att, z_att])
        skin = (P_, N_)
    skins = {1.0: skin, -1.0: (skin[0] * mirror_sign, skin[1] * mirror_sign)}

    for sx in (1.0, -1.0):
        wall_x[sx] = bx
        housing_x[sx] = x_src
        # 1) 하우징 (앞 둥글고 뒤 평평) + 뒤판 + 거울면
        hv = _add_housing(mesher, hmat, sx, xc, yc, z_lo, z_hi, hx, Hy / 2.0, glass_ratio)
        mirror_verts[sx].extend([v.reshape(-1, 3) for v in hv])
        # 2) 팔: 뿌리는 차체 표면에서 ARM_DEPTH만큼 차체 안으로, 끝은 하우징 안쪽 면에서 ARM_DEPTH만큼 하우징 안으로
        #    (오른쪽은 왼쪽 점의 거울상)
        R_pt, R_n = skins[sx]
        R0 = R_pt - R_n * ARM_DEPTH
        sunk_pt[sx] = R0
        sunk_n[sx] = R_n
        target_yz[sx] = [round(y_att, 4), round(z_att, 4)]
        arm_gap_center[sx] = float(closest_on_mesh(R0.reshape(1, 3), body_tris)[0][0])
        arm_gap_contact[sx] = float(closest_on_mesh(R_pt.reshape(1, 3), body_tris)[0][0])
        root_pt[sx] = R_pt
        if kind == "bus":
            y_top = yc + 0.5 * Hy
            s_mid = float(np.interp((zc - z_lo) / D, STATION_T, STATION_S))
            E = np.array([sx * xc, y_top + 0.11, zc - 0.02 * D])
            H_top = np.array([sx * xc, yc + s_mid * 0.5 * Hy - ARM_DEPTH, zc])   # 하우징 윗면에서 2.5 cm 안
            b1 = _beam_tris(R0, E, BUS_ARM_HALF, BUS_ARM_HALF, BUS_ARM_HALF)
            b2 = _beam_tris(E, H_top, BUS_ARM_HALF, BUS_ARM_HALF, BUS_ARM_HALF)
            joint = _box_tris(E, [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])],
                              [BUS_ARM_HALF * 1.15] * 3)
            arm_t = np.concatenate([b1, b2, joint])
            H_end = H_top
        else:
            s_h = float(np.interp((z_att - z_lo) / D, STATION_T, STATION_S))
            x_face = _inner_face_x(xc, hx, s_h, yc, 0.5 * Hy, y_att)     # 하우징 안쪽 면의 |x| (이 높이에서)
            H_end = np.array([sx * (x_face + ARM_DEPTH), y_att, z_att])  # 안쪽 면에서 2.5 cm 안
            arm_t = _beam_tris(R0, H_end)
        mesher.add_flat("trim", arm_t, "mirror")
        mirror_pts.extend([R_pt, R0])
        housing_pt[sx] = H_end
        mirror_verts[sx].append(arm_t.reshape(-1, 3))

    # 3) 문 손잡이: 창 아래의 handle 다각형만 쓴다 (트럭 앞 검은 사각형 등은 창 아래가 아니라서 뺀다).
    #    다각형의 양 끝 높이와 기울기를 따라 중심선을 잡고, 가운데는 차체에서 2.25 cm 뜨며 양 끝은 차체 안으로 말려 든다.
    #    차체 벽은 왼쪽(+X)에서만 재고 오른쪽은 거울상이다.
    win_spans = [(float(p[:, 0].min()), float(p[:, 0].max())) for name, p in regs["side"] if name in DOOR_WINDOWS]
    handle_raw = [p for name, p in regs["side"] if name == "handle" and _near_window(p, win_spans)]
    handle_dropped = sum(1 for name, p in regs["side"] if name == "handle") - len(handle_raw)
    hstyle = HANDLE_STYLE.get(kind)
    if hstyle is not None and handle_raw:
        hkey = "paint" if hstyle == "paint" else "trim"
        for p in handle_raw:
            hm = side_to_model(p)
            hz0, hz1 = float(hm[:, 0].min()), float(hm[:, 0].max())
            zspan = max(hz1 - hz0, 0.04)
            fit = np.polyfit(hm[:, 0], hm[:, 1], 1)
            zs = np.linspace(hz0, hz0 + zspan, HANDLE_RING)
            ys = np.polyval(fit, zs)
            ts = np.linspace(0.0, 1.0, HANDLE_RING)
            walls = np.array([_skin_x(yy, zz, W, body_tris) for yy, zz in zip(ys, zs)])
            off = -HANDLE_END_IN + (HANDLE_MID_GAP + HANDLE_HALF_X + HANDLE_END_IN) * np.sin(np.pi * ts) ** 0.5
            C_left = np.column_stack([walls + off, ys, zs])
            for sx in (1.0, -1.0):
                V, Nr, tris = _tube(C_left * np.array([sx, 1.0, 1.0]), HANDLE_HALF_X, HANDLE_HALF_S)
                mesher.add_indexed(hkey, V, Nr, tris, "handle")
                handle_verts[sx].append(V)
                handle_pts.extend(list(V))
                if sx > 0:
                    handle_lines.append(C_left)

    prims = mesher.prims(glb, {"paint": mats["paint"], "trim": mats["trim"], "glass": mats["glass"]},
                         {"paint": white_uv, "trim": dark_uv, "glass": glass_uv})
    mirror_sym = _symmetry(mirror_verts)
    handle_sym = _symmetry(handle_verts) if handle_pts else None
    arm_sym = None
    if 1.0 in root_pt and -1.0 in root_pt:
        rl, rr = root_pt[1.0], root_pt[-1.0]
        arm_sym = float(max(abs(abs(rl[0]) - abs(rr[0])), abs(rl[1] - rr[1]), abs(rl[2] - rr[2])))
    sym_vals = [v for v in (mirror_sym, handle_sym, arm_sym) if v is not None]
    tri_m = mesher.groups.get("mirror", 0)
    tri_h = mesher.groups.get("handle", 0)
    rep = {
        "mirror_z_m": round(zc, 4),
        "arm_root_pt": {("L" if k > 0 else "R"): [round(float(v), 4) for v in pt] for k, pt in root_pt.items()},
        "arm_sunk_pt": {("L" if k > 0 else "R"): [round(float(v), 4) for v in pt] for k, pt in sunk_pt.items()},
        "arm_target_yz": {("L" if k > 0 else "R"): v for k, v in target_yz.items()},
        "wall_x": {("L" if k > 0 else "R"): round(float(v), 4) for k, v in wall_x.items()},
        "mirror_box": {"xc": round(xc, 4), "yc": round(yc, 4), "zc": round(zc, 4),
                       "width_x": round(Wx, 4), "height_y": round(Hy, 4), "depth_z": round(D, 4),
                       "x_in": round(x_in, 4), "x_out": round(x_out, 4), "x_source": x_src,
                       "glass_ratio": [round(v, 3) for v in glass_ratio]},
        "arm_root_gap_m": {"L": round(arm_gap_center.get(1.0, 0.0), 4), "R": round(arm_gap_center.get(-1.0, 0.0), 4)},
        "arm_contact_gap_m": {"L": round(arm_gap_contact.get(1.0, 0.0), 4), "R": round(arm_gap_contact.get(-1.0, 0.0), 4)},
        "symmetry_m": {"mirror": None if mirror_sym is None else round(mirror_sym, 5),
                       "handle": None if handle_sym is None else round(handle_sym, 5),
                       "arm_root": None if arm_sym is None else round(arm_sym, 5),
                       "max": round(max(sym_vals), 5) if sym_vals else 0.0},
        "triangles": {"mirror": tri_m, "handle": tri_h, "total": tri_m + tri_h},
        "handles": len(handle_raw),
        "housing_material": "car_trim" if hmat == "trim" else "car_paint",
        "glass_uv": [round(glass_uv[0], 4), round(glass_uv[1], 4)],
    }
    # 검사: 팔 끝이 하우징 안에 있는지 (단면 초타원 식 F < 1 이면 안), 손잡이 가운데 뜬 거리, 양 끝이 차체 안으로 든 깊이
    arm_in_housing = {}
    for sx, H in housing_pt.items():
        s_h = float(np.interp((H[2] - z_lo) / D, STATION_T, STATION_S))
        u = (abs(H[0]) - xc) / (s_h * hx)
        v = (H[1] - yc) / (s_h * 0.5 * Hy)
        arm_in_housing["L" if sx > 0 else "R"] = round(float(abs(u) ** SUPER_P + abs(v) ** SUPER_P), 4)
    # 광선 검사: 팔 뿌리는 차체 바깥 법선으로 쏘고 (첫 충돌까지 = 차체 안 깊이), 손잡이 끝은 바깥(+X)으로 쏜다.
    # 손잡이 가운데는 차체 쪽(-X)으로 쏴서 뜬 거리를 잰다. 광선이 아무것도 못 맞히면 None.
    bt = np.asarray(body_tris, dtype=np.float64)
    arm_depth_ray = {("L" if sx > 0 else "R"): _ray_hit(sunk_pt[sx], sunk_n[sx], bt) for sx in sunk_pt}
    arm_depth_ray = {k: (None if v is None else round(v, 4)) for k, v in arm_depth_ray.items()}
    handle_gap, handle_end_in, handle_mid = [], [], []
    out_x = np.array([1.0, 0.0, 0.0])
    for C in handle_lines:
        mid = 0.5 * (C[HANDLE_RING // 2 - 1] + C[HANDLE_RING // 2])
        handle_mid.append([round(float(v), 4) for v in mid])
        d_mid = _ray_hit(mid, -out_x, bt)
        handle_gap.append(None if d_mid is None else round(d_mid - HANDLE_HALF_X, 4))
        for end in (C[0], C[-1]):
            d_end = _ray_hit(end, out_x, bt)
            handle_end_in.append(None if d_end is None else round(d_end, 4))
    rep["arm_body_depth_ray_m"] = arm_depth_ray
    rep["arm_in_housing_F"] = arm_in_housing
    rep["arm_housing_pt"] = {("L" if k > 0 else "R"): [round(float(v), 4) for v in pt] for k, pt in housing_pt.items()}
    rep["handle_mid_m"] = handle_mid
    rep["handle_mid_gap_m"] = handle_gap
    rep["handle_end_depth_in_body_m"] = handle_end_in
    rep["handles_used"] = len(handle_raw)
    rep["handles_dropped_not_at_window"] = handle_dropped
    rep["housing_size_m"] = {"depth_z": round(D, 4), "height_y": round(Hy, 4), "width_x": round(Wx, 4)}
    return prims, {"mirror_pts": mirror_pts, "handle_pts": handle_pts, "mirror_z_m": zc, "report": rep}
