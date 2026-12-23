# 차 바퀴(타이어·휠) 생성기: 차종별 입체 바퀴 메시와 타이어용 512 아틀라스 텍스처를 만든다
"""차 바퀴 생성기 (tools/npc_3d/car_wheels.py).

공개 함수:
  wheel_texture_jpeg(kind) -> bytes   바퀴 알베도 JPEG (512x512, 한 장에 영역을 나눠 담는다)
  wheel_texture_image(kind) -> np.uint8 (512,512,3)  위 텍스처 배열 (검사·미리보기용)
  wheel_prims(glb, radius, width, mats, kind) -> {"L": [prim...], "R": [prim...]}
    재질별로 나눈 프리미티브 묶음. mats = {"tire": 고무 (텍스처), "metal": 은색, "dark": 어두운 안쪽, "disc": 브레이크 디스크}

좌표: 바퀴 노드 원점 = 축 중심, +X = 왼쪽 바퀴 바깥쪽. 메시는 X축 둘레로 회전 대칭이고
|X| <= width/2, 반지름 <= radius 안에 들어간다. 노드 이름·위치·재질 이름('wheel')은 build_car.py가 그대로 정한다.
바깥 면(+X)에만 살·허브·브레이크를 상세히 만들고, 안쪽 면(-X)은 타이어 안쪽 옆면과 어두운 안쪽 캡으로 막는다.
R 메시는 L 메시를 X로 거울 반전한 것이다 (감기 순서 반전).

타이어 텍스처 한 장(512x512)만 쓴다. 샘플러는 repeat이며, 트레드는 u=0..1을 한 바퀴로 쓴다.
  TREAD     고무 트레드: 가로 홈·사이프 무늬, 둘레 홈 그늘 (무늬 텍스처)
  SIDEWALL  고무 옆면 단면 그늘 (단색에 가까운 그늘 패치)
금속 부분 (살·림·허브·볼트·철제 판)은 텍스처 없이 재질 색을 쓴다. 살·림은 은색, 안쪽 통·차단판·구멍 뒤는 거의 검은색,
브레이크 디스크는 어두운 금속이다. 재질 이름은 wheel (타이어), wheel_metal, wheel_dark, wheel_disc.

차종별 모양 (옆 사진의 바퀴를 보고 정했다):
  sedan      5살 알루미늄, 볼트 5
  hatchback 10살 알루미늄, 볼트 4
  suv        5살 알루미늄, 볼트 5
  van        상용차 철제 휠: 둥근 구멍 18개 고리 + 가운데 돔 허브캡
  bus        상용차 철제 휠: 큰 둥근 구멍 8개 + 어두운 허브 캡 + 너트 8
  truck      상용차 철제 휠: 큰 둥근 구멍 8개 + 어두운 허브 캡 + 너트 8
"""
import io
import math

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from glb_writer import make_primitive

TEX = 512
TRI_LIMIT = 1600     # 바퀴 한 개 삼각형 상한 (살 반타원 단면 포함)

# ---- 텍스처 팔레트 (sRGB 0..255) ----
RUBBER = (30.0, 31.0, 33.0)
RUBBER_DARK = (8.0, 8.0, 9.0)

# ---- 아틀라스 영역 (x0, y0, x1, y1), y는 위에서 아래 ----
R_TREAD = (0, 0, 512, 128)
R_SIDEWALL = (4, 136, 132, 264)      # 128 x 128
R_ALLOY = (136, 136, 264, 264)       # 128 x 128
R_HUBCAP = (268, 136, 396, 264)      # 128 x 128
R_RIMLIP = (400, 136, 508, 200)      # 108 x 64
R_BOLT = (400, 204, 464, 268)        # 64 x 64
R_BRAKE = (4, 280, 196, 416)         # 192 x 136
R_DARK = (200, 280, 264, 344)        # 64 x 64
R_HUBDARK = (200, 348, 264, 412)     # 64 x 64
R_STEEL = (268, 280, 508, 416)       # 240 x 136

# ---- 차종별 스타일 (반지름·폭에 대한 비율) ----
STYLES = {
    "sedan": {
        "type": "alloy", "rim_frac": 0.70,
        "spokes": 5, "spoke_w_hub": 0.072, "spoke_w_rim": 0.245, "spoke_rings": 2, "spoke_power": 0.85,
        "phase": 0.0, "pad_r": 0.34, "cap_r": 0.165,
        "bolts": 5, "bolt_circle": 0.255, "bolt_r": 0.048, "bolt_sides": 6,
        "lat_grooves": 26,
    },
    "hatchback": {
        "type": "alloy", "rim_frac": 0.70,
        "spokes": 10, "spoke_w_hub": 0.046, "spoke_w_rim": 0.105, "spoke_rings": 1, "spoke_power": 1.0,
        "phase": 0.0, "pad_r": 0.30, "cap_r": 0.155,
        "bolts": 4, "bolt_circle": 0.245, "bolt_r": 0.045, "bolt_sides": 6,
        "lat_grooves": 28,
    },
    "suv": {
        "type": "alloy", "rim_frac": 0.70,
        "spokes": 5, "spoke_w_hub": 0.080, "spoke_w_rim": 0.258, "spoke_rings": 2, "spoke_power": 0.85,
        "phase": 0.0, "pad_r": 0.35, "cap_r": 0.170,
        "bolts": 5, "bolt_circle": 0.258, "bolt_r": 0.050, "bolt_sides": 6,
        "lat_grooves": 26,
    },
    "van": {
        "type": "steel", "rim_frac": 0.56,
        "holes": 18, "hole_r": 0.76, "hole_a": 0.055,
        "hub": "dome", "dome_r": 0.52, "dome_r1": 0.34, "dome_r2": 0.17,
        "lat_grooves": 24,
    },
    "bus": {
        "type": "steel", "rim_frac": 0.62,
        "holes": 8, "hole_r": 0.70, "hole_a": 0.085,
        "hub": "cap", "hub_r": 0.30, "hub_top": 0.955,
        "bolts": 8, "bolt_circle": 0.40, "bolt_r": 0.052, "bolt_sides": 5,
        "lat_grooves": 26,
    },
    "truck": {
        "type": "steel", "rim_frac": 0.60,
        "holes": 8, "hole_r": 0.70, "hole_a": 0.080,
        "hub": "cap", "hub_r": 0.27, "hub_top": 0.955,
        "bolts": 8, "bolt_circle": 0.39, "bolt_r": 0.048, "bolt_sides": 5,
        "lat_grooves": 26,
    },
}

# 형상 상수 (폭 반 hw, 타이어 반지름 R, 림 반지름 Rr 기준)
R_LIP_IN = 0.87          # 림 입술 안쪽 반지름 / Rr
X_RIM = 0.93             # 림 면 x / hw
X_BACK = 0.84            # 차단판 x / hw
X_BRAKE = 0.875          # 브레이크 디스크 x / hw
X_PAD = 0.950            # 허브 받침 면 x / hw
X_CAP = 0.985            # 허브 캡 윗면 x / hw
X_SPOKE_HUB = 0.930      # 살 능선 x (허브 쪽) / hw
X_SPOKE_RIM = 0.980      # 살 능선 x (림 쪽) / hw (림 쪽으로 갈수록 바깥으로 나온다)
SPOKE_DROP_HUB = 0.050   # 살 능선과 살 옆면 높이 차 (허브 쪽) / hw: 단면을 V자로 만들어 입체감
SPOKE_DROP_RIM = 0.006   # 살 능선과 살 옆면 높이 차 (림 쪽) / hw
SPOKE_BASE = 0.030       # 살이 박히는 허브 받침 반지름 / Rr
SPOKE_R_START = 0.30     # 살 시작 반지름 / Rr
SPOKE_TUCK = 1.03        # 살 끝이 림 입술 밑으로 들어가는 배율 (r_lip_in 기준)
TIRE_SEG = 32            # 타이어 원주 분할 (32각 이상)
LIP_SEG = 24
CAP_SEG = 16
HUB_SEG = 16
HUB_CAP_SEG = 16         # 상용차 어두운 허브 캡 원주 분할
INNER_CAP_SEG = 12
BRAKE_SEG = 20
BACK_SEG = 16
BACK_COVER = 1.06         # 차단판 반지름 / r_lip_in (림 통 아래 고리까지 덮는다)
HOLE_ARC = 4              # 철제 휠 구멍 원 경계 샘플 수 (라디안 구간 분할)

BEAD_FRAC = 0.80         # 타이어 비드 x / hw
TREAD_FRAC = 0.80        # 트레드 반폭 / hw
GROOVE_POS = (-0.42, 0.0, 0.42)   # 둘레 홈 중심 / 트레드 반폭
GROOVE_HALF = 0.065      # 둘레 홈 반폭 / 트레드 반폭
DISH = 0.030             # 철제 휠 판 오목함 / hw
SPOKE_WIDTH_SCALE = 0.575  # 살 폭 배율 (이전 폭의 55~60%)
SPOKE_ARC_SEG = 2        # 살 단면 반타원 분할 (능선에서 옆 모서리까지). 가운데가 볼록하다
BRAKE_RIM_FRAC = 0.65    # 브레이크 디스크 바깥 반지름 / 림 반지름 Rr
TAG_TIRE, TAG_METAL, TAG_DARK, TAG_DISC = "tire", "metal", "dark", "disc"
TAGS = (TAG_TIRE, TAG_METAL, TAG_DARK, TAG_DISC)   # 재질 태그 (wheel_prims가 재질별로 나눈다)


def _style(kind):
    if kind not in STYLES:
        raise SystemExit(f"바퀴 스타일이 없는 차종: {kind}")
    return STYLES[kind]


# =====================================================================================
#  텍스처 아틀라스
# =====================================================================================

def _uv_in(rect, su, sv, pad=2, pad_y=None):
    """rect 안의 정규화 좌표 (su 오른쪽, sv 아래) -> 절대 UV. pad/pad_y는 가장자리 여백 픽셀."""
    x0, y0, x1, y1 = rect
    if pad_y is None:
        pad_y = pad
    px = x0 + pad + su * (x1 - x0 - 1 - 2 * pad)
    py = y0 + pad_y + sv * (y1 - y0 - 1 - 2 * pad_y)
    return px / TEX, py / TEX


def _tread_v_row(x, tw, gd):
    """트레드 단면 x 위치 -> 아틀라스 TREAD 영역의 행 (2..126). 형상의 둘레 홈 위치와 맞춘다."""
    return 2.0 + ((x + tw) / (2.0 * tw)) * 124.0


def _paint_tread(arr, style, tw):
    x0, y0, x1, y1 = R_TREAD
    h, w = y1 - y0, x1 - x0
    sub = arr[y0:y1, x0:x1]
    rng = np.random.default_rng(11)
    sub[:] = np.array(RUBBER, dtype=float)
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    sub += rng.normal(0.0, 2.0, (h, w, 1))
    # 숄더(위/아래 가장자리)는 조금 어둡게
    edge = np.clip(1.0 - np.minimum(yy, (h - 1) - yy) / 9.0, 0.0, 1.0)
    sub *= (1.0 - 0.16 * edge[..., None])
    vn = yy / (h - 1)
    # 가로 홈: 기울어진 굵은 홈
    nl = style.get("lat_grooves", 26)
    slope = 0.024
    phase = (xx / w - slope * vn) * nl
    dist = np.abs(phase - np.round(phase))
    half = 0.5 * (5.0 / w) * nl
    m = np.clip((half - dist) / 0.03 + 0.5, 0.0, 1.0)
    sub[:] = sub * (1 - m[..., None]) + np.array(RUBBER_DARK) * m[..., None]
    # 사이프: 반대 기울기의 가는 홈
    nl2 = nl * 2
    phase2 = (xx / w + 0.8 * slope * vn) * nl2 + 0.5
    dist2 = np.abs(phase2 - np.round(phase2))
    half2 = 0.5 * (1.6 / w) * nl2
    m2 = np.clip((half2 - dist2) / 0.03 + 0.5, 0.0, 1.0) * 0.75
    sub[:] = sub * (1 - m2[..., None]) + np.array((17.0, 17.0, 19.0)) * m2[..., None]
    # 둘레 홈 그늘: 형상의 V 홈 위치와 폭에 맞춰 그라데이션
    for g in GROOVE_POS:
        rg = _tread_v_row(g * tw, tw, 0.0)
        gy = np.abs(yy - rg)
        gw_px = 0.5 * (2.0 * GROOVE_HALF * tw / (2.0 * tw)) * 124.0 * 2.0   # V 홈 입구 폭(px)
        wgt = np.clip(1.0 - gy / max(gw_px, 1.0), 0.0, 1.0) ** 0.65 * 0.92
        sub[:] = sub * (1 - wgt[..., None]) + np.array((9.0, 9.0, 10.0)) * wgt[..., None]
        # 홈 양 옆 고무 가장자리 하이라이트
        hi = np.clip(1.0 - np.abs(gy - (gw_px + 1.6)) / 1.8, 0.0, 1.0) * 0.35
        sub[:] = sub + hi[..., None] * np.array((26.0, 26.0, 27.0))
    np.clip(sub, 0, 255, out=sub)


def _paint_sidewall(arr):
    x0, y0, x1, y1 = R_SIDEWALL
    h, w = y1 - y0, x1 - x0
    sub = arr[y0:y1, x0:x1]
    rng = np.random.default_rng(12)
    tt = (np.arange(w) + 0.5) / w
    # 비드(어두움) -> 옆면 벌지(밝음) -> 어깨 -> 트레드 경계, 중간중간 얕은 옆면 홈
    val = np.interp(tt, [0.0, 0.07, 0.13, 0.20, 0.30, 0.36, 0.44, 0.62, 0.72, 0.76, 0.84, 0.88, 0.93, 1.0],
                    [16.0, 19.0, 30.0, 26.0, 40.0, 44.0, 40.0, 34.0, 33.0, 25.0, 34.0, 23.0, 26.0, 31.0])
    grain = rng.normal(0.0, 1.6, (h, w))
    rgb = val[None, :, None] * np.array((1.0, 1.01, 1.045))[None, None, :] + grain[..., None]
    sub[:] = rgb
    np.clip(sub, 0, 255, out=sub)


def wheel_texture_image(kind):
    """타이어 알베도 아틀라스 (512,512,3) uint8. 트레드와 옆면만 그린다."""
    st = _style(kind)
    arr = np.zeros((TEX, TEX, 3), dtype=float)
    arr[:] = (20.0, 20.0, 22.0)
    # 트레드 홈 위치를 형상과 맞추기 위해 트레드 반폭 비율만 쓴다 (tw는 비율 계산에 불필요: 정규화)
    style_for_tread = dict(st)
    tw = 1.0
    _paint_tread(arr, style_for_tread, tw)
    _paint_sidewall(arr)
    return np.clip(arr + 0.5, 0, 255).astype(np.uint8)


def wheel_texture_jpeg(kind, quality=92):
    """바퀴 아틀라스를 JPEG 바이트로 돌려준다 (512x512)."""
    img = Image.fromarray(wheel_texture_image(kind), "RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, subsampling=0)
    return buf.getvalue()


# =====================================================================================
#  메시 도구
# =====================================================================================

class _Mesh:
    def __init__(self):
        self.pos = []
        self.nrm = []
        self.uv = []
        self.idx = []
        self.tags = []      # 삼각형마다 재질 태그
        self.cur = TAG_TIRE  # 지금 만드는 부분의 태그

    def vert(self, p, n, uv):
        self.pos.append((float(p[0]), float(p[1]), float(p[2])))
        self.nrm.append((float(n[0]), float(n[1]), float(n[2])))
        self.uv.append((float(uv[0]), float(uv[1])))
        return len(self.pos) - 1

    def tri(self, a, b, c):
        self.idx.extend((a, b, c))
        self.tags.append(self.cur)

    def count(self):
        return len(self.idx) // 3


def _c(uv):
    """각도와 무관한 상수 UV 함수."""
    return lambda j, N, x, r: uv


def _norm(v):
    v = np.asarray(v, dtype=float)
    l = np.linalg.norm(v)
    return v / l if l > 1e-12 else v


def _lathe(m, pts, nseg, seg_uvs, crease_deg=40.0):
    """(x, r) 단면을 X축 둘레로 회전시킨다. pts는 바깥 법선이 오른쪽(+x 쪽 단면 진행)이 되게 정렬한다.
    seg_uvs[i] = (uv_start_fn, uv_end_fn), 각 fn(j, N, x, r) -> (u, v).
    법선은 (nx, nr*cos a, nr*sin a), 단면 꺾임이 crease_deg보다 크면 분리한다."""
    n = len(pts) - 1
    nrm = []
    for i in range(n):
        x0, r0 = pts[i]
        x1, r1 = pts[i + 1]
        dx, dr = x1 - x0, r1 - r0
        l = math.hypot(dx, dr)
        nrm.append(np.array([-dr / l, dx / l]))
    cos_crease = math.cos(math.radians(crease_deg))
    for i in range(n):
        x0, r0 = pts[i]
        x1, r1 = pts[i + 1]
        f0, f1 = seg_uvs[i]
        # 단면 끝점 법선 (이웃 세그먼트와 부드럽게)
        def end_normal(pi, ni, other):
            v = nrm[ni].copy()
            if other is not None and float(np.dot(nrm[ni], nrm[other])) > cos_crease:
                v = v + nrm[other]
                v = v / np.linalg.norm(v)
            return v
        n0 = end_normal(i, i, i - 1 if i > 0 else None)
        n1 = end_normal(i + 1, i, i + 1 if i + 1 < n else None)
        base = len(m.pos)
        # 4 * nseg 정점: (단면 위상 0/1) x (j)
        for j in range(nseg + 1):
            a = 2.0 * math.pi * j / nseg
            ca, sa = math.cos(a), math.sin(a)
            u0 = f0(j, nseg, x0, r0)
            u1 = f1(j, nseg, x1, r1)
            m.vert((x0, r0 * ca, r0 * sa), (n0[0], n0[1] * ca, n0[1] * sa), u0)
            m.vert((x1, r1 * ca, r1 * sa), (n1[0], n1[1] * ca, n1[1] * sa), u1)
        stride = 2
        for j in range(nseg):
            a = base + 2 * j          # 시작 단면, 각도 j
            b = base + 2 * (j + 1)    # 시작 단면, 각도 j+1
            c = base + 2 * (j + 1) + 1
            d = base + 2 * j + 1
            m.tri(a, b, c)
            m.tri(a, c, d)


def _face(m, pts3, uvs, ref):
    """평면 다각형(3~5점)을 한 면 법선으로 추가한다. ref 방향으로 감기를 맞춘다."""
    p = [np.asarray(q, dtype=float) for q in pts3]
    g = np.zeros(3)
    k = len(p)
    for i in range(k):
        g += np.cross(p[i], p[(i + 1) % k])
    if float(np.dot(g, ref)) < 0:
        p = p[::-1]
        uvs = list(uvs)[::-1]
        g = -g
    ln = float(np.linalg.norm(g))
    nvec = g / ln if ln > 1e-12 else _norm(ref)
    base = len(m.pos)
    for q, uv in zip(p, uvs):
        m.vert(q, nvec, uv)
    for i in range(1, k - 1):
        m.tri(base, base + i, base + i + 1)


def _quad_smooth(m, p0, p1, p2, p3, n0, n1, n2, n3, uv0, uv1, uv2, uv3):
    """부드러운 법선을 가진 사각형 (두 삼각형)."""
    pts = [p0, p1, p2, p3]
    nr = [n0, n1, n2, n3]
    uvs = [uv0, uv1, uv2, uv3]
    base = len(m.pos)
    for q, nv, uv in zip(pts, nr, uvs):
        m.vert(q, nv, uv)
    cr = np.cross(np.asarray(p1) - np.asarray(p0), np.asarray(p2) - np.asarray(p0))
    nd = np.asarray(n0) + np.asarray(n1) + np.asarray(n2)
    if float(np.dot(cr, nd)) >= 0:
        m.tri(base, base + 1, base + 2)
        m.tri(base, base + 2, base + 3)
    else:
        m.tri(base, base + 2, base + 1)
        m.tri(base, base + 3, base + 2)


def _fan(m, center, n_center, uv_center, ring_pts, ring_nrm, ring_uv, facing_ref):
    """중심점 + 고리 점들로 부채꼴(fan). ring_pts는 각도 증가 순서 (a=0..2π 제외)."""
    c = len(m.pos)
    m.vert(center, n_center, uv_center)
    base = len(m.pos)
    for p, nv, uv in zip(ring_pts, ring_nrm, ring_uv):
        m.vert(p, nv, uv)
    k = len(ring_pts)
    for i in range(k):
        j = (i + 1) % k
        pa, pb = np.asarray(ring_pts[i]), np.asarray(ring_pts[j])
        cr = np.cross(pa - np.asarray(center), pb - np.asarray(center))
        if float(np.dot(cr, facing_ref)) >= 0:
            m.tri(c, base + i, base + j)
        else:
            m.tri(c, base + j, base + i)


# =====================================================================================
#  바퀴 형상
# =====================================================================================

def _build_wheel(radius, width, kind):
    st = _style(kind)
    R = float(radius)
    hw = float(width) / 2.0
    Rr = st["rim_frac"] * R
    hd = R - Rr
    bw = BEAD_FRAC * hw
    tw = TREAD_FRAC * hw
    r_lip_in = R_LIP_IN * Rr
    r_flange = Rr + 0.010 * R
    x_rim = X_RIM * hw
    x_back = X_BACK * hw
    x_br = X_BRAKE * hw
    m = _Mesh()

    # ---------- 타이어: 둥근 옆면 단면 + V 둘레 홈 3줄 (32각) ----------
    gd = min(0.09 * hd, 0.035 * R)
    gw = GROOVE_HALF * tw
    prof = [(-bw, Rr), (-hw, Rr + 0.44 * hd), (-0.90 * hw, Rr + 0.80 * hd), (-tw, R)]
    for g in GROOVE_POS:
        gc = g * tw
        prof += [(gc - gw, R), (gc, R - gd), (gc + gw, R)]
    prof += [(tw, R), (0.90 * hw, Rr + 0.80 * hd), (hw, Rr + 0.44 * hd), (bw, Rr)]
    side_uv = _uv_in(R_SIDEWALL, 0.5, 0.5)

    def sw_uv(x, r):
        t = min(max((r - Rr) / max(hd, 1e-9), 0.0), 1.0)
        return _uv_in(R_SIDEWALL, t, 0.5, 2, 10)

    def tread_uv(j, N, x, r):
        v = _tread_v_row(x, tw, gd) / TEX
        return j / N, v

    seg_uvs = []
    for i in range(len(prof) - 1):
        if 3 <= i <= 12:      # 트레드 구간 (인덱스 3..12 세그먼트)
            seg_uvs.append((tread_uv, tread_uv))
        else:
            seg_uvs.append((_c(sw_uv(*prof[i])), _c(sw_uv(*prof[i + 1]))))
    _lathe(m, prof, TIRE_SEG, seg_uvs, crease_deg=42.0)

    # ---------- 안쪽(-X) 캡: 타이어 안쪽 비드를 어두운 원판으로 막는다 ----------
    m.cur = TAG_DARK
    uv_dark = _uv_in(R_DARK, 0.5, 0.5)
    n_in = np.array([-1.0, 0.0, 0.0])
    ring_p, ring_n, ring_uv = [], [], []
    for j in range(INNER_CAP_SEG):
        a = 2.0 * math.pi * j / INNER_CAP_SEG
        ring_p.append((-bw, Rr * math.cos(a), Rr * math.sin(a)))
        ring_n.append(n_in)
        ring_uv.append(uv_dark)
    _fan(m, (-bw, 0.0, 0.0), n_in, uv_dark, ring_p, ring_n, ring_uv, n_in)

    # ---------- 림 입술 + 림 통: 비드 -> 림 능선 -> 림 면 -> 안쪽 통 ----------
    lip_prof = [(bw, Rr), (x_rim, r_flange), (x_rim, r_lip_in), (x_back, r_lip_in)]
    lip_su = [0.03, 0.30, 0.56, 0.90]
    seg_uvs = []
    for i in range(len(lip_prof) - 1):
        seg_uvs.append((_c(_uv_in(R_RIMLIP, lip_su[i], 0.5, 2, 8)),
                        _c(_uv_in(R_RIMLIP, lip_su[i + 1], 0.5, 2, 8))))
    m.cur = TAG_METAL      # 림 입술과 림 면
    _lathe(m, lip_prof[:3], LIP_SEG, seg_uvs[:2], crease_deg=35.0)
    m.cur = TAG_DARK       # 림 안쪽 통 (살 사이로 보인다)
    _lathe(m, lip_prof[2:], LIP_SEG, seg_uvs[2:], crease_deg=35.0)

    # ---------- 차단판: 살·구멍 뒤로 배경/차체가 비치지 않게 막는 어두운 원판 (+X) ----------
    m.cur = TAG_DARK
    n_pos = np.array([1.0, 0.0, 0.0])
    r_bk = BACK_COVER * r_lip_in
    ring_p, ring_n, ring_uv = [], [], []
    for j in range(BACK_SEG):
        a = 2.0 * math.pi * j / BACK_SEG
        ring_p.append((x_back, r_bk * math.cos(a), r_bk * math.sin(a)))
        ring_n.append(n_pos)
        ring_uv.append(uv_dark)
    _fan(m, (x_back, 0.0, 0.0), n_pos, uv_dark, ring_p, ring_n, ring_uv, n_pos)

    if st["type"] == "alloy":
        _add_alloy_face(m, st, R, hw, Rr, r_lip_in, x_rim, x_br, x_back)
    else:
        _add_steel_face(m, st, R, hw, Rr, r_lip_in, x_rim, x_back)
    return m


def _add_alloy_face(m, st, R, hw, Rr, r_lip_in, x_rim, x_br, x_back):
    uri = np.array  # alias brevity

    # ---------- 브레이크 디스크: 살 뒤 어두운 원판 앞의 회색 고리 (각도-반지름 UV) ----------
    m.cur = TAG_DISC
    r_bi = 0.28 * Rr
    r_bo = BRAKE_RIM_FRAC * Rr
    n_br = BRAKE_SEG
    for j in range(n_br):
        a0 = 2.0 * math.pi * j / n_br
        a1 = 2.0 * math.pi * (j + 1) / n_br

        def bp(a, r):
            return (x_br, r * math.cos(a), r * math.sin(a))

        def buv(a, r):
            t = (r - r_bi) / (r_bo - r_bi)
            return _uv_in(R_BRAKE, (a / (2.0 * math.pi)) % 1.0, t, 2, 2)

        # 각도는 증가, 안쪽->바깥쪽 순서로 감아 +X 법선
        p_i0, p_o0 = bp(a0, r_bi), bp(a0, r_bo)
        p_o1, p_i1 = bp(a1, r_bo), bp(a1, r_bi)
        uv_i0, uv_o0 = buv(a0, r_bi), buv(a0, r_bo)
        uv_o1, uv_i1 = buv(a1, r_bo), buv(a1, r_bi)
        _face(m, [p_i0, p_o0, p_o1, p_i1], [uv_i0, uv_o0, uv_o1, uv_i1], (1.0, 0.0, 0.0))

    m.cur = TAG_METAL
    # ---------- 허브 받침 원판 ----------
    pad_r = st["pad_r"] * Rr
    r_cap = st["cap_r"] * Rr
    x_pad = X_PAD * hw
    x_cap = X_CAP * hw
    n_pos = np.array([1.0, 0.0, 0.0])

    def alloy_uv_xy(y, z, rad):
        su = 0.5 + 0.38 * (z / max(rad, 1e-9))
        sv = 0.5 - 0.38 * (y / max(rad, 1e-9))
        return _uv_in(R_ALLOY, su, sv, 2, 2)

    ring_p, ring_n, ring_uv = [], [], []
    for j in range(CAP_SEG):
        a = 2.0 * math.pi * j / CAP_SEG
        y, z = pad_r * math.cos(a), pad_r * math.sin(a)
        ring_p.append((x_pad, y, z))
        ring_n.append(n_pos)
        ring_uv.append(alloy_uv_xy(y, z, pad_r))
    _fan(m, (x_pad, 0.0, 0.0), n_pos, _uv_in(R_ALLOY, 0.5, 0.5), ring_p, ring_n, ring_uv, n_pos)

    # ---------- 살 (차종별 개수·모양) ----------
    n_sp = st["spokes"]
    n_ring = st["spoke_rings"]
    r_start = SPOKE_R_START * Rr
    r_end = r_lip_in * SPOKE_TUCK
    for k in range(n_sp):
        th = st["phase"] + 2.0 * math.pi * k / n_sp
        _add_spoke(m, th, r_start, r_end, st, hw, Rr, n_ring)

    # ---------- 가운데 캡: 받침 위에 솟은 원통 + 동심원 무늬 윗면 ----------
    hub_prof = [(x_pad - 0.004 * hw, r_cap), (x_cap, r_cap)]
    seg_uvs = [(_c(_uv_in(R_ALLOY, 0.5, 0.5)), _c(_uv_in(R_ALLOY, 0.5, 0.5)))]
    _lathe(m, hub_prof, INNER_CAP_SEG, seg_uvs, crease_deg=30.0)
    ring_p, ring_n, ring_uv = [], [], []
    for j in range(INNER_CAP_SEG):
        a = 2.0 * math.pi * j / INNER_CAP_SEG
        y, z = r_cap * math.cos(a), r_cap * math.sin(a)
        ring_p.append((x_cap, y, z))
        ring_n.append(n_pos)
        ring_uv.append(_uv_in(R_HUBCAP, 0.5 + 0.46 * (z / r_cap), 0.5 - 0.46 * (y / r_cap), 2, 2))
    _fan(m, (x_cap, 0.0, 0.0), n_pos, _uv_in(R_HUBCAP, 0.5, 0.5), ring_p, ring_n, ring_uv, n_pos)

    # ---------- 볼트 ----------
    n_b = st["bolts"]
    r_bc = st["bolt_circle"] * Rr
    r_b = st["bolt_r"] * Rr
    x_bt = 0.978 * hw
    x_bb = x_pad - 0.004 * hw
    sides = st["bolt_sides"]
    for k in range(n_b):
        th = st["phase"] + (k + 0.5) * 2.0 * math.pi / n_b
        cy, cz = r_bc * math.cos(th), r_bc * math.sin(th)
        top_pts, top_uv, base_pts, base_uv = [], [], [], []
        for j in range(sides):
            a = 2.0 * math.pi * j / sides
            dy, dz = r_b * math.cos(a), r_b * math.sin(a)
            top_pts.append((x_bt, cy + dy, cz + dz))
            base_pts.append((x_bb, cy + dy, cz + dz))
            top_uv.append(_uv_in(R_BOLT, 0.5 + 0.42 * (dz / r_b), 0.5 - 0.42 * (dy / r_b), 2, 3))
            base_uv.append(_uv_in(R_BOLT, 0.5, 0.72, 2, 3))
        _face(m, top_pts, top_uv, n_pos)
        for j in range(sides):
            j2 = (j + 1) % sides
            a = 2.0 * math.pi * (j + 0.5) / sides
            ref = np.array([0.0, math.cos(a), math.sin(a)])
            _face(m, [base_pts[j], base_pts[j2], top_pts[j2], top_pts[j]],
                  [base_uv[j], base_uv[j2], top_uv[j2], top_uv[j]], ref)
    # ---------- 안쪽 허브 받침 실린더 벽: 받침 원판과 차단판 사이를 닫는다 ----------
    # (살 사이로 받침 옆면이 보이지 않게 받침 원판 아래를 어두운 벽으로 막는다)
    m.cur = TAG_DARK
    wall_prof = [(x_back, pad_r), (x_pad, pad_r)]
    seg_uvs = [(_c(_uv_in(R_DARK, 0.5, 0.5)), _c(_uv_in(R_DARK, 0.5, 0.5)))]
    _lathe(m, wall_prof, INNER_CAP_SEG, seg_uvs, crease_deg=30.0)


def _add_spoke(m, th, r_start, r_end, st, hw, Rr, n_ring):
    """살 하나: 허브 쪽에서 림 쪽으로 뻗는 반타원 단면 막대. 가운데 능선이 옆 모서리보다 솟아 가운데가 볼록하다.
    능선은 림 쪽으로 갈수록 바깥 (+X)으로 나온다. 살은 은색 (금속)이다."""
    m.cur = TAG_METAL
    ur = np.array([0.0, math.cos(th), math.sin(th)])
    ut = np.array([0.0, -math.sin(th), math.cos(th)])
    ex = np.array([1.0, 0.0, 0.0])
    w_hub = st["spoke_w_hub"] * SPOKE_WIDTH_SCALE
    w_rim = st["spoke_w_rim"] * SPOKE_WIDTH_SCALE
    power = st["spoke_power"]
    x_base = X_BACK * hw
    K = SPOKE_ARC_SEG
    qs = [(math.pi / 2.0) * k / K for k in range(K + 1)]   # q=0 능선, q=pi/2 옆 모서리

    def ring(t):
        r = r_start + (r_end - r_start) * t
        w = (w_hub + (w_rim - w_hub) * (t ** power)) * Rr
        xr = hw * (X_SPOKE_HUB + (X_SPOKE_RIM - X_SPOKE_HUB) * t)
        dr = hw * (SPOKE_DROP_HUB + (SPOKE_DROP_RIM - SPOKE_DROP_HUB) * t)
        xe = xr - dr
        # 반타원: x = xe + dr cos q, 옆 방향 = side * w sin q
        top = {side: [(xe + dr * math.cos(q)) * ex + r * ur + side * w * math.sin(q) * ut for q in qs]
               for side in (1, -1)}
        B1 = x_base * ex + r * ur + w * ut
        B2 = x_base * ex + r * ur - w * ut
        return t, dr, w, top, B1, B2

    ts = [k / n_ring for k in range(n_ring + 1)]
    rings = [ring(t) for t in ts]

    def uv_top(t, side, k):
        return _uv_in(R_ALLOY, 0.12 + 0.76 * t, 0.5 + 0.30 * side * k / K, 2, 2)

    def uv_side(t):
        return _uv_in(R_ALLOY, 0.12 + 0.76 * t, 0.12, 2, 2)

    for i in range(n_ring):
        t0, dr0, w0, top0, B1a, B2a = rings[i]
        t1, dr1, w1, top1, B1b, B2b = rings[i + 1]
        for side in (1, -1):
            for k in range(K):
                q = (k + 0.5) * (math.pi / 2.0) / K
                nvec = _norm(ex * (math.cos(q) / dr0) + side * ut * (math.sin(q) / w0))
                _face(m, [top0[side][k], top0[side][k + 1], top1[side][k + 1], top1[side][k]],
                      [uv_top(t0, side, k), uv_top(t0, side, k + 1), uv_top(t1, side, k + 1), uv_top(t1, side, k)],
                      nvec)
        _face(m, [top0[1][K], B1a, B1b, top1[1][K]], [uv_side(t0), uv_side(t0), uv_side(t1), uv_side(t1)],
              _norm(ut + 0.15 * ex))
        _face(m, [top0[-1][K], B2a, B2b, top1[-1][K]], [uv_side(t0), uv_side(t0), uv_side(t1), uv_side(t1)],
              _norm(-ut + 0.15 * ex))
    # 허브 쪽 끝 막음 (안쪽을 향하는 오각형, 볼트·캡 뒤에 숨지만 뚫려 보이지 않게)
    t0, dr, w, top0, B1, B2 = rings[0]
    uvs = [uv_top(0.0, 1, 0), uv_top(0.0, 1, K), uv_side(0.0), uv_side(0.0), uv_top(0.0, -1, K)]
    _face(m, [top0[1][0], top0[1][K], B1, B2, top0[-1][K]], uvs, -ur)


def _add_steel_face(m, st, R, hw, Rr, r_lip_in, x_rim, x_back):
    """상용차 철제 휠: 오목한 철판에 둥근 구멍을 실제로 뚫고, 뒤는 어두운 차단판이 막는다."""
    m.cur = TAG_METAL
    ex = np.array([1.0, 0.0, 0.0])
    dish = DISH * hw
    x_plate_center = x_rim - dish

    def x_plate(r):
        return x_rim - dish * (1.0 - r / r_lip_in)

    def pt(ang, r):
        x = x_plate(r) if r > 0 else x_plate_center
        return (x, r * math.cos(ang), r * math.sin(ang))

    def nrm(ang, r):
        # 오목 판 표면 P(r,a) = (x_rim - dish + k r, r cos a, r sin a), k = dish / r_lip_in
        # 바깥(+X)을 향하는 법선 = 정규화(1, -k cos a, -k sin a)
        dxdr = dish / r_lip_in
        l = math.sqrt(1.0 + dxdr * dxdr)
        return (1.0 / l, -dxdr * math.cos(ang) / l, -dxdr * math.sin(ang) / l)

    def suv(ang, r):
        su = ang / (2.0 * math.pi)     # 감기 자연스럽게 0..1 (랩 정점은 1.0)
        rho = min(max(r / r_lip_in, 0.0), 1.0)
        return _uv_in(R_STEEL, su, 1.0 - rho, 2, 2)

    holes = st["holes"]
    r_h = st["hole_r"] * Rr
    a = st["hole_a"] * Rr
    r_a = r_h - a
    r_b = r_h + a
    phi = math.asin(min(0.95, a / r_h))
    with_gaps = holes <= 8
    k_arc = HOLE_ARC

    # 구멍 원의 극좌표 경계: 각도 th+d 에서 반지름 안/밖. |d|=phi 이면 두 반지름이 r_h*cos(phi)로 만난다.
    def hole_radii(d):
        c = math.sqrt(max(a * a - (r_h * math.sin(d)) ** 2, 0.0))
        return r_h * math.cos(d) - c, r_h * math.cos(d) + c

    # 샘플 목록 (각도, 안쪽 반지름, 바깥쪽 반지름, 구멍 사이 여부). 각도는 0..2π 오름차순.
    # 큰 구멍(H<=8)은 구멍 사이 중간점을 넣어 철판 고리가 현으로 꺾이지 않게 한다.
    samples = []
    if with_gaps:
        samples.append((0.0, r_a, r_b, True))      # 마지막 구멍과 첫 구멍 사이(랩 이음) 중간점
    for k in range(holes):
        th = (k + 0.5) * 2.0 * math.pi / holes
        for j in range(k_arc):
            d = -phi + 2.0 * phi * j / (k_arc - 1)
            ri, ro = hole_radii(d)
            samples.append((th + d, ri, ro, False))
        if with_gaps and k < holes - 1:
            samples.append(((k + 1) * 2.0 * math.pi / holes, r_a, r_b, True))
    n_s = len(samples)

    # 1) 안쪽 원판: 중심 -> 구멍 안쪽 원호 경계 (구멍 사이에서는 r_a)
    ring_p, ring_n, ring_uv = [], [], []
    for (ang, ri, ro, is_gap) in samples:
        ring_p.append(pt(ang, ri))
        ring_n.append(nrm(ang, ri))
        ring_uv.append(suv(ang, ri))
    _fan(m, (x_plate_center, 0.0, 0.0), ex, suv(0.0, 0.0), ring_p, ring_n, ring_uv, ex)

    # 2) 바깥 고리(구멍 바깥 원호 -> 림 입술 안쪽)와 3) 구멍 사이 철판 띠
    for j in range(n_s):
        a0, ri0, ro0, gap0 = samples[j]
        a1, ri1, ro1, gap1 = samples[(j + 1) % n_s]
        a1_uv = a1 + (2.0 * math.pi if j == n_s - 1 else 0.0)
        # 바깥 고리
        p0 = pt(a0, ro0)
        p1 = pt(a0, r_lip_in)
        p2 = pt(a1, r_lip_in)
        p3 = pt(a1, ro1)
        _quad_smooth(m, p0, p1, p2, p3,
                     nrm(a0, ro0), nrm(a0, r_lip_in), nrm(a1, r_lip_in), nrm(a1, ro1),
                     suv(a0, ro0), suv(a0, r_lip_in), suv(a1_uv, r_lip_in), suv(a1_uv, ro1))
        # 구멍 사이 띠: 두 끝이 모두 구멍 원호 표본이면 그 사이는 구멍이므로 비운다
        if (not gap0) and (not gap1):
            continue
        thin0 = (ro0 - ri0) < 1e-9
        thin1 = (ro1 - ri1) < 1e-9
        q_in0, q_out0 = pt(a0, ri0), pt(a0, ro0)
        q_in1, q_out1 = pt(a1, ri1), pt(a1, ro1)
        uv_in0, uv_out0 = suv(a0, ri0), suv(a0, ro0)
        uv_in1, uv_out1 = suv(a1_uv, ri1), suv(a1_uv, ro1)
        if thin0 and thin1:
            continue
        if thin0:
            # a0 가 구멍 모서리(안/밖 반지름이 같다): a1 쪽 띠 두 점 + a0 모서리
            _face(m, [q_in1, q_out1, q_in0], [uv_in1, uv_out1, uv_in0], ex)
        elif thin1:
            # a1 이 구멍 모서리: a0 쪽 띠 두 점 + a1 모서리
            _face(m, [q_in0, q_out0, q_out1], [uv_in0, uv_out0, uv_out1], ex)
        else:
            _face(m, [q_in0, q_out0, q_out1, q_in1], [uv_in0, uv_out0, uv_out1, uv_in1], ex)

    # ---------- 허브 ----------
    n_pos = np.array([1.0, 0.0, 0.0])
    uv_dark = _uv_in(R_DARK, 0.5, 0.5)
    if st["hub"] == "dome":
        # 승합차 돔 허브캡: 철판에서 솟은 은색 돔 (동심원 무늬 윗면)
        r_d = st["dome_r"] * Rr
        r_1 = st["dome_r1"] * Rr
        r_2 = st["dome_r2"] * Rr
        x0 = x_plate(r_d)
        p0 = (x0, r_d)
        p1 = (x0 + 0.030 * hw, r_1)
        p2 = (x0 + 0.055 * hw, r_2)
        prof = [p0, p1, p2]
        seg_uvs = []
        for i in range(2):
            su_a = 0.25 + 0.25 * i
            su_b = 0.25 + 0.25 * (i + 1)
            seg_uvs.append((_c(_uv_in(R_ALLOY, su_a, 0.5, 2, 2)), _c(_uv_in(R_ALLOY, su_b, 0.5, 2, 2))))
        _lathe(m, prof, HUB_SEG, seg_uvs, crease_deg=35.0)
        ring_p, ring_n, ring_uv = [], [], []
        ring_nrm = _norm((0.92, 0.0, 0.0))
        for j in range(HUB_SEG):
            ang = 2.0 * math.pi * j / HUB_SEG
            y, z = r_2 * math.cos(ang), r_2 * math.sin(ang)
            ring_p.append((p2[0], y, z))
            ring_n.append(ring_nrm)
            ring_uv.append(_uv_in(R_HUBCAP, 0.5 + 0.46 * (z / r_2), 0.5 - 0.46 * (y / r_2), 2, 2))
        _fan(m, (p2[0] + 0.010 * hw, 0.0, 0.0), n_pos, _uv_in(R_HUBCAP, 0.5, 0.5),
             ring_p, ring_n, ring_uv, n_pos)
    else:
        # 버스·트럭: 어두운 허브 캡 + 너트
        m.cur = TAG_DARK
        r_hub = st["hub_r"] * Rr
        x_hb = x_plate(r_hub)
        x_ht = st["hub_top"] * hw
        hub_prof = [(x_hb, r_hub), (x_ht, r_hub)]
        seg_uvs = [(_c(_uv_in(R_HUBDARK, 0.5, 0.7, 2, 2)), _c(_uv_in(R_HUBDARK, 0.5, 0.35, 2, 2)))]
        _lathe(m, hub_prof, HUB_CAP_SEG, seg_uvs, crease_deg=30.0)
        ring_p, ring_n, ring_uv = [], [], []
        for j in range(HUB_CAP_SEG):
            ang = 2.0 * math.pi * j / HUB_CAP_SEG
            y, z = r_hub * math.cos(ang), r_hub * math.sin(ang)
            ring_p.append((x_ht, y, z))
            ring_n.append(n_pos)
            ring_uv.append(_uv_in(R_HUBDARK, 0.5 + 0.46 * (z / r_hub), 0.5 - 0.46 * (y / r_hub), 2, 2))
        _fan(m, (x_ht, 0.0, 0.0), n_pos, _uv_in(R_HUBDARK, 0.5, 0.5), ring_p, ring_n, ring_uv, n_pos)

        m.cur = TAG_METAL
        n_b = st["bolts"]
        r_bc = st["bolt_circle"] * Rr
        r_b = st["bolt_r"] * Rr
        x_bt = 0.972 * hw
        x_bb = x_plate(r_bc + r_b) - 0.004 * hw
        sides = st["bolt_sides"]
        for k in range(n_b):
            th = 2.0 * math.pi * k / n_b
            cy, cz = r_bc * math.cos(th), r_bc * math.sin(th)
            top_pts, top_uv, base_pts, base_uv = [], [], [], []
            for j in range(sides):
                ang = 2.0 * math.pi * j / sides
                dy, dz = r_b * math.cos(ang), r_b * math.sin(ang)
                top_pts.append((x_bt, cy + dy, cz + dz))
                base_pts.append((x_bb, cy + dy, cz + dz))
                # 너트 윗면은 BOLT 패치의 바깥 그늘 고리를 샘플해 어두운 금속 음영을 준다
                top_uv.append(_uv_in(R_BOLT, 0.5 + 0.18 * (dz / r_b), 0.88 + 0.11 * (dy / r_b), 2, 3))
                base_uv.append(_uv_in(R_BOLT, 0.5, 0.72, 2, 3))
            _face(m, top_pts, top_uv, n_pos)
            for j in range(sides):
                j2 = (j + 1) % sides
                ang = 2.0 * math.pi * (j + 0.5) / sides
                ref = np.array([0.0, math.cos(ang), math.sin(ang)])
                _face(m, [base_pts[j], base_pts[j2], top_pts[j2], top_pts[j]],
                      [base_uv[j], base_uv[j2], top_uv[j2], top_uv[j]], ref)


# =====================================================================================
#  공개 진입점
# =====================================================================================

def _split(m):
    """삼각형을 재질 태그별로 나눠 (태그, 위치, 법선, UV, 인덱스) 묶음을 돌려준다. 정점 번호는 묶음마다 다시 매긴다."""
    tris = np.asarray(m.idx, dtype=np.int64).reshape(-1, 3)
    tags = np.asarray(m.tags)
    pos = np.asarray(m.pos, dtype=np.float64)
    nrm = np.asarray(m.nrm, dtype=np.float64)
    uv = np.asarray(m.uv, dtype=np.float64)
    out = []
    for tag in TAGS:
        sel = tris[tags == tag]
        if not len(sel):
            continue
        used, inv = np.unique(sel.reshape(-1), return_inverse=True)
        out.append((tag, pos[used], nrm[used], uv[used], inv.reshape(-1)))
    return out


def _make_prim(glb, pos, nrm, uv, idx, material, mirror=False):
    if mirror:
        pos = pos * np.array([-1.0, 1.0, 1.0])
        nrm = nrm * np.array([-1.0, 1.0, 1.0])
        idx = idx.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)
    # 법선 단위 정규화
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = nrm / np.maximum(ln, 1e-12)
    return make_primitive(glb, pos, nrm, uv, idx, material)


def wheel_prims(glb, radius, width, mats, kind="sedan"):
    """차종 kind의 바퀴 두 개 (L, R). 재질별 프리미티브 묶음 목록: {"L": [prim...], "R": [prim...]}.
    mats = {태그: 재질} (tire, metal, dark, disc). 전체 1,500 삼각형 이하를 확인한다."""
    m = _build_wheel(radius, width, kind)
    if m.count() > TRI_LIMIT:
        raise SystemExit(f"{kind} 바퀴 삼각형 {m.count()}개가 한도 {TRI_LIMIT}를 넘는다")
    out = {"L": [], "R": []}
    for tag, pos, nrm, uv, idx in _split(m):
        out["L"].append(_make_prim(glb, pos, nrm, uv, idx, mats[tag], mirror=False))
        out["R"].append(_make_prim(glb, pos, nrm, uv, idx, mats[tag], mirror=True))
    return out


def wheel_triangles(kind, radius, width):
    """시험용: 차종 바퀴 메시 하나의 삼각형 수."""
    return _build_wheel(radius, width, kind).count()
