# 차체 도색 아틀라스를 정리한다: 사진 조명·그림자를 지운 밝은 무채색 바탕에 가는 이음선만 뽑아 또렷하게 다시 입히고, 맨 아래와 바퀴 아치 둘레만 부드럽게 어둡게 한다
"""도색 아틀라스 정리 (car_paint.clean_paint_atlas).

bake_atlas가 만든 아틀라스는 옆·앞·뒤 사진의 색을 그대로 담고 있어 조명과 그림자가 면마다 다르고,
유리·등화·거울·그림자에서 묻은 픽셀이 얼룩과 찢긴 모양으로 남는다. 이 함수는 차체 도색 영역만 다시 만든다.

  1. 바탕: 밝은 무채색 한 값(BASE)으로 채운다 (게임이 baseColorFactor로 여러 색을 곱한다).
  2. 선: 원본 아틀라스에서 가는 어두운 선만 검은 모자 검출(회색 닫기 - 원본)로 뽑는다.
     Hough 직선 조각을 씨앗으로 삼아, 그 방향으로 검은 모자 능선을 추적해 실제 곡선을 따라가는
     이어진 선을 얻고 일정한 진하기로 다시 입힌다. 순백 채움(유리 다각형 채움) 경계, 어두운
     구멍(바퀴 자리) 가장자리, 색 있는 픽셀은 선에서 뺀다.
  3. 맨 아래와 바퀴 아치 둘레: 그리드(UV -> 3D)로 구한 위치로 부드럽게 어두워지고,
     그 구역 안에서는 선을 그리지 않는다.
  4. 자유 영역 (행 >= 0.75 x 2048, 열 >= 0.5 x 2048: 번호판·거울·손잡이 패치)은 건드리지 않는다.

아틀라스 UV 배치 (build_car.py와 같다):
  - 행 0..1535 (v < 0.75): 차체 옆면 띠. u는 차 길이 방향(z 앞->뒤), v는 단면 고리 둘레.
    그리드 grid (nst, LOOP+1, 3)를 bake_atlas와 같은 쌍선형 보간으로 펴면 텍셀의 3D 점이 나온다.
  - 행 1536..2047, 열 0..511: 앞 덮개, 열 512..1023: 뒤 덮개.
  - 행 1536..2047, 열 1024..2047: 자유 영역 (그대로 둔다).
"""
import cv2
import numpy as np
import shapely
from scipy import ndimage as ndi
from shapely.geometry import Polygon

import car_decals

BASE = np.array([0.88, 0.88, 0.88], dtype=np.float32)   # 밝은 무채색 (sRGB 약 224)
BODY_V = 0.75                 # 행 0..1535 = 옆면 띠 (build_car.BODY_V)
LOOP = 24                     # 단면 고리 점 수 (build_car.LOOP)
CAP_COLS = 1024               # 앞·뒤 덮개 열 수 (u < 0.5)
ARCH_SCALE = 1.08             # 바퀴 아치 원 배율 (build_car.ARCH_SCALE)
BOTTOM_FRAC = 0.10            # 맨 아래 부드러운 어둡게 띠 (높이 비율)
BOTTOM_DARK = 0.20            # 맨 아래에서 어두워지는 양 (1 - 0.20 = 0.80 배, 버스 옆 띠를 줄이려고 0.42에서 낮춤)
ARCH_FADE_M = 0.025          # 아치 반지름 바깥으로 부드럽게 풀리는 폭 (m, 2~3 cm)
ARCH_DARK = 0.85             # 아치 안쪽 밝기 배율
ARCH_RIM_M = 0.01            # 아치 테두리 선: 반지름 안팎 1 cm는 사진 원색을 그대로 둔다
PART_LUM = 0.45              # 부품: 도색보다 뚜렷하게 어두운 밝기 (Y < 0.45)
PART_SAT = 0.35              # 부품: 채도 (HSV S) 0.35 초과
PART_MIN_AREA = 0.0015       # 부품 최소 넓이 (m², 15 cm²)
PART_MARGIN_M = 0.01         # 부품 가장자리 1 cm는 원색 그대로 둔다
LINE_MIN_LEN_M = 0.20        # 남길 선: 길이 20 cm 이상이고
FRONT_SEAM_ZONE_M = 0.35     # 앞 모서리 (끝에서 35 cm)에서는 이음선을 긋지 않는다
LINE_STRAIGHT = 0.15         # 폭/길이 15% 이하인 거의 곧은 선만 남긴다
SIDE_LINE_MIN_M = 0.40       # 옆면 선: 문 틈·문 아래 몰딩은 길이 40 cm 이상
SIDE_LINE_VERT_DEG = 20.0    # 옆면 선: 세로 (문 틈)는 세로에서 20° 이내
SIDE_LINE_HORI_DEG = 70.0    # 옆면 선: 가로 (몰딩)는 세로에서 70° 이상 (가로에서 20° 이내)
LAMP_SAT = 0.50              # 방향지시등 등: 채도 0.5 초과 밝은 작은 덩어리
LAMP_MIN_AREA = 0.0001       # 등 최소 넓이 (m², 1 cm²)
RULE_KINDS = ("sedan", "hatchback", "suv")   # 부품 규칙을 쓰는 차종 (앞·옆 사진 영역만. 뒤는 고치기 전 상태)
REAR_ZONE_M = 0.70           # 뒤 끝에서 이 거리 안 (뒤 사진 영역)은 고치기 전 상태 그대로 둔다
REAR_FEATHER_M = 0.06        # 뒤 구역 경계를 섞는 반폭 (m). 경계 앞뒤로 이만큼 밝기를 잇는다 (hatchback_pillar_r.png 대각선 단차)
REAR_MATCH_M = 0.05          # 뒤 구역 밝기를 앞 바탕에 맞출 때 경계 앞·뒤 띠 폭 (m)
MIRROR_PAD_M = 0.05          # 사이드미러 다각형 둘레를 이만큼 넓힌 구역은 부품 규칙을 끄고 주변 도색으로 채운다
MIRROR_DISC_M = 0.25         # 앞 기둥 밑 모서리를 중심으로 이 반지름 안 (창·등 제외)도 주변 도색으로 채운다
FILL_BOX_M = {   # 차종별 주변 도색 채움 범위 목록 (z0, z1, y0, y1) m: 창·등 제외, 부품·선 보존 규칙을 끈다
    "sedan": [(0.4, 1.15, 0.85, 1.15),     # 앞 펜더 (미러 아래 검은 삼각형)
              (1.76, 2.0, 0.26, 0.42)],    # 앞 범퍼 아래 모서리 (앞바퀴와 안개등 사이)
    "hatchback": [(1.46, 1.68, 0.23, 0.46)],   # 앞 범퍼 아래 모서리 (앞바퀴와 안개등 사이)
}
STAIN_SAT = 0.35             # 승합차·버스·트럭: 채도 이하인 도색 텍셀의 색만 회색 (밝기 그대로)
PAINT_EVEN_RAD_M = 0.03     # 승합차·버스·트럭 도색 바탕 고르기: 중앙값 필터 반경 (m)
PAINT_DARK_LO = 0.45         # 중앙값이 이보다 어두운 곳 (큰 검은 부품)은 사진 그대로 둔다
PAINT_DARK_HI = 0.55         # 중앙값 0.45~0.55 사이는 부드럽게 섞는다
PAINT_BLOB_LUM = 0.72        # 고른 뒤 이보다 어두운 텍셀 덩어리를 흠 후보로 본다 (앞 기둥 밑 근처만)
PAINT_BLOB_AREA = 0.0015     # 흠 덩어리 넓이가 15 cm² 미만이면 바탕색으로 채운다
PAINT_BLOB_LEN = 0.12        # 덩어리의 가장 긴 변이 12 cm 미만이면 바탕색으로 채운다
PAINT_FRONT_M = 0.10         # 흠 채움 범위: 앞 기둥 밑 모서리의 z에서 뒤로 이만큼 (m)까지만. 뒤쪽 손잡이·주유구는 건드리지 않는다
PAINT_DARK_PATCH_M = {       # 차종별 (z0, z1, y0, y1) m 범위 안의 어두운 덩어리 (커서 흠 규칙에 안 걸리는 기둥·미러 밑 짙은 조각)는 바탕색으로 채운다
    "truck": [(3.12, 3.42, 2.12, 2.28),   # 앞 유리 기둥 위쪽 검은 조각
              (3.30, 3.60, 1.34, 1.68),   # 미러 밑 검은 덩어리
              (3.60, 3.80, 0.50, 0.85),   # 앞 범퍼 안개등 둘레의 유령 윤곽 (안개등은 앞면 덮개로 따로 그린다)
              (-3.47, -3.20, 0.82, 0.92)],  # 적재함 뒤 아래 검은 부스러기 (truck_box_r.png 적재함 뒤 아래 (505~560, 375~395) 자리, 3D y 0.84~0.90). 주황 표시등 (y 1.05~1.11)과 빨간 반사판은 밖이라 남는다
    "van": [(1.76, 1.90, 1.20, 1.36)],   # 헤드라이트 둘레 짧은 검은 긁힘 (van_fender_r.png 헤드라이트 위 대각 조각, 3D z 1.78~1.87 y 1.23~1.32). z 1.42 세로 선은 문 틈선이라 남긴다
}
PAINT_KEEP_BLOB_M = {        # 차종별 (z0, z1, y0, y1) m 범위: 흠 규칙을 적용하지 않는다 (진짜 부품인 보닛 워셔 노즐)
    "truck": [(3.50, 3.80, 1.30, 1.90)],
}
PAINT_LINE_M = {             # 차종별 옆면 세로 선 (z 중심, 폭, y0, y1) m: 명암 띠가 바뀌던 자리 (운전실과 짐칸 사이 틈)
    "truck": [(1.83, 0.0275, 0.15, 2.65)],   # y 2.65 위는 지붕 곡면이라 선을 끝낸다
}
PAINT_GRAY_PATCH_M = {       # 차종별 (z0, z1, y0, y1) m 범위 안의 회색 긁힘 (흠 규칙 PAINT_BLOB_LUM 0.72보다 밝은 0.82 아래)을 바탕색으로 채운다
    "truck": [(3.20, 3.40, 1.84, 2.18)],   # 앞 기둥 회색 긁힘 (truck_bumper_r.png 앞 기둥 위, 3D 자리 z 3.24~3.39, y 1.86~2.16). 유리는 창 구역 (skip)이라 건드리지 않는다
}
PAINT_GRAY_LUM = 0.82        # PAINT_GRAY_PATCH_M에서 채울 밝기 상한
PAINT_LINE_DARK = 0.45       # 옆면 세로 선 진하기 (바탕 밝기에서 이만큼 곱해 뺀다). 문 틈선 LINE_DARK보다 조금 진하다
SILL_KINDS = ("sedan", "hatchback")   # 맨 아래 가장자리 토막을 지우고 한 줄로 긋는 차종
SILL_BAND_M = 0.04           # 앞·뒤 아치 사이 문 아래 바닥 (sill, sedan y 0.218 m)에서 이 높이 (m) 안은 부품 검출에서 뺀다 (회색 토막: sedan_sill_r.png 아랫변, 사진 바닥 그림자가 부품으로 남은 것)
SILL_LINE_M = 0.012          # 앞·뒤 아치 사이 바닥에서 이 높이 (m)에 맨 아래 한 줄을 긋는다
SILL_LINE_W_M = 0.008        # 한 줄의 반폭 (m). 맨 아래 한 줄과 몰딩 한 줄에 같이 쓴다
MOLD_KINDS = ("suv",)        # 문 아래 몰딩을 한 줄로 잇는 차종
MOLD_Y_M = 0.47              # SUV 문 아래 몰딩 높이 (m). 사진 suv_side.png 문 아래 크롬 띠 (x 490~865, y 490 px), 아틀라스 이음선 조각 y 0.46~0.47
MOLD_BAND_M = 0.03           # 몰딩 조각을 지울 띠 반폭 (m)
ARCH_RIM_OFF_KINDS = ("suv",)   # 바퀴 아치 테두리 원색 선을 끈다: suv_fender_r.png 아치 위 회색 톱니선 (사진 아치 몰딩 자투리)
ARCH_OUT_M = 0.07            # ARCH_RIM_OFF_KINDS: 아치 바깥 이 거리 (m)까지 이음선을 긋지 않는다 (아치 몰딩의 밝은 띠에서 생긴 회색 선)
ARCH_TOP_BOX_M = {           # 차종별 [(z0, z1, y0, y1), ...] m: 바퀴 아치 위 곡선 이음선 (사진 아치 위 몰딩 자투리, suv_fender_r.png의 톱니 선)을 긋지 않는 구역. 검은 아치 테두리 (넓은 부품)는 남긴다
    "suv": [(1.05, 1.90, 0.78, 1.00),    # 앞 바퀴 위 (이음선 곡선 z 1.1~1.8, y 0.81~0.96; 문 틈선 z≈0.85 밖)
            (-1.95, -1.25, 0.78, 1.00)], # 뒤 바퀴 위 (이음선 곡선 z -1.9~-1.3, y 0.89~0.95)
}
LINE_DARK = 0.38              # 선 진하기 (바탕 밝기에서 이만큼 곱해 뺀다)
HOUGH_THRESH = 28             # Hough 투표 임계값
HOUGH_MIN_LEN = 36            # Hough 최소 직선 길이 (px)
HOUGH_MAX_GAP = 16            # Hough 끊김 허용 (px)
MIN_LINE_LEN = 80             # 다시 그릴 선의 최소 길이 (px)
TRACE_WIDTH = 12              # 능선 추적 탐색 반폭 (px)
TRACE_EXT = 110               # 씨앗 직선 양 끝으로 더 추적할 거리 (px)
TRACE_PENALTY = 0.05          # 추적 경로 꺾임 벌점
TRACE_SUPPORT = 0.035         # 선으로 볼 검은 모자 응답
LINE_DRAW_SCALE = 2           # 안티앨리스를 위한 그리기 배율
SIDE_MIRROR_ROW = 1408        # 오른쪽(+X) 옆면 행 r <-> 왼쪽(-X) 옆면 행 1408 - r (S_LEVELS 대응)
# 사진에서 윤곽이 흐릿해 자동 추출로 이어지지 않는 주유구는 위치를 읽어 둥근 사각형으로 다시 그린다.
# (x 중심, y 중심, 폭, 높이, 회전도). +X 옆면 기준 픽셀이고 -X 옆면에는 행을 뒤집어 그린다.
FUEL_FLAPS = {
    "sedan": (1730.0, 424.0, 76.0, 46.0, 0.0),
    "suv": (1714.0, 456.0, 54.0, 30.0, -10.0),
}


def _disk(r):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= r * r


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _line_evidence(region, suppress=None):
    """사진 색 영역 (h, w, 3)에서 가는 어두운 선 응답(검은 모자)과 씨앗 마스크를 돌려준다.
    suppress: True인 칸은 선 후보에서 뺀다 (바퀴 아치 둘레, 맨 아래 띠)."""
    lum = (region @ np.array([0.299, 0.587, 0.114], dtype=np.float32)).astype(np.float32)
    chroma = region.max(axis=2) - region.min(axis=2)
    bh = np.clip(ndi.grey_closing(lum, footprint=_disk(6)) - lum, 0.0, 1.0)
    med = ndi.median_filter(lum, size=11)
    fill = ndi.binary_dilation(lum > 0.985, structure=_disk(4))     # 순백 채움 경계 제외
    dark = ndi.binary_dilation(lum < 0.32, structure=_disk(8))      # 어두운 유리·구멍 가장자리 제외
    m1 = ndi.uniform_filter(lum, size=17)
    sd = np.sqrt(np.maximum(ndi.uniform_filter(lum * lum, size=17) - m1 * m1, 0.0))
    valid = (med > 0.42) & (chroma < 0.07) & ~fill & ~dark & (sd < 0.125)
    if suppress is not None:
        valid &= ~suppress
    ev = np.where(valid, np.clip(bh - 0.03, 0.0, None), 0.0).astype(np.float32)
    strong = (bh > 0.075) & valid
    lab, _ = ndi.label(strong)
    area = np.bincount(lab.ravel())
    strong &= area[lab] >= 12
    return ev, strong


def _hough_segments(strong):
    m = (strong.astype(np.uint8)) * 255
    lines = cv2.HoughLinesP(m, rho=1, theta=np.pi / 360, threshold=HOUGH_THRESH,
                            minLineLength=HOUGH_MIN_LEN, maxLineGap=HOUGH_MAX_GAP)
    if lines is None:
        return []
    return [tuple(float(v) for v in l[0]) for l in lines]


def _trace_line(ev, seg):
    """Hough 직선 조각을 씨앗으로 검은 모자 능선을 따라간다 (동적 계획법). 실제 선이 있는 구간만 남기고
    끊긴 곳은 벌점으로 부드럽게 이어 계속 따라간다. 반환: (k, 2) 픽셀 점 목록 또는 None."""
    x1, y1, x2, y2 = seg
    dx, dy = x2 - x1, y2 - y1
    h, w = ev.shape
    if abs(dx) >= abs(dy):
        p1, q1, p2, q2 = x1, y1, x2, y2
        pmax = w - 1; qmax = h - 1; p_axis = 0
    else:
        p1, q1, p2, q2 = y1, x1, y2, x2
        pmax = h - 1; qmax = w - 1; p_axis = 1
    if p2 < p1:
        p1, q1, p2, q2 = p2, q2, p1, q1
    if p2 - p1 < 1e-6:
        return None
    W = TRACE_WIDTH
    slope = (q2 - q1) / (p2 - p1)
    lo = int(np.floor(max(0.0, p1 - TRACE_EXT)))
    hi = int(np.ceil(min(float(pmax), p2 + TRACE_EXT)))
    ps = np.arange(lo, hi + 1)
    qpred = q1 + slope * (ps - p1)
    offs = np.arange(-W, W + 1)
    qs = np.rint(qpred[:, None] + offs[None, :]).astype(int)
    ok = (qs >= 0) & (qs <= qmax)
    qc = np.clip(qs, 0, qmax)
    if p_axis == 0:
        vals = ev[qc, ps[:, None]]
    else:
        vals = ev[ps[:, None], qc]
    vals = np.where(ok, vals, 0.0)
    n, m = vals.shape
    dp = np.full((n, m), -1e9, dtype=np.float64)
    back = np.zeros((n, m), dtype=np.int16)
    dp[0] = -vals[0]
    for i in range(1, n):
        best = dp[i - 1].copy()
        bsrc = np.arange(m, dtype=np.int16)
        for j in range(1, m):
            v = best[j - 1] + TRACE_PENALTY
            if v < best[j]:
                best[j] = v; bsrc[j] = bsrc[j - 1]
        for j in range(m - 2, -1, -1):
            v = best[j + 1] + TRACE_PENALTY
            if v < best[j]:
                best[j] = v; bsrc[j] = bsrc[j + 1]
        dp[i] = best - vals[i]
        back[i] = bsrc
    idx = int(np.argmin(dp[-1]))
    path = np.zeros(n, dtype=np.int32)
    for i in range(n - 1, -1, -1):
        path[i] = idx
        idx = back[i, idx]
    qpath = qpred + (path - W)
    qint = np.clip(np.rint(qpath).astype(int), 0, qmax)
    sup = np.zeros(n, dtype=bool)
    for dq in (-2, -1, 0, 1, 2):
        qq = np.clip(qint + dq, 0, qmax)
        sup |= (ev[qq, ps] if p_axis == 0 else ev[ps, qq]) > TRACE_SUPPORT
    nz = np.nonzero(sup)[0]
    if len(nz) == 0:
        return None
    a, b = nz[0], nz[-1] + 1
    if b - a < MIN_LINE_LEN:
        return None
    a = max(0, a - 2); b = min(n, b + 2)
    qq = ndi.gaussian_filter1d(qpath[a:b].astype(np.float64), 2.0, mode="nearest")
    pp = ps[a:b].astype(np.float64)
    if p_axis == 0:
        return np.stack([pp, qq], axis=1)
    return np.stack([qq, pp], axis=1)


def _extents(x, y):
    """점들 (x, y)를 주축·부축으로 나눈 펼침 (major, minor), m 단위."""
    pts = np.stack([np.asarray(x, np.float64), np.asarray(y, np.float64)], axis=1)
    c = pts - pts.mean(axis=0)
    _, v = np.linalg.eigh(c.T @ c)
    proj = c @ v
    return float(np.ptp(proj[:, 1])), float(np.ptp(proj[:, 0]))

def _side_line_ok(zy):
    """옆면 선 (z, y 좌표, m)이 문 틈 (세로 40 cm 이상) 또는 문 아래 몰딩 (가로 40 cm 이상)인지 본다."""
    if len(zy) < 2:
        return False
    c = zy - zy.mean(axis=0)
    _, v = np.linalg.eigh(c.T @ c)
    proj = c @ v
    major, minor = float(np.ptp(proj[:, 1])), float(np.ptp(proj[:, 0]))
    if major < SIDE_LINE_MIN_M or minor > LINE_STRAIGHT * major:
        return False
    axis = v[:, 1]
    ang = np.degrees(np.arctan2(abs(axis[0]), abs(axis[1])))   # 0 = 세로, 90 = 가로
    return ang <= SIDE_LINE_VERT_DEG or ang >= SIDE_LINE_HORI_DEG


def _is_long_straight(x, y):
    major, minor = _extents(x, y)
    return major >= LINE_MIN_LEN_M and minor <= LINE_STRAIGHT * major

def seam_alpha(region, pr, pc, suppress=None, zy=None):
    """영역에서 뽑은 이음선 중 길이 20 cm 이상이고 거의 곧은 것만 이어진 능선으로 다시 그린다.
    휘어진 선 (얼룩 경계, 등화 윤곽)은 버린다. pr·pc는 행·열 한 칸의 길이 (m). 0..1 안티앨리즈 알파 지도를 돌려준다."""
    ev, strong = _line_evidence(region, suppress)
    h, w = region.shape[:2]
    canvas = np.zeros((h * LINE_DRAW_SCALE, w * LINE_DRAW_SCALE), dtype=np.uint8)
    for seg in _hough_segments(strong):
        if np.hypot(seg[2] - seg[0], seg[3] - seg[1]) < HOUGH_MIN_LEN * 0.8:
            continue
        path = _trace_line(ev, seg)
        if path is None:
            continue
        if zy is None:
            if not _is_long_straight(path[:, 0] * pc, path[:, 1] * pr):
                continue
        else:
            rr = np.clip(np.rint(path[:, 1]).astype(int), 0, zy.shape[0] - 1)
            cc = np.clip(np.rint(path[:, 0]).astype(int), 0, zy.shape[1] - 1)
            if not _side_line_ok(zy[rr, cc]):
                continue
        pts = np.round(path * LINE_DRAW_SCALE).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], False, 255, thickness=3, lineType=cv2.LINE_AA)
    return cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

def _part_mask(region, area, pr, pc, excl=None, zy=None, excl_small=None):
    """사진 색 영역에서 부품을 찾는다. 도색보다 뚜렷하게 어둡거나 (Y < PART_LUM) 채도가 높은 (S > PART_SAT) 덩어리 가운데
    넓이 PART_MIN_AREA 이상인 것, 또는 길이 20 cm 이상의 거의 곧은 가는 선이다. excl은 찾지 않을 구역 (바퀴 둘레).
    area는 텍셀 넓이 (m²), pr·pc는 행·열 한 칸의 길이 (m)."""
    lum = region @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    mx = region.max(axis=2)
    mn = region.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    cand = (lum < PART_LUM) | (sat > PART_SAT)
    if excl is not None:
        cand &= ~excl
    keep = np.zeros(cand.shape, dtype=bool)
    lab, n = ndi.label(cand, structure=np.ones((3, 3), dtype=bool))
    if n == 0:
        return keep
    flat = lab.ravel()
    counts = np.bincount(flat, minlength=n + 1)
    areas = np.bincount(flat, weights=area.ravel(), minlength=n + 1)
    big = areas >= PART_MIN_AREA
    big[0] = False
    keep |= big[lab]
    small = (~big) & (counts >= 30)
    small[0] = False
    order = np.argsort(flat, kind="stable")
    starts = np.concatenate([[0], np.cumsum(counts)])
    w = cand.shape[1]
    for l in np.nonzero(small)[0]:
        idx = order[starts[l]:starts[l + 1]]
        r, c = np.divmod(idx, w)
        if excl_small is not None and excl_small[r, c].any():
            continue
        ok = _side_line_ok(zy[r, c]) if zy is not None else _is_long_straight(c * pc, r * pr)
        if ok:
            keep[r, c] = True
    return keep

def _margin(keep, pr, pc):
    """부품 밖으로 PART_MARGIN_M (1 cm) 안쪽까지 포함한 마스크."""
    if not keep.any():
        return keep
    d = ndi.distance_transform_edt(~keep, sampling=(pr, pc))
    return keep | (d <= PART_MARGIN_M)

def _rounded_rect_points(cx, cy, w, h, angle_deg, radius_frac=0.32, per_corner=10):
    """모서리가 둥근 사각형 둘레 점 (k, 2)."""
    r = min(w, h) * radius_frac
    hx, hy = w / 2.0 - r, h / 2.0 - r
    pts = []
    corners = [(hx, hy, 0.0), (-hx, hy, 90.0), (-hx, -hy, 180.0), (hx, -hy, 270.0)]
    for ox, oy, a0 in corners:
        for k in range(per_corner + 1):
            a = np.radians(a0 + 90.0 * k / per_corner)
            pts.append((ox + r * np.cos(a), oy + r * np.sin(a)))
    pts = np.asarray(pts, dtype=np.float64)
    a = np.radians(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = pts @ R.T
    pts[:, 0] += cx
    pts[:, 1] += cy
    return pts


def _shape_alpha(h, w, polylines, scale=LINE_DRAW_SCALE):
    """폴리라인 목록을 안티앨리즈 선으로 그려 0..1 알파 지도를 돌려준다."""
    canvas = np.zeros((h * scale, w * scale), dtype=np.uint8)
    for pts in polylines:
        p = np.round(np.asarray(pts, dtype=np.float64) * scale).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [p], False, 255, thickness=3, lineType=cv2.LINE_AA)
    return cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def _side_positions(grid, rows, size):
    """옆면 띠 텍셀 (rows, size)의 3D 점. bake_atlas와 같은 UV -> 그리드 쌍선형 보간이다."""
    nst = grid.shape[0]
    loop = grid.shape[1] - 1
    px, py = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(rows, dtype=np.float32))
    u = (px + 0.5) / size
    v = (py + 0.5) / size
    fi = np.clip(u * (nst - 1), 0, nst - 1 - 1e-6)
    fj = np.clip(v / BODY_V * loop, 0, loop - 1e-6)
    i0 = np.floor(fi).astype(np.int32); ti = (fi - i0)[..., None]
    j0 = np.floor(fj).astype(np.int32); tj = (fj - j0)[..., None]
    g = np.asarray(grid, dtype=np.float32)
    return (g[i0, j0] * (1 - ti) * (1 - tj) + g[i0 + 1, j0] * ti * (1 - tj)
            + g[i0, j0 + 1] * (1 - ti) * tj + g[i0 + 1, j0 + 1] * ti * tj)


def _cap_y(rows, size, height):
    """앞·뒤 덮개 행의 모델 y (m). 덮개는 v >= BODY_V~1을 y = H..0으로 선형 대응한다."""
    r = np.arange(rows, dtype=np.float32) + 0.5
    v = r / size
    return height * (1.0 - (v - BODY_V) / (1.0 - BODY_V))


def _texel_size(P, rows):
    """옆면 띠 한 텍셀의 길이 (m): (스테이션 방향 pc, 단면 고리 방향 pr)."""
    pc = float(np.nanmedian(np.linalg.norm(np.gradient(P[:rows], axis=1), axis=-1)))
    pr = float(np.nanmedian(np.linalg.norm(np.gradient(P[:rows], axis=0), axis=-1)))
    return pc, pr


def _fill_front_blobs(img, P, rows, zm, keep=()):
    """승합차·버스·트럭: 앞 기둥 밑 근처의 작은 어두운 덩어리 (흠 토막·얼룩 점)를 바탕색으로 채운다.
    덩어리 넓이가 PAINT_BLOB_AREA 미만이거나 가장 긴 변이 PAINT_BLOB_LEN 미만이면 흠으로 본다.
    창·등 (zm['skip'])과 앞 기둥 밑 모서리의 z에서 PAINT_FRONT_M 넘게 뒤쪽은 건드리지 않는다 (손잡이, 주유구, 표시등 보존).
    keep: (z0, z1, y0, y1) 범위는 흠 규칙을 적용하지 않는다 (진짜 부품).
    img: 고른 뒤의 아틀라스 (원자리에서 고친다), P: 텍셀 3D 위치, zm: side_zone_masks 결과."""
    if zm["base"] is None:
        return
    pc, pr = _texel_size(P, rows)
    band = img[:rows]
    lum = band @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    z, y = P[:rows, :, 2], P[:rows, :, 1]
    zone = (z >= zm["base"][0] - PAINT_FRONT_M) & ~zm["skip"][:rows]
    for z0, z1, y0, y1 in keep:
        zone &= ~((z >= z0) & (z <= z1) & (y >= y0) & (y <= y1))
    lab, _ = ndi.label(zone & (lum < PAINT_BLOB_LUM), structure=np.ones((3, 3), dtype=bool))
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        comp = lab[sl] == i
        area = float(comp.sum()) * pc * pr
        length = max((sl[0].stop - sl[0].start) * pr, (sl[1].stop - sl[1].start) * pc)
        if area < PAINT_BLOB_AREA or length < PAINT_BLOB_LEN:
            band[sl][comp] = BASE


def _fill_dark_patches(img, P, rows, zm, boxes, lum_max=PAINT_BLOB_LUM):
    """boxes의 (z, y) 범위 안에서 lum_max (기본 PAINT_BLOB_LUM)보다 어두운 텍셀을 바탕색으로 채운다. 창·등 (zm['skip'])은 건드리지 않는다.
    img: 고른 뒤의 아틀라스 (원자리에서 고친다), P: 텍셀 3D 위치, zm: side_zone_masks 결과."""
    band = img[:rows]
    lum = band @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    z, y = P[:rows, :, 2], P[:rows, :, 1]
    for z0, z1, y0, y1 in boxes:
        sel = (z >= z0) & (z <= z1) & (y >= y0) & (y <= y1) & ~zm["skip"][:rows] & (lum < lum_max)
        band[sel] = BASE


def _draw_side_lines(img, P, rows, zm, lines):
    """옆면 띠에 세로 선을 긋는다 (z 중심 zc, 폭 w, y0~y1). 옆 벽 텍셀 중 창·등 밖만 PAINT_LINE_DARK만큼 어둡게 한다.
    img: 고른 뒤의 아틀라스 (원자리에서 고친다), P: 텍셀 3D 위치, zm: side_zone_masks 결과."""
    band = img[:rows]
    z, y, x = P[:rows, :, 2], P[:rows, :, 1], P[:rows, :, 0]
    side = np.abs(x) >= 0.75 * float(np.abs(x).max())
    for zc, w, y0, y1 in lines:
        sel = side & (np.abs(z - zc) <= 0.5 * w) & (y >= y0) & (y <= y1) & ~zm["skip"][:rows]
        band[sel] *= (1.0 - PAINT_LINE_DARK)


def _even_paint(img, P, rows, target=BASE[0], rad=PAINT_EVEN_RAD_M, lo=PAINT_DARK_LO, hi=PAINT_DARK_HI):
    """옆면 띠 도색 바탕을 한 밝기로 고른다. 텍셀 밝기를 반경 rad (m) 중앙값 필터 값으로 나눈 비율 (1 넘으면 1)에 target을 곱한다.
    중앙값 필터 값이 lo 미만인 어두운 곳 (큰 검은 부품)은 사진 그대로 두고, lo~hi 사이는 부드럽게 섞는다.
    부품 규칙은 쓰지 않는다. img: (S, S, 3) sRGB, P: 텍셀 3D 위치."""
    pc, pr = _texel_size(P, rows)
    hc = max(1, int(round(rad / pc)))
    hr = max(1, int(round(rad / pr)))
    out = img.copy()
    band = out[:rows]
    lum = band @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    med = ndi.median_filter(lum, size=(2 * hr + 1, 2 * hc + 1), mode="nearest")
    ratio = np.minimum(1.0, lum / np.maximum(med, 1e-4))
    t = np.clip((med - lo) / (hi - lo), 0.0, 1.0)
    w = t * t * (3.0 - 2.0 * t)
    tgt = w * target * ratio + (1.0 - w) * lum
    scale = (tgt / np.maximum(lum, 1e-4))[..., None]
    band[...] = np.clip(band * scale, 0.0, 1.0)
    return out


def _stain_only(base, rows):
    """승합차·버스·트럭: 밝기는 그대로 두고 채도 STAIN_SAT 이하인 도색 텍셀의 색만 회색 (Y)으로 바꾼다.
    자유 영역과 채도 높은 등·반사판은 건드리지 않는다."""
    out = np.array(base, dtype=np.float32)
    mask = np.zeros(out.shape[:2], dtype=bool)
    mask[:rows] = True
    mask[rows:, :CAP_COLS] = True
    lum = out @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    mx = out.max(axis=2)
    mn = out.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    gray = mask & (sat <= STAIN_SAT)
    out[gray] = lum[gray][:, None]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def side_zone_masks(P, zones):
    """옆 사진 다각형 (차체 z, y 좌표, m)으로 구역 마스크를 만든다. P: 옆면 띠 텍셀의 3D 위치 (rows, size, 3).
    zones: {"windows": {"front_window": (n,2), "rear_window": ..., "quarter_window": ...}, "lamps": [(n,2), ...], "mirror": [(n,2), ...], "fill_box": (z0, z1, y0, y1) 또는 None}
    반환: fill (주변 도색으로 채울 곳: 사이드미러 둘레, 앞 기둥 밑 25 cm, fill_box 범위; 창·등 제외), skip (창·등), base (앞 기둥 밑 모서리 (z, y))."""
    z, y, x = P[..., 2], P[..., 1], P[..., 0]
    shape = z.shape
    side = np.abs(x) >= 0.75 * float(np.abs(x).max())    # 옆 벽 텍셀 (지붕 가장자리 제외)
    def inside(geom, mask):
        out = np.zeros(shape, dtype=bool)
        idx = np.nonzero(mask)
        if len(idx[0]):
            out[idx] = shapely.contains_xy(geom, z[idx], y[idx])
        return out
    wins = zones.get("windows", {})
    win_geoms = [Polygon(p).buffer(0) for p in wins.values()]
    lamp_geoms = [Polygon(p).buffer(0) for p in zones.get("lamps", [])]
    out_geom = shapely.union_all(win_geoms + lamp_geoms) if (win_geoms or lamp_geoms) else None
    skip = inside(out_geom, side) if out_geom is not None else np.zeros(shape, dtype=bool)   # 창·등 (부품 규칙으로도 채우지 않는다)
    fw = wins.get("front_window")
    base = None
    if fw is not None:
        # 앞 기둥 밑 모서리: 앞 창의 아래쪽 절반 꼭짓점 가운데 가장 앞 (z 최대)
        ym = 0.5 * (fw[:, 1].min() + fw[:, 1].max())
        low = fw[fw[:, 1] <= ym]
        tip = low[np.argmax(low[:, 0])]
        base = (float(tip[0]), float(tip[1]))
    fill = np.zeros(shape, dtype=bool)
    if base is not None:
        d2 = (z - base[0]) ** 2 + (y - base[1]) ** 2
        fill |= side & (d2 <= MIRROR_DISC_M ** 2)
    for m in zones.get("mirror", []):
        fill |= inside(Polygon(m).buffer(MIRROR_PAD_M), side)
    for z0, z1, y0, y1 in zones.get("fill_boxes", []):
        fill |= side & (z >= z0) & (z <= z1) & (y >= y0) & (y <= y1)
    fill &= ~skip
    return {"fill": fill, "skip": skip, "base": base}


def clean_paint_atlas(atlas, body_mask, grid, arch, kind=None, side_zones=None):
    """도색 아틀라스를 정리한 새 배열을 돌려준다 (입력 atlas는 바꾸지 않는다).
    atlas: (S, S, 3) 0..1 float (sRGB 인코딩 그대로), body_mask: True인 행 (v < BODY_V) (쓰지 않는다),
    grid: 차체 단면 그리드 (nst, LOOP+1, 3) m, arch: [(z, y, r), ...] 바퀴 아치 중심과 바퀴 반지름 (m),
    kind: 차종 이름 (부품 규칙 차종인지, 주유구 표를 고를 때 쓴다).
    side_zones: 옆 사진 다각형 (side_zone_masks 참고). 없으면 B필러·미러 구역을 만들지 않는다."""
    src = np.asarray(atlas, dtype=np.float32)
    size = src.shape[0]
    rows = int(round(BODY_V * size))               # 1536
    before = car_decals.soften_dark(src, body_mask)   # 고치기 전 상태 (넓은 어두운 면만 올린 아틀라스)
    if kind not in RULE_KINDS:
        P0 = _side_positions(np.asarray(grid, dtype=np.float32), rows, size)
        evened = _even_paint(before, P0, rows)
        zm = side_zone_masks(P0, side_zones or {})
        _fill_front_blobs(evened, P0, rows, zm, PAINT_KEEP_BLOB_M.get(kind, []))
        _fill_dark_patches(evened, P0, rows, zm, PAINT_DARK_PATCH_M.get(kind, []))
        _fill_dark_patches(evened, P0, rows, zm, PAINT_GRAY_PATCH_M.get(kind, []), lum_max=PAINT_GRAY_LUM)
        _draw_side_lines(evened, P0, rows, zm, PAINT_LINE_M.get(kind, []))
        return _stain_only(evened, rows)
    g = np.asarray(grid, dtype=np.float32)
    ys_all = g[..., 1]
    h_est = float(ys_all.max())                     # 지붕 높이 (m)
    y_min = float(ys_all.min())
    w_est = float(g[..., 0].max() - g[..., 0].min())  # 차 폭 (m)

    out = src.copy()
    keep = np.zeros((size, size), dtype=bool)       # True: 사진 원색을 그대로 둔다 (부품, 아치 테두리)
    # 한 칸의 실제 길이 (m): 옆면 띠는 그리드에서, 덮개는 높이·폭을 덮개 열·행 수로 나눈다
    P = _side_positions(g, rows, size)              # (rows, size, 3)
    y, z = P[..., 1], P[..., 2]
    zm = side_zone_masks(P, side_zones or {})
    mir = zm["fill"]   # 주변 도색 구역: 부품 규칙과 선 보존 규칙을 끈다
    dpc = np.gradient(P, axis=1)
    dpr = np.gradient(P, axis=0)
    pc_b = float(np.median(np.linalg.norm(dpc, axis=-1)))
    pr_b = float(np.median(np.linalg.norm(dpr, axis=-1)))
    area_b = np.linalg.norm(np.cross(dpc, dpr), axis=-1).astype(np.float32)
    pr_c = h_est / (size - rows)
    pc_c = w_est / (CAP_COLS // 2)
    # ---- 1. 옆면 띠: 바탕 + 맨 아래 부드러운 어둡게 + 바퀴 아치 감쇠 ----
    s_hi = np.clip((y - y_min) / max(h_est - y_min, 1e-6), 0.0, 1.0)
    f_bottom = 1.0 - BOTTOM_DARK * (1.0 - _smoothstep(s_hi / BOTTOM_FRAC)) ** 1.2
    f_arch = np.ones((rows, size), dtype=np.float32)
    arch_zone = np.zeros((rows, size), dtype=bool)  # 부품·선을 찾지 않을 구역
    arch_out = np.zeros((rows, size), dtype=bool)   # 아치 바깥 ARCH_OUT_M까지 (ARCH_RIM_OFF_KINDS는 이 띠의 이음선도 뺀다)
    for zc, yc, r in arch:
        rr = ARCH_SCALE * float(r)
        dist = np.sqrt((y - float(yc)) ** 2 + (z - float(zc)) ** 2)
        t = np.clip((dist - rr) / ARCH_FADE_M, 0.0, 1.0)
        fa = ARCH_DARK + (1.0 - ARCH_DARK) * _smoothstep(t)
        f_arch = np.minimum(f_arch, fa)
        arch_zone |= dist < rr + ARCH_FADE_M
        arch_out |= dist < rr + ARCH_OUT_M
        if kind not in ARCH_RIM_OFF_KINDS:
            keep[:rows] |= np.abs(dist - rr) <= ARCH_RIM_M   # 아치 테두리 선은 원색
    fade = f_bottom * f_arch
    out[:rows] = BASE[None, None, :] * fade[..., None]
    # ---- 2. 앞·뒤 덮개: 바탕 + 맨 아래 부드러운 어둡게 ----
    ycap = _cap_y(size - rows, size, h_est)[:, None]
    f_cap = 1.0 - BOTTOM_DARK * (1.0 - _smoothstep((ycap / h_est) / BOTTOM_FRAC)) ** 1.2
    out[rows:, :CAP_COLS] = BASE[None, None, :] * f_cap[..., None]
    # ---- 3. 부품 보존: 어둡거나 채도 높은 큰 덩어리와 곧은 긴 선은 원색으로 둔다 (가장자리 1 cm 포함) ----
    zy_b = np.stack([z, y], axis=-1)                # 옆면 선은 실제 차체 좌표 (z, y)로 본다
    side_b = np.abs(P[..., 0]) >= 0.75 * float(np.abs(P[..., 0]).max())   # 옆 벽 텍셀
    # 앞·뒤 아치 사이 옆면: 가로 한 줄을 긋는 구역 (sedan·hatchback은 문 아래 바닥, suv는 문 아래 몰딩)
    zc_lo, zc_hi = min(a[0] for a in arch), max(a[0] for a in arch)
    between = side_b & (z >= zc_lo) & (z <= zc_hi) & ~arch_zone
    hl_zone = np.zeros((rows, size), dtype=bool)   # 부품 검출과 이음선을 뺄 띠 (토막·끊긴 몰딩 조각)
    hl_y = None                                     # 한 줄의 높이 (m)
    if kind in SILL_KINDS:
        # 문 아래 바닥 높이 (y_sill)를 기준으로 맨 아래 띠와 한 줄을 정한다 (차체 맨 아래 y_min은 바퀴 둘레라 더 낮다)
        # y_sill: z 5 cm 칸마다 가장 낮은 점의 중앙값 (아치 끝의 낮은 바퀴 둘레 한두 칸에 흔들리지 않게)
        zk = np.round(z[between] / 0.05).astype(np.int64)
        zk = zk - zk.min() + 1
        col_min = ndi.minimum(y[between], labels=zk, index=np.unique(zk))
        y_sill = float(np.median(col_min))
        hl_y = y_sill + SILL_LINE_M
        hl_zone = y < y_sill + SILL_BAND_M
    elif kind in MOLD_KINDS:
        hl_y = MOLD_Y_M
        hl_zone = between & (np.abs(y - MOLD_Y_M) <= MOLD_BAND_M)
    arch_extra = arch_out if kind in ARCH_RIM_OFF_KINDS else None   # 아치 바깥 띠의 가는 선 부품 (곡선 회색 톱니선)은 원색으로 두지 않는다. 검은 아치 테두리는 넓어서 남긴다
    keep[:rows] |= _part_mask(src[:rows], area_b, pr_b, pc_b, excl=arch_zone | mir | hl_zone, zy=zy_b, excl_small=arch_extra)
    # 방향지시등: 채도 높은 밝은 작은 덩어리 (1 cm² 이상)는 사진 색 그대로 둔다
    b_lum = src[:rows] @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    b_mx = src[:rows].max(axis=2)
    b_sat = (b_mx - src[:rows].min(axis=2)) / np.maximum(b_mx, 1e-6)
    lamp = (b_sat > LAMP_SAT) & (b_lum > 0.30)
    lab_l, n_l = ndi.label(lamp, structure=np.ones((3, 3), dtype=bool))
    if n_l:
        l_area = np.bincount(lab_l.ravel(), weights=area_b.ravel(), minlength=n_l + 1)
        l_keep = l_area >= LAMP_MIN_AREA
        l_keep[0] = False
        keep[:rows] |= l_keep[lab_l]
    half = CAP_COLS // 2
    area_c = np.full((size - rows, half), pr_c * pc_c, dtype=np.float32)
    for c0 in (0, half):
        sl = np.s_[rows:, c0:c0 + half]
        keep[sl] |= _part_mask(src[sl], area_c, pr_c, pc_c)
    keep[:rows] = _margin(keep[:rows], pr_b, pc_b) & ~mir
    for c0 in (0, half):
        sl = np.s_[rows:, c0:c0 + half]
        keep[sl] = _margin(keep[sl], pr_c, pc_c)
    # ---- 4. 이음선: 곧고 긴 것만 다시 입힌다 (얼룩 경계 같은 휘어진 선은 버린다) ----
    front_zone = z > (float(z.max()) - FRONT_SEAM_ZONE_M)   # 앞 모서리: 얼룩 경계가 선으로 남던 곳, 선을 긋지 않는다
    side_sup = arch_zone | (s_hi < BOTTOM_FRAC * 0.75) | front_zone | mir
    if kind in ARCH_RIM_OFF_KINDS:
        side_sup |= arch_out   # 아치 바깥 띠의 회색 선 (아치 몰딩 자투리)도 긋지 않는다
    for z0, z1, y0, y1 in ARCH_TOP_BOX_M.get(kind, []):
        side_sup |= side_b & (z >= z0) & (z <= z1) & (y >= y0) & (y <= y1)
    alpha = np.zeros((size, size), dtype=np.float32)
    alpha[:rows] = seam_alpha(src[:rows], pr_b, pc_b, side_sup, zy=zy_b)
    alpha[:rows][mir] = 0.0
    alpha[:rows][hl_zone] = 0.0   # 한 줄 구역의 끊긴 이음선 조각은 아래에서 긋는 한 줄로 대신한다
    flap = FUEL_FLAPS.get(kind)
    if flap is not None:
        cx, cy, w, h, ang = flap
        poly_r = _rounded_rect_points(cx, cy, w, h, ang)
        poly_l = poly_r.copy()
        poly_l[:, 1] = SIDE_MIRROR_ROW - poly_l[:, 1]
        alpha[:rows] = np.maximum(alpha[:rows], _shape_alpha(rows, size, [poly_r, poly_l]))
    cap_sup = np.broadcast_to(ycap < BOTTOM_FRAC * 0.75 * h_est, (size - rows, CAP_COLS)).copy()
    cap_sup[:, :CAP_COLS // 2] = True   # 앞 덮개에는 선을 긋지 않는다 (보닛 틈선은 옆면 띠에 있다)
    alpha[rows:, :CAP_COLS] = seam_alpha(src[rows:, :CAP_COLS], pr_c, pc_c, cap_sup)
    out = out * (1.0 - LINE_DARK * alpha[..., None])
    if hl_y is not None:
        # 가로 한 줄: 앞·뒤 아치 사이 옆면에 가는 선 하나 (토막을 지운 자리, 끊긴 몰딩 조각을 잇는 자리)
        hline = between & ~mir & (np.abs(y - hl_y) <= SILL_LINE_W_M)
        out[:rows] *= 1.0 - LINE_DARK * hline[..., None]
    out = np.where(keep[..., None], src, out)
    # ---- 5. 뒤: 고치기 전 상태 (뒤 끝 REAR_ZONE_M 옆면 띠는 밝기를 맞춰 경계에서 섞고, 뒤 덮개는 그대로) ----
    # 뒤 구역 경계 (옆 사진 뒤쪽 어둡고 밝은 띠 vs 앞 바탕 단차, hatchback_side_r.png 뒷바퀴 뒤 회색 네모): 뒤 쪽 밝기를 앞 바탕에 맞추고 REAR_FEATHER_M 폭으로 섞는다
    zb = float(z.min()) + REAR_ZONE_M
    lum_o =out[:rows] @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    lum_b = before[:rows] @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    ref_f = side_b & ~arch_zone & (z >= zb) & (z < zb + REAR_MATCH_M)   # 바퀴 아치 어둡게 한 곳은 기준에서 뺀다
    ref_r = side_b & ~arch_zone & (z < zb) & (z >= zb - REAR_MATCH_M)
    gain = (float(np.median(lum_o[ref_f])) / max(float(np.median(lum_b[ref_r])), 1e-4)) if ref_f.any() and ref_r.any() else 1.0
    rear_val = np.clip(before[:rows] * gain, 0.0, 1.0)
    t = np.clip((z - (zb - REAR_FEATHER_M)) / (2.0 * REAR_FEATHER_M), 0.0, 1.0)[..., None]
    blend = (z < zb + REAR_FEATHER_M)[..., None]
    out[:rows] = np.where(blend, out[:rows] * t + rear_val * (1.0 - t), out[:rows])
    half = CAP_COLS // 2
    out[rows:, half:CAP_COLS] = src[rows:, half:CAP_COLS]
    # ---- 6. 자유 영역은 원본 유지 ----
    out[rows:, CAP_COLS:] = src[rows:, CAP_COLS:]
    return np.clip(out, 0.0, 1.0).astype(np.float32)
