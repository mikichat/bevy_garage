# 차 원거리 모델 (_far)을 만든다: 닫힌 차체 껍데기를 줄이고, 근거리 차를 다섯 방향에서 구운 텍스처 한 장을 입힌다
"""차 원거리 모델 생성 (텍스처 굽기 방식).

예: python tools/npc_3d/build_car_far.py --src-dir assets/npc --out-dir assets/npc --shell-dir <작업 루트>/vehicles

입력:
  --src-dir    car_<차종>.glb (근거리). 차체 삼각형의 재질·텍스처·정점 색을 읽어 텍스처를 굽는다. 바퀴 메시를 쓴다.
  --shell-dir  <차종>/<차종>_shell.npz. build_car.py가 아치·덮개를 자르기 전에 쓴 닫힌 차체 껍데기 (정점 공유).
출력: car_<차종>_far.glb. 노드 구조는 근거리와 같다 (car_body, 바퀴 노드).
  car_body_mesh: car_paint 한 재질 (512x512 JPEG 텍스처 한 장, 게임이 차 색을 곱한다).
    껍데기를 SHELL_FACES 면으로 줄인 것과 껍데기 밖 부품 (거울 등)을 평면 투영으로 입힌다.
    투영 방향은 면 법선과 가장 가까운 앞·뒤·왼쪽·오른쪽·위 다섯 가지다. 칸마다 근거리를 직교 투영해 구운 그림이다.
    아래면은 어두운 텍셀 한 점을 가리킨다. 유리·등화 색은 텍스처에 들어 있다.
  car_light_rear, car_light_front, car_signal_l, car_signal_r: 렌즈마다 외곽 사각형 (텍스처 없음, 껍데기 위 1 cm).
  wheel_*_mesh: 바퀴마다 10각 원통 (car_trim, 정점 색).
  모든 프리미티브는 정점 속성 4개 (POSITION, NORMAL, TEXCOORD_0, COLOR_0)를 가진다. 속성 수가 다르면 게임에서 덩어리로 깨진다.
검사 (빌드 끝): 근거리 차체와 원거리 차체를 같은 방향에서 찍어 평균 밝기 차이 (다섯 방향, BRIGHT_TOL 이하),
  구멍 면적 (HOLE_EXTRA_M2 이하), 앞·옆·위 실루엣 넓이 (SIL_TOL 이하), 프리미티브 속성 수 (하나만 있어야 함)를 본다.
  실패하면 종료 코드 1로 끝난다.
"""
import argparse
import io
import os
import sys

import numpy as np
import fast_simplification
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from glb_reader import Glb, global_matrices  # noqa: E402
from glb_writer import GlbBuilder, make_primitive  # noqa: E402

CAR_KINDS = ["sedan", "hatchback", "suv", "bus", "truck", "van"]
SHELL_FACES = 760        # 껍데기 목표 면 수. 차체 전체 (껍데기 + 부품)는 600~900 면 안에 든다
PART_TRIS = 100          # 껍데기 밖 부품 (거울 등)의 목표 면 수
PART_DIST_M = 0.015      # 껍데기 표면에서 이보다 멀리 떨어진 차체 삼각형은 부품이다
LIGHT_OFFSET_M = 0.01    # 번호판 사각형을 껍데기 바깥으로 띄우는 거리
LIGHT_TOL_M = 0.015     # 등이 차체 앞면보다 이 깊이 안쪽이면 보이는 것으로 본다
LIGHT_LIFT_M = 0.008    # 등 면 (껍데기 면 복사)을 법선 방향으로 띄우는 거리
BODY_LIGHT_RGB = 0.25   # 차체 텍스처에서 등 자리 색 (sRGB, 어두운 회색)
PLATE_VIEWS = {"sedan": (0, 180), "hatchback": (0, 180), "suv": (0,), "van": (0,), "bus": (0, 180), "truck": (180,)}   # 번호판 다각형이 있는 뷰 (0 앞, 180 뒤)
PLATE_BRIGHT = 0.35     # 번호판 텍셀 밝기 하한 (sRGB 평균)
PLATE_X_MAX = 0.2       # 번호판 중심의 |x| 상한 (m)
TRIM_RGB = np.array([0xF2, 0xF2, 0xF2]) / 255.0   # car_lights.rs TRIM_COLOR (sRGB): 게임이 텍스처 있는 car_trim에 곱한다
WHEEL_SEGS = 10          # 바퀴 원통의 분할 수
ATLAS = 512              # 텍스처 한 변 (픽셀)
CELL = 170               # 방향 한 칸 (픽셀). 3열 x 2행, 여섯째 칸은 아래면 (어두운 색)
MARGIN = 2               # 칸 가장자리 여백 (픽셀)
JPEG_MAX_BYTES = 80 * 1024
JPEG_QUALITY = (90, 85, 80, 75, 70)
DARK = 0.12              # 가려진 픽셀과 아래면 칸의 어두운 색 (sRGB 0~1)
BG = np.array([0.92, 0.92, 0.94])    # 검사 렌더의 배경색
GLASS_TINT_LIN = np.array([0.28, 0.30, 0.32])   # 유리 텍셀 = 근거리 텍셀 x 틴트 (선형). 근거리 유리를 어둡게 보이게 한다
BRIGHT_TOL = 0.08        # 다섯 방향마다 근거리·원거리 평균 밝기 차 허용치
HOLE_EXTRA_M2 = 0.03     # 방향마다 원거리 구멍 면적은 근거리 구멍 면적 + 이 값 (m2) 이하
SIL_TOL = 0.05           # 실루엣 넓이 허용 차이 (근거리 대비)
RES_M = 0.01             # 실루엣 래스터 한 칸 (m)
RENDER_PX = 256          # 검사 렌더 한 변 (픽셀)
VIEW_AXES = {"front": (0, 1), "side": (2, 1), "top": (0, 2)}   # 앞: x·y, 옆: z·y, 위: x·z
# (방위각, 고도) 도. 앞은 +Z, 왼쪽은 +X (왼쪽에서 보면 차의 앞이 화면 왼쪽)
VIEWS = [(0, 0), (180, 0), (90, 0), (270, 0), (0, 90), (0, -90), (45, 25), (135, 25), (225, 25), (315, 25)]
CHECK_DIRS = ["front", "back", "left", "right", "top"]    # 구운 방향 = 밝기 검사 방향
DIR_AZEL = {"front": (0, 0), "back": (180, 0), "left": (90, 0), "right": (270, 0), "top": (0, 90), "bottom": (0, -90)}
CELL_RC = {"front": (0, 0), "back": (1, 0), "left": (2, 0), "right": (0, 1), "top": (1, 1)}   # (열, 행)
DIR_ORDER = ["front", "back", "left", "right", "top", "bottom"]
LIGHT_NAMES = ["car_light_rear", "car_light_front", "car_signal_l", "car_signal_r"]
CAT_PAINT = "paint"


def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def texture_of(g, mat):
    """재질의 기본색 텍스처 (uint8 RGB, 원본 값 그대로). 없으면 None. 이미지마다 한 번만 디코드한다."""
    tex = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture")
    if tex is None:
        return None
    src = g.gltf["textures"][tex["index"]]["source"]
    cache = g.__dict__.setdefault("_tex_cache", {})
    if src not in cache:
        data, _ = g.image_bytes(src)
        cache[src] = np.asarray(Image.open(io.BytesIO(bytes(data))).convert("RGB"))
    return cache[src]


def sample(tex, uv):
    """UV (glTF: 왼쪽 위가 0,0)에서 가장 가까운 텍셀의 sRGB 값 (0~1). tex는 uint8 (H, W, 3)."""
    h, w = tex.shape[:2]
    col = np.clip((np.mod(uv[:, 0], 1.0) * w).astype(np.int64), 0, w - 1)
    row = np.clip((np.mod(uv[:, 1], 1.0) * h).astype(np.int64), 0, h - 1)
    return tex[row, col].astype(np.float64) / 255.0


def alpha_of(g, mat):
    """MASK 재질의 기본색 텍스처 알파 (uint8 2D). 아니면 None."""
    if mat.get("alphaMode") != "MASK":
        return None
    tex = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture")
    if tex is None:
        return None
    src = g.gltf["textures"][tex["index"]]["source"]
    cache = g.__dict__.setdefault("_alpha_cache", {})
    if src not in cache:
        data, _ = g.image_bytes(src)
        cache[src] = np.asarray(Image.open(io.BytesIO(bytes(data))).convert("RGBA"))[:, :, 3]
    return cache[src]


def sample_alpha(alpha, uv):
    """UV에서 가장 가까운 텍셀의 알파 (0~1)."""
    h, w = alpha.shape
    col = np.clip((np.mod(uv[:, 0], 1.0) * w).astype(np.int64), 0, w - 1)
    row = np.clip((np.mod(uv[:, 1], 1.0) * h).astype(np.int64), 0, h - 1)
    return alpha[row, col].astype(np.float64) / 255.0


def mesh_prims(g, mesh_name):
    """메시의 프리미티브마다 월드 삼각형, 정점 UV, 정점 색 (있으면), 재질 이름·텍스처·알파·계수를 돌려준다."""
    gl = g.gltf
    mi = next(i for i, m in enumerate(gl["meshes"]) if m["name"] == mesh_name)
    mats, _ = global_matrices(gl)
    ni = next(i for i, n in enumerate(gl["nodes"]) if n.get("mesh") == mi)
    M = mats[ni]
    out = []
    for p in gl["meshes"][mi]["primitives"]:
        mat = gl["materials"][p.get("material", 0)]
        if mat.get("extras", {}).get("membrane"):
            continue    # 안쪽 막 (add_car_membrane.py)은 원거리에 넣지 않는다
        pos = np.asarray(g.accessor(p["attributes"]["POSITION"]), dtype=np.float64) @ M[:3, :3].T + M[:3, 3]
        idx = np.asarray(g.accessor(p["indices"]), dtype=np.int64).reshape(-1, 3)
        uv = np.zeros((len(pos), 2))
        if "TEXCOORD_0" in p["attributes"]:
            uv = np.asarray(g.accessor(p["attributes"]["TEXCOORD_0"]), dtype=np.float64)
        vcol = None
        if "COLOR_0" in p["attributes"]:
            vcol = np.asarray(g.accessor(p["attributes"]["COLOR_0"]), dtype=np.float64)[:, :3]
            if vcol.max() > 1.5:
                vcol = vcol / 255.0
        pbr = mat.get("pbrMetallicRoughness", {})
        out.append({
            "name": mat.get("name", ""), "tris": pos[idx], "uv": uv[idx],
            "vcol": None if vcol is None else vcol[idx],
            "tex": texture_of(g, mat), "alpha": alpha_of(g, mat),
            "factor": np.asarray(pbr.get("baseColorFactor", [1, 1, 1, 1]), float)[:3],
        })
    return out


def vertex_colors(g, mat, prim):
    """바퀴 메시의 정점 색 (선형): 텍스처가 있으면 5x5 평균으로 흐린 값, 없으면 재질 계수."""
    fac = np.asarray(mat.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1]), float)[:3]
    n = len(g.accessor(prim["attributes"]["POSITION"]))
    tex = texture_of(g, mat)
    if tex is None or "TEXCOORD_0" not in prim["attributes"]:
        return np.tile(fac, (n, 1))
    uv = np.asarray(g.accessor(prim["attributes"]["TEXCOORD_0"]), dtype=np.float64)
    return srgb_to_lin(sample(tex, uv)) * fac


def closest_pt_tri(p, a, b, c):
    """점 (N,3)에서 삼각형 (N,3 x 3) 위의 가장 가까운 점 (Ericson, Real-Time Collision Detection)."""
    ab, ac = b - a, c - a
    ap = p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    out = np.empty_like(p)
    done = np.zeros(len(p), dtype=bool)

    def take(mask, value):
        nonlocal done
        m = mask & ~done
        out[m] = value[m]
        done |= m

    def safe(x):
        return np.where(np.abs(x) < 1e-30, 1e-30, x)[:, None]

    take((d1 <= 0) & (d2 <= 0), a)
    take((d3 >= 0) & (d4 <= d3), b)
    take((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + (d1 / safe(d1 - d3)[:, 0])[:, None] * ab)
    take((d6 >= 0) & (d5 <= d6), c)
    take((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + (d2 / safe(d2 - d6)[:, 0])[:, None] * ac)
    take((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0),
         b + ((d4 - d3) / safe((d4 - d3) + (d5 - d6))[:, 0])[:, None] * (c - b))
    inside = ~done
    den = safe(va + vb + vc)[:, 0]
    v, w = vb / den, vc / den
    out[inside] = (a + v[:, None] * ab + w[:, None] * ac)[inside]
    return out


def nearest_tri(points, tris, tree, k=16):
    """점들 (N,3)에서 가장 가까운 삼각형 (tris (T,3,3))의 번호와 거리. 무게중심 k개 후보에서 고른다."""
    k = min(k, len(tris))
    _, cand = tree.query(points, k=k)
    cand = cand.reshape(len(points), k)
    rep = np.repeat(points[:, None, :], k, axis=1).reshape(-1, 3)
    flat = cand.reshape(-1)
    q = closest_pt_tri(rep, tris[flat, 0], tris[flat, 1], tris[flat, 2])
    d = np.linalg.norm(q - rep, axis=1).reshape(len(points), k)
    j = d.argmin(axis=1)
    rows = np.arange(len(points))
    return cand[rows, j], d[rows, j]


def weld(pos, faces):
    """위치가 같은 (0.1 mm 안) 정점을 합치고 면을 다시 잇는다. 반환: 위치, 면."""
    key = np.round(pos * 1e4).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    n = len(uniq)
    wpos = np.zeros((n, 3))
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    np.add.at(wpos, inv, pos)
    wpos /= cnt[:, None]
    f2 = inv[faces]
    ok = (f2[:, 0] != f2[:, 1]) & (f2[:, 1] != f2[:, 2]) & (f2[:, 0] != f2[:, 2])
    return wpos, f2[ok]


def simplify_mesh(pos, faces, target, closed=True):
    """정점 위치를 줄인다. 닫힌 껍데기 (closed)는 preserve_border=True여야 열리지 않는다 (False면 목표 1000에서 가장자리 90개가 열렸다).
    열린 부품은 가장자리를 풀어도 된다 (그래야 목표 면 수에 닿는다). 반환: 위치, 면."""
    vs, fs = fast_simplification.simplify(
        np.ascontiguousarray(pos, dtype=np.float32), np.ascontiguousarray(faces, dtype=np.int64),
        target_count=int(target), agg=7, preserve_border=closed,
    )
    return np.asarray(vs, dtype=np.float64), np.asarray(fs, dtype=np.int64)


def orient_to_shell(faces, pos, shell_tris, shell_n, s_tree):
    """연결된 감김 (orient_faces)이 바깥쪽을 보도록 전체를 뒤집을지 정한다: 가장 가까운 원래 껍데기 면과의 법선 내적 다수결."""
    near, _ = nearest_tri(pos[faces].mean(axis=1), shell_tris, s_tree, k=12)
    fn = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
    agree = np.einsum("ij,ij->i", fn, shell_n[near]) > 0
    if agree.sum() < len(faces) - agree.sum():
        return faces[:, [0, 2, 1]].copy()
    return faces.copy()


def orient_faces(faces, pos):
    """닫힌 면의 감김을 이웃끼리 맞추고 (인접 면은 공유 변을 반대 방향으로 지난다), 부피가 음수면 전체를 뒤집는다."""
    tri = faces.tolist()
    edge_faces = {}
    for i, (a, b, c) in enumerate(tri):
        for u, v in ((a, b), (b, c), (c, a)):
            edge_faces.setdefault((min(u, v), max(u, v)), []).append(i)
    flip = [False] * len(tri)
    seen = [False] * len(tri)
    for start in range(len(tri)):
        if seen[start]:
            continue
        seen[start] = True
        stack = [start]
        while stack:
            i = stack.pop()
            a, b, c = tri[i][::-1] if flip[i] else tri[i]
            for u, v in ((a, b), (b, c), (c, a)):
                for j in edge_faces[(min(u, v), max(u, v))]:
                    if seen[j]:
                        continue
                    seen[j] = True
                    x, y, z = tri[j]
                    orig = {(x, y), (y, z), (z, x)}
                    flip[j] = (u, v) in orig     # 이웃은 같은 변을 (v, u)로 지나야 한다
                    stack.append(j)
    out = np.asarray(tri, dtype=np.int64)
    out[np.asarray(flip, dtype=bool)] = out[np.asarray(flip, dtype=bool)][:, [0, 2, 1]]
    q = pos[out]
    if np.einsum("ij,ij->i", q[:, 0], np.cross(q[:, 1], q[:, 2])).sum() < 0:
        out = out[:, [0, 2, 1]]
    return out


def vertex_normals(pos, faces):
    """면 넓이 가중 정점 법선."""
    p0, p1, p2 = pos[faces[:, 0]], pos[faces[:, 1]], pos[faces[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    n = np.zeros_like(pos)
    for k in range(3):
        np.add.at(n, faces[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def view_basis(az_deg, el_deg):
    """카메라 방향 d (차에서 카메라로), 화면 오른쪽 r, 화면 위 u."""
    az, el = np.radians(az_deg), np.radians(el_deg)
    d = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
    up = np.array([0.0, 1.0, 0.0]) if abs(d[1]) < 0.99 else np.array([0.0, 0.0, 1.0])
    r = np.cross(up, d)
    r /= np.linalg.norm(r)
    u = np.cross(d, r)
    return d, r, u


def project(pts, d, r, u, frame):
    """정투영. frame = (xmin, ymax, s, ox, oy): 픽셀 = ((X - xmin) s + ox, (ymax - Y) s + oy). 반환: 픽셀 x, 픽셀 y, 깊이 Z."""
    X = pts @ r
    Y = pts @ u
    Z = pts @ d
    xmin, ymax, s, ox, oy = frame
    return (X - xmin) * s + ox, (ymax - Y) * s + oy, Z


def make_frame(pts, d, r, u, W, H, margin=0.04):
    """검사 렌더용 프레임: 점들이 화면 안에 맞게 들어간다."""
    X = pts @ r
    Y = pts @ u
    xmin, xmax, ymin, ymax = X.min(), X.max(), Y.min(), Y.max()
    dx, dy = max(xmax - xmin, 1e-6), max(ymax - ymin, 1e-6)
    s = min(W * (1 - 2 * margin) / dx, H * (1 - 2 * margin) / dy)
    ox = (W - dx * s) / 2
    oy = (H - dy * s) / 2
    return xmin, ymax, s, ox, oy


def atlas_frame(pts, d, r, u):
    """아틀라스 칸용 프레임: 점들이 한 칸 (CELL - 여백) 안에 가운데 맞게 들어간다. 픽셀 좌표는 칸 안 기준."""
    X = pts @ r
    Y = pts @ u
    xmin, xmax, ymin, ymax = X.min(), X.max(), Y.min(), Y.max()
    dx, dy = xmax - xmin, ymax - ymin
    avail = CELL - 2 * MARGIN
    s = avail / max(dx, dy)
    ox = MARGIN + (avail - dx * s) / 2
    oy = MARGIN + (avail - dy * s) / 2
    return xmin, ymax, s, ox, oy


def rasterize(tris, d, r, u, frame, W, H, cull=False):
    """깊이 버퍼: 픽셀마다 가장 가까운 삼각형의 번호 (없으면 -1)와 그 무게중심 좌표 (H, W, 3).
    cull=True면 뒷면 삼각형은 그리지 않는다."""
    px, py, Z = project(tris.reshape(-1, 3), d, r, u, frame)
    px, py, Z = px.reshape(-1, 3), py.reshape(-1, 3), Z.reshape(-1, 3)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    front_t = (nrm @ d) > 0
    zb = np.full((H, W), -np.inf)
    tid = np.full((H, W), -1, dtype=np.int64)
    bary = np.zeros((H, W, 3))
    for t in range(len(tris)):
        if cull and not front_t[t]:
            continue
        x, y, z = px[t], py[t], Z[t]
        xa, xb = max(int(np.floor(x.min())), 0), min(int(np.ceil(x.max())), W - 1)
        ya, yb = max(int(np.floor(y.min())), 0), min(int(np.ceil(y.max())), H - 1)
        if xa > xb or ya > yb:
            continue
        den = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if abs(den) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(xa, xb + 1) + 0.5, np.arange(ya, yb + 1) + 0.5)
        l0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / den
        l1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / den
        l2 = 1.0 - l0 - l1
        ins = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if not ins.any():
            continue
        dep = l0 * z[0] + l1 * z[1] + l2 * z[2]
        zsub = zb[ya:yb + 1, xa:xb + 1]
        tsub = tid[ya:yb + 1, xa:xb + 1]
        bsub = bary[ya:yb + 1, xa:xb + 1]
        upd = ins & (dep > zsub)
        zsub[upd] = dep[upd]
        tsub[upd] = t
        bsub[upd] = np.stack([l0, l1, l2], axis=-1)[upd]
    return tid, bary, zb


def stack_prims(prims):
    """프리미티브들을 한 배열로: 삼각형, 소속 번호, 정점 UV (T,3,2), 정점 색 (T,3,3)."""
    tris = np.concatenate([p["tris"] for p in prims])
    owner = np.concatenate([np.full(len(p["tris"]), i) for i, p in enumerate(prims)])
    uvs = np.concatenate([p["uv"] for p in prims])
    vcs = np.concatenate([p["vcol"] if p["vcol"] is not None else np.ones((len(p["tris"]), 3, 3)) for p in prims])
    return tris, owner, uvs, vcs


def value_of(p, texel, vc, far):
    """픽셀 값 (sRGB 0~1). 근거리: 도색은 텍셀 밝기 그대로 (회색), 나머지는 텍셀 x 계수 (유리는 틴트).
    원거리: 도색은 구운 텍셀 그대로, 등화·바퀴는 계수 x 정점 색."""
    name = p["name"]
    if far:
        if p["tex"] is not None:
            return texel
        lin = p["factor"] * (vc if vc is not None else 1.0)
        return np.broadcast_to(lin_to_srgb(lin), texel.shape)
    if name == "car_paint":
        gray = (texel * p["factor"]).mean(axis=1, keepdims=True)
        return np.repeat(gray, 3, axis=1)
    lin = srgb_to_lin(texel) * p["factor"]
    if name == "car_glass":
        lin = lin * GLASS_TINT_LIN
    if vc is not None:
        lin = lin * vc
    return lin_to_srgb(lin)


def shade(prims, tid, bary, far):
    """맞은 픽셀마다 프리미티브의 텍셀 값 (sRGB). 맞지 않은 픽셀은 BG. 알파 텍스처는 알파 0.5 아래를 배경으로 둔다."""
    _, owner, uvs, vcs = stack_prims(prims)
    H, W = tid.shape
    hit = tid >= 0
    val = np.empty((H, W, 3))
    val[:] = BG
    own = np.where(hit, owner[np.maximum(tid, 0)], -1)
    for i, p in enumerate(prims):
        sel = own == i
        if not sel.any():
            continue
        t, b = tid[sel], bary[sel]
        uv = np.einsum("nk,nkc->nc", b, uvs[t])
        texel = sample(p["tex"], uv) if p["tex"] is not None else np.ones((len(t), 3))
        vc = np.einsum("nk,nkc->nc", b, vcs[t]) if p["vcol"] is not None else None
        v = value_of(p, texel, vc, far)
        if p.get("alpha") is not None:
            v = np.where((sample_alpha(p["alpha"], uv) < 0.5)[:, None], BG, v)
        val[sel] = v
    return val


def render(prims, d, r, u, frame, W, H, cull=False, far=False):
    """프리미티브들을 그린다. 반환: 맞은 픽셀 (H, W) 와 픽셀 값 (H, W, 3). 맞지 않은 픽셀은 BG."""
    tris = stack_prims(prims)[0]
    tid, bary, _ = rasterize(tris, d, r, u, frame, W, H, cull)
    return tid >= 0, shade(prims, tid, bary, far)


def fill_nearest(val, vis):
    """보이지 않는 픽셀을 가장 가까운 보이는 픽셀 색으로 채운다 (배경색이 번지지 않게)."""
    out = val.copy()
    if vis.any() and (~vis).any():
        _, (iy, ix) = ndi.distance_transform_edt(~vis, return_indices=True)
        out[~vis] = val[iy[~vis], ix[~vis]]
    return out


def fill_cell(val, hit):
    """칸 빈 곳 채우기: 차에 가려진 안쪽 (아치 안 등)은 어두운 색, 가장자리와 이어진 바깥은 가장 가까운 차 색 (배경색이 번지지 않게)."""
    lab, _ = ndi.label(~hit)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])).tolist()) - {0}
    outside = np.isin(lab, list(border)) & ~hit
    inside = ~hit & ~outside
    out = val.copy()
    out[inside] = DARK
    if outside.any() and hit.any():
        _, (iy, ix) = ndi.distance_transform_edt(~hit, return_indices=True)
        out[outside] = val[iy[outside], ix[outside]]
    return out


def light_masks(body, frames):
    """등마다 다섯 방향 칸에서 보이는 픽셀 (알파 1)을 구운 512x512 알파와, 등 네 종류를 합친 RGBA 아틀라스 (렌즈 사진 색).
    보이는 픽셀은 차체 앞면과의 깊이 차이가 LIGHT_TOL_M 안인 등 픽셀이다. 보이지 않는 곳은 가장 가까운 등 색으로 채운다."""
    alpha = {k: np.zeros((ATLAS, ATLAS), bool) for k in LIGHT_NAMES}
    rgb = np.zeros((ATLAS, ATLAS, 3))
    union = np.zeros((ATLAS, ATLAS), bool)
    body_tris = np.concatenate([p["tris"] for p in body])
    for name in CHECK_DIRS:
        d, r, u = view_basis(*DIR_AZEL[name])
        col, row = CELL_RC[name]
        ys, xs = slice(row * CELL, (row + 1) * CELL), slice(col * CELL, (col + 1) * CELL)
        _, _, zb = rasterize(body_tris, d, r, u, frames[name], CELL, CELL)
        cell_vis = np.zeros((CELL, CELL), bool)
        cell_val = np.zeros((CELL, CELL, 3))
        for kind in LIGHT_NAMES:
            prims = [p for p in body if p["name"] == kind]
            if not prims:
                continue
            tid, bary, zk = rasterize(np.concatenate([p["tris"] for p in prims]), d, r, u, frames[name], CELL, CELL)
            vis = (tid >= 0) & (zk >= zb - LIGHT_TOL_M)
            val = shade(prims, tid, bary, far=False)
            alpha[kind][ys, xs] = vis
            cell_vis |= vis
            cell_val[vis] = val[vis]
        union[ys, xs] = cell_vis
        rgb[ys, xs] = fill_nearest(cell_val, cell_vis)
    rgba = np.zeros((ATLAS, ATLAS, 4), np.uint8)
    rgba[..., :3] = np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)
    rgba[..., 3] = union * 255
    return alpha, union, rgba


def encode_png(rgba):
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG", optimize=True)
    return buf.getvalue()


def bake_atlas(prims, frames, light_union):
    """다섯 방향에서 근거리 차체를 직교 투영해 한 장의 아틀라스 (uint8 RGB, 512x512)로 굽는다. 아래면 칸은 어두운 색.
    등 자리 (light_union)는 어두운 회색으로 둔다 (등 면이 그 위에 겹친다)."""
    atlas = np.full((ATLAS, ATLAS, 3), DARK)
    for name in CHECK_DIRS:
        d, r, u = view_basis(*DIR_AZEL[name])
        hit, val = render(prims, d, r, u, frames[name], CELL, CELL, cull=False, far=False)
        col, row = CELL_RC[name]
        atlas[row * CELL:(row + 1) * CELL, col * CELL:(col + 1) * CELL] = fill_cell(val, hit)
    atlas[light_union] = BODY_LIGHT_RGB
    return np.clip(atlas * 255 + 0.5, 0, 255).astype(np.uint8)


def tri_hits(alpha, uv):
    """UV 삼각형 (3,2)이 알파 1 픽셀을 하나라도 덮는지."""
    pts = uv * ATLAS
    x0, y0 = np.floor(pts.min(axis=0)).astype(int)
    x1, y1 = np.ceil(pts.max(axis=0)).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, ATLAS - 1), min(y1, ATLAS - 1)
    if x1 < x0 or y1 < y0:
        return False
    sub = alpha[y0:y1 + 1, x0:x1 + 1]
    if not sub.any():
        return False
    img = Image.new("L", (x1 - x0 + 1, y1 - y0 + 1), 0)
    ImageDraw.Draw(img).polygon([(x - x0, y - y0) for x, y in pts], fill=1)
    return bool((np.asarray(img).astype(bool) & sub).any())


def light_copies(alpha_k, tri, uv, nrm):
    """등 한 종류의 면 복사: 자기 UV 영역에 알파 1 픽셀이 하나라도 있는 껍데기 면을, UV는 그대로 두고 법선 방향으로 LIGHT_LIFT_M 띄운다.
    반환: 위치, 법선, UV, 면 (없으면 None)."""
    sel = np.asarray([j for j in range(len(tri)) if tri_hits(alpha_k, uv[j])], dtype=np.int64)
    if not len(sel):
        return None
    pos = (tri[sel] + nrm[sel] * LIGHT_LIFT_M).reshape(-1, 3)
    return pos, nrm[sel].reshape(-1, 3), uv[sel].reshape(-1, 2), np.arange(3 * len(sel)).reshape(-1, 3)


def plate_quads(body, pos_s, faces_s, kind):
    """번호판: car_trim 덮개 중 밝은 (텍셀 평균 PLATE_BRIGHT 이상) 가운데 (|x| < PLATE_X_MAX) 가장 큰 연결 영역의 경계 상자로
    사각형을 만들고, 모서리 깊이는 그 영역의 근거리 깊이 버퍼에서 읽는다. 사각형은 껍데기 위 LIGHT_OFFSET_M에 놓인다.
    PLATE_VIEWS에 적힌 뷰에서 영역을 못 찾으면 ValueError. 반환: (위치 (4,3), 면 (2,3), 판 색 = TRIM_LIN x 텍셀 평균 선형색) 목록."""
    views = PLATE_VIEWS.get(kind, ())
    trim = [p for p in body if p["name"] == "car_trim"]
    trim_tris = np.concatenate([p["tris"] for p in trim])
    body_tris = np.concatenate([p["tris"] for p in body])
    pts = np.concatenate([p["tris"].reshape(-1, 3) for p in body])
    tris_s = pos_s[faces_s]
    tree_s = cKDTree(tris_s.mean(axis=1))
    out = []
    for az in views:
        d, r, u = view_basis(az, 0)
        W = H = RENDER_PX
        frame = make_frame(pts, d, r, u, W, H)
        _, _, zb_body = rasterize(body_tris, d, r, u, frame, W, H)
        tid, bary, zt = rasterize(trim_tris, d, r, u, frame, W, H)
        val = shade(trim, tid, bary, far=False)
        xmin, ymax, s, ox, oy = frame
        iy, ix = np.mgrid[0:H, 0:W]
        X = (ix + 0.5 - ox) / s + xmin
        # 덮개가 차체 앞면에 보이는 곳만 (차체 깊이 차이 LIGHT_TOL_M 안)
        mid = (tid >= 0) & (zt >= zb_body - LIGHT_TOL_M) & (val.mean(axis=2) >= PLATE_BRIGHT)
        lab, n = ndi.label(mid)
        best, best_n = None, 0
        for k in range(1, n + 1):
            mk = lab == k
            if abs(X[mk].mean()) >= PLATE_X_MAX:
                continue
            if mk.sum() > best_n:
                best, best_n = k, int(mk.sum())
        if best is None:
            raise ValueError(f"{kind} 뷰 {az}: 번호판 영역을 못 찾았다")
        m = lab == best
        zb = zt
        ys, xs = np.nonzero(m)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        corner_px = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        corners = []
        for cx, cy in corner_px:
            j = int(np.argmin((xs + 0.5 - cx) ** 2 + (ys + 0.5 - cy) ** 2))
            Xc = (cx - ox) / s + xmin
            Yc = ymax - (cy - oy) / s
            corners.append(Xc * r + Yc * u + zb[ys[j], xs[j]] * d)
        q, quad = quad_on_shell(np.asarray(corners), tris_s, tree_s)
        color = srgb_to_lin(TRIM_RGB) * srgb_to_lin(val[m]).mean(axis=0)
        print(f"  번호판 뷰 {az}: 폭 {(x1 - x0) / s:.3f} m 높이 {(y1 - y0) / s:.3f} m, 픽셀 {int(m.sum())}", flush=True)
        out.append((q, quad, color))
    return out


def encode_atlas(atlas):
    """JPEG로 쓴다. 80 KB 이하가 되는 가장 높은 품질을 고른다."""
    for q in JPEG_QUALITY:
        buf = io.BytesIO()
        Image.fromarray(atlas).save(buf, "JPEG", quality=q)
        if buf.tell() <= JPEG_MAX_BYTES:
            return buf.getvalue()
    raise ValueError(f"아틀라스가 {JPEG_MAX_BYTES} 바이트를 넘는다 (품질 {JPEG_QUALITY[-1]})")


def atlas_uv(pts, frames, name):
    """점들 (N,3)의 아틀라스 UV (N,2). 칸은 CELL_RC[name]에 놓인다."""
    d, r, u = view_basis(*DIR_AZEL[name])
    px, py, _ = project(pts, d, r, u, frames[name])
    col, row = CELL_RC[name]
    return np.stack([(col * CELL + px) / ATLAS, (row * CELL + py) / ATLAS], axis=1)


def face_uv(tri, frames):
    """면마다 법선과 가장 가까운 방향의 평면 투영 UV (F,3,2). 아래면은 어두운 텍셀 한 점."""
    dirs = np.array([view_basis(*DIR_AZEL[n])[0] for n in DIR_ORDER])
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    k = (n @ dirs.T).argmax(axis=1)
    uv = np.zeros((len(tri), 3, 2))
    for i, name in enumerate(DIR_ORDER[:5]):
        sel = k == i
        if sel.any():
            uv[sel] = atlas_uv(tri[sel].reshape(-1, 3), frames, name).reshape(-1, 3, 2)
    col, row = 2, 1
    uv[k == 5] = ((col * CELL + CELL / 2) / ATLAS, (row * CELL + CELL / 2) / ATLAS)
    return uv


def near_parts(prims, shell_tris, s_tree, shell_n):
    """껍데기 밖 부품 (거울 등): 근거리 차체 삼각형 중 껍데기 표면에서 PART_DIST_M 넘게 떨어진 것.
    연결된 면으로 잇고 PART_TRIS면으로 줄인다. 감김은 가장 가까운 껍데기 면의 바깥 법선에 맞춘다."""
    tris = np.concatenate([p["tris"] for p in prims])
    far = nearest_tri(tris.mean(axis=1), shell_tris, s_tree, k=12)[1] > PART_DIST_M
    pp = tris[far].reshape(-1, 3)
    if not len(pp):
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    part_pos, part_faces = weld(pp, np.arange(len(pp)).reshape(-1, 3))
    if len(part_faces) > PART_TRIS:
        part_pos, part_faces = simplify_mesh(part_pos, part_faces, PART_TRIS, closed=False)
    pcent = part_pos[part_faces].mean(axis=1)
    near_s, _ = nearest_tri(pcent, shell_tris, s_tree, k=12)
    pn = np.cross(part_pos[part_faces[:, 1]] - part_pos[part_faces[:, 0]],
                  part_pos[part_faces[:, 2]] - part_pos[part_faces[:, 0]])
    flip = np.einsum("ij,ij->i", pn, shell_n[near_s]) < 0
    part_faces = part_faces.copy()
    part_faces[flip] = part_faces[flip][:, [0, 2, 1]]
    return part_pos, part_faces


def quad_on_shell(points, tris_s, tree_s):
    """렌즈 점들의 평면 외곽 사각형 네 꼭짓점을 껍데기 위로 옮기고 LIGHT_OFFSET_M 바깥으로 띄운다.
    반환: 꼭짓점 (4,3), 면 (2,3) (바깥을 본다)."""
    c = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - c, full_matrices=False)
    e1, e2 = vt[0], vt[1]
    pa, pb = (points - c) @ e1, (points - c) @ e2
    corners = np.array([c + a * e1 + b * e2 for a, b in
                        ((pa.min(), pb.min()), (pa.max(), pb.min()), (pa.max(), pb.max()), (pa.min(), pb.max()))])
    idx, _ = nearest_tri(corners, tris_s, tree_s, k=16)
    t = tris_s[idx]
    proj = closest_pt_tri(corners, t[:, 0], t[:, 1], t[:, 2])
    sn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    sn = sn / (np.linalg.norm(sn, axis=1, keepdims=True) + 1e-12)
    q = proj + sn * LIGHT_OFFSET_M
    quad = np.array([[0, 1, 2], [0, 2, 3]])
    if np.cross(q[1] - q[0], q[2] - q[0]) @ sn.sum(axis=0) < 0:
        quad = quad[:, [0, 2, 1]]
    return q, quad


def wheel_envelope(pos, colors, segs=WHEEL_SEGS):
    """바퀴 메시를 감싸는 원통 (축은 x). 타이어 고리 (바깥 반지름에서 0.75 R까지)는 타이어 평균색, 안쪽 원판은 휠 평균색.
    반지름은 정점의 가장 먼 거리에 1% 더한 값이라 바깥이 줄지 않는다. 반환: 위치, 법선, 면 (바깥쪽 감김), 정점 색."""
    c = pos.mean(axis=0)
    rr = np.hypot(pos[:, 1] - c[1], pos[:, 2] - c[2])
    rad = rr.max() * 1.01
    tire = rr > 0.75 * rr.max()
    tire_col = colors[tire].mean(axis=0) if tire.any() else colors.mean(axis=0)
    rim_col = colors[~tire].mean(axis=0) if (~tire).any() else colors.mean(axis=0)
    x0, x1 = pos[:, 0].min(), pos[:, 0].max()
    ang = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    dy, dz = np.cos(ang), np.sin(ang)

    def ring(x, r):
        return np.stack([np.full(segs, x), c[1] + r * dy, c[2] + r * dz], axis=1)
    outer0, outer1 = ring(x0, rad), ring(x1, rad)
    inner0, inner1 = ring(x0, 0.75 * rad), ring(x1, 0.75 * rad)
    cen0, cen1 = np.array([[x0, c[1], c[2]]]), np.array([[x1, c[1], c[2]]])
    v = np.concatenate([outer0, outer1, inner0, inner1, cen0, cen1])
    o0, o1, i0_, i1_ = 0, segs, 2 * segs, 3 * segs
    k0, k1 = 4 * segs, 4 * segs + 1
    radial = np.stack([np.zeros(segs), dy, dz], axis=1)
    n = np.concatenate([radial, radial, radial, radial, [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    n[2 * segs:3 * segs] = [-1.0, 0.0, 0.0]
    n[3 * segs:4 * segs] = [1.0, 0.0, 0.0]
    cols = np.concatenate([np.tile(tire_col, (2 * segs, 1)), np.tile(rim_col, (2 * segs, 1)),
                           np.tile(rim_col, (2, 1))])
    f = []
    for k in range(segs):
        a_, b_ = k, (k + 1) % segs
        f.append([o0 + a_, o0 + b_, o1 + b_])            # 옆 고리 (바깥 반지름)
        f.append([o0 + a_, o1 + b_, o1 + a_])
        f.append([o0 + a_, i0_ + b_, o0 + b_])           # 왼쪽 옆 고리 (타이어 면, 바깥 -x)
        f.append([o0 + a_, i0_ + a_, i0_ + b_])
        f.append([o1 + a_, o1 + b_, i1_ + b_])           # 오른쪽 옆 고리 (바깥 +x)
        f.append([o1 + a_, i1_ + b_, i1_ + a_])
        f.append([k0, i0_ + b_, i0_ + a_])              # 왼쪽 휠 원판
        f.append([k1, i1_ + a_, i1_ + b_])              # 오른쪽 휠 원판
    return v, n, np.asarray(f, dtype=np.int64), cols


def build(src_path, shell_path, out_path, shell_faces=SHELL_FACES):
    """원거리 모델을 쓴다. 반환: (전체 면 수, 차체 면 수, 차체 텍스처 바이트, 등 텍스처 바이트, 등 면 수, 번호판 면 수)."""
    g = Glb(src_path)
    gl = g.gltf
    body = mesh_prims(g, "car_body_mesh")
    paint_src = [p for p in body if p["name"] not in LIGHT_NAMES]
    body_pts = np.concatenate([p["tris"].reshape(-1, 3) for p in body])
    frames = {name: atlas_frame(body_pts, *view_basis(*DIR_AZEL[name])) for name in CHECK_DIRS}
    alpha, union, light_rgba = light_masks(body, frames)
    jpeg = encode_atlas(bake_atlas(body, frames, union))
    png = encode_png(light_rgba)

    d = np.load(shell_path)
    sv, sf = d["verts"].astype(np.float64), d["faces"].astype(np.int64)
    shell_tris = sv[sf]
    shell_n = np.cross(shell_tris[:, 1] - shell_tris[:, 0], shell_tris[:, 2] - shell_tris[:, 0])
    s_tree = cKDTree(shell_tris.mean(axis=1))
    pos_s, faces_s = simplify_mesh(sv, sf, shell_faces)
    faces_s = orient_faces(faces_s, pos_s)
    faces_s = orient_to_shell(faces_s, pos_s, shell_tris, shell_n, s_tree)
    n_shell = len(faces_s)

    part_pos, part_faces = near_parts(paint_src, shell_tris, s_tree, shell_n)
    all_pos = np.concatenate([pos_s, part_pos])
    all_faces = np.concatenate([faces_s, part_faces + len(pos_s)])
    tri = all_pos[all_faces]
    body_uv = face_uv(tri, frames)
    body_nrm = vertex_normals(all_pos, all_faces)[all_faces]
    body_faces = len(all_faces)
    copies = {k: light_copies(alpha[k], tri[:n_shell], body_uv[:n_shell], body_nrm[:n_shell]) for k in LIGHT_NAMES}
    kind = os.path.basename(src_path)[len("car_"):-len(".glb")]
    plates = plate_quads(body, pos_s, faces_s, kind)
    wheels = []
    for m in gl["meshes"]:
        if m["name"] == "car_body_mesh":
            continue
        # 바퀴는 재질별 프리미티브로 나뉘어 있으니 모두 모아 색을 잰다 (타이어 텍스처 평균 + 금속·어두운 재질 색)
        pos_all, col_all = [], []
        for p in m["primitives"]:
            pos_all.append(np.asarray(g.accessor(p["attributes"]["POSITION"]), dtype=np.float64))
            col_all.append(vertex_colors(g, gl["materials"][p.get("material", 0)], p))
        wheels.append((m["name"],) + wheel_envelope(np.concatenate(pos_all), np.concatenate(col_all)))

    out = GlbBuilder()
    paint_img = out.add_image(jpeg, "image/jpeg", "car_paint_atlas")
    paint_tex = out.add_texture(paint_img, out.add_sampler(wrap_s=33071, wrap_t=33071))
    light_img = out.add_image(png, "image/png", "car_light_atlas")
    light_tex = out.add_texture(light_img, out.add_sampler(wrap_s=33071, wrap_t=33071))
    mat_index = {}
    for name in ["car_paint", "car_trim"] + LIGHT_NAMES:
        src_mat = next((m for m in gl["materials"] if m.get("name") == name), None)
        pbr = dict(src_mat.get("pbrMetallicRoughness", {})) if src_mat else {}
        pbr.pop("baseColorTexture", None)
        pbr["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]
        mat = {"name": name, "pbrMetallicRoughness": pbr}
        if name == "car_paint":
            pbr["baseColorTexture"] = {"index": paint_tex}
        if name in LIGHT_NAMES:
            pbr["baseColorTexture"] = {"index": light_tex}
            mat["alphaMode"] = "MASK"
            mat["alphaCutoff"] = 0.5
        mat_index[name] = out.add_material(mat)

    plate_mat = None
    if plates:
        plate_rgb = np.mean([c for (_, _, c) in plates], axis=0)
        plate_src = next((m for m in gl["materials"] if m.get("name") == "car_trim"), {})
        plate_pbr = {k: v for k, v in dict(plate_src.get("pbrMetallicRoughness", {})).items() if k != "baseColorTexture"}
        plate_pbr["baseColorFactor"] = [round(float(v), 4) for v in plate_rgb] + [1.0]
        plate_mat = out.add_material({"name": "car_trim", "pbrMetallicRoughness": plate_pbr})

    def prim_of(pos, nrm, uv, idx, mat_idx, cols):
        rgba = np.ones((len(pos), 4))
        rgba[:, :3] = np.clip(cols, 0.0, 1.0)
        colors = np.round(rgba * 255).astype(np.uint8)
        return make_primitive(out, pos, nrm, uv, idx, mat_idx, colors=colors)

    body_prims = [prim_of(tri.reshape(-1, 3), body_nrm.reshape(-1, 3), body_uv.reshape(-1, 2),
                          np.arange(3 * body_faces).reshape(-1, 3), mat_index["car_paint"],
                          np.ones((3 * body_faces, 3)))]
    light_faces = 0
    for k in LIGHT_NAMES:
        if copies[k] is None:
            continue
        pos, nrm, uv, idx = copies[k]
        light_faces += len(idx)
        body_prims.append(prim_of(pos, nrm, uv, idx, mat_index[k], np.ones((len(pos), 3))))
    plate_faces = 0
    for q, quad, _ in plates:
        body_prims.append(prim_of(q, vertex_normals(q, quad), np.zeros((len(q), 2)), quad, plate_mat,
                                  np.ones((len(q), 3))))
        plate_faces += len(quad)
    out.add_mesh(body_prims, "car_body_mesh")
    for name, v, n, f, cols in wheels:
        out.add_mesh([prim_of(v, n, np.zeros((len(v), 2)), f, mat_index["car_trim"], cols)], name)
    for node in gl["nodes"]:
        nd = {k: v for k, v in node.items() if k in ("name", "mesh", "translation", "rotation", "scale", "children")}
        out.add_node(nd)
    out.gltf["scenes"] = [{"nodes": list(gl["scenes"][0]["nodes"])}]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as fh:
        fh.write(out.build())
    total = body_faces + light_faces + plate_faces + sum(len(f) for (_, _, _, f, _) in wheels)
    return total, body_faces, len(jpeg), len(png), light_faces, plate_faces


def render_check(src_path, dst_path, review_dir=None, name=""):
    """근거리·원거리 차체를 같은 방향에서 찍어 비교한다. 반환: 방향별 결과 목록, 통과 여부."""
    near = mesh_prims(Glb(src_path), "car_body_mesh")
    far = mesh_prims(Glb(dst_path), "car_body_mesh")
    pts = np.concatenate([p["tris"].reshape(-1, 3) for p in near])
    W = H = RENDER_PX
    rows, sheet = [], []
    for az, el in VIEWS:
        d, r, u = view_basis(az, el)
        frame = make_frame(pts, d, r, u, W, H)
        px_m2 = 1.0 / (frame[2] ** 2)
        hn, vn = render(near, d, r, u, frame, W, H, cull=False, far=False)
        body_f = [q for q in far if q["name"] not in LIGHT_NAMES]
        light_f = [q for q in far if q["name"] in LIGHT_NAMES]
        tb, bb, zb = rasterize(stack_prims(body_f)[0], d, r, u, frame, W, H, cull=True)
        vb = shade(body_f, tb, bb, far=True)
        tl, bl, zl = rasterize(stack_prims(light_f)[0], d, r, u, frame, W, H, cull=True)
        vl = shade(light_f, tl, bl, far=True)
        # 등 알파가 0인 곳은 게임에서 뒤의 차체가 보이므로, 알파 1인 등 픽셀만 등 색으로 덮는다
        lit = (tl >= 0) & (zl >= zb - LIGHT_TOL_M) & (np.abs(vl - BG).sum(axis=2) > 1e-6)
        vf = np.where(lit[..., None], vl, vb)
        hf = (tb >= 0) | lit
        hole_n = float(enclosed(hn).sum()) * px_m2
        hole_f = float(enclosed(hf).sum()) * px_m2
        diff = float(np.abs(vn - vf).mean())
        rows.append({"view": (az, el), "hole_near": hole_n, "hole_far": hole_f, "diff": diff})
        if review_dir:
            sheet.append(np.concatenate([to_u8(vn), np.full((H, 6, 3), 255, np.uint8), to_u8(vf)], axis=1))
    ok_holes = all(row["hole_far"] <= row["hole_near"] + HOLE_EXTRA_M2 for row in rows)
    ok_bright = all(row["diff"] <= BRIGHT_TOL for row in rows if row["view"] in [DIR_AZEL[n] for n in CHECK_DIRS])
    if review_dir and sheet:
        os.makedirs(review_dir, exist_ok=True)
        Image.fromarray(np.concatenate(sheet, axis=0)).save(os.path.join(review_dir, f"{name}_views.png"))
    return rows, ok_holes and ok_bright


def to_u8(val):
    return np.clip(val * 255 + 0.5, 0, 255).astype(np.uint8)


def enclosed(hit):
    """맞은 곳이 없는 픽셀 중 화면 가장자리까지 이어지지 않는 것 (차 안쪽의 구멍). 가장자리와 이어진 배경은 제외한다."""
    lab, _ = ndi.label(~hit)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])).tolist()) - {0}
    return (~hit) & ~np.isin(lab, list(border))


def scene_tris(path):
    """GLB의 모든 삼각형을 노드 변환을 적용한 월드 좌표로 돌려준다 (K,3,3)."""
    g = Glb(path)
    gl = g.gltf
    mats, _ = global_matrices(gl)
    P = []
    for ni, node in enumerate(gl["nodes"]):
        if "mesh" not in node:
            continue
        M = mats[ni]
        for p in gl["meshes"][node["mesh"]]["primitives"]:
            pos = np.asarray(g.accessor(p["attributes"]["POSITION"]), dtype=np.float64)
            idx = np.asarray(g.accessor(p["indices"]), dtype=np.int64).reshape(-1, 3)
            P.append(pos[idx] @ M[:3, :3].T + M[:3, 3])
    return np.concatenate(P)


def silhouette_area(T, axes):
    """삼각형을 축 평면에 투영해 합친 넓이 (m2). RES_M 칸으로 그린다."""
    from PIL import ImageDraw
    P = T[:, :, list(axes)]
    lo = P.reshape(-1, 2).min(axis=0)
    hi = P.reshape(-1, 2).max(axis=0)
    w = int(np.ceil((hi[0] - lo[0]) / RES_M)) + 3
    h = int(np.ceil((hi[1] - lo[1]) / RES_M)) + 3
    img = Image.new("1", (w, h), 0)
    dr = ImageDraw.Draw(img)
    for tri in P:
        dr.polygon([((u - lo[0]) / RES_M + 1, (hi[1] - v) / RES_M + 1) for u, v in tri], fill=1)
    return float(np.count_nonzero(np.asarray(img))) * RES_M * RES_M


def silhouette_check(near_path, far_path):
    """앞·옆·위 실루엣 넓이의 가장 큰 상대 차이를 돌려준다."""
    Tn, Tf = scene_tris(near_path), scene_tris(far_path)
    worst = 0.0
    parts = []
    for name, axes in VIEW_AXES.items():
        an, af = silhouette_area(Tn, axes), silhouette_area(Tf, axes)
        worst = max(worst, abs(af - an) / an)
        parts.append(f"{name} {an:.2f}/{af:.2f}")
    return parts, worst


def attribute_counts(path):
    """GLB의 모든 프리미티브가 가진 정점 속성 개수 (중복 제거). 하나여야 정상이다."""
    gl = Glb(path).gltf
    return sorted({len(p["attributes"]) for m in gl["meshes"] for p in m["primitives"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default=os.path.join(HERE, "..", "..", "assets", "npc"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "..", "..", "assets", "npc"))
    ap.add_argument("--shell-dir", required=True, help="<차종>/<차종>_shell.npz가 있는 폴더 (build_car.py --work-dir의 상위)")
    ap.add_argument("--kinds", default=",".join(CAR_KINDS))
    ap.add_argument("--shell-faces", type=int, default=SHELL_FACES)
    ap.add_argument("--review-dir", default=None, help="검사 렌더 시트를 쓸 폴더 (선택)")
    args = ap.parse_args()
    failed = []
    for kind in args.kinds.split(","):
        src = os.path.join(args.src_dir, f"car_{kind}.glb")
        if not os.path.exists(src):
            print("skip (no near model)", src)
            continue
        shell = os.path.join(args.shell_dir, kind, f"{kind}_shell.npz")
        if not os.path.exists(shell):
            print(f"{kind}: 껍데기 없음 {shell} (build_car.py를 먼저 돌린다)")
            failed.append(kind)
            continue
        dst = os.path.join(args.out_dir, f"car_{kind}_far.glb")
        try:
            total, body_faces, jpeg_bytes, png_bytes, light_faces, plate_faces = build(src, shell, dst, args.shell_faces)
        except ValueError as e:
            print(f"{kind}: 실패 ({e})")
            failed.append(kind)
            continue
        rows, ok_render = render_check(src, dst, args.review_dir, kind)
        parts, worst_sil = silhouette_check(src, dst)
        attrs = attribute_counts(dst)
        ok_attr = len(attrs) == 1
        print(f"car_{kind}_far.glb 면 전체 {total} (차체 {body_faces}, 등 {light_faces}, 번호판 {plate_faces}) 텍스처 {jpeg_bytes} 바이트, 등 텍스처 {png_bytes} 바이트, GLB {os.path.getsize(dst)} 바이트")
        print("  실루엣 근거리/원거리 " + " ".join(parts) + f" 최대 차이 {worst_sil * 100:.1f}%")
        print(f"  정점 속성 개수 {attrs} {'정상' if ok_attr else '실패: 프리미티브마다 속성 수가 다르다'}")
        for row in rows:
            print(f"  뷰 {row['view']}: 구멍 근거리 {row['hole_near']:.3f} 원거리 {row['hole_far']:.3f} m2, "
                  f"밝기 차 {row['diff']:.3f}")
        if not (ok_render and worst_sil <= SIL_TOL and ok_attr):
            failed.append(kind)
    if failed:
        print(f"검사에 실패한 차종: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
