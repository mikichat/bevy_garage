# 차 원거리 모델 (_far)을 만든다: build_car.py가 남긴 닫힌 차체 껍데기로 구멍 없는 몸체를, 근거리 GLB로 재질·바퀴를 준다
"""차 원거리 모델 생성 (껍데기 방식).

예: python tools/npc_3d/build_car_far.py --src-dir assets/npc --out-dir assets/npc --shell-dir <작업 루트>/vehicles

입력:
  --src-dir    car_<차종>.glb (근거리). 바퀴 노드, 재질 계수, 텍스처 색, 면마다 재질을 정하는 데 쓴다.
  --shell-dir  <차종>/<차종>_shell.npz. build_car.py가 아치·덮개를 자르기 전에 쓴 닫힌 차체 껍데기 (정점 공유).
출력: car_<차종>_far.glb. 노드 구조는 근거리와 같다 (car_body, 바퀴 노드 4개).
  car_body_mesh: 껍데기 삼각형을 단순화한 것 (닫힌 면은 유지된다). 면마다 가장 가까운 근거리 삼각형의 재질을 고른다
    (car_paint: 흰 계수, car_glass·car_light_rear: 재질 계수, car_trim: 정점 색 COLOR_0). 껍데기에서 떨어진 도색 부품 (사이드미러)은 그대로 둔다.
  wheel_L_mesh, wheel_R_mesh: 근거리 바퀴를 따로 단순화한 것.
검사 (빌드 끝): 여섯 방향과 3/4 네 방향에서 근거리와 원거리를 렌더해 비교한다.
  근거리에 차가 있는데 원거리에 배경이나 뒤집힌 면이 보이는 픽셀이 0.5% 이하, 창문 픽셀의 재질 일치가 80% 이상이어야 한다.
  앞·옆·위 실루엣 넓이도 5% 안이어야 한다. 실패하면 예산을 FAR_TRIS_MAX까지 늘려 다시 만들고, 그래도 실패하면 종료 코드 1로 끝난다.
"""
import argparse
import io
import os
import sys

import numpy as np
import fast_simplification
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from glb_reader import Glb, global_matrices  # noqa: E402
from glb_writer import GlbBuilder, make_primitive  # noqa: E402

CAR_KINDS = ["sedan", "hatchback", "suv", "bus", "truck", "van"]
FAR_TRIS = 1200          # 몸체 + 부품 + 바퀴의 목표 삼각형 수 (900~1200)
FAR_TRIS_MAX = 1200      # 검사에 실패하면 이만큼까지 늘린다
WHEEL_SEGS = 10         # 바퀴 원통의 분할 수 (8~12각, 바퀴 하나 면 수 = 8 x 분할 수)
PART_TRIS = 100         # 껍데기 밖 부품 (거울, 라이너 아래쪽)의 목표 삼각형 수
PART_DIST_M = 0.015      # 껍데기 표면에서 이보다 떨어진 도색 삼각형은 부품이다
CRIT_M = 0.010           # 이 안에 도색이 아닌 덮개 꼭짓점이 있는 껍데기 면은 단순화하지 않는다 (0.015에서는 세단·해치백이 예산을 넘는다)
PAINT_BIAS_M = 0.004     # 면의 재질을 고를 때 도색 삼각형에 더하는 거리 (덮개가 이 안이면 덮개가 이긴다)
GLASS_TINT = [0.28, 0.30, 0.32]   # 원거리 유리 틴트: 사진 평균 선형색에 곱한다 (도색보다 어둡게)
SIL_TOL = 0.05           # 실루엣 넓이 허용 차이 (근거리 대비)
RES_M = 0.01             # 실루엣 래스터 한 칸 (m)
VIEW_AXES = {"front": (0, 1), "side": (2, 1), "top": (0, 2)}   # 앞: x·y, 옆: z·y, 위: x·z
RENDER_PX = 256          # 검사 렌더 한 변 (픽셀)
HOLE_EXTRA_M2 = 0.03     # 방향마다 원거리 구멍 면적은 근거리 구멍 면적 + 이 값 (m2) 이하
GLASS_MIN = 0.70         # 방향마다 원거리 유리 면적은 근거리 유리 면적의 이 비율 이상
GLASS_MIN_AREA_M2 = 0.02 # 근거리 유리 면적이 이보다 작은 방향 (아래에서 보는 방향)은 비율 검사에서 뺀다
# (방위각, 고도) 도: 여섯 방향 + 3/4 네 방향. 앞은 +Z, 왼쪽은 +X
VIEWS = [(0, 0), (180, 0), (90, 0), (270, 0), (0, 90), (0, -90),
         (45, 25), (135, 25), (225, 25), (315, 25)]
CAT_PAINT, CAT_GLASS, CAT_LIGHT_R, CAT_TRIM = 0, 1, 2, 3
CAT_NAMES = ["car_paint", "car_glass", "car_light_rear", "car_trim"]
CAT_RGB = np.array([[200, 60, 50], [40, 70, 95], [255, 130, 60], [130, 130, 130]], np.uint8)
BG_RGB = np.array([235, 235, 240], np.uint8)
BACK_RGB = np.array([255, 0, 255], np.uint8)


def category(name):
    """근거리 재질 이름 -> 원거리 범주. 트림류 (트림, 렌즈 앞, 방향지시등, 바퀴)는 정점 색을 쓴다."""
    if name == "car_paint":
        return CAT_PAINT
    if name == "car_glass":
        return CAT_GLASS
    if name == "car_light_rear":
        return CAT_LIGHT_R
    return CAT_TRIM


_tex_cache_key = "_linear_tex"


def linear_texture(g, mat):
    """재질의 기본색 텍스처를 선형 RGB 배열로 돌려준다 (5x5 평균으로 흐린 값). 텍스처가 없으면 None.
    캐시는 GLB 객체마다 따로 둔다 (id(g)를 키로 쓰면 해제된 객체의 주소가 다음 차종에 재사용되어 다른 텍스처를 읽는다)."""
    tex = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture")
    if tex is None:
        return None
    src = g.gltf["textures"][tex["index"]]["source"]
    cache = g.__dict__.setdefault(_tex_cache_key, {})
    if src not in cache:
        data, _ = g.image_bytes(src)
        rgb = np.asarray(Image.open(io.BytesIO(bytes(data))).convert("RGB"), dtype=np.float32) / 255.0
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).astype(np.float32)
        cache[src] = uniform_filter(lin, size=(5, 5, 1), mode="wrap")
    return cache[src]


def sample_linear(img, uv):
    """UV (glTF: 왼쪽 위가 0,0)에서 가장 가까운 텍셀의 선형 RGB."""
    h, w = img.shape[:2]
    col = np.clip((np.mod(uv[:, 0], 1.0) * w).astype(np.int64), 0, w - 1)
    row = np.clip((np.mod(uv[:, 1], 1.0) * h).astype(np.int64), 0, h - 1)
    return img[row, col].astype(np.float64)


def vertex_colors(g, mat, prim):
    """프리미티브 정점의 선형 색: 텍스처가 있으면 정점 UV에서 샘플, 없으면 재질 계수."""
    fac = np.asarray(mat.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1]), float)[:3]
    n = len(g.accessor(prim["attributes"]["POSITION"]))
    img = linear_texture(g, mat)
    if img is None or "TEXCOORD_0" not in prim["attributes"]:
        return np.tile(fac, (n, 1))
    uv = np.asarray(g.accessor(prim["attributes"]["TEXCOORD_0"]), dtype=np.float64)
    return sample_linear(img, uv) * fac


def material_factors(g):
    """렌즈·유리 재질의 계수. 렌즈는 붉은 텍셀(R > 1.8 G)의 선형 평균, 유리는 사진 선형 평균 x 틴트다.
    근거리 텍스처를 쓰는 정점에서 샘플한다. 붉은 텍셀이 없으면 렌즈는 전체 평균을 쓴다."""
    gl = g.gltf
    samples = {"car_light_rear": [], "car_glass": []}
    for m in gl["meshes"]:
        for p in m["primitives"]:
            name = gl["materials"][p.get("material", 0)].get("name", "")
            if name not in samples:
                continue
            img = linear_texture(g, gl["materials"][p.get("material", 0)])
            if img is None:
                continue
            uv = np.asarray(g.accessor(p["attributes"]["TEXCOORD_0"]), dtype=np.float64)
            samples[name].append(sample_linear(img, uv))
    out = {}
    for name, parts in samples.items():
        s = np.concatenate(parts) if parts else np.ones((1, 3))
        if name == "car_light_rear":
            red = (s[:, 0] > 1.8 * s[:, 1]) & (s[:, 0] > 0.05)
            mean = s[red].mean(axis=0) if red.any() else s.mean(axis=0)
        else:
            mean = s.mean(axis=0) * np.asarray(GLASS_TINT)
        out[name] = [round(float(v), 4) for v in mean] + [1.0]
    return out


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


def nearest_tri(points, tris, tree, k=16, bias=None):
    """점들 (N,3)에서 가장 가까운 삼각형 (tris (T,3,3))의 번호와 거리. 무게중심 k개 후보에서 고른다.
    bias (T,)가 있으면 고를 때만 거리에 더한다 (반환 거리는 실제 거리)."""
    k = min(k, len(tris))
    _, cand = tree.query(points, k=k)
    cand = cand.reshape(len(points), k)
    rep = np.repeat(points[:, None, :], k, axis=1).reshape(-1, 3)
    flat = cand.reshape(-1)
    q = closest_pt_tri(rep, tris[flat, 0], tris[flat, 1], tris[flat, 2])
    d = np.linalg.norm(q - rep, axis=1).reshape(len(points), k)
    score = d if bias is None else d + bias[cand]
    j = score.argmin(axis=1)
    rows = np.arange(len(points))
    return cand[rows, j], d[rows, j]


def label_nearest(points, tris, cent_tree, vert_tree, owner, bias, k=24):
    """재질을 고르는 최근접 삼각형: 무게중심 가까운 k개와 꼭짓점 가까운 k개의 주인 삼각형을 후보로 쓴다.
    큰 덮개 삼각형은 무게중심이 멀어도 꼭짓점이 가까울 수 있어서 두 후보를 합친다. 반환: 삼각형 번호 (N), 거리 (N)."""
    _, c1 = cent_tree.query(points, k=min(k, len(tris)))
    _, v1 = vert_tree.query(points, k=min(k, len(owner)))
    cand = np.concatenate([c1.reshape(len(points), -1), owner[v1.reshape(len(points), -1)]], axis=1)
    rep_p = np.repeat(points[:, None, :], cand.shape[1], axis=1).reshape(-1, 3)
    flat = cand.reshape(-1)
    q = closest_pt_tri(rep_p, tris[flat, 0], tris[flat, 1], tris[flat, 2])
    d = np.linalg.norm(q - rep_p, axis=1).reshape(len(points), -1)
    score = d + bias[cand]
    j = score.argmin(axis=1)
    rows = np.arange(len(points))
    return cand[rows, j], d[rows, j]


def weld(pos, nrm, uv, col, faces):
    """위치가 같은(0.1 mm 안) 정점을 합치고 면을 다시 잇는다. 합친 정점의 법선·UV·색은 평균이다."""
    key = np.round(pos * 1e4).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    n = len(uniq)
    cnt = np.bincount(inv, minlength=n).astype(np.float64)

    def avg(a):
        s = np.zeros((n, a.shape[1]))
        np.add.at(s, inv, a)
        return s / cnt[:, None]
    wpos = avg(pos)
    wnrm = avg(nrm)
    wnrm = wnrm / (np.linalg.norm(wnrm, axis=1, keepdims=True) + 1e-12)
    wuv = avg(uv)
    wcol = avg(col) if col is not None else None
    f2 = inv[faces]
    ok = (f2[:, 0] != f2[:, 1]) & (f2[:, 1] != f2[:, 2]) & (f2[:, 0] != f2[:, 2])
    return wpos, wnrm, wuv, wcol, f2[ok]


def simplify_keep(pos, faces, keep, target):
    """keep (면마다 True)인 면은 그대로 두고 나머지만 줄인다. 두 영역의 경계는 고정되어 (preserve_border) 틈이 생기지 않는다.
    반환: 위치, 면."""
    kf = faces[keep]
    df = faces[~keep]
    if len(df) == 0:
        return pos, faces
    used, inv = np.unique(df.reshape(-1), return_inverse=True)
    sub_pos, sub_f = pos[used], inv.reshape(-1, 3)
    target_dec = max(int(target) - len(kf), 64)
    if len(sub_f) > target_dec:
        sub_pos, sub_f = simplify_mesh(sub_pos, sub_f, target_dec)
    all_pos = np.concatenate([pos, sub_pos])
    base = len(pos)
    f_dec = sub_f + base
    all_f = np.concatenate([kf, f_dec])
    # 고정 경계의 정점은 원래 자리에 있으므로 위치로 하나로 합친다
    key = np.round(all_pos * 1e5).astype(np.int64)
    uniq, first, inv2 = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv2 = inv2.reshape(-1)
    out_pos = all_pos[first]
    out_f = inv2[all_f]
    ok = (out_f[:, 0] != out_f[:, 1]) & (out_f[:, 1] != out_f[:, 2]) & (out_f[:, 0] != out_f[:, 2])
    return out_pos, out_f[ok]


def simplify_mesh(pos, faces, target):
    """정점 위치를 줄인다. preserve_border=True여야 닫힌 껍데기가 열리지 않는다 (False면 목표 1000에서 가장자리 90개가 열렸다).
    반환: 위치, 면."""
    vs, fs = fast_simplification.simplify(
        np.ascontiguousarray(pos, dtype=np.float32), np.ascontiguousarray(faces, dtype=np.int64),
        target_count=int(target), agg=7, preserve_border=True,
    )
    return np.asarray(vs, dtype=np.float64), np.asarray(fs, dtype=np.int64)


def orient_to_shell(faces, pos, shell_tris, shell_n, s_tree):
    """연결된 감김 (orient_faces)이 바깥쪽을 보도록 전체를 뒤집을지 정한다: 가장 가까운 원래 껍데기 면과의 법선 내적 다수결.
    반환: 면."""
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


def compact(pos, faces, *attrs):
    """쓰는 정점만 남기고 번호를 다시 매긴다."""
    used, inv = np.unique(faces.reshape(-1), return_inverse=True)
    return (pos[used],) + tuple(a[used] for a in attrs) + (inv.reshape(-1, 3),)


def body_db(g):
    """근거리 car_body_mesh의 모든 삼각형: 위치 (T,3,3), 삼각형 색 (T,3) 선형, 범주 (T)."""
    gl = g.gltf
    mesh = next(m for m in gl["meshes"] if m["name"] == "car_body_mesh")
    P, C, K = [], [], []
    for p in mesh["primitives"]:
        mat = gl["materials"][p.get("material", 0)]
        pos = np.asarray(g.accessor(p["attributes"]["POSITION"]), dtype=np.float64)
        idx = np.asarray(g.accessor(p["indices"]), dtype=np.int64).reshape(-1, 3)
        col = vertex_colors(g, mat, p)
        P.append(pos[idx])
        C.append(col[idx].mean(axis=1))
        K.append(np.full(len(idx), category(mat.get("name", ""))))
    return np.concatenate(P), np.concatenate(C), np.concatenate(K)


def scene_tris(path):
    """GLB의 모든 삼각형을 노드 변환을 적용한 월드 좌표로 돌려준다: 위치 (T,3,3), 범주 (T)."""
    g = Glb(path)
    gl = g.gltf
    mats, _ = global_matrices(gl)
    P, K = [], []
    for ni, node in enumerate(gl["nodes"]):
        if "mesh" not in node:
            continue
        M = mats[ni]
        for p in gl["meshes"][node["mesh"]]["primitives"]:
            pos = np.asarray(g.accessor(p["attributes"]["POSITION"]), dtype=np.float64)
            idx = np.asarray(g.accessor(p["indices"]), dtype=np.int64).reshape(-1, 3)
            name = gl["materials"][p.get("material", 0)].get("name", "")
            P.append(pos[idx] @ M[:3, :3].T + M[:3, 3])
            K.append(np.full(len(idx), category(name)))
    return np.concatenate(P), np.concatenate(K)


def wheel_envelope(pos, colors, segs=WHEEL_SEGS):
    """바퀴 메시를 감싸는 12각 원통 (축은 x). 타이어 고리 (바깥 반지름에서 0.75 R까지)는 타이어 평균색, 안쪽 원판은 휠 평균색.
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


def lens_quads(db_p, db_k, db_c, lens_tris_idx):
    """뒤 등 렌즈마다 외곽 사각형 하나: 렌즈 삼각형을 묶어 (거리 6 cm) 평면을 맞추고 1 cm 바깥으로 띄운 직사각형.
    반환: 위치 (4 n, 3), 면 (2 n, 3), 범주는 CAT_LIGHT_R로 호출자가 붙인다."""
    if not len(lens_tris_idx):
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    cent = db_p[lens_tris_idx].mean(axis=1)
    tree = cKDTree(cent)
    parent = list(range(len(cent)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, j in tree.query_pairs(0.06):
        parent[find(i)] = find(j)
    groups = {}
    for i in range(len(cent)):
        groups.setdefault(find(i), []).append(i)
    pos_out, face_out = [], []
    for members in groups.values():
        tri = db_p[lens_tris_idx[members]]
        pts = tri.reshape(-1, 3)
        c = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        e1, e2, nrm = vt[0], vt[1], vt[2]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).sum(axis=0)
        if fn @ nrm < 0:
            nrm = -nrm
        pa, pb = (pts - c) @ e1, (pts - c) @ e2
        off = nrm * 0.01
        corners = [c + pa.min() * e1 + pb.min() * e2 + off, c + pa.max() * e1 + pb.min() * e2 + off,
                   c + pa.max() * e1 + pb.max() * e2 + off, c + pa.min() * e1 + pb.max() * e2 + off]
        base = 4 * len(pos_out)
        q = np.asarray(corners)
        pos_out.append(q)
        quad = [[base, base + 1, base + 2], [base, base + 2, base + 3]]
        if np.cross(q[1] - q[0], q[2] - q[0]) @ nrm < 0:
            quad = [[base, base + 2, base + 1], [base, base + 3, base + 2]]
        face_out.extend(quad)
    return np.concatenate(pos_out), np.asarray(face_out, dtype=np.int64)


def build(src_path, shell_path, out_path, budget):
    """원거리 모델을 쓴다. 면 수가 budget을 넘으면 껍데기 목표를 줄여 다시 만든다. 반환: 면 수."""
    g = Glb(src_path)
    gl = g.gltf
    factors = material_factors(g)
    db_p, db_c, db_k = body_db(g)
    db_tree = cKDTree(db_p.mean(axis=1))
    db_vtree = cKDTree(db_p.reshape(-1, 3))
    db_owner = np.repeat(np.arange(len(db_p)), 3)
    # 도색 삼각형은 덮개 밑에 남아 있을 수 있다 (덮개는 차체에서 3 mm 떠 있다). 덮개가 PAINT_BIAS_M 안이면 덮개를 고른다
    paint_bias = np.where(db_k == CAT_PAINT, PAINT_BIAS_M, 0.0)

    d = np.load(shell_path)
    sv, sf = d["verts"].astype(np.float64), d["faces"].astype(np.int64)
    shell_tris = sv[sf]
    shell_n = np.cross(shell_tris[:, 1] - shell_tris[:, 0], shell_tris[:, 2] - shell_tris[:, 0])
    s_tree = cKDTree(shell_tris.mean(axis=1))

    # 껍데기 밖 부품 (사이드미러, 아치 라이너 아래쪽 등): 근거리 차체 삼각형 중 껍데기 표면에서 PART_DIST_M 넘게 떨어진 것
    far_idx = np.nonzero(nearest_tri(db_p.mean(axis=1), shell_tris, s_tree, k=12)[1] > PART_DIST_M)[0]
    pp = db_p[far_idx].reshape(-1, 3)
    if len(far_idx):
        part_pos, _, _, _, part_faces = weld(pp, np.zeros_like(pp), np.zeros((len(pp), 2)), None,
                                             np.arange(len(pp)).reshape(-1, 3))
        if len(part_faces) > PART_TRIS:
            part_pos, part_faces = simplify_mesh(part_pos, part_faces, PART_TRIS)
        # 부품 면의 감김: 가장 가까운 껍데기 면의 바깥 법선과 같은 쪽을 보게 한다 (근거리 덮개 쪽 감김은 믿을 수 없다)
        shell_n = np.cross(shell_tris[:, 1] - shell_tris[:, 0], shell_tris[:, 2] - shell_tris[:, 0])
        pcent = part_pos[part_faces].mean(axis=1)
        near_s, _ = nearest_tri(pcent, shell_tris, s_tree, k=12)
        pn = np.cross(part_pos[part_faces[:, 1]] - part_pos[part_faces[:, 0]],
                      part_pos[part_faces[:, 2]] - part_pos[part_faces[:, 0]])
        flip = np.einsum("ij,ij->i", pn, shell_n[near_s]) < 0
        part_faces = part_faces.copy()
        part_faces[flip] = part_faces[flip][:, [0, 2, 1]]
    else:
        part_pos, part_faces = np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)

    # 바퀴: 근거리 바퀴 메시마다 12각 원통 하나 (타이어 고리와 휠 원판 색)
    wheel_out = []
    for m in gl["meshes"]:
        if m["name"] == "car_body_mesh":
            continue
        p = m["primitives"][0]
        pos = np.asarray(g.accessor(p["attributes"]["POSITION"]), dtype=np.float64)
        colors = vertex_colors(g, gl["materials"][p.get("material", 0)], p)
        v, n, f, cols = wheel_envelope(pos, colors)
        wheel_out.append((m["name"], v, n, f, cols))
    wheel_count = sum(len(f) for (_, _, _, f, _) in wheel_out)
    # 뒤 등 렌즈: 렌즈마다 외곽 사각형 (단순화하지 않는다)
    quad_p, quad_f = lens_quads(db_p, db_k, db_c, np.nonzero(db_k == CAT_LIGHT_R)[0])
    shell_target = budget - wheel_count - len(part_faces) - len(quad_f)
    # 도색이 아닌 덮개 (유리·등화·번호판·그릴)에 가까운 껍데기 면은 줄이지 않는다 (창문 모양을 지킨다)
    nonpaint_tree = cKDTree(db_p[db_k != CAT_PAINT].reshape(-1, 3))
    dv, _ = nonpaint_tree.query(sv, k=1)
    keep_f = (dv < CRIT_M)[sf].any(axis=1)
    for _ in range(12):
        pos_s, faces_s = simplify_keep(sv, sf, keep_f, shell_target)
        # 감김: 가장 가까운 원래 껍데기 면의 법선과 같은 쪽으로 맞춘다 (단순화 뒤 국소적으로 뒤집힌 면을 고친다)
        faces_s = orient_faces(faces_s, pos_s)
        faces_s = orient_to_shell(faces_s, pos_s, shell_tris, shell_n, s_tree)
        # 껍데기와 부품을 한 정점 배열에 담아 같은 방식으로 재질을 정한다
        pos_all = np.concatenate([pos_s, part_pos])
        faces_all = np.concatenate([faces_s, part_faces + len(pos_s)])
        cent = pos_all[faces_all].mean(axis=1)
        best, _ = label_nearest(cent, db_p, db_tree, db_vtree, db_owner, paint_bias)
        cat_all, col_all = db_k[best], db_c[best]
        pos_all = np.concatenate([pos_all, quad_p])
        faces_all = np.concatenate([faces_all, quad_f + len(pos_s) + len(part_pos)])
        cat_all = np.concatenate([cat_all, np.full(len(quad_f), CAT_LIGHT_R)])
        col_all = np.concatenate([col_all, np.ones((len(quad_f), 3))])
        body_prims = []
        for c in (CAT_PAINT, CAT_GLASS, CAT_LIGHT_R, CAT_TRIM):
            sel = faces_all[cat_all == c]
            if not len(sel):
                continue
            pv, fi = compact(pos_all, sel)
            nv = vertex_normals(pv, fi)
            cols = None
            if c in (CAT_PAINT, CAT_TRIM):
                # 정점 색: 근거리 텍스처의 밝기 (도색은 게임이 도색 색으로 덮으므로 밝기 차이를 정점 색으로 남긴다)
                used, inv = np.unique(sel.reshape(-1), return_inverse=True)
                acc = np.zeros((len(used), 3))
                cnt = np.zeros(len(used))
                fcol = np.repeat(col_all[cat_all == c], 3, axis=0)
                np.add.at(acc, inv, fcol)
                np.add.at(cnt, inv, 1.0)
                cols = acc / np.maximum(cnt, 1)[:, None]
            body_prims.append((pv, nv, np.zeros((len(pv), 2)), cols, fi, c))
        total = sum(len(f) for (_, _, _, _, f, _) in body_prims) + wheel_count
        if total <= budget:
            break
        shell_target -= int((total - budget) * 1.1) + 1
    else:
        raise ValueError(f"{budget} 면 안에 맞추지 못했다")

    out = GlbBuilder()
    mat_index = {}
    for name in CAT_NAMES:
        src_mat = next((m for m in gl["materials"] if target_name(m.get("name", "")) == name), None)
        pbr = dict(src_mat.get("pbrMetallicRoughness", {})) if src_mat else {}
        pbr.pop("baseColorTexture", None)
        pbr["baseColorFactor"] = factors.get(name, [1.0, 1.0, 1.0, 1.0])
        mat_index[name] = out.add_material({"name": name, "pbrMetallicRoughness": pbr})

    def prim_of(pv, nv, uv, cols, fi, mat):
        colors = None
        if cols is not None:
            rgba = np.ones((len(cols), 4))
            rgba[:, :3] = np.clip(cols, 0.0, 1.0)
            colors = np.round(rgba * 255).astype(np.uint8)
        return make_primitive(out, pv, nv, uv, fi.reshape(-1), mat, colors=colors)

    body = [prim_of(pv, nv, uv, cols, fi, mat_index[CAT_NAMES[c]]) for (pv, nv, uv, cols, fi, c) in body_prims]
    out.add_mesh(body, "car_body_mesh")
    for name, v, n, f, cols in wheel_out:
        out.add_mesh([prim_of(v, n, np.zeros((len(v), 2)), cols, f, mat_index["car_trim"])], name)
    for node in gl["nodes"]:
        nd = {k: v for k, v in node.items() if k in ("name", "mesh", "translation", "rotation", "scale", "children")}
        out.add_node(nd)
    out.gltf["scenes"] = [{"nodes": list(gl["scenes"][0]["nodes"])}]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as fh:
        fh.write(out.build())
    return total


def target_name(name):
    return CAT_NAMES[category(name)]


def view_basis(az_deg, el_deg):
    """카메라 방향 d (차에서 카메라로), 화면 오른쪽 r, 화면 위 u."""
    az, el = np.radians(az_deg), np.radians(el_deg)
    d = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
    up = np.array([0.0, 1.0, 0.0]) if abs(d[1]) < 0.99 else np.array([0.0, 0.0, 1.0])
    r = np.cross(up, d)
    r /= np.linalg.norm(r)
    u = np.cross(d, r)
    return d, r, u


def project(tris, d, r, u, frame):
    """정투영. frame = (xmin, ymax, s, ox, oy): 픽셀 = ((X - xmin) s + ox, (ymax - Y) s + oy)."""
    X = tris @ r
    Y = tris @ u
    Z = tris @ d
    xmin, ymax, s, ox, oy = frame
    return (X - xmin) * s + ox, (ymax - Y) * s + oy, Z


def make_frame(tris, d, r, u, W, H, margin=0.04):
    X = tris @ r
    Y = tris @ u
    xmin, xmax, ymin, ymax = X.min(), X.max(), Y.min(), Y.max()
    dx, dy = max(xmax - xmin, 1e-6), max(ymax - ymin, 1e-6)
    s = min(W * (1 - 2 * margin) / dx, H * (1 - 2 * margin) / dy)
    ox = (W - dx * s) / 2
    oy = (H - dy * s) / 2
    return xmin, ymax, s, ox, oy


def rasterize(tris, cats, d, r, u, frame, W, H, cull=False):
    """깊이 버퍼: 픽셀마다 가장 가까운 삼각형의 번호 (없으면 -1), 범주, 앞면 여부 (법선이 카메라를 향함).
    cull=True면 뒷면 삼각형은 그리지 않는다 (뒷면을 제거한 구멍 검사)."""
    px, py, Z = project(tris, d, r, u, frame)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    front_t = (nrm @ d) > 0
    zb = np.full((H, W), -np.inf)
    tid = np.full((H, W), -1, dtype=np.int64)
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
        upd = ins & (dep > zsub)
        zsub[upd] = dep[upd]
        tsub[upd] = t
    valid = tid >= 0
    front = np.zeros((H, W), dtype=bool)
    front[valid] = front_t[tid[valid]]
    cat = np.full((H, W), -1, dtype=np.int64)
    cat[valid] = cats[tid[valid]]
    return tid, front, cat


def enclosed(hit):
    """맞은 곳이 없는 픽셀 중 화면 가장자리까지 이어지지 않는 것 (차 안쪽의 구멍). 가장자리와 이어진 배경은 제외한다."""
    lab, _ = ndi.label(~hit)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])).tolist()) - {0}
    return (~hit) & ~np.isin(lab, list(border))


def render_check(src_path, dst_path, review_dir=None, name=""):
    """여섯 방향과 3/4 네 방향에서 근거리·원거리를 렌더해 구멍 면적과 유리 면적을 잰다.
    원거리는 뒷면을 제거하고 그린다. 구멍 면적 (m2)은 원거리가 근거리보다 HOLE_EXTRA_M2를 넘게 크면 안 된다.
    유리 면적은 근거리의 GLASS_MIN 이상이어야 한다. 반환: 방향별 결과 목록, 통과 여부."""
    n_tris, n_cat = scene_tris(src_path)
    f_tris, f_cat = scene_tris(dst_path)
    rows = []
    sheet_rows = []
    W = H = RENDER_PX
    for az, el in VIEWS:
        d, r, u = view_basis(az, el)
        frame = make_frame(n_tris, d, r, u, W, H)
        px_m2 = 1.0 / (frame[2] ** 2)
        tn, _, cn = rasterize(n_tris, n_cat, d, r, u, frame, W, H)
        tf, ff, cf = rasterize(f_tris, f_cat, d, r, u, frame, W, H, cull=True)
        near_hit = tn >= 0
        far_hit = tf >= 0
        hole_n = float(enclosed(near_hit).sum()) * px_m2
        hole_f = float(enclosed(far_hit).sum()) * px_m2
        glass_n = float(((cn == CAT_GLASS) & near_hit).sum()) * px_m2
        glass_f = float(((cf == CAT_GLASS) & far_hit).sum()) * px_m2
        rows.append({"view": (az, el), "hole_far": hole_f, "hole_near": hole_n,
                     "glass_near": glass_n, "glass_far": glass_f,
                     "glass_ratio": glass_f / glass_n if glass_n > 0 else 1.0})
        if review_dir:
            sheet_rows.append((colorize(tn, cn), colorize(tf, cf)))
    ok = all(row["hole_far"] <= row["hole_near"] + HOLE_EXTRA_M2 for row in rows) and all(
        row["glass_ratio"] >= GLASS_MIN for row in rows if row["glass_near"] >= GLASS_MIN_AREA_M2)
    if review_dir and sheet_rows:
        os.makedirs(review_dir, exist_ok=True)
        grid = Image.new("RGB", (2 * W + 8, len(sheet_rows) * (H + 4)), (250, 250, 250))
        for i, (a_, b_) in enumerate(sheet_rows):
            grid.paste(Image.fromarray(a_), (0, i * (H + 4)))
            grid.paste(Image.fromarray(b_), (W + 8, i * (H + 4)))
        grid.save(os.path.join(review_dir, f"{name}_views.png"))
    return rows, ok


def colorize(tid, cat, back=None):
    """범주 색으로 칠한 그림. back이 있으면 뒷면 픽셀을 자홍색으로 칠한다."""
    img = np.tile(BG_RGB, (tid.shape[0], tid.shape[1], 1))
    hit = tid >= 0
    img[hit] = CAT_RGB[np.clip(cat[hit], 0, 3)]
    if back is not None:
        img[back] = BACK_RGB
    return img


def car_tris(path):
    """실루엣용 월드 삼각형 (K,3,3)."""
    return scene_tris(path)[0]


def silhouette_area(T, axes):
    """삼각형을 축 평면에 투영해 합친 넓이 (m2). RES_M 칸으로 그린다."""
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
    Tn, Tf = car_tris(near_path), car_tris(far_path)
    worst = 0.0
    parts = []
    for name, axes in VIEW_AXES.items():
        an, af = silhouette_area(Tn, axes), silhouette_area(Tf, axes)
        worst = max(worst, abs(af - an) / an)
        parts.append(f"{name} {an:.2f}/{af:.2f}")
    return parts, worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default=os.path.join(HERE, "..", "..", "assets", "npc"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "..", "..", "assets", "npc"))
    ap.add_argument("--shell-dir", required=True, help="<차종>/<차종>_shell.npz가 있는 폴더 (build_car.py --work-dir의 상위)")
    ap.add_argument("--kinds", default=",".join(CAR_KINDS))
    ap.add_argument("--tris", type=int, default=FAR_TRIS)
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
        ok = False
        for budget in sorted({args.tris, FAR_TRIS_MAX}):
            try:
                n = build(src, shell, dst, budget)
            except ValueError as e:
                print(f"{kind}: 예산 {budget}으로 실패 ({e})")
                continue
            rows, ok_render = render_check(src, dst, args.review_dir, kind)
            parts, worst_sil = silhouette_check(src, dst)
            print(f"car_{kind}_far.glb 예산 {budget} 면 {n} 바이트 {os.path.getsize(dst)}")
            print("  실루엣 근거리/원거리 " + " ".join(parts) + f" 최대 차이 {worst_sil * 100:.1f}%")
            for row in rows:
                print(f"  뷰 {row['view']}: 구멍 근거리 {row['hole_near']:.3f} 원거리 {row['hole_far']:.3f} m2, "
                      f"유리 근거리 {row['glass_near']:.3f} 원거리 {row['glass_far']:.3f} m2 ({row['glass_ratio'] * 100:.0f}%)")
            if ok_render and worst_sil <= SIL_TOL:
                ok = True
                break
        if not ok:
            failed.append(kind)
    if failed:
        print(f"검사에 실패하거나 만들지 못한 차종: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
