# 주캐릭터 GLB의 관절, 재질, 크기, 가중치, UV, 텍스처와 자세별 피부와 옷 관계를 숫자로 검사하는 도구
"""사용법: python check_hero.py <glb>. 실패 항목이 하나라도 있으면 종료 코드 1."""

import io
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

JOINTS = ["pelvis", "spine", "neck", "head", "upper_arm_L", "lower_arm_L", "hand_L",
          "upper_arm_R", "lower_arm_R", "hand_R", "upper_leg_L", "lower_leg_L", "foot_L",
          "upper_leg_R", "lower_leg_R", "foot_R"]
PARENT = {"spine": "pelvis", "neck": "spine", "head": "neck", "upper_arm_L": "spine",
          "lower_arm_L": "upper_arm_L", "hand_L": "lower_arm_L", "upper_arm_R": "spine",
          "lower_arm_R": "upper_arm_R", "hand_R": "lower_arm_R", "upper_leg_L": "pelvis",
          "lower_leg_L": "upper_leg_L", "foot_L": "lower_leg_L", "upper_leg_R": "pelvis",
          "lower_leg_R": "upper_leg_R", "foot_R": "lower_leg_R"}
MATERIALS = ["skin", "eyes", "eyelashes", "teeth", "hair", "outfit", "shoes"]
ALPHA_MATS = {"hair", "eyelashes", "eyes"}      # 겉막에 알파가 필요한 재질
# 낱장이거나 다른 형상에 가려지는 재질은 열린 가장자리가 정상이다 (옷 속 피부는 일부러 지운다)
OPEN_EDGE_SKIP = {"outfit", "hair", "skin", "eyes", "eyelashes", "teeth", "shoes"}
MAX_BYTES = 12_000_000
MAX_TRIS = 120_000
HEIGHT, HEIGHT_TOL = 1.78, 0.01                 # m
ORIGIN_TOL = (0.03, 0.05)                       # 발 가운데의 x, z 허용 오차 (m)
MAX_TEX = 2048
WELD = 1e-6                                     # 열린 가장자리를 세기 위해 정점을 합치는 격자 (m)
RAY = 0.03                                      # 피부 정점에서 법선 앞뒤로 옷을 찾는 거리 (m)
SAMPLE = 0.002                                  # 옷 표면을 찍는 간격 (m). 법선 위의 옷 점을 이 거리 안에서 맞은 것으로 본다
STRETCH = 2.5                                   # 기본 길이의 이 배 이상이면 늘어난 모서리
# 자세: 관절 이름 -> X축 회전 각도 (rad). +가 무릎 뒤쪽, 팔꿈치 앞쪽은 -가 NPC 규약이다.
POSES = {
    "서기": {},
    "걷기": {"upper_leg_L": 0.45, "upper_leg_R": -0.45, "lower_leg_L": 0.9, "lower_leg_R": 0.9},
    "뛰기": {"upper_leg_L": 0.9, "upper_leg_R": -0.9, "lower_leg_L": 1.5, "lower_leg_R": 1.5,
             "lower_arm_L": -1.4, "lower_arm_R": -1.4},
    "점프": {"upper_arm_L": -2.6, "upper_arm_R": -2.6},
}

COMPONENT = {5120: "i1", 5121: "u1", 5122: "i2", 5123: "u2", 5125: "u4", 5126: "f4"}
COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
NORM = {"i1": 127.0, "u1": 255.0, "i2": 32767.0, "u2": 65535.0}


class Glb:
    """GLB 한 파일을 읽는다. 접근자는 numpy 배열로 바꾼다."""

    def __init__(self, path):
        data = Path(path).read_bytes()
        self.size = len(data)
        if data[:4] != b"glTF" or struct.unpack_from("<I", data, 4)[0] != 2:
            raise ValueError("glTF 2.0 GLB 파일이 아니다")
        self.j, self.bin = None, b""
        off = 12
        while off + 8 <= len(data):
            clen, ctype = struct.unpack_from("<II", data, off)
            body = data[off + 8: off + 8 + clen]
            if ctype == 0x4E4F534A:
                self.j = json.loads(body.decode("utf-8"))
            elif ctype == 0x004E4942:
                self.bin = body
            off += 8 + clen
        if self.j is None:
            raise ValueError("JSON 청크가 없다")
        self.nodes = self.j.get("nodes", [])
        self.parent = {c: i for i, nd in enumerate(self.nodes) for c in nd.get("children", [])}

    def acc(self, idx):
        a = self.j["accessors"][idx]
        n, dt = COUNT[a["type"]], COMPONENT[a["componentType"]]
        if "bufferView" not in a:
            return np.zeros((a["count"], n))
        size = np.dtype(dt).itemsize
        bv = self.j["bufferViews"][a["bufferView"]]
        arr = np.ndarray((a["count"], n), dtype=np.dtype(dt).newbyteorder("<"), buffer=self.bin,
                         offset=bv.get("byteOffset", 0) + a.get("byteOffset", 0),
                         strides=(bv.get("byteStride", n * size), size))
        arr = np.array(arr)
        return arr.astype(np.float64) / NORM[dt] if a.get("normalized") else arr

    def float_attr(self, p, key):
        return np.asarray(self.acc(p["attributes"][key]), dtype=np.float64) if key in p["attributes"] else None

    def image_bytes(self, i):
        im = self.j["images"][i]
        if "bufferView" not in im:
            return None
        bv = self.j["bufferViews"][im["bufferView"]]
        off = bv.get("byteOffset", 0)
        return self.bin[off: off + bv["byteLength"]]

    def prims(self):
        mats = [m.get("name") for m in self.j.get("materials", [])]
        return [(mats[p["material"]] if "material" in p else None, p)
                for mesh in self.j.get("meshes", []) for p in mesh["primitives"]]

    def local(self, i):
        nd = self.nodes[i]
        if "matrix" in nd:
            return np.array(nd["matrix"], float).reshape(4, 4).T
        m = np.eye(4)
        q = np.array(nd.get("rotation", [0, 0, 0, 1]), float)
        x, y, z, w = q / np.linalg.norm(q)
        m[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                              [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                              [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        m[:3, :3] *= np.array(nd.get("scale", [1, 1, 1]), float)[None, :]
        m[:3, 3] = nd.get("translation", [0, 0, 0])
        return m

    def globals_for(self, pose):
        """모든 노드의 전역 행렬. pose는 관절 이름 -> X축 회전(rad)이다."""
        out = [None] * len(self.nodes)

        def visit(i):
            loc = self.local(i)
            name = self.nodes[i].get("name")
            if pose and name in pose:
                c, s = np.cos(pose[name]), np.sin(pose[name])
                loc = loc @ np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])
            out[i] = (out[self.parent[i]] if i in self.parent else np.eye(4)) @ loc
            for c in self.nodes[i].get("children", []):
                visit(c)

        for i in range(len(self.nodes)):
            if i not in self.parent:
                visit(i)
        return out


def skin_verts(pos, nrm, jn, wt, mats):
    """관절 행렬(mats, (J,4,4))로 정점과 법선을 직접 스키닝한다."""
    mi = mats[jn]                                                   # (N,4,4,4)
    ph = np.concatenate([pos, np.ones((len(pos), 1))], 1)           # (N,4)
    tp = np.einsum("nkab,nb->nka", mi, ph)[..., :3]
    p2 = (wt[:, :, None] * tp).sum(1)
    tn = np.einsum("nkab,nb->nka", mi[..., :3, :3], nrm)
    n2 = (wt[:, :, None] * tn).sum(1)
    n2 /= np.linalg.norm(n2, axis=1, keepdims=True) + 1e-12
    return p2, n2


def surface_samples(pos, nrm, tri, h):
    """옷 삼각형 위에 h 간격의 점을 찍는다. 점마다 법선을 보간해 돌려준다."""
    a, b, c = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    edge = np.max(np.stack([np.linalg.norm(a - b, axis=1), np.linalg.norm(b - c, axis=1),
                            np.linalg.norm(c - a, axis=1)]), axis=0)
    k = np.clip(np.ceil(edge / h).astype(int), 1, 256)          # 간격이 h를 넘지 않게 나눈다
    pts, nms = [], []
    for kv in np.unique(k):
        sel = tri[k == kv]
        i, j = np.meshgrid(np.arange(kv + 1), np.arange(kv + 1), indexing="ij")
        m = (i + j) <= kv
        u, v = i[m] / kv, j[m] / kv
        w = np.stack([1 - u - v, u, v], 1)                          # (L,3) 무게중심 좌표
        pts.append(np.einsum("lc,scd->sld", w, pos[sel]).reshape(-1, 3))
        nms.append(np.einsum("lc,scd->sld", w, nrm[sel]).reshape(-1, 3))
    sn = np.concatenate(nms)
    sn /= np.linalg.norm(sn, axis=1, keepdims=True) + 1e-12
    return np.concatenate(pts), sn


def pokes(p, n, tree):
    """피부 정점마다 법선 앞뒤로 옷 점을 찾는다. 안쪽에만 옷이 있으면 옷 밖으로 나온 것이다.
    돌려주는 값은 (나온 정점 여부, 옷 표면까지의 깊이)이다."""
    hit_all = np.zeros(len(p), dtype=bool)
    depth_all = np.zeros(len(p))
    # 옷 점이 RAY + 2 SAMPLE보다 먼 피부 정점은 법선 위 어디에서도 옷에 맞지 않는다. 그 정점은 건너뛴다.
    d0, _ = tree.query(p, k=1, workers=-1)
    near = np.where(d0 <= RAY + 2 * SAMPLE)[0]
    if len(near) == 0:
        return hit_all, depth_all
    t = np.arange(-RAY, RAY + SAMPLE / 2, SAMPLE)
    q = p[near][:, None, :] + t[None, :, None] * n[near][:, None, :]
    dist, _ = tree.query(q.reshape(-1, 3), k=1, workers=-1)
    hit = (dist <= 1.5 * SAMPLE).reshape(len(near), len(t))     # 점 격자의 최대 빗나감은 간격의 0.71배
    outside_cloth = hit[:, t >= 0].any(1)
    inner = hit & (t < 0)
    has_inner = inner.any(1)
    depth = np.where(inner, -t, np.inf).min(1)                  # 가장 가까운 안쪽 옷까지 거리
    hit_all[near] = (~outside_cloth) & has_inner
    depth_all[near] = np.where(has_inner, depth, 0.0)
    return hit_all, depth_all


def open_edges(pos, tri):
    """정점을 격자에 맞춰 합친 뒤 한 면에만 쓰인 모서리 수를 센다."""
    key = np.round(np.nan_to_num(pos) / WELD).astype(np.int64)  # NaN은 NaN 검사에서 따로 잡는다
    _, inv = np.unique(key, axis=0, return_inverse=True)
    t = inv.reshape(-1)[tri]
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    e = np.sort(e[e[:, 0] != e[:, 1]], axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    return int((cnt == 1).sum())


def check_textures(g, chk):
    """재질마다 base, normal, orm 텍스처가 제 역할로 쓰이는지 본다."""
    mats = {m.get("name"): m for m in g.j.get("materials", [])}
    for name in MATERIALS:
        m = mats.get(name)
        if m is None:
            continue
        pbr = m.get("pbrMetallicRoughness", {})
        src = lambda ref: g.j["textures"][ref["index"]].get("source") if ref else None
        roles = {"base": src(pbr.get("baseColorTexture")), "normal": src(m.get("normalTexture")),
                 "orm_occ": src(m.get("occlusionTexture")), "orm_mr": src(pbr.get("metallicRoughnessTexture"))}
        if None in roles.values():
            chk(False, f"텍스처 연결 ({name})", f"빠진 역할 {[k for k, v in roles.items() if v is None]}")
            continue
        ok_pack = roles["orm_occ"] == roles["orm_mr"] and len({roles["base"], roles["normal"], roles["orm_occ"]}) == 3
        imgs = {}
        for role in ("base", "normal", "orm_occ"):
            raw = g.image_bytes(roles[role])
            if raw is None:
                chk(False, f"텍스처 임베드 ({name} {role})", "외부 파일이나 빈 이미지")
                break
            im = Image.open(io.BytesIO(raw))
            im.load()
            imgs[role] = im
        if len(imgs) < 3:
            continue
        sizes = {r: im.size for r, im in imgs.items()}
        formats = {r: im.format for r, im in imgs.items()}
        alpha_min = int(np.asarray(imgs["base"].convert("RGBA"))[..., 3].min())
        transparent = alpha_min < 255
        normal_b = float(np.asarray(imgs["normal"].convert("RGB"))[..., 2].mean()) / 255.0
        mode = m.get("alphaMode", "OPAQUE")
        alpha_ok = (not transparent or mode != "OPAQUE") if name in ALPHA_MATS else (not transparent and mode == "OPAQUE")
        same = len(set(sizes.values())) == 1
        big = max(max(s) for s in sizes.values()) > MAX_TEX
        bad_fmt = [r for r, f in formats.items() if f not in ("PNG", "JPEG")]
        ok = ok_pack and same and not big and alpha_ok and normal_b >= 0.5 and not bad_fmt
        dims = ", ".join(f"{r} {w}x{h}" for r, (w, h) in sizes.items())
        chk(ok, f"텍스처 쓰임 ({name})",
            f"크기 {dims} (세 장 같음 {same}), 한도 {MAX_TEX}, "
            f"따로 쓰임 {ok_pack}, 알파 최소 {alpha_min} 모드 {mode}, 노멀 B 평균 {normal_b:.2f}, 형식 {formats['base']}")


def run(path, emit=None):
    """검사를 돌려 (통과 여부, 항목 이름, 자세한 내용) 목록과 자세 결과 목록을 돌려준다.
    emit을 주면 항목과 자세가 끝날 때마다 그 줄을 바로 넘긴다."""
    t0 = time.time()
    g = Glb(path)
    res = []

    def chk(ok, label, detail):
        res.append((bool(ok), label, detail))
        if emit:
            emit(f"[{'통과' if ok else '실패'}] {label}: {detail} ({time.time() - t0:.1f} s)")

    chk(g.size <= MAX_BYTES, "파일 크기", f"{g.size / 1e6:.2f} MB (한도 {MAX_BYTES / 1e6:.0f} MB)")
    skins = g.j.get("skins", [])
    chk(len(skins) == 1, "스킨 개수", f"{len(skins)}개 (하나여야 한다)")
    if not skins:
        return res, []
    skin = skins[0]
    jnodes = skin["joints"]
    jname = [g.nodes[i].get("name") for i in jnodes]
    missing = sorted(set(JOINTS) - set(jname))
    extra = sorted(set(jname) - set(JOINTS))
    chk(not missing and not extra and len(set(jname)) == len(jname), "관절 이름",
        f"{len(jname)}개, 빠짐 {missing or '없음'}, 추가 {extra or '없음'}")
    bad_par = []
    for name in JOINTS:
        if name not in jname:
            continue
        par = g.parent.get(jnodes[jname.index(name)])
        par_name = g.nodes[par].get("name") if par is not None else None
        par_name = par_name if par_name in JOINTS else None
        if par_name != PARENT.get(name):
            bad_par.append(f"{name}<-{par_name} (기대 {PARENT.get(name)})")
    chk(not bad_par, "관절 부모", "맞음" if not bad_par else ", ".join(bad_par))
    not_unit = [n for n in jname if not np.allclose(g.local(jnodes[jname.index(n)])[:3, :3], np.eye(3), atol=1e-6)]
    chk(not not_unit, "기본 로컬 회전 (단위)", "모두 단위" if not not_unit else ", ".join(not_unit))
    ibm = np.transpose(np.asarray(g.acc(skin["inverseBindMatrices"]), float).reshape(-1, 4, 4), (0, 2, 1))
    G = g.globals_for(None)
    if len(ibm) != len(jnodes):
        chk(False, "역바인드 행렬 개수", f"{len(ibm)}개, 관절 {len(jnodes)}개")
        return res, []
    ibm_err = max(float(np.abs(G[n] @ ibm[k] - np.eye(4)).max()) for k, n in enumerate(jnodes))
    chk(ibm_err < 1e-4, "역바인드 행렬 (기본 자세와 맞음)", f"최대 오차 {ibm_err:.2e}")
    mesh_nodes = [i for i, nd in enumerate(g.nodes) if "skin" in nd]
    mesh_ok = all(np.allclose(g.local(i), np.eye(4), atol=1e-6) for i in mesh_nodes)
    chk(mesh_ok, "스킨 메시 노드 변환 (단위)", f"노드 {len(mesh_nodes)}개")

    prims = g.prims()
    used = [n for n, _ in prims]
    bad_mat = sorted({str(n) for n in used if n not in MATERIALS})
    no_mat = [m for m in MATERIALS if m not in used]
    chk(not bad_mat and not no_mat, "재질 이름", f"빠짐 {no_mat or '없음'}, 이상 {bad_mat or '없음'}")

    recs = []
    attr_miss = []
    for name, p in prims:
        pos, nrm, uv = g.float_attr(p, "POSITION"), g.float_attr(p, "NORMAL"), g.float_attr(p, "TEXCOORD_0")
        jn = np.asarray(g.acc(p["attributes"]["JOINTS_0"]), np.int64) if "JOINTS_0" in p["attributes"] else None
        wt = g.float_attr(p, "WEIGHTS_0")
        for key, val in (("POSITION", pos), ("NORMAL", nrm), ("TEXCOORD_0", uv), ("JOINTS_0", jn), ("WEIGHTS_0", wt)):
            if val is None:
                attr_miss.append(f"{name}:{key}")
        if pos is None:
            continue
        tri = np.asarray(g.acc(p["indices"]), np.int64).reshape(-1, 3) if "indices" in p else np.arange(len(pos)).reshape(-1, 3)
        recs.append(dict(mat=name, pos=pos, nrm=nrm, uv=uv, jn=jn, wt=wt, tri=tri))
    chk(not attr_miss, "필수 속성", f"빠짐 {attr_miss or '없음'}")
    if attr_miss or len(recs) != len(prims):
        return res, []

    ntri = sum(len(r["tri"]) for r in recs)
    chk(ntri <= MAX_TRIS, "삼각형 수", f"{ntri} (한도 {MAX_TRIS})")
    bad_idx = sum(int(((r["tri"] < 0) | (r["tri"] >= len(r["pos"]))).sum()) for r in recs)
    chk(bad_idx == 0, "삼각형 인덱스 범위", f"범위 밖 {bad_idx}개")
    nan = 0
    for r in recs:
        for key in ("pos", "nrm", "uv", "wt"):
            nan += int((~np.isfinite(r[key])).sum()) if r[key] is not None else 0
    nan += int((~np.isfinite(ibm)).sum())
    chk(nan == 0, "NaN과 무한대", f"{nan}개")
    zero = 0
    for r in recs:
        a = r["pos"][r["tri"]]
        area = 0.5 * np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1)
        zero += int((area < 1e-12).sum())
    chk(zero == 0, "넓이 0인 면", f"{zero}개")
    wsum = neg = idx_bad = 0
    for r in recs:
        w = r["wt"]
        wsum += int((np.abs(w.sum(1) - 1.0) > 1e-3).sum())
        neg += int((w < 0).sum())
        idx_bad += int(((r["jn"] < 0) | (r["jn"] >= len(jnodes))).sum())
    chk(wsum == 0 and neg == 0 and idx_bad == 0, "가중치 (합 1, 음수 없음, 관절 번호 범위)",
        f"합이 1이 아닌 정점 {wsum}, 음수 {neg}, 관절 번호 범위 밖 {idx_bad}")
    open_report = []
    for r in recs:
        if r["mat"] in OPEN_EDGE_SKIP:
            continue
        open_report.append((r["mat"], open_edges(r["pos"], r["tri"])))
    chk(all(n == 0 for _, n in open_report), "열린 가장자리 (OPEN_EDGE_SKIP 재질 제외)",
        ", ".join(f"{m} {n}" for m, n in open_report) or "대상 없음")
    uv_out = sum(int(((r["uv"] < -1e-4) | (r["uv"] > 1 + 1e-4)).sum()) for r in recs)
    chk(uv_out == 0, "UV 범위 (0에서 1)", f"범위 밖 {uv_out}개")

    P = np.concatenate([r["pos"] for r in recs])
    ymin, ymax = float(P[:, 1].min()), float(P[:, 1].max())
    height = ymax - ymin
    chk(abs(height - HEIGHT) <= HEIGHT_TOL and abs(ymin) <= 0.005, "키와 발바닥 높이",
        f"키 {height:.3f} m, 최저 y {ymin:.4f} m")
    by = {m: np.concatenate([r["pos"] for r in recs if r["mat"] == m]) for m in MATERIALS if any(r["mat"] == m for r in recs)}
    if "shoes" in by:
        lo, hi = by["shoes"].min(0), by["shoes"].max(0)
        cx, cz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2
        chk(abs(cx) <= ORIGIN_TOL[0] and abs(cz) <= ORIGIN_TOL[1], "원점 (두 발 가운데 바닥)",
            f"신발 가운데 x {cx:.3f}, z {cz:.3f} m")
    else:
        chk(False, "원점 (두 발 가운데 바닥)", "shoes 재질 없음")
    if "eyes" in by and "skin" in by:
        skin_zc = (by["skin"][:, 2].min() + by["skin"][:, 2].max()) / 2
        ez = float(by["eyes"][:, 2].mean())
        chk(ez > skin_zc + 0.02, "정면 +Z (눈이 몸 가운데보다 앞)", f"눈 z {ez:.3f}, 몸 가운데 z {skin_zc:.3f} m")
    else:
        chk(False, "정면 +Z (눈이 몸 가운데보다 앞)", "eyes 또는 skin 재질 없음")
    bind_joint = {n: G[jnodes[jname.index(n)]][:3, 3] for n in jname}
    if all(n in bind_joint for n in ("upper_arm_L", "upper_leg_L", "upper_arm_R", "upper_leg_R", "head", "pelvis")):
        side_ok = (bind_joint["upper_arm_L"][0] > 0 and bind_joint["upper_leg_L"][0] > 0 and
                   bind_joint["upper_arm_R"][0] < 0 and bind_joint["upper_leg_R"][0] < 0 and
                   bind_joint["head"][1] > bind_joint["pelvis"][1])
    else:
        side_ok = False
    chk(side_ok, "좌우 (+X가 왼쪽)와 위 (+Y)", "팔과 다리의 x 부호와 머리 높이를 봤다")

    allpos = None
    if idx_bad == 0 and nan == 0:
        allpos = P
        allnrm = np.concatenate([r["nrm"] for r in recs])
        alljn = np.concatenate([r["jn"] for r in recs])
        allwt = np.concatenate([r["wt"] for r in recs])
        allmat = np.concatenate([np.full(len(r["pos"]), str(r["mat"])) for r in recs])
        offs = np.cumsum([0] + [len(r["pos"]) for r in recs])[:-1]
        alltri = np.concatenate([r["tri"] + o for r, o in zip(recs, offs)])
        tri_mat = np.concatenate([np.full(len(r["tri"]), str(r["mat"])) for r in recs])
        out_tri = alltri[np.isin(tri_mat, ["outfit", "shoes"])]     # 옷으로 보는 재질은 outfit과 shoes다
        edges = np.unique(np.sort(np.concatenate([alltri[:, [0, 1]], alltri[:, [1, 2]], alltri[:, [2, 0]]]), axis=1), axis=0)
        mats_bind = np.einsum("jab,jbc->jac", np.stack([G[n] for n in jnodes]), ibm)
        p_bind, _ = skin_verts(allpos, allnrm, alljn, allwt, mats_bind)
        skin_bind_err = float(np.abs(p_bind - allpos).max())
        chk(skin_bind_err < 1e-4, "바인드 자세에서 스킨 결과가 원래 위치와 같다", f"최대 차이 {skin_bind_err:.2e} m")
    poses = []
    if allpos is not None:
        rest = np.linalg.norm(allpos[edges[:, 0]] - allpos[edges[:, 1]], axis=1)
        skin_m = allmat == "skin"
        for pname, pose in POSES.items():
            Gp = g.globals_for(pose)
            mats = np.einsum("jab,jbc->jac", np.stack([Gp[n] for n in jnodes]), ibm)
            p2, n2 = skin_verts(allpos, allnrm, alljn, allwt, mats)
            poke, depth = 0, 0.0
            if len(out_tri) and skin_m.any():
                sp, _ = surface_samples(p2, n2, out_tri, SAMPLE)
                hit, depth_in = pokes(p2[skin_m], n2[skin_m], cKDTree(sp, balanced_tree=False, compact_nodes=False))
                poke = int(hit.sum())
                depth = float(depth_in[hit].max()) if poke else 0.0
            posed = np.linalg.norm(p2[edges[:, 0]] - p2[edges[:, 1]], axis=1)
            stretch = int(((rest > 1e-6) & (posed >= STRETCH * rest)).sum())
            poses.append({"자세": pname, "옷 밖 피부 정점": poke, "최대 깊이 m": round(depth, 4), "늘어난 모서리": stretch})
            if emit:
                emit(f"[자세] {pname}: 옷 밖 피부 정점 {poke}개, 최대 깊이 {round(depth, 4)} m, "
                     f"늘어난 모서리 {stretch}개 ({time.time() - t0:.1f} s)")
    check_textures(g, chk)
    return res, poses


def main(argv):
    if len(argv) != 2:
        print("사용법: python check_hero.py <glb>")
        return 2
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    res, _ = run(argv[1], emit=lambda line: print(line, flush=True))
    fails = [label for ok, label, _ in res if not ok]
    print(f"결과: 실패 {len(fails)}개 / 검사 {len(res)}개, 걸린 시간 {time.time() - t0:.1f} s", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
