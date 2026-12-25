# 주캐릭터 GLB 를 numpy 로 그려 정면·3/4·옆·뒤·얼굴·손·자세 그림을 만드는 미리보기 도구
"""assets/hero/hero.glb 를 직접 읽어(외부 렌더러 없이) 그림 10장을 만든다.

- 읽기: glTF JSON/BIN 을 따로 파싱하고, 관절 행렬(IBM)과 JOINTS/WEIGHTS 로 LBS 자세를 계산한다.
- 그리기: 삼각형을 바리센트릭 격자로 찍는 소프트웨어 z 버퍼. 베이스 색, 법선 맵(탄젠트 공간), 알파 마스크를 쓴다.
실행: C:/Users/cmy/bevy_garage/target/npc_3d/venv/Scripts/python.exe tools/hero/preview_hero.py
"""
from __future__ import annotations

import argparse
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import rig as RG  # noqa: E402

DEFAULT_GLB = REPO / "assets" / "hero" / "hero.glb"
DEFAULT_OUT = Path("C:/Users/cmy/bevy_garage/target/hero/preview")
CT = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class Glb:
    """GLB 한 개: 접근자 읽기, 텍스처 해독, 뼈대 행렬."""

    def __init__(self, path):
        b = Path(path).read_bytes()
        magic, ver, total = struct.unpack("<4sII", b[:12])
        assert magic == b"glTF" and ver == 2 and total == len(b), "GLB 헤더가 맞지 않는다"
        clen, _ = struct.unpack("<I4s", b[12:20])
        self.g = json.loads(b[20:20 + clen])
        blen, _ = struct.unpack("<I4s", b[20 + clen:28 + clen])
        self.bin = b[28 + clen:28 + clen + blen]

    def acc(self, i):
        a = self.g["accessors"][i]
        bv = self.g["bufferViews"][a["bufferView"]]
        dt = np.dtype(CT[a["componentType"]]).newbyteorder("<")
        n = NC[a["type"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        arr = np.frombuffer(self.bin, dtype=dt, count=a["count"] * n, offset=off)
        return arr.reshape(a["count"], n) if n > 1 else arr.reshape(-1)

    def image(self, idx):
        im = self.g["images"][idx]
        bv = self.g["bufferViews"][im["bufferView"]]
        data = self.bin[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]]
        return Image.open(io.BytesIO(data))

    def material_maps(self, mi):
        m = self.g["materials"][mi]
        pb = m["pbrMetallicRoughness"]

        def tex(ref):
            return self.image(self.g["textures"][ref["index"]]["source"])

        base = np.asarray(tex(pb["baseColorTexture"]).convert("RGBA"), dtype=np.float32) / 255.0
        nrm = np.asarray(tex(m["normalTexture"]).convert("RGB"), dtype=np.float32) / 255.0
        return base, nrm, m.get("alphaMode", "OPAQUE"), m.get("alphaCutoff", 0.5)


def sample_tex(tex, uv):
    """uv (n,2) 에서 쌍선형으로 텍스처를 읽는다 (GLB 의 uv 는 이미 V 뒤집힌 상태, 가로로 감싼다)."""
    h, w = tex.shape[:2]
    x = (uv[:, 0] % 1.0) * w - 0.5
    y = np.clip((uv[:, 1] % 1.0) * h - 0.5, 0, h - 1.001)
    x0 = np.floor(x).astype(np.int64) % w
    x1 = (x0 + 1) % w
    y0 = np.floor(y).astype(np.int64)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - np.floor(x))[:, None]
    fy = (y - np.floor(y))[:, None]
    top = tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx
    bot = tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx
    return top * (1 - fy) + bot * fy


def skeleton(glb):
    """뼈대 노드의 bind 위치 J (16,3), 노드 이름 순서, 부모 인덱스, IBM (16,4,4)."""
    g = glb.g
    sk = g["skins"][0]
    joints = sk["joints"]
    names = [g["nodes"][j]["name"] for j in joints]
    parent = {}
    for j in joints:
        for c in g["nodes"][j].get("children", []):
            parent[c] = j
    local = {j: np.asarray(g["nodes"][j].get("translation", [0, 0, 0]), dtype=np.float64) for j in joints}
    world = {}

    def wpos(j):
        if j in world:
            return world[j]
        p = parent.get(j)
        world[j] = local[j] if p is None else wpos(p) + local[j]
        return world[j]

    J = np.stack([wpos(j) for j in joints])
    ibm = glb.acc(sk["inverseBindMatrices"]).reshape(16, 4, 4).transpose(0, 2, 1)
    par = np.array([joints.index(parent[j]) if j in parent else -1 for j in joints])
    return J, names, par, ibm


def pose_matrices(J, names, par, locals_by_name):
    """관절마다 월드 변환 W = [R|P] (4x4) 를 만든다. 로컬 회전은 이름으로 준다."""
    W = np.zeros((16, 4, 4))
    R = np.zeros((16, 3, 3))
    P = np.zeros((16, 3))
    for j in range(16):
        L = locals_by_name.get(names[j], np.eye(3))
        p = par[j]
        if p < 0:
            R[j] = L
            P[j] = J[j]
        else:
            R[j] = R[p] @ L
            P[j] = P[p] + R[p] @ (J[j] - J[p])
    W[:, :3, :3] = R
    W[:, :3, 3] = P
    W[:, 3, 3] = 1.0
    return W


def pose_locals(kind):
    """점검과 같은 자세. rig.motion_locals16 와 같은 수치를 이름으로 돌려준다."""
    L = RG.motion_locals16(kind)
    return {RG.JOINTS[j]: L[j] for j in range(16)}


def skin_primitives(glb, _unused, S_skin):
    """모든 재질 프리미티브를 자세대로 옮긴다. S_skin = 자세 W @ IBM (16,4,4). 단위 행렬이면 bind 자세."""
    out = []
    for mesh in glb.g["meshes"]:
        for pr in mesh["primitives"]:
            a = pr["attributes"]
            pos = glb.acc(a["POSITION"]).astype(np.float64)
            nrm = glb.acc(a["NORMAL"]).astype(np.float64)
            tan = glb.acc(a["TANGENT"]).astype(np.float64)
            uv = glb.acc(a["TEXCOORD_0"]).astype(np.float64)
            jt = glb.acc(a["JOINTS_0"]).astype(np.int64)
            wt = glb.acc(a["WEIGHTS_0"]).astype(np.float64)
            idx = glb.acc(pr["indices"]).astype(np.int64).reshape(-1, 3)
            M = np.einsum("nk,nkij->nij", wt, S_skin[jt])
            ph = np.concatenate([pos, np.ones((len(pos), 1))], axis=1)
            pos2 = np.einsum("nij,nj->ni", M, ph)[:, :3]
            Rm = M[:, :3, :3]
            nrm2 = np.einsum("nij,nj->ni", Rm, nrm)
            nrm2 /= np.maximum(np.linalg.norm(nrm2, axis=1, keepdims=True), 1e-9)
            tan2 = np.einsum("nij,nj->ni", Rm, tan[:, :3])
            tan2 /= np.maximum(np.linalg.norm(tan2, axis=1, keepdims=True), 1e-9)
            out.append(dict(mat=pr["material"], pos=pos2, nrm=nrm2, tan=np.concatenate([tan2, tan[:, 3:4]], 1),
                            uv=uv, idx=idx))
    return out


def look_at(cam, target):
    f = target - cam
    f /= np.linalg.norm(f)
    r = np.cross(f, np.array([0.0, 1.0, 0.0]))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return f, r, u


SUPERSAMPLE = 2  # 2배로 그린 뒤 줄여 계단을 없앤다


def render(prims, mats, cam, target, size, fov_deg, out_path):
    """소프트웨어 z 버퍼 렌더. prims 는 skin_primitives 결과, mats 는 재질별 (base, normal, alphaMode, cutoff).

    SUPERSAMPLE 배로 그린 뒤 size 로 줄여 저장한다.
    """
    W, H = size[0] * SUPERSAMPLE, size[1] * SUPERSAMPLE
    f, r, u = look_at(cam, target)
    focal = 0.5 * H / np.tan(np.radians(fov_deg) * 0.5)
    frags = []
    # 1) 정점을 화면으로
    allP = []
    for pi, p in enumerate(prims):
        d = p["pos"] - cam
        depth = d @ f
        sx = W * 0.5 + (d @ r) / depth * focal
        sy = H * 0.5 - (d @ u) / depth * focal
        p["scr"] = np.stack([sx, sy], axis=1)
        p["dep"] = depth
        allP.append(depth)
    # 2) 삼각형을 바리센트릭 격자로 찍는다
    samples = []
    for pi, p in enumerate(prims):
        F = p["idx"]
        s = p["scr"][F]
        dz = p["dep"][F]
        ok = np.all(dz > 1e-3, axis=1)
        e1 = s[:, 1] - s[:, 0]
        e2 = s[:, 2] - s[:, 0]
        area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
        l01 = np.linalg.norm(s[:, 1] - s[:, 0], axis=1)
        l02 = np.linalg.norm(s[:, 2] - s[:, 0], axis=1)
        l12 = np.linalg.norm(s[:, 2] - s[:, 1], axis=1)
        lmax = np.maximum(np.maximum(l01, l02), l12)
        m = np.clip(np.ceil(np.maximum(2.0 * np.sqrt(area), 2.0 * lmax)), 1, 60).astype(np.int64)
        keep_ok = ok & (area > 1e-6)
        for mm in np.unique(m[keep_ok]):
            tri = np.nonzero(keep_ok & (m == mm))[0]
            ii, jj = np.meshgrid(np.arange(mm + 1), np.arange(mm + 1), indexing="ij")
            sel = (ii + jj) <= mm
            ui = (jj[sel] / mm).astype(np.float64)
            vi = (ii[sel] / mm).astype(np.float64)
            wi = 1.0 - ui - vi
            bary = np.stack([wi, ui, vi], axis=1)  # (L,3)
            # 삼각형 tri 의 샘플 전부
            S = np.einsum("lk,tkd->tld", bary, s[tri])  # (T,L,2)
            Dz = np.einsum("lk,tk->tl", bary, dz[tri])
            px = np.floor(S[..., 0]).astype(np.int64)
            py = np.floor(S[..., 1]).astype(np.int64)
            inside = (px >= 0) & (px < W) & (py >= 0) & (py < H)
            tid = np.broadcast_to(tri[:, None], Dz.shape)
            bb = np.broadcast_to(bary[None], (len(tri), len(bary), 3))
            samples.append((pi, px[inside], py[inside], Dz[inside], tid[inside], bb[inside]))
    # 3) 재질 알파 마스크를 먼저 걸고, 가장 가까운 깊이만 남긴다
    out = np.full((H, W, 3), 0.90, dtype=np.float64)
    zbuf = np.full(H * W, np.inf)
    chunks = []
    for pi, px, py, dz, tid, bb in samples:
        if len(px) == 0:
            continue
        p = prims[pi]
        base, nmap, amode, cutoff = mats[p["mat"]]
        bw = bb  # (n,3)
        tri_v = p["idx"][tid]  # (n,3)
        uv = np.einsum("nk,nkd->nd", bw, p["uv"][tri_v])
        if amode != "OPAQUE":
            a = sample_tex(base[..., 3:4], uv)[:, 0]
            keep = a >= cutoff
            px, py, dz, tid, bw, uv, tri_v = px[keep], py[keep], dz[keep], tid[keep], bw[keep], uv[keep], tri_v[keep]
        pix = py * W + px
        chunks.append((pix, dz, pi, bw, uv, tri_v))
    if not chunks:
        _save(out, size, out_path)
        return
    pix = np.concatenate([x[0] for x in chunks])
    dz = np.concatenate([x[1] for x in chunks])
    pid = np.concatenate([np.full(len(x[0]), x[2]) for x in chunks])
    bw = np.concatenate([x[3] for x in chunks])
    uv = np.concatenate([x[4] for x in chunks])
    tv = np.concatenate([x[5] for x in chunks])
    order = np.lexsort((dz, pix))
    pix_s = pix[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = pix_s[1:] != pix_s[:-1]
    sel = order[first]
    # 4) 가려지지 않은 점마다 색·법선맵·간단한 조명
    light = np.array([0.45, 0.8, 0.65]); light /= np.linalg.norm(light)
    fill = np.array([-0.6, 0.2, 0.5]); fill /= np.linalg.norm(fill)
    back = np.array([0.2, 0.4, -1.0]); back /= np.linalg.norm(back)  # 뒷면 빛
    color = np.zeros((len(sel), 3))
    for pi in np.unique(pid[sel]):
        m = np.nonzero(pid[sel] == pi)[0]
        g_idx = sel[m]
        p = prims[pi]
        base, nmap, amode, cutoff = mats[p["mat"]]
        bww = bw[g_idx]
        ids = tv[g_idx]
        N = np.einsum("nk,nkd->nd", bww, p["nrm"][ids])
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        T = np.einsum("nk,nkd->nd", bww, p["tan"][ids][..., :3])
        T -= N * np.sum(T * N, axis=1, keepdims=True)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        Wd = np.einsum("nk,nk->n", bww, p["tan"][ids][..., 3])
        Bv = np.cross(N, T) * np.where(Wd < 0, -1.0, 1.0)[:, None]
        ts = sample_tex(nmap, uv[g_idx]) * 2.0 - 1.0
        Nm = ts[:, :1] * T + ts[:, 1:2] * Bv + ts[:, 2:3] * N
        Nm /= np.maximum(np.linalg.norm(Nm, axis=1, keepdims=True), 1e-9)
        col = sample_tex(base[..., :3], uv[g_idx])
        diff = np.maximum(Nm @ light, 0) * 0.75 + np.maximum(Nm @ fill, 0) * 0.25 + np.maximum(Nm @ back, 0) * 0.35 + 0.28
        color[m] = col * diff[:, None]
    out.reshape(-1, 3)[pix[sel]] = np.clip(color, 0, 1)
    _save(out, size, out_path)


def _save(out, size, out_path):
    """줄여서(LANCZOS) PNG 로 저장한다."""
    im = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))
    im.resize(size, Image.LANCZOS).save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", default=str(DEFAULT_GLB))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    glb = Glb(args.glb)
    J, names, par, ibm = skeleton(glb)
    mats = [glb.material_maps(i) for i in range(len(glb.g["materials"]))]
    mat_names = [m["name"] for m in glb.g["materials"]]
    bind = skin_primitives(glb, None, np.tile(np.eye(4), (16, 1, 1)))
    # 재질 이름으로 맵 연결
    for p in bind:
        p["mat"] = mat_names[p["mat"]]
    bind_map = {mat_names[i]: mats[i] for i in range(len(mats))}

    body_c = np.array([0.0, 0.9, 0.1])
    head_c = J[RG.JOINT_INDEX["head"]] + np.array([0.0, -0.05, 0.0])  # 턱부터 머리 꼭대기까지
    hand = J[RG.JOINT_INDEX["hand_L"]] + np.array([0.0, -0.09, 0.02])  # 손목에서 손 가운데 (손끝까지 약 0.18 m)
    cam_list = [
        ("front", 0.0, body_c, 3.7, (640, 800), 30.0),
        ("three_quarter", 45.0, body_c, 3.7, (640, 800), 30.0),
        ("side", 90.0, body_c, 3.7, (640, 800), 30.0),
        ("back", 180.0, body_c, 3.7, (640, 800), 30.0),
        ("face_front", 0.0, head_c, 0.72, (640, 640), 30.0),
        ("face_three_quarter", 40.0, head_c, 0.72, (640, 640), 30.0),
        ("hand", 90.0, hand, 0.6, (640, 640), 30.0),  # 왼손 바깥쪽(+X)에서 손 전체
    ]
    for name, yaw, tgt, dist, size, fov in cam_list:
        cam = tgt + dist * np.array([np.sin(np.radians(yaw)), 0.0, np.cos(np.radians(yaw))])
        render(bind, bind_map, cam, tgt, size, fov, out_dir / f"{name}.png")
        print("그림", out_dir / f"{name}.png")
    for kind in ["stand", "walk", "run", "jump_arms"]:
        W = pose_matrices(J, names, par, pose_locals(kind))
        S = np.einsum("jab,jbc->jac", W, ibm)
        prims = skin_primitives(glb, W, S)
        for p in prims:
            p["mat"] = mat_names[p["mat"]]
        yaw = 30.0
        tgt = body_c
        cam = tgt + 3.7 * np.array([np.sin(np.radians(yaw)), 0.0, np.cos(np.radians(yaw))])
        name = f"pose_{kind}"
        render(prims, bind_map, cam, tgt, (640, 800), 30.0, out_dir / f"{name}.png")
        print("그림", out_dir / f"{name}.png")


if __name__ == "__main__":
    main()
