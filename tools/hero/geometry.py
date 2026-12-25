# H1 형상: base.obj·target·mhclo 파싱과 몸·옷 맞춤, 법선·탄젠트, Loop 세분 도우미
"""H1 hero용 기하 도우미.

OBJ·target(.target.gz)·mhclo 읽기, target 가중 합성, mhclo 맞춤,
delete_verts 에 따른 몸 면 정리, UV 이음매를 지키는 Loop 한 단계 세분,
부드러운 법선과 탄젠트를 담는다.
좌표계는 원본 MakeHuman 그대로 (x=캐릭터 왼쪽, y=위, z=앞, 단위 dm)로 읽고
build_hero 에서 마지막에 m 로 바꾼다.
"""
from __future__ import annotations

import gzip
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class ObjMesh:
    """OBJ 하나. fv/ft 는 삼각형(팬 분할) 정점·UV 인덱스, fg 는 그룹 번호."""

    v: np.ndarray
    vt: np.ndarray
    fv: np.ndarray
    ft: np.ndarray
    fg: np.ndarray
    group_names: list

    def group_faces(self, name):
        """그룹 이름에 해당하는 삼각형 인덱스 배열."""
        if name not in self.group_names:
            return np.zeros(0, dtype=np.int64)
        g = self.group_names.index(name)
        return np.nonzero(self.fg == g)[0].astype(np.int64)


def parse_obj(path):
    """Wavefront OBJ 를 읽어 ObjMesh 로 돌려준다 (n각형은 팬 삼각분할)."""
    vs = []
    vts = []
    fvs = []
    fts = []
    fgs = []
    names = []
    name_to_i = {}
    cur = -1
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                vs.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("vt "):
                p = line.split()
                vts.append((float(p[1]), float(p[2])))
            elif line.startswith("g "):
                nm = line.strip()[2:].strip()
                if nm not in name_to_i:
                    name_to_i[nm] = len(names)
                    names.append(nm)
                cur = name_to_i[nm]
            elif line.startswith("f "):
                toks = line.split()[1:]
                vi = []
                ti = []
                for t in toks:
                    a = t.split("/")
                    vi.append(int(a[0]) - 1)
                    ti.append(int(a[1]) - 1 if len(a) > 1 and a[1] else -1)
                for k in range(1, len(vi) - 1):
                    fvs.append((vi[0], vi[k], vi[k + 1]))
                    fts.append((ti[0], ti[k], ti[k + 1]))
                    fgs.append(cur)
    return ObjMesh(
        v=np.asarray(vs, dtype=np.float64),
        vt=np.asarray(vts, dtype=np.float64),
        fv=np.asarray(fvs, dtype=np.int64).reshape(-1, 3),
        ft=np.asarray(fts, dtype=np.int64).reshape(-1, 3),
        fg=np.asarray(fgs, dtype=np.int32),
        group_names=names,
    )


def load_target(path):
    """'.target.gz' 한 개를 (정점 인덱스 int32, 델타 (n,3) float64) 로 읽는다."""
    idx = []
    d = []
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            w = line.split()
            if len(w) == 4:
                idx.append(int(w[0]))
                d.append((float(w[1]), float(w[2]), float(w[3])))
    return np.asarray(idx, dtype=np.int32), np.asarray(d, dtype=np.float64).reshape(-1, 3)


def apply_target(V, idx, delta, weight):
    """V (n,3) 에 델타*가중치를 더한다 (제자리 수정)."""
    if weight != 0.0:
        V[idx] += delta * float(weight)
    return V


@dataclass
class Mhclo:
    """mhclo 한 개. v_idx/v_w/v_d 는 옷 정점마다 3 기준정점·가중·오프셋."""

    path: str
    obj_file: str
    x_scale: tuple | None
    y_scale: tuple | None
    z_scale: tuple | None
    v_idx: np.ndarray
    v_w: np.ndarray
    v_d: np.ndarray
    delete_verts: np.ndarray
    material: str


def parse_mhclo(path):
    """MakeHuman .mhclo 를 읽는다. verts 블록에는 material 같은 끼어든 키도 허용."""
    lines = Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
    x_scale = y_scale = z_scale = None
    obj_file = ""
    material = ""
    rows = []
    dele = []
    i = 0
    n = len(lines)
    while i < n:
        w = lines[i].split()
        i += 1
        if not w:
            continue
        k = w[0]
        if k == "obj_file":
            obj_file = w[1]
        elif k == "material":
            material = w[1]
        elif k == "x_scale":
            x_scale = (int(w[1]), int(w[2]), float(w[3]))
        elif k == "y_scale":
            y_scale = (int(w[1]), int(w[2]), float(w[3]))
        elif k == "z_scale":
            z_scale = (int(w[1]), int(w[2]), float(w[3]))
        elif k == "verts":
            while i < n:
                ww = lines[i].split()
                if not ww:
                    break
                if ww[0].isdigit():
                    if len(ww) == 9:
                        rows.append([float(x) for x in ww])
                        i += 1
                        continue
                    if len(ww) == 1:
                        v = int(ww[0])
                        rows.append([v, v, v, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                        i += 1
                        continue
                    break
                if ww[0] in ("material", "vertexboneweights_file"):
                    i += 1
                    continue
                break
        elif k == "delete_verts":
            toks = []
            while i < n:
                ww = lines[i].split()
                if ww and (ww[0].isdigit() or ww[0] == "-"):
                    toks.extend(ww)
                    i += 1
                else:
                    break
            seq = False
            v0 = 0
            for t in toks:
                if t == "-":
                    seq = True
                else:
                    v1 = int(t)
                    if seq:
                        dele.extend(range(v0, v1 + 1))
                        seq = False
                    else:
                        dele.append(v1)
                    v0 = v1
    R = np.asarray(rows, dtype=np.float64).reshape(-1, 9)
    return Mhclo(
        path=str(path),
        obj_file=str(Path(path).parent / obj_file),
        x_scale=x_scale,
        y_scale=y_scale,
        z_scale=z_scale,
        v_idx=R[:, :3].astype(np.int64),
        v_w=R[:, 3:6],
        v_d=R[:, 6:9],
        delete_verts=np.unique(np.asarray(dele, dtype=np.int64)),
        material=material,
    )


def mhclo_scale(mh, V):
    """현재 몸 V 로 mhclo 의 x/y/z 기준 길이 비를 구한다 (MPFB 식)."""
    sc = np.ones(3, dtype=np.float64)
    for ax, tup in enumerate((mh.x_scale, mh.y_scale, mh.z_scale)):
        if tup is not None:
            a, b, ref = tup
            sc[ax] = abs(float(V[a, ax] - V[b, ax])) / ref
    return sc


def fit_mhclo(mh, V):
    """mhclo 기준정점 3개의 가중합 + 오프셋(축별 기준 길이로 스케일) = 옷 정점."""
    sc = mhclo_scale(mh, V)
    idx = mh.v_idx
    return (
        V[idx[:, 0]] * mh.v_w[:, 0, None]
        + V[idx[:, 1]] * mh.v_w[:, 1, None]
        + V[idx[:, 2]] * mh.v_w[:, 2, None]
        + mh.v_d * sc[None, :]
    )


def transfer_mhclo(mh, W):
    """기준 정점의 값(W: (N,K)) 을 옷 정점으로 가중 이전한다."""
    idx = mh.v_idx
    return (
        W[idx[:, 0]] * mh.v_w[:, 0, None]
        + W[idx[:, 1]] * mh.v_w[:, 1, None]
        + W[idx[:, 2]] * mh.v_w[:, 2, None]
    )


def cut_body(V, UV, F, FT, del_verts):
    """delete_verts 에 걸린 면을 빼고 안 쓰는 정점을 압축한다.

    돌려주는 used 는 원래 정점 중 남은 것의 불리언 마스크이다 (가중치 행을 같이 자를 때 쓴다).
    """
    dead = np.zeros(len(V), dtype=bool)
    dv = np.asarray(del_verts, dtype=np.int64)
    dv = dv[dv < len(V)]
    dead[dv] = True
    keep = ~dead[F].any(axis=1)
    F2 = F[keep]
    FT2 = FT[keep]
    used = np.zeros(len(V), dtype=bool)
    used[F2.ravel()] = True
    remap = np.full(len(V), -1, dtype=np.int64)
    remap[used] = np.arange(int(used.sum()))
    return V[used], UV, remap[F2], FT2, used


def loop_subdivide(V, UV, F, FT, W=None):
    """Loop 한 단계 세분. (정점, UV) 쌍마다 정점을 나눠 UV 이음매를 경계로 지킨다.

    입력: V (n,3) 위치, UV (k,2), F (m,3) 정점 번호, FT (m,3) UV 번호, W (n,c) 가중치(선택).
    출력: V2, UV2, F2, W2. 출력 정점마다 UV 가 하나뿐이므로 바로 glTF 정점으로 쓸 수 있다.
    """
    K = len(UV)
    key = F.astype(np.int64) * K + FT.astype(np.int64)
    uniq, inv = np.unique(key.reshape(-1), return_inverse=True)
    inv = inv.reshape(-1)
    C = len(uniq)
    cv = uniq // K
    ct = uniq % K
    P = V[cv].astype(np.float64)
    Q = UV[ct].astype(np.float64)
    Wc = None if W is None else W[cv].astype(np.float64)
    T = inv.reshape(-1, 3)
    m = len(T)

    # 반변(half-edge) 목록: 순서는 (a,b) 면 m개, (b,c) 면 m개, (c,a) 면 m개.
    he = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], axis=0)
    opp = np.concatenate([T[:, 2], T[:, 0], T[:, 1]])
    lo = np.minimum(he[:, 0], he[:, 1])
    hi = np.maximum(he[:, 0], he[:, 1])
    ue, eidx, ecnt_he = np.unique(lo * C + hi, return_inverse=True, return_counts=True)
    eidx = eidx.reshape(-1)
    ne = len(ue)
    E0 = ue // C
    E1 = ue % C
    ecnt = np.bincount(eidx, minlength=ne)
    interior = ecnt == 2
    bnd_e = ecnt == 1

    # 간선 점: 내부 3/8(a+b)+1/8(c+d), 경계 1/2(a+b)
    osum = np.zeros((ne, 3))
    np.add.at(osum, eidx, P[opp])
    EP = 0.5 * (P[E0] + P[E1])
    EP[interior] = 0.375 * (P[E0[interior]] + P[E1[interior]]) + 0.125 * osum[interior]
    EQ = 0.5 * (Q[E0] + Q[E1])
    EW = None if Wc is None else 0.5 * (Wc[E0] + Wc[E1])

    # 기존 정점 위치 갱신 (Loop 내부 β, 경계 3/4·1/8)
    nsum = np.zeros((C, 3))
    np.add.at(nsum, E0, P[E1])
    np.add.at(nsum, E1, P[E0])
    val = np.bincount(np.concatenate([E0, E1]), minlength=C).astype(np.float64)
    beta = np.where(val == 3, 3.0 / 16.0, 3.0 / (8.0 * np.maximum(val, 1.0)))
    NP = (1.0 - val * beta)[:, None] * P + beta[:, None] * nsum
    bsum = np.zeros((C, 3))
    bcnt = np.zeros(C, dtype=np.int64)
    np.add.at(bsum, E0[bnd_e], P[E1[bnd_e]])
    np.add.at(bsum, E1[bnd_e], P[E0[bnd_e]])
    np.add.at(bcnt, E0[bnd_e], 1)
    np.add.at(bcnt, E1[bnd_e], 1)
    isb = bcnt > 0
    ok2 = isb & (bcnt == 2)
    NP[ok2] = 0.75 * P[ok2] + 0.125 * bsum[ok2]
    NP[isb & ~ok2] = P[isb & ~ok2]

    # 새 면: 삼각형 하나를 네 개로
    eab = C + eidx[:m]
    ebc = C + eidx[m:2 * m]
    eca = C + eidx[2 * m:]
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    F2 = np.concatenate([
        np.stack([a, eab, eca], 1),
        np.stack([eab, b, ebc], 1),
        np.stack([eca, ebc, c], 1),
        np.stack([eab, ebc, eca], 1),
    ], axis=0)
    V2 = np.concatenate([NP, EP], axis=0)
    UV2 = np.concatenate([Q, EQ], axis=0)
    W2 = None if Wc is None else np.concatenate([Wc, EW], axis=0)
    return V2, UV2, F2, W2


def smooth_normals(V, F):
    """같은 위치의 정점끼리 면 법선을 넓이 가중으로 모아 부드러운 법선을 만든다 (UV 이음매 무시)."""
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    key = np.round(V * 1e5).astype(np.int64)
    _, wid = np.unique(key, axis=0, return_inverse=True)
    wid = wid.reshape(-1)
    acc = np.zeros((wid.max() + 1, 3))
    for c in range(3):
        np.add.at(acc, wid[F[:, c]], fn)
    N = acc[wid]
    ln = np.linalg.norm(N, axis=1, keepdims=True)
    ln[ln == 0] = 1.0
    return N / ln


def tangents(V, UV, F, N):
    """UV 기울기로 탄젠트를 만든다. w 는 손잡이 부호(±1). UV 는 glTF 방식(v 뒤집힘) 입력."""
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    t0, t1, t2 = UV[F[:, 0]], UV[F[:, 1]], UV[F[:, 2]]
    e1 = p1 - p0
    e2 = p2 - p0
    d1 = t1 - t0
    d2 = t2 - t0
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    det[np.abs(det) < 1e-12] = 1e-12
    r = 1.0 / det
    T = (e1 * d2[:, 1, None] - e2 * d1[:, 1, None]) * r[:, None]
    B = (e2 * d1[:, 0, None] - e1 * d2[:, 0, None]) * r[:, None]
    tacc = np.zeros_like(V)
    bacc = np.zeros_like(V)
    for c in range(3):
        np.add.at(tacc, F[:, c], T)
        np.add.at(bacc, F[:, c], B)
    t = tacc - N * np.sum(N * tacc, axis=1, keepdims=True)
    ln = np.linalg.norm(t, axis=1, keepdims=True)
    ln[ln == 0] = 1.0
    t = t / ln
    w = np.where(np.sum(np.cross(N, t) * bacc, axis=1) < 0, -1.0, 1.0)
    return np.concatenate([t, w[:, None]], axis=1)


def corner_mesh(V, UV, F, FT, W=None):
    """(정점, UV) 쌍마다 정점을 하나씩 만든다 (세분 없이 glTF 정점 형식으로 바꿀 때)."""
    K = len(UV)
    key = F.astype(np.int64) * K + FT.astype(np.int64)
    uniq, inv = np.unique(key.reshape(-1), return_inverse=True)
    cv = uniq // K
    ct = uniq % K
    return V[cv], UV[ct], inv.reshape(-1, 3).astype(np.int64), (None if W is None else W[cv])
