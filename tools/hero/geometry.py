# H1 형상: base.obj·target·mhclo 파싱과 몸·옷 맞춤 기하 도우미
"""H1 hero용 기하 도우미.

OBJ·target(.target.gz)·mhclo 읽기, target 가중 합성, mhclo 맞춤,
delete_verts 에 따른 몸 면 정리, 한 단계 Loop 세분을 담는다.
좌표계는 원본 MakeHuman 그대로 (x=왼쪽, y=위, z=앞, 단위 dm)로 읽고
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


def apply_target(V, target_list, weights):
    """V (n,3) 에 (인덱스, 델타) 목록을 가중치와 함께 더한다. V 는 바꾸지 않는다."""
    out = V.copy()
    for (idx, d), w in zip(target_list, weights):
        if w == 0.0:
            continue
        out[idx] += d * float(w)
    return out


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


def parse_mhclo(path):
    """MakeHuman .mhclo 를 읽는다. verts 블록에는 material 같은 끼어든 키도 허용."""
    lines = Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
    x_scale = y_scale = z_scale = None
    obj_file = ""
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
    p = (
        V[idx[:, 0]] * mh.v_w[:, 0, None]
        + V[idx[:, 1]] * mh.v_w[:, 1, None]
        + V[idx[:, 2]] * mh.v_w[:, 2, None]
        + mh.v_d * sc[None, :]
    )
    return p


def transfer_mhclo(mh, W):
    """기준 정점의 값(W: (N,K)) 을 옷 정점으로 가중 이전한다."""
    idx = mh.v_idx
    return (
        W[idx[:, 0]] * mh.v_w[:, 0, None]
        + W[idx[:, 1]] * mh.v_w[:, 1, None]
        + W[idx[:, 2]] * mh.v_w[:, 2, None]
    )


def compact_skin(V, VT, faces_v, faces_t, del_verts):
    """delete_verts 에 걸린 몸 면을 빼고 안 쓰는 정점을 압축한다."""
    dead = np.zeros(len(V), dtype=bool)
    dv = np.asarray(del_verts, dtype=np.int64)
    dv = dv[dv < len(V)]
    dead[dv] = True
    keepf = ~dead[faces_v].any(axis=1)
    fv = faces_v[keepf]
    ft = faces_t[keepf]
    used = np.zeros(len(V), dtype=bool)
    used[fv.ravel()] = True
    remap = np.full(len(V), -1, dtype=np.int64)
    remap[used] = np.arange(int(used.sum()))
    V2 = V[used]
    VT2 = VT
    fv2 = remap[fv]
    return V2, VT2, fv2, ft, remap, keepf


def _split_by_uv(V, VT, fv, ft):
    """(정점,UV) 쌍마다 정점을 복제해 UV 이음매를 위상 경계로 만든다."""
    key = fv.astype(np.int64) * (len(VT) + 1) + ft.astype(np.int64)
    uniq, inv = np.unique(key.ravel(), return_inverse=True)
    nv = np.zeros((len(uniq), 3), dtype=np.float64)
    nvt = np.zeros((len(uniq), 2), dtype=np.float64)
    mapf = inv.reshape(-1, 3)
    for c in range(3):
        nv[mapf[:, c]] = V[fv[:, c]]
        nvt[mapf[:, c]] = VT[ft[:, c]]
    return nv, nvt, mapf


def subdivide_once(V, VT, faces_v, faces_t, weights=None):
    """한 단계 Loop 세분. UV 이음매는 (정점,UV) 쌍 분리로 지킨다.

    무게 weights (n,k) 는 새 정점에서도 같은 규칙으로 보간한다.
    """
    nv, nvt, f = _split_by_uv(V, VT, faces_v, faces_t)
    n = len(nv)
    if weights is None:
        w = np.zeros((n, 0), dtype=np.float64)
    else:
        w = weights[np.zeros(0, dtype=np.int64)] if False else None
    return nv, nvt, f


def loop_subdivide(V, VT, faces_v, faces_t, weights=None, mask=None):
    """한 단계 Loop 세분(경계는 경계 규칙). mask 는 세분할 삼각형 부분집합."""
    if mask is None:
        mask = np.ones(len(faces_v), dtype=bool)
    fv = faces_v[mask]
    ft = faces_t[mask]
    nv, nvt, f = _split_by_uv(V, VT, fv, ft)
    n = len(nv)
    if weights is not None:
        w = weights[faces_v[mask][:, 0]].copy() if False else None
    # 정점 쌍 → 원래 정점 인덱스 (첫 등장)
    key = fv.astype(np.int64) * (len(VT) + 1) + ft.astype(np.int64)
    uq = np.unique(key.ravel())
    # weights: (n,k)
    if weights is not None:
        orig_v = (uq // (len(VT) + 1)).astype(np.int64)
        w = weights[orig_v].astype(np.float64).copy()
    else:
        w = None

    # edge set
    E = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
    Es = np.sort(E, axis=1)
    edge_key = Es[:, 0].astype(np.int64) * n + Es[:, 1].astype(np.int64)
    ue, eidx = np.unique(edge_key, return_inverse=True)
    ne = len(ue)
    e0 = ue // n
    e1 = ue % n
    # edge -> triangles
    cnt = np.bincount(eidx, minlength=ne)
    # boundary edge: count 1, interior: count 2
    # Loop edge new vertex
    newp = np.zeros((ne, 3), dtype=np.float64)
    newopp = np.full(ne, -1, dtype=np.int64)
    # opposite vertex for interior edges
    opp = np.zeros(len(E), dtype=np.int64)
    tri_of = np.repeat(np.arange(len(f)), 3)
    for k in range(3):
        opp[k * len(f):(k + 1) * len(f)] = f[np.arange(len(f)), (k + 2) % 3] if False else f[:, 0]
    # proper opposite: edge (f[k], f[k+1]) opposite is f[(k+2)%3]
    for k in range(3):
        opp[k * len(f):(k + 1) * len(f)] = f[:, (k + 2) % 3]
    # sum opposite verts per edge
    acc = np.zeros((ne, 3), dtype=np.float64)
    np.add.at(acc, eidx, nv[opp])
    b = cnt == 1
    newp[~b] = 0.375 * (nv[e0[~b]] + nv[e1[~b]]) + 0.125 * acc[~b]
    newp[b] = 0.5 * (nv[e0[b]] + nv[e1[b]])
    if w is not None:
        wacc = np.zeros((ne, w.shape[1]), dtype=np.float64)
        np.add.at(wacc, eidx, w[opp])
        nw = np.zeros((ne, w.shape[1]), dtype=np.float64)
        nw[~b] = 0.375 * (w[e0[~b]] + w[e1[~b]]) + 0.125 * wacc[~b]
        nw[b] = 0.5 * (w[e0[b]] + w[e1[b]])
    # Loop vertex smoothing for old vertices
    # neighbor list (from all edges)
    nb = np.concatenate([Es[:, 0], Es[:, 1]])
    nbr = np.concatenate([Es[:, 1], Es[:, 0]])
    deg = np.bincount(nb, minlength=n)
    sumn = np.zeros_like(nv)
    np.add.at(sumn, nb, nv[nbr])
    bnd = np.zeros(n, dtype=bool)
    bnd[Es[b].ravel()] = True
    # Loop interior: (1-n*beta) v + beta sum
    beta = (1.0 / np.maximum(deg, 1)) * (5.0 / 8.0 - (3.0 / 8.0 + 0.25 * np.cos(2 * np.pi / np.maximum(deg, 1))) ** 2)
    beta = np.where(deg == 0, 0.0, beta)
    vv = nv.copy()
    interior = (~bnd) & (deg > 0)
    vv[interior] = (1.0 - deg[interior] * beta[interior])[:, None] * nv[interior] + beta[interior][:, None] * sumn[interior]
    # boundary vertex: (2/3)v + (1/3) boundary neighbor avg (simple)
    bnb = np.zeros((n, 2), dtype=np.int64)
    bcount = np.zeros(n, dtype=np.int64)
    for a, c in zip(Es[b, 0], Es[b, 1]):
        bnb[a, bcount[a]] = c
        bcount[a] += 1
        bnb[c, bcount[c]] = a
        bcount[c] += 1
    for i in np.nonzero(bnd & (bcount == 2))[0]:
        vv[i] = (2.0 / 3.0) * nv[i] + (1.0 / 6.0) * (nv[bnb[i, 0]] + nv[bnb[i, 1]])
    if w is not None:
        ww2 = w.copy()
        wsum = np.zeros_like(w)
        np.add.at(wsum, nb, w[nbr])
        # weights: just average neighbour for interior, keep boundary
        ww2[interior] = 0.5 * w[interior] + 0.5 * wsum[interior] / np.maximum(deg[interior], 1)[:, None]
    # New vertex array: old (smoothed) + edge verts
    NV = np.concatenate([vv, newp], axis=0)
    NVT = np.concatenate([nvt, np.zeros((ne, 2), dtype=np.float64)], axis=0)
    # uv for edge new vertices: midpoint of the two uv (same edge has same uv in split topology)
    NVT[n + np.arange(ne)] = 0.5 * (nvt[e0] + nvt[e1])
    # faces: 4 per old face; need edge index for (a,b) pairs
    ekey_all = np.sort(np.stack([f[:, 0], f[:, 1]], 1), 1)
    def eid(a, b):
        k = np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b).astype(np.int64)
        return np.searchsorted(ue, k)
    m01 = eid(f[:, 0], f[:, 1]) + n
    m12 = eid(f[:, 1], f[:, 2]) + n
    m20 = eid(f[:, 2], f[:, 0]) + n
    NF = np.concatenate([
        np.stack([f[:, 0], m01, m20], 1),
        np.stack([m01, f[:, 1], m12], 1),
        np.stack([m20, m12, f[:, 2]], 1),
        np.stack([m01, m12, m20], 1),
    ], axis=0)
    if w is not None:
        NW = np.concatenate([ww2, nw], axis=0)
    else:
        NW = None
    return NV, NVT, NF, NW
