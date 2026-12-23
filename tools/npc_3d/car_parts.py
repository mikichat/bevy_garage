# 차량 작은 부품(사이드미러·번호판·문 손잡이), 입체 바퀴, 바퀴 아치 안쪽 라이너를 만든다
"""차 GLB의 부품 기하. 모든 함수는 GlbBuilder와 재질 색인을 받아 primitive dict를 돌려준다.

좌표: 차 중심 바닥이 원점, 정면 +Z, 왼쪽 +X (바퀴 L 노드 x > 0). 바퀴 노드 원점은 축 중심, y는 반지름이다.
바퀴: 트레드(검은 구석 텍스처), 옆면 고무 환(옆 사진 바퀴 원판), 림 입술, 림 면, 얕은 림 살 5개, 허브 캡.
"""
import math

import numpy as np

from glb_writer import make_primitive


def _prim(glb, tris, uvs, material):
    """삼각형 (N,3,3)과 점별 UV (N,3,2)로 primitive를 만든다. 법선은 면 법선이다 (평면 음영)."""
    tris = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)
    uvs = np.asarray(uvs, dtype=np.float64).reshape(-1, 3, 2)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    nrm = np.repeat(n, 3, axis=0)
    return make_primitive(glb, tris.reshape(-1, 3), nrm, uvs.reshape(-1, 2),
                          np.arange(len(tris) * 3), material)


def _quad(q, ref, uvq):
    """사각형 4점 (순서대로)을 삼각형 둘로 쪼갠다. 법선이 ref 방향이 되도록 감는다. 반환: (삼각형 2개, UV 2개)."""
    a, b, c, d = [np.asarray(p, dtype=np.float64) for p in q]
    ua, ub, uc, ud = [np.asarray(p, dtype=np.float64) for p in uvq]
    out_t, out_u = [], []
    for idx in ((0, 1, 2), (0, 2, 3)):
        p = [(a, b, c, d)[i] for i in idx]
        uv = [(ua, ub, uc, ud)[i] for i in idx]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.dot(n, ref) < 0:
            p = [p[0], p[2], p[1]]
            uv = [uv[0], uv[2], uv[1]]
        out_t.append(p)
        out_u.append(uv)
    return out_t, out_u


def _tri(p0, p1, p2, ref, uvs3):
    """삼각형 하나를 ref 방향 법선으로 감는다. 반환: (삼각형 1개, UV 1개)."""
    p = [np.asarray(v, dtype=np.float64) for v in (p0, p1, p2)]
    uv = [np.asarray(v, dtype=np.float64) for v in uvs3]
    if np.dot(np.cross(p[1] - p[0], p[2] - p[0]), ref) < 0:
        p = [p[0], p[2], p[1]]
        uv = [uv[0], uv[2], uv[1]]
    return [p], [uv]


def _box(center, axes, half, uv):
    """직육면체 (축 3개 단위벡터, 반폭 3개). 모든 면에 같은 UV를 준다. 반환: 삼각형, UV."""
    center = np.asarray(center, dtype=np.float64)
    tris, uvs = [], []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        for s in (1.0, -1.0):
            fc = center + s * half[i] * axes[i]
            n = s * axes[i]
            corners = [fc + sj * half[j] * axes[j] + sk * half[k] * axes[k]
                       for sj, sk in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            t, u = _quad(corners, n, [uv] * 4)
            tris += t
            uvs += u
    return tris, uvs


def box_prim(glb, center, axes, half, uv, material):
    tris, uvs = _box(center, axes, half, uv)
    return _prim(glb, tris, uvs, material)


def _lin(a, b):
    return np.asarray(a, dtype=np.float64) + np.asarray(b, dtype=np.float64)


def plate_prim(glb, y_c, z_face, uv, material, w=0.52, h=0.11, x_c=0.0):
    """글자 없는 번호판: 앞면 (z_face) 바로 앞에 놓은 얇은 판 (흰 패치 UV). 중심 x는 x_c다."""
    center = [x_c, y_c, z_face]
    axes = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]
    return box_prim(glb, center, axes, [w / 2, h / 2, 0.006], uv, material)


def arch_span(yc, r_arch, y_min):
    """아치 원에서 높이 y_min 위에 놓인 호의 반각 (0은 꼭대기). y_min이 None이면 전체 원 (pi), 원 전체가 y_min 아래면 None."""
    if y_min is None:
        return math.pi
    c = (y_min - yc) / r_arch
    if c >= 1.0:
        return None
    return math.pi if c <= -1.0 else math.acos(c)


def arch_liner_prim(glb, x_sign, wall_x, yc, zc, r_arch, uv, material, seg=24, depth=0.24, y_min=None):
    """바퀴 아치 안쪽 라이너: 아치 원 (r_arch)을 따라 차체 안으로 파고 든 원통 면 (법선은 축 쪽). 차체 벽 바깥 1 cm에서 시작한다.
    y_min 아래의 호는 뺀다 (차체 아랫선 위쪽만 덮고, 그 아래는 타이어만 보인다). 덮을 호가 없으면 None."""
    half = arch_span(yc, r_arch, y_min)
    if half is None:
        return None
    x0 = x_sign * (wall_x + 0.01)
    x1 = x_sign * (wall_x - depth)
    tris, uvs = [], []
    seg = max(2, int(round(seg * half / math.pi)))
    ang = np.linspace(-half, half, seg + 1)
    for s in range(seg):
        a0, a1 = ang[s], ang[s + 1]
        am = 0.5 * (a0 + a1)
        ref = -np.array([0.0, math.cos(am), math.sin(am)])
        p0 = np.array([0.0, yc + r_arch * math.cos(a0), zc + r_arch * math.sin(a0)])
        p1 = np.array([0.0, yc + r_arch * math.cos(a1), zc + r_arch * math.sin(a1)])
        q = [[x0, *p0[1:]], [x0, *p1[1:]], [x1, *p1[1:]], [x1, *p0[1:]]]
        t, u = _quad(q, ref, [uv] * 4)
        tris += t
        uvs += u
    return _prim(glb, tris, uvs, material)


def ellipsoid_grid(center, radii, seg=12, rings=6):
    """타원체 격자: 정점 V, 법선 N, 삼각형 인덱스 idx (바깥을 보게 감았다)."""
    c = np.asarray(center, dtype=np.float64)
    r = np.asarray(radii, dtype=np.float64)
    verts, norms = [], []
    for i in range(rings + 1):
        th = math.pi * i / rings
        for j in range(seg + 1):
            ph = 2 * math.pi * j / seg
            d = np.array([math.sin(th) * math.cos(ph), math.cos(th), math.sin(th) * math.sin(ph)])
            verts.append(c + r * d)
            n = d / r
            norms.append(n / np.linalg.norm(n))
    idx = []
    for i in range(rings):
        for j in range(seg):
            a = i * (seg + 1) + j
            b, cc, dd = a + 1, a + seg + 1, a + seg + 2
            idx += [a, cc, b, b, cc, dd]
    V = np.asarray(verts)
    N = np.asarray(norms)
    idx = np.asarray(idx).reshape(-1, 3)
    p = V[idx]
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    bad = np.einsum("ij,ij->i", fn, N[idx].sum(axis=1)) < 0
    idx[bad] = idx[bad][:, [0, 2, 1]]
    return V, N, idx


def ellipsoid_prim(glb, center, radii, uv, material, seg=12, rings=6):
    """타원체 (축은 X, Y, Z 방향). 법선은 매끈하다."""
    V, N, idx = ellipsoid_grid(center, radii, seg, rings)
    uvs = np.tile(np.asarray(uv, dtype=np.float64), (len(V), 1))
    return make_primitive(glb, V, N, uvs, idx.reshape(-1), material)


def box_corners(center, half):
    """축에 맞춘 상자의 모서리 8점 (거리 검사용)."""
    c = np.asarray(center, dtype=np.float64)
    h = np.asarray(half, dtype=np.float64)
    return np.array([c + np.array([sx, sy, sz]) * h for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


def _clip_halfplane(poly, a, b, keep_left):
    """볼록 다각형을 직선 a->b의 왼쪽 (keep_left) 또는 오른쪽으로 자른다 (Sutherland-Hodgman)."""
    def side(p):
        s = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        return s if keep_left else -s
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        sp, sq = side(p), side(q)
        if sp >= 0:
            out.append(p)
        if (sp >= 0) != (sq >= 0):
            t = sp / (sp - sq)
            out.append(p + (q - p) * t)
    return out


def _bary(t2, p2):
    """삼각형 2D 좌표 t2 (3,2)에서 점 p2의 무게중심 좌표 (3,)."""
    m = np.array([t2[1] - t2[0], t2[2] - t2[0]]).T
    l12 = np.linalg.solve(m, p2 - t2[0])
    return np.array([1 - l12[0] - l12[1], l12[0], l12[1]])


def carve_arches(pos, nrm, uv, mat, side, arches, scale, M=64):
    """측면 삼각형을 아치 원 (반지름 scale * r, 64각형)으로 자른다. 원 안은 버리고, 걸친 삼각형은 원 밖 조각으로 바꾼다.
    pos (T,3,3), nrm (T,3,3), uv (T,3,2), mat (T,), side (T,) bool. 반환: 같은 형식의 새 배열 4개와 side."""
    pos, nrm, uv, mat, side = list(pos), list(nrm), list(uv), list(mat), list(side)
    for zc, yc, r in arches:
        R = scale * r
        ang = np.linspace(0, 2 * math.pi, M, endpoint=False)
        disc = np.stack([zc + R * np.cos(ang), yc + R * np.sin(ang)], axis=1)   # (z, y) 평면, 반시계
        nP, nN, nU, nM, nS = [], [], [], [], []
        for k in range(len(pos)):
            if not side[k]:
                nP.append(pos[k]); nN.append(nrm[k]); nU.append(uv[k]); nM.append(mat[k]); nS.append(False)
                continue
            t2 = pos[k][:, [2, 1]]
            d = np.linalg.norm(t2 - np.array([zc, yc]), axis=1)
            ins = d < R
            if ins.all():
                continue
            if not ins.any():
                nP.append(pos[k]); nN.append(nrm[k]); nU.append(uv[k]); nM.append(mat[k]); nS.append(True)
                continue
            cur = [t2[i] for i in range(3)]
            pieces = []
            for j in range(M):
                a, b = disc[j], disc[(j + 1) % M]
                outp = _clip_halfplane(cur, a, b, keep_left=False)
                if len(outp) >= 3:
                    pieces.append(outp)
                cur = _clip_halfplane(cur, a, b, keep_left=True)
                if len(cur) < 3:
                    break
            for poly in pieces:
                w = [_bary(t2, p) for p in poly]
                P = [np.array(wi) @ pos[k] for wi in w]
                N_ = [np.array(wi) @ nrm[k] for wi in w]
                U_ = [np.array(wi) @ uv[k] for wi in w]
                for i in range(1, len(poly) - 1):
                    tri = [P[0], P[i], P[i + 1]]
                    tn = [N_[0], N_[i], N_[i + 1]]
                    tu = [U_[0], U_[i], U_[i + 1]]
                    nP.append(np.array(tri)); nN.append(np.array(tn)); nU.append(np.array(tu))
                    nM.append(mat[k]); nS.append(True)
        pos, nrm, uv, mat, side = nP, nN, nU, nM, nS
    return np.asarray(pos), np.asarray(nrm), np.asarray(uv), np.asarray(mat), np.asarray(side)


def closest_on_mesh(P, tris, chunk=24):
    """점 P (Q,3)에서 삼각형 목록 tris (T,3,3)까지 가장 가까운 점을 찾는다 (Ericson 방식, 벡터화).
    반환: 거리 (Q,), 가장 가까운 점 (Q,3), 삼각형 번호 (Q,). 외부 패키지 없이 numpy만 쓴다."""
    P = np.asarray(P, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.float64)
    A, B, C = tris[None, :, 0], tris[None, :, 1], tris[None, :, 2]
    dists, pts, tids = [], [], []
    for q0 in range(0, len(P), chunk):
        Pq = P[q0:q0 + chunk, None, :]
        ab, ac = B - A, C - A
        ap, bp, cp = Pq - A, Pq - B, Pq - C
        d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
        d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
        d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
        va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
        den = va + vb + vc
        den = np.where(np.abs(den) < 1e-18, 1e-18, den)
        inside = A + ab * (vb / den)[..., None] + ac * (vc / den)[..., None]

        def seg(p0, p1):
            d = p1 - p0
            t = np.clip(((Pq - p0) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-18), 0, 1)
            return p0 + d * t[..., None]

        out = inside.copy()
        reg_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        reg_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        reg_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        out = np.where(reg_ab[..., None], seg(A, B), out)
        out = np.where(reg_ac[..., None], seg(A, C), out)
        out = np.where(reg_bc[..., None], seg(B, C), out)
        reg_c = (d6 >= 0) & (d5 <= d6)
        reg_b = (d3 >= 0) & (d4 <= d3)
        reg_a = (d1 <= 0) & (d2 <= 0)
        out = np.where(reg_c[..., None], np.broadcast_to(C, out.shape), out)
        out = np.where(reg_b[..., None], np.broadcast_to(B, out.shape), out)
        out = np.where(reg_a[..., None], np.broadcast_to(A, out.shape), out)
        dd = np.linalg.norm(out - Pq, axis=-1)
        best = dd.argmin(axis=1)
        rows = np.arange(len(best))
        dists.append(dd[rows, best])
        pts.append(out[rows, best])
        tids.append(best)
    return np.concatenate(dists), np.concatenate(pts), np.concatenate(tids)
