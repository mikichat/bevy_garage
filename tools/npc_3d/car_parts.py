# 차량 작은 부품(사이드미러·번호판·문 손잡이·와이퍼), 입체 바퀴, 바퀴 아치 안쪽 라이너를 만든다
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


def mirror_prims(glb, x_sign, wall_x, y_m, z_m, uv, material):
    """사이드미러 본체: 차체 벽에서 바깥으로 나온 얇은 상자 (차체 색 재질, 흰 패치 UV)."""
    center = [x_sign * (wall_x + 0.06), y_m, z_m]
    axes = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]
    return box_prim(glb, center, axes, [0.06, 0.035, 0.07], uv, material)


def plate_prim(glb, y_c, z_face, uv, material, w=0.52, h=0.11, x_c=0.0):
    """글자 없는 번호판: 앞면 (z_face) 바로 앞에 놓은 얇은 판 (흰 패치 UV). 중심 x는 x_c다."""
    center = [x_c, y_c, z_face]
    axes = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]
    return box_prim(glb, center, axes, [w / 2, h / 2, 0.006], uv, material)


def handle_prim(glb, x_sign, wall_x, y_h, z_h, uv, material):
    """문 손잡이: 차체 옆면에 붙은 짧은 상자."""
    center = [x_sign * (wall_x + 0.01), y_h, z_h]
    axes = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]
    return box_prim(glb, center, axes, [0.01, 0.012, 0.06], uv, material)


def wiper_prim(glb, x_c, y_c, z_c, uv, material, length=0.46):
    """와이퍼 팔: 앞 유리 아래 가로로 놓은 가는 상자."""
    axes = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]
    return box_prim(glb, [x_c, y_c, z_c], axes, [length / 2, 0.008, 0.012], uv, material)


def arch_liner_prim(glb, x_sign, wall_x, yc, zc, r_arch, uv, material, seg=24, depth=0.24):
    """바퀴 아치 안쪽 라이너: 아치 원 (r_arch)을 따라 차체 안으로 파고 든 원통 면 (법선은 축 쪽). 차체 벽 바깥 1 cm에서 시작한다."""
    x0 = x_sign * (wall_x + 0.01)
    x1 = x_sign * (wall_x - depth)
    tris, uvs = [], []
    ang = np.linspace(0.0, 2 * math.pi, seg + 1)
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


def wheel_prims(glb, radius, width, material, rim_frac=0.62, seg=16):
    """입체 바퀴 두 개 (L, R 메시). 각 메시는 바퀴 전체를 담고, UV만 좌우 대칭으로 바꾼다.
    반환: {"L": prim, "R": prim} (같은 재질 'wheel')."""
    hw = width / 2
    k = 2 * 1.08 * radius
    ang = np.linspace(0, 2 * math.pi, seg + 1)
    rim_r = rim_frac * radius
    hub_r = 0.17 * radius
    lip_off = 0.03
    out = {}
    for name, mirror in (("L", False), ("R", True)):
        def disc_uv(p):
            uu = 0.5 + p[2] / k if mirror else 0.5 - p[2] / k
            return (float(np.clip(uu, 0.02, 0.96)), float(np.clip(0.5 - p[1] / k, 0.02, 0.96)))

        def pt(xv, rho, a):
            return np.array([xv, rho * math.cos(a), rho * math.sin(a)])

        tris, uvs = [], []
        X = np.array([1.0, 0.0, 0.0])
        for s in range(seg):
            a0, a1 = ang[s], ang[s + 1]
            # 트레드: 원통 띠 (UV 구석은 검은 텍셀 = 고무 트레드)
            q = [pt(-hw, radius, a0), pt(hw, radius, a0), pt(hw, radius, a1), pt(-hw, radius, a1)]
            t, u = _quad(q, np.array([0.0, math.cos((a0 + a1) / 2), math.sin((a0 + a1) / 2)]), [(0.985, 0.985)] * 4)
            tris += t; uvs += u
            for sx in (1.0, -1.0):
                xs = sx * hw
                # 옆면 고무 환: 림 바깥 ~ 타이어 바깥 (옆 사진 원판의 검은 고무)
                q = [pt(xs, rim_r, a0), pt(xs, radius, a0), pt(xs, radius, a1), pt(xs, rim_r, a1)]
                t, u = _quad(q, sx * X, [disc_uv(p) for p in q])
                tris += t; uvs += u
                # 림 입술: 림 면과 옆면 고무 환을 잇는 짧은 원통
                xr = sx * (hw - lip_off)
                q = [pt(xr, rim_r, a0), pt(xs, rim_r, a0), pt(xs, rim_r, a1), pt(xr, rim_r, a1)]
                t, u = _quad(q, np.array([0.0, math.cos((a0 + a1) / 2), math.sin((a0 + a1) / 2)]), [disc_uv(p) for p in q])
                tris += t; uvs += u
                # 림 면: 옆면보다 lip_off만큼 안쪽 원판 (부채꼴)
                c = np.array([xr, 0.0, 0.0])
                q = [c, pt(xr, rim_r, a0), pt(xr, rim_r, a1)]
                t, u = _tri(q[0], q[1], q[2], sx * X, [disc_uv(p) for p in q])
                tris += t; uvs += u
        for sx in (1.0, -1.0):
            xr = sx * (hw - lip_off)
            # 허브 캡: 작은 원판과 짧은 벽
            for s in range(seg):
                a0, a1 = ang[s], ang[s + 1]
                xh = sx * (hw - 0.005)
                c = np.array([xh, 0.0, 0.0])
                q = [c, pt(xh, hub_r, a0), pt(xh, hub_r, a1)]
                t, u = _tri(q[0], q[1], q[2], sx * X, [disc_uv(p) for p in q])
                tris += t; uvs += u
            # 림 살 5개: 림 면 위에 얕게 솟은 상자 (바깥 면이 림 면보다 2 cm 나온다)
            for sp in range(5):
                a = 2 * math.pi * sp / 5 + 0.3
                ur = np.array([0.0, math.cos(a), math.sin(a)])
                ut = np.array([0.0, -math.sin(a), math.cos(a)])
                rc = 0.5 * (hub_r + rim_r)
                center = np.array([sx * (hw - lip_off + 0.01), 0.0, 0.0]) + rc * ur
                axes = [X * sx, ur, ut]
                half = [0.02, 0.5 * (rim_r - hub_r), 0.045 * radius]
                box_t, box_u = _box(center, axes, half, disc_uv(center))
                tris += box_t; uvs += box_u
        out[name] = _prim(glb, tris, uvs, material)
    return out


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


def mirror_parts(glb, sign, P, uv, material, radii=(0.05, 0.04, 0.075), stalk=0.012, seg=10, rings=5):
    """사이드미러: 차체 표면 점 P에서 짧은 받침대를 뻗고 그 끝에 타원체 하우징을 단다. 반환: (prim 목록, 검사용 점)."""
    P = np.asarray(P, dtype=np.float64)
    rx = radii[0]
    C = P + np.array([sign * rx, 0.0, 0.0])
    axes = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]
    stalk_c = P + np.array([sign * rx / 2, 0.0, 0.0])
    prims = [ellipsoid_prim(glb, C, radii, uv, material, seg=seg, rings=rings),
             box_prim(glb, stalk_c, axes, [rx / 2, stalk, stalk], uv, material)]
    V, _, _ = ellipsoid_grid(C, radii, seg=seg, rings=rings)
    pts = np.vstack([V, P[None, :], box_corners(stalk_c, [rx / 2, stalk, stalk])])
    return prims, pts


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


def _split_poly(verts, inside):
    """정점 (위치, 법선, UV, 장 값) 목록을 장 값 >= 0 쪽 (inside) 또는 < 0 쪽으로 자른다. 교점은 선형 보간."""
    out = []
    n = len(verts)
    for i in range(n):
        a, b = verts[i], verts[(i + 1) % n]
        ia = (a[3] >= 0) == inside
        ib = (b[3] >= 0) == inside
        if ia:
            out.append(a)
        if ia != ib:
            t = a[3] / (a[3] - b[3])
            out.append(tuple(np.asarray(a[k]) + (np.asarray(b[k]) - np.asarray(a[k])) * t for k in range(4)))
    return out


def split_by_field(pos, nrm, uv, fld):
    """삼각형 하나를 장 값 fld (3,)의 0 등고선으로 나눈다. 반환: (안쪽 조각 목록, 바깥 조각 목록), 조각은 (pos, nrm, uv) 삼각형."""
    verts = [(pos[i], nrm[i], uv[i], float(fld[i])) for i in range(3)]
    res = []
    for inside in (True, False):
        pieces = []
        poly = _split_poly(verts, inside)
        for k in range(1, len(poly) - 1):
            tri = [poly[0], poly[k], poly[k + 1]]
            pieces.append((np.array([t[0] for t in tri]), np.array([t[1] for t in tri]), np.array([t[2] for t in tri])))
        res.append(pieces)
    return res[0], res[1]
