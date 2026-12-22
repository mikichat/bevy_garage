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


def plate_prim(glb, y_c, z_face, uv, material, w=0.52, h=0.11):
    """글자 없는 번호판: 앞면 (z_face) 바로 앞에 놓은 얇은 판 (흰 패치 UV)."""
    center = [0.0, y_c, z_face]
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


def wheel_prims(glb, radius, width, material, rim_frac=0.62, seg=24):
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
