# 레이스카 본체(assets/race_car.glb)와 바퀴(assets/race_wheel.glb)를 절차적으로 생성하는 스크립트
"""Builds a detailed open-wheel race car and its wheel as GLB files.

Geometry conventions match the game physics (CarSpec::default):
  * body origin at the collider centre, +Z forward, +Y up, half extents 1.0 x 0.35 x 2.2 m
  * wheel centres at (+-0.73, -0.06, +-1.35), radius 0.35 m, width 0.34 m
  * ground plane lies at y = -0.41 relative to the body origin
  * the wheel scene is unit-sized: axle along local Y, radius 0.5 in XZ, width 1.0

Run:
  target/npc_3d/venv/Scripts/python.exe tools/race_car/build_race_car.py
"""
import io
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools", "npc_3d"))
from glb_writer import GlbBuilder, make_primitive  # noqa: E402

TAU = 2.0 * math.pi
ASSETS = os.path.join(ROOT, "assets")

# ---------------------------------------------------------------------------
# small geometry toolkit
# ---------------------------------------------------------------------------


def _norm(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


class Geo:
    __slots__ = ("pos", "nrm", "uv", "tri")

    def __init__(self, pos, nrm, uv, tri):
        self.pos = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
        self.nrm = np.asarray(nrm, dtype=np.float64).reshape(-1, 3)
        self.uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        self.tri = np.asarray(tri, dtype=np.int64).reshape(-1, 3)


def fix_winding(pos, nrm, tri):
    """Orients every triangle so its geometric normal agrees with its vertex normals."""
    tri = np.asarray(tri, dtype=np.int64).reshape(-1, 3).copy()
    a = pos[tri[:, 0]]
    b = pos[tri[:, 1]]
    c = pos[tri[:, 2]]
    gn = np.cross(b - a, c - a)
    keep = np.linalg.norm(gn, axis=1) > 1e-13
    tri = tri[keep]
    gn = gn[keep]
    vn = nrm[tri[:, 0]] + nrm[tri[:, 1]] + nrm[tri[:, 2]]
    flip = np.einsum("ij,ij->i", gn, vn) < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return tri


class Builder:
    """Collects per-material geometry and merges it into one mesh."""

    def __init__(self):
        self.parts = {}

    def add(self, material, geo):
        if geo is None or len(geo.tri) == 0:
            return
        if not (len(geo.nrm) == len(geo.uv) == len(geo.pos)):
            raise ValueError(f"{material}: pos/nrm/uv counts differ {len(geo.pos)}/{len(geo.nrm)}/{len(geo.uv)}")
        geo.tri = fix_winding(geo.pos, geo.nrm, geo.tri)
        self.parts.setdefault(material, []).append(geo)

    def add_tri(self, material, pos, nrm, uv, tri):
        self.add(material, Geo(pos, nrm, uv, tri))

    def merged(self, material):
        geos = self.parts.get(material, [])
        if not geos:
            return None
        pos, nrm, uv, tri = [], [], [], []
        off = 0
        for g in geos:
            pos.append(g.pos)
            nrm.append(g.nrm)
            uv.append(g.uv)
            tri.append(g.tri + off)
            off += len(g.pos)
        return (
            np.vstack(pos),
            np.vstack(nrm),
            np.vstack(uv),
            np.vstack(tri),
        )

    def tri_count(self):
        return sum(len(g.tri) for gs in self.parts.values() for g in gs)

    def vert_count(self):
        return sum(len(g.pos) for gs in self.parts.values() for g in gs)


def mirror_x(geo):
    p = geo.pos.copy()
    n = geo.nrm.copy()
    p[:, 0] *= -1.0
    n[:, 0] *= -1.0
    return Geo(p, n, geo.uv.copy(), geo.tri.copy())


def loft(rings, u=None, v=None, closed_ring=True, loop_i=False, uv_grid=None, outward_ref=None):
    """Skin a grid of rings (ni, ncol, 3) with smooth normals oriented outward.

    closed_ring: ncol includes a duplicated seam column; columns wrap for tangents.
    loop_i: stations wrap around (revolve / torus).
    outward_ref: optional (ni, ncol, 3) direction used to orient normals; default is
                 away from each ring's centroid.
    """
    P = np.asarray(rings, dtype=np.float64)
    ni, ncol, _ = P.shape
    dPdj = np.zeros_like(P)
    if closed_ring:
        M = ncol - 1
        for j in range(ncol):
            jj = j % M
            dPdj[:, j] = P[:, (jj + 1) % M] - P[:, (jj - 1) % M]
    else:
        dPdj[:, 1:-1] = P[:, 2:] - P[:, :-2]
        dPdj[:, 0] = P[:, 1] - P[:, 0]
        dPdj[:, -1] = P[:, -1] - P[:, -2]
    if loop_i:
        dPdi = np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0)
    else:
        dPdi = np.zeros_like(P)
        if ni > 2:
            dPdi[1:-1] = P[2:] - P[:-2]
        dPdi[0] = P[1] - P[0]
        dPdi[-1] = P[-1] - P[-2]
    n = np.cross(dPdj, dPdi)
    if outward_ref is None:
        ref = P - P.mean(axis=1, keepdims=True)
    else:
        ref = np.asarray(outward_ref, dtype=np.float64)
    s = np.sign(np.einsum("ijk,ijk->ij", n, ref))
    s[s == 0] = 1.0
    n = n * s[..., None]
    ln = np.linalg.norm(n, axis=2)
    bad = ln < 1e-12
    if bad.any():
        n[bad] = ref[bad]
    n = _norm(n)

    tris = []
    for i in range(ni if loop_i else ni - 1):
        i2 = (i + 1) % ni
        for j in range(ncol - 1):
            a = i * ncol + j
            b = i * ncol + j + 1
            d = i2 * ncol + j
            c = i2 * ncol + j + 1
            tris.append((a, b, c))
            tris.append((a, c, d))
    if uv_grid is not None:
        uv = np.asarray(uv_grid, dtype=np.float64).reshape(-1, 2)
    else:
        if u is None:
            u = np.linspace(0.0, 1.0, ncol)
        if v is None:
            v = np.linspace(0.0, 1.0, ni)
        uu, vv = np.meshgrid(np.asarray(u), np.asarray(v))
        uv = np.stack([uu.ravel(), vv.ravel()], axis=1)
    return Geo(P.reshape(-1, 3), n.reshape(-1, 3), uv, tris)


def superellipse_ring(cx, cy, z, hw, hh, n=3.0, M=32):
    t = np.linspace(0.0, TAU, M + 1)
    c = np.cos(t)
    s = np.sin(t)
    x = cx + hw * np.sign(c) * np.abs(c) ** (2.0 / n)
    y = cy + hh * np.sign(s) * np.abs(s) ** (2.0 / n)
    return np.stack([x, y, np.full(M + 1, z)], axis=1)


def superellipse_2d(cx, cy, hw, hh, n=2.4, M=32):
    t = np.linspace(0.0, TAU, M + 1)
    c = np.cos(t)
    s = np.sin(t)
    x = cx + hw * np.sign(c) * np.abs(c) ** (2.0 / n)
    y = cy + hh * np.sign(s) * np.abs(s) ** (2.0 / n)
    return np.stack([x, y], axis=1)


def cap_ring(ring, direction, uv_scale=1.0, uv_center=(0.5, 0.5), flat_uv=False):
    """Flat triangle-fan cap for a convex ring."""
    pts = np.asarray(ring, dtype=np.float64)
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    M = len(pts)
    c = pts.mean(axis=0)
    pos = np.vstack([c, pts])
    n = _norm(np.asarray(direction, dtype=np.float64))
    nrm = np.tile(n, (M + 1, 1))
    uv = np.zeros((M + 1, 2))
    uv[0] = uv_center
    uv[1:] = np.asarray(uv_center) + (pts[:, :2] - c[:2]) * uv_scale
    tri = [(0, 1 + j, 1 + (j + 1) % M) for j in range(M)]
    return Geo(pos, nrm, uv, tri)


def ear_clip(poly):
    """Returns triangles (indices into poly) of a simple 2D polygon."""
    pts = np.asarray(poly, dtype=np.float64)
    n = len(pts)
    area = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    idx = list(range(n))
    if area < 0:
        idx.reverse()
    tris = []
    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        ear = False
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = pts[i0], pts[i1], pts[i2]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-12:
                continue
            inside = False
            for m in idx:
                if m in (i0, i1, i2):
                    continue
                p = pts[m]
                d1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
                d2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0])
                d3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0])
                if d1 >= -1e-12 and d2 >= -1e-12 and d3 >= -1e-12:
                    inside = True
                    break
            if inside:
                continue
            tris.append((i0, i1, i2))
            del idx[k]
            ear = True
            break
        if not ear:
            break
    if len(idx) == 3:
        tris.append(tuple(idx))
    return tris


def cap_poly(pts3d, direction, uv=None, uv_scale=1.0):
    """Flat cap for any simple (possibly concave) planar polygon in 3D."""
    pts = np.asarray(pts3d, dtype=np.float64)
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    n = _norm(np.asarray(direction, dtype=np.float64))
    # drop the axis most aligned with the normal to get a 2D projection
    ax = int(np.argmax(np.abs(n)))
    keep = [i for i in range(3) if i != ax]
    poly2 = pts[:, keep]
    tris2 = ear_clip(poly2)
    pos = pts.copy()
    nrm = np.tile(n, (len(pts), 1))
    if uv is None:
        uv = np.zeros((len(pts), 2))
        uv[:, 0] = 0.5 + (poly2[:, 0] - poly2[:, 0].mean()) * uv_scale
        uv[:, 1] = 0.5 + (poly2[:, 1] - poly2[:, 1].mean()) * uv_scale
    return Geo(pos, nrm, np.asarray(uv, dtype=np.float64), tris2)


def crisp_outline(outline, sharp_deg=35.0):
    """Closed (z, y) outline -> points and outward normals, without the closing duplicate.
    A corner turning more than sharp_deg is listed twice, once with each face's normal, so the
    corner stays crisp; the duplicate points make zero-area triangles that fix_winding drops."""
    p = np.asarray(outline, dtype=np.float64)
    if np.allclose(p[0], p[-1]):
        p = p[:-1]
    q = np.roll(p, -1, axis=0)
    d = q - p
    area2 = np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1])
    s = 1.0 if area2 > 0 else -1.0
    seg_n = s * np.stack([d[:, 1], -d[:, 0]], axis=1)
    seg_n /= np.linalg.norm(seg_n, axis=1, keepdims=True)
    cos_sharp = math.cos(math.radians(sharp_deg))
    pts, nrm = [], []
    for k in range(len(p)):
        prev_n, next_n = seg_n[k - 1], seg_n[k]
        if float(np.dot(prev_n, next_n)) < cos_sharp:
            pts += [p[k], p[k]]
            nrm += [prev_n, next_n]
        else:
            m = prev_n + next_n
            pts.append(p[k])
            nrm.append(m / np.linalg.norm(m))
    return np.array(pts), np.array(nrm)


def extrude_plate_yz(outline_zy, thickness, x_center=0.0, mat_edge="carbon", mat_face="carbon",
                     face_uv_fn=None, edge_uv_scale=4.0, builder=None, cap_mat_plus=None,
                     cap_mat_minus=None, uv_fn_side=None):
    """Extrudes a (z,y) outline along X with crisp caps and a rim wall whose normals come from the outline."""
    outline = np.asarray(outline_zy, dtype=np.float64)
    h = thickness * 0.5
    # loft signs normals by the centroid, which flips thin-plate corners; use the outline normals
    pts, nrm = crisp_outline(outline)
    rings = []
    for x in (x_center - h, x_center + h):
        ring = np.column_stack([np.full(len(pts), x), pts[:, 1], pts[:, 0]])
        rings.append(np.vstack([ring, ring[0]]))
    if uv_fn_side is not None:
        side = loft(rings, uv_grid=None)
        uv = np.array([uv_fn_side(p) for p in side.pos])
        side.uv = uv
        side = Geo(side.pos, side.nrm, uv, side.tri)
    else:
        side = loft(rings)
        side.uv = side.uv * edge_uv_scale
    rows = np.zeros((len(pts) + 1, 3))
    rows[:-1, 1] = nrm[:, 1]
    rows[:-1, 2] = nrm[:, 0]
    rows[-1] = rows[0]
    side = Geo(side.pos, np.vstack([rows, rows]), side.uv, side.tri)
    builder.add(mat_edge, side)
    # caps
    for x, direction, mat, fn in (
        (x_center - h, (-1.0, 0.0, 0.0), cap_mat_minus or mat_face, face_uv_fn),
        (x_center + h, (1.0, 0.0, 0.0), cap_mat_plus or mat_face, face_uv_fn),
    ):
        pts = np.column_stack([np.full(len(outline), x), outline[:, 1], outline[:, 0]])
        uv = None
        if fn is not None:
            uv = np.array([fn(p) for p in pts])
        builder.add(mat, cap_poly(pts, direction, uv=uv))


def extrude_plate_xz(outline_xz, y0, y1, mat="carbon", builder=None, edge_mat=None, uv_scale=2.0):
    """Extrudes an (x,z) outline vertically between y0 and y1."""
    outline = np.asarray(outline_xz, dtype=np.float64)

    def ring(y):
        r = np.column_stack([outline[:, 0], np.full(len(outline), y), outline[:, 1]])
        return np.vstack([r, r[0]])

    side = loft([ring(y0), ring(y1)])
    side.uv *= uv_scale
    builder.add(edge_mat or mat, side)
    for y, direction in ((y0, (0.0, -1.0, 0.0)), (y1, (0.0, 1.0, 0.0))):
        pts = np.column_stack([outline[:, 0], np.full(len(outline), y), outline[:, 1]])
        builder.add(mat, cap_poly(pts, direction))


def sweep(points, radii, sides=10, ratio=1.0, caps=(True, True), closed=False, uv_scale=(1.0, 1.0),
          plane_normal=None):
    """Sweeps an elliptic section along a 3D polyline using parallel-transport frames.
    For a closed planar loop pass its plane normal: the frame then stays in the plane and closes exactly."""
    pts = np.asarray(points, dtype=np.float64)
    K = len(pts)
    T = np.zeros_like(pts)
    if closed:
        T = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    else:
        T[1:-1] = pts[2:] - pts[:-2]
        T[0] = pts[1] - pts[0]
        T[-1] = pts[-1] - pts[-2]
    T = _norm(T)
    N = np.zeros_like(pts)
    n0 = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(n0, T[0])) > 0.9:
        n0 = np.array([0.0, 1.0, 0.0])
    if plane_normal is not None:
        n0 = _norm(np.asarray(plane_normal, dtype=np.float64))
    N[0] = _norm(np.cross(T[0], n0))
    for i in range(1, K):
        v = N[i - 1] - T[i] * np.dot(N[i - 1], T[i])
        if np.linalg.norm(v) < 1e-8:
            v = np.cross(T[i], n0)
        N[i] = _norm(v)
    B = np.cross(T, N)
    rr = np.asarray(radii, dtype=np.float64)
    if rr.ndim == 0:
        rr = np.full(K, float(rr))
    elif len(rr) != K:
        rr = np.interp(np.linspace(0.0, 1.0, K), np.linspace(0.0, 1.0, len(rr)), rr)
    rx = rr
    ry = rr * ratio
    M = sides
    t = np.linspace(0.0, TAU, M + 1)
    ct, st = np.cos(t), np.sin(t)
    P = np.zeros((K, M + 1, 3))
    Nn = np.zeros((K, M + 1, 3))
    for i in range(K):
        P[i] = pts[i] + rx[i] * ct[:, None] * N[i] + ry[i] * st[:, None] * B[i]
        loc = ry[i] * ct[:, None] * N[i] + rx[i] * st[:, None] * B[i] if False else None
        # ellipse normal in (N,B) plane
        n_i = ry[i] * ct[:, None] * N[i] + rx[i] * st[:, None] * B[i]
        Nn[i] = _norm(n_i)
    tris = []
    for i in range(K if closed else K - 1):
        i2 = (i + 1) % K
        for j in range(M):
            a = i * (M + 1) + j
            b = i * (M + 1) + j + 1
            d = i2 * (M + 1) + j
            c = i2 * (M + 1) + j + 1
            tris.append((a, b, c))
            tris.append((a, c, d))
    uu, vv = np.meshgrid(np.linspace(0, 1, M + 1), np.linspace(0, 1, K))
    uv = np.stack([uu.ravel() * uv_scale[0], vv.ravel() * uv_scale[1]], axis=1)
    geo = [Geo(P.reshape(-1, 3), Nn.reshape(-1, 3), uv, tris)]
    if caps[0] and not closed:
        geo.append(cap_ring(P[0, :-1], -T[0]))
    if caps[1] and not closed:
        geo.append(cap_ring(P[-1, :-1], T[-1]))
    if len(geo) == 1:
        return geo[0]
    out = None
    for g in geo:
        if out is None:
            out = g
        else:
            off = len(out.pos)
            out = Geo(
                np.vstack([out.pos, g.pos]),
                np.vstack([out.nrm, g.nrm]),
                np.vstack([out.uv, g.uv]),
                np.vstack([out.tri, g.tri + off]),
            )
    return out


def catmull_rom(points, samples=8):
    pts = np.asarray(points, dtype=np.float64)
    P = np.vstack([pts[0], pts, pts[-1]])
    out = []
    for i in range(len(pts) - 1):
        p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        for t in np.linspace(0.0, 1.0, samples, endpoint=False):
            t2 = t * t
            t3 = t2 * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(pts[-1])
    return np.array(out)


def ellipsoid(center, radii, nu=20, nv=12, v_range=(0.0, math.pi)):
    """UV ellipsoid with analytic smooth normals."""
    cx, cy, cz = center
    rx, ry, rz = radii
    v0, v1 = v_range
    lat = np.linspace(v0, v1, nv)
    lon = np.linspace(0.0, TAU, nu + 1)
    rings = []
    for la in lat:
        sl, cl = math.sin(la), math.cos(la)
        ring = []
        for lo in lon:
            ring.append((cx + rx * sl * math.cos(lo), cy + ry * cl, cz + rz * sl * math.sin(lo)))
        rings.append(ring)
    P = np.array(rings)
    dPdu = np.zeros_like(P)
    dPdu[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dPdu[:, 0] = P[:, 1] - P[:, 0]
    dPdu[:, -1] = P[:, -1] - P[:, -2]
    dPdv = np.zeros_like(P)
    dPdv[1:-1] = P[2:] - P[:-2]
    dPdv[0] = P[1] - P[0]
    dPdv[-1] = P[-1] - P[-2]
    n = np.cross(dPdu, dPdv)
    ref = P - np.array([cx, cy, cz])
    s = np.sign(np.einsum("ijk,ijk->ij", n, ref))
    s[s == 0] = 1.0
    n = _norm(n * s[..., None])
    tris = []
    for i in range(len(lat) - 1):
        for j in range(nu):
            a = i * (nu + 1) + j
            b = a + 1
            d = (i + 1) * (nu + 1) + j
            c = d + 1
            tris.append((a, b, c))
            tris.append((a, c, d))
    uu, vv = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv))
    uv = np.stack([uu.ravel(), vv.ravel()], axis=1)
    return Geo(P.reshape(-1, 3), n.reshape(-1, 3), uv, tris)


def rounded_rect_outline(x0, x1, y0, y1, r, seg=5):
    """CCW outline of a rounded rectangle in 2D (x,y)."""
    r = min(r, (x1 - x0) * 0.5, (y1 - y0) * 0.5)
    pts = []
    corners = [
        (x1 - r, y1 - r, 0.0, math.pi * 0.5),
        (x0 + r, y1 - r, math.pi * 0.5, math.pi),
        (x0 + r, y0 + r, math.pi, math.pi * 1.5),
        (x1 - r, y0 + r, math.pi * 1.5, math.pi * 2.0),
    ]
    for cx, cy, a0, a1 in corners:
        for k in range(seg + 1):
            a = a0 + (a1 - a0) * k / seg
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return np.array(pts)


# ---------------------------------------------------------------------------
# textures
# ---------------------------------------------------------------------------

RED_SRGB = (196, 33, 33)
WHITE_SRGB = (238, 238, 236)
INK_SRGB = (18, 18, 20)


def png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def font(size):
    for name in ("impact.ttf", "arialbd.ttf", "bahnschrift.ttf"):
        p = os.path.join("C:/Windows/Fonts", name)
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def texture_carbon(size=128):
    arr = np.zeros((size, size, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    cell = 8
    twill = ((xx // cell) + (yy // cell)) % 4
    band = ((xx // cell) - (yy // cell)) % 4
    dark = np.array([22, 23, 26], dtype=np.float32)
    mid = np.array([32, 34, 38], dtype=np.float32)
    light = np.array([42, 45, 50], dtype=np.float32)
    mask = ((twill == 0) | (twill == 1))
    arr[:] = dark
    arr[mask] = mid
    arr[mask & (band == 0)] = light
    # subtle thread striping
    weave = 0.88 + 0.12 * np.cos(xx * math.pi / 2.0) * np.cos(yy * math.pi / 2.0)
    arr = np.clip(arr * weave[..., None], 0, 255).astype(np.uint8)
    return png_bytes(Image.fromarray(arr, "RGB"))


def draw_number(img, text, cx, cy, size, outline=6):
    d = ImageDraw.Draw(img)
    f = font(size)
    box = d.textbbox((0, 0), text, font=f, stroke_width=outline)
    w = box[2] - box[0]
    h = box[3] - box[1]
    x = cx - w * 0.5 - box[0]
    y = cy - h * 0.5 - box[1]
    if outline > 0:
        d.text((x, y), text, font=f, fill=WHITE_SRGB, stroke_width=outline, stroke_fill=INK_SRGB)
    else:
        d.text((x, y), text, font=f, fill=WHITE_SRGB)
    return (x, y, w, h)


def texture_stripes(W=512, H=1024):
    img = Image.new("RGB", (W, H), RED_SRGB)
    d = ImageDraw.Draw(img)
    uc = W * 0.25  # top centre of the loft ring
    for off in (-14, 14):
        d.rectangle([uc + off - 6, 0, uc + off + 6, H], fill=WHITE_SRGB)
    # thin dark pinstripes outside the white pair
    for off in (-25, 25):
        d.rectangle([uc + off - 2, 0, uc + off + 2, H], fill=INK_SRGB)
    return png_bytes(img)


def texture_top_number(W=1024, H=256):
    img = Image.new("RGB", (W, H), RED_SRGB)
    d = ImageDraw.Draw(img)
    for x in (int(W * 0.10), int(W * 0.90)):
        d.rectangle([x - 10, 0, x + 10, H], fill=WHITE_SRGB)
    draw_number(img, "07", W * 0.5, H * 0.5, int(H * 0.72), outline=6)
    return png_bytes(img)


def texture_endplate_number(size=512):
    img = Image.new("RGB", (size, size), RED_SRGB)
    d = ImageDraw.Draw(img)
    d.rectangle([10, 10, size - 10, 10 + 26], fill=WHITE_SRGB)
    d.rectangle([10, size - 36, size - 10, size - 10], fill=WHITE_SRGB)
    draw_number(img, "07", size * 0.5, size * 0.50, int(size * 0.52), outline=5)
    return png_bytes(img)


# ---------------------------------------------------------------------------
# material sets
# ---------------------------------------------------------------------------


def mat_pbr(color, metallic, roughness, **extra):
    m = {
        "pbrMetallicRoughness": {
            "baseColorFactor": [float(color[0]), float(color[1]), float(color[2]), 1.0],
            "metallicFactor": float(metallic),
            "roughnessFactor": float(roughness),
        }
    }
    m.update(extra)
    return m


def add_texture(glb, data, name, wrap_s=10497, wrap_t=10497, mime="image/png"):
    img = glb.add_image(data, mime, name=name)
    samp = glb.add_sampler(wrap_s=wrap_s, wrap_t=wrap_t)
    return glb.add_texture(img, samp)


def tex_material(tex_index, metallic, roughness, **extra):
    m = {
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": int(tex_index)},
            "metallicFactor": float(metallic),
            "roughnessFactor": float(roughness),
        }
    }
    m.update(extra)
    return m


def write_glb(path, builder, material_defs, mesh_name, node_name):
    glb = GlbBuilder()
    for name, (defn, textures) in material_defs.items():
        idx = {}
        for key, data in textures.items():
            idx[key] = add_texture(glb, data, key)
        m = dict(defn(idx) if callable(defn) else defn)
        m["name"] = name
        glb.add_material(m)
    mat_index = {name: i for i, name in enumerate(material_defs.keys())}
    prims = []
    for name in material_defs.keys():
        merged = builder.merged(name)
        if merged is None:
            continue
        pos, nrm, uv, tri = merged
        prims.append(make_primitive(glb, pos.astype(np.float32), nrm.astype(np.float32),
                                    uv.astype(np.float32), tri.reshape(-1), mat_index[name]))
    mesh = glb.add_mesh(prims, mesh_name)
    node = glb.add_node({"name": node_name, "mesh": mesh})
    glb.gltf["scenes"][0]["nodes"] = [node]
    if any("extensions" in (glb.gltf["materials"][i]) for i in range(len(glb.gltf["materials"]))):
        glb.gltf["extensionsUsed"] = ["KHR_materials_emissive_strength"]
    data = glb.build()
    with open(path, "wb") as f:
        f.write(data)
    return len(data)


# ---------------------------------------------------------------------------
# wheel: unit model (axle local Y, radius 0.5 in XZ, width 1.0)
# ---------------------------------------------------------------------------


def build_wheel():
    b = Builder()
    # --- tire: revolve a closed cross-section around Y
    # profile (radius, y), one loop; includes three circumferential tread grooves
    prof = []
    half = [
        (0.335, 0.440), (0.365, 0.487), (0.405, 0.498),
        (0.450, 0.490), (0.482, 0.455), (0.498, 0.400),
    ]
    # tread from y=+0.365 to y=-0.365 with 3 grooves
    tread = [(0.500, 0.365)]
    for y0 in (0.235, 0.0, -0.235):
        hw = 0.040
        tread += [(0.500, y0 + hw + 0.022), (0.480, y0 + hw), (0.480, y0 - hw), (0.500, y0 - hw - 0.022)]
    tread.append((0.500, -0.365))
    # assemble loop: +y bead -> +y sidewall -> +y shoulder (+0.365) -> tread -> -y shoulder -> ...
    # closed loop: the last point closes the inner bead wall back to the first point
    prof = [(0.335, 0.440)] + half[1:] + tread + [(r, -y) for (r, y) in reversed(half[1:])] + [(0.335, -0.440)]
    prof = np.array(prof)
    # outward normal of each segment (-dy, dr), averaged at each point; loft's centre-based sign
    # flips the normals of the groove walls and floor inward, which made the tread see-through
    seg = np.roll(prof, -1, axis=0) - prof
    seg_n = np.stack([-seg[:, 1], seg[:, 0]], axis=1)
    seg_n /= np.linalg.norm(seg_n, axis=1, keepdims=True)
    pt_n = seg_n + np.roll(seg_n, 1, axis=0)
    pt_n /= np.linalg.norm(pt_n, axis=1, keepdims=True)
    M = 28
    rings = []
    nrms = []
    for th in np.linspace(0.0, TAU, M, endpoint=False):
        c, s = math.cos(th), math.sin(th)
        ring = np.column_stack([prof[:, 0] * c, prof[:, 1], prof[:, 0] * s])
        rings.append(np.vstack([ring, ring[0]]))
        nrm = np.column_stack([pt_n[:, 0] * c, pt_n[:, 1], pt_n[:, 0] * s])
        nrms.append(np.vstack([nrm, nrm[0]]))
    tire = loft(rings, loop_i=True)
    b.add("rubber", Geo(tire.pos, np.array(nrms).reshape(-1, 3), tire.uv, tire.tri))

    # --- rim barrel: closed revolved section (lips + inner barrel)
    rim_prof = np.array([
        (0.335, 0.410), (0.352, 0.436), (0.345, 0.452), (0.318, 0.448),
        (0.300, 0.400), (0.300, -0.400), (0.318, -0.448), (0.345, -0.452),
        (0.352, -0.436), (0.335, -0.410), (0.322, -0.360), (0.322, 0.360),
    ])
    Mr = 16
    rim_pts, rim_nrm = crisp_outline(rim_prof)  # (r, y) loop with outward normals, as in the tire
    ring_r, rim_nrms = [], []
    for th in np.linspace(0.0, TAU, Mr, endpoint=False):
        c, s = math.cos(th), math.sin(th)
        ring = np.column_stack([rim_pts[:, 0] * c, rim_pts[:, 1], rim_pts[:, 0] * s])
        ring_r.append(np.vstack([ring, ring[0]]))
        nrm = np.column_stack([rim_nrm[:, 0] * c, rim_nrm[:, 1], rim_nrm[:, 0] * s])
        rim_nrms.append(np.vstack([nrm, nrm[0]]))
    rim = loft(ring_r, loop_i=True)
    b.add("rim_graphite", Geo(rim.pos, np.array(rim_nrms).reshape(-1, 3), rim.uv, rim.tri))

    # --- outer rim lip accent rings (silver) at both ends
    for sy in (1.0, -1.0):
        ring_pts = []
        r_in, r_out = 0.335, 0.356
        y_in, y_out = sy * 0.438, sy * 0.455
        for th in np.linspace(0.0, TAU, Mr, endpoint=False):
            c, s = math.cos(th), math.sin(th)
            ring_pts.append(np.array([
                [r_in * c, y_in, r_in * s], [r_out * c, y_out, r_out * s],
                [r_out * c, y_out - sy * 0.004, r_out * s], [r_in * c, y_in - sy * 0.004, r_in * s],
            ]))
        rings = np.array(ring_pts)
        # build as strips between two circles
        pos = []
        nrm = []
        tri = []
        for i in range(Mr):
            th = TAU * i / Mr
            c, s = math.cos(th), math.sin(th)
            base = len(pos)
            for (r, y) in ((r_in, y_in), (r_out, y_out), (r_out, y_out - sy * 0.004), (r_in, y_in - sy * 0.004)):
                pos.append((r * c, y, r * s))
                nrm.append((0.0, sy, 0.0))
            i2 = (i + 1) % Mr
            th2 = TAU * i2 / Mr
            c2, s2 = math.cos(th2), math.sin(th2)
            # duplicate next station vertices so strips do not share across seam
        # simpler: loft closed ring in the radial-y plane? use explicit revolved quad strips
        pos = []
        nrm = []
        tri = []
        for i in range(Mr):
            th1 = TAU * i / Mr
            th2 = TAU * (i + 1) / Mr
            c1, s1 = math.cos(th1), math.sin(th1)
            c2, s2 = math.cos(th2), math.sin(th2)
            quad = [
                ((r_in * c1, y_in, r_in * s1), (r_in * c2, y_in, r_in * s2)),
                ((r_out * c1, y_out, r_out * s1), (r_out * c2, y_out, r_out * s2)),
            ]
            base = len(pos)
            pos += [quad[0][0], quad[0][1], quad[1][1], quad[1][0]]
            nrm += [(0.0, sy, 0.0)] * 4
            tri += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
        b.add("silver", Geo(pos, nrm, np.zeros((len(pos), 2)), tri))

    # --- color band on the tire sidewall (both faces): follows the sidewall curve, 4 mm proud of it
    band_src = [(0.405, 0.498), (0.450, 0.490), (0.482, 0.455)]
    for sy in (1.0, -1.0):
        pts_rz = np.array([(r, sy * y) for (r, y) in band_src])
        if sy < 0:
            pts_rz = pts_rz[::-1]  # reverse so the offset normal still points outward
        t = np.gradient(pts_rz, axis=0)
        n_rz = np.stack([-t[:, 1], t[:, 0]], axis=1)
        n_rz /= np.linalg.norm(n_rz, axis=1, keepdims=True)
        off_rz = pts_rz + 0.004 * n_rz
        pos, nrm, tri = [], [], []
        for i in range(M):  # same facet count as the tire, so chord sag stays below the 4 mm offset
            th1 = TAU * i / M
            th2 = TAU * (i + 1) / M
            for k in range(len(off_rz) - 1):
                base = len(pos)
                for kk, th in ((k, th1), (k, th2), (k + 1, th2), (k + 1, th1)):
                    r, y = off_rz[kk]
                    nr, ny = n_rz[kk]
                    pos.append((r * math.cos(th), y, r * math.sin(th)))
                    nrm.append((nr * math.cos(th), ny, nr * math.sin(th)))
                tri += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
        b.add("band_red", Geo(pos, nrm, np.zeros((len(pos), 2)), tri))

    # --- hub + 10 spokes + center nut on both faces
    def cylinder_y(r, y0, y1, sides=12, mat="rim_graphite"):
        ring0 = []
        ring1 = []
        for i in range(sides + 1):
            th = TAU * i / sides
            x, z = r * math.cos(th), r * math.sin(th)
            ring0.append((x, y0, z))
            ring1.append((x, y1, z))
        P = np.array([ring0, ring1])
        # side wall with analytic radial normals
        pos = []
        nrm = []
        tri = []
        for i in range(sides):
            th = TAU * (i + 0.5) / sides
            nx, nz = math.cos(th), math.sin(th)
            base = len(pos)
            pos += [ring0[i], ring0[i + 1], ring1[i + 1], ring1[i]]
            nrm += [(nx, 0.0, nz)] * 4
            tri += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
        b.add(mat, Geo(pos, nrm, np.zeros((len(pos), 2)), tri))
        b.add(mat, cap_ring(np.array(ring0[:-1]), (0.0, -1.0 if y0 < y1 else 1.0, 0.0)))
        b.add(mat, cap_ring(np.array(ring1[:-1]), (0.0, 1.0 if y1 > y0 else -1.0, 0.0)))

    for sy in (1.0,):
        # hub body (outer face only; the inner side stays open like the original wheel scene)
        cylinder_y(0.085, sy * 0.25, sy * 0.455, sides=12, mat="spoke_metal")
        # ten spokes: tapered prism from hub to rim, slightly dished outward
        nsp = 10
        for k in range(nsp):
            ang = TAU * k / nsp + math.pi / 40.0
            ca, sa = math.cos(ang), math.sin(ang)
            tx, tz = -sa, ca  # tangential
            r0, r1 = 0.070, 0.338
            w0, w1 = 0.038, 0.026
            ya0, ya1 = sy * 0.265, sy * 0.360   # inner face y range at hub / rim
            yb0, yb1 = sy * 0.360, sy * 0.448
            corners = [
                (r0, -w0, ya0), (r0, -w0, yb0), (r0, w0, yb0), (r0, w0, ya0),
                (r1, -w1, ya1), (r1, -w1, yb1), (r1, w1, yb1), (r1, w1, ya1),
            ]
            pts = []
            for (r, w, y) in corners:
                pts.append(np.array([r * ca + w * tx, y, r * sa + w * tz]))
            faces = [
                (0, 1, 2, 3),  # hub end
                (7, 6, 5, 4),  # rim end
                (0, 4, 5, 1),  # side (-w)
                (2, 6, 7, 3),  # side (+w)
                (1, 5, 6, 2),  # outer face
                (3, 7, 4, 0),  # inner face
            ]
            pos, nrm, tri = [], [], []
            for f in faces:
                quad = [pts[i] for i in f]
                base = len(pos)
                n = _norm(np.cross(quad[1] - quad[0], quad[2] - quad[0]))
                c = sum(quad) / 4.0
                ref = np.array([c[0], sy * 0.35, c[2]]) - np.array([0.0, 0.0, 0.0])
                # orient face normals outward from spoke centroid
                cen = sum(pts) / 8.0
                if np.dot(n, c - cen) < 0:
                    n = -n
                pos += quad
                nrm += [n] * 4
                tri += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
            b.add("spoke_metal", Geo(pos, nrm, np.zeros((len(pos), 2)), tri))
        # hex center nut
        cylinder_y(0.052, sy * 0.452, sy * 0.500, sides=6, mat="silver")

    return b


# ---------------------------------------------------------------------------
# car body
# ---------------------------------------------------------------------------

WHEEL_X = 0.73
WHEEL_Y = -0.06
WHEEL_Z = 1.35

# body shell sections: (z, cy, hw, hh, superellipse exponent), front -> rear
BODY_SECTIONS = [
    (1.98, -0.182, 0.030, 0.028, 2.4),
    (1.90, -0.180, 0.050, 0.044, 2.6),
    (1.74, -0.176, 0.080, 0.070, 2.8),
    (1.48, -0.165, 0.122, 0.112, 3.0),
    (1.18, -0.140, 0.165, 0.148, 3.2),
    (0.90, -0.110, 0.200, 0.180, 3.4),
    (0.68, -0.085, 0.228, 0.196, 3.6),
    (0.52, -0.076, 0.242, 0.198, 3.8),
    (0.30, -0.072, 0.246, 0.190, 3.8),
    (0.05, -0.078, 0.246, 0.186, 3.8),
    (-0.10, -0.060, 0.238, 0.208, 3.6),
    (-0.24, -0.020, 0.220, 0.262, 3.2),
    (-0.42, 0.000, 0.190, 0.300, 2.9),
    (-0.66, 0.000, 0.158, 0.276, 2.9),
    (-0.95, -0.010, 0.122, 0.222, 2.9),
    (-1.25, -0.025, 0.092, 0.158, 2.8),
    (-1.55, -0.040, 0.062, 0.100, 2.6),
    (-1.74, -0.048, 0.040, 0.062, 2.4),
]


def body_at(z):
    zs = [s[0] for s in BODY_SECTIONS]
    vals = []
    for k in (1, 2, 3, 4):
        vals.append(float(np.interp(z, zs[::-1], [s[k] for s in BODY_SECTIONS][::-1])))
    return vals  # cy, hw, hh, n


def superellipse_yz(x, cy, cz, hy, hz, n=3.0, M=16):
    t = np.linspace(0.0, TAU, M + 1)
    c, s = np.cos(t), np.sin(t)
    y = cy + hy * np.sign(c) * np.abs(c) ** (2.0 / n)
    z = cz + hz * np.sign(s) * np.abs(s) ** (2.0 / n)
    return np.stack([np.full(M + 1, x), y, z], axis=1)


def disc_z(cx, cy, z, hw, hh, n=2.3, M=24, facing=1.0, uv_scale=1.0):
    pts2 = superellipse_2d(cx, cy, hw, hh, n, M)[:-1]
    c = np.array([cx, cy])
    pos = np.vstack([np.array([cx, cy, z]), np.column_stack([pts2, np.full(len(pts2), z)])])
    nrm = np.tile(np.array([0.0, 0.0, facing]), (len(pos), 1))
    uv = np.zeros((len(pos), 2))
    uv[0] = (0.5, 0.5)
    uv[1:] = 0.5 + (pts2 - c) * uv_scale
    tri = [(0, 1 + j, 1 + (j + 1) % M) for j in range(M)]
    return Geo(pos, nrm, uv, tri)


def add_body_shell(b):
    M = 32
    rings = [superellipse_ring(0.0, cy, z, hw, hh, n, M) for (z, cy, hw, hh, n) in BODY_SECTIONS]
    z0, z1 = BODY_SECTIONS[0][0], BODY_SECTIONS[-1][0]
    vs = [(z0 - s[0]) / (z0 - z1) for s in BODY_SECTIONS]
    us = np.linspace(0.0, 1.0, M + 1)
    b.add("livery_stripes", loft(rings, u=us, v=vs))
    b.add("paint_red", cap_ring(rings[0][:-1], (0.0, 0.0, 1.0)))
    b.add("paint_red", cap_ring(rings[-1][:-1], (0.0, 0.0, -1.0)))


def add_cockpit(b):
    # dark cockpit opening liner that follows the body top
    zs = [0.545, 0.42, 0.28, 0.12, -0.04, -0.09]
    rings = []
    for z in zs:
        cy_b, hw_b, hh_b, n_b = body_at(z)
        top = cy_b + hh_b + 0.004
        hh = 0.125
        cy = top - hh
        rings.append(superellipse_ring(0.0, cy, z, 0.172, hh, 2.3, 28))
    b.add("intake_dark", loft(rings))
    b.add("intake_dark", cap_ring(rings[0][:-1], (0.0, 0.0, 1.0)))
    b.add("intake_dark", cap_ring(rings[-1][:-1], (0.0, 0.0, -1.0)))
    # headrest bolsters
    for sx in (1.0, -1.0):
        rings = [superellipse_ring(sx * 0.207, 0.165, z, 0.043, 0.078, 3.0, 16) for z in (-0.06, 0.03, 0.13, 0.22)]
        g = loft(rings)
        g.uv *= 10.0
        b.add("carbon", g)
        b.add("carbon", cap_ring(rings[0][:-1], (0.0, 0.0, 1.0)))
        b.add("carbon", cap_ring(rings[-1][:-1], (0.0, 0.0, -1.0)))
    rings = [superellipse_ring(0.0, 0.165, z, 0.195, 0.078, 3.0, 16) for z in (-0.115, -0.075, -0.035)]
    g = loft(rings)
    g.uv *= 10.0
    b.add("carbon", g)
    b.add("carbon", cap_ring(rings[0][:-1], (0.0, 0.0, 1.0)))
    b.add("carbon", cap_ring(rings[-1][:-1], (0.0, 0.0, -1.0)))


def add_airbox(b):
    secs = [
        (-0.095, 0.310, 0.085, 0.135, 2.5),
        (-0.22, 0.320, 0.105, 0.160, 2.6),
        (-0.40, 0.300, 0.112, 0.190, 2.7),
        (-0.62, 0.230, 0.102, 0.160, 2.7),
        (-0.85, 0.140, 0.085, 0.120, 2.7),
        (-1.05, 0.070, 0.062, 0.090, 2.7),
    ]
    rings = [superellipse_ring(0.0, cy, z, hw, hh, n, 24) for (z, cy, hw, hh, n) in secs]
    z0, z1 = secs[0][0], secs[-1][0]
    vs2 = [0.02 + 0.46 * (1.0 - (z0 - s[0]) / (z0 - z1)) for s in secs]
    b.add("livery_stripes", loft(rings, v=vs2))
    b.add("paint_red", cap_ring(rings[0][:-1], (0.0, 0.0, 1.0)))
    b.add("intake_dark", disc_z(0.0, 0.345, -0.093, 0.058, 0.095, 2.2, 24, facing=1.0))
    # T-cam pod on top of the roll hoop
    rings = [superellipse_yz(x, 0.508, -0.365, 0.020, 0.030, 3.0, 12) for x in (-0.085, -0.055, 0.055, 0.085)]
    g = loft(rings)
    g.uv *= 8.0
    b.add("intake_dark", g)
    b.add("intake_dark", cap_ring(rings[0][:-1], (-1.0, 0.0, 0.0)))
    b.add("intake_dark", cap_ring(rings[-1][:-1], (1.0, 0.0, 0.0)))


def add_fin(b):
    outline = np.array([
        (-0.68, 0.38), (-1.00, 0.395), (-1.45, 0.36), (-1.80, 0.30), (-1.93, 0.26),
        (-1.93, 0.065), (-1.70, 0.03), (-1.45, 0.075), (-1.00, 0.17), (-0.68, 0.25),
    ])
    extrude_plate_yz(outline, 0.012, x_center=0.0, mat_edge="carbon", mat_face="carbon",
                     edge_uv_scale=8.0, builder=b)


def add_sidepod(b):
    secs = [
        (0.920, 0.405, -0.105, 0.205, 0.178, 3.4),
        (0.860, 0.405, -0.105, 0.216, 0.190, 3.4),
        (0.550, 0.405, -0.105, 0.225, 0.205, 3.5),
        (0.200, 0.395, -0.115, 0.220, 0.200, 3.5),
        (-0.150, 0.385, -0.125, 0.195, 0.185, 3.5),
        (-0.500, 0.375, -0.140, 0.155, 0.165, 3.5),
        (-0.780, 0.365, -0.155, 0.120, 0.140, 3.4),
    ]
    rings = [superellipse_ring(cx, cy, z, hw, hh, n, 24) for (z, cx, cy, hw, hh, n) in secs]
    geo = loft(rings)
    b.add("paint_red", geo)
    b.add("paint_red", cap_ring(rings[0][:-1], (0.0, 0.0, 1.0)))
    b.add("paint_red", cap_ring(rings[-1][:-1], (0.0, 0.0, -1.0)))
    b.add("intake_dark", disc_z(0.405, -0.105, 0.926, 0.160, 0.132, 2.8, 24, facing=1.0))
    b.add("intake_dark", disc_z(0.365, -0.155, -0.786, 0.085, 0.105, 2.8, 20, facing=-1.0))


def add_sidepod_pair(b):
    tmp = Builder()
    add_sidepod(tmp)
    for mat, geos in tmp.parts.items():
        for g in geos:
            b.add(mat, g)
            b.add(mat, mirror_x(g))


def add_floor_and_diffuser(b):
    half = [
        (0.16, 1.42), (0.24, 1.15), (0.33, 0.98), (0.56, 0.94), (0.64, 0.78),
        (0.64, -0.55), (0.57, -0.80), (0.55, -1.36), (0.50, -1.72),
    ]
    outline = [(x, z) for (x, z) in half] + [(-x, z) for (x, z) in reversed(half)]
    extrude_plate_xz(outline, -0.332, -0.286, mat="carbon", builder=b, edge_mat="carbon", uv_scale=6.0)

    ramp = [(-1.30, -0.312, 0.46), (-1.55, -0.270, 0.46), (-1.82, -0.200, 0.455), (-2.10, -0.105, 0.44)]
    rings = [superellipse_ring(0.0, y, z, hw, 0.020, 5.0, 16) for (z, y, hw) in ramp]
    g = loft(rings)
    g.uv *= 8.0
    b.add("carbon", g)
    b.add("carbon", cap_ring(rings[0][:-1], (0.0, 0.0, 1.0)))
    b.add("carbon", cap_ring(rings[-1][:-1], (0.0, 0.0, -1.0)))

    zs = [r[0] for r in ramp]
    ys = [r[1] for r in ramp]

    def ramp_y(z):
        return float(np.interp(z, zs[::-1], ys[::-1]))

    for x in (-0.39, -0.25, -0.10, 0.10, 0.25, 0.39):
        zf, zr = -1.40, -2.09
        yf, yr = ramp_y(zf), ramp_y(zr)
        outline_zy = [
            (zf, yf - 0.020), (zf, yf + 0.008), (zr, yr + 0.008), (zr, yr - 0.062),
        ]
        extrude_plate_yz(outline_zy, 0.014, x_center=x, mat_edge="carbon", mat_face="carbon",
                         edge_uv_scale=8.0, builder=b)


def add_gearbox(b):
    secs = [
        (-1.25, -0.100, 0.170, 0.200, 3.0),
        (-1.55, -0.070, 0.150, 0.170, 3.0),
        (-1.80, -0.020, 0.110, 0.110, 3.0),
        (-2.02, 0.010, 0.070, 0.075, 2.6),
    ]
    rings = [superellipse_ring(0.0, cy, z, hw, hh, n, 20) for (z, cy, hw, hh, n) in secs]
    g = loft(rings)
    g.uv *= 8.0
    b.add("carbon", g)
    b.add("carbon", cap_ring(rings[0][:-1], (0.0, 0.0, 1.0)))
    b.add("carbon", cap_ring(rings[-1][:-1], (0.0, 0.0, -1.0)))


def add_crash_structure(b):
    secs = [
        (-1.70, -0.015, 0.072, 0.072, 3.0),
        (-1.86, 0.020, 0.060, 0.060, 2.8),
        (-2.03, 0.030, 0.044, 0.044, 2.4),
        (-2.17, 0.034, 0.032, 0.032, 2.2),
    ]
    rings = [superellipse_ring(0.0, cy, z, hw, hh, n, 16) for (z, cy, hw, hh, n) in secs]
    g = loft(rings)
    g.uv *= 8.0
    b.add("carbon", g)
    b.add("carbon", cap_ring(rings[-1][:-1], (0.0, 0.0, -1.0)))
    b.add("intake_dark", disc_z(0.0, 0.034, -2.172, 0.052, 0.038, 3.4, 20, facing=-1.0))
    b.add("red_glow", disc_z(0.0, 0.034, -2.174, 0.038, 0.026, 3.2, 20, facing=-1.0))


def add_exhaust(b):
    pts = [(0.0, 0.118, -1.52), (0.0, 0.118, -1.82), (0.0, 0.118, -2.055)]
    g = sweep(pts, [0.030, 0.035, 0.043], sides=14, caps=(False, True))
    b.add("silver", g)
    b.add("intake_dark", disc_z(0.0, 0.118, -2.060, 0.032, 0.032, 2.0, 16, facing=-1.0))
    for sx in (1.0, -1.0):
        pts = [(sx * 0.062, 0.095, -1.70), (sx * 0.062, 0.095, -2.005)]
        g = sweep(pts, [0.016, 0.019], sides=10, caps=(False, True))
        b.add("silver", g)
        b.add("intake_dark", disc_z(sx * 0.062, 0.095, -2.008, 0.014, 0.014, 2.0, 12, facing=-1.0))


def airfoil_profile(chord, thickness, camber, slope, n_half=7, p=0.42):
    def camber_y(x):
        if x < p:
            return camber / (p * p) * (2 * p * x - x * x)
        return camber / ((1 - p) ** 2) * ((1 - 2 * p) + 2 * p * x - x * x)

    def thick_y(x):
        return 5 * thickness * (0.2969 * math.sqrt(x) - 0.126 * x - 0.3516 * x * x
                                + 0.2843 * x ** 3 - 0.1036 * x ** 4)

    xs_all = 0.5 * (1 - np.cos(np.linspace(0.0, math.pi, n_half + 1)))
    xs = xs_all[1:-1]
    pts = []
    frac = []

    def add(x, side):
        y = camber_y(x) + side * thick_y(x) + slope * x
        pts.append((x * chord, y * chord))
        frac.append(x)

    add(1.0, +1.0)
    for x in xs[::-1]:
        add(x, +1.0)
    pts.append((0.0, 0.0))
    frac.append(0.0)
    for x in xs:
        add(x, -1.0)
    add(1.0, -1.0)
    return np.array(pts), np.array(frac)


def section_outward(zy):
    """Outward 2D normal (z, y) at each point of an open section sequence that runs from the upper
    trailing edge round to the lower one. The loop direction comes from the closed-loop signed area.
    The two trailing-edge points take their own face's normal, so the sides do not mix."""
    p = np.asarray(zy, dtype=np.float64)
    q = np.roll(p, -1, axis=0)
    area2 = np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1])
    s = 1.0 if area2 > 0 else -1.0
    d = p[1:] - p[:-1]
    seg_n = s * np.stack([d[:, 1], -d[:, 0]], axis=1)
    seg_n /= np.linalg.norm(seg_n, axis=1, keepdims=True)
    n = np.zeros_like(p)
    n[0] = seg_n[0]
    n[-1] = seg_n[-1]
    inner = seg_n[:-1] + seg_n[1:]
    n[1:-1] = inner / np.linalg.norm(inner, axis=1, keepdims=True)
    return n


def wing_element(b, mat, x_half, z_le, y_ref, chord, thickness, camber, slope,
                 n_span=14, n_half=7, carbon_uv=True, livery_uv=False):
    prof, frac = airfoil_profile(chord, thickness, camber, slope, n_half=n_half)
    xs = np.linspace(x_half, -x_half, n_span)
    rings = []
    for x in xs:
        rings.append(np.column_stack([
            np.full(len(prof), x),
            y_ref + prof[:, 1],
            z_le - prof[:, 0],
        ]))
    # loft signs normals by the vector to the section centroid, which flips the upper or lower
    # surface wherever the camber pulls it past that centroid; pass the true outward section normal
    nzy = section_outward(np.column_stack([z_le - prof[:, 0], y_ref + prof[:, 1]]))
    ref = np.zeros((n_span, len(prof), 3))
    ref[:, :, 1] = nzy[None, :, 1]
    ref[:, :, 2] = nzy[None, :, 0]
    if livery_uv:
        uu = np.linspace(0.0, 1.0, n_span)[:, None] * np.ones((1, len(prof)))
        vv = np.ones((n_span, 1)) * frac[None, :]
        uvg = np.stack([uu, vv], axis=2)
        geo = loft(rings, closed_ring=False, uv_grid=uvg, outward_ref=ref)
    else:
        geo = loft(rings, closed_ring=False, outward_ref=ref)
        if carbon_uv:
            geo = Geo(geo.pos, geo.nrm, geo.uv, geo.tri)
            geo.uv[:, 0] *= 2.0 * x_half * 14.0
            geo.uv[:, 1] *= chord * 14.0
    b.add(mat, geo)
    return geo


def add_front_wing(b):
    xh = 0.92  # sheet ends sit inside the endplates (inner face 0.905, outer 0.931), so no open end shows
    sheets = [
        wing_element(b, "paint_red", xh, 2.16, -0.290, 0.30, 0.115, -0.075, 0.10, n_span=14, n_half=7, carbon_uv=False),
        wing_element(b, "paint_red", xh, 2.01, -0.238, 0.20, 0.095, -0.085, 0.34, n_span=12, n_half=6, carbon_uv=False),
        wing_element(b, "paint_red", xh, 1.935, -0.178, 0.145, 0.085, -0.080, 0.44, n_span=12, n_half=6, carbon_uv=False),
    ]
    out = rounded_rect_outline(1.765, 2.175, -0.325, -0.045, 0.045, seg=4)
    for sx in (1.0, -1.0):
        extrude_plate_yz(out, 0.026, x_center=sx * 0.918, mat_edge="carbon", mat_face="carbon",
                         edge_uv_scale=8.0, builder=b)
    out = np.array([(1.88, -0.165), (1.98, -0.165), (2.02, -0.300), (1.86, -0.300)])
    for sx in (1.0, -1.0):
        extrude_plate_yz(out, 0.022, x_center=sx * 0.085, mat_edge="carbon", mat_face="carbon",
                         edge_uv_scale=8.0, builder=b)
    return sheets


def add_rear_wing(b):
    xh = 0.91  # endplates span x 0.903..0.929; a 0.900 end left a 3 mm slit
    sheets = [
        wing_element(b, "livery_top", xh, -1.82, 0.355, 0.33, 0.105, -0.080, 0.16,
                     n_span=16, n_half=8, livery_uv=True),
        wing_element(b, "carbon", xh, -1.965, 0.455, 0.19, 0.085, -0.090, 0.30,
                     n_span=12, n_half=6, carbon_uv=True),
    ]
    zmin, zmax, ymin, ymax = -2.17, -1.74, 0.14, 0.56
    out = rounded_rect_outline(zmin, zmax, ymin, ymax, 0.062, seg=5)

    def uv_plus(p):
        return ((zmax - p[2]) / (zmax - zmin), (ymax - p[1]) / (ymax - ymin))

    def uv_minus(p):
        return ((p[2] - zmin) / (zmax - zmin), (ymax - p[1]) / (ymax - ymin))

    for sx in (1.0, -1.0):
        xc = sx * 0.916
        h = 0.026 * 0.5
        rings = []
        for x in (xc - h, xc + h):
            ring = np.column_stack([np.full(len(out), x), out[:, 1], out[:, 0]])
            rings.append(np.vstack([ring, ring[0]]))
        side = loft(rings)
        side = Geo(side.pos, side.nrm, side.uv * 8.0, side.tri)
        b.add("carbon", side)
        for x, direction, fn in ((xc - h, (-1.0, 0.0, 0.0), uv_minus), (xc + h, (1.0, 0.0, 0.0), uv_plus)):
            pts = np.column_stack([np.full(len(out), x), out[:, 1], out[:, 0]])
            uv = np.array([fn(p) for p in pts])
            b.add("livery_number", cap_poly(pts, direction, uv=uv))
    out = np.array([
        (-1.52, 0.03), (-1.70, 0.04), (-1.88, 0.34), (-1.82, 0.37), (-1.70, 0.24), (-1.58, 0.12),
    ])
    for sx in (1.0, -1.0):
        extrude_plate_yz(out, 0.030, x_center=sx * 0.118, mat_edge="carbon", mat_face="carbon",
                         edge_uv_scale=8.0, builder=b)
    # pillar top stays inside the flap (0.345 < flap top ~0.366) so it does not coincide with the livery flap
    out = np.array([(-1.82, 0.30), (-1.96, 0.33), (-1.96, 0.345), (-1.82, 0.33)])
    extrude_plate_yz(out, 0.10, x_center=0.0, mat_edge="carbon", mat_face="carbon",
                     edge_uv_scale=8.0, builder=b)
    return sheets


def add_halo(b):
    left = [
        (-0.235, 0.070, 0.02), (-0.262, 0.235, 0.035), (-0.276, 0.335, 0.12),
        (-0.268, 0.398, 0.28), (-0.230, 0.420, 0.45), (-0.155, 0.420, 0.58),
        (-0.075, 0.414, 0.640), (0.0, 0.412, 0.660),
    ]
    right = [(-x, y, z) for (x, y, z) in reversed(left[:-1])]
    path = catmull_rom(left + right, samples=4)
    g = sweep(path, 0.029, sides=10, ratio=1.0, caps=(True, True))
    g.uv = g.uv * 8.0
    b.add("carbon", g)
    pillar = catmull_rom([(0.0, 0.060, 0.84), (0.0, 0.17, 0.815), (0.0, 0.30, 0.745), (0.0, 0.405, 0.672)], samples=3)
    g = sweep(pillar, 0.027, sides=10, ratio=0.80, caps=(True, True))
    g.uv = g.uv * 8.0
    b.add("carbon", g)
    for sx in (1.0, -1.0):
        g = sweep([(sx * 0.205, 0.080, 0.015), (sx * 0.262, 0.16, 0.02)], [0.040, 0.032], sides=10, caps=(True, True))
        g.uv = g.uv * 8.0
        b.add("carbon", g)


def ellipsoid_patch(center, radii, lat0, lat1, lon0, lon1, nu=12, nv=4):
    cx, cy, cz = center
    rx, ry, rz = radii
    lat = np.linspace(lat0, lat1, nv)
    lon = np.linspace(lon0, lon1, nu)
    P = np.zeros((nv, nu, 3))
    for i, la in enumerate(lat):
        for j, lo in enumerate(lon):
            P[i, j] = (
                cx + rx * math.sin(la) * math.cos(lo),
                cy + ry * math.cos(la),
                cz + rz * math.sin(la) * math.sin(lo),
            )
    dPu = np.zeros_like(P)
    dPu[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dPu[:, 0] = P[:, 1] - P[:, 0]
    dPu[:, -1] = P[:, -1] - P[:, -2]
    dPv = np.zeros_like(P)
    dPv[1:-1] = P[2:] - P[:-2]
    dPv[0] = P[1] - P[0]
    dPv[-1] = P[-1] - P[-2]
    n = np.cross(dPu, dPv)
    ref = P - np.array([cx, cy, cz])
    s = np.sign(np.einsum("ijk,ijk->ij", n, ref))
    s[s == 0] = 1.0
    n = _norm(n * s[..., None])
    tris = []
    for i in range(nv - 1):
        for j in range(nu - 1):
            a = i * nu + j
            b = a + 1
            d = (i + 1) * nu + j
            c = d + 1
            tris.append((a, b, c))
            tris.append((a, c, d))
    uv = np.zeros((nv * nu, 2))
    return Geo(P.reshape(-1, 3), n.reshape(-1, 3), uv, tris)


def add_driver(b):
    g = ellipsoid((0.0, 0.115, 0.15), (0.172, 0.120, 0.108), nu=16, nv=8)
    b.add("suit", g)
    hc = (0.0, 0.275, 0.06)
    hr = (0.122, 0.125, 0.132)
    b.add("paint_white", ellipsoid(hc, hr, nu=20, nv=10))
    band = ellipsoid_patch(hc, (hr[0] + 0.0025, hr[1] + 0.0025, hr[2] + 0.0025), 0.30, 0.62, 0.0, TAU, nu=20, nv=3)
    b.add("paint_red", band)
    visor = ellipsoid_patch(hc, (hr[0] + 0.003, hr[1] + 0.003, hr[2] + 0.003),
                            1.22, 1.86, math.pi / 2 - 0.92, math.pi / 2 + 0.92, nu=12, nv=4)
    b.add("glass", visor)
    for sx in (1.0, -1.0):
        arm = catmull_rom([
            (sx * 0.155, 0.140, 0.13), (sx * 0.165, 0.150, 0.25), (sx * 0.095, 0.180, 0.355),
        ], samples=3)
        b.add("suit", sweep(arm, 0.032, sides=8, ratio=1.0))
        b.add("glove", ellipsoid((sx * 0.082, 0.190, 0.392), (0.036, 0.030, 0.042), nu=12, nv=6))
        b.add("paint_red", ellipsoid((sx * 0.145, 0.150, 0.135), (0.035, 0.052, 0.070), nu=10, nv=6))
    C = np.array([0.0, 0.178, 0.408])
    ax = np.array([1.0, 0.0, 0.0])
    ay = np.array([0.0, 0.90, -0.436])
    ay = ay / np.linalg.norm(ay)
    az = np.cross(ax, ay)
    w, h, r = 0.094, 0.050, 0.022
    outline = rounded_rect_outline(-w, w, -h, h, r, seg=3)
    path = np.array([C + ax * u + ay * v for (u, v) in outline[::2]])
    g = sweep(path, 0.0115, sides=6, caps=(False, False), closed=True, plane_normal=az)
    g.uv = g.uv * 6.0
    b.add("carbon", g)
    hub_pts = np.array([C - az * 0.009 + ax * u + ay * v
                        for (u, v) in superellipse_2d(0.0, 0.0, 0.052, 0.032, 3.0, 16)[:-1]])
    b.add("intake_dark", cap_poly(hub_pts, -az))
    front_pts = np.array([C + az * 0.009 + ax * u + ay * v
                          for (u, v) in superellipse_2d(0.0, 0.0, 0.052, 0.032, 3.0, 16)[:-1]])
    b.add("intake_dark", cap_poly(front_pts, az))
    b.add("glass", ellipsoid(C - az * 0.012 + ay * 0.006, (0.026, 0.014, 0.005), nu=10, nv=4))
    for sx in (1.0, -1.0):
        b.add("silver", ellipsoid(C - az * 0.011 + ay * (-0.004) + ax * (sx * 0.036),
                                  (0.009, 0.009, 0.005), nu=8, nv=4))


def add_mirrors(b):
    for sx in (1.0, -1.0):
        cx = sx * 0.435
        rings = [superellipse_ring(cx, 0.215, z, 0.065, 0.035, 3.2, 16) for z in (0.548, 0.575, 0.612)]
        g = loft(rings)
        b.add("paint_red", g)
        b.add("paint_red", cap_ring(rings[0][:-1], (0.0, 0.0, 1.0)))
        b.add("paint_red", cap_ring(rings[-1][:-1], (0.0, 0.0, -1.0)))
        b.add("glass", disc_z(cx, 0.215, 0.546, 0.052, 0.025, 2.5, 16, facing=-1.0))
        stalk = [(sx * 0.195, 0.060, 0.565), (sx * 0.30, 0.125, 0.575), (cx - sx * 0.03, 0.205, 0.582)]
        g = sweep(catmull_rom(stalk, samples=3), [0.020, 0.014, 0.012], sides=8, caps=(True, True))
        g.uv = g.uv * 8.0
        b.add("carbon", g)


def add_suspension(b):
    def arm(p0, p1, r, mat="carbon", sides=8, ratio=0.85):
        p0 = np.array(p0, dtype=np.float64)
        p1 = np.array(p1, dtype=np.float64)
        if mat == "carbon":
            g = sweep([p0, p1], [r, r * 0.85], sides=sides, ratio=ratio, caps=(True, True))
            g.uv = g.uv * 6.0
        else:
            g = sweep([p0, p1], [r, r * 0.9], sides=sides, ratio=1.0, caps=(True, True))
        b.add(mat, g)

    for sx in (1.0, -1.0):
        z = 1.35
        # front upright joints sit just outside the wheel inner face (x=0.56) so the
        # static wishbones stay clear of the tire when it steers to +-45 degrees.
        U = (sx * 0.555, 0.012, 1.360)
        L = (sx * 0.555, -0.135, 1.365)
        arm((sx * 0.150, 0.015, 1.330), U, 0.015)
        arm((sx * 0.110, -0.040, 1.430), U, 0.015)
        arm((sx * 0.165, -0.190, 1.335), L, 0.016)
        arm((sx * 0.125, -0.190, 1.400), L, 0.016)
        arm((sx * 0.545, -0.118, 1.365), (sx * 0.125, -0.045, 1.405), 0.011, mat="carbon")
        arm((sx * 0.535, -0.030, 1.358), (sx * 0.13, -0.075, 1.385), 0.009, mat="silver")
        z = -1.35
        U = (sx * 0.60, 0.015, z + 0.015)
        L = (sx * 0.60, -0.135, z + 0.015)
        arm((sx * 0.150, 0.050, -1.22), U, 0.015)
        arm((sx * 0.095, 0.030, -1.56), U, 0.015)
        arm((sx * 0.165, -0.170, -1.28), L, 0.017)
        arm((sx * 0.125, -0.135, -1.56), L, 0.017)
        arm((sx * 0.585, -0.118, z), (sx * 0.135, 0.015, -1.38), 0.012, mat="carbon")
        arm((sx * 0.12, -0.020, z), (sx * 0.60, -0.055, z), 0.022, mat="silver", sides=10)


def add_bargeboards(b):
    out = np.array([(0.60, -0.288), (0.90, -0.288), (0.875, -0.10), (0.70, -0.145)])
    for sx in (1.0, -1.0):
        extrude_plate_yz(out, 0.012, x_center=sx * 0.585, mat_edge="carbon", mat_face="carbon",
                         edge_uv_scale=8.0, builder=b)


def build_car():
    b = Builder()
    add_body_shell(b)
    add_cockpit(b)
    add_airbox(b)
    add_fin(b)
    add_sidepod_pair(b)
    add_floor_and_diffuser(b)
    add_gearbox(b)
    add_crash_structure(b)
    add_exhaust(b)
    add_front_wing(b)
    add_rear_wing(b)
    add_halo(b)
    add_driver(b)
    add_mirrors(b)
    add_suspension(b)
    add_bargeboards(b)
    return b


def car_materials():
    carbon_tex = texture_carbon()
    stripes = texture_stripes()
    top_num = texture_top_number()
    end_num = texture_endplate_number()
    return {
        "paint_red": (mat_pbr((0.551, 0.0152, 0.0152), 0.35, 0.22), {}),
        "paint_white": (mat_pbr((0.80, 0.80, 0.78), 0.15, 0.22), {}),
        "carbon": (lambda idx: tex_material(idx["carbon"], 0.22, 0.42), {"carbon": carbon_tex}),
        "silver": (mat_pbr((0.72, 0.74, 0.77), 1.0, 0.25), {}),
        "intake_dark": (mat_pbr((0.005, 0.005, 0.007), 0.0, 0.88), {}),
        "glass": (mat_pbr((0.012, 0.016, 0.026), 0.92, 0.07), {}),
        "suit": (mat_pbr((0.020, 0.023, 0.032), 0.0, 0.80), {}),
        "glove": (mat_pbr((0.010, 0.010, 0.012), 0.0, 0.78), {}),
        "red_glow": (mat_pbr((0.45, 0.01, 0.01), 0.0, 0.30,
                             emissiveFactor=[1.0, 0.035, 0.02],
                             extensions={"KHR_materials_emissive_strength": {"emissiveStrength": 3.0}}), {}),
        "livery_stripes": (lambda idx: tex_material(idx["tex"], 0.35, 0.22), {"tex": stripes}),
        "livery_top": (lambda idx: tex_material(idx["tex"], 0.35, 0.22), {"tex": top_num}),
        "livery_number": (lambda idx: tex_material(idx["tex"], 0.35, 0.22), {"tex": end_num}),
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def wheel_materials():
    return {
        "rubber": (mat_pbr((0.016, 0.016, 0.018), 0.0, 0.88), {}),
        "rim_graphite": (mat_pbr((0.055, 0.058, 0.065), 0.88, 0.34), {}),
        "spoke_metal": (mat_pbr((0.40, 0.41, 0.43), 0.5, 0.38), {}),
        "silver": (mat_pbr((0.78, 0.80, 0.83), 1.0, 0.22), {}),
        "band_red": (mat_pbr((0.85, 0.06, 0.05), 0.0, 0.40), {}),
    }


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    os.makedirs(ASSETS, exist_ok=True)
    if only in ("all", "wheel"):
        wb = build_wheel()
        path = os.path.join(ASSETS, "race_wheel.glb")
        nbytes = write_glb(path, wb, wheel_materials(), "race_wheel_mesh", "race_wheel")
        print(f"wrote {path}: {nbytes} bytes, {wb.tri_count()} tris, {wb.vert_count()} verts")
    if only in ("all", "car"):
        cb = build_car()
        path = os.path.join(ASSETS, "race_car.glb")
        nbytes = write_glb(path, cb, car_materials(), "race_car_mesh", "race_car")
        print(f"wrote {path}: {nbytes} bytes, {cb.tri_count()} tris, {cb.vert_count()} verts")


if __name__ == "__main__":
    main()
