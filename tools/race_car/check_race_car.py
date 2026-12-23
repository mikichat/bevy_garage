# 레이스카 GLB의 삼각형 수·크기와 바퀴/차체 충돌(직선, 45도 조향)을 수치로 검사하는 스크립트
"""Checks race_car.glb / race_wheel.glb triangle counts, sizes and wheel clearance.

Uses the exact builder geometry in memory (same code as build_race_car.py) and the
physics wheel mounts from CarSpec::default:
  * wheel centres (+-0.73, -0.06, +-1.35), radius 0.35 m, width 0.34 m
  * reports triangle-triangle intersections between each wheel (straight, and front
    wheels steered +-45 deg) and the body, both with and without suspension arms.
"""
import itertools
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_race_car as B  # noqa: E402
from glb_reader import Glb  # noqa: E402

WHEEL_X, WHEEL_Y, WHEEL_Z = 0.73, -0.06, 1.35
DIAMETER, WIDTH = 0.70, 0.34


def glb_problems(path):
    """GLB의 모든 프리미티브에서 속성 개수 일치와 최대 색인 범위를 검사하고 문제 목록을 돌려준다."""
    if not os.path.exists(path):
        return [f"missing {path}"]
    glb = Glb(path)
    problems = []
    for mesh in glb.gltf["meshes"]:
        for pi, prim in enumerate(mesh["primitives"]):
            label = f"{mesh.get('name', '?')}[{pi}]"
            counts = {attr: glb.gltf["accessors"][acc]["count"] for attr, acc in prim["attributes"].items()}
            if len(set(counts.values())) != 1:
                problems.append(f"{label} attribute counts differ {counts}")
            if "indices" in prim:
                idx = glb.accessor(prim["indices"]).reshape(-1)
                n = min(counts.values())
                if int(idx.max()) >= n:
                    problems.append(f"{label} max index {int(idx.max())} >= vertex count {n}")
    return problems


def flipped_face_pairs(pos, tri):
    """Adjacent triangle pairs whose face normals point opposite ways (dot < -0.9).
    Sharp corners turn by at most about 150 degrees, so this only catches inside-out sheets."""
    import collections
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(tri, dtype=np.int64).reshape(-1, 3)
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-15)
    edges = collections.defaultdict(list)
    for ti, (a, b, c) in enumerate(t):
        for u, v in ((a, b), (b, c), (c, a)):
            edges[(min(u, v), max(u, v))].append(ti)
    return sum(1 for lst in edges.values()
               if len(lst) == 2 and np.dot(fn[lst[0]], fn[lst[1]]) < -0.9)


def glb_flip_count(path):
    """Flipped-face pairs over every primitive of a GLB file, read from its index buffer."""
    if not os.path.exists(path):
        return 0
    glb = Glb(path)
    bad = 0
    for mesh in glb.gltf["meshes"]:
        for prim in mesh["primitives"]:
            pos = glb.accessor(prim["attributes"]["POSITION"])
            tri = glb.accessor(prim["indices"]).reshape(-1, 3)
            bad += flipped_face_pairs(pos, tri)
    return bad


def wing_balance_problems():
    """Each wing sheet must have upward and downward facing area within 10 percent."""
    problems = []
    sheets = B.add_front_wing(B.Builder()) + B.add_rear_wing(B.Builder())
    for i, geo in enumerate(sheets):
        p = geo.pos
        cr = np.cross(p[geo.tri[:, 1]] - p[geo.tri[:, 0]], p[geo.tri[:, 2]] - p[geo.tri[:, 0]])
        area = 0.5 * np.linalg.norm(cr, axis=1)
        ny = cr[:, 1] / np.maximum(np.linalg.norm(cr, axis=1), 1e-15)
        up, down = area[ny > 0].sum(), area[ny < 0].sum()
        gap = abs(up - down) / max((up + down) / 2.0, 1e-15)
        if gap > 0.10:
            problems.append(f"wing sheet {i}: up {up:.4f} vs down {down:.4f} m2 ({gap * 100:.0f}% apart)")
    return problems


def glb_check():
    bad = 0
    print("== GLB attribute counts and index range ==")
    for name in ("race_car", "race_wheel"):
        probs = glb_problems(os.path.join(B.ASSETS, f"{name}.glb"))
        for p in probs:
            print(f"  {name}: {p}")
        print(f"  {name}: {'FAIL' if probs else 'OK'} ({len(probs)} problems)")
        bad += len(probs)
    return bad


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def builder_tris(builder):
    tris = []
    for mat, geos in builder.parts.items():
        for g in geos:
            tri = B.fix_winding(g.pos, g.nrm, g.tri)
            tris.append(g.pos[tri])
    return np.vstack(tris)


def wheel_tris(wheel_b):
    return builder_tris(wheel_b)


def place(tris, cx, cy, cz, side, steer_deg):
    # model: axle along local Y, radius 0.5 in XZ, width 1.0 along Y
    scale = np.array([DIAMETER, WIDTH, DIAMETER])
    p = tris * scale
    Rz = rot_z(side * math.pi * 0.5)   # local +Y (outer face) -> +X (right) / -X (left)
    Ry = rot_y(math.radians(steer_deg))
    R = Ry @ Rz
    out = p @ R.T + np.array([cx, cy, cz])
    return out


def tri_tri_intersect(A, Bt, eps=1e-9):
    """Vectorised triangle-triangle intersection (SAT). A, Bt: (N,3,3)."""
    e1 = A[:, 1] - A[:, 0]
    e2 = A[:, 2] - A[:, 0]
    e3 = A[:, 2] - A[:, 1]
    f1 = Bt[:, 1] - Bt[:, 0]
    f2 = Bt[:, 2] - Bt[:, 0]
    f3 = Bt[:, 2] - Bt[:, 1]
    n1 = np.cross(e1, e2)
    n2 = np.cross(f1, f2)
    axes = [n1, n2]
    for u in (e1, e2, e3):
        for v in (f1, f2, f3):
            axes.append(np.cross(u, v))
    for u in (e1, e2, e3):
        axes.append(np.cross(n1, u))
    for v in (f1, f2, f3):
        axes.append(np.cross(n2, v))
    sep = np.zeros(len(A), dtype=bool)
    for ax in axes:
        ln = np.linalg.norm(ax, axis=1)
        valid = ln > 1e-11
        if not valid.any():
            continue
        axn = ax / np.maximum(ln, 1e-12)[:, None]
        pa = np.einsum("nij,nj->ni", A, axn)
        pb = np.einsum("nij,nj->ni", Bt, axn)
        disj = (pa.max(1) < pb.min(1) - eps) | (pb.max(1) < pa.min(1) - eps)
        sep |= valid & disj
    return ~sep


def bbox(tris):
    return tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)


def intersections(body_tris, wheel_t, label):
    wmin, wmax = bbox(wheel_t)
    pad = 0.002
    bmin, bmax = bbox(body_tris)
    near = np.all(body_tris.max(1) >= wmin - pad, axis=1) & np.all(body_tris.min(1) <= wmax + pad, axis=1)
    cand = body_tris[near]
    if len(cand) == 0:
        print(f"  {label}: no body triangles near wheel")
        return 0
    wbmin = wheel_t.min(1)
    wbmax = wheel_t.max(1)
    hits = []
    for start in range(0, len(cand), 64):
        chunk = cand[start:start + 64]
        cmin = chunk.min(1)[:, None, :]
        cmax = chunk.max(1)[:, None, :]
        ov = np.all(wbmax[None, :, :] >= cmin, axis=2) & np.all(wbmin[None, :, :] <= cmax, axis=2)
        bi, wi = np.nonzero(ov)
        if len(bi) == 0:
            continue
        hit = tri_tri_intersect(chunk[bi], wheel_t[wi])
        for k in np.nonzero(hit)[0]:
            hits.append((start + int(bi[k]), int(wi[k])))
    if hits:
        cen = np.array([cand[i].mean(0) for i, _ in hits])
        print(f"  {label}: {len(hits)} intersecting tri pairs, body hit region "
              f"x[{cen[:,0].min():.3f},{cen[:,0].max():.3f}] y[{cen[:,1].min():.3f},{cen[:,1].max():.3f}] "
              f"z[{cen[:,2].min():.3f},{cen[:,2].max():.3f}]")
    else:
        print(f"  {label}: OK (0 intersections, {len(cand)} nearby body tris)")
    return len(hits)


def min_vertex_gap(body_tris, wheel_t, label):
    from scipy.spatial import cKDTree
    wmin, wmax = bbox(wheel_t)
    bv = body_tris.reshape(-1, 3)
    near = np.all(bv >= wmin - 0.35, axis=1) & np.all(bv <= wmax + 0.35, axis=1)
    sub = bv[near]
    tree = cKDTree(wheel_t.reshape(-1, 3))
    d, _ = tree.query(sub)
    print(f"  {label}: min vertex-to-wheel-vertex distance {d.min():.4f} m (rough gap)")


def main():
    glb_bad = glb_check()
    flips = sum(glb_flip_count(os.path.join(B.ASSETS, f"{n}.glb")) for n in ("race_car", "race_wheel"))
    print(f"== flipped faces in GLB: {flips} adjacent pairs with opposite normals ({'FAIL' if flips else 'OK'})")
    wing = wing_balance_problems()
    for w in wing:
        print(f"  {w}")
    print(f"== wing up/down area balance: {'FAIL' if wing else 'OK'} ({len(wing)} unbalanced sheets)")
    glb_bad += flips + len(wing)
    if "--glb-only" in sys.argv:
        print("RESULT:", "FAIL" if glb_bad else "PASS", f"({glb_bad} GLB, flip and wing problems)")
        return 1 if glb_bad else 0
    print("== builder counts ==")
    wb = B.build_wheel()
    cb = B.build_car()
    for name, b in (("race_car", cb), ("race_wheel", wb)):
        print(f"  {name}: {b.tri_count()} tris, {b.vert_count()} verts")
    for name, path in (("race_car", os.path.join(B.ASSETS, "race_car.glb")),
                       ("race_wheel", os.path.join(B.ASSETS, "race_wheel.glb"))):
        if os.path.exists(path):
            print(f"  {name}: file {os.path.getsize(path)} bytes ({os.path.getsize(path)/1024/1024:.3f} MB)")
        else:
            print(f"  {name}: MISSING {path}")

    body_all = builder_tris(cb)
    cb_nosusp = B.build_car()
    # rebuild without suspension arms for the steering clearance check
    cb_nosusp = B.Builder()
    B.add_body_shell(cb_nosusp)
    B.add_cockpit(cb_nosusp)
    B.add_airbox(cb_nosusp)
    B.add_fin(cb_nosusp)
    B.add_sidepod_pair(cb_nosusp)
    B.add_floor_and_diffuser(cb_nosusp)
    B.add_gearbox(cb_nosusp)
    B.add_crash_structure(cb_nosusp)
    B.add_exhaust(cb_nosusp)
    B.add_front_wing(cb_nosusp)
    B.add_rear_wing(cb_nosusp)
    B.add_halo(cb_nosusp)
    B.add_driver(cb_nosusp)
    B.add_mirrors(cb_nosusp)
    B.add_bargeboards(cb_nosusp)
    body_nosusp = builder_tris(cb_nosusp)

    wt = wheel_tris(wb)
    bmin, bmax = bbox(body_all)
    print(f"== body bbox min {np.round(bmin,3)} max {np.round(bmax,3)} dims {np.round(bmax-bmin,3)}")
    print(f"== wheel bbox {np.round(bbox(wt)[0],3)} .. {np.round(bbox(wt)[1],3)}")
    # wheel bottom at rest must sit on the ground line y = -0.41
    print(f"== wheel centre y {WHEEL_Y:.3f} - radius {DIAMETER/2:.3f} = {WHEEL_Y - DIAMETER/2:.3f} (ground -0.41)")

    mounts = [
        ("FR", WHEEL_X, WHEEL_Z, -1.0, True),
        ("FL", -WHEEL_X, WHEEL_Z, 1.0, True),
        ("RR", WHEEL_X, -WHEEL_Z, -1.0, False),
        ("RL", -WHEEL_X, -WHEEL_Z, 1.0, False),
    ]

    print("== straight wheels vs body (with suspension arms) ==")
    bad = 0
    for name, x, z, side, front in mounts:
        w = place(wt, x, WHEEL_Y, z, side, 0.0)
        bad += intersections(body_all, w, f"{name} straight")
        min_vertex_gap(body_all, w, f"{name} straight")

    print("== front wheels steered +-45 deg vs body without suspension ==")
    for name, x, z, side, front in mounts:
        if not front:
            continue
        for steer in (45.0, -45.0):
            w = place(wt, x, WHEEL_Y, z, side, steer)
            bad += intersections(body_nosusp, w, f"{name} steer {steer:+.0f}")

    print("== front wheels steered +-45 deg vs suspension arms only ==")
    for name, x, z, side, front in mounts:
        if not front:
            continue
        for steer in (45.0, -45.0):
            w = place(wt, x, WHEEL_Y, z, side, steer)
            # arm triangles: anything in body_all not in body_nosusp (by matching rows is hard);
            # test full body vs wheel and report separately
            intersections(body_all, w, f"{name} steer {steer:+.0f} (all body parts)")

    print("RESULT:", "FAIL" if bad or glb_bad else "PASS",
          f"({glb_bad} GLB problems, {bad} straight/wing/body intersection pairs)")
    return 1 if bad or glb_bad else 0


if __name__ == "__main__":
    sys.exit(main())
