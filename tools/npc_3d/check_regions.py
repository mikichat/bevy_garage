# 차종별 사진 위 영역 다각형(car_regions.json)의 형식·재질·점 수·자기 교차·겹침·범위·대칭을 검사한다
"""차량 사진 영역 데이터 검사기.

사용법:
    python tools/npc_3d/check_regions.py            # 전체 차종 검사
    python tools/npc_3d/check_regions.py sedan suv  # 일부 차종만 검사

검사 항목: JSON 구조/사진 크기, 재질 이름, 점 개수(6~24)와 정수 좌표/사진 범위,
시계 방향, 자기 교차, 영역끼리의 겹침, 앞·뒤 사진의 좌우 대칭(차체 중심 x 기준,
좌우 짝 중심들의 평균; 짝끼리 TOL 픽셀을 넘게 어긋나면 오류),
필수 영역(유리·전조등·후미등·방향지시등·번호판·사이드미러·문 손잡이 등)과
좌우 재질/이름 규칙(차 기준 왼쪽·오른쪽: 정면 사진은 좌우가 반대).
사진에 실제로 없는 부위(ABSENT)는 오류 대신 경고로 보고한다.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(HERE, "car_regions.json")
PHOTO_DIR = os.environ.get(
    "NPC_CAR_PHOTOS", r"C:/Users/cmy/bevy_garage/target/npc_art/vehicles"
)

KINDS = ["sedan", "hatchback", "suv", "van", "bus", "truck"]
VIEWS = ["front", "side", "rear"]
MATERIALS = {
    "car_glass",
    "car_light_front",
    "car_light_rear",
    "car_signal_l",
    "car_signal_r",
    "car_trim",
}
EXPECTED_SIZE = {"front": (1024, 1024), "side": (1344, 768), "rear": (1024, 1024)}
TOL = 6  # px, 좌우 짝 윤곽 사이의 허용 최대 어긋남
# 사진에 없어서 그리지 않은 부위: 누락이어도 오류 대신 경고 (kind, view) -> 부위 이름
ABSENT = {
    ("bus", "front"): {"grille"},
    ("bus", "side"): {"handle"},
    ("truck", "front"): {"plate"},
    ("truck", "rear"): {"car_glass", "rear_window", "mirror"},
    ("bus", "rear"): {"mirror"},
}


def cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def on_segment(a, b, p, eps=1e-9):
    if abs(cross(a, b, p)) > eps:
        return False
    return (
        min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
        and min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps
    )


def seg_proper_intersect(a, b, c, d):
    d1 = cross(a, b, c)
    d2 = cross(a, b, d)
    d3 = cross(c, d, a)
    d4 = cross(c, d, b)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    )


def seg_touch_or_overlap(a, b, c, d):
    """True if segments share any point."""
    if seg_proper_intersect(a, b, c, d):
        return True
    return (
        on_segment(a, b, c)
        or on_segment(a, b, d)
        or on_segment(c, d, a)
        or on_segment(c, d, b)
    )


def signed_area(points):
    s = 0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return s / 2.0


def self_intersections(points):
    n = len(points)
    bad = []
    for i in range(n):
        a, b = points[i], points[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue
            c, d = points[j], points[(j + 1) % n]
            # skip edges sharing an endpoint (adjacent handled above)
            if a == c or a == d or b == c or b == d:
                continue
            if seg_proper_intersect(a, b, c, d):
                bad.append((i, j))
            elif on_segment(a, b, c) or on_segment(a, b, d) or on_segment(c, d, a) or on_segment(c, d, b):
                # collinear overlap or vertex touching a non-adjacent edge
                bad.append((i, j))
    return bad


def point_in_poly_strict(p, poly):
    """Strictly inside test (boundary returns False)."""
    n = len(poly)
    for i in range(n):
        if on_segment(poly[i], poly[(i + 1) % n], p):
            return False
    inside = False
    x, y = p
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xin = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xin:
                inside = not inside
    return inside


def polygons_overlap(pa, pb):
    """True if two polygons overlap with positive area.

    Shared edges/vertices (e.g. adjacent regions partitioned along a line) do not count.
    """
    na, nb = len(pa), len(pb)
    for i in range(na):
        a, b = pa[i], pa[(i + 1) % na]
        for j in range(nb):
            c, d = pb[j], pb[(j + 1) % nb]
            if seg_proper_intersect(a, b, c, d):
                return True
    for p in pa:
        if point_in_poly_strict(p, pb):
            return True
    for p in pb:
        if point_in_poly_strict(p, pa):
            return True
    # identical / shared-boundary polygons: check centroid-ish interior sample
    for poly_a, poly_b in ((pa, pb), (pb, pa)):
        s = signed_area(poly_a)
        if abs(s) < 1e-9:
            continue
        # sample midpoint between polygon centroid and each vertex
        cx = sum(p[0] for p in poly_a) / len(poly_a)
        cy = sum(p[1] for p in poly_a) / len(poly_a)
        for vx, vy in poly_a:
            t = 0.5
            px = cx + (vx - cx) * t
            py = cy + (vy - cy) * t
            if point_in_poly_strict((px, py), poly_b):
                return True
    return False


def mirror_about(points, cx):
    """Mirror about the vertical line x = cx (order reversed to keep clockwise)."""
    return [(2 * cx - x, y) for x, y in reversed(points)]


def point_seg_dist(p, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
    return math.hypot(p[0] - (ax + t * dx), p[1] - (ay + t * dy))


def boundary_dist(p, poly):
    n = len(poly)
    return min(point_seg_dist(p, poly[i], poly[(i + 1) % n]) for i in range(n))


def shape_dist(pa, pb):
    """Largest vertex distance from one outline to the other (symmetric, in px)."""
    return max(
        max(boundary_dist(p, pb) for p in pa),
        max(boundary_dist(q, pa) for q in pb),
    )


def partner_name(name):
    """Left/right partner name: headlight_l <-> headlight_r, taillight_l_low <-> taillight_r_low.

    Names without an l/r token map to themselves (mirror, handle, windshield, ...).
    """
    return "_".join({"l": "r", "r": "l"}.get(p, p) for p in name.split("_"))


def centroid(points):
    return (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))


def body_center(parsed, H):
    """Body centre x: mean of the midpoints of left-right partner pairs.

    Falls back to None (caller uses the photo centre) when no pair is found.
    """
    mids = []
    for a in range(len(parsed)):
        _, na, ma, pa = parsed[a]
        for b in range(a + 1, len(parsed)):
            _, nb, mb, pb = parsed[b]
            if nb != partner_name(na):
                continue
            if not (ma == mb or {ma, mb} == {"car_signal_l", "car_signal_r"}):
                continue
            ca, cb = centroid(pa), centroid(pb)
            if abs(ca[1] - cb[1]) > 0.2 * H:
                continue
            mids.append((ca[0] + cb[0]) / 2)
    if not mids:
        return None
    return sum(mids) / len(mids)


def bbox(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def check_view(kind, view, data, errors, warnings):
    tag = f"{kind}/{view}"
    absent = ABSENT.get((kind, view), set())

    def miss(what, msg):
        """Report a missing part: warning if the photo does not show it, else error."""
        (warnings if what in absent else errors).append(f"{tag}: {msg}")

    if not isinstance(data, dict):
        errors.append(f"{tag}: view data must be an object")
        return
    size = data.get("size")
    exp = EXPECTED_SIZE[view]
    if not (isinstance(size, list) and len(size) == 2 and all(isinstance(v, int) for v in size)):
        errors.append(f"{tag}: size must be [width, height] integers")
        return
    if tuple(size) != exp:
        errors.append(f"{tag}: size {size} != expected {list(exp)}")
    W, H = size
    photo = os.path.join(PHOTO_DIR, f"{kind}_{view}.png")
    if os.path.exists(photo):
        try:
            from PIL import Image
            with Image.open(photo) as im:
                if im.size != (W, H):
                    errors.append(f"{tag}: size {size} != photo size {list(im.size)}")
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"{tag}: could not read photo: {exc}")
    regions = data.get("regions")
    if not isinstance(regions, list) or not regions:
        errors.append(f"{tag}: regions must be a non-empty list")
        return
    names = {}
    parsed = []
    for idx, reg in enumerate(regions):
        rt = f"{tag}[{idx}]"
        if not isinstance(reg, dict):
            errors.append(f"{rt}: region must be an object")
            continue
        name = reg.get("name")
        mat = reg.get("material")
        pts = reg.get("points")
        if not isinstance(name, str) or not name:
            errors.append(f"{rt}: name must be a non-empty string")
            name = "?"
        rt = f"{tag}/{name}[{idx}]"
        if mat not in MATERIALS:
            errors.append(f"{rt}: invalid material {mat!r}")
        if not isinstance(pts, list):
            errors.append(f"{rt}: points must be a list")
            continue
        if not (6 <= len(pts) <= 24):
            errors.append(f"{rt}: {len(pts)} points (need 6..24)")
        ok_pts = []
        for pi, p in enumerate(pts):
            if (
                not isinstance(p, (list, tuple))
                or len(p) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in p)
            ):
                errors.append(f"{rt}: point {pi} must be [x, y] numbers")
                continue
            x, y = p
            if isinstance(x, float) and not x.is_integer() or isinstance(y, float) and not y.is_integer():
                errors.append(f"{rt}: point {pi} must be integer pixel coordinates")
            x, y = int(round(x)), int(round(y))
            if not (0 <= x < W and 0 <= y < H):
                errors.append(f"{rt}: point {pi} ({x},{y}) out of photo bounds {W}x{H}")
            if ok_pts and ok_pts[-1] == [x, y]:
                errors.append(f"{rt}: duplicate consecutive point {pi} ({x},{y})")
            ok_pts.append([x, y])
        if len(ok_pts) != len(pts):
            continue
        if ok_pts[0] == ok_pts[-1]:
            errors.append(f"{rt}: last point repeats first")
        area = signed_area(ok_pts)
        if abs(area) < 1e-6:
            errors.append(f"{rt}: zero area")
        elif area < 0:
            errors.append(f"{rt}: points are counter-clockwise (must be clockwise on screen)")
        for i, j in self_intersections(ok_pts):
            errors.append(f"{rt}: self-intersection between edges {i} and {j}")
        # semantic name/material rules
        if name in ("plate", "mirror", "handle") and mat != "car_trim":
            errors.append(f"{rt}: {name} must use car_trim")
        if mat in ("car_signal_l", "car_signal_r") and name not in ("signal_l", "signal_r"):
            errors.append(f"{rt}: signal material {mat} should be named signal_l/signal_r")
        if name == "signal_l" and mat != "car_signal_l":
            errors.append(f"{rt}: signal_l must use car_signal_l")
        if name == "signal_r" and mat != "car_signal_r":
            errors.append(f"{rt}: signal_r must use car_signal_r")
        for prefix, expect_mat in (("headlight", "car_light_front"), ("taillight", "car_light_rear")):
            if name.startswith(prefix) and mat != expect_mat:
                errors.append(f"{rt}: {prefix} region must use {expect_mat}")
        names.setdefault(name, []).append(idx)
        parsed.append((rt, name, mat, ok_pts))

    # name uniqueness (mirror/handle/plate may repeat)
    for name, idxs in names.items():
        if name not in ("mirror", "handle", "plate") and len(idxs) > 1:
            errors.append(f"{tag}: duplicate region name {name!r} at {idxs}")

    # overlap
    for i in range(len(parsed)):
        for j in range(i + 1, len(parsed)):
            rti, ni, _, pi = parsed[i]
            rtj, nj, _, pj = parsed[j]
            if polygons_overlap(pi, pj):
                errors.append(f"{tag}: regions overlap: {ni} ({rti}) and {nj} ({rtj})")

    # required content
    mats_present = {m for _, _, m, _ in parsed}
    name_set = set(names)
    if "car_glass" not in mats_present:
        miss("car_glass", "missing car_glass region")
    if view == "front":
        need = [
            ("windshield", "car_glass"),
            ("headlight_l", "car_light_front"),
            ("headlight_r", "car_light_front"),
            ("signal_l", "car_signal_l"),
            ("signal_r", "car_signal_r"),
            ("grille", "car_trim"),
            ("plate", "car_trim"),
        ]
        for nm, mt in need:
            found = [1 for _, n, m, _ in parsed if n == nm and m == mt]
            if not found:
                miss(nm, f"missing required region {nm} ({mt})")
        if len([1 for _, n, m, _ in parsed if n == "mirror" and m == "car_trim"]) < 2:
            miss("mirror", "expected two mirror (car_trim) regions")
    elif view == "rear":
        need = [
            ("rear_window", "car_glass"),
            ("taillight_l", "car_light_rear"),
            ("taillight_r", "car_light_rear"),
            ("signal_l", "car_signal_l"),
            ("signal_r", "car_signal_r"),
        ]
        for nm, mt in need:
            found = [1 for _, n, m, _ in parsed if n == nm and m == mt]
            if not found:
                miss(nm, f"missing required region {nm} ({mt})")
        if not any(n == "plate" for _, n, _, _ in parsed):
            warnings.append(f"{tag}: no plate region (번호판이 사진에 보이지 않으면 생략)")
        if len([1 for _, n, m, _ in parsed if n == "mirror" and m == "car_trim"]) < 2:
            miss("mirror", "expected two mirror (car_trim) regions")
    else:  # side
        glasses = [1 for _, n, m, _ in parsed if m == "car_glass"]
        if not glasses:
            miss("car_glass", "missing side window (car_glass)")
        if not any(m == "car_light_front" for _, _, m, _ in parsed):
            miss("headlight", "missing headlight (car_light_front)")
        if not any(m == "car_light_rear" for _, _, m, _ in parsed):
            miss("taillight", "missing taillight (car_light_rear)")
        if not any(n == "mirror" and m == "car_trim" for _, n, m, _ in parsed):
            miss("mirror", "missing mirror (car_trim)")
        if not any(n == "handle" and m == "car_trim" for _, n, m, _ in parsed):
            miss("handle", "missing handle (car_trim)")
        if "plate" in name_set:
            warnings.append(f"{tag}: plate present on side view")

    # left/right semantics (car-based; front view is reversed in the image)
    for rt, name, mat, pts in parsed:
        cx = sum(p[0] for p in pts) / len(pts)
        if view in ("front", "rear"):
            car_left_is_image_right = view == "front"
            expect_right = car_left_is_image_right  # "_l" on car-left
            if mat == "car_signal_l" or name.endswith("_l"):
                if mat == "car_trim" and name == "mirror":
                    continue
                if mat == "car_signal_l" or name.startswith(("headlight", "taillight")):
                    on_right = cx > W / 2
                    if on_right != expect_right:
                        errors.append(f"{rt}: car-left region is on the wrong image side")
            if mat == "car_signal_r" or (name.endswith("_r") and name.startswith(("headlight", "taillight"))):
                on_right = cx > W / 2
                if on_right == expect_right:
                    errors.append(f"{rt}: car-right region is on the wrong image side")

    # front/rear left-right symmetry about the body centre (mean of partner-pair centres)
    if view in ("front", "rear"):
        cx = body_center(parsed, H)
        if cx is None:
            cx = W / 2
            warnings.append(f"{tag}: no left-right pair found, symmetry uses photo centre x={cx}")
        used = [False] * len(parsed)
        for i, (rt, name, mat, pts) in enumerate(parsed):
            if used[i]:
                continue
            mp = mirror_about(pts, cx)
            best = shape_dist(mp, pts)
            found = i if best <= TOL else None
            if found is None:
                for j, (rt2, name2, mat2, pts2) in enumerate(parsed):
                    if j == i or used[j]:
                        continue
                    same_mat = mat2 == mat or {mat, mat2} == {"car_signal_l", "car_signal_r"}
                    if not same_mat:
                        continue
                    d = shape_dist(mp, pts2)
                    best = min(best, d)
                    if d <= TOL:
                        found = j
                        break
            if found is None:
                # 짝이 사진에 없는 부위(ABSENT)면 경고, 그 밖에는 오류
                (warnings if name in absent else errors).append(
                    f"{tag}: region {name} ({rt}) has no left-right mirror counterpart "
                    f"(closest {best:.1f}px, limit {TOL}px)"
                )
            else:
                used[i] = True
                used[found] = True

    return len(parsed)


def main(argv):
    kinds = [a for a in argv[1:] if not a.startswith("-")] or KINDS
    unknown = [k for k in kinds if k not in KINDS]
    if unknown:
        print(f"unknown kind(s): {unknown}")
        return 2
    if not os.path.exists(JSON_PATH):
        print(f"missing {JSON_PATH}")
        return 1
    with open(JSON_PATH, encoding="utf-8") as f:
        data = json.load(f)
    errors, warnings = [], []
    total = 0
    for kind in kinds:
        if kind not in data:
            errors.append(f"missing kind {kind}")
            continue
        for view in VIEWS:
            if view not in data[kind]:
                errors.append(f"{kind}: missing view {view}")
                continue
            n = check_view(kind, view, data[kind][view], errors, warnings)
            total += n or 0
            counts = len(data[kind][view].get("regions", []))
            print(f"{kind}/{view}: {counts} regions checked")
    for w in warnings:
        print(f"WARN: {w}")
    if errors:
        print(f"\n{len(errors)} error(s):")
        for e in errors:
            print(" -", e)
        return 1
    print(f"\nOK: {total} regions in {len(kinds)} kinds, no errors")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
