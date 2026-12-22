# 생성 원본을 앞뒤 분할, GrabCut 알파 컷아웃, 바닥 그림자 제거, 검수용 대조 시트와 차량 방향 기록으로 가공하는 스크립트
"""Post-process production originals.

Run with a Python that has numpy, PIL, scipy and cv2 (the 3D worker venv has them;
nothing is installed here).

  split   : cut each people sheet into the left (front) and right (back) half.
            Looks in SEAM_LOOKS are cut at the empty gap between the two figures instead,
            because their front hand reached the sheet midline.
  cutout  : cv2.grabCut with a row-wise background model, keep the largest connected
            region, remove floor shadow (people) or the band below the tyres (vehicles),
            fill small holes, erode the alpha edge 2 px inward, write RGBA PNG.
            --only NAME[,NAME] limits the run to the named files.
  contact : review sheets for originals and cutouts.
  facing  : vehicles_facing.json, the side each vehicle's front points to in its side photo.
  all     : split, cutout, contact, facing in that order.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

PEOPLE_DIR = C.OUT_ROOT / "people"
VEHICLE_DIR = C.OUT_ROOT / "vehicles"
CUT_PEOPLE = C.CUTOUT_DIR / "people"
CUT_VEHICLES = C.CUTOUT_DIR / "vehicles"
FACING_JSON = C.OUT_ROOT / "vehicles_facing.json"
KINDS = ["sedan", "hatchback", "suv", "van", "bus", "truck"]
VIEWS = ["side", "front", "rear", "34"]
# Looks whose front hand reached the sheet midline (x 763..767). Cut at the gap between figures instead.
SEAM_LOOKS = {1, 4}
PANEL_W = 768


def largest(mask: np.ndarray) -> np.ndarray:
    lbl, n = ndi.label(mask)
    if n == 0:
        return mask
    sizes = ndi.sum(mask, lbl, index=np.arange(1, n + 1))
    return lbl == (int(np.argmax(sizes)) + 1)


def column_blobs(mask: np.ndarray, frac: float) -> np.ndarray:
    """Keep the largest blob plus sizeable blobs whose x-range overlaps it (e.g. a head split off by a neck).

    Blobs outside the body's column range, such as a floor patch beside the feet, are dropped.
    """
    lbl, n = ndi.label(mask)
    if n == 0:
        return mask
    idx = np.arange(1, n + 1)
    sizes = ndi.sum(mask, lbl, index=idx)
    big = int(np.argmax(sizes)) + 1
    xs = ndi.find_objects(lbl)
    bx0, bx1 = xs[big - 1][1].start, xs[big - 1][1].stop
    keep = [big]
    for i in idx:
        if i == big or sizes[i - 1] < frac * sizes.max():
            continue
        sx0, sx1 = xs[i - 1][1].start, xs[i - 1][1].stop
        if sx0 < bx1 and sx1 > bx0:
            keep.append(i)
    return np.isin(lbl, keep)


def fill_small_holes(mask: np.ndarray, max_area: int) -> np.ndarray:
    """Fill enclosed holes up to max_area pixels only, so larger background gaps stay open."""
    holes = ndi.binary_fill_holes(mask) & ~mask
    lbl, n = ndi.label(holes)
    if n == 0:
        return mask
    sizes = ndi.sum(holes, lbl, index=np.arange(1, n + 1))
    small_ids = np.where(sizes <= max_area)[0] + 1
    return mask | np.isin(lbl, small_ids)


def row_background(rgb: np.ndarray) -> np.ndarray:
    """Background colour per row: median of the left and right 8-pixel edge columns, smoothed vertically."""
    edge = np.concatenate([rgb[:, :8], rgb[:, -8:]], axis=1).astype(np.float32)
    return ndi.median_filter(np.median(edge, axis=1), size=(31, 1))


def seam_center(rgb: np.ndarray) -> int:
    """Centre of the widest near-empty column run between the two figures of a people sheet."""
    bg = row_background(rgb)
    diff = np.sqrt(((rgb.astype(np.float32) - bg[:, None, :]) ** 2).mean(axis=-1))
    col = (diff > 22.0).sum(axis=0)
    best = (0, 0, 0)
    i = 700
    while i < 860:
        if col[i] <= 3:
            j = i
            while j < 860 and col[j] <= 3:
                j += 1
            if j - i > best[0]:
                best = (j - i, i, j)
            i = j
        else:
            i += 1
    if best[0] == 0:
        raise RuntimeError("no seam gap found between the two figures")
    return (best[1] + best[2]) // 2


def split_people() -> None:
    PEOPLE_DIR.mkdir(parents=True, exist_ok=True)
    for look in range(8):
        sheet_path = C.resolve_out(f"raw/people/look{look}_sheet.png") if look else \
            C.resolve_out("raw/people/pilot_look0_sheet_noshadow.png")
        sheet = Image.open(sheet_path).convert("RGB")
        w, h = sheet.size
        if look in SEAM_LOOKS:
            s = seam_center(np.asarray(sheet))
            front = sheet.crop((s - PANEL_W, 0, s, h))
            back = Image.new("RGB", (PANEL_W, h))
            back.paste(sheet.crop((s, 0, w, h)), (0, 0))
            # Pad the right side with the sheet's edge column, which is background.
            edge_col = sheet.crop((w - 1, 0, w, h)).resize((PANEL_W - (w - s), h))
            back.paste(edge_col, (w - s, 0))
            front.save(PEOPLE_DIR / f"look{look}_front.png")
            back.save(PEOPLE_DIR / f"look{look}_back.png")
            print(f"split look{look} at seam x={s}: front [{s - PANEL_W},{s}) back [{s},{s + PANEL_W})")
            continue
        mid = w // 2
        sheet.crop((0, 0, mid, h)).save(PEOPLE_DIR / f"look{look}_front.png")
        sheet.crop((mid, 0, w, h)).save(PEOPLE_DIR / f"look{look}_back.png")
        print(f"split look{look}: {sheet_path.name} {w}x{h} -> front/back {mid}x{h}")


def remove_shadow(fg: np.ndarray, rgb: np.ndarray, diff: np.ndarray, bg: np.ndarray, kind: str) -> np.ndarray:
    """Drop grey shadow pixels on the floor. People: beside the body. Vehicles: below the tyres and beside the body."""
    h, w = fg.shape
    f = rgb.astype(np.float32)
    lum = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    bg_lum = 0.299 * bg[:, 0] + 0.587 * bg[:, 1] + 0.114 * bg[:, 2]
    mx, mn = f.max(axis=-1), f.min(axis=-1)
    sat = (mx - mn) / (mx + 1.0)
    shadow_like = (sat < 0.15) & (diff > 8) & (diff < 80) & (lum < bg_lum[:, None] - 5)
    if kind == "vehicle":
        # Core of the vehicle near the ground = dark tyres and white bodywork. Grey floor shadow is neither,
        # so it is removed when it lies beyond that span.
        strong = fg & ((lum < 45) | ((lum > 150) & (sat < 0.15)))
    else:
        # Core of a person in the bottom band = dark clothes and shoes. Floor shadow (lum ~130-160) is not core.
        strong = fg & (lum < 100)
    if kind == "vehicle":
        ground = tyre_ground(fg, lum)
        if ground is None:
            return fg
        fg[ground + 3:] = False
        # Floor shadow band: the strip in the last 12 px above the tyre bottoms and below them,
        # outside the core span. Wider bands also cut shaded bodywork (bus, van and truck rear corners).
        top, bottom = max(ground - 12, 0), min(ground + 4, h)
    else:
        top, bottom = int(0.78 * h), h
    xs = np.arange(w)
    for y in range(top, bottom):
        row = fg[y]
        if not row.any():
            continue
        cand = row & shadow_like[y]
        if not cand.any():
            continue
        sx = np.where(strong[y])[0]
        if sx.size:
            a, b = sx.min() - 3, sx.max() + 3
            cand &= (xs < a) | (xs > b)
        elif kind == "vehicle":
            continue  # no tyre in this row: leave it alone
        fg[y] = row & ~cand
    return fg


def tyre_ground(fg: np.ndarray, lum: np.ndarray) -> int | None:
    """Tyre bottom row: the lowest row in the lower part of the vehicle that holds dark rubber pixels.

    Tyres split into several dark blobs (light rims break the ring), so single-blob shape tests fail.
    """
    ys_fg = np.where(fg.any(axis=1))[0]
    if ys_fg.size == 0:
        return None
    top, bot = ys_fg.min(), ys_fg.max()
    dark = fg & (lum < 45)
    counts = dark.sum(axis=1)
    rows = np.where(counts >= 5)[0]
    rows = rows[rows >= top + 0.55 * (bot - top)]
    return int(rows.max()) if rows.size else None


def grabcut_alpha(src: Path, dst: Path, kind: str, margin: int = 14, iters: int = 6, erode_px: int = 2) -> dict:
    bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"cannot read {src}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    # A row model lets the floor, which is lighter toward the bottom, count as background.
    bg = row_background(rgb)
    diff = np.sqrt(((rgb.astype(np.float32) - bg[:, None, :]) ** 2).mean(axis=-1))
    coarse = column_blobs(diff > 22.0, frac=0.02)
    ys, xs = np.where(coarse)
    x0, x1 = max(int(xs.min()) - margin, 1), min(int(xs.max()) + margin, w - 2)
    y0, y1 = max(int(ys.min()) - margin, 1), min(int(ys.max()) + margin, h - 2)

    # Outside the rectangle is definite background. Inside it, pixels close to the background colour
    # start as probable background so the gaps between arms, legs and body do not become foreground.
    mask = np.zeros((h, w), np.uint8)
    mask[y0:y1, x0:x1] = cv2.GC_PR_FGD
    mask[(diff <= 14.0) & (mask == cv2.GC_PR_FGD)] = cv2.GC_PR_BGD
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(bgr, mask, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    fg = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    # Close first so thin necks do not split the head off the body before the largest-region step.
    # The 5x5 opening cuts thin bridges, e.g. a floor patch touching a shoe.
    fg = ndi.binary_closing(fg, structure=np.ones((5, 5)))
    fg = ndi.binary_opening(fg, structure=np.ones((5, 5)))
    fg = largest(fg)
    fg = remove_shadow(fg, rgb, diff, bg, kind)
    fg = largest(fg)
    fg = ndi.binary_closing(fg, structure=np.ones((3, 3)))
    fg = fill_small_holes(fg, max_area=300)
    fg = largest(fg)
    alpha = ndi.binary_erosion(fg, structure=np.ones((3, 3)), iterations=erode_px)

    out = np.dstack([rgb, (alpha * 255).astype(np.uint8)])
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out, "RGBA").save(dst)
    ays, axs = np.where(alpha)
    bbox = [int(axs.min()), int(ays.min()), int(axs.max()), int(ays.max())]
    return {
        "rect": [x0, y0, x1, y1], "bbox": bbox, "alpha_px": int(alpha.sum()),
        "touches_border": bool(bbox[0] <= 0 or bbox[1] <= 0 or bbox[2] >= w - 1 or bbox[3] >= h - 1),
    }


def cutout_all(only: set[str] | None = None) -> None:
    report = {}
    sources = [(p, "person") for p in sorted(PEOPLE_DIR.glob("look*_*.png"))] + [
        (p, "vehicle") for p in sorted(VEHICLE_DIR.glob("*.png"))
    ]
    for src, kind in sources:
        if only and src.name not in only:
            continue
        dst_dir = CUT_PEOPLE if kind == "person" else CUT_VEHICLES
        dst = dst_dir / src.name
        stats = grabcut_alpha(src, dst, kind)
        report[src.name] = stats
        flag = " BORDER!" if stats["touches_border"] else ""
        print(f"cutout {src.name}: bbox={stats['bbox']} alpha_px={stats['alpha_px']}{flag}", flush=True)
    if only:
        return
    C.write_json(C.REPORT_DIR / "cutout_report.json", report)


def facing_all() -> None:
    """Front side of each vehicle in its side photo: taillights are red, so the front is the other end."""
    result = {}
    for kind in KINDS:
        a = np.asarray(Image.open(VEHICLE_DIR / f"{kind}_side.png").convert("RGB")).astype(np.int32)
        red = (a[..., 0] > 120) & (a[..., 0] > 1.6 * a[..., 1]) & (a[..., 0] > 1.6 * a[..., 2])
        ys, xs = np.where(red)
        if xs.size == 0:
            raise RuntimeError(f"no red taillight found in {kind}_side.png")
        cx = xs.mean() / a.shape[1]
        result[kind] = "right" if cx < 0.5 else "left"
        print(f"facing {kind}: taillight centre x={cx:.3f} front={result[kind]} red_px={xs.size}")
    C.write_json(FACING_JSON, result)


def fit(img: Image.Image, cw: int, ch: int, bg: tuple[int, int, int]) -> Image.Image:
    cell = Image.new("RGB", (cw, ch), bg)
    im = img.copy()
    im.thumbnail((cw - 8, ch - 8))
    cell.paste(im, ((cw - im.width) // 2, (ch - im.height) // 2), im if im.mode == "RGBA" else None)
    return cell


def load_rgba_over(path: Path, bg: tuple[int, int, int]) -> Image.Image:
    im = Image.open(path).convert("RGBA")
    base = Image.new("RGBA", im.size, bg + (255,))
    base.alpha_composite(im)
    return base.convert("RGB")


def contact_grid(rows: list[list[tuple[str, Image.Image | None]]], row_labels: list[str],
                 col_labels: list[str], cw: int, ch: int, out: Path) -> None:
    label_h, label_w = 22, 90
    width = label_w + cw * len(col_labels)
    height = label_h + (ch + 4) * len(rows)
    sheet = Image.new("RGB", (width, height), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for j, lab in enumerate(col_labels):
        draw.text((label_w + j * cw + 6, 5), lab, fill=(230, 230, 230))
    for i, (rlab, row) in enumerate(zip(row_labels, rows)):
        y = label_h + i * (ch + 4)
        draw.text((6, y + ch // 2), rlab, fill=(230, 230, 230))
        for j, (_, img) in enumerate(row):
            if img is not None:
                sheet.paste(img, (label_w + j * cw, y))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"contact {out} {sheet.size}")


def contact_all() -> None:
    bg = (122, 122, 122)
    cw, ch = 200, 270
    rows, labels = [], []
    for look in range(8):
        cells = []
        for name in (f"look{look}_front", f"look{look}_back"):
            cells.append((name, fit(Image.open(PEOPLE_DIR / f"{name}.png").convert("RGB"), cw, ch, bg)))
        for name in (f"look{look}_front", f"look{look}_back"):
            p = CUT_PEOPLE / f"{name}.png"
            cells.append((name + "_cut", fit(load_rgba_over(p, (40, 40, 60)), cw, ch, (40, 40, 60))))
        rows.append(cells)
        labels.append(f"look{look}")
    contact_grid(rows, labels, ["front", "back", "front cut", "back cut"], cw, ch,
                 C.OUT_ROOT / "contact_people.png")

    cw, ch = 300, 220
    rows, labels = [], []
    for kind in KINDS:
        cells = []
        for view in VIEWS:
            p = VEHICLE_DIR / f"{kind}_{view}.png"
            cells.append((view, fit(Image.open(p).convert("RGB"), cw, ch, bg)))
        for view in VIEWS:
            p = CUT_VEHICLES / f"{kind}_{view}.png"
            cells.append((view + "_cut", fit(load_rgba_over(p, (40, 40, 60)), cw, ch, (40, 40, 60))))
        rows.append(cells)
        labels.append(kind)
    contact_grid(rows, labels, [f"{v}" for v in VIEWS] + [f"{v} cut" for v in VIEWS], cw, ch,
                 C.OUT_ROOT / "contact_vehicles.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["split", "cutout", "contact", "facing", "all"])
    ap.add_argument("--only", help="comma-separated file names for cutout, e.g. look1_front.png,bus_front.png")
    args = ap.parse_args()
    C.ensure_output_dirs()
    only = set(args.only.split(",")) if args.only else None
    if args.step in ("split", "all"):
        split_people()
    if args.step in ("cutout", "all"):
        cutout_all(only)
    if args.step in ("contact", "all"):
        contact_all()
    if args.step in ("facing", "all"):
        facing_all()


if __name__ == "__main__":
    main()
