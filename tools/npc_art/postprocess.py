# 생성 원본을 앞뒤 분할, GrabCut 알파 컷아웃, 검수용 대조 시트로 가공하는 스크립트
"""Post-process production originals.

Run with a Python that has numpy, PIL, scipy and cv2 (the 3D worker venv has them;
nothing is installed here).

  split   : cut each people sheet into the left (front) and right (back) half.
  cutout  : cv2.grabCut from a border-based rectangle, keep the largest connected
            region, fill holes, erode the alpha edge 2 px inward, write RGBA PNG.
  contact : review sheets for originals and cutouts.
  all     : split, cutout, contact in that order.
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
KINDS = ["sedan", "hatchback", "suv", "van", "bus", "truck"]
VIEWS = ["side", "front", "rear", "34"]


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


def split_people() -> None:
    PEOPLE_DIR.mkdir(parents=True, exist_ok=True)
    for look in range(8):
        sheet_path = C.resolve_out(f"raw/people/look{look}_sheet.png") if look else \
            C.resolve_out("raw/people/pilot_look0_sheet_noshadow.png")
        sheet = Image.open(sheet_path).convert("RGB")
        w, h = sheet.size
        mid = w // 2
        sheet.crop((0, 0, mid, h)).save(PEOPLE_DIR / f"look{look}_front.png")
        sheet.crop((mid, 0, w, h)).save(PEOPLE_DIR / f"look{look}_back.png")
        print(f"split look{look}: {sheet_path.name} {w}x{h} -> front/back {mid}x{h}")


def grabcut_alpha(src: Path, dst: Path, margin: int = 14, iters: int = 6, erode_px: int = 2) -> dict:
    bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"cannot read {src}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    # Background per row = median of the left and right 8-pixel edge columns, smoothed vertically.
    # A row model lets the floor, which is lighter toward the bottom, count as background.
    edge = np.concatenate([rgb[:, :8], rgb[:, -8:]], axis=1).astype(np.float32)
    bg_row = ndi.median_filter(np.median(edge, axis=1), size=(31, 1))
    diff = np.sqrt(((rgb.astype(np.float32) - bg_row[:, None, :]) ** 2).mean(axis=-1))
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


def cutout_all() -> None:
    report = {}
    sources = sorted(PEOPLE_DIR.glob("look*_*.png")) + [
        p for p in sorted(VEHICLE_DIR.glob("*.png"))
    ]
    for src in sources:
        dst_dir = CUT_PEOPLE if src.parent == PEOPLE_DIR else CUT_VEHICLES
        dst = dst_dir / src.name
        stats = grabcut_alpha(src, dst)
        report[src.name] = stats
        flag = " BORDER!" if stats["touches_border"] else ""
        print(f"cutout {src.name}: bbox={stats['bbox']} alpha_px={stats['alpha_px']}{flag}", flush=True)
    C.write_json(C.REPORT_DIR / "cutout_report.json", report)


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
    ap.add_argument("step", choices=["split", "cutout", "contact", "all"])
    args = ap.parse_args()
    C.ensure_output_dirs()
    if args.step in ("split", "all"):
        split_people()
    if args.step in ("cutout", "all"):
        cutout_all()
    if args.step in ("contact", "all"):
        contact_all()


if __name__ == "__main__":
    main()
