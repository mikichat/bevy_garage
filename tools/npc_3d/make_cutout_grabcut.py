"""GrabCut 기반 자동차(흰 차체+회색 배경) 보조 매트. 알파가 있는 공식 컷아웃이 없을 때만 사용."""
import argparse
import os
import sys

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_cutout import fit_background


def grabcut_cutout(img_path, out_path, rect=None, margin=14, diff_thr=22.0, iters=6):
    rgb = np.asarray(Image.open(img_path).convert("RGB")).astype(np.float32)
    h, w, _ = rgb.shape
    if rect is None:
        bg = fit_background(rgb, border=10)
        diff = np.sqrt(((rgb - bg) ** 2).mean(axis=-1))
        m = diff > diff_thr
        # 큰 덩어리만 남겨 차체 대략 bbox 추정
        lbl, n = ndi.label(m)
        if n == 0:
            raise RuntimeError("no coarse fg")
        sizes = ndi.sum(m, lbl, index=np.arange(1, n + 1))
        big = lbl == (int(np.argmax(sizes)) + 1)
        ys, xs = np.where(big)
        x0, x1 = max(int(xs.min()) - margin, 2), min(int(xs.max()) + margin, w - 3)
        y0, y1 = max(int(ys.min()) - margin, 2), min(int(ys.max()) + margin, h - 3)
    else:
        x0, y0, x1, y1 = rect
    rect_tuple = (x0, y0, x1 - x0, y1 - y0)
    bgr = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)
    mask = np.zeros((h, w), dtype=np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    # rect 바깥은 확실한 배경
    mask[:] = cv2.GC_BGD
    cv2.grabCut(bgr, mask, rect_tuple, bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(bool)
    fg = ndi.binary_opening(fg, structure=np.ones((3, 3)))
    lbl, n = ndi.label(fg)
    if n:
        sizes = ndi.sum(fg, lbl, index=np.arange(1, n + 1))
        fg = lbl == (int(np.argmax(sizes)) + 1)
    fg = ndi.binary_closing(fg, structure=np.ones((7, 7)))
    fg = ndi.binary_fill_holes(fg)
    # alpha: 경계 1px 부드럽게, 안쪽은 1
    alpha = ndi.gaussian_filter(fg.astype(np.float32), 0.8)
    inner = ndi.binary_erosion(fg, iterations=2)
    alpha = np.where(inner, 1.0, np.clip(alpha, 0, 1))
    out = np.dstack([rgb.astype(np.uint8), (alpha * 255 + 0.5).astype(np.uint8)])
    Image.fromarray(out, "RGBA").save(out_path)
    ys, xs = np.where(alpha > 0.5)
    return {"rect": list(rect_tuple), "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "fg_pixels": int((alpha > 0.5).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--margin", type=int, default=14)
    ap.add_argument("--iters", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for name in sorted(os.listdir(args.in_dir)):
        if not name.lower().endswith(".png"):
            continue
        src = os.path.join(args.in_dir, name)
        dst = os.path.join(args.out_dir, os.path.splitext(name)[0] + "_cutout.png")
        try:
            print(name, grabcut_cutout(src, dst, margin=args.margin, iters=args.iters))
        except Exception as e:
            print("FAIL", name, repr(e))


if __name__ == "__main__":
    main()
