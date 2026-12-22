"""다른 워커가 잘라낸 PNG가 없을 때 쓰는 보조 매트(스튜디오 회색 배경 전용).

rembg 같은 외부 모델을 받지 않고, 테두리 픽셀로 배경을 2차 다항식으로 추정한 뒤
색 거리로 전경 알파를 만든다. 결과는 <out>/*.png (RGBA).
품질은 워커가 만든 공식 컷아웃보다 낮을 수 있으므로, 컷아웃이 생기면 그쪽을 우선한다.
"""
import argparse
import os

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def fit_background(rgb, border=12):
    h, w, _ = rgb.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx = (xx / w - 0.5) * 2
    yy = (yy / h - 0.5) * 2
    sel = np.zeros((h, w), dtype=bool)
    sel[:border, :] = True
    sel[-border:, :] = True
    sel[:, :border] = True
    sel[:, -border:] = True
    terms = []
    for deg in range(5):
        for a in range(deg + 1):
            terms.append((xx ** (deg - a)) * (yy ** a))
    X = np.stack([t[sel] for t in terms], axis=1)
    bg = np.zeros_like(rgb)
    for ch in range(3):
        coef, *_ = np.linalg.lstsq(X, rgb[..., ch][sel], rcond=None)
        bg[..., ch] = sum(c * t for c, t in zip(coef, terms))
    return np.clip(bg, 0, 255)


def otsu(values, nbins=256):
    hist, edges = np.histogram(values, bins=nbins, range=(0.0, float(values.max()) + 1e-6))
    hist = hist.astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * (edges[:-1] + edges[1:]) / 2)
    mu_t = mu[-1]
    denom = omega * (1 - omega)
    denom[denom == 0] = 1e-9
    sigma = (mu_t * omega - mu) ** 2 / denom
    return float(edges[int(np.argmax(sigma))])


def make_matte(img_path, out_path, thresh=None, thresh_floor=16.0, keep_ratio=0.02, erode=0):
    rgb = np.asarray(Image.open(img_path).convert("RGB")).astype(np.float32)
    bg = fit_background(rgb)
    delta = rgb - bg
    diff = np.sqrt((delta ** 2).mean(axis=-1))
    # 바닥 그림자(중립적으로 어두워지는 픽셀)는 전경에서 제외한다.
    dmax = delta.max(axis=-1); dmin = delta.min(axis=-1); dmean = delta.mean(axis=-1)
    bright = rgb.mean(axis=-1)
    shadow_like = (dmax < 6.0) & ((dmax - dmin) < 15.0) & (dmean < 0.0) & (bright > 110.0)
    diff = np.where(shadow_like, 0.0, diff)
    t = float(thresh) if thresh is not None else max(thresh_floor, otsu(diff))
    # 이진 마스크: 배경 차이가 큰 픽셀
    m = diff > t
    # 작은 점 제거 + 구멍 채우기
    m = ndi.binary_opening(m, structure=np.ones((3, 3)))
    lbl, n = ndi.label(m)
    if n == 0:
        raise RuntimeError("no foreground found")
    sizes = ndi.sum(m, lbl, index=np.arange(1, n + 1))
    max_size = sizes.max()
    keep = np.zeros_like(m)
    for i, s in enumerate(sizes, start=1):
        # 바닥 그림자처럼 떨어진 조각은 버리고, 전경과 이어진 주요 덩어리만 남긴다.
        if s >= max(keep_ratio * m.sum(), 0.2 * max_size):
            keep |= lbl == i
    m = ndi.binary_fill_holes(keep)
    if erode > 0:
        m = ndi.binary_erosion(m, iterations=erode)
    # 부드러운 알파: 이진 마스크 경계 안쪽은 1, 경계 1px는 거리 비율로 반투명
    dist = ndi.gaussian_filter(diff, 0.8)
    soft = np.clip((dist - t * 0.75) / (t * 0.5), 0.0, 1.0)
    # 마스크 바깥은 0, 안쪽 깊은 곳은 1
    inner = ndi.binary_erosion(m, iterations=2)
    alpha = np.where(inner, 1.0, np.where(m, np.maximum(soft, 0.35), 0.0))
    alpha = ndi.gaussian_filter(alpha, 0.5)
    alpha = np.clip(alpha, 0, 1)
    out = np.dstack([rgb.astype(np.uint8), (alpha * 255 + 0.5).astype(np.uint8)])
    Image.fromarray(out, "RGBA").save(out_path)
    ys, xs = np.where(alpha > 0.5)
    return {"bg_thresh": round(t, 2), "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "fg_pixels": int((alpha > 0.5).sum())}


def make_matte_person(img_path, out_path, bright_thr=118.0, chroma_thr=22.0):
    """스튜디오 인물 전용: 중립 회색 그림자와 밝은 회색 배경을 색도/명도로 분리한다."""
    rgb = np.asarray(Image.open(img_path).convert("RGB")).astype(np.float32)
    bright = rgb.mean(axis=-1)
    chroma = rgb.max(axis=-1) - rgb.min(axis=-1)
    m = (bright < bright_thr) | (chroma > chroma_thr)
    m = ndi.binary_opening(m, structure=np.ones((3, 3)))
    lbl, n = ndi.label(m)
    sizes = ndi.sum(m, lbl, index=np.arange(1, n + 1))
    keep = np.zeros_like(m)
    mx = sizes.max()
    for i, s in enumerate(sizes, start=1):
        if s >= 0.2 * mx:
            keep |= lbl == i
    m = ndi.binary_fill_holes(keep)
    m = ndi.binary_closing(m, structure=np.ones((3, 3)))
    m = ndi.binary_fill_holes(m)
    # 부드러운 1px 경계
    alpha = ndi.gaussian_filter(m.astype(np.float32), 0.6)
    # 마스크 안쪽은 1로 고정
    inner = ndi.binary_erosion(m, iterations=1)
    alpha = np.where(inner, 1.0, alpha)
    alpha = np.clip(alpha, 0, 1)
    out = np.dstack([rgb.astype(np.uint8), (alpha * 255 + 0.5).astype(np.uint8)])
    Image.fromarray(out, "RGBA").save(out_path)
    ys, xs = np.where(alpha > 0.5)
    return {"bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "fg_pixels": int((alpha > 0.5).sum()), "mode": "person"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=["bg", "person"], default="bg")
    ap.add_argument("--thresh", type=float, default=None, help="고정 임계값(미지정 시 Otsu)")
    ap.add_argument("--thresh-floor", type=float, default=16.0)
    ap.add_argument("--keep-ratio", type=float, default=0.02)
    ap.add_argument("--erode", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for name in sorted(os.listdir(args.in_dir)):
        if not name.lower().endswith(".png"):
            continue
        src = os.path.join(args.in_dir, name)
        dst = os.path.join(args.out_dir, os.path.splitext(name)[0] + "_cutout.png")
        try:
            if args.mode == "person":
                info = make_matte_person(src, dst)
            else:
                info = make_matte(src, dst, args.thresh, args.thresh_floor, args.keep_ratio, args.erode)
            print(name, info)
        except Exception as e:
            print("FAIL", name, repr(e))


if __name__ == "__main__":
    main()
