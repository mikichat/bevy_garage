# 컷아웃 가장자리의 배경 회색 halo를 안쪽 옷 색으로 바꾸고 알파를 몇 픽셀 깎는 정리 스크립트
"""RGBA 컷아웃 정리 (TripoSR 입력과 텍스처 투영 입력 공용).

문제: 스튜디오 회색 배경(약 RGB 190,192,186)이 반투명 가장자리 픽셀에 섞여
      팔 바깥쪽·겨드랑이·옆구리·다리 안쪽에 밝은 흰 줄로 투영된다.
문제 2: 발 아래 바닥 그림자(무채색 밝은 회색)가 알파에 들어가 발 옆 회색 덩어리로 투영된다.
처리:
  0. 하단 3% 띠에서 채도가 낮고 밝기가 150~235인 밝은 무채색 픽셀을 마스크에서 뺀다 (어두운 신발은 남는다).
  1. 알파를 0.5로 이진화하고 가장 큰 연결 요소만 남긴 뒤 내부 구멍을 메운다.
  2. 마스크를 erode_px 만큼 깎는다 (가장자리 몇 픽셀 제거).
  3. 깎인 경계에서 halo_band 픽셀 안쪽 중 채도가 낮고 밝은 픽셀(배경 회색)을 halo로 본다.
  4. halo와 마스크 밖 픽셀의 RGB를 가장 가까운 정상 옷·피부 픽셀 색으로 대체한다.
  5. 알파는 깎인 이진 마스크를 그대로 쓴다. 부드러운 경계는 투영 단계에서 처리한다.
출력은 RGBA PNG 하나다. 원본은 건드리지 않는다.
"""
import argparse
import os

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def disk(r):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= r * r


def remove_floor_shadow(rgb, m, band=0.03, sat_max=30.0, lum_lo=150.0, lum_hi=235.0):
    """발 아래 바닥 그림자(무채색 밝은 회색)를 마스크에서 뺀다. 검은 신발은 채도·밝기 조건에 걸리지 않는다."""
    ys, _ = np.where(m)
    if len(ys) == 0:
        return m, 0
    y0, y1 = int(ys.min()), int(ys.max())
    r0 = int(y1 - band * (y1 - y0 + 1))
    band_mask = np.zeros_like(m)
    band_mask[r0:, :] = True
    sat = rgb.max(-1) - rgb.min(-1)
    lum = rgb.mean(-1)
    shadow = m & band_mask & (sat < sat_max) & (lum > lum_lo) & (lum < lum_hi)
    return m & ~shadow, int(shadow.sum())


def refine(rgba, erode_px=3, halo_band=6, sat_max=20.0, lum_min=165.0, shadow_band=0.03):
    rgb = rgba[..., :3].astype(np.float64) * 255.0
    alpha = rgba[..., 3]

    m = alpha > 0.5
    m, shadow_px = remove_floor_shadow(rgb, m, band=shadow_band)
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    m = ndi.binary_fill_holes(m)

    if erode_px > 0:
        me = ndi.binary_erosion(m, structure=disk(erode_px))
    else:
        me = m

    dist_in = ndi.distance_transform_edt(me)
    band = me & (dist_in <= halo_band)

    mx = rgb.max(-1)
    mn = rgb.min(-1)
    sat = mx - mn
    lum = rgb.mean(-1)
    halo = band & (sat < sat_max) & (lum > lum_min)

    good = me & ~halo
    if good.any():
        idx = ndi.distance_transform_edt(~good, return_distances=False, return_indices=True)
        rgb2 = rgb[idx[0], idx[1]]
    else:
        rgb2 = rgb

    out = np.zeros(rgba.shape, dtype=np.uint8)
    out[..., :3] = np.clip(rgb2 + 0.5, 0, 255).astype(np.uint8)
    out[..., 3] = me.astype(np.uint8) * 255
    stats = {
        "opaque_before": int(m.sum()),
        "opaque_after": int(me.sum()),
        "halo_pixels": int(halo.sum()),
        "shadow_pixels": int(shadow_px),
    }
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True, help="입력 RGBA PNG")
    ap.add_argument("--out", required=True, help="출력 RGBA PNG")
    ap.add_argument("--erode-px", type=int, default=3)
    ap.add_argument("--halo-band", type=int, default=6)
    ap.add_argument("--sat-max", type=float, default=20.0)
    ap.add_argument("--lum-min", type=float, default=165.0)
    ap.add_argument("--shadow-band", type=float, default=0.03, help="하단 그림자 제거 띠 (bbox 높이 비율)")
    args = ap.parse_args()

    img = np.asarray(Image.open(args.src).convert("RGBA")).astype(np.float64) / 255.0
    out, stats = refine(img, args.erode_px, args.halo_band, args.sat_max, args.lum_min, args.shadow_band)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    Image.fromarray(out, "RGBA").save(args.out)
    print({"out": args.out, **stats})


if __name__ == "__main__":
    main()
