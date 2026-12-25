# 얼굴 부속: 눈(짙은 갈색 홍채·옅은 흰자), 속눈썹, 눈썹(eyebrows_base), 치아 텍스처를 만든다.
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

import tex_common as C


NAME = "face"
A = C.ASSETS
EYE_SRC = A / "eyes" / "materials" / "brown_eye.png"
LASH_SRC = A / "eyelashes" / "eyelashes01" / "eyelashes01.png"
BROW_SRC = A / "eyebrows" / "eyebrow004" / "eyebrow004.png"  # 굵고 곧은 남성형
TEETH_SRC = A / "teeth" / "teeth_base" / "teeth.png"

IRIS_SRGB = np.array([104, 58, 32], dtype=np.float32) / 255.0  # 짙은 갈색 홍채
SCLERA_SRGB = np.array([0.86, 0.85, 0.83], dtype=np.float32)  # 순백이 아닌 흰자
LASH_SRGB = np.array([0.05, 0.045, 0.042], dtype=np.float32)  # 검은색 속눈썹
BROW_SRGB = np.array([0.05, 0.042, 0.038], dtype=np.float32)  # 검은색 눈썹
BLEED_PX = 12


def _rgba(p):
    return np.asarray(Image.open(p).convert("RGBA"), dtype=np.float32) / 255.0


def _alpha(a):
    return C.smoothstep(0.06, 0.9, a)


def _save_png_palette(path, rgba8):
    Image.fromarray(rgba8).quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).save(path, "PNG", optimize=True)


def _flat_normal(h, w):
    n = np.zeros((h, w, 3), dtype=np.uint8)
    n[..., 0], n[..., 1], n[..., 2] = 128, 128, 255
    return n


def _single_color(src_path, col_srgb, prefix, px, orm_rough):
    """검은 한 가지 색 + 알파 가장자리 정리 (속눈썹·눈썹)."""
    src = _rgba(src_path)
    h, w = src.shape[:2]
    inside = src[..., 3] >= 0.5
    col = np.broadcast_to(col_srgb, (h, w, 3)).astype(np.float32).copy()
    col = C.bleed(col, inside, px, col_srgb)
    alpha = _alpha(src[..., 3])
    rgba8 = np.round(np.dstack([col, alpha]) * 255.0).astype(np.uint8)
    return rgba8, src


def _eyes():
    src = _rgba(EYE_SRC)
    h, w = src.shape[:2]
    rgb = src[..., :3]
    L = C.luma(rgb)
    rg = rgb[..., 0] - rgb[..., 1]
    pupil = L < 0.12
    sclera = (L > 0.45) & (rg < 0.12) & ~pupil
    iris = ~pupil & ~sclera
    # 홍채: 동공 중심에서 가까운 눈을 골라 반지름으로 나누면 바깥 테를 가장 어둡게 할 수 있다
    n_p, _, st_p, cen_p = cv2.connectedComponentsWithStats(pupil.astype(np.uint8), 8)
    centers = [cen_p[i] for i in range(1, n_p) if st_p[i, cv2.CC_STAT_AREA] > 200]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dmin = np.full((h, w), np.inf, np.float32)
    idx = np.zeros((h, w), np.int32)
    for k, (cx, cy) in enumerate(centers):
        dk = np.hypot(xx - cx, yy - cy)
        upd = dk < dmin
        dmin[upd] = dk[upd]
        idx[upd] = k
    rel = np.zeros((h, w), np.float32)
    for k in range(len(centers)):
        sel = iris & (idx == k)
        if sel.any():
            rel[sel] = dmin[sel] / (np.percentile(dmin[sel], 98.0) + 1e-6)
    outer_dark = 1.0 - 0.5 * C.smoothstep(0.6, 1.0, rel)

    # 흰자 쪽 경계는 넓게 섞어 갈색에서 흰자로 부드럽게 넘어간다
    s_iris = C.blur(iris.astype(np.float32), 2.5)
    s_sclera = C.blur(sclera.astype(np.float32), 2.5)
    s_pupil = C.blur(pupil.astype(np.float32), 1.5)

    li = np.clip(L / (float(np.median(L[iris])) + 1e-6), 0.6, 1.0)
    ls = np.clip(L / (float(np.median(L[sclera])) + 1e-6), 0.9, 1.1)
    c_iris = IRIS_SRGB[None, None, :] * (0.62 + 0.5 * li)[..., None] * outer_dark[..., None]
    gray_i = C.luma(c_iris)[..., None]
    c_iris = gray_i + (c_iris - gray_i) * 0.7  # 주황 기를 줄여 짙은 갈색으로
    # 흰자는 거의 평평하게 (회색 띠 얼룩과 실핏줄을 약하게)
    c_sclera = SCLERA_SRGB[None, None, :] * (0.96 + 0.04 * ls)[..., None]
    c_pupil = np.array([0.05, 0.045, 0.04], dtype=np.float32)[None, None, :]
    col = c_iris * s_iris[..., None] + c_sclera * s_sclera[..., None] + c_pupil * s_pupil[..., None]
    col = np.clip(col, 0.0, 1.0)

    alpha = _alpha(src[..., 3])
    inside = src[..., 3] >= 0.5
    col = C.bleed(col, inside, BLEED_PX, IRIS_SRGB)
    rgba8 = np.round(np.dstack([col, alpha]) * 255.0).astype(np.uint8)

    rough = np.where(pupil, 0.08, 0.12).astype(np.float32)
    orm = np.stack([np.ones((h, w), np.float32), rough, np.zeros((h, w), np.float32)], axis=-1)
    orm8 = np.round(orm * 255.0).astype(np.uint8)

    _save_png_palette(C.TEX / "eyes_base.png", rgba8)
    C.save_jpg(C.TEX / "eyes_normal.jpg", _flat_normal(h, w), quality=92, subsampling=0)
    C.save_png(C.TEX / "eyes_orm.png", orm8)

    crop = (slice(107, 507), slice(517, 917))
    rows = [
        ("눈 전체: 원본 대 결과 (1024)", [("원본", np.round(src * 255).astype(np.uint8), 512), ("결과 base", rgba8, 512)]),
        ("홍채·흰자 100% (400x400)", [("원본", np.round(src * 255).astype(np.uint8)[crop], 400), ("결과", rgba8[crop], 400)]),
    ]
    C.write_preview(C.PREVIEW / "tex_eyes.png", "eyes: 눈 텍스처 비교", rows)
    print("eyes: sclera rgb max", rgba8[..., :3][sclera].max(axis=0).tolist(), "iris mean", rgba8[..., :3][iris].mean(axis=0).round(1).tolist(), "rough", float(rough.min()), float(rough.max()))
    return ["eyes_base.png", "eyes_normal.jpg", "eyes_orm.png"]


def _eyelashes():
    rgba8, src = _single_color(LASH_SRC, LASH_SRGB, "eyelashes", 8, 0.5)
    h, w = rgba8.shape[:2]
    _save_png_palette(C.TEX / "eyelashes_base.png", rgba8)
    C.save_jpg(C.TEX / "eyelashes_normal.jpg", _flat_normal(h, w), quality=92, subsampling=0)
    orm = np.zeros((h, w, 3), np.uint8)
    orm[..., 0], orm[..., 1] = 255, 128
    C.save_jpg(C.TEX / "eyelashes_orm.jpg", orm, quality=92, subsampling=0)
    rows = [("속눈썹: 원본 대 결과 (512)", [("원본", np.round(src * 255).astype(np.uint8), 512), ("결과 base", rgba8, 512)])]
    C.write_preview(C.PREVIEW / "tex_eyelashes.png", "eyelashes: 속눈썹 텍스처 비교", rows)
    print("eyelashes: alpha min/max", int(rgba8[..., 3].min()), int(rgba8[..., 3].max()), "rough 128 (0.50)")
    return ["eyelashes_base.png", "eyelashes_normal.jpg", "eyelashes_orm.jpg"]


def _eyebrows():
    rgba8, src = _single_color(BROW_SRC, BROW_SRGB, "eyebrows", 8, 0.5)
    _save_png_palette(C.TEX / "eyebrows_base.png", rgba8)
    rows = [("눈썹(eyebrow004): 원본 대 결과 (512)", [("원본", np.round(src * 255).astype(np.uint8), 512), ("결과 base", rgba8, 512)])]
    C.write_preview(C.PREVIEW / "tex_eyebrows.png", "eyebrows: 눈썹 텍스처 비교", rows)
    print("eyebrows: alpha min/max", int(rgba8[..., 3].min()), int(rgba8[..., 3].max()))
    return ["eyebrows_base.png"]


def _teeth():
    src = _rgba(TEETH_SRC)
    h, w = src.shape[:2]
    inside = src[..., 3] >= 0.5
    rgb = C.bleed(src[..., :3].copy(), inside, 16, np.array([0.12, 0.12, 0.12], dtype=np.float32))
    base8 = np.round(np.clip(rgb, 0, 1) * 255.0).astype(np.uint8)
    C.save_jpg(C.TEX / "teeth_base.jpg", base8, quality=90, subsampling=2)
    C.save_jpg(C.TEX / "teeth_normal.jpg", _flat_normal(h, w), quality=92, subsampling=0)
    orm = np.zeros((h, w, 3), np.uint8)
    orm[..., 0], orm[..., 1] = 255, 90  # 거칠기 0.35: 치아 표면은 조금 번들
    C.save_jpg(C.TEX / "teeth_orm.jpg", orm, quality=92, subsampling=0)
    o8 = np.round(src * 255).astype(np.uint8)
    rows = [
        ("치아 전체: 원본 대 결과 (2048→720)", [("원본", cv2.resize(o8, (720, 720), interpolation=cv2.INTER_AREA), 720), ("결과 base", cv2.resize(base8, (720, 720), interpolation=cv2.INTER_AREA), 720)]),
        ("100% 조각 (400x400)", [("원본", o8[700:1100, 700:1100, :3], 400), ("결과", base8[700:1100, 700:1100], 400)]),
    ]
    C.write_preview(C.PREVIEW / "tex_teeth.png", "teeth: 치아 텍스처 비교", rows)
    return ["teeth_base.jpg", "teeth_normal.jpg", "teeth_orm.jpg"]


def build() -> list:
    C.ensure_dirs()
    out = []
    out += _eyes()
    out += _eyelashes()
    out += _eyebrows()
    out += _teeth()
    return out


if __name__ == "__main__":
    build()
