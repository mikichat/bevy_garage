# 머리카락: short02(기본)와 short04를 검은색에 가까운 짙은 갈색 가닥 텍스처로 다시 칠한다.
from __future__ import annotations

import numpy as np
from PIL import Image

import tex_common as C


NAME = "hair"
HAIR = C.ASSETS / "hair"
SRC = {
    # 출력 접두사: (diffuse RGBA, 노멀 파일 또는 None)
    "hair": (HAIR / "short02" / "short02_diffuse.png", HAIR / "short02" / "short02_normal.png"),
    "hair04": (HAIR / "short04" / "short04_diffuse.png", None),
}
BASE_SRGB = np.array([24, 18, 15], dtype=np.float32) / 255.0  # 검은색에 가까운 아주 짙은 갈색
SEED = 20261225
BLEED_PX = 24


def _one(prefix: str, diff_path, norm_path) -> None:
    rgba = np.asarray(Image.open(diff_path).convert("RGBA"), dtype=np.float32) / 255.0
    # 원본 오른쪽 아래 MakeHuman 표시는 알파를 끈다 (머리카락 섬은 그 자리에 없다)
    rgba[1850:, 1600:, :] = 0.0
    H, W = rgba.shape[:2]
    rgb, a = rgba[..., :3], rgba[..., 3]
    L = C.luma(rgb)

    # 가닥 밝기: 중앙값으로 나눠 상대 밝기만 남긴다 (색조는 BASE_SRGB 한 가지)
    inside = a >= 0.5
    med = float(np.median(L[inside])) + 1e-6
    # 가닥끼리 명암 차이를 키운다 (색은 여전히 거의 검정에 가까운 갈색)
    lum_n = np.clip(L / med, 0.15, 2.8)
    col = BASE_SRGB[None, None, :] * (0.15 + 0.85 * lum_n)[..., None]

    # 알파 가장자리 정리: 흐린 잡음을 걷고, 투명한 곳의 색은 안쪽 가닥 색으로 번지게 채운다
    alpha = C.smoothstep(0.08, 0.85, a)
    col = C.bleed(col, inside, BLEED_PX, BASE_SRGB)

    # 노멀: 가닥 방향의 얕은 높이 (원본 노멀이 있으면 그 위에 얹는다)
    hp = L - C.blur(L, 2.0)
    detail_h = C.height_to_normal(C.blur(hp, 0.6), 2.2)
    if norm_path is not None:
        base_n = C.load_rgb(norm_path)
    else:
        base_n = np.zeros((H, W, 3), dtype=np.uint8)
        base_n[..., 0], base_n[..., 1], base_n[..., 2] = 128, 128, 255
    nout = C.add_normal_xy(base_n, detail_h, 0.8).astype(np.float32)
    nout = C.bleed(nout, inside, BLEED_PX, np.array([128, 128, 255], dtype=np.float32))

    # 거칠기 0.35~0.55: 어두운 가닥이 조금 더 거칠다. AO는 가닥 틈만 약하게.
    rough = np.clip(0.45 - 0.08 * (lum_n - 1.0), 0.35, 0.55).astype(np.float32)
    ao = np.clip(0.72 + 0.28 * np.minimum(lum_n, 1.0), 0.0, 1.0).astype(np.float32)
    rough = C.bleed(rough, inside, BLEED_PX, 0.45)
    ao = C.bleed(ao, inside, BLEED_PX, 1.0)

    base_rgba = np.dstack([col, alpha])
    base8 = np.round(np.clip(base_rgba, 0.0, 1.0) * 255.0).astype(np.uint8)
    orm = np.stack([ao, rough, np.zeros_like(ao)], axis=-1)
    orm8 = np.round(np.clip(orm, 0.0, 1.0) * 255.0).astype(np.uint8)
    nout8 = np.clip(np.round(nout), 0, 255).astype(np.uint8)

    # 거의 한 가지 색조라 256색 팔레트로 줄여도 가닥 차이는 남고 용량이 절반 이하가 된다
    Image.fromarray(base8).quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).save(
        C.TEX / f"{prefix}_base.png", "PNG", optimize=True
    )
    C.save_jpg(C.TEX / f"{prefix}_normal.jpg", nout8, quality=92, subsampling=0)
    C.save_jpg(C.TEX / f"{prefix}_orm.jpg", orm8, quality=90, subsampling=0)

    # 비교 그림: 전체 두 장 + 100% 조각 두 개 + 보조 채널
    o_rgba = np.round(rgba * 255.0).astype(np.uint8)
    o_small = np.asarray(Image.fromarray(o_rgba).resize((720, 720), Image.LANCZOS))
    r_small = np.asarray(Image.fromarray(base8).resize((720, 720), Image.LANCZOS))
    rows = [
        (f"{prefix}: 전체 원본 diffuse 대 결과 base (알파 포함, 배경 어둡게)", [("원본", o_small, 720), ("결과 base", r_small, 720)]),
        ("100% 가닥 조각 (400x400)", [("원본", o_rgba[900:1300, 700:1100], 400), ("결과", base8[900:1300, 700:1100], 400)]),
        ("100% 알파 가장자리 조각 (400x400)", [("원본", o_rgba[60:460, 1000:1400], 400), ("결과", base8[60:460, 1000:1400], 400)]),
        ("보조: 노멀 · 거칠기(G) · 금속성(B=0)", [
            ("결과 normal", cv2_resize(nout8, 480), 480),
            ("G=거칠기", cv2_resize(orm8[..., 1], 480), 480),
        ]),
    ]
    C.write_preview(C.PREVIEW / f"tex_{prefix}.png", f"{prefix}: 머리카락 텍스처 비교", rows)

    print(f"{prefix}: alpha min/max", float(a.min()), float(a.max()), "frac>0.5", round(float(inside.mean()), 4))
    print(f"{prefix}: rough min/max", int(orm8[..., 1].min()), int(orm8[..., 1].max()), "metal min/max", int(orm8[..., 2].min()), int(orm8[..., 2].max()))
    print(f"{prefix}: base rgb mean (opaque)", base8[..., :3][alpha > 0.5].mean(axis=0).round(1).tolist())


def cv2_resize(arr: np.ndarray, s: int) -> np.ndarray:
    import cv2

    return cv2.resize(arr, (s, s), interpolation=cv2.INTER_AREA)


def build() -> list:
    C.ensure_dirs()
    out = []
    for prefix, (d, n) in SRC.items():
        _one(prefix, d, n)
        out += [f"{prefix}_base.png", f"{prefix}_normal.jpg", f"{prefix}_orm.jpg"]
    return out


if __name__ == "__main__":
    build()
