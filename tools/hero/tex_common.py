# 공통: H2 텍스처 생성용 경로, 노이즈·노멀·ORM·비교 그림 유틸.
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


REPO = Path(__file__).resolve().parents[2]
HERO = Path(r"C:/Users/cmy/bevy_garage/target/hero")
PACKS = HERO / "packs"
ASSETS = PACKS / "makehuman_system_assets"
TEX = HERO / "tex"
PREVIEW = HERO / "preview"


def ensure_dirs() -> None:
    TEX.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)


def load_rgb(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def load_rgba(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"), dtype=np.uint8)


def to_f32(a: np.ndarray) -> np.ndarray:
    return a.astype(np.float32) / 255.0


def resize(arr: np.ndarray, w: int, h: int, interp: int = cv2.INTER_AREA) -> np.ndarray:
    return cv2.resize(arr, (w, h), interpolation=interp)


def luma(rgb: np.ndarray, channel_last: bool = True) -> np.ndarray:
    """0..1 RGB -> 0..1 luminance."""
    f = rgb.astype(np.float32) / 255.0 if rgb.dtype == np.uint8 else rgb
    return 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]


def blur(a: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(a.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)


def sobel_energy(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def spectral_noise(
    h: int,
    w: int,
    seed: int,
    f0: float,
    width: float,
    angle_deg: float = 0.0,
    anisotropy: float = 1.0,
) -> np.ndarray:
    """Deterministic band-limited Gaussian field, zero mean unit std.

    angle_deg is the direction (in image space, +x right +y down) along which
    streaks run; anisotropy > 1 elongates them along that direction.
    """
    rng = np.random.default_rng(seed)
    n = rng.standard_normal((h, w), dtype=np.float32)
    F = np.fft.rfft2(n)
    fy = np.fft.fftfreq(h, d=1.0)[:, None].astype(np.float32)
    fx = np.fft.rfftfreq(w, d=1.0)[None, :].astype(np.float32)
    a = np.deg2rad(angle_deg)
    fa = fx * np.cos(a) + fy * np.sin(a)
    fb = -fx * np.sin(a) + fy * np.cos(a)
    f = np.sqrt((fa * anisotropy) ** 2 + fb ** 2)
    band = np.exp(-0.5 * ((f - f0) / width) ** 2).astype(np.float32)
    band[0, 0] = 0.0
    out = np.fft.irfft2(F * band, s=(h, w)).astype(np.float32)
    out -= out.mean()
    out /= out.std() + 1e-9
    return out


def worley(h: int, w: int, seed: int, points: int) -> np.ndarray:
    """Distance to nearest of `points` random seeds, normalised to 0..1 approx."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    pts = np.column_stack([rng.random(points) * h, rng.random(points) * w]).astype(np.float32)
    tree = cKDTree(pts)
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    d, _ = tree.query(np.column_stack([gy.ravel(), gx.ravel()]), workers=-1)
    d = d.reshape(h, w).astype(np.float32)
    return d


def decode_normal(rgb: np.ndarray) -> np.ndarray:
    n = rgb.astype(np.float32) / 255.0 * 2.0 - 1.0
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    return n


def encode_normal(n: np.ndarray) -> np.ndarray:
    return np.clip(n * 127.5 + 127.5 + 0.5, 0.0, 255.0).astype(np.uint8)


def height_to_normal(height: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Height (arbitrary units) -> unit tangent-space normal, OpenGL +Y (green up).

    Image rows grow down, so d/dv = -d/dy; with n = (-dh/du, -dh/dv, 1) this
    makes n_y = +d(h)/d(y_image).
    """
    h = height.astype(np.float32)
    gy, gx = np.gradient(h)
    n = np.stack([-gx * strength, gy * strength, np.ones_like(h)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    return n


def flat_normal(h: int, w: int) -> np.ndarray:
    n = np.zeros((h, w, 3), dtype=np.float32)
    n[..., 0] = 0.0
    n[..., 1] = 0.0
    n[..., 2] = 1.0
    return n


def add_normal_xy(base_rgb: np.ndarray, detail: np.ndarray, strength: float = 1.0, mask: np.ndarray | None = None) -> np.ndarray:
    """Add the XY tilt of `detail` (unit vector field) onto `base_rgb` (uint8)."""
    b = decode_normal(base_rgb)
    n = b.copy()
    n[..., 0] += detail[..., 0] * strength
    n[..., 1] += detail[..., 1] * strength
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    out = encode_normal(n)
    if mask is not None:
        out = np.where(mask[..., None].astype(bool), out, base_rgb)
    return out


def save_jpg(path: str | Path, arr: np.ndarray, quality: int = 90, subsampling: int = 2) -> None:
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path, "JPEG", quality=quality, subsampling=subsampling, optimize=True, progressive=True)


def save_png(path: str | Path, arr: np.ndarray) -> None:
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path, "PNG", compress_level=6)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


_FONT_CANDIDATES = [
    r"C:/Windows/Fonts/malgun.ttf",
    r"C:/Windows/Fonts/arial.ttf",
]


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _as_tile(arr: np.ndarray, width: int) -> Image.Image:
    a = np.clip(arr, 0, 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    if a.shape[2] == 4:
        # composite over neutral checker-ish dark background
        al = a[..., 3:4].astype(np.float32) / 255.0
        a = (a[..., :3].astype(np.float32) * al + 32.0 * (1 - al)).astype(np.uint8)
    im = Image.fromarray(a)
    if im.width != width:
        im = im.resize((width, max(1, round(im.height * width / im.width))), Image.LANCZOS)
    return im


def write_preview(path: str | Path, title: str, rows: list, page_w: int = 1520) -> None:
    """rows: list of (row_caption, [(tile_caption, rgb_array, width_or_None), ...]).

    width=None splits the row equally; an explicit width keeps 1:1 pixels (100% crop).
    """
    margin = 16
    f_title = _font(30)
    f_row = _font(22)
    f_cap = _font(18)
    blocks = []
    y = margin
    blocks.append((margin, y, title, f_title))
    y += 46
    for row_caption, items in rows:
        blocks.append((margin, y, row_caption, f_row))
        y += 32
        widths = []
        for cap, arr, w in items:
            widths.append(w if w is not None else (page_w - margin * (len(items) + 1)) // len(items))
        imgs = [_as_tile(arr, w) for (cap, arr, w), w in zip(items, widths)]
        row_h = max(im.height for im in imgs)
        x = margin
        for (cap, arr, _), im, ww in zip(items, imgs, widths):
            blocks.append((x, y, cap, f_cap))
            blocks.append((x, y + 26, im, None))
            x += ww + margin
        y += 26 + row_h + 22
    total_h = y + margin
    canvas = Image.new("RGB", (page_w, total_h), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    for bx, by, content, fnt in blocks:
        if fnt is None:
            canvas.paste(content, (bx, by))
        else:
            draw.text((bx, by), content, fill=(232, 232, 232), font=fnt)
    canvas.save(path, "PNG", compress_level=6)


def bleed(arr: np.ndarray, mask: np.ndarray, px: int, fallback) -> np.ndarray:
    """mask 안은 그대로 두고, 바깥 px 픽셀까지 가장 가까운 섬 값으로 채운다. 나머지는 fallback."""
    from scipy import ndimage

    d, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
    out = np.broadcast_to(np.asarray(fallback, dtype=arr.dtype), arr.shape).copy()
    out[mask] = arr[mask]
    near = (~mask) & (d <= px)
    out[near] = arr[iy[near], ix[near]]
    return out


def file_report(path: str | Path) -> dict:
    im = Image.open(path)
    return {
        "name": Path(path).name,
        "bytes": Path(path).stat().st_size,
        "size": list(im.size),
        "mode": im.mode,
        "sha256": sha256_file(path),
    }
