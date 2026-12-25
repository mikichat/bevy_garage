# 확인용 렌더: hero_wip.glb를 정사영으로 그려 tex/ 텍스처가 입혀진 모습을 본다.
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

import tex_common as C


GLB = C.HERO / "hero_wip.glb"
OUT = C.HERO / "work"
TEX_OF = {
    "skin": "skin_base.jpg",
    "eyes": "eyes_base.png",
    "eyelashes": "eyelashes_base.png",
    "teeth": "teeth_base.jpg",
    "hair": "hair_base.png",
    "outfit": "outfit_base.jpg",
    "shoes": "shoes_base.jpg",
}
ALPHA = {"eyes", "eyelashes", "hair"}
LIGHT = np.array([0.35, 0.45, 0.82], dtype=np.float32)
LIGHT /= np.linalg.norm(LIGHT)


def _load_parts():
    s = trimesh.load(str(GLB))
    parts = []
    for node in s.graph.nodes_geometry:
        T, gname = s.graph[node]
        g = s.geometry[gname].copy()
        g.apply_transform(T)
        name = g.visual.material.name
        uv = np.asarray(g.visual.uv, dtype=np.float32)
        tex = np.asarray(Image.open(C.TEX / TEX_OF[name]).convert("RGBA"), dtype=np.float32) / 255.0
        parts.append((name, np.asarray(g.vertices, np.float32), np.asarray(g.faces, np.int64), uv, tex))
    return parts


def render(tag: str, center, px_per_m: float, W: int, H: int) -> Path:
    """카메라는 +Z 쪽(정면)에서 -Z를 본다. y가 위. 밝기는 면 법선 기준 간단한 램버트."""
    parts = _load_parts()
    cx, cy = center
    img = np.zeros((H, W, 3), np.float32) + np.array([0.10, 0.10, 0.11], np.float32)
    zbuf = np.full((H, W), -np.inf, np.float32)
    for name, V, F, uv, tex in parts:
        th, tw = tex.shape[:2]
        sx = (V[:, 0] - cx) * px_per_m + W / 2
        sy = (cy - V[:, 1]) * px_per_m + H / 2
        sz = V[:, 2]
        for f in F:
            x = sx[f]
            y = sy[f]
            z = sz[f]
            x0, x1 = max(int(np.floor(x.min())), 0), min(int(np.ceil(x.max())) + 1, W)
            y0, y1 = max(int(np.floor(y.min())), 0), min(int(np.ceil(y.max())) + 1, H)
            if x0 >= x1 or y0 >= y1:
                continue
            den = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
            if abs(den) < 1e-9:
                continue
            gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            gx += 0.5
            gy += 0.5
            w0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / den
            w1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / den
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not inside.any():
                continue
            zz = w0 * z[0] + w1 * z[1] + w2 * z[2]
            upd = inside & (zz > zbuf[y0:y1, x0:x1])
            if not upd.any():
                continue
            u = w0 * uv[f[0], 0] + w1 * uv[f[1], 0] + w2 * uv[f[2], 0]
            v = w0 * uv[f[0], 1] + w1 * uv[f[1], 1] + w2 * uv[f[2], 1]
            ti = np.clip((u * tw).astype(np.int64), 0, tw - 1)
            tj = np.clip((v * th).astype(np.int64), 0, th - 1)
            tc = tex[tj, ti]
            keep = upd
            if name in ALPHA:
                keep = keep & (tc[..., 3] >= 0.5)
            if not keep.any():
                continue
            # 면 법선 (월드 좌표)
            P = V[f]
            n = np.cross(P[1] - P[0], P[2] - P[0])
            n = n / (np.linalg.norm(n) + 1e-9)
            shade = 0.38 + 0.62 * max(0.0, float(n @ LIGHT))
            rgb = tc[..., :3] * shade
            region = img[y0:y1, x0:x1]
            region[keep] = rgb[keep]
            zbuf[y0:y1, x0:x1][keep] = zz[keep]
    out = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    path = OUT / f"render_{tag}.png"
    Image.fromarray(out).save(path)
    return path


def build() -> list:
    C.ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    views = {
        "front": ((0.0, 0.89), 520.0, 380, 960),
        "head": ((0.0, 1.62), 1500.0, 640, 640),
        "feet": ((0.0, 0.14), 1200.0, 640, 420),
    }
    paths = []
    for tag, (c, s, w, h) in views.items():
        paths.append(str(render(tag, c, s, w, h)))
    return paths


if __name__ == "__main__":
    print(build())
