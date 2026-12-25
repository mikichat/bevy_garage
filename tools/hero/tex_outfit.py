# 아웃핏: male_casualsuit05를 검정 가죽 재킷·회색 셔츠·짙은 남색 청바지로 다시 칠한다.
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np

import tex_common as C


NAME = "outfit"
SUIT = C.ASSETS / "clothes" / "male_casualsuit05"
F_DIFF = SUIT / "male_casualsuit05_diffuse.png"
F_NORM = SUIT / "male_casualsuit05_normal.png"
F_AO = SUIT / "male_casualsuit05_ao.png"
F_OBJ = SUIT / "male_casualsuit05.obj"

SEED = 20261225


def _read_obj(obj_path):
    vts, faces = [], []
    with open(obj_path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("vt "):
                a = line.split()
                vts.append((float(a[1]), float(a[2])))
            elif line.startswith("f "):
                ids = []
                for tok in line.split()[1:]:
                    p = tok.split("/")
                    ids.append(int(p[1]) - 1 if len(p) > 1 and p[1] else -1)
                if all(i >= 0 for i in ids) and len(ids) >= 3:
                    faces.append(ids)
    return np.asarray(vts, dtype=np.float32), faces


def _uv_label_map(H, W, diffuse):
    """UV 섬을 찾아 1=재킷, 2=셔츠, 3=바지 라벨로 래스터화한다."""
    vts, faces = _read_obj(F_OBJ)
    n = len(vts)
    par = list(range(n))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for f in faces:
        r0 = find(f[0])
        for i in f[1:]:
            ri = find(i)
            if ri != r0:
                par[ri] = r0

    groups = defaultdict(list)
    for f in faces:
        groups[find(f[0])].append(f)

    label = np.zeros((H, W), dtype=np.uint8)
    counts = {1: 0, 2: 0, 3: 0}
    for fs in groups.values():
        # centroid color tells which fabric this island is
        cols = []
        for f in fs:
            uv = vts[f].mean(axis=0)
            xi = int(np.clip(uv[0] * W, 0, W - 1))
            yi = int(np.clip((1.0 - uv[1]) * H, 0, H - 1))
            cols.append(diffuse[yi, xi])
        col = np.mean(cols, axis=0) * 255.0
        if col[2] - col[0] > 10.0:
            cls = 3  # denim blue
        elif col[0] - col[2] > 5.0:
            cls = 2  # red striped shirt
        else:
            cls = 1  # grey jacket
        polys = []
        for f in fs:
            uv = vts[f]
            pts = np.stack([uv[:, 0] * W, (1.0 - uv[:, 1]) * H], axis=1)
            polys.append(np.round(pts).astype(np.int32))
        cv2.fillPoly(label, polys, int(cls))
        counts[cls] += len(fs)

    print("outfit: uv islands -> jacket/shirt/pants face counts", counts, "pixel frac", [(label == k).mean().round(4) for k in (1, 2, 3)])
    return label


def _disk(H, W, cx, cy, r):
    yy, xx = np.mgrid[0:H, 0:W]
    return (((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r).astype(np.float32)


def build() -> list:
    C.ensure_dirs()
    diff = C.to_f32(C.load_rgb(F_DIFF))
    H, W = diff.shape[:2]
    lum = C.luma(diff)
    lab = _uv_label_map(H, W, diff)
    jm = lab == 1
    sm = lab == 2
    pm = lab == 3

    # --- original 4K normal, area-averaged to 2K and renormalised ---
    n4 = C.decode_normal(C.load_rgb(F_NORM))
    n4 = cv2.resize(n4, (W, H), interpolation=cv2.INTER_AREA)
    n4 = n4 / (np.linalg.norm(n4, axis=-1, keepdims=True) + 1e-9)
    base_n = C.encode_normal(n4)
    ao = C.blur(C.luma(C.load_rgb(F_AO)), 0.8)

    out = np.zeros_like(diff)
    rough = np.ones((H, W), dtype=np.float32) * 0.8
    metal = np.zeros((H, W), dtype=np.float32)

    # ================= jacket: near-black leather =================
    lum_j = lum[jm]
    med_j = float(np.median(lum_j))
    shade = np.clip(lum / (med_j + 1e-6), 0.25, 2.5)

    e = C.sobel_energy(C.blur(lum, 1.2))
    e_n = e / (np.percentile(e[jm], 98.5) + 1e-9)
    seam = C.smoothstep(0.25, 0.95, e_n)
    crease = C.smoothstep(0.004, 0.060, C.blur(lum, 10.0) - lum)
    wear = np.clip(C.blur(0.85 * seam + 0.55 * crease, 1.4), 0.0, 1.0)

    # pebbled leather grain from a Worley field (built at 1024 then upscaled)
    wd = C.worley(1024, 1024, SEED + 1, 9000)
    wd = cv2.resize(wd, (W, H), interpolation=cv2.INTER_CUBIC)
    dmax = np.percentile(wd, 96.0)
    cells = np.clip(1.0 - wd / (dmax + 1e-6), 0.0, 1.0) ** 1.6
    cells = C.blur(cells, 0.6)
    fine = C.spectral_noise(H, W, SEED + 2, 0.30, 0.10)

    leather = np.array([0.050, 0.045, 0.039], dtype=np.float32)[None, None, :]
    grain_shade = (0.86 + 0.28 * cells + 0.05 * fine)[..., None]
    jacket_col = leather * (0.68 + 0.46 * shade)[..., None] * grain_shade
    # worn folds and seam edges: slightly lighter warm grey and glossier
    w3 = (wear ** 1.25)[..., None]
    jacket_col = jacket_col + w3 * np.array([0.155, 0.135, 0.105], dtype=np.float32)
    jacket_col = np.clip(jacket_col, 0.0, 1.0)
    rj = np.clip(0.545 - 0.19 * wear + 0.022 * fine, 0.35, 0.60)

    out[jm] = jacket_col[jm]
    rough[jm] = rj[jm]

    # ================= shirt: plain grey cotton =================
    ls = C.blur(lum, 26.0)
    med_s = float(np.mean(ls[sm]))
    shade_s = np.clip(ls / (med_s + 1e-6), 0.45, 1.7)
    cn = C.spectral_noise(H, W, SEED + 3, 0.22, 0.09)
    shirt_base = np.array([0.385, 0.385, 0.380], dtype=np.float32)[None, None, :]
    shirt_col = shirt_base * (0.72 + 0.33 * shade_s)[..., None] * (1.0 + 0.025 * cn)[..., None]
    shirt_col = np.clip(shirt_col, 0.0, 1.0)
    rs = np.clip(0.82 + 0.025 * cn, 0.72, 0.9)
    out[sm] = shirt_col[sm]
    rough[sm] = rs[sm]

    # ================= pants: dark indigo denim =================
    lp = lum[pm]
    q55, q99 = np.percentile(lp, [55.0, 99.0])
    fade = C.smoothstep(q55, q99, lum)
    shade_p = np.clip(lum / (float(np.median(lp)) + 1e-6), 0.45, 2.0)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    wob = C.spectral_noise(H, W, SEED + 4, 0.012, 0.02)
    tw = 0.5 + 0.5 * np.sin((xx + yy) * (2.0 * np.pi / 5.0) + 0.55 * wob)
    fine_p = C.spectral_noise(H, W, SEED + 5, 0.28, 0.10)

    indigo = np.array([0.021, 0.034, 0.080], dtype=np.float32)[None, None, :]
    faded = np.array([0.150, 0.200, 0.290], dtype=np.float32)[None, None, :]
    fade3 = (0.94 * fade)[..., None]
    pants_col = indigo + (faded - indigo) * fade3
    pants_col = pants_col * (0.78 + 0.30 * shade_p)[..., None]
    pants_col = pants_col * (0.90 + 0.20 * tw)[..., None]
    pants_col = pants_col * (1.0 + 0.045 * fine_p)[..., None]
    pants_col = np.clip(pants_col, 0.0, 1.0)

    # original golden topstitch thread: detect by warm colour difference
    thread = C.smoothstep(0.055, 0.16, diff[..., 0] - diff[..., 2]) * pm.astype(np.float32)
    thread = C.blur(thread, 0.7)
    thread_col = np.array([0.520, 0.435, 0.270], dtype=np.float32)[None, None, :]
    pants_col = pants_col * (1.0 - thread[..., None]) + thread_col * thread[..., None]
    rp = np.clip(0.80 - 0.10 * fade + 0.020 * fine_p, 0.55, 0.92)
    rp = rp * (1.0 - thread) + 0.56 * thread

    out[pm] = pants_col[pm]
    rough[pm] = rp[pm]

    # ================= metal: fly zipper + waistband button =================
    # fly zipper runs down the centre of the front leg panel (see pants_front crop)
    zy0, zy1 = 1390, 1768
    ys = np.arange(zy0, zy1, dtype=np.float32)
    xc = 314.5 + (ys - zy0) * (6.0 / (zy1 - zy0))
    xgrid = np.arange(W, dtype=np.float32)[None, :]
    d = np.abs(xgrid - xc[:, None])
    zband = np.zeros((H, W), dtype=bool)
    zband[zy0:zy1] = d < 3.0
    teeth = 0.55 + 0.35 * (np.sin(ys * 2.0 * np.pi / 3.2) > 0.0).astype(np.float32)
    # zipper tape itself is dark, teeth catch light
    zcol = np.where(d < 2.0, teeth[:, None], 0.06).astype(np.float32)[..., None] * np.ones((1, 1, 3), dtype=np.float32)
    out[zy0:zy1] = np.where(zband[zy0:zy1][..., None], zcol, out[zy0:zy1])
    metal = np.where(zband, 1.0, metal)
    rough = np.where(zband, 0.32, rough)

    # metal waistband button near left top of front panel
    btn = _disk(H, W, 107, 1208, 8.5)
    btn = np.clip(btn, 0, 1)
    bc = (0.55 + 0.25 * btn[..., None]) * np.ones((1, 1, 3), dtype=np.float32)
    out = out * (1.0 - btn[..., None]) + bc * btn[..., None]
    metal = np.maximum(metal, btn)
    rough = rough * (1.0 - btn) + 0.28 * btn

    # small rivet dots at pocket corners (same warm-orange detector but tiny discs)
    for cx, cy in ((466, 1232), (611, 1233), (333, 1373), (500, 1370)):
        rv = _disk(H, W, cx, cy, 3.5)
        out = out * (1.0 - rv[..., None]) + 0.45 * rv[..., None]
        metal = np.maximum(metal, rv)
        rough = rough * (1.0 - rv) + 0.30 * rv

    out = np.clip(out, 0.0, 1.0)

    # ================= detail normals =================
    detail = np.zeros((H, W, 3), dtype=np.float32)
    detail[..., 2] = 1.0

    # leather grain: cells + fine pores
    hgt = 0.95 * cells + 0.15 * fine
    nl = C.height_to_normal(hgt, 1.55)
    detail[jm] = nl[jm]
    # cotton weave normal
    wh = (0.5 + 0.5 * np.sin(xx * 2.0 * np.pi / 4.0)) * (0.5 + 0.5 * np.sin(yy * 2.0 * np.pi / 4.0))
    nh = C.height_to_normal(wh + 0.15 * fine, 0.7)
    detail[sm] = nh[sm]
    # denim twill normal
    npn = C.height_to_normal(tw + 0.22 * fine_p, 0.52)
    detail[pm] = npn[pm]

    nout = C.add_normal_xy(base_n, detail, 1.0)

    # ================= save =================
    orm = np.zeros((H, W, 3), dtype=np.float32)
    orm[..., 0] = np.clip(ao, 0.0, 1.0)
    orm[..., 1] = np.clip(rough, 0.0, 1.0)
    orm[..., 2] = np.clip(metal, 0.0, 1.0)
    orm8 = np.round(orm * 255.0).astype(np.uint8)
    base8 = np.round(out * 255.0).astype(np.uint8)

    C.save_jpg(C.TEX / "outfit_base.jpg", base8, quality=90, subsampling=2)
    C.save_jpg(C.TEX / "outfit_normal.jpg", nout, quality=92, subsampling=0)
    C.save_jpg(C.TEX / "outfit_orm.jpg", orm8, quality=88, subsampling=2)

    # masks: combined picture plus a write_preview page
    mcol = np.zeros((H, W, 3), dtype=np.uint8)
    mcol[jm] = (220, 50, 50)
    mcol[sm] = (50, 190, 70)
    mcol[pm] = (60, 90, 220)
    C.save_png(C.PREVIEW / "tex_outfit_masks_colour.png", cv2.resize(mcol, (1024, 1024), interpolation=cv2.INTER_NEAREST))
    C.write_preview(
        C.PREVIEW / "tex_outfit_masks.png",
        "outfit 재질 마스크 (흰색=해당)",
        [("재킷", [("jacket", (jm.astype(np.uint8) * 255), None)]),
         ("셔츠", [("shirt", (sm.astype(np.uint8) * 255), None)]),
         ("바지", [("pants", (pm.astype(np.uint8) * 255), None)])],
        page_w=1024,
    )

    # ================= comparison preview =================
    orig8 = np.round(diff * 255.0).astype(np.uint8)
    small_o = cv2.resize(orig8, (720, 720), interpolation=cv2.INTER_AREA)
    small_r = cv2.resize(base8, (720, 720), interpolation=cv2.INTER_AREA)
    crop_specs = [("재킷 100%", 120, 560), ("청바지 100%", 120, 1200), ("셔츠 100%", 1200, 90)]
    rows = [("전체: 원본 diffuse 대 결과 base", [("원본 diffuse", small_o, 720), ("결과 base", small_r, 720)])]
    for cap, cx, cy in crop_specs:
        co = orig8[cy:cy + 400, cx:cx + 400]
        cr = base8[cy:cy + 400, cx:cx + 400]
        rows.append((cap + " (400x400, 1:1)", [("원본", co, 400), ("결과", cr, 400)]))
    rows.append(("보조 채널", [
        ("결과 normal", cv2.resize(nout, (480, 480), interpolation=cv2.INTER_AREA), 480),
        ("ORM R=AO", cv2.resize(orm8[..., 0], (300, 300), interpolation=cv2.INTER_AREA), 300),
        ("G=거칠기", cv2.resize(orm8[..., 1], (300, 300), interpolation=cv2.INTER_AREA), 300),
        ("B=금속성", cv2.resize(orm8[..., 2], (300, 300), interpolation=cv2.INTER_AREA), 300),
    ]))
    C.write_preview(C.PREVIEW / "tex_outfit.png", "outfit: 아웃핏 텍스처 비교", rows)

    print("outfit: rough", float(orm8[..., 1].min()), float(orm8[..., 1].max()), "metal", float(orm8[..., 2].min()), float(orm8[..., 2].max()))
    print("outfit: jacket rough", float(rj[jm].min()), float(rj[jm].max()), "wear p50/p95", float(np.percentile(wear[jm], 50)), float(np.percentile(wear[jm], 95)))
    return ["outfit_base.jpg", "outfit_normal.jpg", "outfit_orm.jpg"]


if __name__ == "__main__":
    build()
