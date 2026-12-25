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
BLEED_PX = 16
# 원본 diffuse에서 실제로 보이는 금속 점 (2048 좌표, 반지름). 없는 자리는 찍지 않는다.
SHIRT_PEARLS = [(1211, 241), (1216, 289), (1224, 332), (1230, 380), (1239, 426), (1246, 475)]
PANTS_METAL = [(107, 1213, 4.5), (468, 1231, 2.5), (1048, 1244, 4.0)]
# 원본 상표 가죽 조각 위의 글씨 영역 (2048 좌표). 가죽 색만 남긴다.
BRAND_BOX = (780, 1180, 832, 1206)


def _read_obj(obj_path):
    V, VT, F = [], [], []
    with open(obj_path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                a = line.split()
                V.append((float(a[1]), float(a[2]), float(a[3])))
            elif line.startswith("vt "):
                a = line.split()
                VT.append((float(a[1]), float(a[2])))
            elif line.startswith("f "):
                ids = []
                for tok in line.split()[1:]:
                    p = tok.split("/")
                    ids.append((int(p[0]) - 1, int(p[1]) - 1 if len(p) > 1 and p[1] else -1))
                if len(ids) >= 3 and all(t >= 0 for _, t in ids):
                    F.append(ids)
    return np.asarray(V, dtype=np.float32), np.asarray(VT, dtype=np.float32), F


def _uv_label_map(H, W, diffuse, mesh):
    """UV 섬을 찾아 1=재킷, 2=셔츠, 3=바지 라벨로 래스터화한다."""
    V, vts, F = mesh
    n = len(vts)
    par = list(range(n))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for f in F:
        r0 = find(f[0][1])
        for _, t in f[1:]:
            ri = find(t)
            if ri != r0:
                par[ri] = r0

    groups = defaultdict(list)
    for f in F:
        groups[find(f[0][1])].append(f)

    label = np.zeros((H, W), dtype=np.uint8)
    counts = {1: 0, 2: 0, 3: 0}
    for fs in groups.values():
        # 섬의 평균 색으로 천 종류를 정한다
        cols = []
        for f in fs:
            uv = vts[[t for _, t in f]].mean(axis=0)
            xi = int(np.clip(uv[0] * W, 0, W - 1))
            yi = int(np.clip((1.0 - uv[1]) * H, 0, H - 1))
            cols.append(diffuse[yi, xi])
        col = np.mean(cols, axis=0) * 255.0
        if col[2] - col[0] > 10.0:
            cls = 3  # 청바지
        elif col[0] - col[2] > 5.0:
            cls = 2  # 줄무늬 셔츠
        else:
            cls = 1  # 재킷
        polys = []
        for f in fs:
            uv = vts[[t for _, t in f]]
            pts = np.stack([uv[:, 0] * W, (1.0 - uv[:, 1]) * H], axis=1)
            polys.append(np.round(pts).astype(np.int32))
        cv2.fillPoly(label, polys, int(cls))
        counts[cls] += len(fs)

    print("outfit: uv islands -> jacket/shirt/pants face counts", counts, "pixel frac", [(label == k).mean().round(4) for k in (1, 2, 3)])
    return label


FRONT_BOX = (1240, 1380, 2000, 2030)  # 앞판 두 장이 놓인 UV 상자 (2048 좌표)


def _front_edge_segments(mesh, label, H, W):
    """재킷 앞판 안쪽 가장자리(|x| 작고 z>0.5, 앞판 섬 안)의 UV 선분 목록을 만든다."""
    V, vts, F = mesh
    fx0, fy0, fx1, fy1 = FRONT_BOX
    sides = {-1: [], 1: []}
    for f in F:
        for v, t in f:
            x, y, z = V[v]
            if abs(x) < 0.35 and z > 0.5:
                u = float(vts[t][0] * W)
                w = float((1.0 - vts[t][1]) * H)
                if not (fx0 <= u <= fx1 and fy0 <= w <= fy1):
                    continue
                if label[int(np.clip(round(w), 0, H - 1)), int(np.clip(round(u), 0, W - 1))] == 1:
                    sides[1 if x >= 0 else -1].append((y, u, w))
    segs = []
    for s in (-1, 1):
        pts = sorted(sides[s])
        for a, b in zip(pts[:-1], pts[1:]):
            # 같은 줄에서 이어진 점만 잇는다 (UV에서 멀리 떨어진 점은 건너뜀)
            if np.hypot(b[1] - a[1], b[2] - a[2]) < 40.0:
                segs.append(((a[1], a[2]), (b[1], b[2])))
    return segs


def _disk(H, W, cx, cy, r):
    yy, xx = np.mgrid[0:H, 0:W]
    return (((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r).astype(np.float32)


def build() -> list:
    C.ensure_dirs()
    diff = C.to_f32(C.load_rgb(F_DIFF))
    H, W = diff.shape[:2]
    lum = C.luma(diff)
    mesh = _read_obj(F_OBJ)
    lab = _uv_label_map(H, W, diff, mesh)
    jm = lab == 1
    sm = lab == 2
    pm = lab == 3
    um = lab > 0

    # --- original 4K normal, area-averaged to 2K and renormalised ---
    n4 = C.decode_normal(C.load_rgb(F_NORM))
    n4 = cv2.resize(n4, (W, H), interpolation=cv2.INTER_AREA)
    n4 = n4 / (np.linalg.norm(n4, axis=-1, keepdims=True) + 1e-9)
    base_n = C.encode_normal(n4)
    ao = C.blur(C.luma(C.load_rgb(F_AO)), 0.8)

    out = np.zeros_like(diff)
    rough = np.ones((H, W), dtype=np.float32) * 0.8
    metal = np.zeros((H, W), dtype=np.float32)

    # ================= jacket: near-neutral black leather (sRGB ~ 28,28,30) =================
    lum_j = lum[jm]
    med_j = float(np.median(lum_j))
    shade = np.clip(lum / (med_j + 1e-6), 0.25, 2.5)

    e = C.sobel_energy(C.blur(lum, 1.2))
    e_n = e / (np.percentile(e[jm], 98.5) + 1e-9)
    seam = C.smoothstep(0.25, 0.95, e_n)
    crease = C.smoothstep(0.004, 0.060, C.blur(lum, 10.0) - lum)
    # 솔기의 밝은 이중선은 약하게만 반영한다 (가죽이라 데님처럼 밝지 않음)
    wear = np.clip(C.blur(0.45 * seam + 0.55 * crease, 1.4), 0.0, 1.0)

    wd = C.worley(1024, 1024, SEED + 1, 9000)
    wd = cv2.resize(wd, (W, H), interpolation=cv2.INTER_CUBIC)
    dmax = np.percentile(wd, 96.0)
    cells = np.clip(1.0 - wd / (dmax + 1e-6), 0.0, 1.0) ** 1.6
    cells = C.blur(cells, 0.6)
    fine = C.spectral_noise(H, W, SEED + 2, 0.30, 0.10)

    leather = np.array([28, 28, 30], dtype=np.float32)[None, None, :] / 255.0
    s_j = np.clip(0.80 + 0.30 * (shade - 1.0), 0.6, 1.35)
    grain_shade = (0.90 + 0.20 * cells + 0.04 * fine)[..., None]
    jacket_col = leather * s_j[..., None] * grain_shade
    # 닳은 곳: 어두운 회색으로 살짝 밝아진다 (황갈색 금지)
    w3 = (wear ** 1.25)[..., None]
    jacket_col = jacket_col + w3 * np.array([0.085, 0.085, 0.088], dtype=np.float32)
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

    # ================= pants: dark indigo denim with visible twill =================
    lp = lum[pm]
    q55, q99 = np.percentile(lp, [55.0, 99.0])
    fade = C.smoothstep(q55, q99, lum)
    shade_p = np.clip(lum / (float(np.median(lp)) + 1e-6), 0.45, 2.0)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    wob = C.spectral_noise(H, W, SEED + 4, 0.012, 0.02)
    tw = 0.5 + 0.5 * np.sin((xx + yy) * (2.0 * np.pi / 5.0) + 0.55 * wob)
    fine_p = C.spectral_noise(H, W, SEED + 5, 0.28, 0.10)

    indigo = np.array([35, 48, 78], dtype=np.float32)[None, None, :] / 255.0
    faded = np.array([96, 116, 150], dtype=np.float32)[None, None, :] / 255.0
    fade3 = (0.85 * fade)[..., None]
    pants_col = indigo + (faded - indigo) * fade3
    pants_col = pants_col * (0.84 + 0.22 * shade_p)[..., None]
    pants_col = pants_col * (0.91 + 0.16 * tw)[..., None]
    pants_col = pants_col * (1.0 + 0.04 * fine_p)[..., None]
    pants_col = np.clip(pants_col, 0.0, 1.0)

    # 원래 황금색 박음질 실: 따뜻한 색 차이로 찾는다
    thread = C.smoothstep(0.055, 0.16, diff[..., 0] - diff[..., 2]) * pm.astype(np.float32)
    thread = C.blur(thread, 0.7)
    thread_col = np.array([0.520, 0.435, 0.270], dtype=np.float32)[None, None, :]
    pants_col = pants_col * (1.0 - thread[..., None]) + thread_col * thread[..., None]
    rp = np.clip(0.80 - 0.10 * fade + 0.020 * fine_p, 0.55, 0.92)
    rp = rp * (1.0 - thread) + 0.56 * thread

    out[pm] = pants_col[pm]
    rough[pm] = rp[pm]

    # 상표 가죽 조각의 글씨만 지운다 (가죽 색은 그대로)
    bx0, by0, bx1, by1 = BRAND_BOX
    patch = out[by0:by1, bx0:bx1].astype(np.float32)
    med = cv2.medianBlur(np.round(patch * 255.0).astype(np.uint8), 7).astype(np.float32) / 255.0
    out[by0:by1, bx0:bx1] = med

    # ================= metal: zipper on the jacket front, buttons and rivets where the source shows them =================
    zmask = np.zeros((H, W), dtype=np.float32)
    for (ax, ay), (bx, by) in _front_edge_segments(mesh, lab, H, W):
        cv2.line(zmask, (int(round(ax)), int(round(ay))), (int(round(bx)), int(round(by))), 1.0, thickness=5)
    zmask = zmask * jm.astype(np.float32)
    zcol = np.array([0.55, 0.55, 0.56], dtype=np.float32)[None, None, :]
    out = out * (1.0 - zmask[..., None]) + zcol * zmask[..., None]
    metal = np.maximum(metal, zmask)
    rough = rough * (1.0 - zmask) + 0.30 * zmask

    for cx, cy in SHIRT_PEARLS:
        dm = _disk(H, W, cx, cy, 4.5) * sm.astype(np.float32)
        pc = np.array([0.72, 0.72, 0.70], dtype=np.float32)[None, None, :]
        out = out * (1.0 - dm[..., None]) + pc * dm[..., None]
        metal = np.maximum(metal, dm)
        rough = rough * (1.0 - dm) + 0.26 * dm
    for cx, cy, r in PANTS_METAL:
        dm = _disk(H, W, cx, cy, r) * pm.astype(np.float32)
        mc = np.array([0.60, 0.52, 0.40], dtype=np.float32)[None, None, :]
        out = out * (1.0 - dm[..., None]) + mc * dm[..., None]
        metal = np.maximum(metal, dm)
        rough = rough * (1.0 - dm) + 0.28 * dm

    out = np.clip(out, 0.0, 1.0)

    # ================= detail normals =================
    detail = np.zeros((H, W, 3), dtype=np.float32)
    detail[..., 2] = 1.0

    hgt = 0.95 * cells + 0.15 * fine
    nl = C.height_to_normal(hgt, 1.55)
    detail[jm] = nl[jm]
    wh = (0.5 + 0.5 * np.sin(xx * 2.0 * np.pi / 4.0)) * (0.5 + 0.5 * np.sin(yy * 2.0 * np.pi / 4.0))
    nh = C.height_to_normal(wh + 0.15 * fine, 0.7)
    detail[sm] = nh[sm]
    npn = C.height_to_normal(tw + 0.22 * fine_p, 0.52)
    detail[pm] = npn[pm]

    nout = C.add_normal_xy(base_n, detail, 1.0)

    # ================= bleed: 섬 바깥 16 px 까지 가까운 섬 값으로 채움 =================
    flat_n = np.array([128, 128, 255], dtype=np.float32)
    out = C.bleed(out, um, BLEED_PX, np.zeros(3, dtype=np.float32))
    nout = C.bleed(nout.astype(np.float32), um, BLEED_PX, flat_n)
    ao = C.bleed(np.clip(ao, 0.0, 1.0), um, BLEED_PX, 1.0)
    rough = C.bleed(rough, um, BLEED_PX, 0.8)
    metal = C.bleed(metal, um, BLEED_PX, 0.0)

    # ================= save =================
    orm = np.zeros((H, W, 3), dtype=np.float32)
    orm[..., 0] = np.clip(ao, 0.0, 1.0)
    orm[..., 1] = np.clip(rough, 0.0, 1.0)
    orm[..., 2] = np.clip(metal, 0.0, 1.0)
    orm8 = np.round(orm * 255.0).astype(np.uint8)
    base8 = np.round(out * 255.0).astype(np.uint8)
    nout8 = np.clip(np.round(nout), 0, 255).astype(np.uint8)

    C.save_jpg(C.TEX / "outfit_base.jpg", base8, quality=90, subsampling=2)
    C.save_jpg(C.TEX / "outfit_normal.jpg", nout8, quality=92, subsampling=0)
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
    crop_specs = [("재킷 100%", 120, 560), ("청바지 100%", 120, 1200), ("셔츠 100%", 1200, 90), ("바지 허리 상표·단추 100%", 700, 1150)]
    rows = [("전체: 원본 diffuse 대 결과 base", [("원본 diffuse", small_o, 720), ("결과 base", small_r, 720)])]
    for cap, cx, cy in crop_specs:
        co = orig8[cy:cy + 400, cx:cx + 400]
        cr = base8[cy:cy + 400, cx:cx + 400]
        rows.append((cap + " (400x400, 1:1)", [("원본", co, 400), ("결과", cr, 400)]))
    rows.append(("보조 채널", [
        ("결과 normal", cv2.resize(nout8, (480, 480), interpolation=cv2.INTER_AREA), 480),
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
