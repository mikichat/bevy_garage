"""GLB를 다시 읽어 소프트웨어 래스터라이저로 미리보기 대조 이미지를 만든다.

외부 렌더러(pyrender/OpenGL) 없이 numpy z-buffer 래스터라이즈 + 텍스처 샘플링.
스킨드 메시는 glTF 노드 회전(pose)으로 선형 블렌드 스키닝해 걷기 자세를 렌더한다.
"""
import argparse
import io
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from glb_reader import Glb, global_matrices

LIGHT1 = np.array([0.45, 0.78, 0.55]); LIGHT1 /= np.linalg.norm(LIGHT1)
LIGHT2 = np.array([-0.6, 0.25, -0.35]); LIGHT2 /= np.linalg.norm(LIGHT2)


def _tex_from_image(data, mime):
    im = Image.open(io.BytesIO(data)).convert("RGB")
    return np.asarray(im).astype(np.float32) / 255.0


def load_scene(glb: Glb, pose=None, hide_nodes=()):
    gltf = glb.gltf
    g, parents, roots = global_matrices_with_roots(gltf, pose)
    # hide_nodes: hide node and its descendants
    children_map = {i: n.get("children", []) for i, n in enumerate(gltf["nodes"])}
    hidden = set()

    def mark_hidden(i):
        hidden.add(i)
        for c in children_map.get(i, []):
            mark_hidden(c)
    name_to_idx = {n.get("name", ""): i for i, n in enumerate(gltf["nodes"])}
    for hn in hide_nodes:
        if hn in name_to_idx:
            mark_hidden(name_to_idx[hn])

    tex_cache = {}

    def get_texture(mat):
        if mat is None:
            return None, None
        pbr = mat.get("pbrMetallicRoughness", {})
        bct = pbr.get("baseColorTexture")
        if bct is None:
            return None, None
        ti = gltf["textures"][bct["index"]]
        ii = ti["source"]
        if ii not in tex_cache:
            data, mime = glb.image_bytes(ii)
            tex_cache[ii] = _tex_from_image(data, mime)
        sampler = gltf["samplers"][ti["sampler"]] if "sampler" in ti else {}
        wrap = (sampler.get("wrapS", 10497) == 10497, sampler.get("wrapT", 10497) == 10497)
        return tex_cache[ii], wrap

    items = []
    for ni, node in enumerate(gltf["nodes"]):
        if ni in hidden or "mesh" not in node:
            continue
        mesh = gltf["meshes"][node["mesh"]]
        world = g[ni]
        skin = gltf["skins"][node["skin"]] if "skin" in node else None
        if skin is not None:
            joints = skin["joints"]
            ibm_raw = glb.accessor(skin["inverseBindMatrices"]).astype(np.float64)
            ibm = np.transpose(ibm_raw.reshape(-1, 4, 4), (0, 2, 1))
            Jm = np.stack([g[j] @ ibm[k] for k, j in enumerate(joints)])
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            pos = glb.accessor(attrs["POSITION"]).astype(np.float64)
            nrm = glb.accessor(attrs["NORMAL"]).astype(np.float64)
            uv = glb.accessor(attrs["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in attrs else None
            idx = glb.accessor(prim["indices"]).reshape(-1).astype(np.int64) if "indices" in prim else np.arange(len(pos))
            if skin is not None:
                jidx = glb.accessor(attrs["JOINTS_0"]).astype(np.int64)
                w = glb.accessor(attrs["WEIGHTS_0"]).astype(np.float64)
                M = np.zeros((len(pos), 4, 4), dtype=np.float64)
                for k in range(jidx.shape[1]):
                    M += w[:, k, None, None] * Jm[jidx[:, k]]
                pos4 = np.concatenate([pos, np.ones((len(pos), 1))], axis=1)
                pos_w = np.einsum("nij,nj->ni", M, pos4)[:, :3]
                nrm_w = np.einsum("nij,nj->ni", M[:, :3, :3], nrm)
                nrm_w = nrm_w / (np.linalg.norm(nrm_w, axis=1, keepdims=True) + 1e-9)
            else:
                R = world[:3, :3]
                pos_w = pos @ R.T + world[:3, 3]
                nrm_w = nrm @ R.T
                nrm_w = nrm_w / (np.linalg.norm(nrm_w, axis=1, keepdims=True) + 1e-9)
            mat_idx = prim.get("material")
            mat = gltf["materials"][mat_idx] if mat_idx is not None else None
            factor = np.array(mat.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1])[:3], dtype=np.float64) if mat else np.ones(3)
            tex, wrap = get_texture(mat)
            items.append({
                "node": node.get("name", f"node{ni}"),
                "name": mat.get("name", "") if mat else "",
                "pos": pos_w.astype(np.float32),
                "nrm": nrm_w.astype(np.float32),
                "uv": uv.astype(np.float32) if uv is not None else None,
                "idx": idx.reshape(-1, 3),
                "tex": tex,
                "wrap": wrap,
                "factor": factor,
                "skin": skin is not None,
            })
    return items, g, hidden


def global_matrices_with_roots(gltf, pose=None):
    nodes = gltf["nodes"]
    parents = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parents[c] = i
    roots = [i for i in range(len(nodes)) if i not in parents]
    pose = pose or {}
    cache = {}

    def local(i):
        node = nodes[i]
        if "matrix" in node:
            M = np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
        else:
            T = np.eye(4)
            if "translation" in node:
                T[:3, 3] = node["translation"]
            R = np.eye(4)
            if "rotation" in node:
                x, y, z, w = node["rotation"]
                from glb_reader import quat_to_mat
                R[:3, :3] = quat_to_mat(x, y, z, w)
            S = np.eye(4)
            if "scale" in node:
                S = np.diag(list(node["scale"]) + [1.0])
            M = T @ R @ S
        if i in pose:
            axis, ang = pose[i]
            from glb_reader import axis_angle_mat
            Rr = np.eye(4)
            Rr[:3, :3] = axis_angle_mat(axis, ang)
            M = M @ Rr
        return M

    def rec(i):
        if i in cache:
            return cache[i]
        loc = local(i)
        m = rec(parents[i]) @ loc if i in parents else loc
        cache[i] = m
        return m
    out = {i: rec(i) for i in range(len(nodes))}
    return out, parents, roots


def sample_tex(tex, u, v, wrap=(True, True)):
    h, w, _ = tex.shape
    if wrap[0]:
        uu = u - np.floor(u)
    else:
        uu = np.clip(u, 0, 1)
    if wrap[1]:
        vv = v - np.floor(v)
    else:
        vv = np.clip(v, 0, 1)
    x = uu * w - 0.5
    y = vv * h - 0.5
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0)[..., None].astype(np.float32)
    fy = (y - y0)[..., None].astype(np.float32)
    if wrap[0]:
        xa = x0 % w
        xb = (x0 + 1) % w
    else:
        xa = np.clip(x0, 0, w - 1)
        xb = np.clip(x0 + 1, 0, w - 1)
    if wrap[1]:
        ya = y0 % h
        yb = (y0 + 1) % h
    else:
        ya = np.clip(y0, 0, h - 1)
        yb = np.clip(y0 + 1, 0, h - 1)
    c00 = tex[ya, xa]; c10 = tex[ya, xb]; c01 = tex[yb, xa]; c11 = tex[yb, xb]
    return (c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy


def look_at(eye, target, up=(0, 1, 0)):
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    V = np.eye(4)
    V[0, :3] = r; V[1, :3] = u; V[2, :3] = -f
    V[:3, 3] = -V[:3, :3] @ eye
    return V


def orbit_eye(target, az_deg, el_deg, dist):
    az = math.radians(az_deg); el = math.radians(el_deg)
    t = np.asarray(target, dtype=np.float64)
    return t + dist * np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])


def render_items(items, eye, target, up, W, H, fov_deg=30.0,
                 bg=(0.93, 0.93, 0.94), paint_tint=None, paint_material_name="paint",
                 shadow=(0.0, 0.0, 0.0)):
    eye = np.asarray(eye, dtype=np.float64)
    V = look_at(eye, target, up)
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    img = np.ones((H, W, 3), dtype=np.float32) * np.array(bg, dtype=np.float32)
    zbuf = np.full((H, W), np.inf, dtype=np.float32)

    for it in items:
        P = it["pos"].astype(np.float64)
        Pv = (V[:3, :3] @ P.T).T + V[:3, 3]
        depth = -Pv[:, 2]
        sx = (Pv[:, 0] * f / np.maximum(depth, 1e-6) * 0.5 + 0.5) * W
        sy = (1.0 - (Pv[:, 1] * f / np.maximum(depth, 1e-6) * 0.5 + 0.5)) * H
        N = it["nrm"].astype(np.float64)
        UV = it["uv"]
        tex = it["tex"]
        wrap = it["wrap"] or (True, True)
        factor = it["factor"].copy()
        if paint_tint is not None and it["name"] == paint_material_name:
            factor = factor * np.asarray(paint_tint, dtype=np.float64)
        idx = it["idx"]
        for tri in idx:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            if depth[a] < 0.05 or depth[b] < 0.05 or depth[c] < 0.05:
                continue
            x0, y0_, x1, y1, x2, y2 = sx[a], sy[a], sx[b], sy[b], sx[c], sy[c]
            minx = max(int(math.floor(min(x0, x1, x2))), 0)
            maxx = min(int(math.ceil(max(x0, x1, x2))), W - 1)
            miny = max(int(math.floor(min(y0_, y1, y2))), 0)
            maxy = min(int(math.ceil(max(y0_, y1, y2))), H - 1)
            if minx > maxx or miny > maxy:
                continue
            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0_ - y2)
            if abs(denom) < 1e-9:
                continue
            xs = np.arange(minx, maxx + 1, dtype=np.float64)
            ys = np.arange(miny, maxy + 1, dtype=np.float64)
            px, py = np.meshgrid(xs, ys)
            b0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / denom
            b1 = ((y2 - y0_) * (px - x2) + (x0 - x2) * (py - y2)) / denom
            b2 = 1.0 - b0 - b1
            mask = (b0 >= -1e-5) & (b1 >= -1e-5) & (b2 >= -1e-5)
            if not mask.any():
                continue
            iz0, iz1, iz2 = 1.0 / depth[a], 1.0 / depth[b], 1.0 / depth[c]
            # 어느 한 정점이라도 카메라 뒤면 스킵 (단순)
            iz = b0 * iz0 + b1 * iz1 + b2 * iz2
            z = (1.0 / iz).astype(np.float32)
            yy = (np.arange(miny, maxy + 1)[:, None] * np.ones((1, maxx - minx + 1), dtype=np.int64))
            xx = (np.ones((maxy - miny + 1, 1), dtype=np.int64) * np.arange(minx, maxx + 1)[None, :])
            mask &= z < zbuf[yy, xx]
            if not mask.any():
                continue
            # 노멀/UV (원근 보정)
            na, nb, nc = N[a], N[b], N[c]
            n = (b0[..., None] * (na * iz0) + b1[..., None] * (nb * iz1) + b2[..., None] * (nc * iz2)) / iz[..., None]
            n /= (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)
            # 카메라 쪽으로 향하게 (양면 셰이딩)
            cen = (P[a] + P[b] + P[c]) / 3.0
            vdir = eye - cen
            vdir /= (np.linalg.norm(vdir) + 1e-9)
            if np.dot(n[mask].mean(axis=0), vdir) < 0:
                n = -n
            if tex is not None and UV is not None:
                uva, uvb, uvc = UV[a], UV[b], UV[c]
                uv = (b0[..., None] * (uva * iz0) + b1[..., None] * (uvb * iz1) + b2[..., None] * (uvc * iz2)) / iz[..., None]
                col = sample_tex(tex, uv[..., 0], uv[..., 1], wrap)
            else:
                col = np.ones((maxy - miny + 1, maxx - minx + 1, 3), dtype=np.float32) * 0.7
            shade = 0.36 + 0.66 * np.maximum(n @ LIGHT1, 0.0) + 0.20 * np.maximum(n @ LIGHT2, 0.0)
            shade = np.clip(shade, 0.0, 1.25).astype(np.float32)
            lit = np.clip(col * shade[..., None] * factor[None, None, :], 0, 1)
            sub_z = zbuf[miny:maxy + 1, minx:maxx + 1]
            sub_c = img[miny:maxy + 1, minx:maxx + 1]
            sub_z[mask] = z[mask]
            sub_c[mask] = lit[mask]
    return img


def to_pil(img):
    return Image.fromarray((np.clip(img, 0, 1) * 255.0 + 0.5).astype(np.uint8))


def load_font(size):
    for p in ["C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/arial.ttf"]:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_shadow_ellipse(im, cx, cy, rx, ry, alpha=0.18):
    """접지 그림자를 간단히 합성한다."""
    W, H = im.size
    layer = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(layer)
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=int(255 * alpha))
    from PIL import ImageFilter
    layer = layer.filter(ImageFilter.GaussianBlur(max(2, int(min(rx, ry) * 0.35))))
    dark = Image.new("RGB", (W, H), (70, 70, 75))
    out = Image.composite(dark, im, layer)
    return out


def contact_sheet(panels, cols, title, tile_bg=(230, 230, 233)):
    """panels: list of (label, PIL.Image). 각 패널 아래 라벨."""
    from PIL import ImageOps
    tw = max(p[1].width for p in panels)
    th = max(p[1].height for p in panels)
    lab_h = 40
    rows = (len(panels) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * (th + lab_h) + 54), (250, 250, 250))
    d = ImageDraw.Draw(sheet)
    font = load_font(26)
    d.text((14, 10), title, fill=(25, 25, 30), font=font)
    for i, (label, im) in enumerate(panels):
        r, c = divmod(i, cols)
        x = c * tw
        y = 54 + r * (th + lab_h)
        canvas = Image.new("RGB", (tw, th), tile_bg)
        ox = (tw - im.width) // 2
        oy = (th - im.height) // 2
        canvas.paste(im, (ox, oy))
        sheet.paste(canvas, (x, y))
        d.text((x + 14, y + th + 6), label, fill=(30, 30, 35), font=font)
    return sheet


# ---------------- 사람 ----------------
PERSON_POSE_A = {
    "upper_leg_L": ("x", math.radians(-24)),
    "lower_leg_L": ("x", math.radians(30)),
    "upper_leg_R": ("x", math.radians(20)),
    "lower_leg_R": ("x", math.radians(28)),
    "upper_arm_L": ("x", math.radians(22)),
    "lower_arm_L": ("x", math.radians(10)),
    "upper_arm_R": ("x", math.radians(-24)),
    "lower_arm_R": ("x", math.radians(-22)),
    "spine": ("x", math.radians(-4)),
}
PERSON_POSE_B = {
    "upper_leg_R": ("x", math.radians(-24)),
    "lower_leg_R": ("x", math.radians(30)),
    "upper_leg_L": ("x", math.radians(20)),
    "lower_leg_L": ("x", math.radians(28)),
    "upper_arm_R": ("x", math.radians(22)),
    "lower_arm_R": ("x", math.radians(10)),
    "upper_arm_L": ("x", math.radians(-24)),
    "lower_arm_L": ("x", math.radians(-22)),
    "spine": ("x", math.radians(-4)),
}


def pose_by_name(gltf, named_pose):
    name_to_idx = {n.get("name", ""): i for i, n in enumerate(gltf["nodes"])}
    out = {}
    for k, v in named_pose.items():
        if k in name_to_idx:
            out[name_to_idx[k]] = v
    return out


def shot(items, glb, named_pose, az, el, target, dist, W=520, H=660, fov=30.0):
    pose = pose_by_name(glb.gltf, named_pose) if named_pose else None
    if named_pose:
        items, _, _ = load_scene(glb, pose=pose)
    eye = orbit_eye(target, az, el, dist)
    img = render_items(items, eye, target, (0, 1, 0), W, H, fov)
    im = to_pil(img)
    return im


def render_person(glb_path, out_png, far_glb=None):
    glb = Glb(glb_path)
    items, _, _ = load_scene(glb)
    W, H = 520, 660
    target = (0.0, 0.92, 0.0)
    dist = 5.0
    specs = [
        ("front (+Z)", 0, 6, None),
        ("side (+X)", 90, 6, None),
        ("back (-Z)", 180, 6, None),
        ("3/4 (az 35)", 35, 12, None),
        ("walk A (left leg forward)", 55, 8, PERSON_POSE_A),
        ("walk B (right leg forward)", 55, 8, PERSON_POSE_B),
    ]
    panels = []
    for label, az, el, pose in specs:
        pose_map = pose_by_name(glb.gltf, pose) if pose else None
        its, _, _ = load_scene(glb, pose=pose_map) if pose else (items, None, None)
        eye = orbit_eye(target, az, el, dist)
        im = to_pil(render_items(its, eye, target, (0, 1, 0), W, H, 30.0))
        im = draw_shadow_ellipse(im, W * 0.5, H * 0.915, W * 0.19, H * 0.022, 0.22)
        panels.append((label, im))
    if far_glb and os.path.exists(far_glb):
        fglb = Glb(far_glb)
        fitems, _, _ = load_scene(fglb)
        eye = orbit_eye(target, 35, 12, dist)
        fim = to_pil(render_items(fitems, eye, target, (0, 1, 0), W, H, 30.0))
        panel = ("far LOD (~800 tris, az 35)", fim)
        panels.append(panel)
    sheet = contact_sheet(panels, 3, "npc_3d person preview (re-read from GLB, software rasterizer)", )
    sheet.save(out_png)
    return out_png


# ---------------- 차 ----------------
def render_car(glb_path, out_png):
    glb = Glb(glb_path)
    items, _, _ = load_scene(glb)
    W, H = 640, 440
    target = (0.0, 0.62, 0.0)
    dist = 9.6
    specs = [
        ("front (+Z)", 0, 8),
        ("side (-X, front right as photo)", -90, 6),
        ("back (-Z)", 180, 8),
        ("3/4 front-left (az 38)", 38, 14),
        ("3/4 rear-right (az -140)", -140, 16),
    ]
    panels = []
    for label, az, el in specs:
        eye = orbit_eye(target, az, el, dist)
        im = to_pil(render_items(items, eye, target, (0, 1, 0), W, H, 30.0))
        panels.append((label, im))
    # 도색 변경 데모 (paint 재질에만 baseColorFactor 적용)
    eye = orbit_eye(target, 38, 14, dist)
    im = to_pil(render_items(items, eye, target, (0, 1, 0), W, H, 30.0, paint_tint=(0.72, 0.10, 0.10)))
    panels.append(("paint tinted red (paint material factor only)", im))
    # 바퀴 노드 숨김 데모
    no_wheel, _, _ = load_scene(glb, hide_nodes=("wheel_FL", "wheel_FR", "wheel_RL", "wheel_RR"))
    im = to_pil(render_items(no_wheel, eye, target, (0, 1, 0), W, H, 30.0))
    panels.append(("wheel nodes hidden (body only)", im))
    sheet = contact_sheet(panels, 4, "npc_3d car preview (re-read from GLB, software rasterizer)")
    sheet.save(out_png)
    return out_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["person", "car"], required=True)
    ap.add_argument("--glb", required=True)
    ap.add_argument("--far-glb", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.kind == "person":
        render_person(args.glb, args.out, args.far_glb)
    else:
        render_car(args.glb, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
