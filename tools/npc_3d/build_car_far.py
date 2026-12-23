# 가까운 차 GLB에서 멀리서 쓰는 가벼운 차 모델(_far)을 만든다 (삼각형 900 이하, 재질 4개 이하)
"""차 원거리 모델 생성.

예: python tools/npc_3d/build_car_far.py --src-dir assets/npc --out-dir assets/npc

입력: car_<차종>.glb (가까운 모델). 노드 구조·메시 이름·치수는 그대로 두고 삼각형만 줄인다.
재질 매핑: car_paint -> car_paint (흰색 계수), car_light_rear -> car_light_rear (렌즈 평균색 계수), car_glass -> car_glass (사진 평균 x 틴트 계수),
그 밖의 모든 재질(wheel, car_trim, car_light_front, car_signal_*)은 car_trim으로 합친다. 이 재질은 정점 색(COLOR_0, 선형)에 근거리 텍스처의 색을 넣는다.
방향지시등은 원거리 모델에서 따로 깜빡이지 않는다.
단순화 전에 위치가 같은 정점을 합쳐 면을 다시 잇는다 (근거리 GLB는 정점을 공유하지 않는다). 끝에서 여섯 차종의 앞·옆·위 실루엣 넓이와 표면 넓이를 근거리와 비교한다.
가까운 모델이 바뀌면 이 스크립트를 다시 실행하면 된다.
"""
import argparse
import io
import os
import sys

import numpy as np
import fast_simplification
from PIL import Image, ImageDraw
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from glb_reader import Glb, global_matrices  # noqa: E402
from glb_writer import GlbBuilder, make_primitive  # noqa: E402

CAR_KINDS = ["sedan", "hatchback", "suv", "bus", "truck", "van"]
FAR_TRIS = 900
FAR_TRIS_MAX = 1500   # 900으로 실루엣 5%를 못 지키거나 맞추지 못하면 이만큼까지 늘린다
MIN_PRIM_TRIS = 24
SIL_TOL = 0.05        # 실루엣·표면 넓이 허용 차이 (근거리 대비)
RES_M = 0.01          # 실루엣 래스터 한 칸 (m)
VIEW_AXES = {"front": (0, 1), "side": (2, 1), "top": (0, 2)}   # 앞: x·y, 옆: z·y, 위: x·z


GLASS_TINT = [0.28, 0.30, 0.32]   # 원거리 유리 틴트: 사진 평균 선형색에 곱한다 (세단 약 0.06, 버스 약 0.015가 나온다)


def target_material(name):
    if name in ("car_paint", "car_light_rear", "car_glass"):
        return name
    return "car_trim"


def prim_tris(g, prim):
    return g.accessor(prim["indices"]).reshape(-1, 3).shape[0]


def linear_texture(g, mat):
    """재질의 기본색 텍스처를 선형 RGB 배열로 돌려준다 (5x5 평균으로 흐린 값). 텍스처가 없으면 None.
    캐시는 GLB 객체마다 따로 둔다 (id(g)를 키로 쓰면 해제된 객체의 주소가 다음 차종에 재사용되어 다른 텍스처를 읽는다)."""
    tex = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture")
    if tex is None:
        return None
    src = g.gltf["textures"][tex["index"]]["source"]
    cache = g.__dict__.setdefault("_linear_tex", {})
    if src not in cache:
        data, _ = g.image_bytes(src)
        rgb = np.asarray(Image.open(io.BytesIO(bytes(data))).convert("RGB"), dtype=np.float32) / 255.0
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).astype(np.float32)
        cache[src] = uniform_filter(lin, size=(5, 5, 1), mode="wrap")
    return cache[src]


def sample_linear(img, uv):
    """UV (glTF: 왼쪽 위가 0,0)에서 가장 가까운 텍셀의 선형 RGB."""
    h, w = img.shape[:2]
    col = np.clip((np.mod(uv[:, 0], 1.0) * w).astype(np.int64), 0, w - 1)
    row = np.clip((np.mod(uv[:, 1], 1.0) * h).astype(np.int64), 0, h - 1)
    return img[row, col].astype(np.float64)


def material_factors(g):
    """렌즈·유리 재질의 계수. 렌즈는 붉은 텍셀(R > 1.8 G)의 선형 평균, 유리는 사진 선형 평균 x 틴트다.
    근거리 텍스처를 쓰는 정점에서 샘플한다. 붉은 텍셀이 없으면 렌즈는 전체 평균을 쓴다."""
    gl = g.gltf
    samples = {"car_light_rear": [], "car_glass": []}
    for m in gl["meshes"]:
        for p in m["primitives"]:
            tname = target_material(gl["materials"][p.get("material", 0)].get("name", ""))
            if tname not in samples:
                continue
            img = linear_texture(g, gl["materials"][p.get("material", 0)])
            if img is None:
                continue
            uv = np.asarray(g.accessor(p["attributes"]["TEXCOORD_0"]), dtype=np.float64)
            samples[tname].append(sample_linear(img, uv))
    out = {}
    for tname, parts in samples.items():
        s = np.concatenate(parts) if parts else np.ones((1, 3))
        if tname == "car_light_rear":
            red = (s[:, 0] > 1.8 * s[:, 1]) & (s[:, 0] > 0.05)
            mean = s[red].mean(axis=0) if red.any() else s.mean(axis=0)
        else:
            mean = s.mean(axis=0) * np.asarray(GLASS_TINT)
        out[tname] = [round(float(v), 4) for v in mean] + [1.0]
    return out


def weld(pos, nrm, uv, col, faces):
    """위치가 같은(0.1 mm 안) 정점을 합치고 면을 다시 잇는다. 합친 정점의 법선·UV·색은 평균이다."""
    key = np.round(pos * 1e4).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    n = len(uniq)
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    def avg(a):
        s = np.zeros((n, a.shape[1]))
        np.add.at(s, inv, a)
        return s / cnt[:, None]
    wpos = avg(pos)
    wnrm = avg(nrm)
    wnrm = wnrm / (np.linalg.norm(wnrm, axis=1, keepdims=True) + 1e-12)
    wuv = avg(uv)
    wcol = avg(col) if col is not None else None
    f2 = inv[faces]
    ok = (f2[:, 0] != f2[:, 1]) & (f2[:, 1] != f2[:, 2]) & (f2[:, 0] != f2[:, 2])
    return wpos, wnrm, wuv, wcol, f2[ok]


def simplify_prim(pos, nrm, uv, col, faces, target):
    """먼저 정점을 합쳐 면을 잇고, 위치를 줄인다. 새 정점의 법선·UV·색은 가장 가까운 합쳐진 정점에서 가져온다."""
    wpos, wnrm, wuv, wcol, wfaces = weld(pos, nrm, uv, col, faces)
    vs, fs = fast_simplification.simplify(
        np.ascontiguousarray(wpos, dtype=np.float32), np.ascontiguousarray(wfaces, dtype=np.int64),
        target_count=int(target), agg=7,
    )
    vs = np.asarray(vs, dtype=np.float64); fs = np.asarray(fs, dtype=np.int64)
    _, near = cKDTree(wpos).query(vs)
    cols = wcol[near] if wcol is not None else None
    return vs, wnrm[near], wuv[near], cols, fs


def build(src_path, out_path, budget):
    """원거리 모델을 쓴다. 면 수가 budget을 넘으면 목표를 넘친 만큼 줄여 다시 만든다 (최소 면 MIN_PRIM_TRIS 때문에 목표와 결과가 다르다)."""
    target = budget
    for _ in range(10):
        n = _build_once(src_path, out_path, target, budget)
        if n <= budget:
            return n
        # 넘친 수의 1.4배만큼 목표를 줄인다 (큰 프리미티브가 목표의 약 75%를 차지해 줄어드는 양이 그만큼 작다)
        target -= int((n - budget) * 1.4) + 1
    raise ValueError(f"{budget} 면 안에 맞추지 못했다")


def _build_once(src_path, out_path, total_tris, budget):
    """목표 total_tris로 한 번 만든다. 결과 면 수가 budget을 넘으면 파일을 쓰지 않고 그 면 수를 돌려준다."""
    g = Glb(src_path)
    gl = g.gltf
    tri_counts = [sum(prim_tris(g, p) for p in m["primitives"]) for m in gl["meshes"]]
    total = sum(tri_counts)
    out = GlbBuilder()
    # 텍스처는 원본 이미지 바이트를 그대로 옮긴다
    img_map, tex_map = {}, {}
    sampler_map = {}
    for si, samp in enumerate(gl.get("samplers", [])):
        sampler_map[si] = out.add_sampler(samp.get("wrapS", 10497), samp.get("wrapT", 10497),
                                          samp.get("minFilter", 9987), samp.get("magFilter", 9729))

    def copy_texture(src_tex_index):
        if src_tex_index in tex_map:
            return tex_map[src_tex_index]
        st = gl["textures"][src_tex_index]
        si = st["source"]
        if si not in img_map:
            data, mime = g.image_bytes(si)
            img_map[si] = out.add_image(data, mime, gl["images"][si].get("name", "texture"))
        samp = sampler_map.get(st.get("sampler"))
        tex_map[src_tex_index] = out.add_texture(img_map[si], samp)
        return tex_map[src_tex_index]

    # 새 재질: 원본 재질 이름 기준으로 하나씩 만든다
    factors = material_factors(g)
    mat_map = {}
    new_mat_index = {}
    for si, sm in enumerate(gl["materials"]):
        tname = target_material(sm.get("name", ""))
        if tname in new_mat_index:
            mat_map[si] = new_mat_index[tname]
            continue
        # 원거리 재질은 텍스처 없이 색 계수만 쓴다. 단순화한 정점의 UV가 섬 경계를 가로질러 줄무늬가 생기기 때문이다.
        # car_trim은 정점 색 (COLOR_0)으로 부위 색을 가진다. 도색은 흰색 계수다 (게임이 도색을 입힌다).
        pbr = dict(sm.get("pbrMetallicRoughness", {}))
        pbr.pop("baseColorTexture", None)
        pbr["baseColorFactor"] = factors.get(tname, [1.0, 1.0, 1.0, 1.0])
        mat = {"name": tname, "pbrMetallicRoughness": pbr}
        new_mat_index[tname] = out.add_material(mat)
        mat_map[si] = new_mat_index[tname]

    # 메시 프리미티브마다 목표 삼각형 수를 원래 비율로 나눈다
    new_meshes = []
    for mi, m in enumerate(gl["meshes"]):
        prims = []
        for p in m["primitives"]:
            pos = np.asarray(g.accessor(p["attributes"]["POSITION"]), dtype=np.float64)
            nrm = np.asarray(g.accessor(p["attributes"]["NORMAL"]), dtype=np.float64)
            uv = np.asarray(g.accessor(p["attributes"]["TEXCOORD_0"]), dtype=np.float64)
            faces = np.asarray(g.accessor(p["indices"]), dtype=np.int64).reshape(-1, 3)
            share = len(faces) / max(total, 1)
            target = max(MIN_PRIM_TRIS, int(round(total_tris * share)))
            target = min(target, len(faces))
            mat_src = p.get("material", 0)
            smat = gl["materials"][mat_src]
            col = None
            if target_material(smat.get("name", "")) == "car_trim":
                fac = np.asarray(smat.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1]), dtype=np.float64)
                img = linear_texture(g, smat)
                col = sample_linear(img, uv) * fac[:3] if img is not None else np.tile(fac[:3], (len(pos), 1))
            vs, ns, uvs, cs, fs = simplify_prim(pos, nrm, uv, col, faces, target)
            prims.append((vs, ns, uvs, cs, fs, mat_map[mat_src]))
        new_meshes.append(prims)
    total_out = sum(len(f) for prims in new_meshes for (_, _, _, _, f, _) in prims)
    if total_out > budget:
        return total_out

    for mi, m in enumerate(gl["meshes"]):
        out_prims = []
        for vs, ns, uvs, cs, fs, mat in new_meshes[mi]:
            colors = None
            if cs is not None:
                colors = np.ones((len(cs), 4))
                colors[:, :3] = np.clip(cs, 0.0, 1.0)
                colors = np.round(colors * 255).astype(np.uint8)
            out_prims.append(make_primitive(out, vs, ns, uvs, fs.reshape(-1), mat, colors=colors))
        out.add_mesh(out_prims, m.get("name", f"mesh_{mi}"))
    for node in gl["nodes"]:
        n = {k: v for k, v in node.items() if k in ("name", "mesh", "translation", "rotation", "scale", "children")}
        out.add_node(n)
    out.gltf["scenes"] = [{"nodes": list(gl["scenes"][0]["nodes"])}]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as fh:
        fh.write(out.build())
    return total_out


def car_tris(path):
    """GLB의 모든 삼각형을 노드 변환을 적용한 월드 좌표로 돌려준다 (K, 3, 3)."""
    g = Glb(path)
    gl = g.gltf
    mats, _ = global_matrices(gl)
    out = []
    for ni, node in enumerate(gl["nodes"]):
        if "mesh" not in node:
            continue
        M = mats[ni]
        for p in gl["meshes"][node["mesh"]]["primitives"]:
            pos = np.asarray(g.accessor(p["attributes"]["POSITION"]), dtype=np.float64)
            idx = np.asarray(g.accessor(p["indices"]), dtype=np.int64).reshape(-1, 3)
            out.append(pos[idx] @ M[:3, :3].T + M[:3, 3])
    return np.concatenate(out)


def surface_area(T):
    return float(0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum())


def silhouette_area(T, axes):
    """삼각형을 축 평면에 투영해 합친 넓이 (m2). RES_M 칸으로 그린다."""
    P = T[:, :, list(axes)]
    lo = P.reshape(-1, 2).min(axis=0)
    hi = P.reshape(-1, 2).max(axis=0)
    w = int(np.ceil((hi[0] - lo[0]) / RES_M)) + 3
    h = int(np.ceil((hi[1] - lo[1]) / RES_M)) + 3
    img = Image.new("1", (w, h), 0)
    dr = ImageDraw.Draw(img)
    for tri in P:
        dr.polygon([((u - lo[0]) / RES_M + 1, (hi[1] - v) / RES_M + 1) for u, v in tri], fill=1)
    return float(np.count_nonzero(np.asarray(img))) * RES_M * RES_M


def compare_model(near_path, far_path):
    """근거리와 원거리의 표면 넓이 (정보용)와 앞·옆·위 실루엣 넓이, 그리고 실루엣의 가장 큰 상대 차이를 돌려준다."""
    Tn, Tf = car_tris(near_path), car_tris(far_path)
    rows = {"surface": (surface_area(Tn), surface_area(Tf))}
    for name, axes in VIEW_AXES.items():
        rows[name] = (silhouette_area(Tn, axes), silhouette_area(Tf, axes))
    worst = max(abs(f - n) / n for name, (n, f) in rows.items() if name != "surface")
    return rows, worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default=os.path.join(HERE, "..", "..", "assets", "npc"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "..", "..", "assets", "npc"))
    ap.add_argument("--kinds", default=",".join(CAR_KINDS))
    ap.add_argument("--tris", type=int, default=FAR_TRIS)
    args = ap.parse_args()
    failed = []
    for kind in args.kinds.split(","):
        src = os.path.join(args.src_dir, f"car_{kind}.glb")
        if not os.path.exists(src):
            print("skip (no near model)", src)
            continue
        dst = os.path.join(args.out_dir, f"car_{kind}_far.glb")
        # 기본 예산으로 만들고, 맞추지 못하거나 실루엣이 5%를 넘으면 FAR_TRIS_MAX까지 늘려 다시 만든다
        ok = False
        for budget in sorted({args.tris, FAR_TRIS_MAX}):
            try:
                n = build(src, dst, budget)
            except ValueError as e:
                print(f"{kind}: 예산 {budget}으로 실패 ({e})")
                continue
            rows, worst = compare_model(src, dst)
            print(f"car_{kind}_far.glb 예산 {budget} 면 {n} 바이트 {os.path.getsize(dst)}")
            print("  " + " ".join(f"{k} 근거리 {a:.2f} 원거리 {b:.2f}" for k, (a, b) in rows.items())
                  + f" 최대 차이 {worst * 100:.1f}%")
            if worst <= SIL_TOL:
                ok = True
                break
        if not ok:
            failed.append(kind)
    if failed:
        print(f"실루엣 넓이 차이가 {SIL_TOL * 100:.0f}%를 넘거나 맞추지 못한 차종: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
