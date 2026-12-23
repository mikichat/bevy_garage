# 가까운 차 GLB에서 멀리서 쓰는 가벼운 차 모델(_far)을 만든다 (삼각형 900 이하, 재질 4개 이하)
"""차 원거리 모델 생성.

예: python tools/npc_3d/build_car_far.py --src-dir assets/npc --out-dir assets/npc

입력: car_<차종>.glb (가까운 모델). 노드 구조·메시 이름·치수·텍스처는 그대로 두고 삼각형만 줄인다.
재질 매핑: car_paint -> car_paint, car_light_rear -> car_light_rear, car_glass -> car_glass (색 계수를 어둡게 둔다),
그 밖의 모든 재질(wheel, car_trim, car_light_front, car_signal_*)은 car_trim으로 합친다. 방향지시등은 원거리 모델에서 따로 깜빡이지 않는다.
가까운 모델이 바뀌면 이 스크립트를 다시 실행하면 된다.
"""
import argparse
import os
import sys

import numpy as np
import fast_simplification
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from glb_reader import Glb  # noqa: E402
from glb_writer import GlbBuilder, make_primitive  # noqa: E402

CAR_KINDS = ["sedan", "hatchback", "suv", "bus", "truck", "van"]
FAR_TRIS = 900
MIN_PRIM_TRIS = 24


GLASS_FACTOR = [0.12, 0.14, 0.16, 1.0]   # 원거리 유리는 도색보다 어둡게 (텍스처 없이 색 계수만)


def target_material(name):
    if name in ("car_paint", "car_light_rear", "car_glass"):
        return name
    return "car_trim"


def prim_tris(g, prim):
    return g.accessor(prim["indices"]).reshape(-1, 3).shape[0]


def simplify_prim(pos, nrm, uv, faces, target):
    """정점 위치를 줄이고, 새 정점의 법선·UV는 가장 가까운 원래 정점에서 가져온다."""
    vs, fs = fast_simplification.simplify(
        np.ascontiguousarray(pos, dtype=np.float32), np.ascontiguousarray(faces, dtype=np.int64),
        target_count=int(target), agg=7,
    )
    vs = np.asarray(vs, dtype=np.float64); fs = np.asarray(fs, dtype=np.int64)
    tree = cKDTree(pos)
    _, near = tree.query(vs)
    nrm_s = nrm[near]
    nrm_s = nrm_s / (np.linalg.norm(nrm_s, axis=1, keepdims=True) + 1e-12)
    return vs, nrm_s, uv[near], fs


def build(src_path, out_path, budget):
    """원거리 모델을 쓴다. 면 수가 budget을 넘으면 목표를 넘친 만큼 줄여 다시 만든다 (최소 면 MIN_PRIM_TRIS 때문에 목표와 결과가 다르다)."""
    target = budget
    for _ in range(10):
        n = _build_once(src_path, out_path, target, budget)
        if n <= budget:
            return n
        # 넘친 수의 1.4배만큼 목표를 줄인다 (큰 프리미티브가 목표의 약 75%를 차지해 줄어드는 양이 그만큼 작다)
        target -= int((n - budget) * 1.4) + 1
    raise SystemExit(f"{os.path.basename(src_path)}: {budget} 면 안에 맞추지 못했다")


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
    mat_map = {}
    new_mat_index = {}
    for si, sm in enumerate(gl["materials"]):
        tname = target_material(sm.get("name", ""))
        if tname in new_mat_index:
            mat_map[si] = new_mat_index[tname]
            continue
        # 원거리 재질은 텍스처 없이 색 계수만 쓴다. 단순화한 정점의 UV가 섬 경계를 가로질러 줄무늬가 생기기 때문이고,
        # 도색과 트림 색은 car_lights.rs가 재질 색으로 칠한다.
        pbr = dict(sm.get("pbrMetallicRoughness", {}))
        pbr.pop("baseColorTexture", None)
        pbr["baseColorFactor"] = GLASS_FACTOR if tname == "car_glass" else [1.0, 1.0, 1.0, 1.0]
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
            vs, ns, uvs, fs = simplify_prim(pos, nrm, uv, faces, target)
            mat_src = p.get("material", 0)
            prims.append((vs, ns, uvs, fs, mat_map[mat_src]))
        new_meshes.append(prims)
    total_out = sum(len(f) for prims in new_meshes for (_, _, _, f, _) in prims)
    if total_out > budget:
        return total_out

    for mi, m in enumerate(gl["meshes"]):
        out_prims = []
        for vs, ns, uvs, fs, mat in new_meshes[mi]:
            out_prims.append(make_primitive(out, vs, ns, uvs, fs.reshape(-1), mat))
        out.add_mesh(out_prims, m.get("name", f"mesh_{mi}"))
    for node in gl["nodes"]:
        n = {k: v for k, v in node.items() if k in ("name", "mesh", "translation", "rotation", "scale", "children")}
        out.add_node(n)
    out.gltf["scenes"] = [{"nodes": list(gl["scenes"][0]["nodes"])}]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as fh:
        fh.write(out.build())
    return total_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default=os.path.join(HERE, "..", "..", "assets", "npc"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "..", "..", "assets", "npc"))
    ap.add_argument("--kinds", default=",".join(CAR_KINDS))
    ap.add_argument("--tris", type=int, default=FAR_TRIS)
    args = ap.parse_args()
    for kind in args.kinds.split(","):
        src = os.path.join(args.src_dir, f"car_{kind}.glb")
        if not os.path.exists(src):
            print("skip (no near model)", src)
            continue
        dst = os.path.join(args.out_dir, f"car_{kind}_far.glb")
        n = build(src, dst, args.tris)
        print(f"car_{kind}_far.glb tris {n} bytes {os.path.getsize(dst)}")


if __name__ == "__main__":
    main()
