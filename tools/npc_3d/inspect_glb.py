"""GLB를 다시 읽어 구조(관절, 삼각형, 재질, 크기, 파일 크기)를 검사하고 JSON으로 저장한다."""
import argparse
import io
import json
import os

import numpy as np
from PIL import Image

from glb_reader import Glb


def inspect_glb(path):
    g = Glb(path)
    gltf = g.gltf
    info = {"path": path, "file_bytes": os.path.getsize(path),
            "file_mb": round(os.path.getsize(path) / 1024 / 1024, 3)}

    nodes = []
    for i, n in enumerate(gltf["nodes"]):
        nodes.append({
            "index": i,
            "name": n.get("name", f"node{i}"),
            "mesh": n.get("mesh"),
            "skin": n.get("skin"),
            "children": [gltf["nodes"][c].get("name", str(c)) for c in n.get("children", [])],
            "translation": n.get("translation"),
            "rotation": n.get("rotation"),
        })
    info["nodes"] = nodes

    prims = []
    total_tris = 0
    total_verts = 0
    gmin = np.array([1e9, 1e9, 1e9])
    gmax = -gmin
    for mi, mesh in enumerate(gltf["meshes"]):
        for pi, prim in enumerate(mesh["primitives"]):
            pos = g.accessor(prim["attributes"]["POSITION"])
            idx = g.accessor(prim["indices"]).reshape(-1)
            ntri = len(idx) // 3
            total_tris += ntri
            total_verts += len(pos)
            gmin = np.minimum(gmin, pos.min(0))
            gmax = np.maximum(gmax, pos.max(0))
            mat_i = prim.get("material")
            mat_name = gltf["materials"][mat_i].get("name", f"mat{mat_i}") if mat_i is not None else None
            attrs = list(prim["attributes"].keys())
            prims.append({
                "mesh": mesh.get("name"), "primitive": pi, "material": mat_name,
                "triangles": ntri, "vertices": int(len(pos)), "attributes": attrs,
                "bbox_min": [round(float(x), 4) for x in pos.min(0)],
                "bbox_max": [round(float(x), 4) for x in pos.max(0)],
            })
    info["primitives"] = prims
    info["total_triangles"] = total_tris
    info["total_vertices"] = total_verts
    info["bbox_min"] = [round(float(x), 4) for x in gmin]
    info["bbox_max"] = [round(float(x), 4) for x in gmax]
    info["dims_xyz"] = [round(float(x), 4) for x in (gmax - gmin)]

    mats = []
    for m in gltf.get("materials", []):
        pbr = m.get("pbrMetallicRoughness", {})
        mats.append({
            "name": m.get("name"),
            "baseColorFactor": pbr.get("baseColorFactor", [1, 1, 1, 1]),
            "baseColorTexture": pbr.get("baseColorTexture", {}).get("index"),
            "metallicFactor": pbr.get("metallicFactor", 1.0),
            "roughnessFactor": pbr.get("roughnessFactor", 1.0),
            "doubleSided": m.get("doubleSided", False),
        })
    info["materials"] = mats

    imgs = []
    for ii, im in enumerate(gltf.get("images", [])):
        data, mime = g.image_bytes(ii)
        pil = Image.open(io.BytesIO(data))
        imgs.append({"index": ii, "name": im.get("name"), "mime": mime, "bytes": len(data),
                     "size": list(pil.size)})
    info["images"] = imgs

    skins = []
    for si, sk in enumerate(gltf.get("skins", [])):
        jn = [gltf["nodes"][j].get("name", str(j)) for j in sk["joints"]]
        ibm = g.accessor(sk["inverseBindMatrices"])
        skins.append({"index": si, "name": sk.get("name"), "joint_count": len(jn),
                      "joints": jn, "skeleton": sk.get("skeleton"),
                      "inverseBindMatrices_count": int(len(ibm))})
    info["skins"] = skins

    # 유효성: 모든 accessor 범위가 버퍼 안에 있는지
    ok = True
    for vi, bv in enumerate(gltf["bufferViews"]):
        if bv.get("byteOffset", 0) + bv["byteLength"] > len(g.bin):
            ok = False
    info["buffer_views_within_bin"] = ok
    info["bin_bytes"] = len(g.bin)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("glbs", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    all_info = []
    for p in args.glbs:
        info = inspect_glb(p)
        all_info.append(info)
        print("=" * 70)
        print(p, f"{info['file_mb']} MB")
        print(" nodes:", ", ".join(n["name"] + ("(mesh)" if n["mesh"] is not None else "") + ("(skin)" if n["skin"] is not None else "") for n in info["nodes"]))
        print(" triangles:", info["total_triangles"], "vertices:", info["total_vertices"])
        print(" dims:", info["dims_xyz"], "bbox:", info["bbox_min"], "..", info["bbox_max"])
        for pr in info["primitives"]:
            print("  prim:", pr["mesh"], pr["material"], "tris", pr["triangles"], "verts", pr["vertices"])
        for m in info["materials"]:
            print("  mat:", m["name"], "factor", m["baseColorFactor"], "tex", m["baseColorTexture"],
                  "metal", m["metallicFactor"], "rough", m["roughnessFactor"])
        for im in info["images"]:
            print("  image:", im["name"], im["mime"], im["size"], im["bytes"], "bytes")
        for sk in info["skins"]:
            print("  skin joints:", sk["joint_count"], sk["joints"])
        print(" buffer ok:", info["buffer_views_within_bin"])
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(all_info, f, ensure_ascii=False, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
