# H2 주캐릭터 PBR 텍스처를 한 번에 다시 만드는 진입점.
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tex_common as C  # noqa: E402


BUILD_ORDER = ["outfit", "skin", "hair", "shoes", "eyes", "eyelashes", "eyebrows", "teeth"]


def _orm_report() -> dict:
    rep = {}
    for p in sorted(C.TEX.glob("*_orm.*")):
        a = np.asarray(Image.open(p).convert("RGB"))
        rep[p.name] = {
            "rough_min": int(a[..., 1].min()),
            "rough_max": int(a[..., 1].max()),
            "rough_mean": round(float(a[..., 1].mean()), 2),
            "metal_min": int(a[..., 2].min()),
            "metal_max": int(a[..., 2].max()),
            "ao_min": int(a[..., 0].min()),
            "ao_max": int(a[..., 0].max()),
        }
    return rep


def write_manifest() -> dict:
    files = []
    for p in sorted(C.TEX.iterdir()):
        if p.is_file() and p.suffix.lower() in (".jpg", ".png") and p.name != "manifest.json":
            im = Image.open(p)
            files.append(
                {
                    "name": p.name,
                    "bytes": p.stat().st_size,
                    "width": im.width,
                    "height": im.height,
                    "mode": im.mode,
                    "sha256": C.sha256_file(p),
                }
            )
    manifest = {
        "files": files,
        "total_bytes": int(sum(f["bytes"] for f in files)),
        "orm_ranges": _orm_report(),
    }
    (C.TEX / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest


def print_manifest(m: dict) -> None:
    print("\n== tex manifest ==")
    for f in m["files"]:
        print(f"{f['name']:<30} {f['bytes']:>9} B  {f['width']}x{f['height']} {f['mode']:<4} {f['sha256'][:16]}")
    print("total bytes:", m["total_bytes"], f"({m['total_bytes'] / 1048576:.2f} MiB)")
    for k, v in m["orm_ranges"].items():
        print("orm", k, "rough", v["rough_min"], v["rough_max"], "metal", v["metal_min"], v["metal_max"], "ao", v["ao_min"], v["ao_max"])


def main() -> int:
    ap = argparse.ArgumentParser(description="H2 hero PBR texture generator")
    ap.add_argument("--only", default="", help="comma separated material module list (default: all)")
    ap.add_argument("--no-manifest", action="store_true")
    args = ap.parse_args()
    C.ensure_dirs()
    names = [s.strip() for s in args.only.split(",") if s.strip()] or list(BUILD_ORDER)
    t0 = time.time()
    for name in names:
        t = time.time()
        mod = importlib.import_module(f"tex_{name}")
        mod.build()
        print(f"[{name}] done in {time.time() - t:.1f}s")
    if not args.no_manifest:
        print_manifest(write_manifest())
    print(f"all done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
