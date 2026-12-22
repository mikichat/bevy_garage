# 사람 여러 명과 차종 여러 종의 GLB를 한 명령으로 만드는 진입점 (art 입력 -> assets/npc 출력)
"""NPC 에셋 일괄 생성.

입력 (art-dir, 읽기 전용):
  cutouts/people/look{N}_{front,back}.png    사람 N번 앞·뒤 컷아웃 (RGBA)
  vehicles/{kind}_{side,front,rear}.png      차종 옆·앞·뒤 사진 (34는 쓰지 않는다)
출력:
  out-dir/person_{N}.glb, person_{N}_far.glb  사람 (근거리·원거리 LOD)
  out-dir/car_{kind}.glb                      차량 (도색·유리·등화·하부 재질, 바퀴 노드 4개)
작업 파일은 work-root 아래에 만든다 (TripoSR 원시 메시, 정리된 컷아웃, 텍스처, 보고서).

예:
  python tools/npc_3d/make_all.py --art-dir C:/Users/cmy/bevy_garage/target/npc_art ^
      --work-root C:/Users/cmy/bevy_garage/target/npc_3d/work/all --out-dir assets/npc
  --dry-run 으로 실행 계획만 출력할 수 있다. --looks 0,1,2 와 --kinds sedan,suv 로 범위를 줄인다.
"""
import argparse
import os
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from refine_cutout import refine  # noqa: E402
from build_car import KINDS  # noqa: E402

DEFAULT_LOOKS = list(range(8))          # world/src/npc.rs PED_LOOKS = 8
DEFAULT_KINDS = sorted(KINDS)           # sedan, hatchback, suv, van, bus, truck
TRIPOSR_TIMEOUT = 1800


def run(cmd, dry):
    print("$", " ".join(f'"{c}"' if " " in c else c for c in cmd), flush=True)
    if not dry:
        subprocess.run(cmd, check=True, timeout=TRIPOSR_TIMEOUT)


def refine_file(src, dst, dry):
    if dry:
        return
    img = np.asarray(Image.open(src).convert("RGBA")).astype(np.float64) / 255.0
    out, stats = refine(img)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    Image.fromarray(out, "RGBA").save(dst)
    print("  refined", dst, stats, flush=True)


def make_person(look, art, work, out, dry):
    src_front = os.path.join(art, "cutouts", "people", f"look{look}_front.png")
    src_back = os.path.join(art, "cutouts", "people", f"look{look}_back.png")
    wdir = os.path.join(work, "people", f"look{look}")
    front = os.path.join(wdir, "front.png")
    back = os.path.join(wdir, "back.png")
    refine_file(src_front, front, dry)
    refine_file(src_back, back, dry)
    tri_dir = os.path.join(wdir, "triposr")
    run([sys.executable, os.path.join(HERE, "run_triposr.py"), "--image", front,
         "--out-dir", tri_dir, "--label", f"person_{look}"], dry)
    run([sys.executable, os.path.join(HERE, "build_person.py"),
         "--raw", os.path.join(tri_dir, "raw.npz"), "--front", front, "--back", back,
         "--out", os.path.join(out, f"person_{look}.glb"),
         "--far-out", os.path.join(out, f"person_{look}_far.glb"),
         "--work-dir", os.path.join(wdir, "build"), "--height", "1.7"], dry)


def make_car(kind, art, work, out, dry):
    vdir = os.path.join(art, "vehicles")
    run([sys.executable, os.path.join(HERE, "build_car.py"), "--kind", kind,
         "--side", os.path.join(vdir, f"{kind}_side.png"),
         "--front", os.path.join(vdir, f"{kind}_front.png"),
         "--rear", os.path.join(vdir, f"{kind}_rear.png"),
         "--out", os.path.join(out, f"car_{kind}.glb"),
         "--work-dir", os.path.join(work, "vehicles", kind)], dry)


def parse_list(text, default):
    if not text:
        return default
    return [t.strip() for t in text.split(",") if t.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art-dir", required=True)
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--looks", default="", help="사람 번호 목록 (기본 0..7)")
    ap.add_argument("--kinds", default="", help="차종 목록 (기본 전부)")
    ap.add_argument("--skip-people", action="store_true")
    ap.add_argument("--skip-cars", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    looks = [int(x) for x in parse_list(args.looks, [])] or DEFAULT_LOOKS
    kinds = parse_list(args.kinds, DEFAULT_KINDS)
    for k in kinds:
        if k not in KINDS:
            raise SystemExit(f"알 수 없는 차종: {k}")
    out = os.path.abspath(args.out_dir)
    work = os.path.abspath(args.work_root)
    if not args.dry_run:
        os.makedirs(out, exist_ok=True)
        os.makedirs(work, exist_ok=True)

    if not args.skip_people:
        for look in looks:
            print(f"== 사람 {look}", flush=True)
            make_person(look, args.art_dir, work, out, args.dry_run)
    if not args.skip_cars:
        for kind in kinds:
            print(f"== 차량 {kind}", flush=True)
            make_car(kind, args.art_dir, work, out, args.dry_run)
    print("done" if not args.dry_run else "dry-run: 실행하지 않았다", flush=True)


if __name__ == "__main__":
    main()
