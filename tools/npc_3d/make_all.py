# 사람 여러 명과 차종 여러 종의 GLB를 한 명령으로 만드는 진입점 (art 입력 -> assets/npc 출력)
"""NPC 에셋 일괄 생성.

입력 (art-dir, 읽기 전용):
  cutouts/people/look{N}_{front,back}.png    사람 N번 앞·뒤 컷아웃 (RGBA)
  vehicles/{kind}_{side,front,rear}.png      차종 옆·앞·뒤 사진 (34는 쓰지 않는다)
출력:
  out-dir/person_{N}.glb, person_{N}_far.glb  사람 (근거리·원거리 LOD)
  out-dir/car_{kind}.glb                      차량 근거리 (도색·유리·등화·하부 재질, 바퀴 노드)
  out-dir/car_{kind}_far.glb                  차량 원거리 (텍스처 한 장, 껍데기 760면)
차량 순서: build_car.py (근거리, 차체는 자르지 않고 덮개 아래로 누른다, 누른 뒤 닫힌 껍데기 npz를 저장) -> build_car_far.py (원거리).
  덮개 간격 배율: CAR_SPACING_SCALE (suv 1.2, bus 1.35). 차종은 CAR_WORKERS개씩 병렬로 빌드하고 차종마다 로그를 work-root/logs/car_<차종>.log에 쓴다.
작업 파일은 work-root 아래에 만든다 (TripoSR 원시 메시, 정리된 컷아웃, 텍스처, 보고서, 껍데기 npz).

예:
  python tools/npc_3d/make_all.py --art-dir C:/Users/cmy/bevy_garage/target/npc_art ^
      --work-root C:/Users/cmy/bevy_garage/target/npc_3d/work/all --out-dir assets/npc
  --dry-run 으로 실행 계획만 출력할 수 있다. --looks 0,1,2 와 --kinds sedan,suv 로 범위를 줄인다.
"""
import argparse
import concurrent.futures
import os
import shutil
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
CAR_WORKERS = 3                                   # 차종 동시 빌드 수 (PC를 다른 작업자와 나눠 쓰므로 3개까지)
NEAR_TRIS_MAX = 16000                              # 근거리 전체 삼각형 상한 (고유 메시 기준, 막 포함)
CAR_SPACING_SCALE = {"suv": 1.2, "bus": 1.35}    # 덮개 격자 간격 배율 (차종별 삼각형 수 조절). 나머지는 1.0
PERSON_BUILD = {                                 # 사람별 키 (m)와 build_person 추가 인자. 커밋된 assets/npc/person_N.glb를 구운 값
    0: {"height": 1.62, "extra": ["--web-top-y", "0.6"]},   # 다리 사이 가로 웹 면 제거
    1: {"height": 1.80, "extra": []},
    2: {"height": 1.74, "extra": ["--head-blend", "base"]},
    3: {"height": 1.64, "extra": ["--head-blend", "base"]},
    4: {"height": 1.78, "extra": ["--renorm-folded"]},      # 이마 줄 수정 (뒤 법선 재굽기)
    5: {"height": 1.58, "extra": []},
    6: {"height": 1.76, "extra": []},
    7: {"height": 1.66, "extra": []},
}


def run(cmd, dry, log=None):
    line = "$ " + " ".join(f'"{c}"' if " " in c else c for c in cmd)
    print(line, file=log or sys.stdout, flush=True)
    if not dry:
        subprocess.run(cmd, check=True, timeout=TRIPOSR_TIMEOUT, stdout=log, stderr=subprocess.STDOUT if log else None)


def refine_file(src, dst, dry):
    if dry:
        return
    img = np.asarray(Image.open(src).convert("RGBA")).astype(np.float64) / 255.0
    out, stats = refine(img)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    Image.fromarray(out, "RGBA").save(dst)
    print("  refined", dst, stats, flush=True)


def make_person(look, art, work, out, dry):
    cfg = PERSON_BUILD[look]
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
         "--work-dir", os.path.join(wdir, "build"), "--height", str(cfg["height"])] + cfg["extra"], dry)


def car_log(kind, work, dry):
    """차종 빌드 로그 파일 (병렬 빌드에서 출력이 섞이지 않게 차종마다 따로 쓴다). 실행 계획만이면 None."""
    if dry:
        return None
    logdir = os.path.join(work, "logs")
    os.makedirs(logdir, exist_ok=True)
    return open(os.path.join(logdir, f"car_{kind}.log"), "w", encoding="cp949", errors="replace")


def make_car(kind, art, work, out, shell_dir, dry):
    vdir = os.path.join(art, "vehicles")
    wdir = os.path.join(work, "vehicles", kind)
    base_dir = os.path.join(wdir, "base")
    base = os.path.join(base_dir, f"car_{kind}.glb")
    log = car_log(kind, work, dry)
    try:
        run([sys.executable, os.path.join(HERE, "build_car.py"), "--kind", kind,
             "--side", os.path.join(vdir, f"{kind}_side.png"),
             "--front", os.path.join(vdir, f"{kind}_front.png"),
             "--rear", os.path.join(vdir, f"{kind}_rear.png"),
             "--out", base, "--work-dir", wdir,
             "--spacing-scale", str(CAR_SPACING_SCALE.get(kind, 1.0))], dry, log)
        run([sys.executable, os.path.join(HERE, "build_car_far.py"), "--src-dir", base_dir, "--out-dir", out,
             "--shell-dir", shell_dir, "--kinds", kind], dry, log)
        if not dry:
            shutil.copyfile(base, os.path.join(out, f"car_{kind}.glb"))
            check_attributes([os.path.join(out, f"car_{kind}.glb"), os.path.join(out, f"car_{kind}_far.glb")],
                             near_max=NEAR_TRIS_MAX)
    finally:
        if log:
            log.close()


def check_attributes(paths, near_max=None):
    """GLB의 프리미티브마다 정점 속성 수가 같은지, 인덱스가 범위 안인지 본다 (다르면 게임에서 덩어리로 깨진다, 실패).
    뒤집힌 면 (감김 불일치, 법선 역방향)은 경고로 출력한다 (원거리 몸체에는 이전부터 있던 것이 있다)."""
    from build_car_far import attribute_counts
    from check_mesh import check_glb
    for path in paths:
        counts = attribute_counts(path)
        if len(counts) != 1:
            raise SystemExit(f"{path}: 프리미티브마다 정점 속성 수가 다르다 {counts}")
        total, issues = check_glb(path)
        hard = [i for i in issues if i[2].startswith(("속성", "인덱스"))]
        if hard:
            raise SystemExit(f"{path}: {hard}")
        if near_max is not None and path.endswith(".glb") and "_far" not in os.path.basename(path) and total > near_max:
            raise SystemExit(f"{path}: 근거리 삼각형 {total} > 상한 {near_max}")
        print(f"  속성 수 {counts[0]} 확인, 삼각형 {total}: {os.path.basename(path)}", flush=True)
        for mesh, i, pr in issues:
            print(f"  경고 {os.path.basename(path)} {mesh} 프리미티브 {i}: {pr}", flush=True)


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
    ap.add_argument("--shell-dir", default="", help="차종별 껍데기 npz가 있는 폴더 (기본: work-root/vehicles)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    looks = [int(x) for x in parse_list(args.looks, [])] or DEFAULT_LOOKS
    kinds = parse_list(args.kinds, DEFAULT_KINDS)
    for k in kinds:
        if k not in KINDS:
            raise SystemExit(f"알 수 없는 차종: {k}")
    out = os.path.abspath(args.out_dir)
    work = os.path.abspath(args.work_root)
    shell_dir = os.path.abspath(args.shell_dir) if args.shell_dir else os.path.join(work, "vehicles")
    if not args.dry_run:
        os.makedirs(out, exist_ok=True)
        os.makedirs(work, exist_ok=True)

    if not args.skip_people:
        for look in looks:
            print(f"== 사람 {look}", flush=True)
            make_person(look, args.art_dir, work, out, args.dry_run)
    if not args.skip_cars:
        failed = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=CAR_WORKERS) as pool:
            jobs = {pool.submit(make_car, kind, args.art_dir, work, out, shell_dir, args.dry_run): kind for kind in kinds}
            for job in concurrent.futures.as_completed(jobs):
                kind = jobs[job]
                try:
                    job.result()
                    print(f"== 차량 {kind} 완료 (로그: {os.path.join(work, 'logs', f'car_{kind}.log')})", flush=True)
                except (Exception, SystemExit) as exc:
                    failed.append(kind)
                    print(f"== 차량 {kind} 실패: {exc} (로그: {os.path.join(work, 'logs', f'car_{kind}.log')})", flush=True)
        if failed:
            raise SystemExit(f"실패한 차종: {failed}")
    print("done" if not args.dry_run else "dry-run: 실행하지 않았다", flush=True)


if __name__ == "__main__":
    main()
