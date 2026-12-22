"""TripoSR 실행 래퍼.

공식 저장소(VAST-AI-Research/TripoSR, 고정 커밋)의 코드를 그대로 import해서
잘라낸 RGBA PNG의 알파를 이용해 전경을 0.85 비율로 맞추고 1장 -> 메시로 변환한다.
(rembg는 설치하지 않으며, 입력의 알파를 그대로 사용한다.)

출력:
  <out-dir>/input_composited.png  모델에 실제로 들어간 RGB 입력
  <out-dir>/raw.ply               TripoSR 원시 메시(+정점 색), Y-up/+Z-front로 변환
  <out-dir>/raw.npz               vertices/faces/colors numpy
  <out-dir>/triposr_report.json   시간/VRAM/삼각형 수 기록
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
from PIL import Image


def _gpu_used_mib():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        line = r.stdout.strip().splitlines()[0]
        used, free = [int(x.strip()) for x in line.split(",")]
        return used, free
    except Exception:
        return None, None


class GpuMonitor(threading.Thread):
    """nvidia-smi로 시스템 전체 GPU 사용량을 폴링해 최대치를 기록한다."""

    def __init__(self, interval=0.25):
        super().__init__(daemon=True)
        self.interval = interval
        self.stop_evt = threading.Event()
        self.max_used = 0
        self.min_free = 10_000
        self.samples = []

    def run(self):
        while not self.stop_evt.is_set():
            used, free = _gpu_used_mib()
            if used is not None:
                self.max_used = max(self.max_used, used)
                self.min_free = min(self.min_free, free)
                self.samples.append((round(time.time(), 2), used, free))
            self.stop_evt.wait(self.interval)

    def stop(self):
        self.stop_evt.set()
        self.join(timeout=2)
        return self.max_used, self.min_free


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="잘라낸 RGBA PNG (알파 필수)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--triposr-dir", default="C:/Users/cmy/bevy_garage/target/npc_3d/TripoSR")
    ap.add_argument("--model-dir", default="C:/Users/cmy/bevy_garage/target/npc_3d/models/stabilityai_TripoSR")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk-size", type=int, default=8192)
    ap.add_argument("--mc-resolution", type=int, default=256)
    ap.add_argument("--threshold", type=float, default=25.0)
    ap.add_argument("--foreground-ratio", type=float, default=0.85)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    sys.path.insert(0, args.triposr_dir)

    import torch
    import trimesh
    from tsr.system import TSR
    from tsr.utils import resize_foreground

    report = {"label": args.label, "image": args.image, "args": vars(args)}

    # --- 입력 준비: 알파 사용, rembg 미사용 (공식 run.py의 --no-remove-bg 경로와 동일한 합성) ---
    t0 = time.time()
    img = Image.open(args.image).convert("RGBA")
    fg = resize_foreground(img, args.foreground_ratio)
    arr = np.asarray(fg).astype(np.float32) / 255.0
    comp = arr[..., :3] * arr[..., 3:4] + (1.0 - arr[..., 3:4]) * 0.5
    rgb = Image.fromarray((np.clip(comp, 0, 1) * 255.0 + 0.5).astype(np.uint8))
    rgb.save(os.path.join(args.out_dir, "input_composited.png"))
    report["input_rgb_size"] = list(rgb.size)
    report["input_prep_sec"] = round(time.time() - t0, 3)

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    report["device_resolved"] = device

    mon = GpuMonitor()
    mon.start()
    t_all = time.time()

    t = time.time()
    model = TSR.from_pretrained(args.model_dir, config_name="config.yaml", weight_name="model.ckpt")
    model.renderer.set_chunk_size(args.chunk_size)
    model.to(device)
    if device != "cpu":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    report["load_sec"] = round(time.time() - t, 3)

    t = time.time()
    with torch.no_grad():
        scene_codes = model([rgb], device=device)
    if device != "cpu":
        torch.cuda.synchronize()
    report["forward_sec"] = round(time.time() - t, 3)

    t = time.time()
    meshes = model.extract_mesh(
        scene_codes, True, resolution=args.mc_resolution, threshold=args.threshold
    )
    if device != "cpu":
        torch.cuda.synchronize()
    report["extract_sec"] = round(time.time() - t, 3)

    mesh = meshes[0]
    v = np.asarray(mesh.vertices, dtype=np.float32)
    f = np.asarray(mesh.faces, dtype=np.int32)
    raw_colors = None
    if hasattr(mesh, "visual") and hasattr(mesh.visual, "vertex_colors"):
        raw_colors = np.asarray(mesh.visual.vertex_colors)
    elif hasattr(mesh, "vertex_colors"):
        raw_colors = np.asarray(mesh.vertex_colors)
    c = raw_colors[:, :3].astype(np.float32) / 255.0 if raw_colors is not None else None

    # TripoSR 좌표계: +X = 정면(카메라 방향), +Y = 화면 오른쪽, +Z = 위.
    # 목표 좌표계: Y-up, 정면 +Z, +X = 정면에서 본 오른쪽.
    # (x_new, y_new, z_new) = (y_old, z_old, x_old)  -- 순환 치환이라 손잡이/법선 보존.
    v_new = np.stack([v[:, 1], v[:, 2], v[:, 0]], axis=-1).astype(np.float32)

    report["raw_vertices"] = int(len(v_new))
    report["raw_faces"] = int(len(f))
    report["raw_bbox_min"] = [float(x) for x in v_new.min(0)]
    report["raw_bbox_max"] = [float(x) for x in v_new.max(0)]
    report["mc_resolution"] = args.mc_resolution
    report["chunk_size"] = args.chunk_size

    np.savez(os.path.join(args.out_dir, "raw.npz"), vertices=v_new, faces=f,
             colors=c if c is not None else np.zeros((len(v_new), 3), np.float32))

    # PLY 저장 (정점 색 포함)
    try:
        vis = None
        if c is not None:
            vis = trimesh.visual.ColorVisuals(vertex_colors=(np.clip(c, 0, 1) * 255).astype(np.uint8))
        m2 = trimesh.Trimesh(vertices=v_new, faces=f, process=False, visual=vis)
        m2.export(os.path.join(args.out_dir, "raw.ply"))
    except Exception as e:  # pragma: no cover
        report["ply_error"] = repr(e)

    if device != "cpu":
        report["torch_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1)
        report["torch_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 1024 / 1024, 1)

    report["total_sec"] = round(time.time() - t_all, 2)
    max_used, min_free = mon.stop()
    report["gpu_system_max_used_mib"] = int(max_used)
    report["gpu_system_min_free_mib"] = int(min_free)
    report["gpu_monitor_samples"] = len(mon.samples)

    with open(os.path.join(args.out_dir, "triposr_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
