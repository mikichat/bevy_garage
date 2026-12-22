"""Generate NPC/vehicle raw images through the isolated ComfyUI HTTP API.

Reads jobs/prompts/seeds from a JSON file, fills the checked-in API workflow JSON,
submits via POST /prompt, downloads the resulting PNG, and records timing/VRAM.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import comfy_client as CC


def sanitize_filename_prefix(job_id: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", job_id).strip("_")
    return ("npc_" + s)[:100]


def load_template(kind: str) -> dict:
    name = "txt2img_zimage_turbo.api.json" if kind == "txt2img" else "img2img_zimage_turbo.api.json"
    return C.read_json(C.SCRIPT_DIR / "workflows" / name)


def build_workflow(job: dict, template: dict) -> dict:
    wf = copy.deepcopy(template)
    defaults = {
        "steps": 8, "cfg": 1.0, "sampler": "res_multistep", "scheduler": "simple",
        "shift": 3.0, "denoise": 1.0, "width": 1024, "height": 1024,
    }
    p = {**defaults, **{k: v for k, v in job.items() if v is not None}}

    # Nodes 1-3 are model loaders already pinned in the template.
    wf["4"]["inputs"]["text"] = p["prompt"]
    wf["7"]["inputs"]["shift"] = float(p["shift"])

    if job["workflow"] == "txt2img":
        wf["6"]["inputs"]["width"] = int(p["width"])
        wf["6"]["inputs"]["height"] = int(p["height"])
        wf["6"]["inputs"]["batch_size"] = 1
        wf["8"]["inputs"].update({
            "seed": int(p["seed"]), "steps": int(p["steps"]), "cfg": float(p["cfg"]),
            "sampler_name": p["sampler"], "scheduler": p["scheduler"],
            "denoise": float(p["denoise"]),
        })
        wf["10"]["inputs"]["filename_prefix"] = p["_prefix"]
    elif job["workflow"] == "img2img":
        wf["6"]["inputs"]["image"] = p["_input_name"]
        wf["9"]["inputs"].update({
            "seed": int(p["seed"]), "steps": int(p["steps"]), "cfg": float(p["cfg"]),
            "sampler_name": p["sampler"], "scheduler": p["scheduler"],
            "denoise": float(p["denoise"]),
        })
        wf["11"]["inputs"]["filename_prefix"] = p["_prefix"]
    else:
        raise ValueError(f"Unknown workflow: {job['workflow']}")
    return wf


def select_jobs(jobs: list[dict], only: list[str] | None):
    if not only:
        return jobs
    wanted = set()
    for item in only:
        wanted.update(x for x in item.split(",") if x)
    unknown = wanted - {j["id"] for j in jobs}
    if unknown:
        raise SystemExit(f"Unknown job ids: {sorted(unknown)}")
    return [j for j in jobs if j["id"] in wanted]


def run_job(job: dict, *, no_server: bool = False, timeout: float = 1200.0) -> dict:
    C.ensure_output_dirs()
    out_path = C.resolve_out(job["output"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prefix = sanitize_filename_prefix(job["id"])
    prepared = dict(job)
    prepared["_prefix"] = prefix

    if job["workflow"] == "img2img":
        src = C.resolve_out(job["source"])
        if not src.exists():
            raise FileNotFoundError(f"img2img source missing: {src}")
        input_name = prefix + "_src" + src.suffix.lower()
        dst_input = C.COMFY_INPUT / input_name
        shutil.copy2(src, dst_input)
        prepared["_input_name"] = input_name
    else:
        input_name = None

    wf = build_workflow(prepared, load_template(job["workflow"]))
    C.write_json(C.REPORT_DIR / "requests" / f"{prefix}.workflow.json", wf)

    baseline = CC.gpu_memory_used_mb()
    sampler = CC.GpuSampler(0.2)
    sampler.start(baseline)
    t0 = time.perf_counter()
    error = None
    item = None
    prompt_id = None
    try:
        prompt_id = CC.queue_prompt(wf, client_id="npc_art_client")
        item = CC.wait_for_history(prompt_id, timeout=timeout)
    except Exception as exc:
        error = exc
    finally:
        elapsed = time.perf_counter() - t0
        vram = sampler.stop()

    if error is not None:
        raise error

    C.write_json(C.REPORT_DIR / "payloads" / f"{prefix}.history.json", item)
    dl_dir = C.COMFY_TEMP / "downloads" / prefix
    if dl_dir.exists():
        shutil.rmtree(dl_dir)
    saved = CC.fetch_output_images(item, dl_dir)
    if not saved:
        raise RuntimeError(f"No output images found for {job['id']}: {item}")
    if len(saved) != 1:
        raise RuntimeError(f"Expected exactly 1 output image for {job['id']}, got {len(saved)}")
    if out_path.exists():
        out_path.unlink()
    shutil.copy2(saved[0], out_path)
    shutil.rmtree(dl_dir, ignore_errors=True)

    wf_meta = {
        "id": job["id"],
        "workflow": job["workflow"],
        "seed": job.get("seed"),
        "width": job.get("width"),
        "height": job.get("height"),
        "steps": job.get("steps", 8),
        "cfg": job.get("cfg", 1.0),
        "sampler": job.get("sampler", "res_multistep"),
        "scheduler": job.get("scheduler", "simple"),
        "shift": job.get("shift", 3.0),
        "denoise": job.get("denoise"),
        "source": job.get("source"),
        "input_copy": input_name,
        "prompt": job.get("prompt"),
        "notes": job.get("notes"),
        "group": job.get("group"),
        "output": C.rel_to_out(out_path),
        "bytes": out_path.stat().st_size,
        "sha256": C.sha256_file(out_path),
        "elapsed_s": round(elapsed, 3),
        "vram_baseline_mb": vram["baseline_mb"],
        "vram_peak_mb": vram["peak_mb"],
        "vram_delta_mb": vram["delta_mb"],
        "vram_samples": vram["samples"],
        "prompt_id": prompt_id,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    # Merge metrics.jsonl and generation_log.json.
    with open(C.REPORT_DIR / "metrics.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(wf_meta, ensure_ascii=False) + "\n")
    log_path = C.REPORT_DIR / "generation_log.json"
    log = C.read_json(log_path) if log_path.exists() else {}
    log[job["id"]] = wf_meta
    C.write_json(log_path, log)

    print(json.dumps({
        "id": job["id"], "saved": str(out_path), "bytes": wf_meta["bytes"],
        "elapsed_s": wf_meta["elapsed_s"], "vram_baseline_mb": wf_meta["vram_baseline_mb"],
        "vram_peak_mb": wf_meta["vram_peak_mb"], "vram_delta_mb": wf_meta["vram_delta_mb"],
        "seed": wf_meta["seed"],
    }, ensure_ascii=False), flush=True)
    return wf_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default=str(C.SCRIPT_DIR / "jobs.json"))
    ap.add_argument("--only", nargs="+", help="Job id(s), comma-separated or space-separated")
    ap.add_argument("--force", action="store_true", help="Regenerate even if output exists")
    ap.add_argument("--no-server", action="store_true", help="Do not start server; require it running")
    ap.add_argument("--timeout", type=float, default=1200.0)
    args = ap.parse_args()

    spec = C.read_json(args.jobs)
    jobs = select_jobs(spec["jobs"], args.only)
    C.ensure_output_dirs()
    todo = []
    for job in jobs:
        out = C.resolve_out(job["output"])
        if out.exists() and not args.force:
            print(f"skip existing {job['id']} -> {out}", flush=True)
        else:
            todo.append(job)
    if not todo:
        return

    if args.no_server:
        stats = CC.system_stats(timeout=2.0)
        if not stats or not CC.server_is_ours(stats):
            raise SystemExit(f"--no-server given, but the isolated server at {C.BASE_URL} is not running.")
    with CC.ensure_server() as (started, proc):
        for i, job in enumerate(todo):
            print(f"[{i + 1}/{len(todo)}] {job['id']} ({job['workflow']}) ...", flush=True)
            run_job(job, timeout=args.timeout)


if __name__ == "__main__":
    main()
