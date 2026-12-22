"""Shared paths and small helpers for the NPC art pipeline."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = SCRIPT_DIR.parents[1]
# Generated assets deliberately stay in the main checkout target folder, not the worktree.
OUT_ROOT = Path("C:/Users/cmy/bevy_garage/target/npc_art")

COMFY_ROOT = Path("C:/ComfyUI/ComfyUI_windows_portable")
COMFY_APP = COMFY_ROOT / "ComfyUI"
COMFY_PYTHON = COMFY_ROOT / "python_embeded" / "python.exe"

COMFY_BASE = OUT_ROOT / "comfyui"
COMFY_INPUT = COMFY_BASE / "input"
COMFY_OUTPUT = COMFY_BASE / "output"
COMFY_TEMP = COMFY_BASE / "temp"
COMFY_USER = COMFY_BASE / "user"
COMFY_PID = COMFY_BASE / "server.pid"
COMFY_STDOUT = COMFY_BASE / "server.stdout.log"
COMFY_STDERR = COMFY_BASE / "server.stderr.log"
EXTRA_MODEL_PATHS = SCRIPT_DIR / "extra_model_paths.yaml"

RAW_DIR = OUT_ROOT / "raw"
CUTOUT_DIR = OUT_ROOT / "cutouts"
SHEET_DIR = OUT_ROOT / "sheets"
REPORT_DIR = OUT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
(REPORT_DIR / "requests").mkdir(parents=True, exist_ok=True)
(REPORT_DIR / "payloads").mkdir(parents=True, exist_ok=True)

HOST = "127.0.0.1"
PORT = 8199
BASE_URL = f"http://{HOST}:{PORT}"


def ensure_output_dirs() -> None:
    for d in (
        COMFY_INPUT, COMFY_OUTPUT, COMFY_TEMP, COMFY_USER,
        RAW_DIR / "people", RAW_DIR / "vehicles",
        CUTOUT_DIR / "people", CUTOUT_DIR / "vehicles",
        SHEET_DIR, REPORT_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel_to_out(path: Path) -> str:
    return Path(path).resolve().relative_to(OUT_ROOT.resolve()).as_posix()


def resolve_out(rel: str | Path) -> Path:
    return (OUT_ROOT / rel).resolve()
