"""HTTP-only ComfyUI client and isolated server lifecycle for NPC art generation.

Only controls a server whose /system_stats argv matches our isolated base directory
and port. Never writes to the user's ComfyUI install or model folders.
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def http_json(method: str, path: str, body=None, timeout: float = 30.0):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(C.BASE_URL + path, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw.decode("utf-8")) if raw else None


def http_bytes(path: str, timeout: float = 60.0) -> bytes:
    with urllib.request.urlopen(C.BASE_URL + path, timeout=timeout) as resp:
        return resp.read()


def system_stats(timeout: float = 5.0):
    try:
        return http_json("GET", "/system_stats", timeout=timeout)
    except Exception:
        return None


def server_is_ours(stats=None) -> bool:
    stats = stats or system_stats()
    if not stats:
        return False
    argv = stats.get("system", {}).get("argv", []) or []
    try:
        base_idx = argv.index("--base-directory")
        port_idx = argv.index("--port")
    except ValueError:
        return False
    base = os.path.normcase(os.path.normpath(argv[base_idx + 1]))
    expected = os.path.normcase(os.path.normpath(str(C.COMFY_BASE)))
    return base == expected and str(argv[port_idx + 1]) == str(C.PORT)


def start_server(wait_s: float = 180.0) -> subprocess.Popen:
    """Start an isolated ComfyUI process and wait until its HTTP API responds."""
    C.ensure_output_dirs()
    existing = system_stats(timeout=2.0)
    if existing is not None:
        if server_is_ours(existing):
            raise RuntimeError("Isolated NPC art server is already running; reuse it instead.")
        raise RuntimeError(f"Port {C.PORT} is already serving a different ComfyUI instance; refusing to touch it.")

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["COMFYUI_DISABLE_PRODUCT_TIPS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    args = [
        str(C.COMFY_PYTHON), "main.py",
        "--base-directory", str(C.COMFY_BASE),
        "--listen", C.HOST,
        "--port", str(C.PORT),
        "--extra-model-paths-config", str(C.EXTRA_MODEL_PATHS),
        "--output-directory", str(C.COMFY_OUTPUT),
        "--temp-directory", str(C.COMFY_TEMP),
        "--input-directory", str(C.COMFY_INPUT),
        "--user-directory", str(C.COMFY_USER),
        "--preview-method", "none",
        "--disable-auto-launch",
        "--disable-all-custom-nodes",
        "--offline",
        "--disable-assets",
        "--max-concurrent-workflows", "1",
    ]
    stdout = open(C.COMFY_STDOUT, "wb")
    stderr = open(C.COMFY_STDERR, "wb")
    creationflags = 0
    if os.name == "nt":
        creationflags = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    proc = subprocess.Popen(
        args, cwd=str(C.COMFY_APP), env=env,
        stdout=stdout, stderr=stderr, stdin=subprocess.DEVNULL,
        creationflags=creationflags,
    )
    C.COMFY_PID.write_text(str(proc.pid), encoding="utf-8")
    deadline = time.time() + wait_s
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = C.COMFY_STDERR.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"ComfyUI exited early (code {proc.returncode}).\n{tail}")
        if system_stats(timeout=2.0):
            if server_is_ours():
                return proc
        time.sleep(1.0)
    raise RuntimeError(f"ComfyUI did not become ready within {wait_s}s; see {C.COMFY_STDERR}")


def stop_server_pid(pid: int | None = None) -> bool:
    """Stop only the isolated server recorded in server.pid, after verifying argv."""
    C.ensure_output_dirs()
    if not server_is_ours():
        return False
    if pid is None:
        try:
            pid = int(C.COMFY_PID.read_text(encoding="utf-8").strip())
        except Exception:
            return False
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        else:
            os.kill(pid, 15)
    except Exception:
        return False
    for _ in range(40):
        if system_stats(timeout=1.0) is None:
            return True
        time.sleep(0.5)
    return False


@contextlib.contextmanager
def ensure_server():
    """Yield (started_by_us, proc). Reuses our already-running isolated server."""
    C.ensure_output_dirs()
    stats = system_stats(timeout=2.0)
    if stats is not None:
        if not server_is_ours(stats):
            raise RuntimeError(f"Port {C.PORT} is serving a different process; refusing to use it.")
        yield False, None
        return
    proc = start_server()
    try:
        yield True, proc
    finally:
        pid = proc.pid
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        # Ensure children (none expected) do not linger on our port.
        if system_stats(timeout=1.0) is not None:
            stop_server_pid(pid)


def queue_prompt(workflow: dict, client_id: str | None = None) -> str:
    client_id = client_id or uuid.uuid4().hex
    resp = http_json("POST", "/prompt", {"prompt": workflow, "client_id": client_id})
    if resp.get("node_errors"):
        raise RuntimeError(f"ComfyUI node errors: {json.dumps(resp['node_errors'], ensure_ascii=False)}")
    if not resp.get("prompt_id"):
        raise RuntimeError(f"ComfyUI did not return prompt_id: {resp}")
    return resp["prompt_id"]


def wait_for_history(prompt_id: str, timeout: float = 600.0, poll: float = 0.35):
    deadline = time.time() + timeout
    last_status = None
    while time.time() < deadline:
        hist = http_json("GET", f"/history/{prompt_id}", timeout=10.0)
        if prompt_id in hist:
            item = hist[prompt_id]
            status = item.get("status", {})
            last_status = status
            if status.get("status_str") == "error":
                raise RuntimeError("ComfyUI execution error: " + json.dumps(status, ensure_ascii=False, default=str))
            if status.get("completed", True) and item.get("outputs"):
                return item
        time.sleep(poll)
    raise TimeoutError(f"Timed out waiting for prompt {prompt_id}; last status={last_status}")


def fetch_output_images(item: dict, save_dir: Path) -> list[Path]:
    """Download every SaveImage output from a history item via /view."""
    paths = []
    for node_id, out in item.get("outputs", {}).items():
        for img in out.get("images", []):
            if img.get("type") != "output":
                continue
            query = urllib.parse.urlencode({
                "filename": img["filename"],
                "subfolder": img.get("subfolder", ""),
                "type": img["type"],
            })
            data = http_bytes("/view?" + query)
            save_dir.mkdir(parents=True, exist_ok=True)
            dest = save_dir / Path(img["filename"]).name
            dest.write_bytes(data)
            paths.append(dest)
    return paths


class GpuSampler:
    """Sample total GPU memory in use with nvidia-smi while a job runs."""

    def __init__(self, interval: float = 0.2):
        self.interval = interval
        self.samples: list[int] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def _sample_once(self) -> int | None:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=3, check=True,
            ).stdout.strip().splitlines()[0]
            return int(float(out.strip()))
        except Exception:
            return None

    def _run(self):
        while not self._stop.is_set():
            v = self._sample_once()
            if v is not None:
                with self._lock:
                    self.samples.append(v)
            self._stop.wait(self.interval)

    def start(self, baseline_mb: int | None = None):
        self.samples = []
        if baseline_mb is not None:
            self.samples.append(baseline_mb)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        v = self._sample_once()
        if v is not None:
            self.samples.append(v)
        if not self.samples:
            return {"baseline_mb": None, "peak_mb": None, "delta_mb": None, "samples": 0}
        return {
            "baseline_mb": self.samples[0],
            "peak_mb": max(self.samples),
            "delta_mb": max(self.samples) - self.samples[0],
            "samples": len(self.samples),
        }


def gpu_memory_used_mb() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=True,
        ).stdout.strip().splitlines()[0]
        return int(float(out.strip()))
    except Exception:
        return None


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Manage the isolated NPC art ComfyUI server")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve")
    sub.add_parser("stop")
    sub.add_parser("status")
    args = ap.parse_args()
    C.ensure_output_dirs()
    if args.cmd == "serve":
        stats = system_stats(timeout=2.0)
        if stats and server_is_ours(stats):
            print(f"already running on {C.BASE_URL}")
        else:
            proc = start_server()
            print(f"started pid={proc.pid} on {C.BASE_URL}")
    elif args.cmd == "stop":
        print("stopped" if stop_server_pid() else "not running (or not ours)")
    elif args.cmd == "status":
        stats = system_stats(timeout=2.0)
        print(json.dumps({"up": bool(stats), "ours": server_is_ours(stats) if stats else False,
                          "url": C.BASE_URL}, ensure_ascii=False))


if __name__ == "__main__":
    main()
