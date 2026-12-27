"""Run every setting on all photos, one at a time, in memory-safe chunks.

Usage: python -m scripts.sweep
Each chunk is a fresh `scripts.run_all` process that handles CHUNK photos and exits, so memory
cannot pile up. A watchdog stops a chunk when free system RAM falls below MIN_FREE_GB; the
chunk resumes afterwards. A setting that fails twice in a row without finishing a single photo
(out of GPU or system memory) is marked too big and skipped. Log: runs/sweep.log
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

CONFIGS = [  # name, lite VLM, product detector input size
    ("2b_416", "Qwen/Qwen3-VL-2B-Instruct", "416"),
    ("2b_640", "Qwen/Qwen3-VL-2B-Instruct", "640"),
]
CHUNK = 25
MIN_FREE_GB = 1.0
TOTAL = 180
LOG = Path("runs/sweep.log")


def log(text):
    line = f"{time.strftime('%H:%M:%S')} {text}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as file:
        file.write(line + "\n")


def done_count(name):
    path = Path("runs") / name / "predictions.jsonl"
    return len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0


def run_chunk(name, model, size):
    """Returns (status, peak child RAM GB, lowest free system RAM GB, last error line)."""
    env = {**os.environ, "LITE_MODEL": model, "PRODUCT_IMGSZ": size, "PYTHONIOENCODING": "utf-8"}
    output = Path("runs") / name / "chunk.log"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as sink:  # a file, so a full pipe cannot block the child
        child = subprocess.Popen([sys.executable, "-m", "scripts.run_all", name, "--limit", str(CHUNK)],
                                 env=env, stdout=sink, stderr=subprocess.STDOUT)
    proc = psutil.Process(child.pid)
    peak, lowest, last_error = 0.0, 99.0, ""
    while child.poll() is None:
        time.sleep(3)
        try:
            rss = sum(p.memory_info().rss for p in [proc, *proc.children(recursive=True)]) / 1e9
        except psutil.Error:
            rss = 0.0
        free = psutil.virtual_memory().available / 1e9
        peak, lowest = max(peak, rss), min(lowest, free)
        if free < MIN_FREE_GB:
            child.kill()
            child.wait()
            return "low-memory", peak, lowest, f"free RAM {free:.2f} GB"
    lines = output.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in lines:
        if "Error" in line or "Traceback" in line:
            last_error = line.strip()
    status = "ok" if child.returncode == 0 else f"exit {child.returncode}"
    if any("OutOfMemoryError" in l or "CUDA out of memory" in l for l in lines):
        status = "gpu-oom"
    return status, peak, lowest, last_error


def main():
    LOG.parent.mkdir(exist_ok=True)
    summary = {}
    for name, model, size in CONFIGS:
        log(f"=== {name}: {model}, product size {size}, {done_count(name)}/{TOTAL} already done")
        failures, start = 0, time.perf_counter()
        while done_count(name) < TOTAL:
            before = done_count(name)
            status, peak, lowest, error = run_chunk(name, model, size)
            after = done_count(name)
            log(f"{name}: chunk {status}, {before}->{after}/{TOTAL}, child peak {peak:.1f} GB RAM, "
                f"lowest free {lowest:.1f} GB {error}")
            if after > before:
                failures = 0
                continue
            failures += 1
            if failures >= 2:
                log(f"{name}: TOO BIG for this machine ({status}); skipping to the next setting")
                summary[name] = f"skipped: {status}"
                break
            time.sleep(20)  # let memory settle, then retry once
        else:
            summary[name] = f"done in {(time.perf_counter() - start) / 60:.0f} min"
        log(f"=== {name}: {summary[name]}")
    (Path("runs") / "sweep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"ALL DONE {summary}")


if __name__ == "__main__":
    main()
