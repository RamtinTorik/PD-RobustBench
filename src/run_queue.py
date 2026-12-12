"""Queue driver: runs a list of pipeline tasks sequentially, skipping finished ones.

The full v2.0 experiment set is embarrassingly parallel over
(dataset, backbone, seed, fold).  This driver takes a JSON task list, executes
each task with the current interpreter, and skips a task when its output file
already exists, so an interrupted run can simply be restarted.

    python run_queue.py results/queues/q1.json --threads 2
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from config import PROJECT_ROOT, RESULTS_DIR

LOG_DIR = RESULTS_DIR / "logs"


def run(task: dict, threads: int) -> None:
    cmd = [sys.executable] + task["args"] + ["--threads", str(threads)]
    t0 = time.time()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_DIR / (task["name"] + ".log")
    with open(log, "w") as fh:
        fh.write(" ".join(cmd) + "\n")
        fh.flush()
        p = subprocess.run(cmd, cwd=str(PROJECT_ROOT / "src"),
                           stdout=fh, stderr=subprocess.STDOUT)
    status = "ok" if p.returncode == 0 else f"FAIL({p.returncode})"
    print(f"[queue] {task['name']}: {status} in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("queue")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    tasks = json.loads(Path(args.queue).read_text())
    print(f"[queue] {args.queue}: {len(tasks)} tasks", flush=True)
    for i, task in enumerate(tasks, 1):
        done = task.get("done")
        if done and (PROJECT_ROOT / done).exists():
            print(f"[queue] {i}/{len(tasks)} skip {task['name']}", flush=True)
            continue
        print(f"[queue] {i}/{len(tasks)} run {task['name']}", flush=True)
        run(task, args.threads)
    print("[queue] finished", flush=True)


if __name__ == "__main__":
    main()
