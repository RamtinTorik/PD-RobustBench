"""Build two-phase, four-worker queues.

Phase 1 (train) and phase 2 (bench) are separated because a benchmark task can
only run after its checkpoint exists; putting both phases in one queue forces
whole (dataset, backbone) chains onto a single worker and leaves the others idle
when one backbone (VGG16) dominates the cost.

    python build_queues.py     # writes results/queues/{train,bench}1..4.json
"""
from __future__ import annotations

import json

from config import MODELS, SEEDS, PDRAW_FOLDS, RESULTS_DIR

QUEUE_DIR = RESULTS_DIR / "queues"
QUEUE_DIR.mkdir(parents=True, exist_ok=True)

PDRAW = ["pdraw_spiral", "pdraw_wave"]
HANDPD = ["handpd_spiral", "handpd_meander"]
COST = {"resnet50": 4.0, "vgg16": 9.0, "efficientnet_b0": 1.2,
        "mobilenet_v3_large": 1.0}


def ckpt(dtype, model, seed, fold, arm="base"):
    parts = [dtype, model]
    if fold is not None:
        parts.append(f"f{fold}")
    parts.append(f"s{seed}")
    if arm != "base":
        parts.append(arm)
    return "checkpoints/" + "__".join(parts) + ".pt"


def bench_out(dtype, model, seed, arm="base"):
    return f"results/bench/{dtype}__{model}__s{seed}__{arm}.csv"


train_tasks, bench_tasks = [], []

# PDRAW: subject-wise folds, canonical seed, full suite
for dtype in PDRAW:
    for model in MODELS:
        for f in range(PDRAW_FOLDS):
            train_tasks.append({"name": f"train__{dtype}__{model}__f{f}",
                                "args": ["train.py", "--dtype", dtype, "--model",
                                         model, "--fold", str(f), "--seed", "42"],
                                "done": ckpt(dtype, model, 42, f),
                                "w": COST[model] * 0.5})
        bench_tasks.append({"name": f"bench__{dtype}__{model}__s42",
                            "args": ["run_benchmark.py", "--dtype", dtype, "--model",
                                     model, "--seed", "42", "--probes"],
                            "done": bench_out(dtype, model, 42),
                            "w": COST[model] * 3})

# HandPD: three seeds; full suite at seed 42, core suite at 43/44
for dtype in HANDPD:
    for model in MODELS:
        for seed in SEEDS:
            train_tasks.append({"name": f"train__{dtype}__{model}__s{seed}",
                                "args": ["train.py", "--dtype", dtype, "--model",
                                         model, "--seed", str(seed)],
                                "done": ckpt(dtype, model, seed, None),
                                "w": COST[model]})
        bench_tasks.append({"name": f"bench__{dtype}__{model}__s42",
                            "args": ["run_benchmark.py", "--dtype", dtype, "--model",
                                     model, "--seed", "42", "--probes"],
                            "done": bench_out(dtype, model, 42),
                            "w": COST[model] * 3})
        for seed in (43, 44):
            bench_tasks.append({"name": f"bench__{dtype}__{model}__s{seed}",
                                "args": ["run_benchmark.py", "--dtype", dtype,
                                         "--model", model, "--seed", str(seed),
                                         "--suite", "core"],
                                "done": bench_out(dtype, model, seed),
                                "w": COST[model] * 1.4})

# augmentation control arm (three backbones, canonical seed)
for dtype in ("pdraw_spiral", "handpd_spiral"):
    for model in MODELS:
        if model == "vgg16":
            continue
        fold = 0 if dtype.startswith("pdraw") else None
        targs = ["train.py", "--dtype", dtype, "--model", model, "--arm", "aug",
                 "--seed", "42"]
        if fold is not None:
            targs += ["--fold", str(fold)]
        train_tasks.append({"name": f"trainaug__{dtype}__{model}", "args": targs,
                            "done": ckpt(dtype, model, 42, fold, "aug"),
                            "w": COST[model] * 2.5})
        bench_tasks.append({"name": f"benchaug__{dtype}__{model}",
                            "args": ["run_benchmark.py", "--dtype", dtype, "--model",
                                     model, "--seed", "42", "--arm", "aug"],
                            "done": bench_out(dtype, model, 42, "aug"),
                            "w": COST[model] * 1.4})


def partition(tasks, n=4):
    queues = [[] for _ in range(n)]
    loads = [0.0] * n
    for task in sorted(tasks, key=lambda t: -t["w"]):
        i = loads.index(min(loads))
        queues[i].append(task)
        loads[i] += task["w"]
    return queues, loads


for phase, tasks in (("train", train_tasks), ("bench", bench_tasks)):
    queues, loads = partition(tasks)
    for i, q in enumerate(queues, 1):
        (QUEUE_DIR / f"{phase}{i}.json").write_text(json.dumps(q, indent=1))
        print(f"{phase}{i}: {len(q):3d} tasks, weight {loads[i - 1]:.0f}")
print(f"total: {len(train_tasks)} train, {len(bench_tasks)} bench tasks")
