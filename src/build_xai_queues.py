"""Build the four XAI queues (frame-aligned Grad-CAM + attribution).

Run after the training phase: every task needs its checkpoints.  Both
configurations use twenty images per configuration (ten per class), which is
twice the subset used in the previous version of the study.  PDRAW is covered by
five fold models, so the twenty images are drawn as two per class *within each
fold*, and each image is scored by the model of the fold that did not see it.
"""
from __future__ import annotations

import json

from config import DATASETS, MODELS, RESULTS_DIR

QUEUE_DIR = RESULTS_DIR / "queues"
COST = {"resnet50": 4.0, "vgg16": 9.0, "efficientnet_b0": 1.2,
        "mobilenet_v3_large": 1.0}

tasks = []
for dtype in DATASETS:
    n = 2 if dtype.startswith("pdraw") else 10
    for model in MODELS:
        tasks.append({"name": f"xai__{dtype}__{model}",
                      "args": ["xai_benchmark.py", "--dtype", dtype, "--model",
                               model, "--seed", "42", "--n-per-class", str(n),
                               "--probes"],
                      "done": f"results/xai/stability_{dtype}__{model}__s42.csv",
                      "w": COST[model]})

queues = [[] for _ in range(4)]
loads = [0.0] * 4
for task in sorted(tasks, key=lambda t: -t["w"]):
    i = loads.index(min(loads))
    queues[i].append(task)
    loads[i] += task["w"]

for i, q in enumerate(queues, 1):
    (QUEUE_DIR / f"xai{i}.json").write_text(json.dumps(q, indent=1))
    print(f"xai{i}: {len(q)} tasks, weight {loads[i - 1]:.0f}")
