"""Build the augmentation-control benchmark queue (full 90-condition suite)."""
import json
from pathlib import Path

from config import RESULTS_DIR

QUEUE_DIR = RESULTS_DIR / "queues"
COST = {"resnet50": 4.0, "vgg16": 9.0, "efficientnet_b0": 1.2,
        "mobilenet_v3_large": 1.0}

tasks = []
for dtype in ("pdraw_spiral", "handpd_spiral"):
    for model in ("resnet50", "efficientnet_b0", "mobilenet_v3_large"):
        tasks.append({
            "name": f"benchaugfull__{dtype}__{model}",
            "args": ["run_benchmark.py", "--dtype", dtype, "--model", model,
                     "--seed", "42", "--arm", "aug"],
            "done": f"results/bench/{dtype}__{model}__s42__aug.csv",
            "w": COST[model],
        })

tasks.sort(key=lambda t: -t["w"])
for i, task in enumerate(tasks):
    q = QUEUE_DIR / f"aug{i % 2 + 1}.json"
    existing = json.loads(q.read_text()) if q.exists() else []
    q.write_text(json.dumps(existing + [task], indent=1))

print(f"{len(tasks)} augmentation tasks written to aug1.json / aug2.json")
