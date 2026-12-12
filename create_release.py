"""Create the GitHub release for version 2 of PD-RobustBench.

Uses the credential that Git's credential manager already holds for github.com,
so no token is stored in the repository or passed on the command line.

Run:  python create_release.py [tag] [release-name]
"""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.error
import urllib.request

OWNER, REPO = "RamtinTorik", "PD-RobustBench"
API = "https://api.github.com"


def token() -> str:
    out = subprocess.run(
        ["git", "credential", "fill"],
        input="protocol=https\nhost=github.com\n\n",
        capture_output=True, text=True, check=True,
    ).stdout
    for line in out.splitlines():
        if line.startswith("password="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("no credential found for github.com")


def call(method: str, path: str, tok: str, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        API + path, data=data, method=method,
        headers={
            "Authorization": f"Bearer {tok}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
            "User-Agent": "PD-RobustBench-release",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "{}")


BODY = """Second version of the code accompanying the manuscript
*PD-RobustBench: a frame-aligned robustness and explainability benchmark for
Parkinson's disease screening from hand-drawn images*.

This release contains everything needed to regenerate every number and figure
in the revised manuscript without retraining:

- `src/` - training, corruption, Grad-CAM, analysis and figure scripts
- `results/tables/` - all twelve analysis tables, the facts file used to fill
  the manuscript, and the per-image predicted probabilities behind them
- `results/figures/` - the seven figures at 300 dpi

**What changed in this revision**

- Subject-leakage audit of the released PDRAW split; PDRAW is re-evaluated
  with subject-wise five-fold cross-validation and out-of-fold pooling.
- Corruption suite rebuilt: 18 families at five monotonic severities
  (90 conditions) plus two probes, each quantified by PSNR, SSIM and relative
  ink mass, with monotonicity asserted in code.
- Frame-aligned Grad-CAM: corrupted maps are inverse-warped into the clean
  reference frame before comparison, and the analysis reports where the
  evidence sits rather than only that it is stable.
- PRS-P replaces the previous relative composite: absolute, bounded, reported
  with subject-level cluster bootstrap intervals; rank stability under 2000
  Dirichlet weight draws; paired cluster bootstrap with Holm correction.
- Threshold-free ROC-AUC added for every family and configuration, so the
  ranking and the model comparisons can be re-checked without depending on the
  validation threshold.

**Reproducibility**

`python src/make_tables.py` regenerates every table and the facts file from the
stored `.npz` predictions; re-running it reproduces `facts.md` byte for byte.
`python tests/test_invariants.py` runs the six invariant checks.
"""


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "v2"
    name = sys.argv[2] if len(sys.argv) > 2 else "version 2"
    tok = token()

    status, me = call("GET", "/user", tok)
    print(f"authenticated as {me.get('login')} ({status})")

    status, rel = call("GET", f"/repos/{OWNER}/{REPO}/releases/tags/{tag}", tok)
    if status == 200:
        print(f"release for tag {tag} already exists: {rel.get('html_url')}")
        return
    if status not in (404,):
        print(f"unexpected status {status}: {rel.get('message')}")
        return

    status, out = call("POST", f"/repos/{OWNER}/{REPO}/releases", tok, {
        "tag_name": tag,
        "target_commitish": "main",
        "name": name,
        "body": BODY,
        "draft": False,
        "prerelease": False,
    })
    if status in (200, 201):
        print(f"created release '{name}' on tag {tag}")
        print(out.get("html_url"))
    else:
        print(f"failed ({status}): {out.get('message')}")
        for k, v in (out.get("errors") or [{}])[0].items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
