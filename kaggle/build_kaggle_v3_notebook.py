"""Deterministic packager that builds kaggle/SmartBuildings_v3_Train.ipynb.

Embeds the exact local v3 policy + Kaggle v3 training pipeline + offline loader:
  - smart_buildings/policies/residual_physics_v3.py
  - kaggle/train_v3_kaggle.py
  - submissions/kaggle_submit_v3_loader.py
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
V3_POLICY_SRC = REPO_ROOT / "smart_buildings" / "policies" / "residual_physics_v3.py"
V3_TRAIN_SRC = REPO_ROOT / "kaggle" / "train_v3_kaggle.py"
V3_LOADER_SRC = REPO_ROOT / "submissions" / "kaggle_submit_v3_loader.py"
OUT_NOTEBOOK = REPO_ROOT / "kaggle" / "SmartBuildings_v3_Train.ipynb"


def _lines(text: str) -> list[str]:
    raw = text.splitlines(keepends=True)
    return raw if raw else [""]


def _md_cell(cell_id: str, text: str) -> dict[str, Any]:
    return {
        "id": cell_id,
        "cell_type": "markdown",
        "metadata": {},
        "source": _lines(text.strip() + "\n"),
    }


def _code_cell(cell_id: str, code: str) -> dict[str, Any]:
    return {
        "id": cell_id,
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(code.strip() + "\n"),
    }


def _b64_bytes(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def build_notebook() -> dict[str, Any]:
    for req in (V3_POLICY_SRC, V3_TRAIN_SRC, V3_LOADER_SRC):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required source file: {req}")

    b64_policy = _b64_bytes(V3_POLICY_SRC)
    b64_train = _b64_bytes(V3_TRAIN_SRC)
    b64_loader = _b64_bytes(V3_LOADER_SRC)

    cell_md = _md_cell(
        "sb-v3-intro",
        """# Smart Buildings 2026 — Exact Kaggle Port of v3 2-Stage ML Training (`ResidualPhysicsRLSPolicy`)

This notebook ports the exact local **v3** 2-stage ML pipeline (`train_v3_forecaster.py` + `train_v3_residual_rl.py`) directly onto Kaggle compute:

1. **Kaggle Settings (Before Running):**
   - **Internet:** `ON` (used once to clone the competition starter-kit).
   - **Accelerator:** `None` (CPU 4-core / 30 GB RAM — **uses zero GPU quota**, up to 12 hours per commit).
   - Click **Save & Run All (Commit)** to persist outputs (`v3_forecaster.json`, `v3_policy_params.json`, `kaggle_submit_v3_baked.py`, `v3_training_curves.png`).

2. **Two Ways to Submit After Training Finishes (Submission Notebook: `Internet = OFF`, `Accelerator = None`):**
   - **Option A (Loader + Attached Output):** Add this notebook's Output as Data Input (`+ Add Input` -> `Your Work` -> this notebook), paste `submissions/kaggle_submit_v3_loader.py` into your Submission Notebook, and submit.
   - **Option B (Standalone Single File):** Copy `/kaggle/working/kaggle_submit_v3_baked.py` (which has newly trained Stage-A & Stage-B weights embedded) and submit directly.""",
    )

    cell_1_cfg = _code_cell(
        "sb-v3-config",
        """# === Cell 1: Exact v3 Kaggle Training Config ===
WORKERS = 4
STAGE_A_STEPS = 576       # Exact local v3 value (48h)
RL_STEPS = 480            # Exact local v3 value (Sun 06:00 -> Mon 22:00)
MAX_RL_EVALS = 120        # Set 28 for exact local v3 repro; 120 lets Powell sweep all 12 params on Kaggle!
MAX_STAGE_B_MINUTES = 90  # Hard safety cap
RUN_CHECK2_EVAL = True
CHECK2_STEPS = 576        # Set 1440 for full 5-day Check-2 benchmark""",
    )

    cell_2_setup = _code_cell(
        "sb-v3-setup",
        """# === Cell 2: Clone Starter Kit to /tmp (keep /kaggle/working clean) & Inspect Hardware ===
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Clean any leftover heavy directories inside /kaggle/working from earlier persistent sessions
for _old_name in ("starter-kit", "src", "cache", "generated_data", "checkpoints"):
    shutil.rmtree(Path("/kaggle/working") / _old_name, ignore_errors=True)

WORK_DIR = Path("/tmp/sb_work")
WORK_DIR.mkdir(parents=True, exist_ok=True)
STARTER_DIR = WORK_DIR / "starter-kit"
if not STARTER_DIR.exists():
    print("Cloning smart-buildings-2026/starter-kit -> /tmp/sb_work/starter-kit...")
    subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "https://github.com/smart-buildings-2026/starter-kit.git",
            str(STARTER_DIR),
        ],
        check=True,
    )
else:
    print(f"Using existing starter-kit at {STARTER_DIR}")

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(STARTER_DIR)],
    check=True,
)

import numpy as np
import numba
import scipy
import sklearn

ram_gb = "unknown"
meminfo = Path("/proc/meminfo")
if meminfo.exists():
    for line in meminfo.read_text().splitlines():
        if line.startswith("MemTotal:"):
            kb = int(line.split()[1])
            ram_gb = f"{kb / (1024 ** 2):.1f} GB"
            break

print(f"Python   : {sys.version.split()[0]}")
print(f"CPUs     : {os.cpu_count()} | RAM: {ram_gb}")
print(f"Packages : numpy={np.__version__}, numba={numba.__version__}, scipy={scipy.__version__}, sklearn={sklearn.__version__}")""",
    )

    cell_3_materialize = _code_cell(
        "sb-v3-materialize",
        f"""# === Cell 3: Materialize Exact v3 Policy, Kaggle Trainer & Submission Template in /tmp ===
import base64
import hashlib
from pathlib import Path

_FILES_B64 = {{
    "/tmp/sb_work/starter-kit/smart_buildings/policies/residual_physics_v3.py": "{b64_policy}",
    "/tmp/sb_work/src/train_v3_kaggle.py": "{b64_train}",
    "/tmp/sb_work/src/kaggle_submit_v3_loader.py": "{b64_loader}",
}}

for dst_str, payload in _FILES_B64.items():
    raw = base64.b64decode(payload.encode("ascii"))
    dst = Path(dst_str)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()[:12]
    print(f"Wrote {{dst}} ({{len(raw):,}} bytes, sha256={{sha}})")""",
    )

    cell_4_run = _code_cell(
        "sb-v3-train",
        """# === Cell 4: Run Exact v3 2-Stage Training on Kaggle ===
import subprocess
import sys

cmd = [
    sys.executable,
    "/tmp/sb_work/src/train_v3_kaggle.py",
    "--workers",
    str(WORKERS),
    "--stage-a-steps",
    str(STAGE_A_STEPS),
    "--rl-steps",
    str(RL_STEPS),
    "--max-rl-evals",
    str(MAX_RL_EVALS),
    "--max-stage-b-minutes",
    str(MAX_STAGE_B_MINUTES),
    "--repo-root",
    "/tmp/sb_work/starter-kit",
    "--scratch-dir",
    "/tmp/sb_work/scratch",
    "--out-dir",
    "/kaggle/working",
    "--submit-template",
    "/tmp/sb_work/src/kaggle_submit_v3_loader.py",
]
if RUN_CHECK2_EVAL:
    cmd.extend(["--run-check2-eval", "--check2-steps", str(CHECK2_STEPS)])

print("Executing:", " ".join(cmd))
subprocess.run(cmd, check=True)""",
    )

    cell_5_inspect = _code_cell(
        "sb-v3-inspect",
        """# === Cell 5: Inspect Stage-A/B Metrics, Plots & Clean /kaggle/working Deliverables ===
import json
from pathlib import Path
from IPython.display import Image, display

OUT_DIR = Path("/kaggle/working")
fc = json.loads((OUT_DIR / "v3_forecaster.json").read_text(encoding="utf-8"))
pp = json.loads((OUT_DIR / "v3_policy_params.json").read_text(encoding="utf-8"))

print(f"--- Stage-A Forecaster Winner: {fc['architecture']} ---")
for c in fc["cv_candidates"]:
    print(
        f"  {c['name']:10s} | Train R2={c['train_r2']:+.4f} "
        f"| Unseen-Bldg Val R2={c['cv_val_r2']:+.4f} | RMSE={c['cv_val_rmse']:.4f}"
    )

print(
    f"\\n--- Stage-B Powell Residual RL ({pp['total_evals']} evals x {pp['episode_steps']} steps) ---"
)
print(f"  baseline noml MAE : {pp['baseline_noml_mae']:.5f}")
print(f"  baseline ml05 MAE : {pp['baseline_ml05_mae']:.5f}")
print(f"  best train MAE    : {pp['best_train_mean_mae']:.5f}")
print("  Tuned 12 params:")
for k, v in pp["best_params"].items():
    print(f"    {k:20s}: {v:.6f}")

c2_path = OUT_DIR / "v3_check2_eval.json"
if c2_path.exists():
    c2 = json.loads(c2_path.read_text(encoding="utf-8"))
    print(f"\\n--- Check-2 Eval ({c2['check2_steps']} steps) ---")
    for name in ("v3_physics_default", "v3_kaggle_trained"):
        m = c2[name]
        print(
            f"  {name:20s} | mean MAE={m['mean_mae']:.5f} "
            f"| {m['mean_ms_per_step']:.2f} ms/step (max {m['max_ms_per_step']:.2f})"
        )

plot_p = OUT_DIR / "v3_training_curves.png"
if plot_p.exists():
    display(Image(filename=str(plot_p)))

print("\\nExported v3 Files:")
for fname in ("v3_forecaster.json", "v3_policy_params.json", "v3_rl_history.json", "kaggle_submit_v3_baked.py"):
    p = OUT_DIR / fname
    print(f"  - {p} ({p.stat().st_size:,} bytes)" if p.exists() else f"  - MISSING: {p}")

all_files = sorted(p for p in OUT_DIR.rglob("*") if p.is_file())
total_kb = sum(p.stat().st_size for p in all_files) / 1024.0
print(f"\\n/kaggle/working/ check: {len(all_files)} files, {total_kb:.1f} KB total")
assert len(all_files) <= 25, f"Too many files in /kaggle/working/: {len(all_files)}" """,
    )

    return {
        "cells": [
            cell_md,
            cell_1_cfg,
            cell_2_setup,
            cell_3_materialize,
            cell_4_run,
            cell_5_inspect,
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    nb = build_notebook()
    OUT_NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    OUT_NOTEBOOK.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Built {OUT_NOTEBOOK} ({OUT_NOTEBOOK.stat().st_size:,} bytes, {len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
