"""Deterministic packager for the 4 Kaggle v6 training & ensemble notebooks.

Reads canonical source files:
  - smart_buildings/policies/economic_mpc_v6.py
  - smart_buildings/policies/economic_mpc_v5.py
  - kaggle/train_v6_pipeline.py
  - kaggle/merge_v6_ensemble.py
  - submissions/kaggle_submit_v6_loader.py

and generates nbformat v4.5 notebooks with zero manual copy-paste drift:
  1. kaggle/SmartBuildings_v6_Train_Manh.ipynb
  2. kaggle/SmartBuildings_v6_Train_Phong.ipynb
  3. kaggle/SmartBuildings_v6_Ensemble_Merge.ipynb
  4. kaggle/SmartBuildings_v6_Train.ipynb (solo fallback)
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_V6_SRC = REPO_ROOT / "smart_buildings" / "policies" / "economic_mpc_v6.py"
POLICY_V5_SRC = REPO_ROOT / "smart_buildings" / "policies" / "economic_mpc_v5.py"
PIPELINE_SRC = REPO_ROOT / "kaggle" / "train_v6_pipeline.py"
MERGER_SRC = REPO_ROOT / "kaggle" / "merge_v6_ensemble.py"
LOADER_SRC = REPO_ROOT / "submissions" / "kaggle_submit_v6_loader.py"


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


def _common_setup_cell(prefix: str) -> dict[str, Any]:
    return _code_cell(
        f"{prefix}-setup",
        """# === Cell 2: Clone Starter Kit to /tmp (keep /kaggle/working clean) & Inspect Hardware ===
import os
import shutil
import subprocess
import sys
from pathlib import Path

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

ram_gb = "unknown"
meminfo = Path("/proc/meminfo")
if meminfo.exists():
    for line in meminfo.read_text().splitlines():
        if line.startswith("MemTotal:"):
            ram_gb = f"{int(line.split()[1]) / (1024 ** 2):.1f} GB"
            break

torch_info = "not installed"
try:
    import torch

    cuda_str = f"CUDA ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU only"
    torch_info = f"{torch.__version__} [{cuda_str}]"
except ImportError:
    pass

print(f"Python  : {sys.version.split()[0]}")
print(f"CPUs    : {os.cpu_count()} | RAM: {ram_gb}")
print(f"NumPy   : {np.__version__} | Numba: {numba.__version__}")
print(f"PyTorch : {torch_info}")""",
    )


def _materialize_cell(prefix: str, files_b64: dict[str, str]) -> dict[str, Any]:
    entries = "\n".join(f'    "{dst}": "{payload}",' for dst, payload in files_b64.items())
    return _code_cell(
        f"{prefix}-materialize",
        f"""# === Cell 3: Materialize Verified v6 Source Files in /tmp ===
import base64
import hashlib
from pathlib import Path

_FILES_B64 = {{
{entries}
}}

for dst_str, payload in _FILES_B64.items():
    raw = base64.b64decode(payload.encode("ascii"))
    dst = Path(dst_str)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()[:12]
    print(f"Wrote {{dst}} ({{len(raw):,}} bytes, sha256={{sha}})")""",
    )


def _wrap_notebook(cells: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_train_notebook(
    worker_role: str, default_seed: int, files_b64: dict[str, str]
) -> dict[str, Any]:
    prefix = f"sb-v6-{worker_role}"
    role_title = (
        f"Team Branch: {worker_role.upper()}"
        if worker_role != "solo"
        else "Solo Full Pipeline"
    )
    role_desc = {
        "manh": "PyTorch `64-32 SiLU` & `96-48 SiLU` Kalman-6 residual forecasters + compact ES cohort (`building_train_1/4`, procedural `600+`).",
        "phong": "PyTorch `80-40 Tanh` & `128-64 SiLU` Kalman-6 residual forecasters + high-inertia ES cohort (`building_train_5/2`, procedural `640+` + `minneapolis`).",
        "solo": "Complete single-account v6 training pipeline (`64-32 SiLU` & `96-48 SiLU` + B0 grid + L2-prior 12-param B1 ES + 154-wt B2 ES).",
    }[worker_role]

    cell_md = _md_cell(
        f"{prefix}-intro",
        f"""# Smart Buildings 2026 — Kaggle ML Training Notebook v6 ({role_title})

- **Specialization:** {role_desc}
- **Anti-Overfitting Design:** Phase B0 weight grid (`v6_forecaster_only`), L2-prior 12-param subspace ES (`B1`), L2-regularized 154-wt residual head (`B2`), and strict OOD safety gate (`1e-5` margin over `v6_physics_baseline`).
- **Settings before running:** **Internet `ON`**, **Accelerator `GPU T4 x2`** (or `P100` / `None`), click **Save & Run All (Commit)**.
- **Outputs in `/kaggle/working/`:** `trained_artifacts_v6_{worker_role}.json` (when `manh`/`phong`), `trained_artifacts_v6.json`, standalone `.py`, and 3 report plots.""",
    )

    cell_cfg = _code_cell(
        f"{prefix}-config",
        f"""# === Cell 1: Training Budget & Branch Config ===
WORKER_ROLE = "{worker_role}"  # "manh", "phong", or "solo"
MODE = "full"  # "smoke" (~2m), "fast" (~40m), or "full" (~3.5h)
WORKERS = 4
MAX_STAGE_B_MINUTES = 210
SEED = {default_seed}""",
    )

    cell_run = _code_cell(
        f"{prefix}-train",
        """# === Cell 4: Run Kaggle v6 Training Branch ===
import subprocess
import sys

cmd = [
    sys.executable,
    "/tmp/sb_work/src/train_v6_pipeline.py",
    "--worker-role",
    str(WORKER_ROLE),
    "--mode",
    str(MODE),
    "--workers",
    str(WORKERS),
    "--max-stage-b-minutes",
    str(MAX_STAGE_B_MINUTES),
    "--seed",
    str(SEED),
    "--repo-root",
    "/tmp/sb_work/starter-kit",
    "--scratch-dir",
    "/tmp/sb_work/scratch",
    "--out-dir",
    "/kaggle/working",
    "--loader-src",
    "/tmp/sb_work/src/kaggle_submit_v6_loader.py",
]
print("Executing:", " ".join(cmd))
subprocess.run(cmd, check=True)""",
    )

    cell_inspect = _code_cell(
        f"{prefix}-inspect",
        """# === Cell 5: Inspect v6 Branch Metrics, Plots & Clean /kaggle/working Deliverables ===
import json
from pathlib import Path
from IPython.display import Image, display

OUT_DIR = Path("/kaggle/working")
report = json.loads((OUT_DIR / "training_report_v6.json").read_text(encoding="utf-8"))

print(
    f"Role={report.get('worker_role')} | Mode={report['mode']} | "
    f"Wall={report['wall_seconds']:.1f}s | Winner={report['selected_variant']}"
)

print("\\n--- Stage-A 3-Horizon Kalman-6 Residual Forecaster CV ---")
for c in report["stage_a"]["candidates"]:
    print(
        f"  {c['name']:22s} | Val RMSE={c['cv_val_rmse']:.4f} | Val R2={c['cv_val_r2']:+.4f} "
        f"(15m={c['cv_val_r2_15m']:+.4f}, 60m={c['cv_val_r2_60m']:+.4f}, 180m={c['cv_val_r2_180m']:+.4f})"
    )

print("\\n--- Stage-4 Strictly Untouched OOD Benchmark (v5 vs v6 Variants) ---")
v5_ood = report["stage_4_ood"].get("v5_reference_baseline", {}).get("mean_mae")
v6_phys_ood = report["stage_4_ood"].get("v6_physics_baseline", {}).get("mean_mae")
for vname, metrics in report["stage_4_ood"].items():
    mark = " <-- WINNER" if vname == report["selected_variant"] else ""
    d_v5 = (
        f" | vs v5={100.0 * (metrics['mean_mae'] / v5_ood - 1.0):+.2f}%"
        if (v5_ood and vname != "v5_reference_baseline")
        else ""
    )
    d_v6 = (
        f" | vs v6_phys={100.0 * (metrics['mean_mae'] / v6_phys_ood - 1.0):+.2f}%"
        if (v6_phys_ood and vname not in ("v5_reference_baseline", "v6_physics_baseline"))
        else ""
    )
    print(f"  {vname:25s} | OOD MAE={metrics['mean_mae']:.5f}{d_v5}{d_v6} | {metrics['mean_ms_per_step']:.2f}ms{mark}")

for plot_name in ("forecaster_cv_v6.png", "es_training_curve_v6.png", "ood_benchmark_v6.png"):
    p = OUT_DIR / plot_name
    if p.exists():
        display(Image(filename=str(p)))

all_files = sorted(p for p in OUT_DIR.rglob("*") if p.is_file())
print(f"\\n/kaggle/working/ files ({len(all_files)}):")
for p in all_files:
    print(f"  - {p.name} ({p.stat().st_size:,} bytes)")
assert len(all_files) <= 25, f"Too many files in /kaggle/working/: {len(all_files)}" """,
    )

    return _wrap_notebook(
        [
            cell_md,
            cell_cfg,
            _common_setup_cell(prefix),
            _materialize_cell(prefix, files_b64),
            cell_run,
            cell_inspect,
        ]
    )


def build_merge_notebook(files_b64: dict[str, str]) -> dict[str, Any]:
    prefix = "sb-v6-merge"
    cell_md = _md_cell(
        f"{prefix}-intro",
        """# Smart Buildings 2026 — Mạnh & Phong Team Ensemble Merger (`v6_ensemble`)

Run this lightweight (~15 min) notebook **after both Mạnh & Phong v6 training notebooks finish**:
1. Attach **BOTH** training notebooks' Outputs as Inputs (`+ Add Input` -> `Your Work` -> `Manh v6` notebook & `Phong v6` notebook).
2. Set **Internet `ON`** (for starter-kit clone) and **Accelerator `None`** (OOD tournament runs cleanly on 4 CPUs).
3. Click **Save & Run All (Commit)**. Then attach THIS notebook's Output (or copy `kaggle_submit_v6_ensemble_standalone.py`) when **Phong or Mạnh submits for the Team**!""",
    )

    cell_cfg = _code_cell(
        f"{prefix}-config",
        """# === Cell 1: Ensemble Merge Config ===
MODE = "full"  # "smoke" (~1m), "fast" (~8m), or "full" (~15m)
WORKERS = 4
MANH_ARTIFACT = None   # Optional explicit path if auto-discovery needs override
PHONG_ARTIFACT = None  # Optional explicit path if auto-discovery needs override""",
    )

    cell_run = _code_cell(
        f"{prefix}-run",
        """# === Cell 4: Run OOD-Gated 7-Candidate v6 Ensemble Tournament ===
import subprocess
import sys

cmd = [
    sys.executable,
    "/tmp/sb_work/src/merge_v6_ensemble.py",
    "--mode",
    str(MODE),
    "--workers",
    str(WORKERS),
    "--repo-root",
    "/tmp/sb_work/starter-kit",
    "--scratch-dir",
    "/tmp/sb_work/scratch",
    "--out-dir",
    "/kaggle/working",
    "--loader-src",
    "/tmp/sb_work/src/kaggle_submit_v6_loader.py",
]
if MANH_ARTIFACT:
    cmd.extend(["--manh", str(MANH_ARTIFACT)])
if PHONG_ARTIFACT:
    cmd.extend(["--phong", str(PHONG_ARTIFACT)])
print("Executing:", " ".join(cmd))
subprocess.run(cmd, check=True)""",
    )

    cell_inspect = _code_cell(
        f"{prefix}-inspect",
        """# === Cell 5: Inspect 7-Candidate v6 Team Ensemble Results ===
import json
from pathlib import Path
from IPython.display import Image, display

OUT_DIR = Path("/kaggle/working")
rep = json.loads((OUT_DIR / "ensemble_report_v6.json").read_text(encoding="utf-8"))
print(f"Weights -> Mạnh={rep['weights']['manh']:.3f}, Phong={rep['weights']['phong']:.3f}")
print(f"Winner  -> {rep['selected_variant']} (OOD MAE={rep['selected_ood_mae']:.5f})\\n")

v5_ood = rep.get("v5_reference_ood_mae")
for cname, m in rep["ood_tournament"].items():
    mark = " <-- WINNER" if cname == rep["selected_variant"] else ""
    d_v5 = f" | vs v5={100.0 * (m['mean_mae'] / v5_ood - 1.0):+.2f}%" if (v5_ood and cname != "v5_reference_baseline") else ""
    print(f"  {cname:26s} | OOD MAE={m['mean_mae']:.5f}{d_v5} | Latency={m['mean_ms_per_step']:.2f}ms{mark}")

plot_path = OUT_DIR / "ensemble_ood_comparison_v6.png"
if plot_path.exists():
    display(Image(filename=str(plot_path)))

all_files = sorted(p for p in OUT_DIR.rglob("*") if p.is_file())
print(f"\\nReady Team Ensemble Files ({len(all_files)}):")
for p in all_files:
    print(f"  - {p.name} ({p.stat().st_size:,} bytes)")
assert len(all_files) <= 25, f"Too many files in /kaggle/working/: {len(all_files)}" """,
    )

    return _wrap_notebook(
        [
            cell_md,
            cell_cfg,
            _common_setup_cell(prefix),
            _materialize_cell(prefix, files_b64),
            cell_run,
            cell_inspect,
        ]
    )


def main() -> None:
    for req in (POLICY_V6_SRC, POLICY_V5_SRC, PIPELINE_SRC, MERGER_SRC, LOADER_SRC):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required source file: {req}")

    b64_v6 = _b64_bytes(POLICY_V6_SRC)
    b64_v5 = _b64_bytes(POLICY_V5_SRC)
    b64_pipeline = _b64_bytes(PIPELINE_SRC)
    b64_merger = _b64_bytes(MERGER_SRC)
    b64_loader = _b64_bytes(LOADER_SRC)

    train_files_b64 = {
        "/tmp/sb_work/starter-kit/smart_buildings/policies/economic_mpc_v6.py": b64_v6,
        "/tmp/sb_work/starter-kit/smart_buildings/policies/economic_mpc_v5.py": b64_v5,
        "/tmp/sb_work/src/train_v6_pipeline.py": b64_pipeline,
        "/tmp/sb_work/src/kaggle_submit_v6_loader.py": b64_loader,
    }
    merge_files_b64 = dict(train_files_b64)
    merge_files_b64["/tmp/sb_work/src/merge_v6_ensemble.py"] = b64_merger

    specs: list[tuple[Path, dict[str, Any]]] = [
        (REPO_ROOT / "kaggle" / "SmartBuildings_v6_Train_Manh.ipynb", build_train_notebook("manh", 42, train_files_b64)),
        (REPO_ROOT / "kaggle" / "SmartBuildings_v6_Train_Phong.ipynb", build_train_notebook("phong", 2026, train_files_b64)),
        (REPO_ROOT / "kaggle" / "SmartBuildings_v6_Ensemble_Merge.ipynb", build_merge_notebook(merge_files_b64)),
        (REPO_ROOT / "kaggle" / "SmartBuildings_v6_Train.ipynb", build_train_notebook("solo", 42, train_files_b64)),
    ]
    for out_path, nb in specs:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
        print(f"Built {out_path} ({out_path.stat().st_size:,} bytes, {len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
