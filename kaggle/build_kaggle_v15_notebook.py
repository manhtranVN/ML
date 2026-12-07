"""Đóng gói notebook huấn luyện GPU Kaggle cho `v15_world_mpc` (`SmartBuildings_v15_WorldMPC_GPU_Train.ipynb`)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_NB = ROOT / "kaggle" / "SmartBuildings_v15_WorldMPC_GPU_Train.ipynb"

EMBED_FILES: tuple[str, ...] = (
    "smart_buildings/policies/v10_energy_mpc/__init__.py",
    "smart_buildings/policies/v10_energy_mpc/constants.py",
    "smart_buildings/policies/v10_energy_mpc/schedule.py",
    "smart_buildings/policies/v10_energy_mpc/thermal_id.py",
    "smart_buildings/policies/v10_energy_mpc/ahu_mpc.py",
    "smart_buildings/policies/v10_energy_mpc/hws_opt.py",
    "smart_buildings/policies/v10_energy_mpc/policy.py",
    "smart_buildings/policies/v12_physics_opt/__init__.py",
    "smart_buildings/policies/v12_physics_opt/opt_modules.py",
    "smart_buildings/policies/v12_physics_opt/policy.py",
    "smart_buildings/policies/v13_gnn_rl_mpc/__init__.py",
    "smart_buildings/policies/v13_gnn_rl_mpc/graph_builder.py",
    "smart_buildings/policies/v13_gnn_rl_mpc/forecaster.py",
    "smart_buildings/policies/v13_gnn_rl_mpc/thermal_gnn.py",
    "smart_buildings/policies/v13_gnn_rl_mpc/models.py",
    "smart_buildings/policies/v13_gnn_rl_mpc/policy.py",
    "smart_buildings/policies/v15_world_mpc/__init__.py",
    "smart_buildings/policies/v15_world_mpc/world_model.py",
    "smart_buildings/policies/v15_world_mpc/multi_step_mpc.py",
    "smart_buildings/policies/v15_world_mpc/policy.py",
    "models/v13_gnn_rl_mpc_weights.json",
    "kaggle/train_v15_world_mpc.py",
    "submissions/build_v15_submit.py",
)


def _lines(text: str) -> list[str]:
    raw = text.splitlines(keepends=True)
    return raw if raw else [""]


def _md_cell(cid: str, text: str) -> dict[str, Any]:
    return {"id": cid, "cell_type": "markdown", "metadata": {}, "source": _lines(text.strip() + "\n")}


def _code_cell(cid: str, code: str) -> dict[str, Any]:
    return {
        "id": cid,
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(code.strip() + "\n"),
    }


def build() -> Path:
    intro_md = """# NeurIPS 2026 Smart Buildings — Huấn luyện GPU Kaggle (`v15_world_mpc`)

- **Kiến trúc:** Multi-Building `GraphResidualWorldModel` (`18 -> 32 -> 16 -> 2`) + Differentiable Multi-Step DPC (`H=12`) trên PyTorch GPU + Antithetic OpenAI-ES trên Simulator thật.
- **Tập dữ liệu tách tòa nhà (Zero-Leakage):**
  - Stage 0/1/2: toàn bộ **25 kịch bản** từ 5 tòa nhà (`building_train_{1,2,4,5,8}`).
  - Stage 3 ES: 6 cặp đa dạng building x climate; lọc cổng Holdout `alpha_v15_*` trên toàn bộ **5 khí hậu chưa từng thấy của `building_train_7`** + rào chắn 5 ngày Boiler `fairbanks_1`.
- **Cài đặt Kaggle khi Train:** **Internet `ON`**, **Accelerator `GPU T4 x2` (hoặc `GPU T4`)**."""

    cell_cfg = """# === Cell 1: Cấu hình huấn luyện trên Kaggle GPU ===
MODE = "kaggle"   # "smoke" | "local" | "kaggle" (25 train scenarios + 5 holdout + GPU Stage 1/2 + 6-gen ES (~2.5h))
MAX_WORKERS = 4"""

    cell_setup = """# === Cell 2: Clone Starter-Kit, kiểm tra PyTorch CUDA & cài phụ thuộc tối thiểu ===
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_var] = "1"

import torch
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(),
      "| Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

WORK_DIR = Path("/tmp/sb_v15_work")
WORK_DIR.mkdir(parents=True, exist_ok=True)
STARTER_DIR = WORK_DIR / "starter-kit"
if not STARTER_DIR.exists():
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/smart-buildings-2026/starter-kit.git", str(STARTER_DIR)],
        check=True,
    )
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(STARTER_DIR)], check=True)
if importlib.util.find_spec("gin") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gin-config"], check=True)

os.chdir(STARTER_DIR)
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))
print("Workspace:", STARTER_DIR)"""

    entries = "\n".join(
        f'    "{rel}": "{base64.b64encode((ROOT / rel).read_bytes()).decode("ascii")}",'
        for rel in EMBED_FILES
    )
    cell_mat = f"""# === Cell 3: Giải nén mã nguồn v10..v15_world_mpc & trọng số nền v13 ===
import base64
import hashlib
from pathlib import Path

_FILES_B64 = {{
{entries}
}}

for rel_path, payload in _FILES_B64.items():
    raw = base64.b64decode(payload.encode("ascii"))
    dst = STARTER_DIR / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(raw)
    print(f"Wrote {{rel_path}} ({{len(raw):,}}B, sha={{hashlib.sha256(raw).hexdigest()[:10]}})")"""

    cell_run = """# === Cell 4: Huấn luyện GPU + Simulator ES & đóng gói notebook nộp bài vào /kaggle/working ===
import json
import subprocess
import sys

out_weights = "/kaggle/working/v15_world_mpc_weights.json"
subprocess.run(
    [
        sys.executable,
        str(STARTER_DIR / "kaggle" / "train_v15_world_mpc.py"),
        "--mode", str(MODE),
        "--max-workers", str(MAX_WORKERS),
        "--out", out_weights,
    ],
    check=True,
)
subprocess.run(
    [
        sys.executable,
        str(STARTER_DIR / "submissions" / "build_v15_submit.py"),
        "--weights", out_weights,
        "--out-script", "/kaggle/working/kaggle_submit_v15_loader.py",
        "--out-notebook", "/kaggle/working/SmartBuildings_v15_WorldMPC_Submit.ipynb",
    ],
    check=True,
)

summary = json.loads(open(out_weights, "r", encoding="utf-8").read()).get("metadata_v15", {})
print("\\n=== TÓM TẮT KẾT QUẢ v15_world_mpc ===")
print("Stage 1 World-Model:", summary.get("stage1_wm"))
print("Stage 2 GPU DPC    :", summary.get("stage2_dpc"))
print("Stage 2.5 Precheck :", summary.get("stage2_5_precheck"))
print("Stage 3 ES Best Rel:", summary.get("stage3_best_es_rel_pct"))
print("Selected Alphas    :", summary.get("selected_v15_alphas"))
print("Done! Tải /kaggle/working/v15_world_mpc_weights.json & /kaggle/working/SmartBuildings_v15_WorldMPC_Submit.ipynb")"""

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "cells": [
            _md_cell("v15-intro", intro_md),
            _code_cell("v15-config", cell_cfg),
            _code_cell("v15-setup", cell_setup),
            _code_cell("v15-materialize", cell_mat),
            _code_cell("v15-run", cell_run),
        ],
    }
    OUT_NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return OUT_NB


if __name__ == "__main__":
    p = build()
    print(f"[OK] Generated {p.relative_to(ROOT)} ({p.stat().st_size} bytes)")
