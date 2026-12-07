"""Đóng gói notebook huấn luyện 4-khí hậu RL-MPC (`SmartBuildings_v14_RL_Energy_Train.ipynb`) trên Kaggle."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_NB = ROOT / "kaggle" / "SmartBuildings_v14_RL_Energy_Train.ipynb"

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
    "smart_buildings/policies/v14_rl_energy_mpc/__init__.py",
    "smart_buildings/policies/v14_rl_energy_mpc/econ_opt.py",
    "smart_buildings/policies/v14_rl_energy_mpc/rl_energy_policy.py",
    "smart_buildings/policies/v14_rl_energy_mpc/policy.py",
    "models/v13_gnn_rl_mpc_weights.json",
    "experiments/train_v14_rl_energy_mpc.py",
    "submissions/build_v14_submit.py",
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
    intro_md = """# NeurIPS 2026 Smart Buildings — Huấn luyện 4-Khí Hậu RL-MPC (`v14_rl_energy_mpc`) trên Kaggle

- **Nền vật lý gốc:** `v13_gnn_rl_mpc` + `m4_phys_precond_heat` (`m4_max_heat_rate=30.0, m4_cap_safety=0.55`).
- **Tập train ES 4 khí hậu:** `atlanta_1`, `phoenix_4`, `fairbanks_8` (Boiler mùa đông), `denver_6` (hỗn hợp/ôn hòa).
- **Lọc holdout zero-leakage:** `building_train_7` + rào chắn Energy+Carbon + rào chắn 5 ngày Boiler `building_train_1/fairbanks_1`.
- **Cài đặt Kaggle khi Train:** **Internet `ON`**, **Accelerator `None` (CPU 4 vCPU)**."""

    cell_cfg = """# === Cell 1: Cấu hình huấn luyện mở rộng trên Kaggle ===
MODE = "kaggle"   # "local" (output weights) hoặc "kaggle" (full_l1, n_gens=10, n_pairs=6, steps=576)
MAX_WORKERS = 4"""

    cell_setup = """# === Cell 2: Clone Starter-Kit & cài đặt phụ thuộc tối thiểu ===
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

WORK_DIR = Path("/tmp/sb_v14_work")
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
    cell_mat = f"""# === Cell 3: Giải nén mã nguồn v10..v14_rl_energy_mpc & trọng số nền v13 ===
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

    cell_run = """# === Cell 4: Chạy RL-MPC 4 khí hậu & đóng gói notebook nộp bài vào /kaggle/working ===
import subprocess
import sys

out_weights = "/kaggle/working/v14_rl_energy_mpc_weights.json"
subprocess.run(
    [
        sys.executable,
        str(STARTER_DIR / "experiments" / "train_v14_rl_energy_mpc.py"),
        "--mode", str(MODE),
        "--max-workers", str(MAX_WORKERS),
        "--out", out_weights,
    ],
    check=True,
)
subprocess.run(
    [
        sys.executable,
        str(STARTER_DIR / "submissions" / "build_v14_submit.py"),
        "--weights", out_weights,
        "--out-script", "/kaggle/working/kaggle_submit_v14_loader.py",
        "--out-notebook", "/kaggle/working/SmartBuildings_v14_RL_Energy_Submit.ipynb",
    ],
    check=True,
)
print("Done! Upload /kaggle/working/SmartBuildings_v14_RL_Energy_Submit.ipynb with Internet=OFF.")"""

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "cells": [
            _md_cell("v14-intro", intro_md),
            _code_cell("v14-config", cell_cfg),
            _code_cell("v14-setup", cell_setup),
            _code_cell("v14-materialize", cell_mat),
            _code_cell("v14-run", cell_run),
        ],
    }
    OUT_NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return OUT_NB


if __name__ == "__main__":
    p = build()
    print(f"[OK] Generated {p.relative_to(ROOT)} ({p.stat().st_size} bytes)")
