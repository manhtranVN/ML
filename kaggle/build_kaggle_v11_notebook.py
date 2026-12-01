"""Đóng gói notebook huấn luyện GPU Kaggle plug-and-play cho `v11_world_model`.

Sinh ra `kaggle/SmartBuildings_v11_WorldModel_GPU_Train.ipynb` bằng cách nhúng base64
các module lõi `v10_energy_mpc`, `v11_world_model`, `train_v11_world_model.py`, và
`submissions/build_v11_submit.py` (zero copy-paste drift).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_NB = ROOT / "kaggle" / "SmartBuildings_v11_WorldModel_GPU_Train.ipynb"

EMBED_FILES: tuple[str, ...] = (
    "smart_buildings/policies/v10_energy_mpc/__init__.py",
    "smart_buildings/policies/v10_energy_mpc/constants.py",
    "smart_buildings/policies/v10_energy_mpc/schedule.py",
    "smart_buildings/policies/v10_energy_mpc/thermal_id.py",
    "smart_buildings/policies/v10_energy_mpc/ahu_mpc.py",
    "smart_buildings/policies/v10_energy_mpc/hws_opt.py",
    "smart_buildings/policies/v10_energy_mpc/policy.py",
    "smart_buildings/policies/v11_world_model/__init__.py",
    "smart_buildings/policies/v11_world_model/models.py",
    "smart_buildings/policies/v11_world_model/policy.py",
    "kaggle/train_v11_world_model.py",
    "submissions/build_v11_submit.py",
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
    intro_md = """# NeurIPS 2026 Smart Buildings — Kaggle GPU World Model & Residual Policy (`v11_world_model`)

- **Nền vật lý gốc:** `v10_energy_mpc` (**`0.00964` Kaggle Public LB**).
- **Ý tưởng cốt lõi:** Dùng GPU Kaggle (`T4 x2` / `P100`) thu thập quỹ đạo phản thực trên 25 kịch bản train (`building_train_{1,2,4,5,8}`), học 3 World Model (**Zone đa biến**, **Boiler bồn chứa**, **Chi phí Điện+Gas+Carbon**), rồi lan truyền ngược `H = 12` bước bằng `torch.autograd` vào 3 đầu residual bất biến kích thước (`AHUResidualHead`, `PrecondResidualHead`, `BoilerResidualHead`).
- **Cài đặt Kaggle bắt buộc:** **Internet `ON`**, **Accelerator `GPU T4 x2`** (hoặc `P100`).
- **Output trong `/kaggle/working/`:**
  1. `trained_artifacts_v11_world_model.json`
  2. `kaggle_submit_v11_loader.py` & `SmartBuildings_v11_Submit.ipynb` (đã nhúng sẵn trọng số nếu vượt cổng holdout `building_train_7`)."""

    cell_cfg = """# === Cell 1: Cấu hình chế độ chạy GPU Kaggle ===
MODE = "full"   # "smoke" (~2m), "fast" (~20m), hoặc "full" (~2h30)
WORKERS = 2     # Giữ <= 2 để tránh tràn RAM SuperLU ở tòa nhà 104 vùng
SEED = 42"""

    cell_setup = """# === Cell 2: Clone Starter-Kit vào /tmp, kiểm tra thư viện & GPU ===
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

WORK_DIR = Path("/tmp/sb_work")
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

import torch
import numpy as np
os.chdir(STARTER_DIR)
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

cuda_msg = f"CUDA ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU only"
print(f"Python={sys.version.split()[0]} | NumPy={np.__version__} | PyTorch={torch.__version__} [{cuda_msg}]")"""

    entries = "\n".join(
        f'    "{rel}": "{base64.b64encode((ROOT / rel).read_bytes()).decode("ascii")}",'
        for rel in EMBED_FILES
    )
    cell_mat = f"""# === Cell 3: Giải nén mã nguồn v10 + v11_world_model đã kiểm chứng vào starter-kit ===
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

    cell_train = """# === Cell 4: Chạy huấn luyện World Model + Differentiable Policy trên GPU Kaggle ===
import subprocess
import sys

cmd = [
    sys.executable,
    str(STARTER_DIR / "kaggle" / "train_v11_world_model.py"),
    "--mode", str(MODE),
    "--workers", str(WORKERS),
    "--seed", str(SEED),
    "--out-dir", "/kaggle/working",
    "--build-submit-script", str(STARTER_DIR / "submissions" / "build_v11_submit.py"),
]
print("Running:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)"""

    cell_verify = r"""# === Cell 5: Kiểm tra kết quả Holdout (`building_train_7`), AST & Bit-Parity bản nộp ===
import ast
import json
from pathlib import Path
import numpy as np

art_path = Path("/kaggle/working/trained_artifacts_v11_world_model.json")
art = json.loads(art_path.read_text(encoding="utf-8"))
m = art["metrics"]
print("Alphas:", {k: art[k] for k in ("alpha_ahu", "alpha_precond", "alpha_boiler")})
print(f"Stage 1 Zone RMSE  : {m['stage1_zone_rmse_base']:.4f} -> {m['stage1_zone_rmse_wm']:.4f} K")
print(f"Stage 1 Boiler RMSE: {m['stage1_boiler_rmse']:.4f} K")
print(f"Stage 1 Energy MAE : {m['stage1_energy_mae_base']:.5f} -> {m['stage1_energy_mae_wm']:.5f}")
print(f"Holdout v10 -> v11 : {m['holdout_v10_mean']:.6f} -> {m['holdout_v11_mean']:.6f}")
for sc, s10 in m["holdout_v10_per_scenario"].items():
    s11 = m["holdout_v11_per_scenario"][sc]
    print(f"  {sc:28s}: v10={s10:.6f} -> v11={s11:.6f} ({100*(s11-s10)/s10:+.3f}%)")

loader_src = Path("/kaggle/working/kaggle_submit_v11_loader.py").read_text(encoding="utf-8")
tree = ast.parse(loader_src)
imps = sorted({a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
              | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module})
print("Submission script imports (expect no torch):", imps)
assert "torch" not in imps

# Kiểm tra bit-parity 100 bước giữa bản nộp đóng gói và module WorldModelResidualV11Policy
ns = {}
_STUB = (
    "class _D:\n"
    "    class Policy:\n"
    "        def __init__(self, m, s): pass\n"
    "    class SmartBuildingsInferenceServer:\n"
    "        def __init__(self, c): pass\n"
    "        def run(self): pass\n"
    "smart_buildings_inference_server = _D()"
)
loader_clean = loader_src.replace("from kaggle_evaluation import smart_buildings_inference_server", _STUB)
exec(compile(loader_clean, "kaggle_submit_v11_loader.py", "exec"), ns)

from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
from smart_buildings.policies.v11_world_model import WorldModelResidualV11Policy

cfg = STARTER_DIR / "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin"
env = load_hybrid_environment(str(cfg))
env._metrics_path = None
meta = create_building_meta_data(env, cfg.parent)
spec = env.action_spec()
p_ref = WorldModelResidualV11Policy(meta, spec, artifacts=art)
p_sub = ns["WorldModelResidualV11Policy"](meta, spec, artifacts=art)
obs, _ = env.reset()
mc, md = 0.0, 0
for _ in range(100):
    a1, a2 = p_ref.get_action(obs), p_sub.get_action(obs)
    mc = max(mc, float(np.max(np.abs(a1["continuous_action"] - a2["continuous_action"]))))
    md = max(md, int(np.max(np.abs(a1["discrete_action"] - a2["discrete_action"]))))
    obs, _, t, tr, _ = env.step(a1)
    if t or tr:
        break
print(f"Bit-parity (100 steps): max_cont_diff={mc}, max_disc_diff={md}")
assert mc == 0.0 and md == 0"""

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "cells": [
            _md_cell("v11-intro", intro_md),
            _code_cell("v11-config", cell_cfg),
            _code_cell("v11-setup", cell_setup),
            _code_cell("v11-materialize", cell_mat),
            _code_cell("v11-train", cell_train),
            _code_cell("v11-verify", cell_verify),
        ],
    }
    OUT_NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return OUT_NB


if __name__ == "__main__":
    p = build()
    print(f"[OK] Generated {p.relative_to(ROOT)} ({p.stat().st_size} bytes)")
