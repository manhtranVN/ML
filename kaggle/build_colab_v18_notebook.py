"""Đóng gói notebook Google Colab tự chứa hoàn chỉnh cho `v18_multiday_physics_mpc` (`kaggle/SmartBuildings_v18_Colab.ipynb`)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_NB = ROOT / "kaggle" / "SmartBuildings_v18_Colab.ipynb"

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
    "smart_buildings/policies/v16_adaptive_gnn_mpc/__init__.py",
    "smart_buildings/policies/v16_adaptive_gnn_mpc/physics_v16.py",
    "smart_buildings/policies/v16_adaptive_gnn_mpc/world_model_v16.py",
    "smart_buildings/policies/v16_adaptive_gnn_mpc/policy.py",
    "smart_buildings/policies/v17_ilc_physics_mpc/__init__.py",
    "smart_buildings/policies/v17_ilc_physics_mpc/physics_v17.py",
    "smart_buildings/policies/v17_ilc_physics_mpc/policy.py",
    "smart_buildings/policies/v18_multiday_physics_mpc/__init__.py",
    "smart_buildings/policies/v18_multiday_physics_mpc/physics_v18.py",
    "smart_buildings/policies/v18_multiday_physics_mpc/policy.py",
    "models/v16_adaptive_gnn_mpc_weights.json",
    "submissions/build_v18_submit.py",
    "experiments/benchmark_v18.py",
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
    intro_md = """# NeurIPS 2026 Smart Buildings — Google Colab Benchmark & Submission Builder (`v18_multiday_physics_mpc`)

Notebook tự chứa 100% mã nguồn `v10..v18` + trọng số `v16_adaptive_gnn_mpc_weights.json` để chạy kiểm chứng song song trên **Google Colab** và xuất file nộp Kaggle Offline (`SmartBuildings_v18_Submit.ipynb`, thuần NumPy `< 12ms/step`).

### 4 cơ chế mới trong `v18_multiday_physics_mpc` (kế thừa `v17`):
1. **M1 — Multi-Day Cold-Soak Economic KKT + Cold-Soak-Safe ILC:** đánh thức sớm kinh tế tối ưu sau kỳ nghỉ dài ngày lạnh sâu (`steps_since_occ >= 320`, `bldg_med_gap >= 15.5 K`, `t_out < 256 K`), giữ áp suất trần `500 Pa` và chặn hỏng ILC suốt 30 ngày (`unocc_heat_guard=60.0`, `unocc_cool_guard=40.0`).
2. **M2 — Synchronized `MIN_DAMPER` Charge-and-Coast:** nạp xung đồng bộ khóa chặt tại `p_floor + 5 Pa` khi tỷ lệ gió rảnh cao ở chế độ sưởi thuần (`t_out < comfort_lo - 5.0`, `ratio < 0.90`).
3. **M3 — Exact KKT Terminal Window:** sửa lỗi lệch `+1` bước tại `18:50` + tính đủ gas hâm phòng rảnh & hệ số enthalpy gió tươi.
4. **M4 — Regime-Aware Cooling Preconditioning:** phân tách tốc độ precond làm mát (`rc_free=8.0` sáng mát / `rc_hot=16.0` sáng nóng ẩm).

> **Gợi ý trên Google Colab:** Chọn Runtime **CPU High-RAM** (nhiều nhân CPU sẽ chạy song song nhanh nhất vì simulator chạy trên CPU), bấm **Runtime -> Run all**."""

    cell_cfg = """# === Cell 1: Cấu hình chạy trên Google Colab ===
import os

BENCH_MODE = "full30d"   # "fast" (~30s, Check 0+1) | "standard" (5d+10d) | "full30d" (đầy đủ 5d+10d+30d)
MAX_WORKERS = max(1, min(os.cpu_count() or 2, 8))
SAVE_TO_DRIVE = False    # Đổi sang True nếu muốn tự động lưu kết quả vào Google Drive
DRIVE_OUT_DIR = "/content/drive/MyDrive/SmartBuildings_v18"
OUT_DIR = "/content/v18_outputs"

print(f"CPU cores: {os.cpu_count()} | BENCH_MODE={BENCH_MODE} | MAX_WORKERS={MAX_WORKERS}")"""

    cell_setup = """# === Cell 2: Clone Starter-Kit & cài phụ thuộc tối thiểu trên Colab ===
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_var] = "1"

WORK_DIR = Path("/content/sb_v18_work")
WORK_DIR.mkdir(parents=True, exist_ok=True)
STARTER_DIR = WORK_DIR / "starter-kit"
if not STARTER_DIR.exists():
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/smart-buildings-2026/starter-kit.git", str(STARTER_DIR)],
        check=True,
    )

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(STARTER_DIR)], check=True)
for pkg_mod, pip_name in (("gin", "gin-config"), ("yaml", "pyyaml"), ("google.protobuf", "protobuf"), ("absl", "absl-py")):
    if importlib.util.find_spec(pkg_mod) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], check=True)

os.chdir(STARTER_DIR)
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

n_cfg = len(list((STARTER_DIR / "smart_buildings" / "training_scenarios").rglob("config.gin")))
print(f"Workspace: {STARTER_DIR} | Training scenarios found: {n_cfg}")"""

    entries = "\n".join(
        f'    "{rel}": "{base64.b64encode((ROOT / rel).read_bytes()).decode("ascii")}",'
        for rel in EMBED_FILES
    )
    cell_mat = f"""# === Cell 3: Giải nén mã nguồn v10..v18_multiday_physics_mpc, trọng số & script benchmark ===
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
print(f"Unpacked {{len(_FILES_B64)}} files into {{STARTER_DIR}} (sha_v18={{hashlib.sha256((STARTER_DIR / 'smart_buildings/policies/v18_multiday_physics_mpc/policy.py').read_bytes()).hexdigest()[:10]}})")"""

    cell_build = """# === Cell 4: Đóng gói bản nộp Kaggle Offline v18 & kiểm tra Check 0 (AST + Bit-Parity) + Check 1 (Latency) ===
from pathlib import Path
import subprocess
import sys

out_dir = Path(OUT_DIR)
out_dir.mkdir(parents=True, exist_ok=True)
out_loader = out_dir / "kaggle_submit_v18_loader.py"
out_nb = out_dir / "SmartBuildings_v18_Submit.ipynb"

subprocess.run(
    [
        sys.executable,
        str(STARTER_DIR / "submissions" / "build_v18_submit.py"),
        "--weights", str(STARTER_DIR / "models" / "v16_adaptive_gnn_mpc_weights.json"),
        "--out-script", str(out_loader),
        "--out-notebook", str(out_nb),
    ],
    check=True,
)
subprocess.run(
    [
        sys.executable,
        str(STARTER_DIR / "experiments" / "benchmark_v18.py"),
        "--mode", "fast",
        "--loader", str(out_loader),
        "--notebook", str(out_nb),
    ],
    check=True,
)"""

    cell_bench = """# === Cell 5: Chạy Benchmark đối đầu v18 vs v17 (5d, 10d, Regression A/B, Large Buildings & 30d) ===
from pathlib import Path
import subprocess
import sys

out_summary = Path(OUT_DIR) / "benchmark_v18_summary.json"
if BENCH_MODE != "fast":
    subprocess.run(
        [
            sys.executable,
            str(STARTER_DIR / "experiments" / "benchmark_v18.py"),
            "--mode", str(BENCH_MODE),
            "--workers", str(MAX_WORKERS),
            "--loader", str(Path(OUT_DIR) / "kaggle_submit_v18_loader.py"),
            "--notebook", str(Path(OUT_DIR) / "SmartBuildings_v18_Submit.ipynb"),
            "--out", str(out_summary),
        ],
        check=True,
    )
else:
    print("BENCH_MODE='fast' — đã xong ở Cell 4. Đổi sang 'standard' hoặc 'full30d' ở Cell 1 để chạy đầy đủ.")"""

    cell_export = """# === Cell 6: Lưu sang Google Drive (tùy chọn) & tải về máy ===
from pathlib import Path
import shutil

out_dir = Path(OUT_DIR)
files_to_export = [
    out_dir / "SmartBuildings_v18_Submit.ipynb",
    out_dir / "kaggle_submit_v18_loader.py",
    out_dir / "benchmark_v18_summary.json",
]

if SAVE_TO_DRIVE:
    from google.colab import drive  # type: ignore
    drive.mount("/content/drive")
    dst_dir = Path(DRIVE_OUT_DIR)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in files_to_export:
        if f.exists():
            shutil.copy2(f, dst_dir / f.name)
            print(f"[DRIVE] Copied {f.name} -> {dst_dir}")

try:
    from google.colab import files  # type: ignore
    for f in (out_dir / "SmartBuildings_v18_Submit.ipynb", out_dir / "benchmark_v18_summary.json"):
        if f.exists():
            files.download(str(f))
except Exception as exc:
    print(f"Outputs ready in {out_dir} (auto-download skipped: {exc})")"""

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "cells": [
            _md_cell("v18-colab-intro", intro_md),
            _code_cell("v18-colab-config", cell_cfg),
            _code_cell("v18-colab-setup", cell_setup),
            _code_cell("v18-colab-materialize", cell_mat),
            _code_cell("v18-colab-build", cell_build),
            _code_cell("v18-colab-bench", cell_bench),
            _code_cell("v18-colab-export", cell_export),
        ],
    }
    OUT_NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return OUT_NB


if __name__ == "__main__":
    p = build()
    print(f"[OK] Generated {p.relative_to(ROOT)} ({p.stat().st_size:,} bytes)")
