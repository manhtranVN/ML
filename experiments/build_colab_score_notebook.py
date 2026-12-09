"""Sinh notebook Colab tự chứa để chạy `experiments/score_full30.py` (v10..v19, ruler Kaggle).

Notebook sinh ra: `kaggle/SmartBuildings_v19_ScoreColab.ipynb` — clone starter-kit công khai,
nhúng toàn bộ mã nguồn policy v10..v19 + trọng số + scorer + ruler vào notebook, nên chạy được
trên Colab mà KHÔNG cần push code v19 lên GitHub.

Cách dùng:
    python experiments/build_colab_score_notebook.py
    # upload kaggle/SmartBuildings_v19_ScoreColab.ipynb lên Colab (CPU runtime) và Run all
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "kaggle" / "SmartBuildings_v19_ScoreColab.ipynb"

POLICY_DIRS = (
    "v10_energy_mpc",
    "v12_physics_opt",
    "v13_gnn_rl_mpc",
    "v16_adaptive_gnn_mpc",
    "v17_ilc_physics_mpc",
    "v18_multiday_physics_mpc",
    "v19_unified_physics_mpc",
)

EXTRA_FILES = (
    "smart_buildings/policies/__init__.py",
    "models/v13_gnn_rl_mpc_weights.json",
    "models/v16_adaptive_gnn_mpc_weights.json",
    "experiments/score_full30.py",
    "score_leaderboard.py",
    "baseline_returns.json",
)


def _collect_files() -> list[str]:
    files: list[str] = list(EXTRA_FILES)
    for policy_dir in POLICY_DIRS:
        for path in sorted((ROOT / "smart_buildings" / "policies" / policy_dir).glob("*.py")):
            files.append(path.relative_to(ROOT).as_posix())
    seen: set[str] = set()
    out: list[str] = []
    for rel in files:
        if rel in seen:
            continue
        seen.add(rel)
        if not (ROOT / rel).is_file():
            raise SystemExit(f"Missing embedded file: {rel}")
        out.append(rel)
    return out


def _code_cell(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source}


def _md_cell(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source}


def _build_notebook() -> dict:
    files = _collect_files()
    payload = {rel: base64.b64encode((ROOT / rel).read_bytes()).decode("ascii") for rel in files}

    md = """# NeurIPS 2026 Smart Buildings — Full-30 Scorer trên Google Colab (`v13..v19`)

Notebook tự chứa 100%: clone starter-kit công khai, nhúng mã nguồn policy `v10..v19`, trọng số ML,
`experiments/score_full30.py` và ruler `score_leaderboard.py`. Chạy được trên Colab **CPU runtime**
(thuần NumPy), không cần push code lên GitHub.

- Mỗi episode ghi ngay `summary.json` vào `OUT_DIR/building_X/weather_Y/{policy}/` → **chạy lại cell 5
  để resume** sau khi Colab ngắt phiên.
- `SCENARIOS="p0"` = 6 cảnh trọng yếu (~1.5–2h cho 2 policy trên 2 vCPU). Đổi `"all"` khi muốn full 30 cảnh
  (chia nhiều phiên, bật `SAVE_TO_DRIVE=True` để giữ kết quả).
- Cell 6 chấm điểm bằng đúng ruler Kaggle khi đã đủ 30 cảnh mỗi policy.

> Lưu ý cài đặt: **không dùng `pip install -e .` đầy đủ trên Colab** — `pyproject.toml` pin
> `numba==0.60.0` / `numpy==2.0.2` không có wheel cho Python mới của Colab nên pip sẽ build từ source
> và fail. Notebook chỉ cài các package còn thiếu (`--no-deps`) và giữ nguyên numpy/numba có sẵn.

> Runtime khuyến nghị: **CPU** (không cần GPU). Ước lượng: v17–v19 ~8–10 phút/episode 8640 bước,
> v13 ~12–18 phút/episode.
"""

    cfg = '''# === Cell 1: Cấu hình ===
import os

SCENARIOS = "p0"              # "p0" | "all" | "fairbanks" | "building_train_1/fairbanks_1"
POLICIES = "v13_gnn_rl_mpc v19_unified_physics_mpc"
STEPS = 8640                  # ruler Kaggle; chỉ đổi khi smoke test (kết quả sẽ không chấm được)
MAX_WORKERS = max(1, min(os.cpu_count() or 2, 8))
BUDGET_MIN = 600              # dừng nhận job mới sau N phút; None = không giới hạn
SAVE_TO_DRIVE = True          # giữ kết quả qua phiên (khuyến nghị) — cần mount Drive
DRIVE_DIR = "/content/drive/MyDrive/smart_buildings_score"

print(f"CPU cores: {os.cpu_count()} | SCENARIOS={SCENARIOS} | POLICIES={POLICIES} | STEPS={STEPS}")
'''

    bootstrap = '''# === Cell 2: Clone starter-kit công khai + cài phụ thuộc tối thiểu ===
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_var] = "1"

WORK_DIR = Path("/content/sb_v19_score_work")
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

if SAVE_TO_DRIVE:
    from google.colab import drive  # type: ignore

    drive.mount("/content/drive")
    OUT_DIR = Path(DRIVE_DIR) / "results"
else:
    OUT_DIR = WORK_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.chdir(STARTER_DIR)
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

n_cfg = len(list((STARTER_DIR / "smart_buildings" / "training_scenarios").rglob("config.gin")))
print(f"Workspace: {STARTER_DIR}")
print(f"Training scenarios: {n_cfg} | OUT_DIR: {OUT_DIR}")
'''

    embed = (
        "# === Cell 3: Giải nén mã nguồn v10..v19, trọng số, scorer & ruler ===\n"
        "import base64\n"
        "from pathlib import Path\n\n"
        "_FILES_B64 = " + json.dumps(payload) + "\n\n"
        "for rel, b64 in _FILES_B64.items():\n"
        "    dst = STARTER_DIR / rel\n"
        "    dst.parent.mkdir(parents=True, exist_ok=True)\n"
        "    dst.write_bytes(base64.b64decode(b64))\n"
        "print(f\"Đã ghi {len(_FILES_B64)} file vào {STARTER_DIR}\")\n"
    )

    check = '''# === Cell 4: Tự cài package còn thiếu (KHÔNG đụng numpy/numba có sẵn của Colab) ===
import importlib.util
import subprocess
import sys

MODULE_TO_PKG = {
    "gin": "gin-config",
    "yaml": "pyyaml",
    "google.protobuf": "protobuf",
    "absl": "absl-py",
    "holidays": "holidays",
    "gymnasium": "gymnasium",
    "cv2": "opencv-python-headless",
    "PIL": "pillow",
    "pytz": "pytz",
    "tqdm": "tqdm",
    "mediapy": "mediapy",
    "imageio": "imageio",
}


def _missing(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is None
    except ModuleNotFoundError:
        return True


for mod, pkg in MODULE_TO_PKG.items():
    if _missing(mod):
        print(f"[pip] thiếu {mod!r} -> cài {pkg}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)

subprocess.run(
    [
        sys.executable,
        "-c",
        "import smart_buildings.evaluate\\n"
        "from smart_buildings.policies.v19_unified_physics_mpc import UnifiedPhysicsMPCV19Policy\\n"
        "from smart_buildings.policies.v13_gnn_rl_mpc import GNNRLMPCV13Policy\\n"
        "print('import chain OK')",
    ],
    check=True,
    cwd=str(STARTER_DIR),
)
'''

    run = '''# === Cell 5: Chạy scorer (chạy lại cell này để resume) ===
import subprocess
import sys

cmd = [
    sys.executable,
    str(STARTER_DIR / "experiments" / "score_full30.py"),
    "--scenarios", SCENARIOS,
    "--policies", *POLICIES.split(),
    "--steps", str(STEPS),
    "--workers", str(MAX_WORKERS),
    "--out", str(OUT_DIR),
]
if BUDGET_MIN:
    cmd += ["--time-budget-min", str(BUDGET_MIN)]
subprocess.run(cmd, check=True)
'''

    score = '''# === Cell 6: Chấm điểm chính thức (khi đã đủ 30 cảnh mỗi policy) ===
import subprocess
import sys

for pol in POLICIES.split():
    print(f"\\n### {pol}")
    subprocess.run(
        [sys.executable, str(STARTER_DIR / "score_leaderboard.py"), str(OUT_DIR), "--policy", pol, "--expect", "30"],
        check=False,
    )
'''

    export = '''# === Cell 7: Tải kết quả về máy (tùy chọn) ===
from pathlib import Path

try:
    from google.colab import files  # type: ignore

    for name in ("aggregate.json",):
        path = Path(OUT_DIR) / name
        if path.exists():
            files.download(str(path))
except Exception as exc:
    print("Bỏ qua auto-download:", exc)
'''

    return {
        "cells": [
            _md_cell(md),
            _code_cell(cfg),
            _code_cell(bootstrap),
            _code_cell(embed),
            _code_cell(check),
            _code_cell(run),
            _code_cell(score),
            _code_cell(export),
        ],
        "metadata": {
            "accelerator": "None",
            "colab": {"name": OUT_PATH.name, "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    notebook = _build_notebook()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[SAVED] {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
