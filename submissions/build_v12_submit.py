"""Tự động đóng gói `smart_buildings/policies/v12_physics_opt/` thành bản nộp Kaggle Offline."""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_V10 = ROOT / "smart_buildings" / "policies" / "v10_energy_mpc"
PKG_V12 = ROOT / "smart_buildings" / "policies" / "v12_physics_opt"
OUT_SCRIPT = ROOT / "submissions" / "kaggle_submit_v12_loader.py"
OUT_NOTEBOOK = ROOT / "submissions" / "SmartBuildings_v12_Submit.ipynb"

MODULE_SOURCES: tuple[tuple[str, Path], ...] = (
    ("v10_energy_mpc/constants.py", PKG_V10 / "constants.py"),
    ("v10_energy_mpc/schedule.py", PKG_V10 / "schedule.py"),
    ("v10_energy_mpc/thermal_id.py", PKG_V10 / "thermal_id.py"),
    ("v10_energy_mpc/ahu_mpc.py", PKG_V10 / "ahu_mpc.py"),
    ("v10_energy_mpc/hws_opt.py", PKG_V10 / "hws_opt.py"),
    ("v10_energy_mpc/policy.py", PKG_V10 / "policy.py"),
    ("v12_physics_opt/opt_modules.py", PKG_V12 / "opt_modules.py"),
    ("v12_physics_opt/policy.py", PKG_V12 / "policy.py"),
)

HEADER_CODE = '''"""Notebook / Script nộp bài Kaggle Offline cho bộ điều khiển `v12_physics_opt`.

TỰ ĐỘNG SINH từ `v10_energy_mpc/` + `v12_physics_opt/` qua `python submissions/build_v12_submit.py`.
Không chỉnh sửa trực tiếp file này.
Cấu hình Kaggle: Internet OFF | Accelerator None (Pure NumPy).
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Mapping, Sequence

import numpy as np

from kaggle_evaluation import smart_buildings_inference_server
'''

FOOTER_CODE = '''

# ==============================================================================
# Lớp giao tiếp với Kaggle Evaluation Inference Server
# ==============================================================================
_LOGGED_ONCE = False


class TransferPolicy(smart_buildings_inference_server.Policy):
    """Wrapper chuẩn của Kaggle gọi bộ điều khiển PhysicsOptMPCV12Policy."""

    def __init__(self, building_meta_data: Dict[str, Any], action_spec: Any) -> None:
        super().__init__(building_meta_data, action_spec)
        global _LOGGED_ONCE
        if not _LOGGED_ONCE:
            print(
                "[TransferPolicy v12_physics_opt] schema=v12_physics_opt_1.0 | pure_numpy=True",
                flush=True,
            )
            _LOGGED_ONCE = True
        self._policy = PhysicsOptMPCV12Policy(building_meta_data, action_spec)

    def get_action(self, obs: np.ndarray) -> Dict[str, Any]:
        return self._policy.get_action(obs)


smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()
'''

NOTEBOOK_INTRO_MD = """# NeurIPS 2026 Smart Buildings — Kaggle Submission Notebook (`v12_physics_opt`)

> **Tối ưu vật lý mục tiêu trên nền `v10_energy_mpc` (`0.00964` Kaggle Public LB):**
> 1. **Holiday-Safe & Mild-Weather Boiler Horizon (`opt_modules.py`):** tránh nạp bình Boiler lên 350 K trong ngày lễ/lúc chưa có người (`seen_occ_today`) và giới hạn chân trời nạp bình ngày dịu mát (`mean_oat < 285 K`).
> 2. **Loại bỏ sưởi dư `0.15 K` lúc `05:45–06:00` (`policy.py`):** không sưởi lố trước thời điểm internal gain (`10 W/m²`) bật lên lúc `06:00`."""


def _strip_module_boilerplate(source: str) -> str:
    tree = ast.parse(source)
    lines = source.splitlines()
    remove_ranges: list[tuple[int, int]] = []
    for i, node in enumerate(tree.body):
        is_docstring = (
            i == 0
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )
        is_import = isinstance(node, (ast.Import, ast.ImportFrom))
        if is_docstring or is_import:
            assert node.end_lineno is not None
            remove_ranges.append((node.lineno, node.end_lineno))
    skip_set = {ln for s, e in remove_ranges for ln in range(s, e + 1)}
    return "\n".join(line for idx, line in enumerate(lines, start=1) if idx not in skip_set).strip()


def build_submission_files() -> tuple[Path, Path]:
    sections: list[str] = [HEADER_CODE.rstrip()]
    for idx, (label, mod_path) in enumerate(MODULE_SOURCES, start=1):
        cleaned = _strip_module_boilerplate(mod_path.read_text(encoding="utf-8"))
        banner = (
            f"\n\n# {'=' * 78}\n"
            f"# [{idx}/{len(MODULE_SOURCES)}] Nguồn từ: smart_buildings/policies/{label}\n"
            f"# {'=' * 78}\n\n"
        )
        sections.append(banner + cleaned)
    sections.append(FOOTER_CODE.rstrip() + "\n")
    full_script = "\n".join(sections)

    ast.parse(full_script, filename=str(OUT_SCRIPT))
    OUT_SCRIPT.write_text(full_script, encoding="utf-8")

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "cells": [
            {
                "cell_type": "markdown",
                "id": "v12-physics-opt-intro",
                "metadata": {},
                "source": [l + "\n" for l in NOTEBOOK_INTRO_MD.splitlines()[:-1]]
                + [NOTEBOOK_INTRO_MD.splitlines()[-1]],
            },
            {
                "cell_type": "code",
                "id": "v12-physics-opt-submit-code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [l + "\n" for l in full_script.splitlines()[:-1]]
                + [full_script.splitlines()[-1]],
            },
        ],
    }
    OUT_NOTEBOOK.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return OUT_SCRIPT, OUT_NOTEBOOK


if __name__ == "__main__":
    s, n = build_submission_files()
    print(f"[OK] Generated {s.relative_to(ROOT)} ({len(s.read_text(encoding='utf-8').splitlines())} lines)")
    print(f"[OK] Generated {n.relative_to(ROOT)} ({n.stat().st_size} bytes)")
