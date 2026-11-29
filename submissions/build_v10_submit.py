"""Tự động đóng gói gói mã nguồn `smart_buildings/policies/v10_energy_mpc/` thành file nộp Kaggle tách biệt.

Tác dụng:
- Đọc 6 module nguồn theo đúng thứ tự phụ thuộc (`constants`, `schedule`, `thermal_id`,
  `ahu_mpc`, `hws_opt`, `policy`) để đảm bảo khớp bit-for-bit với `EnergyOptimalMPCV10Policy`.
- Sinh đồng thời:
  1. `submissions/kaggle_submit_v10_loader.py`
  2. `submissions/SmartBuildings_v10_Submit.ipynb` (Internet OFF, Accelerator None)
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = ROOT / "smart_buildings" / "policies" / "v10_energy_mpc"
OUT_SCRIPT = ROOT / "submissions" / "kaggle_submit_v10_loader.py"
OUT_NOTEBOOK = ROOT / "submissions" / "SmartBuildings_v10_Submit.ipynb"

MODULE_ORDER: tuple[str, ...] = (
    "constants.py",
    "schedule.py",
    "thermal_id.py",
    "ahu_mpc.py",
    "hws_opt.py",
    "policy.py",
)

HEADER_CODE = '''"""Notebook / Script nộp bài Kaggle Offline cho bộ điều khiển `v10_energy_mpc`.

LƯU Ý: File này được TỰ ĐỘNG SINH từ mã nguồn module hóa tại:
    `smart_buildings/policies/v10_energy_mpc/`
thông qua lệnh `python submissions/build_v10_submit.py`.
Không chỉnh sửa trực tiếp file này — hãy sửa trong `v10_energy_mpc/` rồi chạy lại bundler.

Cấu hình Kaggle khi chạy nộp bài:
- Internet: OFF
- Accelerator: None (chỉ dùng CPU + NumPy thuần)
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
    """Wrapper chuẩn của Kaggle gọi bộ điều khiển EnergyOptimalMPCV10Policy."""

    def __init__(self, building_meta_data: Dict[str, Any], action_spec: Any) -> None:
        super().__init__(building_meta_data, action_spec)
        global _LOGGED_ONCE
        if not _LOGGED_ONCE:
            print(
                "[TransferPolicy v10_energy_mpc] schema=v10_energy_mpc_1.0 | pure_numpy=True",
                flush=True,
            )
            _LOGGED_ONCE = True
        self._policy = EnergyOptimalMPCV10Policy(building_meta_data, action_spec)

    def get_action(self, obs: np.ndarray) -> Dict[str, Any]:
        return self._policy.get_action(obs)


smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()
'''

NOTEBOOK_INTRO_MD = """# NeurIPS 2026 Smart Buildings — Kaggle Submission Notebook (`v10_energy_mpc`)

> **Tách biệt kiến trúc dự án:**
> - **Mã nguồn nghiên cứu (Modular):** `smart_buildings/policies/v10_energy_mpc/`
> - **Notebook nộp bài Kaggle:** chính là notebook này, tự động sinh từ `v10_energy_mpc/` qua `submissions/build_v10_submit.py` (`Internet = OFF`, `Accelerator = None`).

**Cải tiến đã qua kiểm chứng thực nghiệm trong `v10_energy_mpc` trên nền `v8_paper_mpc` (`0.00965`):**
1. **Boiler Demand-Matched Setpoint & End-of-Day Tank Drain (`hws_opt.py`):** chỉ nâng nhiệt độ nước nóng khi tải van vượt ngưỡng cần thiết (`hws_boiler_v_target=0.86`) và chủ động xả nhiệt tồn dư bình chứa Boiler trong 1 giờ cuối trước `18:55`, cắt đốt bù & thất thoát nhiệt qua đêm.
2. **Sửa bảng giá điện cuối tuần TOU (`WEEKEND_PRICE_CENTS_KWH`, `constants.py`):** phân biệt `dow >= 5` đúng theo hàm thưởng của simulator thay vì áp giá giờ cao điểm ngày thường."""


def _strip_module_boilerplate(source: str) -> str:
    """Dùng AST để cắt bỏ module docstring và các câu lệnh import ở cấp top-level."""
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

    skip_set: set[int] = set()
    for start, end in remove_ranges:
        for ln in range(start, end + 1):
            skip_set.add(ln)

    keep_lines = [line for idx, line in enumerate(lines, start=1) if idx not in skip_set]
    return "\n".join(keep_lines).strip()


def build_submission_files() -> tuple[Path, Path]:
    """Sinh đồng thời `kaggle_submit_v10_loader.py` và `SmartBuildings_v10_Submit.ipynb`."""
    sections: list[str] = [HEADER_CODE.rstrip()]

    for idx, fname in enumerate(MODULE_ORDER, start=1):
        raw = (PKG_DIR / fname).read_text(encoding="utf-8")
        cleaned = _strip_module_boilerplate(raw)
        banner = (
            f"\n\n# {'=' * 78}\n"
            f"# [{idx}/{len(MODULE_ORDER)}] Nguồn từ: smart_buildings/policies/v10_energy_mpc/{fname}\n"
            f"# {'=' * 78}\n\n"
        )
        sections.append(banner + cleaned)

    sections.append(FOOTER_CODE.rstrip() + "\n")
    full_script = "\n".join(sections)

    ast.parse(full_script, filename=str(OUT_SCRIPT))
    OUT_SCRIPT.write_text(full_script, encoding="utf-8")

    notebook_obj = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0",
            },
        },
        "cells": [
            {
                "cell_type": "markdown",
                "id": "v10-energy-mpc-intro",
                "metadata": {},
                "source": [line + "\n" for line in NOTEBOOK_INTRO_MD.splitlines()[:-1]]
                + [NOTEBOOK_INTRO_MD.splitlines()[-1]],
            },
            {
                "cell_type": "code",
                "id": "v10-energy-mpc-submit-code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in full_script.splitlines()[:-1]]
                + [full_script.splitlines()[-1]],
            },
        ],
    }
    OUT_NOTEBOOK.write_text(
        json.dumps(notebook_obj, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return OUT_SCRIPT, OUT_NOTEBOOK


if __name__ == "__main__":
    script_path, nb_path = build_submission_files()
    n_lines = len(script_path.read_text(encoding="utf-8").splitlines())
    print(f"[OK] Generated {script_path.relative_to(ROOT)} ({n_lines} lines)")
    print(f"[OK] Generated {nb_path.relative_to(ROOT)} ({nb_path.stat().st_size} bytes)")
