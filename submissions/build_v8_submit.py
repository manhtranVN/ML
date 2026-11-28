"""Tự động đóng gói gói mã nguồn `smart_buildings/policies/v8_paper_mpc/` thành file nộp Kaggle tách biệt.

Tác dụng:
- Đọc 6 module nguồn theo đúng thứ tự phụ thuộc (`constants`, `schedule`, `thermal_id`,
  `ahu_mpc`, `hws_opt`, `policy`) để đảm bảo khớp bit-for-bit với `PaperEconomicMPCV8Policy`.
- Sinh đồng thời:
  1. `submissions/kaggle_submit_v8_loader.py`
  2. `submissions/SmartBuildings_v8_Submit.ipynb` (Internet OFF, Accelerator None)
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = ROOT / "smart_buildings" / "policies" / "v8_paper_mpc"
OUT_SCRIPT = ROOT / "submissions" / "kaggle_submit_v8_loader.py"
OUT_NOTEBOOK = ROOT / "submissions" / "SmartBuildings_v8_Submit.ipynb"

MODULE_ORDER: tuple[str, ...] = (
    "constants.py",
    "schedule.py",
    "thermal_id.py",
    "ahu_mpc.py",
    "hws_opt.py",
    "policy.py",
)

HEADER_CODE = '''"""Notebook / Script nộp bài Kaggle Offline cho bộ điều khiển `v8_paper_mpc`.

LƯU Ý: File này được TỰ ĐỘNG SINH từ mã nguồn module hóa tại:
    `smart_buildings/policies/v8_paper_mpc/`
thông qua lệnh `python submissions/build_v8_submit.py`.
Không chỉnh sửa trực tiếp file này — hãy sửa trong `v8_paper_mpc/` rồi chạy lại bundler.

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
    """Wrapper chuẩn của Kaggle gọi bộ điều khiển PaperEconomicMPCV8Policy."""

    def __init__(self, building_meta_data: Dict[str, Any], action_spec: Any) -> None:
        super().__init__(building_meta_data, action_spec)
        global _LOGGED_ONCE
        if not _LOGGED_ONCE:
            print(
                "[TransferPolicy v8_paper_mpc] schema=v8_paper_mpc_1.0 | pure_numpy=True",
                flush=True,
            )
            _LOGGED_ONCE = True
        self._policy = PaperEconomicMPCV8Policy(building_meta_data, action_spec)

    def get_action(self, obs: np.ndarray) -> Dict[str, Any]:
        return self._policy.get_action(obs)


smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()
'''

NOTEBOOK_INTRO_MD = """# NeurIPS 2026 Smart Buildings — Kaggle Submission Notebook (`v8_paper_mpc`)

> **Tách biệt kiến trúc dự án:**
> - **Mã nguồn nghiên cứu (Modular):** `smart_buildings/policies/v8_paper_mpc/`
> - **Notebook nộp bài Kaggle:** chính là notebook này, tự động sinh từ `v8_paper_mpc/` qua `submissions/build_v8_submit.py` (`Internet = OFF`, `Accelerator = None`).

**4 nâng cấp từ literature trong `v8_paper_mpc` trên nền `v7_clean` (`0.00969`):**
1. **System ID Boiler vs ASHP (`PlantIdentifier`, Drgoňa 2020):** nhận dạng trực tuyến bình chứa nhiệt vs bơm nhiệt tức thời để chỉ thu hoạch nhiệt tank khi xác nhận có Boiler.
2. **Tích lạnh gió tươi buổi sáng (Drgoňa 2020):** dịch nhẹ ngưỡng trên trước trưa khi trời mát với điều kiện Chiller tắt 100%.
3. **Nới lỏng KKT từng vùng cuối ngày (Arroyo 2022):** tắt cấp nhiệt/làm mát cho từng vùng riêng lẻ trước 18:55 ngay cả khi AHU vẫn phục vụ vùng khác.
4. **Huber Kalman-6 + lưu lượng AHU thực tế (Bünning 2022):** chống sốc nhiễu khi học tham số nhiệt và bỏ mọi ngưỡng gán cứng lưu lượng (giữ nguyên thang precond an toàn của `v7_clean`)."""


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
    """Sinh đồng thời `kaggle_submit_v8_loader.py` và `SmartBuildings_v8_Submit.ipynb`."""
    sections: list[str] = [HEADER_CODE.rstrip()]

    for idx, fname in enumerate(MODULE_ORDER, start=1):
        raw = (PKG_DIR / fname).read_text(encoding="utf-8")
        cleaned = _strip_module_boilerplate(raw)
        banner = (
            f"\n\n# {'=' * 78}\n"
            f"# [{idx}/{len(MODULE_ORDER)}] Nguồn từ: smart_buildings/policies/v8_paper_mpc/{fname}\n"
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
                "id": "v8-paper-mpc-intro",
                "metadata": {},
                "source": [line + "\n" for line in NOTEBOOK_INTRO_MD.splitlines()[:-1]]
                + [NOTEBOOK_INTRO_MD.splitlines()[-1]],
            },
            {
                "cell_type": "code",
                "id": "v8-paper-mpc-submit-code",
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
