"""Tự động đóng gói gói mã nguồn `smart_buildings/policies/v7_clean/` thành file nộp Kaggle tách biệt.

Tác dụng:
- Đọc 6 module nguồn theo đúng thứ tự phụ thuộc (`constants`, `schedule`, `thermal_id`,
  `ahu_mpc`, `hws_opt`, `policy`) để đảm bảo **không bị lệch phiên bản** giữa code nghiên cứu
  và file nộp lên Kaggle (bit-for-bit parity).
- Loại bỏ import nội bộ (`from .xxx import ...`), import trùng lặp và giữ nguyên docstring + comment
  dễ đọc trong `submissions/kaggle_submit_v7_loader.py`.
- Tạo đồng thời notebook nộp bài riêng `submissions/SmartBuildings_v7_Submit.ipynb` (Internet OFF,
  Accelerator None) theo đúng cấu trúc yêu cầu tách riêng phần code lõi và notebook Kaggle.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = ROOT / "smart_buildings" / "policies" / "v7_clean"
OUT_SCRIPT = ROOT / "submissions" / "kaggle_submit_v7_loader.py"
OUT_NOTEBOOK = ROOT / "submissions" / "SmartBuildings_v7_Submit.ipynb"

MODULE_ORDER: tuple[str, ...] = (
    "constants.py",
    "schedule.py",
    "thermal_id.py",
    "ahu_mpc.py",
    "hws_opt.py",
    "policy.py",
)

HEADER_CODE = '''"""Notebook / Script nộp bài Kaggle Offline cho bộ điều khiển Economic MPC v7_clean.

LƯU Ý: File này được TỰ ĐỘNG SINH từ mã nguồn module hóa tại:
    `smart_buildings/policies/v7_clean/`
thông qua lệnh `python submissions/build_v7_submit.py`.
Không chỉnh sửa trực tiếp file này — hãy sửa trong `v7_clean/` rồi chạy lại bundler.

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
    """Wrapper chuẩn của Kaggle gọi bộ điều khiển CleanEconomicMPCV7Policy."""

    def __init__(self, building_meta_data: Dict[str, Any], action_spec: Any) -> None:
        super().__init__(building_meta_data, action_spec)
        global _LOGGED_ONCE
        if not _LOGGED_ONCE:
            print(
                "[TransferPolicy v7_clean] schema=v7_clean_mpc_1.0 | pure_numpy=True",
                flush=True,
            )
            _LOGGED_ONCE = True
        self._policy = CleanEconomicMPCV7Policy(building_meta_data, action_spec)

    def get_action(self, obs: np.ndarray) -> Dict[str, Any]:
        return self._policy.get_action(obs)


smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()
'''

NOTEBOOK_INTRO_MD = """# NeurIPS 2026 Smart Buildings — Kaggle Submission Notebook (`v7_clean`)

> **Mục đích tách biệt theo quy chuẩn dự án:**
> - **Mã nguồn nghiên cứu (Modular):** nằm gọn tại `smart_buildings/policies/v7_clean/` (`constants.py`, `schedule.py`, `thermal_id.py`, `ahu_mpc.py`, `hws_opt.py`, `policy.py`).
> - **Notebook nộp bài Kaggle:** chính là notebook này, được tự động đóng gói từ `v7_clean/` bằng `submissions/build_v7_submit.py` để chạy hoàn toàn **Offline (Internet = OFF, Accelerator = None)** trên Kaggle Evaluation Server.

**Các nâng cấp chính của `v7_clean` so với `v5` (0.00981) & `v6` (0.00991):**
1. Giải mã thời gian chuẩn xác (`round()` cho `dow`) + cổng ngày lễ an toàn (`hol_steps = 3` nếu >= 25 vùng, `4` nếu < 25 vùng).
2. Bộ lọc **Kalman-6** trực tuyến (`[b_z, a_wall, a_slab, c_out, d_0, d_ig]`) + **Smith Predictor 1 bước** + độ bất định hậu nghiệm `sigma_z`.
3. Tối ưu 1D phía không khí AHU (Economizer 100% gió tươi khi trời mát + Chiller + Quạt) + **KKT Terminal Coasting** cuối ngày (`kkt_term_mult = 0.90`).
4. Điều phối nước nóng HWS an toàn cho cả **Boiler** và **ASHP** (nền `310 K` + bơm biến tần `dP ~ v_max^2`), loại bỏ hoàn toàn sai lệch ngoại suy trên tập ẩn."""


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

    keep_lines: list[str] = []
    skip_set: set[int] = set()
    for start, end in remove_ranges:
        for ln in range(start, end + 1):
            skip_set.add(ln)

    for idx, line in enumerate(lines, start=1):
        if idx not in skip_set:
            keep_lines.append(line)

    body = "\n".join(keep_lines).strip()
    return body


def build_submission_files() -> tuple[Path, Path]:
    """Sinh đồng thời `kaggle_submit_v7_loader.py` và `SmartBuildings_v7_Submit.ipynb`."""
    sections: list[str] = [HEADER_CODE.rstrip()]

    for idx, fname in enumerate(MODULE_ORDER, start=1):
        mod_path = PKG_DIR / fname
        raw = mod_path.read_text(encoding="utf-8")
        cleaned = _strip_module_boilerplate(raw)
        banner = (
            f"\n\n# {'=' * 78}\n"
            f"# [{idx}/{len(MODULE_ORDER)}] Nguồn từ: smart_buildings/policies/v7_clean/{fname}\n"
            f"# {'=' * 78}\n\n"
        )
        sections.append(banner + cleaned)

    sections.append(FOOTER_CODE.rstrip() + "\n")
    full_script = "\n".join(sections)

    # Kiểm tra cú pháp Python hợp lệ trước khi ghi ra đĩa
    ast.parse(full_script, filename=str(OUT_SCRIPT))
    OUT_SCRIPT.write_text(full_script, encoding="utf-8")

    # Đóng gói notebook Kaggle v4.5 sạch sẽ (2 cells: Markdown giải thích + Code nộp bài)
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
                "id": "v7-clean-intro",
                "metadata": {},
                "source": [line + "\n" for line in NOTEBOOK_INTRO_MD.splitlines()[:-1]]
                + [NOTEBOOK_INTRO_MD.splitlines()[-1]],
            },
            {
                "cell_type": "code",
                "id": "v7-clean-submit-code",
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
