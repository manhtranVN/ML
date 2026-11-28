"""Tự động đóng gói nhánh ML/DL `v9_pcnn_dpc` (kế thừa lõi `v8_paper_mpc`) thành bản nộp Kaggle.

Sinh đồng thời:
  1. `submissions/kaggle_submit_v9_loader.py` (tự nhúng `models/v9_pcnn_dpc_weights.json`,
     hoặc tự nạp `/kaggle/input/**/trained_artifacts_v9_pcnn_dpc.json` nếu gắn output PyTorch GPU).
  2. `submissions/SmartBuildings_v9_Submit.ipynb` (Internet = OFF, Accelerator = None).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_V8 = ROOT / "smart_buildings" / "policies" / "v8_paper_mpc"
PKG_V9 = ROOT / "smart_buildings" / "policies" / "v9_pcnn_dpc"
DEFAULT_WEIGHTS = ROOT / "models" / "v9_pcnn_dpc_weights.json"
OUT_SCRIPT = ROOT / "submissions" / "kaggle_submit_v9_loader.py"
OUT_NOTEBOOK = ROOT / "submissions" / "SmartBuildings_v9_Submit.ipynb"

MODULE_SOURCES: tuple[tuple[str, Path], ...] = (
    ("v8_paper_mpc/constants.py", PKG_V8 / "constants.py"),
    ("v8_paper_mpc/schedule.py", PKG_V8 / "schedule.py"),
    ("v8_paper_mpc/thermal_id.py", PKG_V8 / "thermal_id.py"),
    ("v8_paper_mpc/ahu_mpc.py", PKG_V8 / "ahu_mpc.py"),
    ("v8_paper_mpc/hws_opt.py", PKG_V8 / "hws_opt.py"),
    ("v8_paper_mpc/policy.py", PKG_V8 / "policy.py"),
    ("v9_pcnn_dpc/pcnn_model.py", PKG_V9 / "pcnn_model.py"),
    ("v9_pcnn_dpc/dpc_controller.py", PKG_V9 / "dpc_controller.py"),
    ("v9_pcnn_dpc/policy.py", PKG_V9 / "policy.py"),
)

HEADER_CODE = '''"""Notebook / Script nộp bài Kaggle Offline cho nhánh ML/DL `v9_pcnn_dpc`.

LƯU Ý: File này được TỰ ĐỘNG SINH từ `v8_paper_mpc/` + `v9_pcnn_dpc/` + `models/v9_pcnn_dpc_weights.json`
thông qua lệnh `python submissions/build_v9_submit.py`.
Hỗ trợ gắn thêm `trained_artifacts_v9_pcnn_dpc.json` từ notebook PyTorch GPU vào `/kaggle/input/`,
hoặc chạy thẳng với trọng số đã nhúng sẵn (`Internet = OFF`, `Accelerator = None`).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
from typing import Any, Dict, Mapping, Sequence

import numpy as np

from kaggle_evaluation import smart_buildings_inference_server
'''

FOOTER_TEMPLATE = '''

# ==============================================================================
# Trọng số PCNN + DPC nhúng sẵn & Bộ nạp Kaggle Input tự động
# ==============================================================================
_EMBEDDED_V9_ARTIFACTS: dict[str, Any] = __EMBEDDED_JSON__


def _discover_v9_artifacts() -> tuple[dict[str, Any], str]:
    env_p = os.environ.get("SB_V9_ARTIFACTS_PATH")
    if env_p and Path(env_p).is_file():
        obj = json.loads(Path(env_p).read_text(encoding="utf-8"))
        if str(obj.get("schema_version", "")).startswith("v9_"):
            return obj, f"env:{env_p}"
    k_dir = Path("/kaggle/input")
    if k_dir.is_dir():
        for cand in sorted(k_dir.rglob("trained_artifacts_v9_pcnn_dpc.json")):
            try:
                obj = json.loads(cand.read_text(encoding="utf-8"))
                if str(obj.get("schema_version", "")).startswith("v9_"):
                    return obj, f"kaggle_input:{cand}"
            except (OSError, json.JSONDecodeError):
                pass
    return dict(_EMBEDDED_V9_ARTIFACTS), str(_EMBEDDED_V9_ARTIFACTS.get("source", "embedded"))


_LOGGED_ONCE = False


class TransferPolicy(smart_buildings_inference_server.Policy):
    """Wrapper Kaggle gọi bộ điều khiển PCNNDPCPolicy (PCNN + DPC trên nền v8)."""

    def __init__(self, building_meta_data: Dict[str, Any], action_spec: Any) -> None:
        super().__init__(building_meta_data, action_spec)
        global _LOGGED_ONCE
        artifacts, src = _discover_v9_artifacts()
        if not _LOGGED_ONCE:
            print(
                f"[TransferPolicy v9_pcnn_dpc] source={src} | w_pcnn={artifacts.get('w_pcnn')} "
                f"| w_dpc={artifacts.get('w_dpc')}",
                flush=True,
            )
            _LOGGED_ONCE = True
        self._policy = PCNNDPCPolicy(building_meta_data, action_spec, artifacts=artifacts)

    def get_action(self, obs: np.ndarray) -> Dict[str, Any]:
        return self._policy.get_action(obs)


smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()
'''

NOTEBOOK_INTRO_MD = """# NeurIPS 2026 Smart Buildings — Kaggle Submission Notebook (`v9_pcnn_dpc` ML/DL Branch)

> **Kiến trúc nhánh Paper ML/DL (`v9_pcnn_dpc`):**
> - **Mạng PCNN (*Di Natale 2022, Applied Energy*):** dự đoán phần dư phi tuyến của Kalman-6 với trọng số `softplus` không âm, đảm bảo 100% tính đơn điệu vật lý ở mọi trạng thái OOD.
> - **Mạng DPC (*Drgoňa 2021* & *Gnu-RL 2020*):** chính sách điều khiển tường minh (`10 -> 12 -> 3`) được huấn luyện qua lan truyền ngược `H = 6` bước.
> - **Inference Offline 100% Pure NumPy:** `Internet = OFF`, `Accelerator = None`."""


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


def build_submission_files(weights_path: Path = DEFAULT_WEIGHTS) -> tuple[Path, Path]:
    if weights_path.is_file():
        emb_obj = json.loads(weights_path.read_text(encoding="utf-8"))
    else:
        emb_obj = {"schema_version": "v9_pcnn_dpc_1.0", "source": "zero_init", "w_pcnn": 0.0, "w_dpc": 0.0}

    sections: list[str] = [HEADER_CODE.rstrip()]
    for idx, (label, mod_path) in enumerate(MODULE_SOURCES, start=1):
        cleaned = _strip_module_boilerplate(mod_path.read_text(encoding="utf-8"))
        banner = (
            f"\n\n# {'=' * 78}\n"
            f"# [{idx}/{len(MODULE_SOURCES)}] Nguồn từ: smart_buildings/policies/{label}\n"
            f"# {'=' * 78}\n\n"
        )
        sections.append(banner + cleaned)

    footer = FOOTER_TEMPLATE.replace("__EMBEDDED_JSON__", repr(emb_obj))
    sections.append(footer.rstrip() + "\n")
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
                "id": "v9-pcnn-dpc-intro",
                "metadata": {},
                "source": [l + "\n" for l in NOTEBOOK_INTRO_MD.splitlines()[:-1]]
                + [NOTEBOOK_INTRO_MD.splitlines()[-1]],
            },
            {
                "cell_type": "code",
                "id": "v9-pcnn-dpc-submit-code",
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
