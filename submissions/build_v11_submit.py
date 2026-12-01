"""Tự động đóng gói `v11_world_model` (nền `v10_energy_mpc` 0.00964) thành bản nộp Kaggle Offline.

Sinh đồng thời trong `--out-dir`:
  1. `kaggle_submit_v11_loader.py` (tự nhúng trọng số `trained_artifacts_v11_world_model.json`,
     hoặc tự nạp từ `/kaggle/input/**/trained_artifacts_v11_world_model.json`).
  2. `SmartBuildings_v11_Submit.ipynb` (`Internet = OFF`, thuần NumPy, chạy trên CPU hoặc GPU).
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_V10 = ROOT / "smart_buildings" / "policies" / "v10_energy_mpc"
PKG_V11 = ROOT / "smart_buildings" / "policies" / "v11_world_model"
DEFAULT_WEIGHTS = ROOT / "models" / "trained_artifacts_v11_world_model.json"
DEFAULT_OUT_DIR = ROOT / "submissions"

MODULE_SOURCES: tuple[tuple[str, Path], ...] = (
    ("v10_energy_mpc/constants.py", PKG_V10 / "constants.py"),
    ("v10_energy_mpc/schedule.py", PKG_V10 / "schedule.py"),
    ("v10_energy_mpc/thermal_id.py", PKG_V10 / "thermal_id.py"),
    ("v10_energy_mpc/ahu_mpc.py", PKG_V10 / "ahu_mpc.py"),
    ("v10_energy_mpc/hws_opt.py", PKG_V10 / "hws_opt.py"),
    ("v10_energy_mpc/policy.py", PKG_V10 / "policy.py"),
    ("v11_world_model/models.py", PKG_V11 / "models.py"),
    ("v11_world_model/policy.py", PKG_V11 / "policy.py"),
)

HEADER_CODE = '''"""Notebook / Script nộp bài Kaggle Offline cho nhánh `v11_world_model`.

TỰ ĐỘNG SINH từ `v10_energy_mpc/` + `v11_world_model/` + `trained_artifacts_v11_world_model.json`
qua `submissions/build_v11_submit.py`.
Cấu hình nộp bài Kaggle: Internet OFF | Pure NumPy Inference.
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
# Trọng số World-Model Residual nhúng sẵn & Bộ nạp Kaggle Input tự động
# ==============================================================================
_EMBEDDED_V11_ARTIFACTS: dict[str, Any] = __EMBEDDED_JSON__


def _discover_v11_artifacts() -> tuple[dict[str, Any], str]:
    env_p = os.environ.get("SB_V11_ARTIFACTS_PATH")
    if env_p and Path(env_p).is_file():
        obj = json.loads(Path(env_p).read_text(encoding="utf-8"))
        if str(obj.get("schema_version", "")).startswith("v11_"):
            return obj, f"env:{env_p}"
    k_dir = Path("/kaggle/input")
    if k_dir.is_dir():
        for cand in sorted(k_dir.rglob("trained_artifacts_v11_world_model.json")):
            try:
                obj = json.loads(cand.read_text(encoding="utf-8"))
                if str(obj.get("schema_version", "")).startswith("v11_"):
                    return obj, f"kaggle_input:{cand}"
            except (OSError, json.JSONDecodeError):
                pass
    return dict(_EMBEDDED_V11_ARTIFACTS), str(_EMBEDDED_V11_ARTIFACTS.get("source", "embedded"))


_LOGGED_ONCE = False


class TransferPolicy(smart_buildings_inference_server.Policy):
    """Wrapper Kaggle gọi bộ điều khiển WorldModelResidualV11Policy (nền v10)."""

    def __init__(self, building_meta_data: Dict[str, Any], action_spec: Any) -> None:
        super().__init__(building_meta_data, action_spec)
        global _LOGGED_ONCE
        artifacts, src = _discover_v11_artifacts()
        if not _LOGGED_ONCE:
            print(
                f"[TransferPolicy v11_world_model] source={src} "
                f"| alphas=({artifacts.get('alpha_ahu')}, {artifacts.get('alpha_precond')}, "
                f"{artifacts.get('alpha_boiler')})",
                flush=True,
            )
            _LOGGED_ONCE = True
        self._policy = WorldModelResidualV11Policy(building_meta_data, action_spec, artifacts=artifacts)

    def get_action(self, obs: np.ndarray) -> Dict[str, Any]:
        return self._policy.get_action(obs)


smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()
'''

NOTEBOOK_INTRO_MD = """# NeurIPS 2026 Smart Buildings — Kaggle Submission Notebook (`v11_world_model`)

> **Kiến trúc nhánh GPU World Model (`v11_world_model` trên nền `v10_energy_mpc` 0.00964):**
> - Huấn luyện trên GPU PyTorch qua 25 kịch bản + quỹ đạo phản thực (`ZoneWorldModel` + `BoilerWorldModel` + `BuildingEnergyWorldModel`) và kiểm chứng cổng an toàn trên tòa nhà holdout chưa từng thấy (`building_train_7`).
> - **Inference Offline 100% Pure NumPy:** `Internet = OFF`, chạy mượt trên CPU lẫn GPU."""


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


def build_submission_files(weights_path: Path = DEFAULT_WEIGHTS, out_dir: Path = DEFAULT_OUT_DIR) -> tuple[Path, Path]:
    if weights_path.is_file():
        emb_obj = json.loads(weights_path.read_text(encoding="utf-8"))
    else:
        emb_obj = {
            "schema_version": "v11_world_model_1.0",
            "source": "zero_init",
            "alpha_ahu": 0.0,
            "alpha_precond": 0.0,
            "alpha_boiler": 0.0,
        }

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

    out_dir.mkdir(parents=True, exist_ok=True)
    out_script = out_dir / "kaggle_submit_v11_loader.py"
    out_nb = out_dir / "SmartBuildings_v11_Submit.ipynb"

    ast.parse(full_script, filename=str(out_script))
    out_script.write_text(full_script, encoding="utf-8")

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
                "id": "v11-wm-intro",
                "metadata": {},
                "source": [l + "\n" for l in NOTEBOOK_INTRO_MD.splitlines()[:-1]]
                + [NOTEBOOK_INTRO_MD.splitlines()[-1]],
            },
            {
                "cell_type": "code",
                "id": "v11-wm-submit-code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [l + "\n" for l in full_script.splitlines()[:-1]]
                + [full_script.splitlines()[-1]],
            },
        ],
    }
    out_nb.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_script, out_nb


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standalone Kaggle v11_world_model submission.")
    parser.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()
    s, n = build_submission_files(Path(args.weights), Path(args.out_dir))
    print(f"[OK] Generated {s} ({len(s.read_text(encoding='utf-8').splitlines())} lines)")
    print(f"[OK] Generated {n} ({n.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
