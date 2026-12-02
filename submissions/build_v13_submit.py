"""Tự động đóng gói `v10_energy_mpc/` + `v12_physics_opt/` + `v13_gnn_rl_mpc/` + trọng số ML thành bản nộp Kaggle Offline."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PKG_V10 = ROOT / "smart_buildings" / "policies" / "v10_energy_mpc"
PKG_V12 = ROOT / "smart_buildings" / "policies" / "v12_physics_opt"
PKG_V13 = ROOT / "smart_buildings" / "policies" / "v13_gnn_rl_mpc"
DEFAULT_WEIGHTS = ROOT / "models" / "v13_gnn_rl_mpc_weights.json"
DEFAULT_OUT_SCRIPT = ROOT / "submissions" / "kaggle_submit_v13_loader.py"
DEFAULT_OUT_NOTEBOOK = ROOT / "submissions" / "SmartBuildings_v13_Submit.ipynb"

MODULE_SOURCES: tuple[tuple[str, Path], ...] = (
    ("v10_energy_mpc/constants.py", PKG_V10 / "constants.py"),
    ("v10_energy_mpc/schedule.py", PKG_V10 / "schedule.py"),
    ("v10_energy_mpc/thermal_id.py", PKG_V10 / "thermal_id.py"),
    ("v10_energy_mpc/ahu_mpc.py", PKG_V10 / "ahu_mpc.py"),
    ("v10_energy_mpc/hws_opt.py", PKG_V10 / "hws_opt.py"),
    ("v10_energy_mpc/policy.py", PKG_V10 / "policy.py"),
    ("v12_physics_opt/opt_modules.py", PKG_V12 / "opt_modules.py"),
    ("v12_physics_opt/policy.py", PKG_V12 / "policy.py"),
    ("v13_gnn_rl_mpc/graph_builder.py", PKG_V13 / "graph_builder.py"),
    ("v13_gnn_rl_mpc/forecaster.py", PKG_V13 / "forecaster.py"),
    ("v13_gnn_rl_mpc/thermal_gnn.py", PKG_V13 / "thermal_gnn.py"),
    ("v13_gnn_rl_mpc/models.py", PKG_V13 / "models.py"),
    ("v13_gnn_rl_mpc/policy.py", PKG_V13 / "policy.py"),
)

HEADER_CODE = '''"""Notebook / Script nộp bài Kaggle Offline cho bộ điều khiển `v13_gnn_rl_mpc`.

TỰ ĐỘNG SINH từ `v10_energy_mpc/` + `v12_physics_opt/` + `v13_gnn_rl_mpc/` + trọng số ML
qua `python submissions/build_v13_submit.py`. Không chỉnh sửa trực tiếp file này.
Cấu hình Kaggle: Internet OFF | Accelerator None (Pure NumPy).
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Mapping, Sequence

import numpy as np

from kaggle_evaluation import smart_buildings_inference_server
'''

FOOTER_TEMPLATE = '''

# ==============================================================================
# Trọng số ML + RL-MPC đã kiểm định holdout (nhúng trực tiếp, pure NumPy)
# ==============================================================================
_EMBEDDED_V13_ARTIFACTS: Dict[str, Any] = {embedded_repr}


# ==============================================================================
# Lớp giao tiếp với Kaggle Evaluation Inference Server
# ==============================================================================
_LOGGED_ONCE = False


class TransferPolicy(smart_buildings_inference_server.Policy):
    """Wrapper chuẩn của Kaggle gọi bộ điều khiển GNNRLMPCV13Policy."""

    def __init__(self, building_meta_data: Dict[str, Any], action_spec: Any) -> None:
        super().__init__(building_meta_data, action_spec)
        global _LOGGED_ONCE
        if not _LOGGED_ONCE:
            gates = (
                f"gk7={{_EMBEDDED_V13_ARTIFACTS.get('use_graph_kalman')}}, "
                f"eco={{_EMBEDDED_V13_ARTIFACTS.get('alpha_eco')}}, "
                f"z_c={{_EMBEDDED_V13_ARTIFACTS.get('alpha_zone_cool')}}, "
                f"z_h={{_EMBEDDED_V13_ARTIFACTS.get('alpha_zone_heat')}}, "
                f"p_pre={{_EMBEDDED_V13_ARTIFACTS.get('alpha_plant_precond')}}, "
                f"p_hrem={{_EMBEDDED_V13_ARTIFACTS.get('alpha_plant_hrem')}}"
            )
            print(
                f"[TransferPolicy v13_gnn_rl_mpc] schema=v13_gnn_rl_mpc_1.0 | pure_numpy=True | {{gates}}",
                flush=True,
            )
            _LOGGED_ONCE = True
        self._policy = GNNRLMPCV13Policy(
            building_meta_data, action_spec, artifacts=_EMBEDDED_V13_ARTIFACTS
        )

    def get_action(self, obs: np.ndarray) -> Dict[str, Any]:
        return self._policy.get_action(obs)


smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()
'''

NOTEBOOK_INTRO_MD = """# NeurIPS 2026 Smart Buildings — Kaggle Submission Notebook (`v13_gnn_rl_mpc`)

> **Kiến trúc ML/DL + MPC kế thừa nền `v12_physics_opt`:**
> 1. **Physics-Constrained Graph Kalman-7 & Spatial Graph (`graph_builder.py`, `thermal_gnn.py` — Yang & Drgoňa, *Energy and AI* 2024):** trích xuất đồ thị `Zone<->Zone` thuần NumPy từ `floor_plan`/`zone_map` & tiên nghiệm hình học `GeomThermalPriorMLP`.
> 2. **Diurnal Multi-Horizon OAT Forecaster (`forecaster.py` — CHESCA, *NeurIPS 2023* + Wang & Dong 2024):** dự báo biến thiên nhiệt độ ngoài trời `[+1h, +2h, +4h, +6h]` từ 5 trạm train.
> 3. **Heterogeneous GNN + Closed-Loop RL-MPC (`models.py`, `policy.py` — HVAC-GRACE *ICML* 2025 + Gros & Zanon *IEEE TAC* 2020):** tối ưu trực tiếp công tắc kinh tế AHU, biên vùng & chân trời nhà máy qua mô phỏng vòng kín thật."""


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


def _sanitize_artifacts_for_embed(raw: dict[str, Any] | None) -> dict[str, Any]:
    if not raw:
        return {
            "use_graph_kalman": False,
            "alpha_eco": 0.0,
            "alpha_zone": 0.0,
            "alpha_zone_heat": 0.0,
            "alpha_zone_cool": 0.0,
            "alpha_plant": 0.0,
            "alpha_plant_hrem": 0.0,
            "alpha_plant_precond": 0.0,
        }
    return {
        k: raw[k]
        for k in (
            "oat_forecaster",
            "geom_prior",
            "gnn_policy",
            "use_graph_kalman",
            "alpha_eco",
            "alpha_zone",
            "alpha_zone_heat",
            "alpha_zone_cool",
            "alpha_plant",
            "alpha_plant_hrem",
            "alpha_plant_precond",
        )
        if k in raw
    }


def build_submission_files(
    weights_path: Path | None = DEFAULT_WEIGHTS,
    out_script: Path = DEFAULT_OUT_SCRIPT,
    out_notebook: Path = DEFAULT_OUT_NOTEBOOK,
) -> tuple[Path, Path]:
    art_raw = (
        json.loads(weights_path.read_text(encoding="utf-8"))
        if weights_path is not None and weights_path.is_file()
        else None
    )
    embedded = _sanitize_artifacts_for_embed(art_raw)

    sections: list[str] = [HEADER_CODE.rstrip()]
    for idx, (label, mod_path) in enumerate(MODULE_SOURCES, start=1):
        cleaned = _strip_module_boilerplate(mod_path.read_text(encoding="utf-8"))
        banner = (
            f"\n\n# {'=' * 78}\n"
            f"# [{idx}/{len(MODULE_SOURCES)}] Nguồn từ: smart_buildings/policies/{label}\n"
            f"# {'=' * 78}\n\n"
        )
        sections.append(banner + cleaned)
    sections.append(FOOTER_TEMPLATE.format(embedded_repr=repr(embedded)).rstrip() + "\n")
    full_script = "\n".join(sections)

    ast.parse(full_script, filename=str(out_script))
    out_script.parent.mkdir(parents=True, exist_ok=True)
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
                "id": "v13-gnn-rl-mpc-intro",
                "metadata": {},
                "source": [l + "\n" for l in NOTEBOOK_INTRO_MD.splitlines()[:-1]]
                + [NOTEBOOK_INTRO_MD.splitlines()[-1]],
            },
            {
                "cell_type": "code",
                "id": "v13-gnn-rl-mpc-submit-code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [l + "\n" for l in full_script.splitlines()[:-1]]
                + [full_script.splitlines()[-1]],
            },
        ],
    }
    out_notebook.parent.mkdir(parents=True, exist_ok=True)
    out_notebook.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_script, out_notebook


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Bundle v13_gnn_rl_mpc for offline Kaggle submission.")
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--out-script", type=Path, default=DEFAULT_OUT_SCRIPT)
    ap.add_argument("--out-notebook", type=Path, default=DEFAULT_OUT_NOTEBOOK)
    args = ap.parse_args()
    s, n = build_submission_files(args.weights, args.out_script, args.out_notebook)
    print(f"[OK] Generated {s} ({len(s.read_text(encoding='utf-8').splitlines())} lines)")
    print(f"[OK] Generated {n} ({n.stat().st_size} bytes)")
