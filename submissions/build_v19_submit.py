"""Tự động đóng gói `v10..v19` + trọng số thành bản nộp Kaggle Offline cho `v19_unified_physics_mpc`."""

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
PKG_V16 = ROOT / "smart_buildings" / "policies" / "v16_adaptive_gnn_mpc"
PKG_V17 = ROOT / "smart_buildings" / "policies" / "v17_ilc_physics_mpc"
PKG_V18 = ROOT / "smart_buildings" / "policies" / "v18_multiday_physics_mpc"
PKG_V19 = ROOT / "smart_buildings" / "policies" / "v19_unified_physics_mpc"

DEFAULT_WEIGHTS = ROOT / "models" / "v16_adaptive_gnn_mpc_weights.json"
DEFAULT_OUT_SCRIPT = ROOT / "submissions" / "kaggle_submit_v19_loader.py"
DEFAULT_OUT_NOTEBOOK = ROOT / "submissions" / "SmartBuildings_v19_Submit.ipynb"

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
    ("v16_adaptive_gnn_mpc/physics_v16.py", PKG_V16 / "physics_v16.py"),
    ("v16_adaptive_gnn_mpc/world_model_v16.py", PKG_V16 / "world_model_v16.py"),
    ("v16_adaptive_gnn_mpc/policy.py", PKG_V16 / "policy.py"),
    ("v17_ilc_physics_mpc/physics_v17.py", PKG_V17 / "physics_v17.py"),
    ("v17_ilc_physics_mpc/policy.py", PKG_V17 / "policy.py"),
    ("v18_multiday_physics_mpc/physics_v18.py", PKG_V18 / "physics_v18.py"),
    ("v18_multiday_physics_mpc/policy.py", PKG_V18 / "policy.py"),
    ("v19_unified_physics_mpc/physics_v19.py", PKG_V19 / "physics_v19.py"),
    ("v19_unified_physics_mpc/policy.py", PKG_V19 / "policy.py"),
)

HEADER_CODE = '''"""Notebook / Script nộp bài Kaggle Offline cho bộ điều khiển `v19_unified_physics_mpc`.

TỰ ĐỘNG SINH từ `v10..v19` + trọng số ML/WM qua
`python submissions/build_v19_submit.py`. Không chỉnh sửa trực tiếp file này.
Cấu hình Kaggle: Internet OFF | Accelerator None (Pure NumPy < 12ms/step).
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
# Trọng số đã kiểm định nguyên vẹn (`v19_unified_physics_mpc`, thuần NumPy)
# ==============================================================================
_EMBEDDED_V19_ARTIFACTS: Dict[str, Any] = {embedded_repr}


# ==============================================================================
# Lớp giao tiếp với Kaggle Evaluation Inference Server
# ==============================================================================
_LOGGED_ONCE = False


class TransferPolicy(smart_buildings_inference_server.Policy):
    """Wrapper chuẩn của Kaggle gọi bộ điều khiển UnifiedPhysicsMPCV19Policy."""

    def __init__(self, building_meta_data: Dict[str, Any], action_spec: Any) -> None:
        super().__init__(building_meta_data, action_spec)
        global _LOGGED_ONCE
        if not _LOGGED_ONCE:
            a = _EMBEDDED_V19_ARTIFACTS
            gates = (
                f"wm16={{a.get('alpha_v16_wm_drift', 0.0)}}, "
                f"cool_gnn={{a.get('alpha_v16_cool_gnn', 0.0)}}, "
                f"pcr={{a.get('precond_cool_rate', 12.0)}}, "
                f"dpf={{a.get('hws_dp_floor', 0.005)}}"
            )
            print(
                f"[TransferPolicy v19_unified_physics_mpc] schema=v19_1.0 | pure_numpy=True | m3_revert+cool_psweep+unified_pulse | {{gates}}",
                flush=True,
            )
            _LOGGED_ONCE = True
        self._policy = UnifiedPhysicsMPCV19Policy(
            building_meta_data, action_spec, artifacts=_EMBEDDED_V19_ARTIFACTS
        )

    def get_action(self, obs: np.ndarray) -> Dict[str, Any]:
        return self._policy.get_action(obs)


smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run()
'''

NOTEBOOK_INTRO_MD = """# NeurIPS 2026 Smart Buildings — Kaggle Submission Notebook (`v19_unified_physics_mpc`)

> **Kiến trúc `v19` (Nền `v18` + 3 Cải tiến Vật lý Thống nhất, 100% Pure NumPy):**
> 1. **Fix 1 (M3 Terminal Revert):** khôi phục `relax_zone_loads_kkt_terminal` & `should_kkt_coast_terminal` (`v10`/`v17`), thu hồi hoàn toàn `-0.12%` trên `fairbanks_1`.
> 2. **Fix 2 (Cooling Economic Static Pressure Sweep):** đối ngẫu với quét áp suất tĩnh sưởi `v17`, hạ áp suất quạt khi `occupied` làm mát thuần mà `max(t_hats) <= comfort_hi + 0.5`.
> 3. **Fix 3 (Unified Cold-Heating & Chiller-ON Cooling Charge-and-Coast):** giữ nguyên sưởi ấm (`v18`), mở đa áp suất `p <= 1200 Pa`, `k=2..5` cho sưởi lạnh (`t_out < 273 K`), và nạp xung làm mát `t_sa_p in (base_tsa, sat_lo)` CHỈ KHI Chiller BẬT & trời nóng (`base_tsa < base_tm - 0.05`, `t_out > comfort_hi - 0.5`)."""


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
        return {}
    keep_keys = (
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
        "precond_cool_rate",
        "hws_dp_floor",
        "v16_world_model",
        "alpha_v16_wm_drift",
        "alpha_v16_cool_gnn",
    )
    return {k: raw[k] for k in keep_keys if k in raw}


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
                "id": "v19-unified-physics-mpc-intro",
                "metadata": {},
                "source": [l + "\n" for l in NOTEBOOK_INTRO_MD.splitlines()[:-1]]
                + [NOTEBOOK_INTRO_MD.splitlines()[-1]],
            },
            {
                "cell_type": "code",
                "id": "v19-unified-physics-mpc-submit-code",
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
    ap = argparse.ArgumentParser(description="Bundle v19_unified_physics_mpc for offline Kaggle submission.")
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--out-script", type=Path, default=DEFAULT_OUT_SCRIPT)
    ap.add_argument("--out-notebook", type=Path, default=DEFAULT_OUT_NOTEBOOK)
    args = ap.parse_args()
    s, n = build_submission_files(args.weights, args.out_script, args.out_notebook)
    print(f"[OK] Generated {s} ({len(s.read_text(encoding='utf-8').splitlines())} lines)")
    print(f"[OK] Generated {n} ({n.stat().st_size} bytes)")
