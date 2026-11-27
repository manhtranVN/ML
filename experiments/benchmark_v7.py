"""Bộ kiểm thử toàn diện cho gói bộ điều khiển module hóa `v7_clean`.

Các bài kiểm tra thực hiện:
  - Check 0: Kiểm tra AST purity (chỉ dùng stdlib + numpy + kaggle_evaluation) cho cả
    `submissions/kaggle_submit_v7_loader.py` và cell code của `submissions/SmartBuildings_v7_Submit.ipynb`,
    đồng thời kiểm tra khớp bit-for-bit (`max_cont_diff == 0.0`, `max_disc_diff == 0`) giữa
    `CleanEconomicMPCV7Policy` và bản bundled nộp Kaggle.
  - Check 1: Đo tốc độ suy luận trên tòa nhà lớn nhất 104 vùng (`building_train_5/singapore_4`, 100 bước),
    yêu cầu `mean_ms < 10.0` và `p99_ms < 15.0`.
  - Check 2: Đánh giá đối đầu `v5_physics` vs `v6_physics` vs `v7_clean` trên 4 kịch bản khí hậu
    (5 ngày = 1440 bước): `fairbanks_1`, `phoenix_4`, `singapore_4`, `denver_7`.
  - Regression Check A: `building_train_1/atlanta_2` (10 ngày = 2880 bước) + bóc tách `prod` từng ngày
    để xác nhận đã loại bỏ hoàn toàn spike buổi sáng thứ Hai ngày 7 của `v6`.
  - Regression Check B: `building_train_7/fairbanks_7` (5 ngày = 1440 bước) để kiểm tra lỗi
    hồi quy `prod` và `exc_gt0_pct` của `v6`.
"""

from __future__ import annotations

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import argparse
import ast
import gc
import importlib.util
import json
from pathlib import Path
import sys
import time
import types
from typing import Any

import numpy as np

from smart_buildings.evaluate import (
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.policies.economic_mpc_v5 import (
    DEFAULT_V5_PARAMS,
    EconomicMPCNeuralPolicy,
)
from smart_buildings.policies.economic_mpc_v6 import (
    DEFAULT_V6_PARAMS,
    EconomicMPCV6Policy,
)
from smart_buildings.policies.v7_clean import CleanEconomicMPCV7Policy
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

ROOT = Path(__file__).resolve().parent.parent
LOADER_PATH = ROOT / "submissions" / "kaggle_submit_v7_loader.py"
NOTEBOOK_PATH = ROOT / "submissions" / "SmartBuildings_v7_Submit.ipynb"
DEFAULT_OUT_PATH = ROOT / "results" / "benchmark_v7" / "summary.json"

ALLOWED_LOADER_IMPORTS = frozenset(
    {
        "__future__",
        "math",
        "re",
        "typing",
        "numpy",
        "kaggle_evaluation",
    }
)

CHECK0_SCENARIOS = [
    ("building_train_1/fairbanks_1", "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin"),
    ("building_train_8/phoenix_4", "smart_buildings/training_scenarios/building_train_8/phoenix_4/config.gin"),
]

CHECK2_SCENARIOS = [
    ("building_train_1/fairbanks_1", "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin"),
    ("building_train_8/phoenix_4", "smart_buildings/training_scenarios/building_train_8/phoenix_4/config.gin"),
    ("building_train_5/singapore_4", "smart_buildings/training_scenarios/building_train_5/singapore_4/config.gin"),
    ("building_train_1/denver_7", "smart_buildings/training_scenarios/building_train_1/denver_7/config.gin"),
]


def _make_policy(policy_name: str, meta: dict[str, Any], spec: Any) -> Any:
    if policy_name == "v5_physics":
        p = dict(DEFAULT_V5_PARAMS)
        p["w_ml_drift"] = 0.0
        p["w_ml_med"] = 0.0
        p["w_ml_long"] = 0.0
        return EconomicMPCNeuralPolicy(meta, spec, params=p)
    if policy_name == "v6_physics":
        p = dict(DEFAULT_V6_PARAMS)
        p["w_ml_drift"] = 0.0
        p["w_ml_med"] = 0.0
        p["w_ml_long"] = 0.0
        return EconomicMPCV6Policy(meta, spec, params=p)
    if policy_name == "v7_clean":
        return CleanEconomicMPCV7Policy(meta, spec)
    raise ValueError(f"Unknown policy: {policy_name}")


def _check_ast_imports(source: str, label: str) -> list[str]:
    tree = ast.parse(source, filename=label)
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    forbidden = sorted(imports - ALLOWED_LOADER_IMPORTS)
    assert not forbidden, f"Forbidden imports in {label}: {forbidden}"
    return sorted(imports)


def _load_loader_policy_class() -> type[Any]:
    saved_ke = sys.modules.get("kaggle_evaluation")
    saved_si = sys.modules.get("kaggle_evaluation.smart_buildings_inference_server")
    saved_mod = sys.modules.get("_kaggle_submit_v7_loader_parity")

    fake_ke = types.ModuleType("kaggle_evaluation")
    fake_si = types.ModuleType("kaggle_evaluation.smart_buildings_inference_server")

    class _DummyPolicy:
        def __init__(self, building_meta_data: Any, action_spec: Any) -> None:
            pass

    class _DummyServer:
        def __init__(self, policy_cls: Any) -> None:
            self.policy_cls = policy_cls

        def run(self) -> None:
            return None

    fake_si.Policy = _DummyPolicy  # type: ignore[attr-defined]
    fake_si.SmartBuildingsInferenceServer = _DummyServer  # type: ignore[attr-defined]
    fake_ke.smart_buildings_inference_server = fake_si  # type: ignore[attr-defined]

    sys.modules["kaggle_evaluation"] = fake_ke
    sys.modules["kaggle_evaluation.smart_buildings_inference_server"] = fake_si
    try:
        spec = importlib.util.spec_from_file_location("_kaggle_submit_v7_loader_parity", LOADER_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_kaggle_submit_v7_loader_parity"] = mod
        spec.loader.exec_module(mod)
        return mod.CleanEconomicMPCV7Policy
    finally:
        if saved_mod is None:
            sys.modules.pop("_kaggle_submit_v7_loader_parity", None)
        else:
            sys.modules["_kaggle_submit_v7_loader_parity"] = saved_mod
        if saved_ke is None:
            sys.modules.pop("kaggle_evaluation", None)
        else:
            sys.modules["kaggle_evaluation"] = saved_ke
        if saved_si is None:
            sys.modules.pop("kaggle_evaluation.smart_buildings_inference_server", None)
        else:
            sys.modules["kaggle_evaluation.smart_buildings_inference_server"] = saved_si


def run_check0_purity_and_parity(num_steps: int = 200) -> dict[str, Any]:
    print("\n=== CHECK 0: AST Purity & Bit-for-Bit Parity (v7_clean vs Kaggle Submit) ===", flush=True)
    script_src = LOADER_PATH.read_text(encoding="utf-8")
    script_imports = _check_ast_imports(script_src, str(LOADER_PATH))

    nb_obj = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [c for c in nb_obj["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 1, f"Expected 1 code cell in {NOTEBOOK_PATH}"
    nb_code = "".join(code_cells[0]["source"])
    nb_imports = _check_ast_imports(nb_code, f"{NOTEBOOK_PATH}#cell_code")
    assert nb_code.strip() == script_src.strip(), "Notebook code diverges from loader script!"
    print(f"  [PASS] AST Purity   | imports={script_imports} | forbidden=[] | nb_sync=True", flush=True)

    bundled_cls = _load_loader_policy_class()
    parity_rows: list[dict[str, Any]] = []
    for scenario_name, cfg_rel in CHECK0_SCENARIOS:
        gin_path = ROOT / cfg_rel
        env = load_hybrid_environment(str(gin_path))
        env._metrics_path = None
        meta = create_building_meta_data(env, gin_path.parent)
        spec = env.action_spec()

        pol_ref = CleanEconomicMPCV7Policy(meta, spec)
        pol_ldr = bundled_cls(meta, spec)

        obs, _ = env.reset()
        max_cont_diff = 0.0
        max_disc_diff = 0
        steps_checked = 0
        for _ in range(num_steps):
            act_ref = pol_ref.get_action(obs)
            act_ldr = pol_ldr.get_action(obs)
            cdiff = float(np.max(np.abs(act_ref["continuous_action"] - act_ldr["continuous_action"])))
            ddiff = int(np.max(np.abs(act_ref["discrete_action"] - act_ldr["discrete_action"])))
            max_cont_diff = max(max_cont_diff, cdiff)
            max_disc_diff = max(max_disc_diff, ddiff)
            steps_checked += 1

            obs, _, terminated, truncated, _ = env.step(validate_action(act_ref, spec))
            if terminated or truncated:
                break

        assert max_cont_diff == 0.0, f"{scenario_name} parity cont diff={max_cont_diff}"
        assert max_disc_diff == 0, f"{scenario_name} parity disc diff={max_disc_diff}"
        parity_rows.append(
            {
                "scenario": scenario_name,
                "steps_checked": steps_checked,
                "max_cont_diff": max_cont_diff,
                "max_disc_diff": max_disc_diff,
                "passed": True,
            }
        )
        print(
            f"  [PASS] Bit Parity   | {scenario_name:28s} ({steps_checked} steps) | "
            f"max_cont_diff={max_cont_diff} max_disc_diff={max_disc_diff}",
            flush=True,
        )
        del env, meta, pol_ref, pol_ldr, obs
        gc.collect()

    return {
        "script_imports": script_imports,
        "notebook_imports": nb_imports,
        "parity": parity_rows,
    }


def run_check1_latency_104z(num_steps: int = 100) -> dict[str, Any]:
    print("\n=== CHECK 1: 104-Zone Inference Latency & Contract Safety ===", flush=True)
    cfg_rel = "smart_buildings/training_scenarios/building_train_5/singapore_4/config.gin"
    gin_path = ROOT / cfg_rel
    env = load_hybrid_environment(str(gin_path))
    env._metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    policy = CleanEconomicMPCV7Policy(meta, spec)

    obs, _ = env.reset()
    step_ms: list[float] = []
    for _ in range(num_steps):
        t0 = time.perf_counter()
        raw_action = policy.get_action(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)

        cont = raw_action["continuous_action"]
        disc = raw_action["discrete_action"]
        assert cont.dtype == np.float32 and np.all(np.isfinite(cont))
        assert np.all((cont >= -1.0) & (cont <= 1.0))
        assert disc.dtype == np.int32 and np.all((disc == 0) | (disc == 1))
        obs, _, terminated, truncated, _ = env.step(validate_action(raw_action, spec))
        if terminated or truncated:
            break

    mean_ms = float(np.mean(step_ms))
    p99_ms = float(np.percentile(step_ms, 99))
    max_ms = float(np.max(step_ms))
    n_zones = len(meta.get("zone_temp_indices", []))
    assert mean_ms < 10.0, f"104-zone mean latency {mean_ms:.3f} ms >= 10.0 ms"
    assert p99_ms < 15.0, f"104-zone p99 latency {p99_ms:.3f} ms >= 15.0 ms"
    print(
        f"  [PASS] 104z Latency | building_train_5/singapore_4 ({n_zones} zones, {len(step_ms)} steps) | "
        f"mean={mean_ms:.3f}ms p99={p99_ms:.3f}ms max={max_ms:.3f}ms",
        flush=True,
    )
    del env, meta, policy, obs
    gc.collect()
    return {
        "scenario": "building_train_5/singapore_4",
        "n_zones": n_zones,
        "steps": len(step_ms),
        "mean_ms": mean_ms,
        "p99_ms": p99_ms,
        "max_ms": max_ms,
    }


def _run_episode(
    scenario_name: str,
    cfg_rel: str,
    policy_name: str,
    num_steps: int,
    per_day_prod: bool = False,
) -> dict[str, Any]:
    gin_path = ROOT / cfg_rel
    env = load_hybrid_environment(str(gin_path))
    env._metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    policy = _make_policy(policy_name, meta, spec)
    tracker = SimulationTracker(env, capture_snapshots=False)

    comfort_lo, comfort_hi = map(float, meta["comfort_temp_window"])
    obs, _ = env.reset()
    t0 = time.perf_counter()
    step_ms: list[float] = []
    for _ in range(num_steps):
        ts = time.perf_counter()
        act = policy.get_action(obs)
        step_ms.append((time.perf_counter() - ts) * 1000.0)
        obs, _, terminated, truncated, _ = tracker.step(validate_action(act, spec))
        if terminated or truncated:
            break
    elapsed_s = time.perf_counter() - t0

    steps_actual = len(tracker.rewards)
    total_reward = float(sum(tracker.rewards))
    mae_zero = -total_reward / max(steps_actual, 1)

    pw = float(tracker.productivity_weight)
    ew = float(tracker.energy_weight)
    cw = float(tracker.carbon_weight)
    w_prod = w_eng = w_carb = 0.0
    occ_steps = gt0 = gt2 = 0
    day_prod: dict[int, float] = {}
    day_cnt: dict[int, int] = {}

    for idx, (rc, ztemps) in enumerate(zip(tracker.reward_components, tracker.zone_temps)):
        dp = -pw * float(rc["normalized_productivity_regret"])
        de = ew * float(rc["normalized_energy_cost"])
        dc = cw * float(rc["normalized_carbon_emission"])
        w_prod += dp
        w_eng += de
        w_carb += dc
        if per_day_prod:
            d_idx = idx // 288
            day_prod[d_idx] = day_prod.get(d_idx, 0.0) + dp
            day_cnt[d_idx] = day_cnt.get(d_idx, 0) + 1
        if float(rc["total_occupancy"]) > 0.0 and ztemps:
            occ_steps += 1
            max_dev = max(0.0, comfort_lo - float(min(ztemps)), float(max(ztemps)) - comfort_hi)
            if max_dev > 0.0:
                gt0 += 1
            if max_dev > 2.0:
                gt2 += 1

    res: dict[str, Any] = {
        "scenario": scenario_name,
        "policy": policy_name,
        "steps": steps_actual,
        "elapsed_s": elapsed_s,
        "mean_ms": float(np.mean(step_ms)) if step_ms else 0.0,
        "mae_zero": mae_zero,
        "w_prod_loss": w_prod / max(steps_actual, 1),
        "w_eng_loss": w_eng / max(steps_actual, 1),
        "w_carb_loss": w_carb / max(steps_actual, 1),
        "exc_gt0_pct": (100.0 * gt0 / occ_steps) if occ_steps > 0 else 0.0,
        "exc_gt2_pct": (100.0 * gt2 / occ_steps) if occ_steps > 0 else 0.0,
    }
    if per_day_prod:
        res["day_prod_mean"] = {
            str(k): day_prod[k] / max(day_cnt[k], 1) for k in sorted(day_prod.keys())
        }
    del env, meta, policy, tracker, obs
    gc.collect()
    print(
        f"  [DONE] {scenario_name:28s} | {policy_name:11s} | mae={res['mae_zero']:.6f} "
        f"prod={res['w_prod_loss']:.5f} eng={res['w_eng_loss']:.5f} carb={res['w_carb_loss']:.5f} "
        f"exc>0={res['exc_gt0_pct']:.2f}% ({elapsed_s:.1f}s)",
        flush=True,
    )
    return res


def _print_comparison(title: str, rows: list[dict[str, Any]], policies: list[str]) -> None:
    print(f"\n=== {title} ===", flush=True)
    header = (
        f"  {'Scenario':28s} | {'Policy':11s} | {'MAE_zero':>9s} | "
        f"{'prod':>8s} | {'eng':>8s} | {'carb':>8s} | {'exc>0%':>7s} | {'ms':>6s}"
    )
    print(header, flush=True)
    print("  " + "-" * (len(header) - 2), flush=True)
    by_scen: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_scen.setdefault(r["scenario"], {})[r["policy"]] = r
    for scen_name, pmap in by_scen.items():
        for pol in policies:
            r = pmap[pol]
            print(
                f"  {scen_name:28s} | {pol:11s} | {r['mae_zero']:9.6f} | "
                f"{r['w_prod_loss']:8.5f} | {r['w_eng_loss']:8.5f} | "
                f"{r['w_carb_loss']:8.5f} | {r['exc_gt0_pct']:6.2f}% | {r['mean_ms']:6.2f}",
                flush=True,
            )
    if len(by_scen) > 1:
        print("  " + "-" * (len(header) - 2), flush=True)
        for pol in policies:
            sub = [r for r in rows if r["policy"] == pol]
            print(
                f"  {'MEAN':28s} | {pol:11s} | {np.mean([r['mae_zero'] for r in sub]):9.6f} | "
                f"{np.mean([r['w_prod_loss'] for r in sub]):8.5f} | "
                f"{np.mean([r['w_eng_loss'] for r in sub]):8.5f} | "
                f"{np.mean([r['w_carb_loss'] for r in sub]):8.5f} | "
                f"{np.mean([r['exc_gt0_pct'] for r in sub]):6.2f}% | "
                f"{np.mean([r['mean_ms'] for r in sub]):6.2f}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark suite for CleanEconomicMPCV7Policy.")
    parser.add_argument("--steps-5d", type=int, default=1440)
    parser.add_argument("--steps-10d", type=int, default=2880)
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT_PATH))
    args = parser.parse_args()

    policies = ["v5_physics", "v6_physics", "v7_clean"]
    check0 = run_check0_purity_and_parity(num_steps=200)
    check1 = run_check1_latency_104z(num_steps=100)

    check2_rows: list[dict[str, Any]] = []
    for scen_name, cfg_rel in CHECK2_SCENARIOS:
        for pol in policies:
            row = _run_episode(scen_name, cfg_rel, pol, args.steps_5d, per_day_prod=False)
            check2_rows.append(row)
    _print_comparison("CHECK 2: 4 Diverse Climates (5d = 1440 steps)", check2_rows, policies)

    atl_rows: list[dict[str, Any]] = []
    atl_cfg = "smart_buildings/training_scenarios/building_train_1/atlanta_2/config.gin"
    for pol in policies:
        atl_rows.append(
            _run_episode("building_train_1/atlanta_2", atl_cfg, pol, args.steps_10d, per_day_prod=True)
        )
    _print_comparison("REGRESSION CHECK A: atlanta_2 (10d = 2880 steps)", atl_rows, policies)
    print("\n  atlanta_2 per-day `w_prod_loss` (verify day=7 Monday spike fix):", flush=True)
    for r in atl_rows:
        d_str = " ".join(f"d{k}={v:.5f}" for k, v in r["day_prod_mean"].items())
        print(f"    {r['policy']:11s}: {d_str}", flush=True)

    fb7_rows: list[dict[str, Any]] = []
    fb7_cfg = "smart_buildings/training_scenarios/building_train_7/fairbanks_7/config.gin"
    if (ROOT / fb7_cfg).is_file():
        for pol in policies:
            fb7_rows.append(
                _run_episode("building_train_7/fairbanks_7", fb7_cfg, pol, args.steps_5d, per_day_prod=False)
            )
        _print_comparison("REGRESSION CHECK B: fairbanks_7 (5d = 1440 steps)", fb7_rows, policies)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "check0": check0,
        "check1": check1,
        "check2": check2_rows,
        "regression_atlanta_2_10d": atl_rows,
        "regression_fairbanks_7_5d": fb7_rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
