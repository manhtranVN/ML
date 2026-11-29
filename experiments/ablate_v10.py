"""Kiểm thử tách từng cơ chế (ablation) cho `v10_energy_mpc` CHỈ trên `train_data/` (Zero leakage).

Không bao giờ chạm tới `val_data/` trong bước này. Tái sử dụng kết quả `v8_paper_mpc` từ
`results/benchmark_v8/summary.json` để so sánh nhanh và chính xác.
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
import gc
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from smart_buildings.evaluate import (
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.policies.v10_energy_mpc import EnergyOptimalMPCV10Policy
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

ROOT = Path(__file__).resolve().parent.parent
V8_SUMMARY_PATH = ROOT / "results" / "benchmark_v8" / "summary.json"
DEFAULT_OUT_PATH = ROOT / "results" / "ablate_v10" / "summary.json"

CHECK2_SCENARIOS = [
    ("building_train_1/fairbanks_1", "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin", 1440),
    ("building_train_8/phoenix_4", "smart_buildings/training_scenarios/building_train_8/phoenix_4/config.gin", 1440),
    ("building_train_5/singapore_4", "smart_buildings/training_scenarios/building_train_5/singapore_4/config.gin", 1440),
    ("building_train_1/denver_7", "smart_buildings/training_scenarios/building_train_1/denver_7/config.gin", 1440),
]

EXTRA_TRAIN_SCENARIOS = [
    ("building_train_1/atlanta_2", "smart_buildings/training_scenarios/building_train_1/atlanta_2/config.gin", 2880),
    ("building_train_7/fairbanks_7", "smart_buildings/training_scenarios/building_train_7/fairbanks_7/config.gin", 1440),
]

V8_BASELINE_OVERRIDES: dict[str, float] = {
    "hws_drain_enable": 0.0,
    "free_cool_shift_max_k": 0.60,
    "free_cool_oat_gap_k": 3.50,
    "tou_precool_max_k": 0.0,
    "pulse_max_k": 0.0,
    "kkt_max_steps": 8.0,
}

ABLATION_CONFIGS: dict[str, dict[str, float]] = {
    "A_only": {**V8_BASELINE_OVERRIDES, "hws_drain_enable": 1.0},
    "B1_only": {**V8_BASELINE_OVERRIDES, "free_cool_shift_max_k": 1.50, "free_cool_oat_gap_k": 2.50},
    "B2_only": {**V8_BASELINE_OVERRIDES, "tou_precool_max_k": 1.20, "tou_precool_start_hr": 10.50},
    "C_only": {**V8_BASELINE_OVERRIDES, "pulse_max_k": 0.90, "pulse_idle_thr": 0.30},
    "D_only": {**V8_BASELINE_OVERRIDES, "kkt_max_steps": 16.0},
    "ALL_v10": {},
}


def run_episode(scenario_name: str, cfg_rel: str, params: dict[str, float] | None, num_steps: int) -> dict[str, Any]:
    gin_path = ROOT / cfg_rel
    env = load_hybrid_environment(str(gin_path))
    env._metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    policy = EnergyOptimalMPCV10Policy(meta, spec, params=params)
    tracker = SimulationTracker(env, capture_snapshots=False)
    comfort_lo, comfort_hi = map(float, meta["comfort_temp_window"])

    obs, _ = env.reset()
    t0 = time.perf_counter()
    for _ in range(num_steps):
        act = policy.get_action(obs)
        obs, _, terminated, truncated, _ = tracker.step(validate_action(act, spec))
        if terminated or truncated:
            break
    elapsed_s = time.perf_counter() - t0

    steps_actual = len(tracker.rewards)
    mae_zero = -float(sum(tracker.rewards)) / max(steps_actual, 1)
    pw = float(tracker.productivity_weight)
    ew = float(tracker.energy_weight)
    cw = float(tracker.carbon_weight)
    w_prod = w_eng = w_carb = 0.0
    occ_steps = gt0 = 0
    for rc, ztemps in zip(tracker.reward_components, tracker.zone_temps):
        w_prod += -pw * float(rc["normalized_productivity_regret"])
        w_eng += ew * float(rc["normalized_energy_cost"])
        w_carb += cw * float(rc["normalized_carbon_emission"])
        if float(rc["total_occupancy"]) > 0.0 and ztemps:
            occ_steps += 1
            if max(0.0, comfort_lo - float(min(ztemps)), float(max(ztemps)) - comfort_hi) > 0.0:
                gt0 += 1

    res = {
        "scenario": scenario_name,
        "steps": steps_actual,
        "elapsed_s": elapsed_s,
        "mae_zero": mae_zero,
        "w_prod_loss": w_prod / max(steps_actual, 1),
        "w_eng_loss": w_eng / max(steps_actual, 1),
        "w_carb_loss": w_carb / max(steps_actual, 1),
        "exc_gt0_pct": (100.0 * gt0 / occ_steps) if occ_steps > 0 else 0.0,
    }
    del env, meta, policy, tracker, obs
    gc.collect()
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablate v10_energy_mpc mechanisms on train_data only.")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["A_only", "B1_only", "B2_only", "C_only", "D_only"],
        help="Variants from ABLATION_CONFIGS or JSON file path.",
    )
    parser.add_argument("--include-extra", action="store_true", help="Also run atlanta_2 (10d) and fairbanks_7 (5d).")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT_PATH))
    args = parser.parse_args()

    v8_data = json.loads(V8_SUMMARY_PATH.read_text(encoding="utf-8"))
    v8_map: dict[str, dict[str, Any]] = {}
    for sec in ("check2", "regression_atlanta_2_10d", "regression_fairbanks_7_5d"):
        for r in v8_data.get(sec, []):
            if r.get("policy") == "v8_paper_mpc":
                v8_map[r["scenario"]] = r

    scenarios = list(CHECK2_SCENARIOS)
    if args.include_extra:
        scenarios.extend(EXTRA_TRAIN_SCENARIOS)

    all_results: dict[str, list[dict[str, Any]]] = {}
    for var in args.variants:
        if var in ABLATION_CONFIGS:
            params = ABLATION_CONFIGS[var]
        else:
            params = json.loads(Path(var).read_text(encoding="utf-8"))
        print(f"\n=== VARIANT: {var} ===", flush=True)
        rows: list[dict[str, Any]] = []
        for scen, cfg, steps in scenarios:
            r = run_episode(scen, cfg, params, steps)
            r["variant"] = var
            v8_r = v8_map.get(scen)
            d_mae = (r["mae_zero"] - v8_r["mae_zero"]) if v8_r else 0.0
            d_pct = (100.0 * d_mae / v8_r["mae_zero"]) if v8_r else 0.0
            d_ec = ((r["w_eng_loss"] + r["w_carb_loss"]) - (v8_r["w_eng_loss"] + v8_r["w_carb_loss"])) if v8_r else 0.0
            print(
                f"  {scen:28s} | mae={r['mae_zero']:.6f} ({d_pct:+.3f}%) | "
                f"prod={r['w_prod_loss']:.5f} e+c={r['w_eng_loss']+r['w_carb_loss']:.5f} (d={d_ec:+.6f}) | "
                f"exc>0={r['exc_gt0_pct']:.2f}% ({r['elapsed_s']:.1f}s)",
                flush=True,
            )
            rows.append(r)

        c2_rows = [r for r in rows if r["scenario"] in {s for s, _, _ in CHECK2_SCENARIOS}]
        c2_mean = float(np.mean([r["mae_zero"] for r in c2_rows]))
        v8_c2_mean = float(np.mean([v8_map[s]["mae_zero"] for s, _, _ in CHECK2_SCENARIOS]))
        c2_ec = float(np.mean([r["w_eng_loss"] + r["w_carb_loss"] for r in c2_rows]))
        v8_c2_ec = float(np.mean([v8_map[s]["w_eng_loss"] + v8_map[s]["w_carb_loss"] for s, _, _ in CHECK2_SCENARIOS]))
        print(
            f"  --> CHECK2 MEAN ({var}): mae={c2_mean:.6f} vs v8={v8_c2_mean:.6f} "
            f"({100.0*(c2_mean-v8_c2_mean)/v8_c2_mean:+.3f}%) | e+c={c2_ec:.6f} vs {v8_c2_ec:.6f}",
            flush=True,
        )
        all_results[var] = rows

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
