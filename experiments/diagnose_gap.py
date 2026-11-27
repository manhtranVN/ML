"""Deep 5-day (1440-step) diagnostic comparing pid_water vs adaptive_v1 on 3 killer scenarios."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings.evaluate import (
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.policies.adaptive_hvac_v1 import AdaptiveHVACPolicy
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

POLICY_CLASSES = {
    "pid_water": PIDWaterResetPolicy,
    "adaptive_v1": AdaptiveHVACPolicy,
}

KILLER_SCENARIOS = [
    ("building_train_1", "fairbanks_1"),
    ("building_train_8", "phoenix_4"),
    ("building_train_5", "singapore_4"),
]

HOUR_BUCKETS = [
    ("00-04", 0, 4),
    ("04-06", 4, 6),
    ("06-10", 6, 10),
    ("10-14", 10, 14),
    ("14-19", 14, 19),
    ("19-24", 19, 24),
]


def _diagnose_one(task: tuple[str, str, str, int]) -> dict[str, Any]:
    building, weather, policy_key, num_steps = task
    cfg = (
        PROJECT_ROOT
        / "smart_buildings"
        / "training_scenarios"
        / building
        / weather
        / "config.gin"
    )
    env = load_hybrid_environment(cfg)
    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    meta = create_building_meta_data(env, cfg.parent)
    spec = env.action_spec()
    policy = POLICY_CLASSES[policy_key](meta, spec)

    n_ahu = len(meta["temp_indices"])
    temp_indices = list(meta["temp_indices"])
    pressure_indices = list(meta["pressure_indices"])[:n_ahu]
    recirc_indices = list(meta["recirculation_indices"])[:n_ahu]
    c_lo, c_hi = [float(x) for x in meta["comfort_temp_window"]]

    any_ahu_on: list[bool] = []
    hws_on: list[bool] = []
    running_sat_k: list[float] = []
    running_p_pa: list[float] = []
    running_recirc: list[float] = []

    t0 = time.perf_counter()
    tracker.reset()
    obs = tracker.last_obs
    for _ in range(num_steps):
        raw = policy.get_action(obs)
        act = validate_action(raw, spec)
        disc = act["discrete_action"]
        cont = act["continuous_action"]

        ahu_flags = disc[:n_ahu] > 0
        any_ahu_on.append(bool(np.any(ahu_flags)))
        hws_on.append(bool(disc[-1] > 0) if len(disc) > n_ahu else False)
        for idx_a, is_on in enumerate(ahu_flags):
            if is_on:
                running_sat_k.append(285.0 + (float(cont[temp_indices[idx_a]]) + 1.0) * 10.0)
                if idx_a < len(pressure_indices):
                    running_p_pa.append((float(cont[pressure_indices[idx_a]]) + 1.0) * 1000.0)
                if idx_a < len(recirc_indices):
                    running_recirc.append(min(0.7, (float(cont[recirc_indices[idx_a]]) + 1.0) * 0.5))

        obs, _, terminated, truncated, _ = tracker.step(act)
        if terminated or truncated:
            break
    elapsed = time.perf_counter() - t0

    n = len(tracker.rewards)
    rewards = np.asarray(tracker.rewards, dtype=np.float64)
    occs = np.asarray(tracker.occupancy, dtype=np.float64)
    rcs = tracker.reward_components
    ztemps = np.asarray(tracker.zone_temps, dtype=np.float64)
    hours = np.asarray([ts.hour for ts in tracker.timestamps], dtype=np.int32)

    prod_arr = np.asarray([float(r.get("normalized_productivity_regret", 0.0)) for r in rcs])
    eng_arr = np.asarray([float(r.get("normalized_energy_cost", 0.0)) for r in rcs])
    carb_arr = np.asarray([float(r.get("normalized_carbon_emission", 0.0)) for r in rcs])
    elec_usd = float(sum(float(r.get("electricity_energy_cost", 0.0)) for r in rcs))
    gas_usd = float(sum(float(r.get("natural_gas_energy_cost", 0.0)) for r in rcs))

    total_reward = float(np.sum(rewards))
    total_loss = -total_reward
    mae_zero = abs(total_reward / max(n, 1))

    w_prod_loss = float(0.6 * np.sum(-prod_arr))
    w_eng_loss = float(0.2 * np.sum(eng_arr))
    w_carb_loss = float(0.2 * np.sum(carb_arr))

    occ_mask = occs > 0.0
    unocc_mask = ~occ_mask
    occ_steps = int(np.sum(occ_mask))
    unocc_steps = int(np.sum(unocc_mask))

    occ_loss = float(-np.sum(rewards[occ_mask])) if occ_steps > 0 else 0.0
    unocc_loss = float(-np.sum(rewards[unocc_mask])) if unocc_steps > 0 else 0.0

    # Excursion quantiles on occupied steps.
    if occ_steps > 0:
        zt_occ = ztemps[occ_mask]
        dev_occ = np.maximum(0.0, np.maximum(c_lo - zt_occ, zt_occ - c_hi))
        worst_dev = np.max(dev_occ, axis=1)
        exc_gt0 = float(np.mean(worst_dev > 1e-4)) * 100.0
        exc_gt1 = float(np.mean(worst_dev > 1.0)) * 100.0
        exc_gt2 = float(np.mean(worst_dev > 2.0)) * 100.0
        exc_gt5 = float(np.mean(worst_dev > 5.0)) * 100.0
        worst_cold_k = float(np.min(zt_occ))
        worst_hot_k = float(np.max(zt_occ))
    else:
        exc_gt0 = exc_gt1 = exc_gt2 = exc_gt5 = 0.0
        worst_cold_k = worst_hot_k = 0.0

    # 24-hour profile by bucket.
    hourly_buckets = {}
    for label, h0, h1 in HOUR_BUCKETS:
        mask = (hours >= h0) & (hours < h1)
        cnt = int(np.sum(mask))
        if cnt > 0:
            hourly_buckets[label] = {
                "steps": cnt,
                "mean_loss": float(-np.mean(rewards[mask])),
                "mean_w_prod": float(0.6 * np.mean(-prod_arr[mask])),
                "mean_w_ec": float(0.2 * np.mean(eng_arr[mask] + carb_arr[mask])),
            }
        else:
            hourly_buckets[label] = {"steps": 0, "mean_loss": 0.0, "mean_w_prod": 0.0, "mean_w_ec": 0.0}

    result = {
        "scenario": f"{building}/{weather}",
        "weather": weather,
        "policy": policy_key,
        "steps": n,
        "elapsed_s": elapsed,
        "total_reward": total_reward,
        "mae_zero": mae_zero,
        "w_prod_loss": w_prod_loss,
        "w_eng_loss": w_eng_loss,
        "w_carb_loss": w_carb_loss,
        "pct_prod": 100.0 * w_prod_loss / max(total_loss, 1e-12),
        "pct_eng": 100.0 * w_eng_loss / max(total_loss, 1e-12),
        "pct_carb": 100.0 * w_carb_loss / max(total_loss, 1e-12),
        "elec_usd": elec_usd,
        "gas_usd": gas_usd,
        "occ_steps": occ_steps,
        "unocc_steps": unocc_steps,
        "occ_loss": occ_loss,
        "unocc_loss": unocc_loss,
        "pct_occ_loss": 100.0 * occ_loss / max(total_loss, 1e-12),
        "pct_unocc_loss": 100.0 * unocc_loss / max(total_loss, 1e-12),
        "occ_mean_loss": occ_loss / max(occ_steps, 1),
        "unocc_mean_loss": unocc_loss / max(unocc_steps, 1),
        "occ_w_eng": float(0.2 * np.sum(eng_arr[occ_mask])) if occ_steps else 0.0,
        "unocc_w_eng": float(0.2 * np.sum(eng_arr[unocc_mask])) if unocc_steps else 0.0,
        "occ_w_carb": float(0.2 * np.sum(carb_arr[occ_mask])) if occ_steps else 0.0,
        "unocc_w_carb": float(0.2 * np.sum(carb_arr[unocc_mask])) if unocc_steps else 0.0,
        "exc_gt0_pct": exc_gt0,
        "exc_gt1_pct": exc_gt1,
        "exc_gt2_pct": exc_gt2,
        "exc_gt5_pct": exc_gt5,
        "worst_cold_k": worst_cold_k,
        "worst_hot_k": worst_hot_k,
        "ahu_on_pct": 100.0 * float(np.mean(any_ahu_on)),
        "hws_on_pct": 100.0 * float(np.mean(hws_on)),
        "mean_sat_k_when_on": float(np.mean(running_sat_k)) if running_sat_k else 0.0,
        "mean_p_pa_when_on": float(np.mean(running_p_pa)) if running_p_pa else 0.0,
        "mean_recirc_when_on": float(np.mean(running_recirc)) if running_recirc else 0.0,
        "hourly_buckets": hourly_buckets,
    }

    del env, tracker, policy
    gc.collect()
    return result


def main() -> None:
    num_steps = 1440  # 5 full days (Sun 06:00 -> Fri 06:00)
    tasks = [
        (b, w, p, num_steps)
        for b, w in KILLER_SCENARIOS
        for p in ("pid_water", "adaptive_v1")
    ]
    print(f"=== Deep 5-Day Diagnostic ({len(tasks)} runs, max_workers=2, {num_steps} steps) ===", flush=True)
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        futures = [ex.submit(_diagnose_one, t) for t in tasks]
        for fut in as_completed(futures):
            r = fut.result()
            rows.append(r)
            print(
                f"  done {r['scenario']:30s} {r['policy']:12s} | "
                f"MAE={r['mae_zero']:.5f} (Prod={r['pct_prod']:.0f}% E={r['pct_eng']:.0f}% C={r['pct_carb']:.0f}%) | "
                f"Occ={r['pct_occ_loss']:.0f}% Unocc={r['pct_unocc_loss']:.0f}% ({r['elapsed_s']:.1f}s)",
                flush=True,
            )

    wall = time.perf_counter() - t0
    by_sc: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_sc.setdefault(r["scenario"], {})[r["policy"]] = r

    print("\n=== SUMMARY TABLE (1440 steps = 5 days) ===")
    for b, w in KILLER_SCENARIOS:
        sc = f"{b}/{w}"
        pw = by_sc[sc]["pid_water"]
        v1 = by_sc[sc]["adaptive_v1"]
        gain = 100.0 * (pw["mae_zero"] - v1["mae_zero"]) / pw["mae_zero"]
        print(f"\n--- {sc} (gain vs pid_water: {gain:+.2f}%) ---")
        for r in (pw, v1):
            print(
                f"  {r['policy']:12s}: MAE={r['mae_zero']:.5f} (rew={r['total_reward']:.1f}) | "
                f"wProd={r['w_prod_loss']:.1f}({r['pct_prod']:.0f}%) "
                f"wEng={r['w_eng_loss']:.1f}({r['pct_eng']:.0f}%) "
                f"wCarb={r['w_carb_loss']:.1f}({r['pct_carb']:.0f}%) | "
                f"elec=${r['elec_usd']:.0f} gas=${r['gas_usd']:.0f}"
            )
            print(
                f"    Occ({r['occ_steps']}): loss={r['occ_loss']:.1f}({r['pct_occ_loss']:.0f}%) | "
                f"Unocc({r['unocc_steps']}): loss={r['unocc_loss']:.1f}({r['pct_unocc_loss']:.0f}%) "
                f"[wE={r['unocc_w_eng']:.1f} wC={r['unocc_w_carb']:.1f}]"
            )
            print(
                f"    Excursions(occ): >0K={r['exc_gt0_pct']:.1f}% >1K={r['exc_gt1_pct']:.1f}% "
                f">2K={r['exc_gt2_pct']:.1f}% >5K={r['exc_gt5_pct']:.1f}% | "
                f"T_occ=[{r['worst_cold_k']:.1f}, {r['worst_hot_k']:.1f}] K"
            )
            print(
                f"    Equip: AHU_on={r['ahu_on_pct']:.1f}% HWS_on={r['hws_on_pct']:.1f}% "
                f"SAT={r['mean_sat_k_when_on']:.1f}K P={r['mean_p_pa_when_on']:.0f}Pa Rec={r['mean_recirc_when_on']:.2f}"
            )
            b_str = " | ".join(
                f"{lbl}:{r['hourly_buckets'][lbl]['mean_loss']:.3f}"
                f"(P={r['hourly_buckets'][lbl]['mean_w_prod']:.3f},EC={r['hourly_buckets'][lbl]['mean_w_ec']:.3f})"
                for lbl, _, _ in HOUR_BUCKETS
            )
            print(f"    Hours: {b_str}")

    out_dir = PROJECT_ROOT / "results" / "diagnose_gap"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps({"num_steps": num_steps, "wall_seconds": wall, "runs": rows}, indent=2)
    )
    print(f"\nSaved full diagnostic report to {out_dir / 'summary.json'} (wall={wall:.1f}s)")


if __name__ == "__main__":
    main()
