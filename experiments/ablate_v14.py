"""Kiểm thử tách cơ chế (Causal Ablation) cho `v14_rl_energy_mpc` CHỈ trên `train_data/`.

Kiểm chứng độc lập từng cơ chế M1–M4 trên 4 kịch bản Check-2 (`fairbanks_1`, `phoenix_4`,
`singapore_4`, `denver_7` — TUYỆT ĐỐI KHÔNG đọc `val_data/`) với môi trường CRN sạch mỗi rollout,
sau đó tự động chạy tổ hợp `M_all_winners` gồm chỉ những cơ chế vừa giảm Check-2 Mean
vừa không làm hồi quy `eng+carb` trên `fairbanks_1`.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action
from smart_buildings.policies.v14_rl_energy_mpc import DEFAULT_V14_FLAGS, RLEnergyMPCV14Policy
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

ROOT = Path(__file__).resolve().parents[1]
V13_WEIGHTS = ROOT / "models" / "v13_gnn_rl_mpc_weights.json"
DEFAULT_V13_SUMMARY = ROOT / "results" / "benchmark_v13" / "summary.json"
OUT_PATH = ROOT / "results" / "ablate_v14" / "summary.json"

CHECK2_SCENARIOS = [
    ("building_train_1/fairbanks_1", "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin"),
    ("building_train_8/phoenix_4", "smart_buildings/training_scenarios/building_train_8/phoenix_4/config.gin"),
    ("building_train_5/singapore_4", "smart_buildings/training_scenarios/building_train_5/singapore_4/config.gin"),
    ("building_train_1/denver_7", "smart_buildings/training_scenarios/building_train_1/denver_7/config.gin"),
]
STEPS = 1440


def _run_one_worker(task: tuple[str, str, str, dict[str, Any]]) -> dict[str, Any]:
    variant, sc_name, cfg_rel, artifacts = task
    assert "val_data" not in cfg_rel.lower(), f"FORBIDDEN: {cfg_rel}"
    t0 = time.perf_counter()
    gin_path = ROOT / cfg_rel
    env = load_hybrid_environment(str(gin_path))
    env._metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    pol = RLEnergyMPCV14Policy(meta, spec, artifacts=artifacts)
    tr = SimulationTracker(env, capture_snapshots=False)

    obs, _ = env.reset()
    step_ms: list[float] = []
    for _ in range(STEPS):
        ts = time.perf_counter()
        act = pol.get_action(obs)
        step_ms.append((time.perf_counter() - ts) * 1000.0)
        obs, _, term, trunc, _ = tr.step(validate_action(act, spec))
        if term or trunc:
            break

    rc = tr.reward_components
    pw, ew, cw = tr.productivity_weight, tr.energy_weight, tr.carbon_weight
    p_loss = float(np.mean([-pw * r["normalized_productivity_regret"] for r in rc]))
    e_loss = float(np.mean([ew * r["normalized_energy_cost"] for r in rc]))
    c_loss = float(np.mean([cw * r["normalized_carbon_emission"] for r in rc]))
    mae = p_loss + e_loss + c_loss

    del env, meta, spec, pol, tr, obs
    gc.collect()
    return {
        "variant": variant,
        "scenario": sc_name,
        "mae": mae,
        "prod": p_loss,
        "eng": e_loss,
        "carb": c_loss,
        "ec": e_loss + c_loss,
        "mean_ms": float(np.mean(step_ms)),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def _load_v13_baseline(summary_path: Path) -> dict[str, dict[str, Any]] | None:
    if not summary_path.is_file():
        return None
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for row in data.get("check2", []):
        if row.get("policy") == "v13_gnn_rl_mpc":
            sc = row["scenario"]
            e = float(row["w_eng_loss"])
            c = float(row["w_carb_loss"])
            out[sc] = {
                "variant": "v13_base",
                "scenario": sc,
                "mae": float(row["mae_zero"]),
                "prod": float(row["w_prod_loss"]),
                "eng": e,
                "carb": c,
                "ec": e + c,
                "mean_ms": float(row["mean_ms"]),
                "elapsed_s": 0.0,
            }
    return out if len(out) == len(CHECK2_SCENARIOS) else None


def main() -> None:
    ap = argparse.ArgumentParser(description="Causal Ablation M1-M4 for v14_rl_energy_mpc (train_data ONLY).")
    ap.add_argument("--reuse-v13", type=Path, default=DEFAULT_V13_SUMMARY)
    ap.add_argument("--max-workers", type=int, default=2)
    args = ap.parse_args()

    t_all = time.perf_counter()
    base_weights = json.loads(V13_WEIGHTS.read_text(encoding="utf-8"))

    variants: list[tuple[str, dict[str, float]]] = [
        ("M1_only", {"m1_econ_pressure": 1.0, "m1_prod_mult": 1.0}),
        ("M2_only", {"m2_eco_shutoff": 1.0, "m2_eco_mult": 0.75, "m2_max_dev_k": 0.40}),
        ("M3_only", {"m3_kkt_exact": 1.0, "m3_kkt_max_steps": 12.0, "m3_max_pred_dev_k": 0.85}),
        ("M4_only", {"m4_phys_precond": 1.0}),
    ]

    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    v13_cached = _load_v13_baseline(args.reuse_v13)
    if v13_cached is not None:
        grouped["v13_base"] = v13_cached
        print(f"[CACHE] Reusing v13_base from {args.reuse_v13}", flush=True)
    else:
        variants.insert(0, ("v13_base", {}))

    def _build_art(flag_overrides: dict[str, float]) -> dict[str, Any]:
        art = json.loads(json.dumps(base_weights))
        fl = dict(DEFAULT_V14_FLAGS)
        fl.update(flag_overrides)
        art["v14_flags"] = fl
        return art

    with ProcessPoolExecutor(max_workers=args.max_workers) as pool:
        tasks = [
            (vname, sc_name, cfg_rel, _build_art(vflags))
            for vname, vflags in variants
            for sc_name, cfg_rel in CHECK2_SCENARIOS
        ]
        for res in pool.map(_run_one_worker, tasks):
            grouped.setdefault(res["variant"], {})[res["scenario"]] = res
            print(
                f"  [{res['variant']:13s}] {res['scenario']:28s} | mae={res['mae']:.6f} "
                f"(prod={res['prod']:.5f}, ec={res['ec']:.5f}) [{res['elapsed_s']}s]",
                flush=True,
            )

        base_map = grouped["v13_base"]
        base_mean = float(np.mean([base_map[sc]["mae"] for sc, _ in CHECK2_SCENARIOS]))
        base_fb1_ec = base_map["building_train_1/fairbanks_1"]["ec"]

        win_flags: dict[str, float] = {}
        winner_names: list[str] = []
        vflag_lookup = dict(variants)
        for vname in ("M1_only", "M2_only", "M3_only", "M4_only"):
            vm = grouped[vname]
            v_mean = float(np.mean([vm[sc]["mae"] for sc, _ in CHECK2_SCENARIOS]))
            v_fb1_ec = vm["building_train_1/fairbanks_1"]["ec"]
            if v_mean < base_mean - 1e-6 and v_fb1_ec <= base_fb1_ec + 5e-6:
                win_flags.update(vflag_lookup[vname])
                winner_names.append(vname)

        if len(winner_names) >= 2:
            print(f"\n=== Running M_all_winners ({'+'.join(winner_names)}) ===", flush=True)
            combo_tasks = [
                ("M_all_winners", sc_name, cfg_rel, _build_art(win_flags))
                for sc_name, cfg_rel in CHECK2_SCENARIOS
            ]
            for res in pool.map(_run_one_worker, combo_tasks):
                grouped.setdefault("M_all_winners", {})[res["scenario"]] = res
                print(
                    f"  [M_all_winners] {res['scenario']:28s} | mae={res['mae']:.6f} "
                    f"(prod={res['prod']:.5f}, ec={res['ec']:.5f}) [{res['elapsed_s']}s]",
                    flush=True,
                )

    print("\n=== SUMMARY: v14 Causal Ablation (Check-2 4 Climates, 5d, ZERO val_data) ===", flush=True)
    header = "  Variant       | Mean MAE | vs_v13   | fairbanks1 | phoenix_4 | singapore4 | denver_7"
    print(header, flush=True)
    print("  " + "-" * (len(header) - 2), flush=True)
    base_mean = float(np.mean([grouped["v13_base"][sc]["mae"] for sc, _ in CHECK2_SCENARIOS]))
    order = ["v13_base", "M1_only", "M2_only", "M3_only", "M4_only"] + (
        ["M_all_winners"] if "M_all_winners" in grouped else []
    )
    summary_means: dict[str, float] = {}
    for vn in order:
        gm = grouped[vn]
        m = float(np.mean([gm[sc]["mae"] for sc, _ in CHECK2_SCENARIOS]))
        summary_means[vn] = m
        rel_pct = (m - base_mean) / max(base_mean, 1e-8) * 100.0
        print(
            f"  {vn:13s} | {m:.6f} | {rel_pct:+6.3f}% | "
            f"{gm['building_train_1/fairbanks_1']['mae']:.6f}   | "
            f"{gm['building_train_8/phoenix_4']['mae']:.6f}  | "
            f"{gm['building_train_5/singapore_4']['mae']:.6f}   | "
            f"{gm['building_train_1/denver_7']['mae']:.6f}",
            flush=True,
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps(
            {
                "elapsed_s": round(time.perf_counter() - t_all, 1),
                "winners": winner_names,
                "win_flags": win_flags,
                "means": summary_means,
                "variants": grouped,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[SAVED] {OUT_PATH} in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
