"""Huấn luyện 4-khí hậu Closed-Loop RL-MPC cho `v14_rl_energy_mpc` (ZERO `val_data/` leakage).

Quy trình:
1. Nạp nền `models/v13_gnn_rl_mpc_weights.json` (oat_forecaster, geom_prior, gnn_policy,
   alpha_zone_cool=0.5) + cơ chế vật lý đã chứng minh qua ablation `m4_phys_precond_heat=1.0`
   (`m4_max_heat_rate=30.0, m4_cap_safety=0.55`).
2. Tối ưu vòng kín trực tiếp trên 4 khí hậu huấn luyện (`atlanta_1`, `phoenix_4`, `fairbanks_8`,
   `denver_6`) bằng Antithetic OpenAI-ES (CRN môi trường mới từng rollout) cho `EnergyControlGNNHead`
   (`precond_zone_head`, `heat_zone_head`, `plant_head`).
3. Cổng kiểm định tách kênh trên unseen `building_train_7` (576 bước) kèm rào chắn Energy+Carbon
   (`fb7_ec_rel <= 0.0002`) và rào chắn 5 ngày Boiler mùa đông (`building_train_1/fairbanks_1`, 1440 bước)
   để lọc chính xác từng cổng RL (`alpha_rl_precond`, `alpha_rl_heat`, `alpha_rl_precond_lag`, `alpha_rl_hrem`).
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
from smart_buildings.policies.v14_rl_energy_mpc import (
    DEFAULT_V14_FLAGS,
    EnergyControlGNNHead,
    RLEnergyMPCV14Policy,
)
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

ROOT = Path(__file__).resolve().parents[1]
V13_WEIGHTS = ROOT / "models" / "v13_gnn_rl_mpc_weights.json"
DEFAULT_OUT = ROOT / "models" / "v14_rl_energy_mpc_weights.json"

TRAIN_4CLIMATE_SCENARIOS = [
    ("building_train_8/atlanta_1", "smart_buildings/training_scenarios/building_train_8/atlanta_1/config.gin"),
    ("building_train_8/phoenix_4", "smart_buildings/training_scenarios/building_train_8/phoenix_4/config.gin"),
    ("building_train_8/fairbanks_8", "smart_buildings/training_scenarios/building_train_8/fairbanks_8/config.gin"),
    ("building_train_8/denver_6", "smart_buildings/training_scenarios/building_train_8/denver_6/config.gin"),
]

HOLDOUT_B7_SCENARIOS = [
    ("building_train_7/fairbanks_7", "smart_buildings/training_scenarios/building_train_7/fairbanks_7/config.gin"),
    ("building_train_7/denver_5", "smart_buildings/training_scenarios/building_train_7/denver_5/config.gin"),
    ("building_train_7/phoenix_3", "smart_buildings/training_scenarios/building_train_7/phoenix_3/config.gin"),
]

WINTER_BOILER_GUARD_SCENARIO = (
    "building_train_1/fairbanks_1",
    "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin",
)

RL_GATE_FLAGS = (
    "alpha_rl_precond",
    "alpha_rl_heat",
    "alpha_rl_precond_lag",
    "alpha_rl_hrem",
)


def _make_fresh_env(cfg_rel: str) -> tuple[Any, dict[str, Any], Any]:
    gin_path = ROOT / cfg_rel
    assert "val_data" not in str(gin_path).lower(), "FORBIDDEN: val_data access!"
    env = load_hybrid_environment(str(gin_path))
    env._metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    return env, meta, spec


def _eval_episode_worker(task: tuple[str, int, dict[str, Any]]) -> dict[str, float]:
    cfg_rel, steps, artifacts = task
    env, meta, spec = _make_fresh_env(cfg_rel)
    pol = RLEnergyMPCV14Policy(meta, spec, artifacts=artifacts)
    tr = SimulationTracker(env, capture_snapshots=False)
    obs, _ = env.reset()
    for _ in range(steps):
        act = pol.get_action(obs)
        obs, _, term, trunc, _ = tr.step(validate_action(act, spec))
        if term or trunc:
            break
    rc = tr.reward_components
    pw, ew, cw = tr.productivity_weight, tr.energy_weight, tr.carbon_weight
    p_loss = float(np.mean([-pw * r["normalized_productivity_regret"] for r in rc]))
    e_loss = float(np.mean([ew * r["normalized_energy_cost"] for r in rc]))
    c_loss = float(np.mean([cw * r["normalized_carbon_emission"] for r in rc]))
    del env, meta, spec, pol, tr, obs
    gc.collect()
    return {"mae": p_loss + e_loss + c_loss, "prod": p_loss, "eng": e_loss, "carb": c_loss}


def _eval_policy_mean_rel(
    pool: ProcessPoolExecutor,
    scenarios: list[tuple[str, str]],
    steps: int,
    base_results: dict[str, dict[str, float]],
    artifacts: dict[str, Any],
) -> tuple[float, dict[str, dict[str, float]]]:
    futs = [(nm, pool.submit(_eval_episode_worker, (cfg, steps, artifacts))) for nm, cfg in scenarios]
    res = {nm: fut.result() for nm, fut in futs}
    rels = []
    prod_pen = 0.0
    for nm, r in res.items():
        b = base_results[nm]
        rels.append((r["mae"] - b["mae"]) / max(b["mae"], 1e-8))
        if r["prod"] - b["prod"] > 0.00010:
            prod_pen += 5.0 * (r["prod"] - b["prod"] - 0.00010)
    return float(np.mean(rels)) + prod_pen, res


def _es_optimize_v14(
    pool: ProcessPoolExecutor,
    head: EnergyControlGNNHead,
    include_l1: bool,
    base_artifacts: dict[str, Any],
    train_scenarios: list[tuple[str, str]],
    train_steps: int,
    base_train_res: dict[str, dict[str, float]],
    n_gens: int,
    n_pairs: int,
    sigma: float = 0.12,
    lr: float = 0.08,
    l2_coef: float = 5e-5,
    seed: int = 2026,
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    theta = head.get_flat(include_l1=include_l1)
    dim = len(theta)
    m_adam = np.zeros(dim, dtype=np.float64)
    v_adam = np.zeros(dim, dtype=np.float64)

    best_theta = theta.copy()
    best_rel = 0.0
    all_on = {fl: 1.0 for fl in RL_GATE_FLAGS}
    print(
        f"\n=== 4-Climate Closed-Loop RL-MPC ES (dim={dim}, gens={n_gens}, pairs={n_pairs}, steps={train_steps}) ===",
        flush=True,
    )

    for gen in range(1, n_gens + 1):
        noises = rng.normal(0.0, 1.0, size=(n_pairs, dim))
        cand_thetas: list[np.ndarray] = []
        cand_futs: list[list[tuple[str, Any]]] = []
        for k_i in range(n_pairs):
            for sgn in (1.0, -1.0):
                th_cand = theta + sgn * sigma * noises[k_i]
                cand_thetas.append(th_cand)
                head.set_flat(th_cand, include_l1=include_l1)
                art = json.loads(json.dumps(base_artifacts))
                art.update(all_on)
                art["v14_energy_head"] = head.to_dict()
                futs = [(nm, pool.submit(_eval_episode_worker, (cfg, train_steps, art))) for nm, cfg in train_scenarios]
                cand_futs.append(futs)

        losses = np.zeros(2 * n_pairs, dtype=np.float64)
        for ci, futs in enumerate(cand_futs):
            rels = []
            ppen = 0.0
            for nm, fut in futs:
                r = fut.result()
                b = base_train_res[nm]
                rels.append((r["mae"] - b["mae"]) / max(b["mae"], 1e-8))
                if r["prod"] - b["prod"] > 0.00010:
                    ppen += 5.0 * (r["prod"] - b["prod"] - 0.00010)
            raw_rel = float(np.mean(rels)) + ppen
            losses[ci] = raw_rel + l2_coef * float(np.mean(cand_thetas[ci] ** 2))
            if raw_rel < best_rel:
                best_rel = raw_rel
                best_theta = cand_thetas[ci].copy()

        ranks = np.argsort(np.argsort(-losses))
        shaped = (ranks.astype(np.float64) / max(len(losses) - 1, 1)) - 0.5
        grad = np.zeros(dim, dtype=np.float64)
        for ci in range(n_pairs):
            grad += (shaped[2 * ci] - shaped[2 * ci + 1]) * noises[ci]
        grad /= (2.0 * n_pairs * sigma)

        m_adam = 0.8 * m_adam + 0.2 * grad
        v_adam = 0.99 * v_adam + 0.01 * (grad * grad)
        mh = m_adam / (1.0 - 0.8**gen)
        vh = v_adam / (1.0 - 0.99**gen)
        theta = theta + lr * mh / (np.sqrt(vh) + 1e-8)

        head.set_flat(theta, include_l1=include_l1)
        art_eval = json.loads(json.dumps(base_artifacts))
        art_eval.update(all_on)
        art_eval["v14_energy_head"] = head.to_dict()
        mean_rel, _ = _eval_policy_mean_rel(pool, train_scenarios, train_steps, base_train_res, art_eval)
        if mean_rel < best_rel:
            best_rel = mean_rel
            best_theta = theta.copy()
        print(
            f"  gen {gen:02d}/{n_gens} | center_rel={mean_rel*100:+.3f}% | best_rel={best_rel*100:+.3f}%",
            flush=True,
        )

    head.set_flat(best_theta, include_l1=include_l1)
    return best_theta, best_rel


def _calibrate_v14_holdout_gates(
    pool: ProcessPoolExecutor,
    base_artifacts: dict[str, Any],
    base_b7_res: dict[str, dict[str, float]],
) -> tuple[dict[str, float], dict[str, Any]]:
    print("\n=== Unseen Holdout Gate (building_train_7 + EC Guard + 5d Winter Boiler Guard) ===", flush=True)
    selected: dict[str, float] = {fl: 0.0 for fl in RL_GATE_FLAGS}
    ablation_log: dict[str, Any] = {}
    cur_best_rel = 0.0
    base_fb7 = base_b7_res["building_train_7/fairbanks_7"]["mae"]
    base_fb7_ec = (
        base_b7_res["building_train_7/fairbanks_7"]["eng"]
        + base_b7_res["building_train_7/fairbanks_7"]["carb"]
    )
    base_fb1_mae: float | None = None

    for flag in RL_GATE_FLAGS:
        best_a = 0.0
        per_a: dict[str, Any] = {}
        for a_val in (0.5, 1.0):
            art_test = json.loads(json.dumps(base_artifacts))
            art_test.update(selected)
            art_test[flag] = a_val
            rel_b7, res_b7 = _eval_policy_mean_rel(pool, HOLDOUT_B7_SCENARIOS, 576, base_b7_res, art_test)
            mean_mae = float(np.mean([r["mae"] for r in res_b7.values()]))
            fb7_rel = (res_b7["building_train_7/fairbanks_7"]["mae"] - base_fb7) / max(base_fb7, 1e-8)
            fb7_ec = (
                res_b7["building_train_7/fairbanks_7"]["eng"]
                + res_b7["building_train_7/fairbanks_7"]["carb"]
            )
            fb7_ec_rel = (fb7_ec - base_fb7_ec) / max(base_fb7_ec, 1e-8)
            per_a[str(a_val)] = {
                "rel_pct": rel_b7 * 100.0,
                "fb7_rel_pct": fb7_rel * 100.0,
                "fb7_ec_rel_pct": fb7_ec_rel * 100.0,
                "mean_mae": mean_mae,
                "scenarios": res_b7,
            }
            print(
                f"  Gate {flag:20s}={a_val}: b7_rel={rel_b7*100:+.3f}% | "
                f"fb7_rel={fb7_rel*100:+.3f}% | fb7_ec={fb7_ec_rel*100:+.3f}% (mean={mean_mae:.6f})",
                flush=True,
            )
            passed_b7 = rel_b7 < cur_best_rel - 1e-4 and fb7_rel <= 0.0005 and fb7_ec_rel <= 0.0002
            if passed_b7:
                if base_fb1_mae is None:
                    art_base = json.loads(json.dumps(base_artifacts))
                    art_base.update({fl: 0.0 for fl in RL_GATE_FLAGS})
                    base_fb1_mae = pool.submit(
                        _eval_episode_worker, (WINTER_BOILER_GUARD_SCENARIO[1], 1440, art_base)
                    ).result()["mae"]
                cand_fb1_mae = pool.submit(
                    _eval_episode_worker, (WINTER_BOILER_GUARD_SCENARIO[1], 1440, art_test)
                ).result()["mae"]
                per_a[str(a_val)]["fb1_5d_base_mae"] = base_fb1_mae
                per_a[str(a_val)]["fb1_5d_mae"] = cand_fb1_mae
                print(
                    f"    [Winter Boiler Guard 5d {WINTER_BOILER_GUARD_SCENARIO[0]}] "
                    f"cand={cand_fb1_mae:.6f} vs base={base_fb1_mae:.6f}",
                    flush=True,
                )
                if cand_fb1_mae > base_fb1_mae + 1e-6:
                    per_a[str(a_val)]["rejected_by_winter_boiler_guard"] = True
                    passed_b7 = False
            if passed_b7:
                cur_best_rel = rel_b7
                best_a = a_val
        selected[flag] = best_a
        ablation_log[flag] = {"chosen": best_a, "trials": per_a}
    return selected, ablation_log


def main() -> None:
    ap = argparse.ArgumentParser(description="Train 4-climate RL-MPC for v14_rl_energy_mpc (zero val_data leakage).")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--mode", choices=("local", "kaggle"), default="local")
    ap.add_argument("--max-workers", type=int, default=2)
    ap.add_argument("--n-gens", type=int, default=None)
    ap.add_argument("--n-pairs", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--full-l1", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    v13_art = json.loads(V13_WEIGHTS.read_text(encoding="utf-8"))
    v14_flags = dict(DEFAULT_V14_FLAGS)
    v14_flags.update(
        {
            "m4_phys_precond_heat": 1.0,
            "m4_phys_precond_cool": 0.0,
            "m4_max_heat_rate": 30.0,
            "m4_cap_safety": 0.55,
        }
    )

    n_gens = args.n_gens if args.n_gens is not None else (10 if args.mode == "kaggle" else 3)
    n_pairs = args.n_pairs if args.n_pairs is not None else (6 if args.mode == "kaggle" else 2)
    steps = args.steps if args.steps is not None else 576
    include_l1 = bool(args.full_l1 or args.mode == "kaggle")

    head = EnergyControlGNNHead()
    base_artifacts: dict[str, Any] = {
        "oat_forecaster": v13_art.get("oat_forecaster"),
        "geom_prior": v13_art.get("geom_prior"),
        "gnn_policy": v13_art.get("gnn_policy"),
        "use_graph_kalman": v13_art.get("use_graph_kalman", False),
        "alpha_eco": v13_art.get("alpha_eco", 0.0),
        "alpha_zone": v13_art.get("alpha_zone", 0.0),
        "alpha_zone_heat": v13_art.get("alpha_zone_heat", 0.0),
        "alpha_zone_cool": v13_art.get("alpha_zone_cool", 0.5),
        "alpha_plant": v13_art.get("alpha_plant", 0.0),
        "alpha_plant_hrem": v13_art.get("alpha_plant_hrem", 0.0),
        "alpha_plant_precond": v13_art.get("alpha_plant_precond", 0.0),
        "v14_flags": v14_flags,
        "v14_energy_head": head.to_dict(),
        "alpha_rl_precond": 0.0,
        "alpha_rl_heat": 0.0,
        "alpha_rl_precond_lag": 0.0,
        "alpha_rl_hrem": 0.0,
    }

    with ProcessPoolExecutor(max_workers=args.max_workers) as pool:
        print("=== Computing v14 (M4_heat) Baseline on 4 Train Climates & Holdout b7 ===", flush=True)
        tr_futs = [(nm, pool.submit(_eval_episode_worker, (cfg, steps, base_artifacts))) for nm, cfg in TRAIN_4CLIMATE_SCENARIOS]
        b7_futs = [(nm, pool.submit(_eval_episode_worker, (cfg, 576, base_artifacts))) for nm, cfg in HOLDOUT_B7_SCENARIOS]
        base_train_res = {nm: fut.result() for nm, fut in tr_futs}
        base_b7_res = {nm: fut.result() for nm, fut in b7_futs}
        for nm, r in base_train_res.items():
            print(f"  Train base | {nm:28s}: MAE={r['mae']:.6f} (prod={r['prod']:.5f})", flush=True)
        for nm, r in base_b7_res.items():
            print(f"  Hold  base | {nm:28s}: MAE={r['mae']:.6f} (prod={r['prod']:.5f})", flush=True)

        _, best_train_rel = _es_optimize_v14(
            pool,
            head,
            include_l1,
            base_artifacts,
            TRAIN_4CLIMATE_SCENARIOS,
            steps,
            base_train_res,
            n_gens=n_gens,
            n_pairs=n_pairs,
        )
        base_artifacts["v14_energy_head"] = head.to_dict()
        selected, ablation_log = _calibrate_v14_holdout_gates(pool, base_artifacts, base_b7_res)

    base_artifacts.update(selected)
    base_artifacts["metadata"] = {
        "mode": args.mode,
        "train_elapsed_s": time.perf_counter() - t_start,
        "v14_flags": v14_flags,
        "include_l1": include_l1,
        "es_best_train_rel_pct": best_train_rel * 100.0,
        "holdout_b7_gate": ablation_log,
        "selected_rl_gates": selected,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(base_artifacts, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved v14 weights to {args.out} in {time.perf_counter() - t_start:.1f}s")
    print(f"Selected v14 RL gates: {selected}")


if __name__ == "__main__":
    main()
