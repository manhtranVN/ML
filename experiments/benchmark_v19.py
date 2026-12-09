"""Bộ kiểm thử & đối đầu `v19_unified_physics_mpc` vs `v18_multiday_physics_mpc` & `v17_ilc_physics_mpc`."""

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
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import importlib.util
import inspect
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
from smart_buildings.policies.v10_energy_mpc.ahu_mpc import (
    relax_zone_loads_kkt_terminal,
    should_kkt_coast_terminal,
)
from smart_buildings.policies.v10_energy_mpc.hws_opt import PlantIdentifier
from smart_buildings.policies.v17_ilc_physics_mpc import ILCPhysicsMPCV17Policy
from smart_buildings.policies.v17_ilc_physics_mpc.physics_v17 import (
    optimize_hws_v17,
    solve_vav_commands_v17,
    update_economic_ilc_v17,
)
from smart_buildings.policies.v18_multiday_physics_mpc import MultidayPhysicsMPCV18Policy
from smart_buildings.policies.v18_multiday_physics_mpc.physics_v18 import (
    eval_ahu_multiday_coldsoak_v18,
    plan_mindamper_pulse_v18,
)
from smart_buildings.policies.v19_unified_physics_mpc import UnifiedPhysicsMPCV19Policy
from smart_buildings.policies.v19_unified_physics_mpc.physics_v19 import (
    plan_ahu_airside_v19,
    plan_unified_pulse_v19,
)
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

ROOT = Path(__file__).resolve().parent.parent
LOADER_PATH = ROOT / "submissions" / "kaggle_submit_v19_loader.py"
NOTEBOOK_PATH = ROOT / "submissions" / "SmartBuildings_v19_Submit.ipynb"
DEFAULT_WEIGHTS = ROOT / "models" / "v16_adaptive_gnn_mpc_weights.json"
V17_SUMMARY_PATH = ROOT / "results" / "benchmark_v17" / "summary.json"
DEFAULT_OUT_PATH = ROOT / "results" / "benchmark_v19" / "summary.json"

ALLOWED_LOADER_IMPORTS = frozenset({"__future__", "math", "re", "typing", "numpy", "kaggle_evaluation"})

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

REGRESSION_A = ("building_train_1/atlanta_2", "smart_buildings/training_scenarios/building_train_1/atlanta_2/config.gin")
REGRESSION_B = ("building_train_7/fairbanks_7", "smart_buildings/training_scenarios/building_train_7/fairbanks_7/config.gin")
CHECK2B_SCENARIO = ("building_train_2/fairbanks_2", "smart_buildings/training_scenarios/building_train_2/fairbanks_2/config.gin")

OOD_VAL_SCENARIOS = [
    ("building_0502/fairbanks_3", "val_data/scenarios/building_0502/fairbanks_3/config.gin"),
    ("building_0502/minneapolis_1", "val_data/scenarios/building_0502/minneapolis_1/config.gin"),
]

AUDITED_FUNCTIONS = {
    "relax_zone_loads_kkt_terminal": relax_zone_loads_kkt_terminal,
    "should_kkt_coast_terminal": should_kkt_coast_terminal,
    "plan_ahu_airside_v19": plan_ahu_airside_v19,
    "plan_unified_pulse_v19": plan_unified_pulse_v19,
    "plan_mindamper_pulse_v18": plan_mindamper_pulse_v18,
    "eval_ahu_multiday_coldsoak_v18": eval_ahu_multiday_coldsoak_v18,
    "optimize_hws_v17": optimize_hws_v17,
    "solve_vav_commands_v17": solve_vav_commands_v17,
    "update_economic_ilc_v17": update_economic_ilc_v17,
}


def _make_policy(policy_name: str, meta: dict[str, Any], spec: Any, v16_art: dict[str, Any] | None) -> Any:
    if policy_name == "v17_ilc_physics_mpc":
        return ILCPhysicsMPCV17Policy(meta, spec, artifacts=v16_art)
    if policy_name == "v18_multiday_physics_mpc":
        return MultidayPhysicsMPCV18Policy(meta, spec, artifacts=v16_art)
    if policy_name == "v19_unified_physics_mpc":
        return UnifiedPhysicsMPCV19Policy(meta, spec, artifacts=v16_art)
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


def _audit_ast_call_sites() -> list[str]:
    """Kiểm tra tĩnh mọi lời gọi hàm khóa keyword trong `v19` & loader để loại bỏ lỗi `TypeError` runtime."""
    checked: list[str] = []
    targets = [
        ROOT / "smart_buildings" / "policies" / "v19_unified_physics_mpc" / "physics_v19.py",
        ROOT / "smart_buildings" / "policies" / "v19_unified_physics_mpc" / "policy.py",
        LOADER_PATH,
    ]
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                fn = AUDITED_FUNCTIONS.get(node.func.id)
                if fn is None:
                    continue
                sig = inspect.signature(fn)
                pos_count = len(node.args)
                has_star = any(isinstance(a, ast.Starred) for a in node.args)
                has_kwstar = any(kw.arg is None for kw in node.keywords)
                if not has_star and not has_kwstar:
                    params = list(sig.parameters.values())
                    for kw in node.keywords:
                        assert kw.arg in sig.parameters, (
                            f"Unknown kwarg '{kw.arg}' for '{node.func.id}' at {path.name}:{node.lineno}"
                        )
                    req_pos = sum(
                        1
                        for p in params
                        if p.default is inspect.Parameter.empty
                        and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                    )
                    kw_names = {kw.arg for kw in node.keywords if kw.arg}
                    missing = [
                        p.name
                        for idx, p in enumerate(params)
                        if idx >= pos_count
                        and p.default is inspect.Parameter.empty
                        and p.name not in kw_names
                        and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
                    ]
                    assert not missing, (
                        f"Missing required args {missing} for '{node.func.id}' at {path.name}:{node.lineno} (req_pos={req_pos})"
                    )
                checked.append(f"{path.name}:{node.lineno}:{node.func.id}")
    assert checked, "No call sites found in static AST audit!"
    return checked


def _load_loader_policy_objects() -> tuple[type[Any], dict[str, Any]]:
    saved_ke = sys.modules.get("kaggle_evaluation")
    saved_si = sys.modules.get("kaggle_evaluation.smart_buildings_inference_server")
    saved_mod = sys.modules.get("_kaggle_submit_v19_loader_parity")

    fake_ke = types.ModuleType("kaggle_evaluation")
    fake_si = types.ModuleType("kaggle_evaluation.smart_buildings_inference_server")

    class _DummyPolicy:
        def __init__(self, building_meta_data: dict[str, Any], action_spec: Any) -> None:
            pass

    class _DummyServer:
        def __init__(self, policy_cls: type[Any]) -> None:
            self.policy_cls = policy_cls

        def run(self) -> None:
            pass

    fake_si.Policy = _DummyPolicy
    fake_si.SmartBuildingsInferenceServer = _DummyServer
    fake_ke.smart_buildings_inference_server = fake_si
    sys.modules["kaggle_evaluation"] = fake_ke
    sys.modules["kaggle_evaluation.smart_buildings_inference_server"] = fake_si

    try:
        spec = importlib.util.spec_from_file_location("_kaggle_submit_v19_loader_parity", LOADER_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_kaggle_submit_v19_loader_parity"] = mod
        spec.loader.exec_module(mod)
        return mod.UnifiedPhysicsMPCV19Policy, dict(mod._EMBEDDED_V19_ARTIFACTS)
    finally:
        for name, old in (
            ("kaggle_evaluation", saved_ke),
            ("kaggle_evaluation.smart_buildings_inference_server", saved_si),
            ("_kaggle_submit_v19_loader_parity", saved_mod),
        ):
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


def run_check0_purity_and_parity(v16_art: dict[str, Any] | None, num_steps: int = 200) -> dict[str, Any]:
    print("\n=== CHECK 0: AST Purity, Call-Site Audit & Bit-for-Bit Parity (v19 vs Kaggle Submit) ===", flush=True)
    loader_src = LOADER_PATH.read_text(encoding="utf-8")
    script_imports = _check_ast_imports(loader_src, str(LOADER_PATH))

    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 1
    nb_src = "".join(code_cells[0]["source"])
    nb_imports = _check_ast_imports(nb_src, str(NOTEBOOK_PATH))
    assert nb_src.strip() == loader_src.strip(), "Notebook code diverges from loader script!"
    call_sites = _audit_ast_call_sites()
    print(
        f"  [PASS] AST Purity   | imports={script_imports} | forbidden=[] | nb_sync=True | call_sites={len(call_sites)}",
        flush=True,
    )

    bundled_cls, embedded_art = _load_loader_policy_objects()
    parity_rows: list[dict[str, Any]] = []
    for scenario_name, cfg_rel in CHECK0_SCENARIOS:
        gin_path = ROOT / cfg_rel
        env = load_hybrid_environment(str(gin_path))
        env._metrics_path = None
        meta = create_building_meta_data(env, gin_path.parent)
        spec = env.action_spec()

        pol_ref = UnifiedPhysicsMPCV19Policy(meta, spec, artifacts=v16_art)
        pol_ldr = bundled_cls(meta, spec, artifacts=embedded_art)

        obs, _ = env.reset()
        max_cont_diff = 0.0
        max_disc_diff = 0
        steps_checked = 0
        for _ in range(num_steps):
            act_ref = pol_ref.get_action(obs)
            act_ldr = pol_ldr.get_action(obs)
            max_cont_diff = max(
                max_cont_diff, float(np.max(np.abs(act_ref["continuous_action"] - act_ldr["continuous_action"])))
            )
            max_disc_diff = max(
                max_disc_diff, int(np.max(np.abs(act_ref["discrete_action"] - act_ldr["discrete_action"])))
            )
            steps_checked += 1
            obs, _, term, trunc, _ = env.step(validate_action(act_ref, spec))
            if term or trunc:
                break

        assert max_cont_diff == 0.0 and max_disc_diff == 0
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
        "audited_call_sites": len(call_sites),
        "parity": parity_rows,
    }


def run_check1_latency_and_plant_id(v16_art: dict[str, Any] | None, num_steps: int = 100) -> dict[str, Any]:
    print("\n=== CHECK 1: 104-Zone Latency & PlantIdentifier ===", flush=True)
    cfg_rel = "smart_buildings/training_scenarios/building_train_5/singapore_4/config.gin"
    gin_path = ROOT / cfg_rel
    env = load_hybrid_environment(str(gin_path))
    env._metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()

    t_init0 = time.perf_counter()
    policy = UnifiedPhysicsMPCV19Policy(meta, spec, artifacts=v16_art)
    init_ms = (time.perf_counter() - t_init0) * 1000.0

    obs, _ = env.reset()
    step_ms: list[float] = []
    for _ in range(num_steps):
        t0 = time.perf_counter()
        raw_action = policy.get_action(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        obs, _, terminated, truncated, _ = env.step(validate_action(raw_action, spec))
        if terminated or truncated:
            break

    mean_ms = float(np.mean(step_ms))
    p99_ms = float(np.percentile(step_ms, 99))
    max_ms = float(np.max(step_ms))
    assert mean_ms < 12.0 and p99_ms < 20.0
    print(
        f"  [PASS] Latency      | singapore_4 init_graph={init_ms:.1f}ms | "
        f"step mean={mean_ms:.3f}ms p99={p99_ms:.3f}ms max={max_ms:.3f}ms",
        flush=True,
    )
    del env, meta, policy, obs
    gc.collect()

    fb_gin = ROOT / "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin"
    env_fb = load_hybrid_environment(str(fb_gin))
    env_fb._metrics_path = None
    meta_fb = create_building_meta_data(env_fb, fb_gin.parent)
    spec_fb = env_fb.action_spec()
    pol_fb = UnifiedPhysicsMPCV19Policy(meta_fb, spec_fb, artifacts=v16_art)
    obs_fb, _ = env_fb.reset()
    for _ in range(25):
        act_fb = pol_fb.get_action(obs_fb)
        obs_fb, _, term, trunc, _ = env_fb.step(validate_action(act_fb, spec_fb))
        if term or trunc:
            break
    boiler_detected = pol_fb.plant_id.has_boiler_tank
    assert boiler_detected is True
    del env_fb, meta_fb, pol_fb, obs_fb
    gc.collect()

    pid_ashp = PlantIdentifier()
    res_step0 = pid_ashp.update(340.0, 340.0)
    pid_ashp.prev_tw_cmd = 310.0
    res_step1 = pid_ashp.update(310.0, 310.0)
    assert res_step1 is False
    print(
        f"  [PASS] PlantID      | fairbanks_1(Boiler)={boiler_detected} | "
        f"synthetic_ASHP(step0={res_step0}, step1={res_step1})",
        flush=True,
    )
    return {
        "init_graph_ms": init_ms,
        "mean_ms": mean_ms,
        "p99_ms": p99_ms,
        "max_ms": max_ms,
        "boiler_detected_fairbanks_1": boiler_detected,
        "ashp_detected_synthetic": res_step1,
    }


def _run_episode(
    scenario_name: str,
    cfg_rel: str,
    policy_name: str,
    num_steps: int,
    v16_art: dict[str, Any] | None,
) -> dict[str, Any]:
    gin_path = ROOT / cfg_rel
    env = load_hybrid_environment(str(gin_path))
    env._metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    policy = _make_policy(policy_name, meta, spec, v16_art)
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
    rewards = np.asarray(tracker.rewards, dtype=np.float64)
    mae_zero = float(-np.mean(rewards))
    if steps_actual >= 216 + 288:
        n_full_days = (steps_actual - 216) // 288
        full_day_mae = float(-np.mean(rewards[216 : 216 + n_full_days * 288]))
    else:
        full_day_mae = mae_zero

    pw = float(tracker.productivity_weight)
    ew = float(tracker.energy_weight)
    cw = float(tracker.carbon_weight)
    w_prod = w_eng = w_carb = 0.0
    occ_steps = gt0 = gt2 = 0

    for rc, ztemps in zip(tracker.reward_components, tracker.zone_temps):
        w_prod += -pw * float(rc["normalized_productivity_regret"])
        w_eng += ew * float(rc["normalized_energy_cost"])
        w_carb += cw * float(rc["normalized_carbon_emission"])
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
        "full_day_mae": full_day_mae,
        "w_prod_loss": w_prod / max(steps_actual, 1),
        "w_eng_loss": w_eng / max(steps_actual, 1),
        "w_carb_loss": w_carb / max(steps_actual, 1),
        "exc_gt0_pct": (100.0 * gt0 / occ_steps) if occ_steps > 0 else 0.0,
        "exc_gt2_pct": (100.0 * gt2 / occ_steps) if occ_steps > 0 else 0.0,
        "plant_has_boiler_tank": policy.plant_id.has_boiler_tank,
    }
    del env, meta, policy, tracker, obs
    gc.collect()
    print(
        f"  [DONE] {scenario_name:28s} | {policy_name:23s} | mae={res['mae_zero']:.6f} full={full_day_mae:.6f} "
        f"prod={res['w_prod_loss']:.5f} eng={res['w_eng_loss']:.5f} carb={res['w_carb_loss']:.5f} "
        f"exc>0={res['exc_gt0_pct']:.2f}% ({elapsed_s:.1f}s)",
        flush=True,
    )
    return res


def _print_comparison(title: str, rows: list[dict[str, Any]], policies: list[str]) -> None:
    print(f"\n=== {title} ===", flush=True)
    header = (
        f"  {'Scenario':28s} | {'Policy':23s} | {'MAE_zero':>9s} | "
        f"{'prod':>8s} | {'eng':>8s} | {'carb':>8s} | {'exc>0%':>7s} | {'ms':>6s}"
    )
    print(header, flush=True)
    print("  " + "-" * (len(header) - 2), flush=True)
    by_scen: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_scen.setdefault(r["scenario"], {})[r["policy"]] = r
    for scen_name, pmap in by_scen.items():
        for pol in policies:
            if pol not in pmap:
                continue
            r = pmap[pol]
            print(
                f"  {scen_name:28s} | {pol:23s} | {r['mae_zero']:9.6f} | "
                f"{r['w_prod_loss']:8.5f} | {r['w_eng_loss']:8.5f} | "
                f"{r['w_carb_loss']:8.5f} | {r['exc_gt0_pct']:6.2f}% | {r['mean_ms']:6.2f}",
                flush=True,
            )
    if len(by_scen) > 1:
        print("  " + "-" * (len(header) - 2), flush=True)
        for pol in policies:
            sub = [r for r in rows if r["policy"] == pol]
            if not sub:
                continue
            print(
                f"  {'MEAN':28s} | {pol:23s} | {np.mean([r['mae_zero'] for r in sub]):9.6f} | "
                f"{np.mean([r['w_prod_loss'] for r in sub]):8.5f} | "
                f"{np.mean([r['w_eng_loss'] for r in sub]):8.5f} | "
                f"{np.mean([r['w_carb_loss'] for r in sub]):8.5f} | "
                f"{np.mean([r['exc_gt0_pct'] for r in sub]):6.2f}% | "
                f"{np.mean([r['mean_ms'] for r in sub]):6.2f}",
                flush=True,
            )


def _run_episode_worker(job: tuple[str, str, str, int, str | None]) -> dict[str, Any]:
    scenario_name, cfg_rel, policy_name, num_steps, weights_str = job
    art = json.loads(Path(weights_str).read_text(encoding="utf-8")) if weights_str and Path(weights_str).is_file() else None
    return _run_episode(scenario_name, cfg_rel, policy_name, num_steps, art)


def _run_batch(jobs: list[tuple[str, str, str, int, str | None]], workers: int) -> dict[tuple[str, str, int], dict[str, Any]]:
    if not jobs:
        return {}
    if workers <= 1 or len(jobs) == 1:
        rows = [_run_episode_worker(j) for j in jobs]
    else:
        rows = []
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            futs = [ex.submit(_run_episode_worker, j) for j in jobs]
            for fut in as_completed(futs):
                rows.append(fut.result())
    return {(r["scenario"], r["policy"], r["steps"]): r for r in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark v19_unified_physics_mpc vs v18 & v17.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--steps-5d", type=int, default=1440)
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 2, 8))
    parser.add_argument("--reuse-v17", type=str, default=str(V17_SUMMARY_PATH))
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT_PATH))
    parser.add_argument("--fast", action="store_true", help="Only run Check 0 and Check 1.")
    args = parser.parse_args()

    v16_art = json.loads(args.weights.read_text(encoding="utf-8")) if args.weights.is_file() else None
    w_str = str(args.weights) if args.weights.is_file() else None
    check0 = run_check0_purity_and_parity(v16_art, num_steps=200)
    check1 = run_check1_latency_and_plant_id(v16_art, num_steps=100)
    if args.fast:
        print("\n[FAST PASS] Check 0 & Check 1 complete.", flush=True)
        return

    cache: dict[tuple[str, str], dict[str, Any]] = {}
    if args.reuse_v17 and Path(args.reuse_v17).is_file():
        prev = json.loads(Path(args.reuse_v17).read_text(encoding="utf-8"))
        for sec in ("check2", "regression_atlanta_2_10d", "regression_fairbanks_7_5d", "check2b_large_buildings", "ood_val_5d"):
            for r in prev.get(sec, []):
                if r.get("policy") == "v17_ilc_physics_mpc" and r.get("steps") == args.steps_5d:
                    cache[(r["scenario"], "v17_ilc_physics_mpc")] = r

    policies = [
        "v17_ilc_physics_mpc",
        "v18_multiday_physics_mpc",
        "v19_unified_physics_mpc",
    ]

    all_specs: list[tuple[str, str, str, int]] = []
    for s, c in CHECK2_SCENARIOS:
        all_specs.append(("check2", s, c, args.steps_5d))
    all_specs.append(("regression_a", REGRESSION_A[0], REGRESSION_A[1], args.steps_5d))
    all_specs.append(("regression_b", REGRESSION_B[0], REGRESSION_B[1], args.steps_5d))
    all_specs.append(("check2b", CHECK2B_SCENARIO[0], CHECK2B_SCENARIO[1], args.steps_5d))
    for s, c in OOD_VAL_SCENARIOS:
        if (ROOT / c).is_file():
            all_specs.append(("ood", s, c, args.steps_5d))

    pending_jobs: list[tuple[str, str, str, int, str | None]] = []
    cached_rows: dict[tuple[str, str, int], dict[str, Any]] = {}
    for _, scen, cfg, steps in all_specs:
        for pol in policies:
            ck = (scen, pol)
            if ck in cache and cache[ck].get("steps") == steps:
                r = dict(cache[ck])
                cached_rows[(scen, pol, steps)] = r
                print(f"  [CACH] {scen:28s} | {pol:23s} | mae={r['mae_zero']:.6f}", flush=True)
            elif (scen, pol, steps, w_str) not in [(j[0], j[2], j[3], j[4]) for j in pending_jobs]:
                pending_jobs.append((scen, cfg, pol, steps, w_str))

    print(f"\n=== Running {len(pending_jobs)} episodes with workers={args.workers} ===", flush=True)
    results_map = {**cached_rows, **_run_batch(pending_jobs, args.workers)}

    check2_rows = [results_map[(s, p, args.steps_5d)] for s, _ in CHECK2_SCENARIOS for p in policies]
    _print_comparison("CHECK 2: 4 Diverse Climates (5d = 1440 steps)", check2_rows, policies)

    atl_rows = [results_map[(REGRESSION_A[0], p, args.steps_5d)] for p in policies]
    _print_comparison("REGRESSION A: atlanta_2 (5d = 1440 steps)", atl_rows, policies)

    fb7_rows = [results_map[(REGRESSION_B[0], p, args.steps_5d)] for p in policies]
    _print_comparison("REGRESSION B: fairbanks_7 (5d = 1440 steps)", fb7_rows, policies)

    fb2_rows = [results_map[(CHECK2B_SCENARIO[0], p, args.steps_5d)] for p in policies]
    _print_comparison("CHECK 2b: fairbanks_2 (5d = 1440 steps)", fb2_rows, policies)

    ood_rows = [
        results_map[(s, p, args.steps_5d)]
        for s, c in OOD_VAL_SCENARIOS
        if (ROOT / c).is_file()
        for p in policies
    ]
    if ood_rows:
        _print_comparison("CHECK 3: Unseen OOD val_data (5d = 1440 steps)", ood_rows, policies)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "check0": check0,
                "check1": check1,
                "check2": check2_rows,
                "regression_atlanta_2_5d": atl_rows,
                "regression_fairbanks_7_5d": fb7_rows,
                "check2b_fairbanks_2_5d": fb2_rows,
                "ood_val_5d": ood_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
