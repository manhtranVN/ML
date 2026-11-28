"""Bộ kiểm thử & đối đầu `v7_clean` (0.00969) vs `v8_paper_mpc`.

Các cổng kiểm tra:
  - Check 0: AST Purity + Notebook Sync + Bit-for-Bit Parity 200 bước.
  - Check 1: Tốc độ suy luận 104 vùng (`singapore_4`, 100 bước) + Kiểm chứng `PlantIdentifier`
             trên Boiler thật (`fairbanks_1`) và ASHP tổng hợp (`t_w_sensor == t_w_cmd`).
  - Check 2: Đối đầu `v7_clean` vs `v8_paper_mpc` trên 4 khí hậu (5d = 1440 bước).
  - Check 3 (Regression + Unseen OOD):
      + `building_train_1/atlanta_2` (10d = 2880 bước + bóc tách `prod` từng ngày)
      + `building_train_7/fairbanks_7` (5d = 1440 bước)
      + `building_0502/fairbanks_3` và `building_0502/minneapolis_1` trong `val_data/` (5d)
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
from smart_buildings.policies.v7_clean import CleanEconomicMPCV7Policy
from smart_buildings.policies.v8_paper_mpc import PaperEconomicMPCV8Policy
from smart_buildings.policies.v8_paper_mpc.hws_opt import PlantIdentifier
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

ROOT = Path(__file__).resolve().parent.parent
LOADER_PATH = ROOT / "submissions" / "kaggle_submit_v8_loader.py"
NOTEBOOK_PATH = ROOT / "submissions" / "SmartBuildings_v8_Submit.ipynb"
DEFAULT_OUT_PATH = ROOT / "results" / "benchmark_v8" / "summary.json"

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

OOD_VAL_SCENARIOS = [
    ("building_0502/fairbanks_3", "val_data/scenarios/building_0502/fairbanks_3/config.gin"),
    ("building_0502/minneapolis_1", "val_data/scenarios/building_0502/minneapolis_1/config.gin"),
]


def _make_policy(policy_name: str, meta: dict[str, Any], spec: Any) -> Any:
    if policy_name == "v7_clean":
        return CleanEconomicMPCV7Policy(meta, spec)
    if policy_name == "v8_paper_mpc":
        return PaperEconomicMPCV8Policy(meta, spec)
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
    saved_mod = sys.modules.get("_kaggle_submit_v8_loader_parity")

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
        spec = importlib.util.spec_from_file_location("_kaggle_submit_v8_loader_parity", LOADER_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_kaggle_submit_v8_loader_parity"] = mod
        spec.loader.exec_module(mod)
        return mod.PaperEconomicMPCV8Policy
    finally:
        if saved_mod is None:
            sys.modules.pop("_kaggle_submit_v8_loader_parity", None)
        else:
            sys.modules["_kaggle_submit_v8_loader_parity"] = saved_mod
        if saved_ke is None:
            sys.modules.pop("kaggle_evaluation", None)
        else:
            sys.modules["kaggle_evaluation"] = saved_ke
        if saved_si is None:
            sys.modules.pop("kaggle_evaluation.smart_buildings_inference_server", None)
        else:
            sys.modules["kaggle_evaluation.smart_buildings_inference_server"] = saved_si


def run_check0_purity_and_parity(num_steps: int = 200) -> dict[str, Any]:
    print("\n=== CHECK 0: AST Purity & Bit-for-Bit Parity (v8_paper_mpc vs Kaggle Submit) ===", flush=True)
    script_src = LOADER_PATH.read_text(encoding="utf-8")
    script_imports = _check_ast_imports(script_src, str(LOADER_PATH))

    nb_obj = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [c for c in nb_obj["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 1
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

        pol_ref = PaperEconomicMPCV8Policy(meta, spec)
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

        assert max_cont_diff == 0.0
        assert max_disc_diff == 0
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

    return {"script_imports": script_imports, "notebook_imports": nb_imports, "parity": parity_rows}


def run_check1_latency_and_plant_id(num_steps: int = 100) -> dict[str, Any]:
    print("\n=== CHECK 1: 104-Zone Latency & Boiler-vs-ASHP PlantIdentifier Verification ===", flush=True)
    # 1A. Latency on 104-zone building
    cfg_rel = "smart_buildings/training_scenarios/building_train_5/singapore_4/config.gin"
    gin_path = ROOT / cfg_rel
    env = load_hybrid_environment(str(gin_path))
    env._metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    policy = PaperEconomicMPCV8Policy(meta, spec)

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
    assert mean_ms < 10.0, f"mean_ms={mean_ms:.3f} >= 10"
    assert p99_ms < 15.0, f"p99_ms={p99_ms:.3f} >= 15"
    print(
        f"  [PASS] 104z Latency | singapore_4 ({len(step_ms)} steps) | "
        f"mean={mean_ms:.3f}ms p99={p99_ms:.3f}ms max={max_ms:.3f}ms",
        flush=True,
    )
    del env, meta, policy, obs
    gc.collect()

    # 1B. Real Boiler detection on fairbanks_1
    fb_gin = ROOT / "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin"
    env_fb = load_hybrid_environment(str(fb_gin))
    env_fb._metrics_path = None
    meta_fb = create_building_meta_data(env_fb, fb_gin.parent)
    spec_fb = env_fb.action_spec()
    pol_fb = PaperEconomicMPCV8Policy(meta_fb, spec_fb)
    obs_fb, _ = env_fb.reset()
    for _ in range(25):
        act_fb = pol_fb.get_action(obs_fb)
        obs_fb, _, term, trunc, _ = env_fb.step(validate_action(act_fb, spec_fb))
        if term or trunc:
            break
    boiler_detected = pol_fb.plant_id.has_boiler_tank
    assert boiler_detected is True, f"Expected Boiler detection True on fairbanks_1, got {boiler_detected}"
    del env_fb, meta_fb, pol_fb, obs_fb
    gc.collect()

    # 1C. Synthetic ASHP step-response detection
    pid_ashp = PlantIdentifier()
    res_step0 = pid_ashp.update(340.0, 340.0)
    pid_ashp.prev_tw_cmd = 310.0
    res_step1 = pid_ashp.update(310.0, 310.0)
    assert res_step1 is False, f"Expected ASHP detection False on instant step tracking, got {res_step1}"
    print(
        f"  [PASS] PlantID      | fairbanks_1(Boiler)={boiler_detected} | "
        f"synthetic_ASHP(step0={res_step0}, step1={res_step1})",
        flush=True,
    )
    return {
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
    if policy_name == "v8_paper_mpc":
        res["plant_has_boiler_tank"] = policy.plant_id.has_boiler_tank
    if per_day_prod:
        res["day_prod_mean"] = {
            str(k): day_prod[k] / max(day_cnt[k], 1) for k in sorted(day_prod.keys())
        }
    del env, meta, policy, tracker, obs
    gc.collect()
    print(
        f"  [DONE] {scenario_name:28s} | {policy_name:12s} | mae={res['mae_zero']:.6f} "
        f"prod={res['w_prod_loss']:.5f} eng={res['w_eng_loss']:.5f} carb={res['w_carb_loss']:.5f} "
        f"exc>0={res['exc_gt0_pct']:.2f}% ({elapsed_s:.1f}s)",
        flush=True,
    )
    return res


def _print_comparison(title: str, rows: list[dict[str, Any]], policies: list[str]) -> None:
    print(f"\n=== {title} ===", flush=True)
    header = (
        f"  {'Scenario':28s} | {'Policy':12s} | {'MAE_zero':>9s} | "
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
                f"  {scen_name:28s} | {pol:12s} | {r['mae_zero']:9.6f} | "
                f"{r['w_prod_loss']:8.5f} | {r['w_eng_loss']:8.5f} | "
                f"{r['w_carb_loss']:8.5f} | {r['exc_gt0_pct']:6.2f}% | {r['mean_ms']:6.2f}",
                flush=True,
            )
    if len(by_scen) > 1:
        print("  " + "-" * (len(header) - 2), flush=True)
        for pol in policies:
            sub = [r for r in rows if r["policy"] == pol]
            print(
                f"  {'MEAN':28s} | {pol:12s} | {np.mean([r['mae_zero'] for r in sub]):9.6f} | "
                f"{np.mean([r['w_prod_loss'] for r in sub]):8.5f} | "
                f"{np.mean([r['w_eng_loss'] for r in sub]):8.5f} | "
                f"{np.mean([r['w_carb_loss'] for r in sub]):8.5f} | "
                f"{np.mean([r['exc_gt0_pct'] for r in sub]):6.2f}% | "
                f"{np.mean([r['mean_ms'] for r in sub]):6.2f}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark v7_clean vs v8_paper_mpc.")
    parser.add_argument("--steps-5d", type=int, default=1440)
    parser.add_argument("--steps-10d", type=int, default=2880)
    parser.add_argument("--reuse-v7", type=str, default=None, help="Reuse unmodified v7_clean rows from prior JSON.")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT_PATH))
    args = parser.parse_args()

    v7_cache: dict[tuple[str, str], dict[str, Any]] = {}
    if args.reuse_v7 and Path(args.reuse_v7).is_file():
        prev = json.loads(Path(args.reuse_v7).read_text(encoding="utf-8"))
        for sec in ("check2", "regression_atlanta_2_10d", "regression_fairbanks_7_5d", "ood_val_5d"):
            for r in prev.get(sec, []):
                if r.get("policy") == "v7_clean":
                    v7_cache[(sec, r["scenario"])] = r

    policies = ["v7_clean", "v8_paper_mpc"]
    check0 = run_check0_purity_and_parity(num_steps=200)
    check1 = run_check1_latency_and_plant_id(num_steps=100)

    def _run_or_reuse(sec: str, scen: str, cfg: str, pol: str, steps: int, pd_prod: bool = False) -> dict[str, Any]:
        if pol == "v7_clean" and (sec, scen) in v7_cache and v7_cache[(sec, scen)].get("steps") == steps:
            r = dict(v7_cache[(sec, scen)])
            print(f"  [CACH] {scen:28s} | {pol:12s} | mae={r['mae_zero']:.6f}", flush=True)
            return r
        return _run_episode(scen, cfg, pol, steps, per_day_prod=pd_prod)

    check2_rows: list[dict[str, Any]] = []
    for scen_name, cfg_rel in CHECK2_SCENARIOS:
        for pol in policies:
            check2_rows.append(_run_or_reuse("check2", scen_name, cfg_rel, pol, args.steps_5d))
    _print_comparison("CHECK 2: 4 Diverse Climates (5d = 1440 steps)", check2_rows, policies)

    atl_rows: list[dict[str, Any]] = []
    atl_cfg = "smart_buildings/training_scenarios/building_train_1/atlanta_2/config.gin"
    for pol in policies:
        atl_rows.append(_run_or_reuse("regression_atlanta_2_10d", "building_train_1/atlanta_2", atl_cfg, pol, args.steps_10d, True))
    _print_comparison("REGRESSION A: atlanta_2 (10d = 2880 steps)", atl_rows, policies)
    for r in atl_rows:
        d_str = " ".join(f"d{k}={v:.5f}" for k, v in r["day_prod_mean"].items())
        print(f"    {r['policy']:12s}: {d_str}", flush=True)

    fb7_rows: list[dict[str, Any]] = []
    fb7_cfg = "smart_buildings/training_scenarios/building_train_7/fairbanks_7/config.gin"
    for pol in policies:
        fb7_rows.append(_run_or_reuse("regression_fairbanks_7_5d", "building_train_7/fairbanks_7", fb7_cfg, pol, args.steps_5d))
    _print_comparison("REGRESSION B: fairbanks_7 (5d = 1440 steps)", fb7_rows, policies)

    ood_rows: list[dict[str, Any]] = []
    for scen_name, cfg_rel in OOD_VAL_SCENARIOS:
        if (ROOT / cfg_rel).is_file():
            for pol in policies:
                ood_rows.append(_run_or_reuse("ood_val_5d", scen_name, cfg_rel, pol, args.steps_5d))
    if ood_rows:
        _print_comparison("CHECK 3: Unseen OOD val_data (5d = 1440 steps)", ood_rows, policies)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "check0": check0,
        "check1": check1,
        "check2": check2_rows,
        "regression_atlanta_2_10d": atl_rows,
        "regression_fairbanks_7_5d": fb7_rows,
        "ood_val_5d": ood_rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
