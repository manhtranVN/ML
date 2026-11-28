"""Kiểm chứng nhánh ML/DL `v9_pcnn_dpc` (PCNN + DPC) đối đầu trực tiếp với `v8_paper_mpc` (0.00965).

Các cổng kiểm tra:
  - Check 0A: Chứng minh tính đơn điệu vật lý 100% (`0` vi phạm trên 1.000 mẫu OOD).
  - Check 0B: AST Purity + Notebook Sync + Bit-for-Bit Parity (200 bước).
  - Check 1: Tốc độ 104 vùng (`singapore_4`, 100 bước).
  - Check 2: 4 khí hậu 5 ngày (`fairbanks_1`, `phoenix_4`, `singapore_4`, `denver_7`).
  - Regression A/B: `atlanta_2` 10 ngày + `fairbanks_7` 5 ngày.
  - Check 3: Unseen OOD `val_data/` 5 ngày (`building_0502/fairbanks_3`, `building_0502/minneapolis_1`).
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
from smart_buildings.policies.v8_paper_mpc import PaperEconomicMPCV8Policy
from smart_buildings.policies.v9_pcnn_dpc import PCNNDPCPolicy, PCNNThermalResidual, load_v9_artifacts
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = ROOT / "models" / "v9_pcnn_dpc_weights.json"
LOADER_PATH = ROOT / "submissions" / "kaggle_submit_v9_loader.py"
NOTEBOOK_PATH = ROOT / "submissions" / "SmartBuildings_v9_Submit.ipynb"
DEFAULT_OUT_PATH = ROOT / "results" / "benchmark_v9" / "summary.json"

ALLOWED_LOADER_IMPORTS = frozenset(
    {"__future__", "json", "math", "os", "pathlib", "re", "typing", "numpy", "kaggle_evaluation"}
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


def _load_loader_policy_class() -> tuple[type[Any], dict[str, Any]]:
    saved_ke = sys.modules.get("kaggle_evaluation")
    saved_si = sys.modules.get("kaggle_evaluation.smart_buildings_inference_server")
    saved_mod = sys.modules.get("_kaggle_submit_v9_loader_parity")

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
        spec = importlib.util.spec_from_file_location("_kaggle_submit_v9_loader_parity", LOADER_PATH)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_kaggle_submit_v9_loader_parity"] = mod
        spec.loader.exec_module(mod)
        return mod.PCNNDPCPolicy, dict(mod._EMBEDDED_V9_ARTIFACTS)
    finally:
        if saved_mod is None:
            sys.modules.pop("_kaggle_submit_v9_loader_parity", None)
        else:
            sys.modules["_kaggle_submit_v9_loader_parity"] = saved_mod
        if saved_ke is None:
            sys.modules.pop("kaggle_evaluation", None)
        else:
            sys.modules["kaggle_evaluation"] = saved_ke
        if saved_si is None:
            sys.modules.pop("kaggle_evaluation.smart_buildings_inference_server", None)
        else:
            sys.modules["kaggle_evaluation.smart_buildings_inference_server"] = saved_si


def run_check0_physics_and_parity(artifacts: dict[str, Any], num_steps: int = 200) -> dict[str, Any]:
    print("\n=== CHECK 0: PCNN Physics Monotonicity, AST Purity & Bit-for-Bit Parity ===", flush=True)
    pcnn = PCNNThermalResidual(artifacts.get("pcnn_weights"))
    rng = np.random.default_rng(2026)
    u = rng.uniform(-3.5, 3.5, size=(1000, 3))
    c = rng.uniform(-1.0, 1.0, size=(1000, 6))
    y0, _ = pcnn.forward_batch(u, c)
    violations = 0
    for dim in range(3):
        up = u.copy()
        up[:, dim] += 1e-4
        yp, _ = pcnn.forward_batch(up, c)
        violations += int(np.sum(yp - y0 < -1e-9))
    assert violations == 0, f"Monotonicity violations={violations}"
    print(f"  [PASS] Monotonicity | 1000 OOD random states x 3 thermal gradients | violations=0", flush=True)

    script_src = LOADER_PATH.read_text(encoding="utf-8")
    script_imports = _check_ast_imports(script_src, str(LOADER_PATH))
    nb_obj = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    nb_code = "".join([c for c in nb_obj["cells"] if c.get("cell_type") == "code"][0]["source"])
    _check_ast_imports(nb_code, f"{NOTEBOOK_PATH}#cell_code")
    assert nb_code.strip() == script_src.strip()
    print(f"  [PASS] AST Purity   | imports={script_imports} | forbidden=[] | nb_sync=True", flush=True)

    bundled_cls, emb_art = _load_loader_policy_class()
    parity_rows: list[dict[str, Any]] = []
    for scenario_name, cfg_rel in CHECK0_SCENARIOS:
        gin_path = ROOT / cfg_rel
        env = load_hybrid_environment(str(gin_path))
        env._metrics_path = None
        meta = create_building_meta_data(env, gin_path.parent)
        spec = env.action_spec()
        pol_ref = PCNNDPCPolicy(meta, spec, artifacts=artifacts)
        pol_ldr = bundled_cls(meta, spec, artifacts=emb_art)
        obs, _ = env.reset()
        max_cont = 0.0
        max_disc = 0
        steps_chk = 0
        for _ in range(num_steps):
            a_ref = pol_ref.get_action(obs)
            a_ldr = pol_ldr.get_action(obs)
            max_cont = max(max_cont, float(np.max(np.abs(a_ref["continuous_action"] - a_ldr["continuous_action"]))))
            max_disc = max(max_disc, int(np.max(np.abs(a_ref["discrete_action"] - a_ldr["discrete_action"]))))
            steps_chk += 1
            obs, _, term, trunc, _ = env.step(validate_action(a_ref, spec))
            if term or trunc:
                break
        assert max_cont == 0.0 and max_disc == 0
        parity_rows.append({"scenario": scenario_name, "steps": steps_chk, "max_cont_diff": max_cont, "max_disc_diff": max_disc})
        print(f"  [PASS] Bit Parity   | {scenario_name:28s} ({steps_chk} steps) | diff=0.0/0", flush=True)
        del env, meta, pol_ref, pol_ldr, obs
        gc.collect()
    return {"monotonicity_violations": violations, "script_imports": script_imports, "parity": parity_rows}


def run_check1_latency(artifacts: dict[str, Any], num_steps: int = 100) -> dict[str, Any]:
    print("\n=== CHECK 1: 104-Zone Inference Latency ===", flush=True)
    gin_path = ROOT / "smart_buildings/training_scenarios/building_train_5/singapore_4/config.gin"
    env = load_hybrid_environment(str(gin_path))
    env._metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    pol = PCNNDPCPolicy(meta, spec, artifacts=artifacts)
    obs, _ = env.reset()
    ms: list[float] = []
    for _ in range(num_steps):
        t0 = time.perf_counter()
        act = pol.get_action(obs)
        ms.append((time.perf_counter() - t0) * 1000.0)
        obs, _, term, trunc, _ = env.step(validate_action(act, spec))
        if term or trunc:
            break
    mean_ms, p99_ms = float(np.mean(ms)), float(np.percentile(ms, 99))
    assert mean_ms < 10.0 and p99_ms < 15.0, f"Latency high: mean={mean_ms:.3f}, p99={p99_ms:.3f}"
    print(f"  [PASS] 104z Latency | mean={mean_ms:.3f}ms p99={p99_ms:.3f}ms", flush=True)
    return {"mean_ms": mean_ms, "p99_ms": p99_ms}


def _run_episode(scen: str, cfg_rel: str, pol_name: str, steps: int, artifacts: dict[str, Any]) -> dict[str, Any]:
    gin_path = ROOT / cfg_rel
    env = load_hybrid_environment(str(gin_path))
    env._metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    pol = (
        PaperEconomicMPCV8Policy(meta, spec)
        if pol_name == "v8_paper_mpc"
        else PCNNDPCPolicy(meta, spec, artifacts=artifacts)
    )
    tr = SimulationTracker(env, capture_snapshots=False)
    comfort_lo, comfort_hi = map(float, meta["comfort_temp_window"])
    obs, _ = env.reset()
    t0 = time.perf_counter()
    step_ms: list[float] = []
    for _ in range(steps):
        ts = time.perf_counter()
        act = pol.get_action(obs)
        step_ms.append((time.perf_counter() - ts) * 1000.0)
        obs, _, term, trunc, _ = tr.step(validate_action(act, spec))
        if term or trunc:
            break
    elapsed = time.perf_counter() - t0
    n = len(tr.rewards)
    pw, ew, cw = float(tr.productivity_weight), float(tr.energy_weight), float(tr.carbon_weight)
    wp = sum(-pw * float(rc["normalized_productivity_regret"]) for rc in tr.reward_components) / max(n, 1)
    we = sum(ew * float(rc["normalized_energy_cost"]) for rc in tr.reward_components) / max(n, 1)
    wc = sum(cw * float(rc["normalized_carbon_emission"]) for rc in tr.reward_components) / max(n, 1)
    occ_steps = gt0 = 0
    for rc, zt in zip(tr.reward_components, tr.zone_temps):
        if float(rc["total_occupancy"]) > 0.0 and zt:
            occ_steps += 1
            if max(0.0, comfort_lo - float(min(zt)), float(max(zt)) - comfort_hi) > 0.0:
                gt0 += 1
    row = {
        "scenario": scen,
        "policy": pol_name,
        "steps": n,
        "elapsed_s": elapsed,
        "mean_ms": float(np.mean(step_ms)),
        "mae_zero": -float(sum(tr.rewards)) / max(n, 1),
        "w_prod_loss": wp,
        "w_eng_loss": we,
        "w_carb_loss": wc,
        "exc_gt0_pct": (100.0 * gt0 / occ_steps) if occ_steps else 0.0,
    }
    print(
        f"  [DONE] {scen:28s} | {pol_name:12s} | mae={row['mae_zero']:.6f} "
        f"prod={wp:.5f} eng={we:.5f} carb={wc:.5f} exc>0={row['exc_gt0_pct']:.2f}% ({elapsed:.1f}s)",
        flush=True,
    )
    del env, meta, pol, tr, obs
    gc.collect()
    return row


def _print_comparison(title: str, rows: list[dict[str, Any]], policies: list[str]) -> None:
    print(f"\n=== {title} ===", flush=True)
    header = f"  {'Scenario':28s} | {'Policy':12s} | {'MAE_zero':>9s} | {'prod':>8s} | {'eng':>8s} | {'carb':>8s} | {'exc>0%':>7s}"
    print(header, flush=True)
    print("  " + "-" * (len(header) - 2), flush=True)
    by_s: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_s.setdefault(r["scenario"], {})[r["policy"]] = r
    for scen, pmap in by_s.items():
        for pol in policies:
            r = pmap[pol]
            print(
                f"  {scen:28s} | {pol:12s} | {r['mae_zero']:9.6f} | {r['w_prod_loss']:8.5f} | "
                f"{r['w_eng_loss']:8.5f} | {r['w_carb_loss']:8.5f} | {r['exc_gt0_pct']:6.2f}%",
                flush=True,
            )
    if len(by_s) > 1:
        print("  " + "-" * (len(header) - 2), flush=True)
        for pol in policies:
            sub = [r for r in rows if r["policy"] == pol]
            print(
                f"  {'MEAN':28s} | {pol:12s} | {np.mean([r['mae_zero'] for r in sub]):9.6f} | "
                f"{np.mean([r['w_prod_loss'] for r in sub]):8.5f} | {np.mean([r['w_eng_loss'] for r in sub]):8.5f} | "
                f"{np.mean([r['w_carb_loss'] for r in sub]):8.5f} | {np.mean([r['exc_gt0_pct'] for r in sub]):6.2f}%",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps-5d", type=int, default=1440)
    parser.add_argument("--steps-10d", type=int, default=2880)
    parser.add_argument("--reuse-v8", type=str, default=None)
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT_PATH))
    args = parser.parse_args()

    artifacts = load_v9_artifacts(WEIGHTS_PATH)
    print(f"Loaded v9 artifacts: w_pcnn={artifacts.get('w_pcnn')} w_dpc={artifacts.get('w_dpc')}", flush=True)

    v8_cache: dict[tuple[str, str], dict[str, Any]] = {}
    if args.reuse_v8 and Path(args.reuse_v8).is_file():
        prev = json.loads(Path(args.reuse_v8).read_text(encoding="utf-8"))
        for sec in ("check2", "regression_atlanta_2_10d", "regression_fairbanks_7_5d", "ood_val_5d"):
            for r in prev.get(sec, []):
                if r.get("policy") == "v8_paper_mpc":
                    v8_cache[(sec, r["scenario"])] = r

    def _run_or_reuse(sec: str, scen: str, cfg: str, pol: str, steps: int) -> dict[str, Any]:
        if pol == "v8_paper_mpc" and (sec, scen) in v8_cache and v8_cache[(sec, scen)].get("steps") == steps:
            r = dict(v8_cache[(sec, scen)])
            print(f"  [CACH] {scen:28s} | {pol:12s} | mae={r['mae_zero']:.6f}", flush=True)
            return r
        return _run_episode(scen, cfg, pol, steps, artifacts)

    policies = ["v8_paper_mpc", "v9_pcnn_dpc"]
    check0 = run_check0_physics_and_parity(artifacts, num_steps=200)
    check1 = run_check1_latency(artifacts, num_steps=100)

    c2 = [_run_or_reuse("check2", s, c, p, args.steps_5d) for s, c in CHECK2_SCENARIOS for p in policies]
    _print_comparison("CHECK 2: 4 Diverse Climates (5d)", c2, policies)

    atl = [_run_or_reuse("regression_atlanta_2_10d", "building_train_1/atlanta_2", "smart_buildings/training_scenarios/building_train_1/atlanta_2/config.gin", p, args.steps_10d) for p in policies]
    _print_comparison("REGRESSION A: atlanta_2 (10d)", atl, policies)

    fb7 = [_run_or_reuse("regression_fairbanks_7_5d", "building_train_7/fairbanks_7", "smart_buildings/training_scenarios/building_train_7/fairbanks_7/config.gin", p, args.steps_5d) for p in policies]
    _print_comparison("REGRESSION B: fairbanks_7 (5d)", fb7, policies)

    ood = [_run_or_reuse("ood_val_5d", s, c, p, args.steps_5d) for s, c in OOD_VAL_SCENARIOS if (ROOT / c).is_file() for p in policies]
    if ood:
        _print_comparison("CHECK 3: Unseen OOD val_data (5d)", ood, policies)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(
            {
                "w_pcnn": artifacts.get("w_pcnn"),
                "w_dpc": artifacts.get("w_dpc"),
                "check0": check0,
                "check1": check1,
                "check2": c2,
                "regression_atlanta_2_10d": atl,
                "regression_fairbanks_7_5d": fb7,
                "ood_val_5d": ood,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
