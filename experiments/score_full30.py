"""Chấm điểm full 30 cảnh × 8640 bước theo đúng ruler Kaggle, có resume cho Colab.

Mỗi episode chạy xong được ghi ngay vào `{out}/{building}/{weather}/{policy}/summary.json`
(gồm `total_reward` + `total_steps`) — đúng layout `score_leaderboard.py` đọc:

    python score_leaderboard.py results/score_full30 --policy v19_unified_physics_mpc --expect 30

Chạy lại cùng lệnh sau khi Colab ngắt phiên: episode nào đã có kết quả đúng số bước
sẽ tự động được bỏ qua. Dùng `--time-budget-min` để dừng an toàn trước giới hạn phiên.
"""

from __future__ import annotations

import os
import sys

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

import argparse
import gc
import json
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

import numpy as np

from smart_buildings.evaluate import (
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.policies.v13_gnn_rl_mpc import GNNRLMPCV13Policy
from smart_buildings.policies.v16_adaptive_gnn_mpc import AdaptiveGNNMPCV16Policy
from smart_buildings.policies.v17_ilc_physics_mpc import ILCPhysicsMPCV17Policy
from smart_buildings.policies.v18_multiday_physics_mpc import MultidayPhysicsMPCV18Policy
from smart_buildings.policies.v19_unified_physics_mpc import UnifiedPhysicsMPCV19Policy
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

ROOT = Path(__file__).resolve().parent.parent
SCEN_ROOT = ROOT / "smart_buildings" / "training_scenarios"
DEFAULT_OUT = ROOT / "results" / "score_full30"
RULER_STEPS = 8640
N_SCENARIOS = 30

SUPPORTED_POLICIES = (
    "v13_gnn_rl_mpc",
    "v16_adaptive_gnn_mpc",
    "v17_ilc_physics_mpc",
    "v18_multiday_physics_mpc",
    "v19_unified_physics_mpc",
)

POLICY_WEIGHTS_FILE = {
    "v13_gnn_rl_mpc": "v13_gnn_rl_mpc_weights.json",
    "v16_adaptive_gnn_mpc": "v16_adaptive_gnn_mpc_weights.json",
    "v17_ilc_physics_mpc": "v16_adaptive_gnn_mpc_weights.json",
    "v18_multiday_physics_mpc": "v16_adaptive_gnn_mpc_weights.json",
    "v19_unified_physics_mpc": "v16_adaptive_gnn_mpc_weights.json",
}

# 6 cảnh đại diện cho chẩn đoán P0 (3 cold + denver + phoenix + singapore).
P0_SCENARIOS = (
    "building_train_1/fairbanks_1",
    "building_train_2/fairbanks_2",
    "building_train_8/fairbanks_8",
    "building_train_4/denver_2",
    "building_train_8/phoenix_4",
    "building_train_5/singapore_4",
)

Job = tuple[str, str, str, int, str]  # scenario, cfg_rel, policy, steps, weights_path


def _discover_scenarios() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for cfg in sorted(SCEN_ROOT.glob("building_*/*/config.gin")):
        label = f"{cfg.parent.parent.name}/{cfg.parent.name}"
        out.append((label, cfg.relative_to(ROOT).as_posix()))
    return out


def _resolve_scenarios(values: list[str] | None) -> list[tuple[str, str]]:
    discovered = _discover_scenarios()
    by_label = dict(discovered)
    if not values:
        return discovered
    picked: list[tuple[str, str]] = []
    seen: set[str] = set()
    for value in values:
        if value == "all":
            labels = list(by_label)
        elif value == "p0":
            labels = list(P0_SCENARIOS)
        else:
            labels = [label for label in by_label if value in label]
        if not labels:
            raise SystemExit(f"Bộ lọc scenario '{value}' không khớp cảnh nào.")
        for label in labels:
            if label not in seen:
                picked.append((label, by_label[label]))
                seen.add(label)
    return picked


def _make_policy(policy_name: str, meta: dict[str, Any], spec: Any, art: dict[str, Any] | None) -> Any:
    if policy_name == "v13_gnn_rl_mpc":
        return GNNRLMPCV13Policy(meta, spec, artifacts=art)
    if policy_name == "v16_adaptive_gnn_mpc":
        return AdaptiveGNNMPCV16Policy(meta, spec, artifacts=art)
    if policy_name == "v17_ilc_physics_mpc":
        return ILCPhysicsMPCV17Policy(meta, spec, artifacts=art)
    if policy_name == "v18_multiday_physics_mpc":
        return MultidayPhysicsMPCV18Policy(meta, spec, artifacts=art)
    if policy_name == "v19_unified_physics_mpc":
        return UnifiedPhysicsMPCV19Policy(meta, spec, artifacts=art)
    raise ValueError(f"Unknown policy: {policy_name}")


def _run_episode(job: Job) -> dict[str, Any]:
    scenario_name, cfg_rel, policy_name, num_steps, weights_str = job
    art = json.loads(Path(weights_str).read_text(encoding="utf-8"))
    gin_path = ROOT / cfg_rel
    env = load_hybrid_environment(str(gin_path))
    env._metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    policy = _make_policy(policy_name, meta, spec, art)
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
    total_reward = float(rewards.sum())
    mae_zero = float(abs(rewards.mean()))
    if steps_actual >= 216 + 288:
        n_full_days = (steps_actual - 216) // 288
        full_day_mae = float(abs(rewards[216 : 216 + n_full_days * 288].mean()))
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

    plant = getattr(policy, "plant_id", None)
    res: dict[str, Any] = {
        "scenario": scenario_name,
        "policy": policy_name,
        "total_reward": total_reward,
        "total_steps": steps_actual,
        "mae_zero": mae_zero,
        "full_day_mae": full_day_mae,
        "w_prod_loss": w_prod / max(steps_actual, 1),
        "w_eng_loss": w_eng / max(steps_actual, 1),
        "w_carb_loss": w_carb / max(steps_actual, 1),
        "exc_gt0_pct": (100.0 * gt0 / occ_steps) if occ_steps > 0 else 0.0,
        "exc_gt2_pct": (100.0 * gt2 / occ_steps) if occ_steps > 0 else 0.0,
        "elapsed_s": elapsed_s,
        "mean_ms": float(np.mean(step_ms)) if step_ms else 0.0,
        "plant_has_boiler_tank": (bool(plant.has_boiler_tank) if plant is not None else None),
    }
    del env, meta, policy, tracker, obs
    gc.collect()
    print(
        f"  [DONE] {scenario_name:30s} | {policy_name:26s} | steps={steps_actual:4d} "
        f"mae={mae_zero:.6f} prod={res['w_prod_loss']:.5f} eng={res['w_eng_loss']:.5f} "
        f"carb={res['w_carb_loss']:.5f} ({elapsed_s:.0f}s)",
        flush=True,
    )
    return res


def _summary_path(out_root: Path, scenario: str, policy: str) -> Path:
    return out_root / scenario / policy / "summary.json"


def _load_done(out_root: Path, scenario: str, policy: str, steps: int) -> dict[str, Any] | None:
    path = _summary_path(out_root, scenario, policy)
    if not path.is_file():
        return None
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if int(row.get("total_steps", -1)) != steps:
        return None
    return row


def _persist(out_root: Path, row: dict[str, Any]) -> Path:
    path = _summary_path(out_root, str(row["scenario"]), str(row["policy"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(row, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


def _run_queue(
    jobs: list[Job], workers: int, out_root: Path, budget_min: float | None
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]]]:
    rows: list[dict[str, Any]] = []
    failed: list[tuple[str, str, str]] = []
    t_start = time.time()
    budget_notice = False

    def budget_ok() -> bool:
        return budget_min is None or (time.time() - t_start) / 60.0 < budget_min

    def handle(job: Job, row: dict[str, Any]) -> None:
        path = _persist(out_root, row)
        rows.append(row)
        print(f"  [SAVE] {path}", flush=True)

    def handle_fail(job: Job, exc: BaseException) -> None:
        failed.append((job[0], job[2], repr(exc)))
        print(f"  [FAIL] {job[0]} | {job[2]}: {exc}", flush=True)

    if workers <= 1:
        for i, job in enumerate(jobs):
            if not budget_ok():
                print(f"  [BUDGET] dừng trước job {i + 1}/{len(jobs)}", flush=True)
                break
            print(f"  [RUN {i + 1}/{len(jobs)}] {job[0]} | {job[2]}", flush=True)
            try:
                handle(job, _run_episode(job))
            except Exception as exc:  # noqa: BLE001 - một episode lỗi không được giết cả run
                handle_fail(job, exc)
        return rows, failed

    pending = deque(jobs)
    running: dict[Future, Job] = {}
    launched = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        while pending or running:
            while pending and len(running) < workers and budget_ok():
                job = pending.popleft()
                running[ex.submit(_run_episode, job)] = job
                launched += 1
                print(f"  [RUN {launched}/{len(jobs)}] {job[0]} | {job[2]}", flush=True)
            if not running:
                if pending:
                    print(f"  [BUDGET] còn {len(pending)} job chưa chạy", flush=True)
                break
            if not budget_ok() and not budget_notice:
                print("  [BUDGET] hết ngân sách thời gian, chỉ chờ job đang chạy", flush=True)
                budget_notice = True
            done, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for fut in done:
                job = running.pop(fut)
                try:
                    handle(job, fut.result())
                except Exception as exc:  # noqa: BLE001
                    handle_fail(job, exc)
    return rows, failed


def _print_summary(rows: list[dict[str, Any]], policies: list[str], steps: int) -> None:
    if not rows:
        print("\n(chưa có episode nào hoàn tất)", flush=True)
        return
    by_scen: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_scen.setdefault(str(r["scenario"]), {})[str(r["policy"])] = r

    base_pol = policies[0]
    base_short = base_pol.split("_")[0]
    delta_col = f"d {base_short}"

    print(f"\n=== PER-SCENARIO (score = |total_reward| / {steps}, lower is better) ===", flush=True)
    header = (
        f"  {'Scenario':30s} | {'Policy':26s} | {'MAE':>9s} | {delta_col:>8s} | "
        f"{'prod':>8s} | {'eng':>8s} | {'carb':>8s} | {'exc>0%':>7s}"
    )
    print(header, flush=True)
    print("  " + "-" * (len(header) - 2), flush=True)
    for scen in sorted(by_scen):
        base_row = by_scen[scen].get(base_pol)
        base_m = float(base_row["mae_zero"]) if base_row and "mae_zero" in base_row else None
        for pol in policies:
            r = by_scen[scen].get(pol)
            if r is None:
                continue
            mae = float(r.get("mae_zero", float("nan")))
            if base_m and pol != base_pol and np.isfinite(mae):
                rel = f"{100.0 * (mae - base_m) / base_m:+7.2f}%"
            else:
                rel = "   base" if pol == base_pol else "      -"
            print(
                f"  {scen:30s} | {pol:26s} | {mae:9.6f} | {rel:>8s} | "
                f"{float(r.get('w_prod_loss', float('nan'))):8.5f} | "
                f"{float(r.get('w_eng_loss', float('nan'))):8.5f} | "
                f"{float(r.get('w_carb_loss', float('nan'))):8.5f} | "
                f"{float(r.get('exc_gt0_pct', float('nan'))):6.2f}%",
                flush=True,
            )

    print(f"\n=== SCORE SUMMARY (ruler: mean |total_reward| / {steps}) ===", flush=True)
    header = (
        f"  {'Policy':26s} | {'n':>3s} | {'score':>9s} | {delta_col:>8s} | "
        f"{'prod':>8s} | {'eng':>8s} | {'carb':>8s} | {'min/ep':>7s}"
    )
    print(header, flush=True)
    print("  " + "-" * (len(header) - 2), flush=True)
    base_sub = [r for r in rows if r["policy"] == base_pol]
    base_score = (
        float(np.mean([abs(float(r["total_reward"])) / steps for r in base_sub])) if base_sub else None
    )
    for pol in policies:
        sub = [r for r in rows if r["policy"] == pol]
        if not sub:
            continue
        score = float(np.mean([abs(float(r["total_reward"])) / steps for r in sub]))
        if base_score and pol != base_pol:
            rel = f"{100.0 * (score - base_score) / base_score:+7.2f}%"
        else:
            rel = "   base" if pol == base_pol else "      -"
        print(
            f"  {pol:26s} | {len(sub):3d} | {score:9.6f} | {rel:>8s} | "
            f"{np.mean([float(r.get('w_prod_loss', np.nan)) for r in sub]):8.5f} | "
            f"{np.mean([float(r.get('w_eng_loss', np.nan)) for r in sub]):8.5f} | "
            f"{np.mean([float(r.get('w_carb_loss', np.nan)) for r in sub]):8.5f} | "
            f"{np.mean([float(r.get('elapsed_s', np.nan)) for r in sub]) / 60.0:7.1f}",
            flush=True,
        )
        if len(sub) < N_SCENARIOS:
            print(f"  {'':26s} |     | partial {len(sub)}/{N_SCENARIOS} cảnh -- CHƯA phải điểm cuối", flush=True)

    by_w: dict[str, dict[str, list[float]]] = {}
    for r in rows:
        weather = str(r["scenario"]).split("/")[1]
        by_w.setdefault(weather, {}).setdefault(str(r["policy"]), []).append(
            abs(float(r["total_reward"])) / steps
        )
    print("\n-- per-weather diagnostic (KHÔNG phải metric; metric chia đều 30 cảnh) --", flush=True)
    for weather in sorted(by_w):
        cells = "  ".join(
            f"{pol.split('_')[0]}={np.mean(v):.5f}({len(v)})" for pol, v in sorted(by_w[weather].items())
        )
        print(f"  {weather:12s} {cells}", flush=True)

    short = [r for r in rows if int(r.get("total_steps", 0)) != steps]
    if short:
        print(
            f"\nWARNING: {len(short)} episode kết thúc sớm hơn {steps} bước -- "
            "score_leaderboard.py sẽ từ chối các file này:",
            flush=True,
        )
        for r in short[:8]:
            print(f"  {r['scenario']} | {r['policy']} | steps={r.get('total_steps')}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chấm 30 cảnh × 8640 bước theo ruler Kaggle (resume được, hợp với Colab CPU)."
    )
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["v13_gnn_rl_mpc", "v19_unified_physics_mpc"],
        choices=SUPPORTED_POLICIES,
        help="Chính sách cần chấm (mặc định: v13 + v19).",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="'all' (mặc định), 'p0' (6 cảnh trọng yếu), hoặc chuỗi con của 'building/weather'.",
    )
    parser.add_argument("--steps", type=int, default=RULER_STEPS)
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 2, 4))
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--time-budget-min",
        type=float,
        default=None,
        help="Dừng nhận job mới sau N phút (job đang chạy vẫn hoàn tất). Chạy lại cùng lệnh để tiếp tục.",
    )
    parser.add_argument("--force", action="store_true", help="Chạy lại cả episode đã có kết quả.")
    parser.add_argument("--list", action="store_true", help="Liệt kê 30 cảnh rồi thoát.")
    args = parser.parse_args()

    if args.list:
        for label, _ in _discover_scenarios():
            print(label)
        return

    scenarios = _resolve_scenarios(args.scenarios)
    if args.steps != RULER_STEPS:
        print(
            f"WARNING: --steps {args.steps} != {RULER_STEPS}; kết quả sẽ KHÔNG chấm được "
            "bằng score_leaderboard.py (chỉ dùng để smoke test).",
            flush=True,
        )

    weights_by_policy: dict[str, Path] = {}
    for pol in args.policies:
        path = args.weights_dir / POLICY_WEIGHTS_FILE[pol]
        if not path.is_file():
            raise SystemExit(f"Thiếu file trọng số cho {pol}: {path}")
        weights_by_policy[pol] = path

    jobs: list[Job] = []
    done_rows: list[dict[str, Any]] = []
    for scenario, cfg_rel in scenarios:
        for pol in args.policies:
            existing = None if args.force else _load_done(args.out, scenario, pol, args.steps)
            if existing is not None:
                done_rows.append(existing)
                print(f"  [SKIP] {scenario:30s} | {pol:26s} | đã có kết quả", flush=True)
                continue
            jobs.append((scenario, cfg_rel, pol, args.steps, str(weights_by_policy[pol])))

    print(
        f"\n=== SCORE FULL30: {len(scenarios)} cảnh × {len(args.policies)} policy = "
        f"{len(scenarios) * len(args.policies)} episode | steps={args.steps} | "
        f"workers={args.workers} | đã xong {len(done_rows)}, cần chạy {len(jobs)} ===",
        flush=True,
    )
    print(f"    out = {args.out}", flush=True)
    print(f"    policies = {', '.join(args.policies)}", flush=True)

    new_rows, failed = ([], [])
    if jobs:
        new_rows, failed = _run_queue(jobs, args.workers, args.out, args.time_budget_min)

    all_rows = done_rows + new_rows
    args.out.mkdir(parents=True, exist_ok=True)
    agg_path = args.out / "aggregate.json"
    agg_path.write_text(
        json.dumps(
            {
                "steps": args.steps,
                "policies": args.policies,
                "n_scenarios_discovered": N_SCENARIOS,
                "failed": failed,
                "rows": sorted(all_rows, key=lambda r: (str(r["scenario"]), str(r["policy"]))),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _print_summary(all_rows, args.policies, args.steps)
    print(f"\n[AGG] {agg_path}", flush=True)

    if failed:
        print(f"\n{len(failed)} episode lỗi -- chạy lại cùng lệnh để thử lại (kết quả đã lưu được giữ nguyên).", flush=True)
    remaining = len(jobs) - len(new_rows) - len(failed)
    if remaining > 0:
        print(
            f"Còn {remaining} episode chưa chạy (hết ngân sách/phiên) -- chạy lại cùng lệnh để tiếp tục.",
            flush=True,
        )
    if all_rows:
        print(
            "\nChấm điểm chính thức khi đã đủ cảnh:\n"
            f"  python score_leaderboard.py {args.out} --policy <policy> --expect {N_SCENARIOS}",
            flush=True,
        )


if __name__ == "__main__":
    main()
