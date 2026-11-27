"""OOD-Gated Team Ensemble Merger for Mạnh & Phong Parallel v5 Co-Training.

Discovers or loads trained artifacts from Mạnh (`trained_artifacts_v5_manh.json`)
and Phong (`trained_artifacts_v5_phong.json`), constructs inverse-loss weighted
multi-model ensembles (Stage-A 3-horizon forecaster + Stage-B2 control head +
blended MPC params), and evaluates all 6 candidates strictly on the untouched
7-scenario OOD benchmark before baking the final Team submission.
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
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_REPO_ROOT = SCRIPT_PATH.parents[1]
if str(DEFAULT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_REPO_ROOT))
if str(SCRIPT_PATH.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_PATH.parent))

from smart_buildings.policies.economic_mpc_v5 import (  # noqa: E402
    DEFAULT_V5_PARAMS,
    V5_PARAM_BOUNDS,
    init_zero_control_head,
)
from train_v5_pipeline import (  # noqa: E402
    MODE_PRESETS,
    _bake_standalone_submission,
    _eval_episode_worker,
    _worker_init,
    build_splits,
)


def _discover_role_artifact(
    role: str,
    explicit_path: Path | None,
    search_roots: Sequence[Path],
) -> tuple[dict[str, Any], Path]:
    """Load artifact for `role` (`manh` or `phong`) explicitly or by scanning roots."""
    if explicit_path is not None:
        cand = explicit_path.resolve()
        if not cand.is_file():
            raise FileNotFoundError(f"Missing {role} artifact file: {cand}")
        return json.loads(cand.read_text(encoding="utf-8")), cand

    exact_name = f"trained_artifacts_v5_{role}.json"
    cands: list[Path] = []
    for root in search_roots:
        if root.is_dir():
            cands.extend(root.rglob(exact_name))
    cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for cand in cands:
        obj = json.loads(cand.read_text(encoding="utf-8"))
        if str(obj.get("schema_version", "")).startswith("v5_"):
            return obj, cand

    # Fallback: check generic trained_artifacts_v5.json tagged with worker_role
    fallback_cands: list[Path] = []
    for root in search_roots:
        if root.is_dir():
            fallback_cands.extend(root.rglob("trained_artifacts_v5.json"))
    fallback_cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for cand in fallback_cands:
        obj = json.loads(cand.read_text(encoding="utf-8"))
        if str(obj.get("schema_version", "")).startswith("v5_") and obj.get("worker_role") == role:
            return obj, cand

    roots_str = ", ".join(str(r) for r in search_roots)
    raise FileNotFoundError(
        f"Could not find {exact_name} under [{roots_str}]. "
        f"Attach both Mạnh & Phong training notebook outputs as Inputs (or pass --manh / --phong)."
    )


def _extract_bundle(
    art: Mapping[str, Any],
) -> tuple[dict[str, float], dict[str, Any] | None, dict[str, Any] | None]:
    """Extract policy params, forecaster, and control head from worker artifact."""
    bundle = art.get("trained_ml_bundle")
    src = bundle if isinstance(bundle, Mapping) and bundle else art
    raw_params = src.get("policy_params", art.get("policy_params", {}))
    params = dict(DEFAULT_V5_PARAMS)
    for k, v in raw_params.items():
        if k in params:
            lo, hi = V5_PARAM_BOUNDS[k]
            params[k] = min(max(float(v), lo), hi)
    return params, src.get("forecaster_weights"), src.get("control_head_weights")


def _compute_inverse_loss_weights(
    manh_art: Mapping[str, Any], phong_art: Mapping[str, Any]
) -> tuple[float, float]:
    om = manh_art.get("ood_mae")
    op = phong_art.get("ood_mae")
    if (
        isinstance(om, (int, float))
        and isinstance(op, (int, float))
        and math.isfinite(float(om))
        and math.isfinite(float(op))
        and float(om) > 0.0
        and float(op) > 0.0
    ):
        inv_m = 1.0 / max(float(om), 1e-4)
        inv_p = 1.0 / max(float(op), 1e-4)
        w_m = inv_m / (inv_m + inv_p)
        return float(w_m), float(1.0 - w_m)
    return 0.5, 0.5


def _build_forecaster_ensemble(
    m_fc: Mapping[str, Any] | None,
    p_fc: Mapping[str, Any] | None,
    w_m: float,
    w_p: float,
) -> dict[str, Any] | None:
    members: list[dict[str, Any]] = []
    for role, fc, w in (("manh", m_fc, w_m), ("phong", p_fc, w_p)):
        if fc is None or not fc.get("layers"):
            continue
        members.append(
            {
                "role": role,
                "weight": float(w),
                "winner_name": fc.get("winner_name", role),
                "x_mean": fc["x_mean"],
                "x_scale": fc["x_scale"],
                "layers": fc["layers"],
            }
        )
    if not members:
        return None
    w_tot = sum(m["weight"] for m in members)
    for m in members:
        m["weight"] = float(m["weight"] / max(w_tot, 1e-12))
    return {
        "model_type": "ensemble",
        "members": members,
    }


def _build_control_head_ensemble(
    m_ch: Mapping[str, Any] | None,
    p_ch: Mapping[str, Any] | None,
    w_m: float,
    w_p: float,
) -> dict[str, Any] | None:
    if m_ch is None and p_ch is None:
        return None
    m_eff = dict(m_ch) if m_ch is not None else init_zero_control_head(seed=1)
    p_eff = dict(p_ch) if p_ch is not None else init_zero_control_head(seed=2)
    return {
        "model_type": "ensemble",
        "members": [
            {
                "role": "manh",
                "weight": float(w_m),
                "W1": m_eff["W1"],
                "b1": m_eff["b1"],
                "W2": m_eff["W2"],
                "b2": m_eff["b2"],
            },
            {
                "role": "phong",
                "weight": float(w_p),
                "W1": p_eff["W1"],
                "b1": p_eff["b1"],
                "W2": p_eff["W2"],
                "b2": p_eff["b2"],
            },
        ],
    }


def _generate_ensemble_plot(
    out_dir: Path,
    ood_summary: Mapping[str, Any],
    selected_variant: str,
) -> None:
    """Save clean OOD bar chart comparing physics baseline, solo workers, and team winner."""
    key_order = ["v5_physics_baseline", "manh_solo_winner", "phong_solo_winner"]
    if selected_variant not in key_order:
        key_order.append(selected_variant)
    else:
        best_ens = min(
            [k for k in ood_summary if k.startswith("ensemble_")],
            key=lambda k: ood_summary[k]["mean_mae"],
        )
        key_order.append(best_ens)

    sc_names = list(ood_summary[key_order[0]]["per_scenario"].keys()) + ["MEAN_OOD"]
    x = np.arange(len(sc_names))
    w = min(0.20, 0.78 / max(len(key_order), 1))
    palette = ["#94a3b8", "#0284c7", "#f59e0b", "#16a34a"]

    fig, ax = plt.subplots(figsize=(max(9, 2.2 * len(sc_names)), 4.6))
    for idx, vname in enumerate(key_order):
        vals = [ood_summary[vname]["per_scenario"][s]["mae"] for s in sc_names[:-1]]
        vals.append(ood_summary[vname]["mean_mae"])
        offset = (idx - 0.5 * (len(key_order) - 1)) * w
        lbl = f"{vname} *" if vname == selected_variant else vname
        ax.bar(x + offset, vals, width=w, label=lbl, color=palette[idx % len(palette)])
    ax.set_xticks(x)
    ax.set_xticklabels(sc_names, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("MAE vs Zero (Lower is Better)")
    ax.set_title("Mạnh & Phong Parallel Co-Training vs OOD-Gated Team Ensemble")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "ensemble_ood_comparison_v5.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manh", type=Path, default=None, help="Path to trained_artifacts_v5_manh.json.")
    parser.add_argument("--phong", type=Path, default=None, help="Path to trained_artifacts_v5_phong.json.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Root directory to auto-discover worker artifacts (default: /kaggle/input and .).",
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "standard", "full"),
        default="full",
        help="OOD tournament budget preset.",
    )
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_REPO_ROOT / "results" / "v5_ensemble")
    parser.add_argument("--scratch-dir", type=Path, default=None)
    parser.add_argument("--submit-template", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    t0 = time.perf_counter()
    args = parse_args(argv)
    preset = dict(MODE_PRESETS[args.mode])
    repo_root = args.repo_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir = args.scratch_dir.resolve() if args.scratch_dir is not None else out_dir
    scratch_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(repo_root)

    workers = (
        max(1, int(args.workers))
        if args.workers is not None
        else (1 if args.mode == "smoke" else min(4, max(1, os.cpu_count() or 1)))
    )
    submit_template = (
        args.submit_template.resolve()
        if args.submit_template is not None
        else (repo_root / "submissions" / "kaggle_submit_v5_loader.py")
    )

    search_roots = (
        [args.input_dir.resolve()]
        if args.input_dir is not None
        else [Path("/kaggle/input"), Path("/kaggle/working"), Path(".")]
    )
    manh_art, manh_src = _discover_role_artifact("manh", args.manh, search_roots)
    phong_art, phong_src = _discover_role_artifact("phong", args.phong, search_roots)

    w_m, w_p = _compute_inverse_loss_weights(manh_art, phong_art)
    m_params, m_fc, m_ch = _extract_bundle(manh_art)
    p_params, p_fc, p_ch = _extract_bundle(phong_art)

    fc_ens = _build_forecaster_ensemble(m_fc, p_fc, w_m, w_p)
    ch_ens = _build_control_head_ensemble(m_ch, p_ch, w_m, w_p)

    avg_params: dict[str, float] = {}
    for k, dval in DEFAULT_V5_PARAMS.items():
        lo, hi = V5_PARAM_BOUNDS[k]
        blended = w_m * float(m_params.get(k, dval)) + w_p * float(p_params.get(k, dval))
        avg_params[k] = min(max(blended, lo), hi)
    best_solo_b1_params = dict(m_params if w_m >= w_p else p_params)

    phys_params = dict(DEFAULT_V5_PARAMS)
    phys_params["w_ml_drift"] = 0.0
    phys_params["w_ml_med"] = 0.0
    phys_params["w_ml_long"] = 0.0

    print(
        f"========================================================================\n"
        f"Smart Buildings v5 Team Ensemble Merger | mode={args.mode} | workers={workers}\n"
        f"  Mạnh  ({w_m:.3f}): {manh_src} (ood_mae={manh_art.get('ood_mae')})\n"
        f"  Phong ({w_p:.3f}): {phong_src} (ood_mae={phong_art.get('ood_mae')})\n"
        f"========================================================================",
        flush=True,
    )

    splits = build_splits(repo_root, scratch_dir / "generated_data", preset, worker_role="solo")
    ood_rows = splits["ood"]
    ood_steps = int(preset["ood_steps"])

    candidates: list[tuple[str, dict[str, float], dict[str, Any] | None, dict[str, Any] | None]] = [
        ("v5_physics_baseline", phys_params, None, None),
        (
            "manh_solo_winner",
            dict(manh_art["policy_params"]),
            manh_art.get("forecaster_weights"),
            manh_art.get("control_head_weights"),
        ),
        (
            "phong_solo_winner",
            dict(phong_art["policy_params"]),
            phong_art.get("forecaster_weights"),
            phong_art.get("control_head_weights"),
        ),
        ("ensemble_fc_best_b1", best_solo_b1_params, fc_ens, None),
        ("ensemble_fc_blended_b1", avg_params, fc_ens, None),
        ("ensemble_full_dual_neural", avg_params, fc_ens, ch_ens),
    ]

    spawn_ctx = multiprocessing.get_context("spawn")
    tasks = [
        (c_idx, "v5", sc["label"], sc["gin_path"], p, fc, ch, ood_steps)
        for c_idx, (_, p, fc, ch) in enumerate(candidates)
        for sc in ood_rows
    ]
    per_var: dict[str, list[dict[str, Any]]] = {c[0]: [] for c in candidates}
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=spawn_ctx,
        initializer=_worker_init,
        initargs=(str(repo_root),),
    ) as pool:
        for res in pool.map(_eval_episode_worker, tasks):
            per_var[candidates[res["cand_idx"]][0]].append(res)

    ood_summary: dict[str, Any] = {}
    print(f"=== Team Ensemble 6-Candidate OOD Tournament ({len(ood_rows)} scenarios x {ood_steps} steps) ===", flush=True)
    for cname, _, _, _ in candidates:
        rows = per_var[cname]
        mean_mae = float(np.mean([r["mae"] for r in rows]))
        mean_ms = float(np.mean([r["mean_ms"] for r in rows]))
        max_ms = float(np.max([r["max_ms"] for r in rows]))
        ood_summary[cname] = {
            "mean_mae": mean_mae,
            "mean_ms_per_step": mean_ms,
            "max_ms_per_step": max_ms,
            "per_scenario": {
                r["label"]: {
                    "mae": r["mae"],
                    "n_zones": r["n_zones"],
                    "mean_ms": r["mean_ms"],
                    "max_ms": r["max_ms"],
                }
                for r in rows
            },
        }
        print(
            f"  [OOD] {cname:26s} | Mean MAE={mean_mae:.5f} | Latency={mean_ms:.2f}ms (max {max_ms:.2f}ms)",
            flush=True,
        )

    selected_variant = min(ood_summary.keys(), key=lambda k: ood_summary[k]["mean_mae"])
    selected_mae = ood_summary[selected_variant]["mean_mae"]
    _, win_params, win_fc, win_ch = next(c for c in candidates if c[0] == selected_variant)
    print(
        f"  Team Anti-Overfitting Gate Winner: {selected_variant} (OOD Mean MAE={selected_mae:.5f})",
        flush=True,
    )

    ensemble_artifacts = {
        "schema_version": "v5_mpc_ensemble_1.0",
        "source": "kaggle_v5_ensemble_merge",
        "selected_variant": selected_variant,
        "ood_mae": float(selected_mae),
        "weights": {"manh": float(w_m), "phong": float(w_p)},
        "policy_params": {k: float(v) for k, v in win_params.items()},
        "forecaster_weights": win_fc,
        "control_head_weights": win_ch,
    }

    art_json = json.dumps(ensemble_artifacts, indent=2)
    ens_art_path = out_dir / "trained_artifacts_v5_ensemble.json"
    std_art_path = out_dir / "trained_artifacts_v5.json"
    ens_art_path.write_text(art_json, encoding="utf-8")
    std_art_path.write_text(art_json, encoding="utf-8")

    standalone_path = out_dir / "kaggle_submit_v5_ensemble_standalone.py"
    _bake_standalone_submission(submit_template, ensemble_artifacts, standalone_path)
    _generate_ensemble_plot(out_dir, ood_summary, selected_variant)

    report = {
        "schema_version": "v5_mpc_ensemble_1.0",
        "mode": args.mode,
        "workers": workers,
        "wall_seconds": float(time.perf_counter() - t0),
        "inputs": {"manh": str(manh_src), "phong": str(phong_src)},
        "weights": {"manh": float(w_m), "phong": float(w_p)},
        "ood_scenarios": [r["label"] for r in ood_rows],
        "ood_steps": ood_steps,
        "ood_tournament": ood_summary,
        "selected_variant": selected_variant,
        "selected_ood_mae": float(selected_mae),
        "outputs": {
            "trained_artifacts_v5_ensemble": str(ens_art_path),
            "trained_artifacts_v5": str(std_art_path),
            "kaggle_submit_v5_ensemble_standalone": str(standalone_path),
            "ensemble_ood_comparison_v5": str(out_dir / "ensemble_ood_comparison_v5.png"),
        },
    }
    rep_path = out_dir / "ensemble_report_v5.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Completed v5 Team Ensemble merge in {report['wall_seconds']:.1f}s -> {ens_art_path}", flush=True)


if __name__ == "__main__":
    main()
