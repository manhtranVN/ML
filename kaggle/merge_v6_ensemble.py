"""OOD-Gated Team Ensemble Merger for Mạnh & Phong Parallel v6 Co-Training.

Discovers or loads trained artifacts from Mạnh (`trained_artifacts_v6_manh.json`)
and Phong (`trained_artifacts_v6_phong.json`), constructs inverse-OOD-MAE weighted
multi-model ensembles (Stage-A 3-horizon Kalman-6 forecaster + Stage-B2 control
head + blended params), and evaluates all 7 candidates (`v5_reference_baseline`,
`v6_physics_baseline`, solo winners, and 3 team ensembles) strictly on the untouched
OOD benchmark with `OOD_SAFETY_MARGIN = 1e-5` before baking the Team submission.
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

from smart_buildings.policies.economic_mpc_v5 import DEFAULT_V5_PARAMS  # noqa: E402
from smart_buildings.policies.economic_mpc_v6 import (  # noqa: E402
    DEFAULT_V6_PARAMS,
    V6_PARAM_BOUNDS,
    init_zero_control_head,
)
from train_v6_pipeline import (  # noqa: E402
    MODE_PRESETS,
    OOD_SAFETY_MARGIN,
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
        obj = json.loads(cand.read_text(encoding="utf-8"))
        if not str(obj.get("schema_version", "")).startswith("v6_"):
            raise ValueError(f"Incompatible schema_version in {cand}: {obj.get('schema_version')}")
        return obj, cand

    exact_name = f"trained_artifacts_v6_{role}.json"
    cands: list[Path] = []
    for root in search_roots:
        if root.is_dir():
            cands.extend(root.rglob(exact_name))
    cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for cand in cands:
        obj = json.loads(cand.read_text(encoding="utf-8"))
        if str(obj.get("schema_version", "")).startswith("v6_"):
            return obj, cand

    fallback_cands: list[Path] = []
    for root in search_roots:
        if root.is_dir():
            fallback_cands.extend(root.rglob("trained_artifacts_v6.json"))
    fallback_cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for cand in fallback_cands:
        obj = json.loads(cand.read_text(encoding="utf-8"))
        if str(obj.get("schema_version", "")).startswith("v6_") and obj.get("worker_role") == role:
            return obj, cand

    roots_str = ", ".join(str(r) for r in search_roots)
    raise FileNotFoundError(
        f"Could not find {exact_name} under [{roots_str}]. "
        f"Attach both Mạnh & Phong v6 training notebook outputs as Inputs (or pass --manh / --phong)."
    )


def _sanitize_v6_params(raw_params: Mapping[str, Any] | None) -> dict[str, float]:
    out = dict(DEFAULT_V6_PARAMS)
    if not isinstance(raw_params, Mapping):
        return out
    for k, v in raw_params.items():
        if k in out:
            lo, hi = V6_PARAM_BOUNDS[k]
            out[k] = min(max(float(v), lo), hi)
    return out


def _extract_bundle(
    art: Mapping[str, Any],
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, Any] | None, dict[str, Any] | None]:
    """Extract B0, B1, B2-base params plus forecaster & control head from worker artifact."""
    bundle = art.get("trained_ml_bundle")
    src = bundle if isinstance(bundle, Mapping) and bundle else art
    b1_params = _sanitize_v6_params(src.get("b1_policy_params") or src.get("policy_params") or art.get("policy_params"))
    b0_params = _sanitize_v6_params(src.get("b0_policy_params") or b1_params)
    b2_params = _sanitize_v6_params(src.get("b2_base_params") or b1_params)
    return b0_params, b1_params, b2_params, src.get("forecaster_weights"), src.get("control_head_weights")


def _compute_inverse_loss_weights(
    manh_art: Mapping[str, Any], phong_art: Mapping[str, Any]
) -> tuple[float, float]:
    """Inverse-OOD-MAE weights clamped to [0.35, 0.65] for balanced team blending."""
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
        w_m = min(max(inv_m / (inv_m + inv_p), 0.35), 0.65)
        return float(w_m), float(1.0 - w_m)
    return 0.5, 0.5


def _blend_params(
    m_params: Mapping[str, float], p_params: Mapping[str, float], w_m: float, w_p: float
) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, dval in DEFAULT_V6_PARAMS.items():
        lo, hi = V6_PARAM_BOUNDS[k]
        blended = w_m * float(m_params.get(k, dval)) + w_p * float(p_params.get(k, dval))
        out[k] = min(max(blended, lo), hi)
    return out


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
    """Save clean OOD bar chart comparing v5 reference, v6 physics, solo workers, and team winner."""
    key_order = [
        "v5_reference_baseline",
        "v6_physics_baseline",
        "manh_solo_winner",
        "phong_solo_winner",
    ]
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
    w = min(0.16, 0.80 / max(len(key_order), 1))
    palette = ["#94a3b8", "#64748b", "#0284c7", "#f59e0b", "#16a34a"]

    fig, ax = plt.subplots(figsize=(max(9.5, 2.3 * len(sc_names)), 4.6))
    for idx, vname in enumerate(key_order):
        vals = [ood_summary[vname]["per_scenario"][s]["mae"] for s in sc_names[:-1]]
        vals.append(ood_summary[vname]["mean_mae"])
        offset = (idx - 0.5 * (len(key_order) - 1)) * w
        lbl = f"{vname} *" if vname == selected_variant else vname
        ax.bar(x + offset, vals, width=w, label=lbl, color=palette[idx % len(palette)])
    ax.set_xticks(x)
    ax.set_xticklabels(sc_names, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("MAE vs Zero (Lower is Better)")
    ax.set_title("Mạnh & Phong v6 Co-Training vs OOD-Gated Team Ensemble (incl. v5 Ref)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "ensemble_ood_comparison_v6.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manh", type=Path, default=None, help="Path to trained_artifacts_v6_manh.json.")
    parser.add_argument("--phong", type=Path, default=None, help="Path to trained_artifacts_v6_phong.json.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Root directory to auto-discover worker artifacts (default: /kaggle/input and .).",
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "fast", "full"),
        default="full",
        help="OOD tournament budget preset.",
    )
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_REPO_ROOT / "results" / "v6_ensemble")
    parser.add_argument("--scratch-dir", type=Path, default=None)
    parser.add_argument(
        "--loader-src",
        "--submit-template",
        dest="loader_src",
        type=Path,
        default=None,
        help="Path to kaggle_submit_v6_loader.py template.",
    )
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
        args.loader_src.resolve()
        if args.loader_src is not None
        else (repo_root / "submissions" / "kaggle_submit_v6_loader.py")
    )

    search_roots = (
        [args.input_dir.resolve()]
        if args.input_dir is not None
        else [Path("/kaggle/input"), Path("/kaggle/working"), Path(".")]
    )
    manh_art, manh_src = _discover_role_artifact("manh", args.manh, search_roots)
    phong_art, phong_src = _discover_role_artifact("phong", args.phong, search_roots)

    w_m, w_p = _compute_inverse_loss_weights(manh_art, phong_art)
    m_b0, m_b1, m_b2, m_fc, m_ch = _extract_bundle(manh_art)
    p_b0, p_b1, p_b2, p_fc, p_ch = _extract_bundle(phong_art)

    fc_ens = _build_forecaster_ensemble(m_fc, p_fc, w_m, w_p)
    ch_ens = _build_control_head_ensemble(m_ch, p_ch, w_m, w_p)

    # Pure physics params + blended B0 ML weights (zero risk of ES drift)
    ens_b0_params = dict(DEFAULT_V6_PARAMS)
    for k in ("w_ml_drift", "w_ml_med", "w_ml_long"):
        lo, hi = V6_PARAM_BOUNDS[k]
        ens_b0_params[k] = min(max(w_m * m_b0[k] + w_p * p_b0[k], lo), hi)

    ens_b1_params = _blend_params(m_b1, p_b1, w_m, w_p)
    ens_b2_params = _blend_params(m_b2, p_b2, w_m, w_p)

    v5_phys_params = dict(DEFAULT_V5_PARAMS)
    v5_phys_params["w_ml_drift"] = 0.0
    v5_phys_params["w_ml_med"] = 0.0
    v5_phys_params["w_ml_long"] = 0.0
    v6_phys_params = dict(DEFAULT_V6_PARAMS)

    print(
        f"========================================================================\n"
        f"Smart Buildings v6 Team Ensemble Merger | mode={args.mode} | workers={workers}\n"
        f"  Mạnh  ({w_m:.3f}): {manh_src} (ood_mae={manh_art.get('ood_mae')})\n"
        f"  Phong ({w_p:.3f}): {phong_src} (ood_mae={phong_art.get('ood_mae')})\n"
        f"========================================================================",
        flush=True,
    )

    splits = build_splits(repo_root, scratch_dir / "generated_data", preset, worker_role="solo")
    ood_rows = splits["ood"]
    ood_steps = int(preset["ood_steps"])

    candidates: list[tuple[str, str, dict[str, float], dict[str, Any] | None, dict[str, Any] | None]] = [
        ("v5_reference_baseline", "v5", v5_phys_params, None, None),
        ("v6_physics_baseline", "v6", v6_phys_params, None, None),
        (
            "manh_solo_winner",
            "v6",
            _sanitize_v6_params(manh_art.get("policy_params")),
            manh_art.get("forecaster_weights"),
            manh_art.get("control_head_weights"),
        ),
        (
            "phong_solo_winner",
            "v6",
            _sanitize_v6_params(phong_art.get("policy_params")),
            phong_art.get("forecaster_weights"),
            phong_art.get("control_head_weights"),
        ),
        ("ensemble_fc_physics_params", "v6", ens_b0_params, fc_ens, None),
        ("ensemble_fc_blended_b1", "v6", ens_b1_params, fc_ens, None),
        ("ensemble_full_dual_neural", "v6", ens_b2_params, fc_ens, ch_ens),
    ]

    spawn_ctx = multiprocessing.get_context("spawn")
    tasks = [
        (c_idx, kind, sc["label"], sc["gin_path"], p, fc, ch, ood_steps)
        for c_idx, (_, kind, p, fc, ch) in enumerate(candidates)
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
    print(f"=== Team Ensemble 7-Candidate OOD Tournament ({len(ood_rows)} scenarios x {ood_steps} steps) ===", flush=True)
    for cname, _, _, _, _ in candidates:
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

    v6_phys_mae = float(ood_summary["v6_physics_baseline"]["mean_mae"])
    v5_ref_mae = float(ood_summary["v5_reference_baseline"]["mean_mae"])
    contenders = (
        "manh_solo_winner",
        "phong_solo_winner",
        "ensemble_fc_physics_params",
        "ensemble_fc_blended_b1",
        "ensemble_full_dual_neural",
    )
    best_contender = min(contenders, key=lambda k: ood_summary[k]["mean_mae"])
    best_contender_mae = float(ood_summary[best_contender]["mean_mae"])

    if best_contender_mae < v6_phys_mae - OOD_SAFETY_MARGIN:
        selected_variant = best_contender
    else:
        selected_variant = "v6_physics_baseline"

    selected_mae = float(ood_summary[selected_variant]["mean_mae"])
    _, _, win_params, win_fc, win_ch = next(c for c in candidates if c[0] == selected_variant)
    print(
        f"  Team Anti-Overfitting Gate Winner: {selected_variant} "
        f"(OOD MAE={selected_mae:.5f}, v6_phys={v6_phys_mae:.5f}, v5_ref={v5_ref_mae:.5f})",
        flush=True,
    )

    ensemble_artifacts = {
        "schema_version": "v6_mpc_ensemble_1.0",
        "source": "kaggle_v6_ensemble_merge",
        "selected_variant": selected_variant,
        "ood_mae": float(selected_mae),
        "v6_physics_ood_mae": v6_phys_mae,
        "v5_reference_ood_mae": v5_ref_mae,
        "weights": {"manh": float(w_m), "phong": float(w_p)},
        "policy_params": {k: float(v) for k, v in win_params.items()},
        "forecaster_weights": win_fc,
        "control_head_weights": win_ch,
        "trained_ml_bundle": {
            "policy_params": ens_b1_params,
            "b0_policy_params": ens_b0_params,
            "b1_policy_params": ens_b1_params,
            "b2_base_params": ens_b2_params,
            "forecaster_weights": fc_ens,
            "control_head_weights": ch_ens,
        },
    }

    art_json = json.dumps(ensemble_artifacts, indent=2)
    ens_art_path = out_dir / "trained_artifacts_v6_ensemble.json"
    std_art_path = out_dir / "trained_artifacts_v6.json"
    ens_art_path.write_text(art_json, encoding="utf-8")
    std_art_path.write_text(art_json, encoding="utf-8")

    standalone_path = out_dir / "kaggle_submit_v6_ensemble_standalone.py"
    _bake_standalone_submission(submit_template, ensemble_artifacts, standalone_path)
    _generate_ensemble_plot(out_dir, ood_summary, selected_variant)

    report = {
        "schema_version": "v6_mpc_ensemble_1.0",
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
        "v6_physics_ood_mae": v6_phys_mae,
        "v5_reference_ood_mae": v5_ref_mae,
        "outputs": {
            "trained_artifacts_v6_ensemble": str(ens_art_path),
            "trained_artifacts_v6": str(std_art_path),
            "kaggle_submit_v6_ensemble_standalone": str(standalone_path),
            "ensemble_ood_comparison_v6": str(out_dir / "ensemble_ood_comparison_v6.png"),
        },
    }
    rep_path = out_dir / "ensemble_report_v6.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Completed v6 Team Ensemble merge in {report['wall_seconds']:.1f}s -> {ens_art_path}", flush=True)


if __name__ == "__main__":
    main()
