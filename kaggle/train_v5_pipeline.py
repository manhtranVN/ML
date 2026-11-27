"""End-to-End Kaggle ML Training Pipeline (v5: Economic MPC + Multi-Horizon Neural ES).

Designed to run natively on Kaggle Notebooks (CPU 4-core or GPU T4/P100) with
`Internet = ON`, and also supports local `--mode smoke --workers 1` verification.

Pipeline stages:
  Stage 0: Procedural unseen-building generation + strict disjoint Train/Val/OOD split
           (all scratch/cache/checkpoint files isolated to --scratch-dir).
  Stage 1: Persistent `spawn` worker pool rollouts collecting 19-feature multi-horizon traces.
  Stage 2: Stage-A Multi-Horizon Drift Forecaster CV across 3 horizons (15m, 60m, 180m)
           comparing Ridge, Huber, sklearn MLP, PyTorch CUDA MLP (64-32 & 96-48 SiLU).
  Stage 3: Stage-B Stratified Antithetic Rank-Shaped Adam-ES over 19 policy params (B1)
           and 154-weight per-zone Neural Residual Control Head (B2), with end-of-phase
           mean (`mu`) evaluation and checkpoints.
  Stage 4: Strict 100% unseen-building OOD benchmark (including live v4 reference),
           anti-overfitting gate, report plots, `trained_artifacts_v5.json`,
           `training_report_v5.json`, and `kaggle_submit_v5_standalone.py`.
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
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gc
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import pprint
import py_compile
import random
import sys
import time
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import yaml

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    torch = None
    nn = None

SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_REPO_ROOT = SCRIPT_PATH.parents[1]
if str(DEFAULT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_REPO_ROOT))

from smart_buildings.evaluate import (  # noqa: E402
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.policies.economic_mpc_v5 import (  # noqa: E402
    CONTROL_HEAD_DIM,
    DEFAULT_V5_PARAMS,
    EconomicMPCNeuralPolicy,
    V5_FORECASTER_FEATURES,
    V5_PARAM_BOUNDS,
    V5_PARAM_NAMES,
    init_zero_control_head,
    pack_control_head,
    unpack_control_head,
)
from smart_buildings.smart_control.utils.config_generator import generate_config  # noqa: E402
from smart_buildings.smart_control.utils.materials import draw_materials  # noqa: E402
from smart_buildings.smart_control.utils.scenario_generator import (  # noqa: E402
    check_zone_floor_areas,
    generate_scenario_from_config,
    load_scenario_from_parts,
    scenario_config_from_dict,
)

try:  # noqa: E402
    from smart_buildings.policies.neural_residual_v4 import (
        DEFAULT_V4_PARAMS,
        NeuralResidualPhysicsPolicy,
    )
except ImportError:
    DEFAULT_V4_PARAMS = None
    NeuralResidualPhysicsPolicy = None

MODE_PRESETS: dict[str, dict[str, Any]] = {
    "smoke": {
        "num_proc_train_bldgs": 1,
        "num_proc_ood_bldgs": 1,
        "stage_a_steps": 96,
        "stage_b_steps": 96,
        "ood_steps": 96,
        "train_shipped_limit": 2,
        "val_shipped_limit": 1,
        "ood_shipped_limit": 1,
        "b1_gens": 1,
        "b1_pop": 4,
        "b2_gens": 1,
        "b2_pop": 4,
        "torch_epochs": 4,
        "rl_max_scenarios": 2,
    },
    "standard": {
        "num_proc_train_bldgs": 2,
        "num_proc_ood_bldgs": 1,
        "stage_a_steps": 864,
        "stage_b_steps": 576,
        "ood_steps": 1152,
        "train_shipped_limit": 12,
        "val_shipped_limit": 4,
        "ood_shipped_limit": 4,
        "b1_gens": 12,
        "b1_pop": 6,
        "b2_gens": 8,
        "b2_pop": 6,
        "torch_epochs": 25,
        "rl_max_scenarios": 4,
    },
    "full": {
        "num_proc_train_bldgs": 4,
        "num_proc_ood_bldgs": 2,
        "stage_a_steps": 1440,
        "stage_b_steps": 720,
        "ood_steps": 1440,
        "train_shipped_limit": 20,
        "val_shipped_limit": 5,
        "ood_shipped_limit": 5,
        "b1_gens": 24,
        "b1_pop": 8,
        "b2_gens": 18,
        "b2_pop": 8,
        "torch_epochs": 40,
        "rl_max_scenarios": 5,
    },
}

TRAIN_SHIPPED_BUILDINGS = {
    "building_train_1",
    "building_train_2",
    "building_train_4",
    "building_train_5",
}
VAL_SHIPPED_BUILDINGS = {"building_train_7"}
OOD_SHIPPED_BUILDINGS = {"building_train_8"}

PROC_TRAIN_WEATHERS = [
    "fairbanks_3",
    "phoenix_2",
    "singapore_5",
    "denver_4",
    "atlanta_7",
    "minneapolis_4",
    "minneapolis_5",
    "minneapolis_6",
]
PROC_TRAIN_WEATHERS_PHONG = [
    "minneapolis_4",
    "fairbanks_3",
    "phoenix_2",
    "singapore_5",
    "atlanta_7",
    "denver_4",
    "minneapolis_5",
    "minneapolis_6",
]
PROC_OOD_WEATHERS = [
    "minneapolis_1",
    "fairbanks_6",
    "phoenix_7",
    "singapore_2",
]

COMPACT_GENERATOR_RANGES: dict[str, Any] = {
    "width": (315, 425),
    "height": (190, 295),
    "num_floors": (2, 3),
    "min_room_size": (26, 36),
    "room_size_span": (11, 16),
    "shape_ratio": (0.28, 0.40),
    "composite_coverage": (0.65, 0.85),
    "composite_style": "architectural",
    "num_ahus": (3, 6),
    "occupants_per_zone": (1, 2),
}

STATION_PRIORITY = {
    "fairbanks": 0,
    "phoenix": 1,
    "singapore": 2,
    "denver": 3,
    "atlanta": 4,
    "minneapolis": 5,
}
# Compact buildings simulate ~1.8x faster than building_train_2/5 during Stage-B ES
COMPACT_BLDG_PRIORITY = {
    "building_train_1": 0,
    "building_train_4": 1,
    "building_train_5": 3,
    "building_train_2": 4,
}
HEAVY_BLDG_PRIORITY = {
    "building_train_5": 0,
    "building_train_2": 1,
    "building_train_4": 3,
    "building_train_1": 4,
}


def _worker_init(repo_root_str: str) -> None:
    """Pin single-thread numeric libs and working directory inside spawn workers."""
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[var] = "1"
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    os.chdir(repo_root_str)


def _normalize_gin_slashes(gin_path: Path) -> None:
    text = gin_path.read_text(encoding="utf-8")
    fixed = (
        "\n".join(
            line.replace("\\", "/")
            if ("=" in line and "\\" in line and ('"' in line or "'" in line))
            else line
            for line in text.splitlines()
        )
        + "\n"
    )
    gin_path.write_text(fixed, encoding="utf-8")


def _encode_params(params: Mapping[str, float]) -> np.ndarray:
    z = np.zeros(len(V5_PARAM_NAMES), dtype=np.float64)
    for i, name in enumerate(V5_PARAM_NAMES):
        lo, hi = V5_PARAM_BOUNDS[name]
        z[i] = min(max((float(params[name]) - lo) / (hi - lo), 0.0), 1.0)
    return z


def _decode_params(z: Sequence[float] | np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for i, name in enumerate(V5_PARAM_NAMES):
        lo, hi = V5_PARAM_BOUNDS[name]
        v = min(max(float(z[i]), 0.0), 1.0)
        out[name] = lo + v * (hi - lo)
    return out


def _collect_trajectory_worker(args: tuple[str, str, int]) -> dict[str, Any]:
    """Roll out v5 physics policy and extract 19-feature 3-horizon samples."""
    label, gin_abs, num_steps = args
    t0 = time.perf_counter()
    gin_path = Path(gin_abs)
    env = load_hybrid_environment(gin_path)
    env._metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()
    params = dict(DEFAULT_V5_PARAMS)
    params["w_ml_drift"] = 0.0
    params["w_ml_med"] = 0.0
    params["w_ml_long"] = 0.0

    policy = EconomicMPCNeuralPolicy(
        meta,
        spec,
        params=params,
        forecaster_weights=None,
        control_head_weights=None,
        record_trace=True,
    )
    obs, _ = env.reset()
    for _ in range(num_steps):
        act = validate_action(policy.get_action(obs), spec)
        obs, _, terminated, truncated, _ = env.step(act)
        if terminated or truncated:
            break

    by_zone: dict[str, list[tuple[int, list[float], float]]] = defaultdict(list)
    for step_idx, vav_id, feat, d_z in policy.trace_buffer:
        by_zone[vav_id].append((step_idx, feat, d_z))

    x_list: list[list[float]] = []
    y_list: list[list[float]] = []
    for seq in by_zone.values():
        seq.sort(key=lambda item: item[0])
        n = len(seq)
        for i in range(6, n - 36):
            _, feat_i, d_i = seq[i]
            d_15m = float(np.mean([seq[j][2] for j in range(i + 1, i + 4)]) - d_i)
            d_60m = float(np.mean([seq[j][2] for j in range(i + 1, i + 13)]) - d_i)
            d_180m = float(np.mean([seq[j][2] for j in range(i + 1, i + 37)]) - d_i)
            x_list.append(feat_i)
            y_list.append(
                [
                    min(max(d_15m, -0.8), 0.8),
                    min(max(d_60m, -0.8), 0.8),
                    min(max(d_180m, -0.8), 0.8),
                ]
            )

    elapsed = time.perf_counter() - t0
    del env, meta, policy, obs
    gc.collect()
    return {
        "label": label,
        "elapsed_s": float(elapsed),
        "X": (
            np.asarray(x_list, dtype=np.float32)
            if x_list
            else np.zeros((0, len(V5_FORECASTER_FEATURES)), dtype=np.float32)
        ),
        "Y": (
            np.asarray(y_list, dtype=np.float32)
            if y_list
            else np.zeros((0, 3), dtype=np.float32)
        ),
    }


def _eval_episode_worker(
    args: tuple[
        int,
        str,
        str,
        str,
        dict[str, float],
        dict[str, Any] | None,
        dict[str, Any] | None,
        int,
    ],
) -> dict[str, Any]:
    """Evaluate one v5 or v4 policy configuration on one scenario inside spawn worker."""
    cand_idx, policy_ver, label, gin_abs, params, fc_weights, ch_weights, num_steps = args
    gin_path = Path(gin_abs)
    env = load_hybrid_environment(gin_path)
    env._metrics_path = None
    meta = create_building_meta_data(env, gin_path.parent)
    spec = env.action_spec()

    if policy_ver == "v4":
        assert NeuralResidualPhysicsPolicy is not None
        policy: Any = NeuralResidualPhysicsPolicy(
            meta,
            spec,
            params=params,
            forecaster_weights=fc_weights,
            control_head_weights=ch_weights,
            record_trace=False,
        )
    else:
        policy = EconomicMPCNeuralPolicy(
            meta,
            spec,
            params=params,
            forecaster_weights=fc_weights,
            control_head_weights=ch_weights,
            record_trace=False,
        )

    obs, _ = env.reset()
    total_rew = 0.0
    steps = 0
    step_ms: list[float] = []
    for _ in range(num_steps):
        t0 = time.perf_counter()
        raw_act = policy.get_action(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        act = validate_action(raw_act, spec)
        obs, rew, term, trunc, _ = env.step(act)
        total_rew += float(rew)
        steps += 1
        if term or trunc:
            break

    n_zones = len(meta.get("zone_temp_indices", []))
    del env, meta, policy, obs
    gc.collect()
    return {
        "cand_idx": int(cand_idx),
        "label": label,
        "mae": float(-total_rew / max(steps, 1)),
        "steps": int(steps),
        "n_zones": int(n_zones),
        "mean_ms": float(np.mean(step_ms)) if step_ms else 0.0,
        "max_ms": float(np.max(step_ms)) if step_ms else 0.0,
    }


def _generate_procedural_buildings(
    repo_root: Path,
    gen_dir: Path,
    start_seed: int,
    count_needed: int,
    weather_pool: Sequence[str],
    max_attempts: int = 40,
) -> list[dict[str, str]]:
    """Generate compact valid procedural buildings paired with designated weathers."""
    if count_needed <= 0:
        return []

    b_dir = gen_dir / "buildings"
    s_dir = gen_dir / "scenarios"
    b_dir.mkdir(parents=True, exist_ok=True)
    s_dir.mkdir(parents=True, exist_ok=True)

    candidate_seeds = list(range(start_seed, start_seed + max_attempts))
    digest = hashlib.sha256(repr(candidate_seeds).encode()).digest()
    materials_list = draw_materials(
        random.Random(int.from_bytes(digest[:8], "big")), len(candidate_seeds)
    )

    out_scenarios: list[dict[str, str]] = []
    kept = 0
    w_idx = 0
    for seed, mats in zip(candidate_seeds, materials_list):
        if kept >= count_needed:
            break
        b_name = f"building_{seed:04d}"
        cfg = generate_config(
            name=b_name,
            seed=seed,
            building_shape="composite",
            **COMPACT_GENERATOR_RANGES,
        )
        cfg["materials"] = mats
        try:
            check_zone_floor_areas(scenario_config_from_dict(cfg))
        except ValueError:
            continue

        yaml_path = b_dir / f"{b_name}.yaml"
        yaml_path.write_text(
            yaml.dump(cfg, default_flow_style=False, sort_keys=False), encoding="utf-8"
        )

        weather_name = weather_pool[w_idx % len(weather_pool)]
        w_idx += 1
        weather_yaml = repo_root / "smart_buildings" / "weather" / f"{weather_name}.yaml"
        sc_cfg = load_scenario_from_parts(
            str(yaml_path),
            str(weather_yaml),
            output_base_dir=str(s_dir),
        )
        try:
            res = generate_scenario_from_config(sc_cfg)
        except ValueError:
            continue

        gin_path = Path(res["gin_config_path"]).resolve()
        _normalize_gin_slashes(gin_path)
        label = f"{b_name}/{weather_name}"
        out_scenarios.append(
            {
                "label": label,
                "building": b_name,
                "weather": weather_name,
                "station": weather_name.rsplit("_", 1)[0],
                "gin_path": str(gin_path),
                "source": "procedural",
            }
        )
        kept += 1
        print(
            f"  [GEN] {label:28s} | rooms={res['num_rooms']:2d}, AHUs={res['num_ahus']} | seed={seed}",
            flush=True,
        )

    if kept < count_needed:
        raise RuntimeError(
            f"Could only generate {kept}/{count_needed} valid procedural buildings from start_seed={start_seed}"
        )
    return out_scenarios


def build_splits(
    repo_root: Path,
    gen_dir: Path,
    preset: Mapping[str, Any],
    worker_role: str = "solo",
) -> dict[str, list[dict[str, str]]]:
    """Construct strictly building-disjoint Train, Val, and OOD scenario lists."""
    manifest_path = repo_root / "smart_buildings" / "training_set.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    scenarios = manifest.get("scenarios", [])

    def _collect_shipped(target_buildings: set[str], limit: int) -> list[dict[str, str]]:
        rows = []
        for idx, item in enumerate(scenarios):
            b = item["building"]
            w = item["weather"]
            if b not in target_buildings:
                continue
            gin_path = (
                repo_root / "smart_buildings" / "training_scenarios" / b / w / "config.gin"
            ).resolve()
            if not gin_path.exists():
                continue
            station = w.rsplit("_", 1)[0]
            rows.append(
                {
                    "label": f"{b}/{w}",
                    "building": b,
                    "weather": w,
                    "station": station,
                    "gin_path": str(gin_path),
                    "source": "shipped",
                    "_sort_key": (STATION_PRIORITY.get(station, 99), idx),
                }
            )
        by_station: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_station[r["station"]].append(r)
        ordered_stations = sorted(
            by_station.keys(), key=lambda s: STATION_PRIORITY.get(s, 99)
        )
        for s_idx, s in enumerate(ordered_stations):
            by_station[s].sort(key=lambda r: r["building"])
            b_len = len(by_station[s])
            if b_len > 1:
                shift = s_idx % b_len
                by_station[s] = by_station[s][shift:] + by_station[s][:shift]

        interleaved: list[dict[str, str]] = []
        round_idx = 0
        while len(interleaved) < limit:
            added = False
            for s in ordered_stations:
                bucket = by_station[s]
                if round_idx < len(bucket):
                    item = dict(bucket[round_idx])
                    item.pop("_sort_key", None)
                    interleaved.append(item)
                    added = True
                    if len(interleaved) >= limit:
                        break
            if not added:
                break
            round_idx += 1
        return interleaved

    train_shipped = _collect_shipped(
        TRAIN_SHIPPED_BUILDINGS, int(preset["train_shipped_limit"])
    )
    val_shipped = _collect_shipped(
        VAL_SHIPPED_BUILDINGS, int(preset["val_shipped_limit"])
    )
    ood_shipped = _collect_shipped(
        OOD_SHIPPED_BUILDINGS, int(preset["ood_shipped_limit"])
    )

    train_proc_seed = 640 if worker_role == "phong" else 600
    train_proc_weathers = PROC_TRAIN_WEATHERS_PHONG if worker_role == "phong" else PROC_TRAIN_WEATHERS

    print(f"=== Stage 0 ({worker_role}): Generating Leakage-Free Procedural Buildings ===", flush=True)
    proc_train = _generate_procedural_buildings(
        repo_root,
        gen_dir / "train",
        start_seed=train_proc_seed,
        count_needed=int(preset["num_proc_train_bldgs"]),
        weather_pool=train_proc_weathers,
    )
    # Common OOD split stays 100% identical across solo / manh / phong for fair ensemble gating
    proc_ood = _generate_procedural_buildings(
        repo_root,
        gen_dir / "ood",
        start_seed=700,
        count_needed=int(preset["num_proc_ood_bldgs"]),
        weather_pool=PROC_OOD_WEATHERS,
    )

    train_all = train_shipped + proc_train
    val_all = val_shipped
    ood_all = ood_shipped + proc_ood

    train_bldgs = {r["building"] for r in train_all}
    val_bldgs = {r["building"] for r in val_all}
    ood_bldgs = {r["building"] for r in ood_all}
    assert not (train_bldgs & val_bldgs), f"Train/Val building leak: {train_bldgs & val_bldgs}"
    assert not (train_bldgs & ood_bldgs), f"Train/OOD building leak: {train_bldgs & ood_bldgs}"
    assert not (val_bldgs & ood_bldgs), f"Val/OOD building leak: {val_bldgs & ood_bldgs}"

    print(
        f"  Split counts -> Train={len(train_all)} ({len(train_bldgs)} bldgs) | "
        f"Val={len(val_all)} ({len(val_bldgs)} bldgs) | OOD={len(ood_all)} ({len(ood_bldgs)} bldgs)",
        flush=True,
    )
    return {"train": train_all, "val": val_all, "ood": ood_all}


def _extract_torch_layers(net: Any, hidden_act: str) -> list[dict[str, Any]]:
    assert nn is not None
    linear_modules = [m for m in net.modules() if isinstance(m, nn.Linear)]
    exported: list[dict[str, Any]] = []
    for idx, mod in enumerate(linear_modules):
        w_np = mod.weight.detach().cpu().numpy().T.astype(np.float64)
        b_np = mod.bias.detach().cpu().numpy().astype(np.float64)
        act_name = hidden_act if idx < len(linear_modules) - 1 else "linear"
        exported.append(
            {
                "W": [[float(x) for x in row] for row in w_np],
                "b": [float(v) for v in b_np],
                "act": act_name,
            }
        )
    return exported


def _build_torch_mlp(in_dim: int, out_dim: int, hidden: tuple[int, int], act: str, dropout: float) -> Any:
    assert nn is not None
    act_cls = nn.SiLU if act == "silu" else nn.Tanh
    layers: list[Any] = [nn.Linear(in_dim, hidden[0]), act_cls()]
    if dropout > 0.0:
        layers.append(nn.Dropout(dropout))
    layers.extend([nn.Linear(hidden[0], hidden[1]), act_cls()])
    if dropout > 0.0:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(hidden[1], out_dim))
    return nn.Sequential(*layers)


def _train_torch_mlp_cv(
    X_tr_s: np.ndarray,
    Y_tr: np.ndarray,
    X_va_s: np.ndarray,
    Y_va: np.ndarray,
    hidden: tuple[int, int],
    act: str,
    dropout: float,
    epochs: int,
    seed: int,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    loss_beta: float = 0.15,
) -> tuple[list[dict[str, Any]], int, np.ndarray, str]:
    """Train 3-horizon PyTorch MLP on CUDA/CPU and return NumPy weights & val predictions."""
    assert torch is not None and nn is not None
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    net = _build_torch_mlp(X_tr_s.shape[1], Y_tr.shape[1], hidden, act, dropout).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    loss_fn = nn.SmoothL1Loss(beta=loss_beta)

    tr_ds = TensorDataset(
        torch.tensor(X_tr_s, dtype=torch.float32),
        torch.tensor(Y_tr, dtype=torch.float32),
    )
    batch_size = min(2048, max(64, len(X_tr_s) // 16))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    X_va_t = torch.tensor(X_va_s, dtype=torch.float32, device=device)
    Y_va_t = torch.tensor(Y_va, dtype=torch.float32, device=device)

    best_loss = float("inf")
    best_epoch = epochs
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    for ep in range(1, epochs + 1):
        net.train()
        for xb, yb in tr_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            loss = loss_fn(net(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()

        net.eval()
        with torch.no_grad():
            va_loss = float(loss_fn(net(X_va_t), Y_va_t).item())
        if va_loss < best_loss:
            best_loss = va_loss
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred_va = net(X_va_t).cpu().numpy()

    return _extract_torch_layers(net, act), best_epoch, pred_va, str(device)


def _train_torch_mlp_full(
    X_all_s: np.ndarray,
    Y_all: np.ndarray,
    hidden: tuple[int, int],
    act: str,
    dropout: float,
    epochs: int,
    seed: int,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    loss_beta: float = 0.15,
) -> list[dict[str, Any]]:
    """Refit winning PyTorch architecture on full train+val dataset for fixed best_epoch."""
    assert torch is not None and nn is not None
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    net = _build_torch_mlp(X_all_s.shape[1], Y_all.shape[1], hidden, act, dropout).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    loss_fn = nn.SmoothL1Loss(beta=loss_beta)
    ds = TensorDataset(
        torch.tensor(X_all_s, dtype=torch.float32),
        torch.tensor(Y_all, dtype=torch.float32),
    )
    batch_size = min(2048, max(64, len(X_all_s) // 16))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    for _ in range(max(1, epochs)):
        net.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            loss = loss_fn(net(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()

    net.eval()
    return _extract_torch_layers(net, act)


def _fit_sklearn_candidate_layers(
    cname: str,
    X_s: np.ndarray,
    Y: np.ndarray,
    seed: int,
) -> tuple[list[dict[str, Any]], str]:
    in_dim = int(X_s.shape[1])
    out_dim = int(Y.shape[1])
    if cname == "ridge_100":
        m = Ridge(alpha=100.0)
        m.fit(X_s, Y)
        coef = np.asarray(m.coef_, dtype=np.float64)
        if coef.ndim == 1:
            coef = coef[None, :]
        w_np = coef.T
        b_np = np.asarray(m.intercept_, dtype=np.float64).reshape(-1)
        layers = [
            {
                "W": [[float(x) for x in row] for row in w_np],
                "b": [float(v) for v in b_np],
                "act": "linear",
            }
        ]
        return layers, f"{in_dim} -> {out_dim} ({cname})"

    if cname == "huber_10":
        models = [HuberRegressor(alpha=10.0, max_iter=400).fit(X_s, Y[:, k]) for k in range(out_dim)]
        w_np = np.column_stack([np.asarray(mk.coef_, dtype=np.float64) for mk in models])
        b_np = np.array(
            [float(np.asarray(mk.intercept_).reshape(-1)[0]) for mk in models],
            dtype=np.float64,
        )
        layers = [
            {
                "W": [[float(x) for x in row] for row in w_np],
                "b": [float(v) for v in b_np],
                "act": "linear",
            }
        ]
        return layers, f"{in_dim} -> {out_dim} ({cname})"

    if cname in ("sklearn_mlp_32_16", "sklearn_mlp_48_24"):
        hidden_sizes = (48, 24) if cname == "sklearn_mlp_48_24" else (32, 16)
        m = MLPRegressor(
            hidden_layer_sizes=hidden_sizes,
            activation="tanh",
            alpha=2.0,
            max_iter=150,
            early_stopping=True,
            random_state=seed,
        )
        m.fit(X_s, Y)
        layers = []
        for idx, (w_mat, b_vec) in enumerate(zip(m.coefs_, m.intercepts_)):
            w_np = np.asarray(w_mat, dtype=np.float64)
            b_np = np.asarray(b_vec, dtype=np.float64).reshape(-1)
            layers.append(
                {
                    "W": [[float(x) for x in row] for row in w_np],
                    "b": [float(v) for v in b_np],
                    "act": "tanh" if idx < len(m.coefs_) - 1 else "linear",
                }
            )
        return layers, f"{in_dim} -> {hidden_sizes[0]}(tanh) -> {hidden_sizes[1]}(tanh) -> {out_dim} ({cname})"

    raise ValueError(f"Unknown sklearn candidate: {cname}")


def _forward_layers_np(X_s: np.ndarray, layers: list[dict[str, Any]]) -> np.ndarray:
    h = np.asarray(X_s, dtype=np.float64)
    for layer in layers:
        h = h @ np.asarray(layer["W"], dtype=np.float64) + np.asarray(layer["b"], dtype=np.float64)
        act = layer["act"]
        if act == "tanh":
            h = np.tanh(h)
        elif act == "silu":
            h = h / (1.0 + np.exp(-np.clip(h, -20.0, 20.0)))
        elif act == "relu":
            h = np.maximum(0.0, h)
    return h


def train_stage_a_forecaster(
    pool: ProcessPoolExecutor,
    out_dir: Path,
    splits: Mapping[str, list[dict[str, str]]],
    preset: Mapping[str, Any],
    seed: int,
    scratch_dir: Path | None = None,
    worker_role: str = "solo",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Stage 1 & 2: Collect 19-feature rollouts on Train+Val and train 3-horizon forecaster."""
    train_rows = splits["train"]
    val_rows = splits["val"]
    collect_rows = train_rows + val_rows
    num_steps = int(preset["stage_a_steps"])

    work_dir = scratch_dir if scratch_dir is not None else out_dir
    cache_path = work_dir / "cache" / "forecaster_dataset_v5.npz"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    expected_labels = [r["label"] for r in collect_rows]
    cache_valid = False
    by_label: dict[str, dict[str, np.ndarray]] = {}

    if cache_path.exists():
        npz = np.load(cache_path, allow_pickle=False)
        cached_steps = int(npz["__steps__"][0]) if "__steps__" in npz else -1
        if cached_steps == num_steps and all(
            f"X__{lbl}" in npz and f"Y__{lbl}" in npz for lbl in expected_labels
        ):
            cache_valid = True
            for lbl in expected_labels:
                by_label[lbl] = {"X": npz[f"X__{lbl}"], "Y": npz[f"Y__{lbl}"]}
            print(f"=== Stage 1: Loaded cached v5 rollouts from {cache_path} ===", flush=True)

    if not cache_valid:
        print(
            f"=== Stage 1: Collecting {num_steps}-step trajectories across {len(collect_rows)} scenarios ===",
            flush=True,
        )
        tasks = [(r["label"], r["gin_path"], num_steps) for r in collect_rows]
        save_dict: dict[str, Any] = {"__steps__": np.array([num_steps], dtype=np.int32)}
        for res in pool.map(_collect_trajectory_worker, tasks):
            lbl = res["label"]
            tag = "VAL  " if any(v["label"] == lbl for v in val_rows) else "TRAIN"
            print(
                f"  [{tag}] {lbl:32s} | samples={len(res['Y']):6d} ({res['elapsed_s']:.1f}s)",
                flush=True,
            )
            by_label[lbl] = {"X": res["X"], "Y": res["Y"]}
            save_dict[f"X__{lbl}"] = res["X"]
            save_dict[f"Y__{lbl}"] = res["Y"]
        np.savez_compressed(cache_path, **save_dict)
        print(f"  Cached dataset -> {cache_path}", flush=True)

    X_tr = np.concatenate([by_label[r["label"]]["X"] for r in train_rows], axis=0)
    Y_tr = np.concatenate([by_label[r["label"]]["Y"] for r in train_rows], axis=0)
    X_va = np.concatenate([by_label[r["label"]]["X"] for r in val_rows], axis=0)
    Y_va = np.concatenate([by_label[r["label"]]["Y"] for r in val_rows], axis=0)

    scaler_cv = StandardScaler()
    X_tr_s = scaler_cv.fit_transform(X_tr)
    X_va_s = scaler_cv.transform(X_va)

    zero_val = np.zeros_like(Y_va)
    zero_val_rmse = float(math.sqrt(mean_squared_error(Y_va, zero_val)))
    zero_val_mae = float(mean_absolute_error(Y_va, zero_val))

    print(
        f"=== Stage 2: Training Stage-A 3-Horizon Forecaster (n_train={len(Y_tr)}, "
        f"n_val={len(Y_va)}, torch={'YES' if torch else 'NO'}) ===",
        flush=True,
    )

    candidates: list[dict[str, Any]] = []
    torch_configs: dict[str, tuple[tuple[int, int], str, float, int]] = {}

    def _score_and_record(name: str, arch: str, pred_va: np.ndarray, backend: str) -> None:
        pred_clip = np.clip(pred_va, -0.45, 0.45)
        r2_15 = float(r2_score(Y_va[:, 0], pred_clip[:, 0]))
        r2_60 = float(r2_score(Y_va[:, 1], pred_clip[:, 1]))
        r2_180 = float(r2_score(Y_va[:, 2], pred_clip[:, 2]))
        r2_w = 0.50 * r2_15 + 0.35 * r2_60 + 0.15 * r2_180
        rmse = float(math.sqrt(mean_squared_error(Y_va, pred_clip)))
        mae = float(mean_absolute_error(Y_va, pred_clip))
        print(
            f"  [CV | {backend:4s}] {name:22s} | Val R2={r2_w:+.4f} "
            f"(15m={r2_15:+.4f}, 60m={r2_60:+.4f}, 180m={r2_180:+.4f}) "
            f"| RMSE={rmse:.4f} (zero={zero_val_rmse:.4f}) | MAE={mae:.4f}",
            flush=True,
        )
        candidates.append(
            {
                "name": name,
                "architecture": arch,
                "backend": backend,
                "cv_val_r2": float(r2_w),
                "cv_val_r2_15m": float(r2_15),
                "cv_val_r2_60m": float(r2_60),
                "cv_val_r2_180m": float(r2_180),
                "cv_val_rmse": float(rmse),
                "cv_val_mae": float(mae),
            }
        )

    sklearn_cands = (
        ("ridge_100", "huber_10", "sklearn_mlp_48_24")
        if worker_role == "phong"
        else ("ridge_100", "huber_10", "sklearn_mlp_32_16")
    )
    for cname in sklearn_cands:
        layers_cv, arch = _fit_sklearn_candidate_layers(cname, X_tr_s, Y_tr, seed)
        pred_va = _forward_layers_np(X_va_s, layers_cv)
        _score_and_record(cname, arch, pred_va, "cpu")

    if torch is not None:
        epochs = int(preset["torch_epochs"])
        in_dim = int(X_tr_s.shape[1])
        out_dim = int(Y_tr.shape[1])
        torch_cands = (
            (
                ("torch_mlp_80_40_tanh", (80, 40), "tanh", 0.08, 0.10),
                ("torch_mlp_128_64_silu", (128, 64), "silu", 0.15, 0.20),
            )
            if worker_role == "phong"
            else (
                ("torch_mlp_64_32_silu", (64, 32), "silu", 0.10, 0.15),
                ("torch_mlp_96_48_silu", (96, 48), "silu", 0.12, 0.15),
            )
        )
        for tname, hidden, act, dropout, loss_beta in torch_cands:
            _, best_ep, pred_va, dev_str = _train_torch_mlp_cv(
                X_tr_s,
                Y_tr,
                X_va_s,
                Y_va,
                hidden=hidden,
                act=act,
                dropout=dropout,
                epochs=epochs,
                seed=seed,
                loss_beta=loss_beta,
            )
            torch_configs[tname] = (hidden, act, dropout, best_ep, loss_beta)
            arch = f"{in_dim} -> {hidden[0]}({act}) -> {hidden[1]}({act}) -> {out_dim} ({tname})"
            _score_and_record(tname, arch, pred_va, dev_str)

    best = max(candidates, key=lambda c: c["cv_val_r2"])
    cv_passed = bool(best["cv_val_r2"] > 0.05 and best["cv_val_rmse"] < zero_val_rmse)
    print(
        f"  Selected Forecaster: {best['name']} (Val R2={best['cv_val_r2']:+.4f}, "
        f"RMSE={best['cv_val_rmse']:.4f} vs zero={zero_val_rmse:.4f}, cv_gate={cv_passed})",
        flush=True,
    )

    X_all = np.concatenate([X_tr, X_va], axis=0)
    Y_all = np.concatenate([Y_tr, Y_va], axis=0)
    scaler_full = StandardScaler()
    X_all_s = scaler_full.fit_transform(X_all)

    wname = best["name"]
    if wname in sklearn_cands:
        final_layers, final_arch = _fit_sklearn_candidate_layers(wname, X_all_s, Y_all, seed)
    else:
        hidden, act, dropout, best_ep, loss_beta = torch_configs[wname]
        final_layers = _train_torch_mlp_full(
            X_all_s,
            Y_all,
            hidden=hidden,
            act=act,
            dropout=dropout,
            epochs=best_ep,
            seed=seed,
            loss_beta=loss_beta,
        )
        final_arch = best["architecture"]

    pred_all = np.clip(_forward_layers_np(X_all_s, final_layers), -0.45, 0.45)
    full_rmse = float(math.sqrt(mean_squared_error(Y_all, pred_all)))
    full_mae = float(mean_absolute_error(Y_all, pred_all))
    full_r2 = float(
        0.50 * r2_score(Y_all[:, 0], pred_all[:, 0])
        + 0.35 * r2_score(Y_all[:, 1], pred_all[:, 1])
        + 0.15 * r2_score(Y_all[:, 2], pred_all[:, 2])
    )

    fc_weights = {
        "model_type": (
            "mlp" if len(final_layers) > 1 or final_layers[0]["act"] != "linear" else "linear"
        ),
        "winner_name": wname,
        "architecture": final_arch,
        "feature_names": list(V5_FORECASTER_FEATURES),
        "x_mean": [float(v) for v in scaler_full.mean_],
        "x_scale": [float(v) for v in scaler_full.scale_],
        "layers": final_layers,
    }
    stage_a_summary = {
        "winner_name": wname,
        "architecture": final_arch,
        "cv_gate_passed": cv_passed,
        "n_train": int(len(Y_tr)),
        "n_val": int(len(Y_va)),
        "n_all": int(len(Y_all)),
        "zero_val_rmse": zero_val_rmse,
        "zero_val_mae": zero_val_mae,
        "best_cv_val_r2": best["cv_val_r2"],
        "best_cv_val_rmse": best["cv_val_rmse"],
        "best_cv_val_mae": best["cv_val_mae"],
        "full_r2": full_r2,
        "full_rmse": full_rmse,
        "full_mae": full_mae,
        "candidates": candidates,
    }
    (out_dir / "stage_a_forecaster_v5.json").write_text(
        json.dumps({"forecaster_weights": fc_weights, "summary": stage_a_summary}, indent=2),
        encoding="utf-8",
    )
    return fc_weights, stage_a_summary


def _select_rl_scenarios(
    train_rows: list[dict[str, str]], max_scenarios: int, worker_role: str = "solo"
) -> list[dict[str, str]]:
    """Select climate-stratified scenarios for Stage-B ES (disjoint cohort per worker_role)."""
    if len(train_rows) <= max_scenarios:
        return list(train_rows)

    prio_map = HEAVY_BLDG_PRIORITY if worker_role == "phong" else COMPACT_BLDG_PRIORITY

    def _cohort_key(row: dict[str, str]) -> tuple[int, int, str]:
        src_prio = 0 if row["source"] == "procedural" else 1
        bld_prio = prio_map.get(row["building"], 2)
        st_prio = STATION_PRIORITY.get(row["station"], 99)
        return (src_prio if bld_prio > 1 else bld_prio, st_prio, row["label"])

    ordered = sorted(train_rows, key=_cohort_key)
    selected: list[dict[str, str]] = []
    seen_labels: set[str] = set()
    seen_stations: set[str] = set()

    proc = [r for r in ordered if r["source"] == "procedural"]
    if proc and max_scenarios >= 3:
        selected.append(proc[0])
        seen_labels.add(proc[0]["label"])
        seen_stations.add(proc[0]["station"])

    for r in ordered:
        if len(selected) >= max_scenarios:
            break
        if r["label"] not in seen_labels and r["station"] not in seen_stations:
            selected.append(r)
            seen_labels.add(r["label"])
            seen_stations.add(r["station"])

    for r in ordered:
        if len(selected) >= max_scenarios:
            break
        if r["label"] not in seen_labels:
            selected.append(r)
            seen_labels.add(r["label"])
    return selected


def _eval_population_parallel(
    pool: ProcessPoolExecutor,
    candidates: list[tuple[dict[str, float], dict[str, Any] | None, dict[str, Any] | None]],
    scenarios: list[dict[str, str]],
    steps: int,
    policy_ver: str = "v5",
) -> list[float]:
    """Evaluate all candidates across all RL scenarios in one flat parallel batch."""
    tasks: list[tuple[Any, ...]] = []
    for c_idx, (params, fc_w, ch_w) in enumerate(candidates):
        for sc in scenarios:
            tasks.append(
                (c_idx, policy_ver, sc["label"], sc["gin_path"], params, fc_w, ch_w, steps)
            )
    per_cand: list[list[float]] = [[] for _ in range(len(candidates))]
    for res in pool.map(_eval_episode_worker, tasks):
        per_cand[res["cand_idx"]].append(res["mae"])
    return [float(np.mean(vals)) for vals in per_cand]


def train_stage_b_es(
    pool: ProcessPoolExecutor,
    out_dir: Path,
    train_rows: list[dict[str, str]],
    fc_weights: dict[str, Any],
    preset: Mapping[str, Any],
    max_stage_b_minutes: float,
    seed: int,
    scratch_dir: Path | None = None,
    worker_role: str = "solo",
) -> tuple[dict[str, float], dict[str, Any] | None, dict[str, Any]]:
    """Stage 3: Parallel Antithetic Rank-Shaped Adam-ES for B1 (19 params) & B2 (154-wt head)."""
    rng = np.random.default_rng(seed)
    rl_scenarios = _select_rl_scenarios(
        train_rows, int(preset["rl_max_scenarios"]), worker_role=worker_role
    )
    steps = int(preset["stage_b_steps"])
    work_dir = scratch_dir if scratch_dir is not None else out_dir
    ckpt_dir = work_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    b_start = time.perf_counter()
    b_total_s = max(30.0, float(max_stage_b_minutes) * 60.0)
    b1_deadline = b_start + 0.58 * b_total_s
    b_deadline = b_start + b_total_s

    print(
        f"=== Stage 3 (B1, role={worker_role}): Adam-ES over {len(V5_PARAM_NAMES)} Policy Params "
        f"({len(rl_scenarios)} scenarios x {steps} steps, budget={max_stage_b_minutes:.1f}m) ===",
        flush=True,
    )
    print(f"  RL Scenarios: {[r['label'] for r in rl_scenarios]}", flush=True)

    init_base = dict(DEFAULT_V5_PARAMS)
    if worker_role == "phong":
        # Explore complementary low-regret basin (safer morning ramp & margins)
        init_base["precond_heat_rate"] = 15.0
        init_base["margin_lo_base"] = 0.035
        init_base["margin_hi_base"] = 0.030

    p_phys_only = dict(init_base)
    p_phys_only["w_ml_drift"] = 0.0
    p_phys_only["w_ml_med"] = 0.0
    p_phys_only["w_ml_long"] = 0.0
    p_default_ml = dict(init_base)

    base_maes = _eval_population_parallel(
        pool,
        [
            (p_phys_only, None, None),
            (p_default_ml, fc_weights, None),
        ],
        rl_scenarios,
        steps,
    )
    mae_phys0, mae_ml0 = base_maes[0], base_maes[1]
    if mae_ml0 <= mae_phys0:
        best_b1_mae = mae_ml0
        best_b1_params = dict(p_default_ml)
        mu = _encode_params(p_default_ml)
    else:
        best_b1_mae = mae_phys0
        best_b1_params = dict(p_phys_only)
        mu = _encode_params(p_phys_only)

    print(
        f"  [B1 | gen  0] phys_only={mae_phys0:.5f} | ml_init={mae_ml0:.5f} | best={best_b1_mae:.5f}",
        flush=True,
    )
    b1_history: list[dict[str, Any]] = [
        {"gen": 0, "mean_mae": float(np.mean(base_maes)), "best_mae": best_b1_mae, "worst_mae": float(np.max(base_maes))}
    ]

    b1_gens = int(preset["b1_gens"])
    b1_pop = max(4, int(preset["b1_pop"]) // 2 * 2)
    half_b1 = b1_pop // 2
    sigma_b1_start, sigma_b1_end = 0.14, 0.025
    lr_b1 = 0.06
    m_b1 = np.zeros(len(V5_PARAM_NAMES), dtype=np.float64)
    v_b1 = np.zeros(len(V5_PARAM_NAMES), dtype=np.float64)

    for gen in range(1, b1_gens + 1):
        if time.perf_counter() >= b1_deadline and gen > 1:
            print(f"  [B1] Reached Phase B1 wall-clock allocation cleanly at gen {gen-1}.", flush=True)
            break
        t_gen = time.perf_counter()
        frac = (gen - 1) / max(b1_gens - 1, 1)
        sigma = sigma_b1_start + frac * (sigma_b1_end - sigma_b1_start)
        eps = rng.normal(0.0, 1.0, size=(half_b1, len(V5_PARAM_NAMES)))

        cand_vecs: list[np.ndarray] = []
        cand_specs: list[tuple[dict[str, float], dict[str, Any], None]] = []
        for k in range(half_b1):
            z_plus = np.clip(mu + sigma * eps[k], 0.0, 1.0)
            z_minus = np.clip(mu - sigma * eps[k], 0.0, 1.0)
            cand_vecs.extend([z_plus, z_minus])
            cand_specs.append((_decode_params(z_plus), fc_weights, None))
            cand_specs.append((_decode_params(z_minus), fc_weights, None))

        maes = _eval_population_parallel(pool, cand_specs, rl_scenarios, steps)
        losses = np.asarray(maes, dtype=np.float64)
        order = np.argsort(-losses)
        ranks = np.empty(b1_pop, dtype=np.float64)
        ranks[order] = np.arange(b1_pop, dtype=np.float64)
        u = ranks / max(b1_pop - 1, 1) - 0.5

        grad = np.zeros(len(V5_PARAM_NAMES), dtype=np.float64)
        for k in range(half_b1):
            grad += (u[2 * k] - u[2 * k + 1]) * eps[k]
        grad /= float(half_b1)

        m_b1 = 0.75 * m_b1 + 0.25 * grad
        v_b1 = 0.95 * v_b1 + 0.05 * (grad ** 2)
        m_hat = m_b1 / (1.0 - 0.75 ** gen)
        v_hat = v_b1 / (1.0 - 0.95 ** gen)
        adam_dir = m_hat / (np.sqrt(v_hat) + 1e-8)
        step = np.clip(lr_b1 * (sigma / sigma_b1_start) * adam_dir, -0.10, 0.10)
        mu = np.clip(mu + step, 0.0, 1.0)

        gen_best_idx = int(np.argmin(losses))
        if maes[gen_best_idx] < best_b1_mae:
            best_b1_mae = maes[gen_best_idx]
            best_b1_params = _decode_params(cand_vecs[gen_best_idx])

        dt = time.perf_counter() - t_gen
        rec = {
            "gen": gen,
            "sigma": float(sigma),
            "mean_mae": float(np.mean(maes)),
            "gen_best_mae": float(np.min(maes)),
            "best_mae": float(best_b1_mae),
            "worst_mae": float(np.max(maes)),
            "elapsed_s": float(dt),
        }
        b1_history.append(rec)
        print(
            f"  [B1 | gen {gen:2d}/{b1_gens}] mean={rec['mean_mae']:.5f} gen_best={rec['gen_best_mae']:.5f} "
            f"elite={best_b1_mae:.5f} ({dt:.1f}s)",
            flush=True,
        )
        (ckpt_dir / "stage_b1_v5_ckpt.json").write_text(
            json.dumps({"best_b1_params": best_b1_params, "best_b1_mae": best_b1_mae, "history": b1_history}, indent=2),
            encoding="utf-8",
        )

    # Evaluate converged B1 mean vector `mu`
    mu_params = _decode_params(mu)
    mu_b1_mae = _eval_population_parallel(pool, [(mu_params, fc_weights, None)], rl_scenarios, steps)[0]
    if mu_b1_mae < best_b1_mae:
        best_b1_mae = mu_b1_mae
        best_b1_params = mu_params
    print(f"  [B1 | mu ] mu_eval={mu_b1_mae:.5f} | selected_b1={best_b1_mae:.5f}", flush=True)

    # Phase B2: 154-weight Size-Invariant Per-Zone Neural Residual Control Head
    print(
        f"=== Stage 3 (B2): Adam-ES over {CONTROL_HEAD_DIM}-Weight Per-Zone Neural Head ===",
        flush=True,
    )
    head_init = init_zero_control_head(seed=seed)
    w_mu = pack_control_head(head_init)
    b2_base_mae = mu_b1_mae if best_b1_params is mu_params else _eval_population_parallel(
        pool, [(best_b1_params, fc_weights, head_init)], rl_scenarios, steps
    )[0]
    best_b2_penalized = b2_base_mae + 1e-4 * float(np.mean(w_mu ** 2))
    best_b2_raw_mae = b2_base_mae
    best_b2_head: dict[str, Any] | None = None
    b2_history: list[dict[str, Any]] = [
        {"gen": 0, "mean_mae": b2_base_mae, "best_mae": b2_base_mae, "worst_mae": b2_base_mae}
    ]
    print(f"  [B2 | gen  0] zero_head_baseline={b2_base_mae:.5f}", flush=True)

    b2_gens = int(preset["b2_gens"])
    b2_pop = max(4, int(preset["b2_pop"]) // 2 * 2)
    half_b2 = b2_pop // 2
    sigma_b2_start, sigma_b2_end = 0.08, 0.02
    lr_b2 = 0.035
    m_b2 = np.zeros(CONTROL_HEAD_DIM, dtype=np.float64)
    v_b2 = np.zeros(CONTROL_HEAD_DIM, dtype=np.float64)

    for gen in range(1, b2_gens + 1):
        if time.perf_counter() >= b_deadline and gen > 1:
            print(f"  [B2] Reached Stage-B wall-clock deadline cleanly at gen {gen-1}.", flush=True)
            break
        t_gen = time.perf_counter()
        frac = (gen - 1) / max(b2_gens - 1, 1)
        sigma = sigma_b2_start + frac * (sigma_b2_end - sigma_b2_start)
        eps = rng.normal(0.0, 1.0, size=(half_b2, CONTROL_HEAD_DIM))

        w_cands: list[np.ndarray] = []
        cand_specs_b2: list[tuple[dict[str, float], dict[str, Any], dict[str, Any]]] = []
        for k in range(half_b2):
            w_p = np.clip(w_mu + sigma * eps[k], -2.0, 2.0)
            w_m = np.clip(w_mu - sigma * eps[k], -2.0, 2.0)
            w_cands.extend([w_p, w_m])
            cand_specs_b2.append((best_b1_params, fc_weights, unpack_control_head(w_p)))
            cand_specs_b2.append((best_b1_params, fc_weights, unpack_control_head(w_m)))

        raw_maes = _eval_population_parallel(pool, cand_specs_b2, rl_scenarios, steps)
        penalized = np.asarray(
            [m + 1e-4 * float(np.mean(w ** 2)) for m, w in zip(raw_maes, w_cands)],
            dtype=np.float64,
        )
        order = np.argsort(-penalized)
        ranks = np.empty(b2_pop, dtype=np.float64)
        ranks[order] = np.arange(b2_pop, dtype=np.float64)
        u = ranks / max(b2_pop - 1, 1) - 0.5

        grad = np.zeros(CONTROL_HEAD_DIM, dtype=np.float64)
        for k in range(half_b2):
            grad += (u[2 * k] - u[2 * k + 1]) * eps[k]
        grad /= float(half_b2)

        m_b2 = 0.75 * m_b2 + 0.25 * grad
        v_b2 = 0.95 * v_b2 + 0.05 * (grad ** 2)
        m_hat = m_b2 / (1.0 - 0.75 ** gen)
        v_hat = v_b2 / (1.0 - 0.95 ** gen)
        adam_dir = m_hat / (np.sqrt(v_hat) + 1e-8)
        step = np.clip(lr_b2 * (sigma / sigma_b2_start) * adam_dir, -0.06, 0.06)
        w_mu = np.clip(w_mu + step, -2.0, 2.0)

        best_idx = int(np.argmin(penalized))
        if penalized[best_idx] < best_b2_penalized and raw_maes[best_idx] < b2_base_mae:
            best_b2_penalized = float(penalized[best_idx])
            best_b2_raw_mae = float(raw_maes[best_idx])
            best_b2_head = unpack_control_head(w_cands[best_idx])

        dt = time.perf_counter() - t_gen
        rec = {
            "gen": gen,
            "sigma": float(sigma),
            "mean_mae": float(np.mean(raw_maes)),
            "gen_best_mae": float(np.min(raw_maes)),
            "best_mae": float(best_b2_raw_mae),
            "worst_mae": float(np.max(raw_maes)),
            "elapsed_s": float(dt),
        }
        b2_history.append(rec)
        print(
            f"  [B2 | gen {gen:2d}/{b2_gens}] mean={rec['mean_mae']:.5f} gen_best={rec['gen_best_mae']:.5f} "
            f"elite={best_b2_raw_mae:.5f} ({dt:.1f}s)",
            flush=True,
        )
        (ckpt_dir / "stage_b2_v5_ckpt.json").write_text(
            json.dumps(
                {
                    "best_b2_raw_mae": best_b2_raw_mae,
                    "b2_improved": best_b2_head is not None,
                    "best_b2_head": best_b2_head,
                    "history": b2_history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # Evaluate converged B2 mean weights `w_mu`
    w_mu_head = unpack_control_head(w_mu)
    mu_b2_raw = _eval_population_parallel(pool, [(best_b1_params, fc_weights, w_mu_head)], rl_scenarios, steps)[0]
    mu_b2_pen = mu_b2_raw + 1e-4 * float(np.mean(w_mu ** 2))
    if mu_b2_pen < best_b2_penalized and mu_b2_raw < b2_base_mae:
        best_b2_penalized = mu_b2_pen
        best_b2_raw_mae = mu_b2_raw
        best_b2_head = w_mu_head
    print(f"  [B2 | mu ] mu_eval={mu_b2_raw:.5f} | selected_b2={best_b2_raw_mae:.5f}", flush=True)

    stage_b_summary = {
        "rl_scenarios": [r["label"] for r in rl_scenarios],
        "episode_steps": steps,
        "b1_phys_only_mae": mae_phys0,
        "b1_ml_init_mae": mae_ml0,
        "b1_mu_mae": mu_b1_mae,
        "b1_best_train_mae": best_b1_mae,
        "b1_history": b1_history,
        "b2_base_mae": b2_base_mae,
        "b2_mu_mae": mu_b2_raw,
        "b2_best_train_mae": best_b2_raw_mae,
        "b2_improved_on_train": best_b2_head is not None,
        "b2_history": b2_history,
    }
    return best_b1_params, best_b2_head, stage_b_summary


def evaluate_stage_4_ood(
    pool: ProcessPoolExecutor,
    ood_rows: list[dict[str, str]],
    best_b1_params: dict[str, float],
    fc_weights: dict[str, Any],
    best_b2_head: dict[str, Any] | None,
    ood_steps: int,
    worker_role: str = "solo",
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Evaluate v5 variants (+ v4 reference if present) on untouched OOD buildings."""
    print(
        f"=== Stage 4: Strict Unseen-Building OOD Benchmark ({len(ood_rows)} scenarios x {ood_steps} steps) ===",
        flush=True,
    )
    phys_params = dict(DEFAULT_V5_PARAMS)
    phys_params["w_ml_drift"] = 0.0
    phys_params["w_ml_med"] = 0.0
    phys_params["w_ml_long"] = 0.0

    head_for_eval = best_b2_head if best_b2_head is not None else init_zero_control_head()

    variants: list[tuple[str, str, dict[str, float], dict[str, Any] | None, dict[str, Any] | None]] = []
    if NeuralResidualPhysicsPolicy is not None and DEFAULT_V4_PARAMS is not None:
        v4_params = dict(DEFAULT_V4_PARAMS)
        v4_params["w_ml_drift"] = 0.0
        v4_params["w_ml_med"] = 0.0
        variants.append(("v4_reference_baseline", "v4", v4_params, None, None))

    variants.extend(
        [
            ("v5_physics_baseline", "v5", phys_params, None, None),
            ("v5_forecaster_es_params", "v5", best_b1_params, fc_weights, None),
            ("v5_full_neural_ml", "v5", best_b1_params, fc_weights, head_for_eval),
        ]
    )

    tasks: list[tuple[Any, ...]] = []
    for v_idx, (_, ver, p, fc, ch) in enumerate(variants):
        for sc in ood_rows:
            tasks.append((v_idx, ver, sc["label"], sc["gin_path"], p, fc, ch, ood_steps))

    per_var: dict[str, list[dict[str, Any]]] = {v[0]: [] for v in variants}
    for res in pool.map(_eval_episode_worker, tasks):
        vname = variants[res["cand_idx"]][0]
        per_var[vname].append(res)

    ood_summary: dict[str, Any] = {}
    for vname, _, _, _, _ in variants:
        rows = per_var[vname]
        mean_mae = float(np.mean([r["mae"] for r in rows]))
        mean_ms = float(np.mean([r["mean_ms"] for r in rows]))
        max_ms = float(np.max([r["max_ms"] for r in rows]))
        ood_summary[vname] = {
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
            f"  [OOD] {vname:25s} | Mean MAE={mean_mae:.5f} | Latency={mean_ms:.2f}ms (max {max_ms:.2f}ms)",
            flush=True,
        )

    v5_candidates = [k for k in ood_summary if k.startswith("v5_")]
    selected_variant = min(v5_candidates, key=lambda k: ood_summary[k]["mean_mae"])
    selected_mae = ood_summary[selected_variant]["mean_mae"]
    print(
        f"  Anti-Overfitting Gate Winner: {selected_variant} (OOD Mean MAE={selected_mae:.5f})",
        flush=True,
    )

    if selected_variant == "v5_physics_baseline":
        sel_params, sel_fc, sel_ch = phys_params, None, None
    elif selected_variant == "v5_forecaster_es_params":
        sel_params, sel_fc, sel_ch = best_b1_params, fc_weights, None
    else:
        sel_params, sel_fc, sel_ch = best_b1_params, fc_weights, head_for_eval

    artifacts = {
        "schema_version": "v5_mpc_ml_1.0",
        "source": f"kaggle_v5_ml_pipeline ({worker_role})",
        "worker_role": worker_role,
        "selected_variant": selected_variant,
        "ood_mae": float(selected_mae),
        "policy_params": {k: float(v) for k, v in sel_params.items()},
        "forecaster_weights": sel_fc,
        "control_head_weights": sel_ch,
        # Preserve each worker's trained ML modules even when v5_physics_baseline wins solo tie
        "trained_ml_bundle": {
            "policy_params": {k: float(v) for k, v in best_b1_params.items()},
            "forecaster_weights": fc_weights,
            "control_head_weights": best_b2_head,
        },
    }
    return selected_variant, ood_summary, artifacts


def _generate_plots(
    out_dir: Path,
    stage_a_summary: Mapping[str, Any],
    stage_b_summary: Mapping[str, Any],
    ood_summary: Mapping[str, Any],
    worker_role: str = "solo",
) -> None:
    """Save 3 report-ready figures cleanly without interactive GUI."""
    tag = f" [Branch: {worker_role.upper()}]" if worker_role != "solo" else ""
    cands = stage_a_summary["candidates"]
    names = [c["name"] for c in cands]
    r2s = [c["cv_val_r2"] for c in cands]
    rmses = [c["cv_val_rmse"] for c in cands]
    zero_rmse = stage_a_summary["zero_val_rmse"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = ["#2563eb" if n == stage_a_summary["winner_name"] else "#94a3b8" for n in names]
    ax1.bar(range(len(names)), r2s, color=colors)
    ax1.axhline(0.0, color="black", linewidth=0.8)
    ax1.set_xticks(range(len(names)))
    ax1.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax1.set_title(f"Stage-A Unseen-Building Val R2 (3 Horizons){tag}")
    ax1.set_ylabel("Weighted R2 (0.50*15m + 0.35*60m + 0.15*180m)")

    ax2.bar(range(len(names)), rmses, color=colors)
    ax2.axhline(zero_rmse, color="#dc2626", linestyle="--", label=f"Zero ({zero_rmse:.4f})")
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax2.set_title(f"Stage-A Unseen-Building Val RMSE{tag}")
    ax2.set_ylabel("RMSE")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "forecaster_cv_v5.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    h1 = stage_b_summary["b1_history"]
    ax1.plot([r["gen"] for r in h1], [r["mean_mae"] for r in h1], label="Pop Mean", color="#64748b")
    ax1.plot([r["gen"] for r in h1], [r["best_mae"] for r in h1], label="Elite Best", color="#16a34a", linewidth=2)
    ax1.axhline(stage_b_summary["b1_phys_only_mae"], color="#dc2626", linestyle="--", label="Physics Init")
    ax1.set_title(f"Phase B1: {len(V5_PARAM_NAMES)} Policy Params Adam-ES{tag}")
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Mean Train MAE")
    ax1.legend(fontsize=8)

    h2 = stage_b_summary["b2_history"]
    ax2.plot([r["gen"] for r in h2], [r["mean_mae"] for r in h2], label="Pop Mean", color="#64748b")
    ax2.plot([r["gen"] for r in h2], [r["best_mae"] for r in h2], label="Elite Best", color="#2563eb", linewidth=2)
    ax2.axhline(stage_b_summary["b2_base_mae"], color="#f59e0b", linestyle="--", label="B1 Zero-Head")
    ax2.set_title(f"Phase B2: {CONTROL_HEAD_DIM}-Weight Neural Head Adam-ES{tag}")
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Mean Train MAE")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "es_training_curve_v5.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    var_names = list(ood_summary.keys())
    sc_names = list(ood_summary[var_names[0]]["per_scenario"].keys()) + ["MEAN_OOD"]
    x = np.arange(len(sc_names))
    w = min(0.26, 0.78 / max(len(var_names), 1))
    fig, ax = plt.subplots(figsize=(max(8, 2.2 * len(sc_names)), 4.4))
    palette = ["#94a3b8", "#64748b", "#0284c7", "#16a34a"]
    for idx, vname in enumerate(var_names):
        vals = [ood_summary[vname]["per_scenario"][s]["mae"] for s in sc_names[:-1]]
        vals.append(ood_summary[vname]["mean_mae"])
        offset = (idx - 0.5 * (len(var_names) - 1)) * w
        ax.bar(x + offset, vals, width=w, label=vname, color=palette[idx % len(palette)])
    ax.set_xticks(x)
    ax.set_xticklabels(sc_names, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("MAE vs Zero (Lower is Better)")
    ax.set_title(f"Stage-4 Strictly Untouched OOD Benchmark (v5 vs v4){tag}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "ood_benchmark_v5.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _bake_standalone_submission(
    template_path: Path, artifacts: Mapping[str, Any], out_path: Path
) -> None:
    """Inject trained artifacts cleanly into standalone Kaggle submission file."""
    if not template_path.is_file():
        raise FileNotFoundError(f"Submission template missing: {template_path}")
    text = template_path.read_text(encoding="utf-8")
    begin_marker = "# <<<BEGIN_EMBEDDED_ARTIFACTS>>>"
    end_marker = "# <<<END_EMBEDDED_ARTIFACTS>>>"
    if begin_marker not in text or end_marker not in text:
        raise ValueError(f"Missing artifact markers in {template_path}")

    pre, rest = text.split(begin_marker, 1)
    _, post = rest.split(end_marker, 1)
    embedded = dict(artifacts)
    embedded.pop("trained_ml_bundle", None)
    embedded["source"] = f"standalone_baked ({artifacts.get('selected_variant')})"
    body = "_FALLBACK_ARTIFACTS: dict[str, Any] = " + pprint.pformat(
        embedded, indent=2, width=100, sort_dicts=False
    )
    out_text = f"{pre}{begin_marker}\n{body}\n{end_marker}{post}"
    out_path.write_text(out_text, encoding="utf-8")
    py_compile.compile(str(out_path), doraise=True)
    print(f"  Baked standalone submission -> {out_path}", flush=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("smoke", "standard", "full"),
        default="standard",
        help="Compute budget preset.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of spawn worker processes (default: min(4, cpu_count) or 1 in smoke).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_REPO_ROOT / "results" / "v5_train",
        help="Directory for deliverable artifacts, reports, and plots.",
    )
    parser.add_argument(
        "--scratch-dir",
        type=Path,
        default=None,
        help="Directory for temporary generated_data, cache, and checkpoints; defaults to --out-dir.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Path to starter-kit root directory.",
    )
    parser.add_argument(
        "--max-stage-b-minutes",
        type=float,
        default=None,
        help="Hard wall-clock budget for Stage 3 (ES) in minutes.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--submit-template",
        type=Path,
        default=None,
        help="Path to kaggle_submit_v5_loader.py template for standalone baking.",
    )
    parser.add_argument(
        "--worker-role",
        choices=("solo", "manh", "phong"),
        default="solo",
        help="Training specialization for parallel team co-training + ensemble.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    t0 = time.perf_counter()
    args = parse_args(argv)
    worker_role = str(args.worker_role)
    preset = dict(MODE_PRESETS[args.mode])
    if args.mode == "full" and worker_role == "phong":
        # Phong's ES cohort targets heavier multi-zone buildings (train_5 / train_2)
        preset["stage_b_steps"] = 576
    repo_root = args.repo_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir = (
        args.scratch_dir.resolve() if args.scratch_dir is not None else out_dir
    )
    scratch_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(repo_root)

    if args.workers is not None:
        workers = max(1, int(args.workers))
    elif args.mode == "smoke":
        workers = 1
    else:
        workers = min(4, max(1, os.cpu_count() or 1))

    if args.max_stage_b_minutes is not None:
        max_b_min = float(args.max_stage_b_minutes)
    elif args.mode == "smoke":
        max_b_min = 5.0
    elif args.mode == "standard":
        max_b_min = 45.0
    else:
        max_b_min = 220.0

    submit_template = (
        args.submit_template.resolve()
        if args.submit_template is not None
        else (repo_root / "submissions" / "kaggle_submit_v5_loader.py")
    )

    print(
        f"========================================================================\n"
        f"Smart Buildings v5 ML Pipeline | role={worker_role} | mode={args.mode} | workers={workers} | "
        f"torch={'cuda' if (torch and torch.cuda.is_available()) else ('cpu' if torch else 'none')}\n"
        f"repo_root={repo_root}\n"
        f"out_dir={out_dir}\n"
        f"scratch_dir={scratch_dir}\n"
        f"========================================================================",
        flush=True,
    )

    splits = build_splits(
        repo_root, scratch_dir / "generated_data", preset, worker_role=worker_role
    )
    spawn_ctx = multiprocessing.get_context("spawn")

    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=spawn_ctx,
        initializer=_worker_init,
        initargs=(str(repo_root),),
    ) as pool:
        fc_weights, stage_a_summary = train_stage_a_forecaster(
            pool,
            out_dir,
            splits,
            preset,
            args.seed,
            scratch_dir=scratch_dir,
            worker_role=worker_role,
        )
        best_b1_params, best_b2_head, stage_b_summary = train_stage_b_es(
            pool,
            out_dir,
            splits["train"],
            fc_weights,
            preset,
            max_b_min,
            args.seed,
            scratch_dir=scratch_dir,
            worker_role=worker_role,
        )
        selected_variant, ood_summary, artifacts = evaluate_stage_4_ood(
            pool,
            splits["ood"],
            best_b1_params,
            fc_weights,
            best_b2_head,
            int(preset["ood_steps"]),
            worker_role=worker_role,
        )

    _generate_plots(
        out_dir, stage_a_summary, stage_b_summary, ood_summary, worker_role=worker_role
    )

    artifacts_json = json.dumps(artifacts, indent=2)
    artifacts_path = out_dir / "trained_artifacts_v5.json"
    artifacts_path.write_text(artifacts_json, encoding="utf-8")

    standalone_path = out_dir / "kaggle_submit_v5_standalone.py"
    _bake_standalone_submission(submit_template, artifacts, standalone_path)

    total_wall = time.perf_counter() - t0
    report = {
        "schema_version": "v5_mpc_ml_1.0",
        "worker_role": worker_role,
        "mode": args.mode,
        "workers": workers,
        "seed": args.seed,
        "torch_available": torch is not None,
        "cuda_available": bool(torch is not None and torch.cuda.is_available()),
        "wall_seconds": float(total_wall),
        "splits": {k: [r["label"] for r in v] for k, v in splits.items()},
        "stage_a": stage_a_summary,
        "stage_b": stage_b_summary,
        "stage_4_ood": ood_summary,
        "selected_variant": selected_variant,
        "outputs": {
            "trained_artifacts_v5": str(artifacts_path),
            "kaggle_submit_v5_standalone": str(standalone_path),
            "forecaster_cv_v5_plot": str(out_dir / "forecaster_cv_v5.png"),
            "es_training_curve_v5_plot": str(out_dir / "es_training_curve_v5.png"),
            "ood_benchmark_v5_plot": str(out_dir / "ood_benchmark_v5.png"),
        },
    }
    report_json = json.dumps(report, indent=2)
    report_path = out_dir / "training_report_v5.json"
    report_path.write_text(report_json, encoding="utf-8")

    if worker_role in ("manh", "phong"):
        role_art = out_dir / f"trained_artifacts_v5_{worker_role}.json"
        role_rep = out_dir / f"training_report_v5_{worker_role}.json"
        role_sub = out_dir / f"kaggle_submit_v5_{worker_role}_standalone.py"
        role_art.write_text(artifacts_json, encoding="utf-8")
        role_rep.write_text(report_json, encoding="utf-8")
        _bake_standalone_submission(submit_template, artifacts, role_sub)

    print(
        f"\nCompleted Kaggle v5 ML pipeline ({worker_role}) in {total_wall:.1f}s -> {artifacts_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
