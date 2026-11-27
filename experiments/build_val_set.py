"""Select 3 moderate unseen validation buildings, pair with unused weather strips, and write val_data/val_set.json."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
from smart_buildings.smart_control.utils.scenario_generator import (
    generate_scenario_from_config,
    load_scenario_from_parts,
)

POOL_DIR = PROJECT_ROOT / "val_data" / "buildings_pool"
VAL_BUILDINGS_DIR = PROJECT_ROOT / "val_data" / "buildings"
VAL_SCENARIOS_DIR = PROJECT_ROOT / "val_data" / "scenarios"
WEATHER_DIR = PROJECT_ROOT / "smart_buildings" / "weather"
TRAINING_SET_YAML = PROJECT_ROOT / "smart_buildings" / "training_set.yaml"

WEATHER_STRIPS_PER_SLOT = [
    ["fairbanks_3", "phoenix_2", "minneapolis_1"],
    ["singapore_2", "denver_1", "minneapolis_2"],
    ["fairbanks_6", "phoenix_7", "atlanta_4"],
]


def main() -> None:
    # Verify no weather overlap with shipped training_set.yaml.
    train_manifest = yaml.safe_load(TRAINING_SET_YAML.read_text()) or {}
    used_weathers = {s["weather"] for s in train_manifest.get("scenarios", [])}
    chosen_weathers = [w for group in WEATHER_STRIPS_PER_SLOT for w in group]
    overlap = used_weathers & set(chosen_weathers)
    assert not overlap, f"Weather strip overlap with training set: {overlap}"

    # Pick the 3 smallest valid buildings by width * height * num_floors.
    candidates = []
    for p in sorted(POOL_DIR.glob("*.yaml")):
        cfg = yaml.safe_load(p.read_text())
        fp = cfg["floor_plan"]
        vol_proxy = float(fp["width"]) * float(fp["height"]) * int(fp["num_floors"])
        candidates.append((vol_proxy, p, cfg))
    candidates.sort(key=lambda x: x[0])
    selected = candidates[:3]
    assert len(selected) == 3, f"Expected >=3 valid buildings, got {len(selected)}"

    VAL_BUILDINGS_DIR.mkdir(parents=True, exist_ok=True)
    VAL_SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)

    manifest_buildings = []
    manifest_scenarios = []

    for (_, src_path, cfg), weathers in zip(selected, WEATHER_STRIPS_PER_SLOT):
        dst_path = VAL_BUILDINGS_DIR / src_path.name
        shutil.copy2(src_path, dst_path)
        b_name = src_path.stem
        manifest_buildings.append(
            {
                "name": b_name,
                "seed": cfg.get("seed"),
                "floor_plan": cfg.get("floor_plan"),
                "ahu_min": cfg.get("ahu", {}).get("num_ahus"),
                "materials": cfg.get("materials"),
                "yaml_path": dst_path.resolve().relative_to(PROJECT_ROOT).as_posix(),
            }
        )

        for w in weathers:
            weather_path = WEATHER_DIR / f"{w}.yaml"
            assert weather_path.exists(), f"Missing weather preset: {weather_path}"
            sc_cfg = load_scenario_from_parts(
                str(dst_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                str(weather_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                output_base_dir="val_data/scenarios",
            )
            res = generate_scenario_from_config(sc_cfg)
            out_dir = Path(res["output_dir"])
            gin_path = out_dir / "config.gin"
            gin_text = gin_path.read_text(encoding="utf-8")
            gin_text = "\n".join(
                line.replace("\\", "/")
                if ("=" in line and "\\" in line and ('"' in line or "'" in line))
                else line
                for line in gin_text.splitlines()
            ) + "\n"
            gin_path.write_text(gin_text, encoding="utf-8")

            # Verify scenario loads and takes 1 valid step cleanly.
            env = load_hybrid_environment(gin_path)
            env._metrics_path = None
            env._occupancy_normalization_constant = 125.0
            meta = create_building_meta_data(env, out_dir)
            spec = env.action_spec()
            obs, _ = env.reset()
            zero_act = {
                "continuous_action": np.zeros(spec["continuous_action"].shape, dtype=np.float32),
                "discrete_action": np.zeros(spec["discrete_action"].shape, dtype=np.int32),
            }
            _, _, _, _, _ = env.step(zero_act)
            start_ts = str(env.current_simulation_timestamp)

            sc_info = {
                "scenario": f"{b_name}/{w}",
                "building": b_name,
                "weather": w,
                "station": w.rsplit("_", 1)[0],
                "config_gin": gin_path.resolve().relative_to(PROJECT_ROOT).as_posix(),
                "num_floors": int(meta["num_floors"]),
                "num_ahus": len(meta["ahu_zone_assignments"]),
                "num_zones": len(meta["zone_temp_indices"]),
                "obs_dim": len(obs),
                "discrete_dim": int(meta["n_discrete_action"]),
                "continuous_dim": int(meta["n_continuous_action"]),
                "comfort_temp_window": list(meta["comfort_temp_window"]),
                "eco_temp_window": list(meta["eco_temp_window"]),
                "start_timestamp": start_ts,
            }
            manifest_scenarios.append(sc_info)
            print(
                f"  [VERIFIED] {sc_info['scenario']:26s} | "
                f"floors={sc_info['num_floors']} AHUs={sc_info['num_ahus']} "
                f"zones={sc_info['num_zones']} obs={sc_info['obs_dim']} "
                f"act=({sc_info['discrete_dim']},{sc_info['continuous_dim']})",
                flush=True,
            )
            del env, meta, spec, obs
            gc.collect()

    shutil.rmtree(POOL_DIR, ignore_errors=True)

    val_manifest = {
        "description": "Leakage-free local validation set: 3 newly generated unseen buildings x 3 unused weather strips each (including unseen station minneapolis).",
        "buildings": manifest_buildings,
        "scenarios": manifest_scenarios,
    }
    manifest_path = PROJECT_ROOT / "val_data" / "val_set.json"
    manifest_path.write_text(json.dumps(val_manifest, indent=2))
    print(f"\nSaved manifest to {manifest_path} ({len(manifest_scenarios)} scenarios).")


if __name__ == "__main__":
    main()
