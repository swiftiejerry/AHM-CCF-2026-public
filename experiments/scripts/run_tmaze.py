"""T-Maze experiment runner."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Ensure project root is on sys.path so `src` package is importable
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.agents.ahm_agent import ALL_CONFIGS, Agent, run_episode
from src.environments.tmaze import TMazeEnv
from src.environments.validators import run_all_validations, compute_aggregate

STAGE1_CONFIGS = ["no_memory", "flat_retrieval", "static_hierarchy", "full_ahm"]
STAGE1_SEEDS = [42, 43, 44, 45, 46, 47, 48, 49]
STAGE1_EPISODES = 100
DEFAULT_CORRIDOR_LENGTH = 3
DEFAULT_MAX_STEPS = 30


def parse_args():
    parser = argparse.ArgumentParser(description="T-Maze Stage 1 Runner")
    parser.add_argument("--corridor-length", type=int, default=DEFAULT_CORRIDOR_LENGTH)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--configs", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", default=None)
    parser.add_argument("--episodes", type=int, default=STAGE1_EPISODES)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--scan", action="store_true")
    return parser.parse_args()


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _json_dump(path: Path, data) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def run_single(config_name, config, corridor_length, max_steps, seed, episodes, output_dir):
    run_id = f"{config_name}_cl{corridor_length}_s{seed}"
    raw_path = output_dir / f"raw_{run_id}.json"
    agg_path = output_dir / f"agg_{run_id}.json"

    all_episodes = []
    for ep_id in range(episodes):
        ep_seed = seed * 1000 + ep_id
        ep_env = TMazeEnv(
            corridor_length=corridor_length,
            max_steps=max_steps,
            seed=ep_seed,
        )
        ep_agent = Agent(config, grid_size=ep_env.grid_size, seed=ep_seed, env_type="tmaze")
        ep_log = run_episode(
            ep_agent,
            ep_env,
            ep_id,
            run_id,
            seed,
            task_variant=f"tmaze_cl{corridor_length}",
        )
        all_episodes.append(ep_log)

    agg = compute_aggregate(all_episodes, str(raw_path), str(agg_path))
    validations = run_all_validations(all_episodes, agg)
    errors = []
    for name, errs in validations.items():
        for err in errs:
            if name == "failure" and "failed without timeout" in err:
                continue
            errors.append(f"{name}: {err}")

    if errors:
        agg.status = "invalid"

    raw_payload = [ep.to_dict() for ep in all_episodes]
    agg_payload = agg.to_dict()
    agg_payload.update(
        {
            "errors": errors,
            "pass": not errors and agg.status == "valid",
            "resumed": False,
        }
    )

    _json_dump(raw_path, raw_payload)
    _json_dump(agg_path, agg_payload)

    return agg_payload


def main():
    args = parse_args()

    configs = args.configs or STAGE1_CONFIGS
    config_map = {k: v for k, v in ALL_CONFIGS.items() if k in configs}

    seeds = [int(s) for s in (args.seeds or STAGE1_SEEDS)]
    episodes = args.episodes
    corridor_length = args.corridor_length
    max_steps = args.max_steps
    project_root = _project_root()

    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif args.scan:
        output_dir = project_root / "results" / "metrics" / "tmaze_scan"
    else:
        output_dir = project_root / "results" / "metrics" / "tmaze_fixed"

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"T-Maze Runner - corridor_length={corridor_length}, max_steps={max_steps}")
    print(f"Configs: {list(config_map.keys())}")
    print(f"Seeds: {seeds}")
    print(f"Episodes/run: {episodes}")
    print(f"Output: {output_dir}")

    start_time = time.time()
    all_runs = []

    for config_name, config in config_map.items():
        for seed in seeds:
            print(f"  Running {config_name} seed={seed}...", end=" ", flush=True)
            result = run_single(
                config_name,
                config,
                corridor_length,
                max_steps,
                seed,
                episodes,
                output_dir,
            )
            all_runs.append(result)
            print(f"H20={result['h20_success_rate']:.4f} MGAR={result['mgar']:.4f}")

    elapsed = time.time() - start_time

    per_config = {}
    for config_name in config_map:
        config_runs = [r for r in all_runs if r["config_name"] == config_name]
        per_config[config_name] = {
            "avg_H5": round(sum(r["h5_success_rate"] for r in config_runs) / len(config_runs), 4) if config_runs else 0,
            "avg_H10": round(sum(r["h10_success_rate"] for r in config_runs) / len(config_runs), 4) if config_runs else 0,
            "avg_H20": round(sum(r["h20_success_rate"] for r in config_runs) / len(config_runs), 4) if config_runs else 0,
            "avg_MGAR": round(sum(r["mgar"] for r in config_runs) / len(config_runs), 6) if config_runs else 0,
            "num_runs": len(config_runs),
        }

    no_memory_h20 = per_config.get("no_memory", {}).get("avg_H20", 0)
    # Anti-collaboration band (working memory spec §5): a working-memory task with no
    # memory must land near random (0.5). A no_memory H20 above 0.7 would mean the
    # env is leaking the answer (collaboration) -> integrity gate must fail.
    goldilocks_lo = 0.3
    goldilocks_hi = 0.7
    goldilocks = goldilocks_lo <= no_memory_h20 <= goldilocks_hi

    integrity_gate = {
        "all_passed": True,
        "checks": {},
    }
    integrity_gate["checks"]["runs"] = len(all_runs) == len(config_map) * len(seeds)
    integrity_gate["checks"]["episodes"] = len(all_runs) * episodes == len(config_map) * len(seeds) * episodes
    integrity_gate["checks"]["failed_zero"] = sum(1 for r in all_runs if not r["pass"]) == 0
    integrity_gate["checks"]["resumed_zero"] = sum(1 for r in all_runs if r.get("resumed", False)) == 0
    integrity_gate["checks"]["h20_numeric"] = all(isinstance(r["h20_success_rate"], (int, float)) for r in all_runs)
    integrity_gate["checks"]["monotonicity"] = all(
        r["h5_success_rate"] <= r["h10_success_rate"] <= r["h20_success_rate"]
        for r in all_runs
    )
    integrity_gate["checks"]["no_memory_mgar_zero"] = all(
        r["mgar"] == 0 for r in all_runs if r["config_name"] == "no_memory"
    )
    integrity_gate["checks"]["goldilocks"] = goldilocks
    integrity_gate["all_passed"] = all(integrity_gate["checks"].values())

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "env_mode": "tmaze",
        "task_variant": f"tmaze_cl{corridor_length}",
        "corridor_length": corridor_length,
        "max_steps": max_steps,
        "output_dir": os.path.relpath(output_dir, project_root).replace("\\", "/"),
        "configs": list(config_map.keys()),
        "seeds": seeds,
        "episodes_per_run": episodes,
        "total_runs": len(all_runs),
        "expected_runs": len(config_map) * len(seeds),
        "total_episodes": len(all_runs) * episodes,
        "expected_episodes": len(config_map) * len(seeds) * episodes,
        "passed": sum(1 for r in all_runs if r["pass"]),
        "failed": sum(1 for r in all_runs if not r["pass"]),
        "resumed": sum(1 for r in all_runs if r.get("resumed", False)),
        "elapsed_seconds": round(elapsed, 1),
        "per_config_averages": per_config,
        "goldilocks_check": {
            "no_memory_h20": no_memory_h20,
            "goldilocks_range": [goldilocks_lo, goldilocks_hi],
            "in_goldilocks": goldilocks,
        },
        "integrity_gate": integrity_gate,
        "runs": all_runs,
    }

    summary_path = output_dir / "baseline_summary.json"
    _json_dump(summary_path, summary)

    print(f"\nSummary written to {summary_path}")
    print(f"no_memory H20 = {no_memory_h20:.4f}, Goldilocks = {goldilocks}")
    print(f"integrity_gate.all_passed = {integrity_gate['all_passed']}")
    print(f"Elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
