"""Diagnostic trace runner for identifying memory harm.

Runs a reduced set of configs with per-step arbitration trace output.
Does NOT modify existing runner behavior. Creates separate diagnostics output.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Optional

# Ensure project root is on sys.path so `src` package is importable
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.agents.ahm_agent import Agent, run_episode, AgentConfig
from src.environments.gridworld import GridEnv
from src.agents.ahm_memory import AHMMemory

# Resolve project paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..")


def resolve_project_path(rel_path: str) -> str:
    return os.path.normpath(os.path.join(PROJECT_ROOT, rel_path))


# Diagnostics configs (reduced set for mechanism investigation)
DIAGNOSTICS_CONFIGS = ["full_ahm", "no_memory", "full_ahm_no_override", "full_ahm_no_semantic"]
DIAGNOSTICS_SEEDS = [42, 43, 44, 45]
DIAGNOSTICS_EPISODES = 100
DIAGNOSTICS_OUTPUT_DIR_DEFAULT = resolve_project_path("results/metrics/diagnostics")


# Config definitions (same as run_recovery_stage1.py)
ALL_CONFIGS = {
    "full_ahm": AgentConfig(name="full_ahm", use_memory=True, memory_retrieval_prob=0.8, epsilon=0.05, memory_mode="full"),
    "no_memory": AgentConfig(name="no_memory", use_memory=False, memory_retrieval_prob=0.0, epsilon=0.05, memory_mode="none"),
    "full_ahm_no_override": AgentConfig(name="full_ahm_no_override", use_memory=True, memory_retrieval_prob=0.8, override_probability=0.0, epsilon=0.05, memory_mode="full"),
    "full_ahm_no_semantic": AgentConfig(name="full_ahm_no_semantic", use_memory=True, memory_retrieval_prob=0.8, epsilon=0.05, memory_mode="full", disable_semantic_retrieval=True),
}


STAGE1_START = (0, 0)
MAX_STEPS_MAP = {8: 50, 11: 55, 13: 72, 15: 80}


def generate_shuffled_goal(seed: int, episode_id: int, grid_size: int) -> tuple[int, int]:
    rng = __import__("random").Random(seed * 10000 + episode_id)
    while True:
        row = rng.randint(0, grid_size - 1)
        col = rng.randint(0, grid_size - 1)
        if (row, col) != STAGE1_START:
            return (row, col)


def parse_args():
    parser = argparse.ArgumentParser(description="Diagnostic trace runner")
    parser.add_argument("--dry-run", action="store_true", help="Report planned runs/files, exit before execution")
    parser.add_argument("--task-variant", type=str, required=True, help="Task variant (corner_to_corner or shuffled_goal)")
    parser.add_argument("--configs", type=str, default=",".join(DIAGNOSTICS_CONFIGS), help="Comma-separated config names")
    parser.add_argument("--grids", type=str, required=True, help="Comma-separated grid sizes")
    parser.add_argument("--seeds", type=str, default=",".join(map(str, DIAGNOSTICS_SEEDS)), help="Comma-separated seeds")
    parser.add_argument("--episodes", type=int, default=DIAGNOSTICS_EPISODES, help="Episodes per run")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")
    return parser.parse_args()


def run_single_config(
    config_name: str,
    config,
    grid_size: int,
    seed: int,
    episodes_per_run: int,
    output_dir: str,
    task_variant: str,
):
    run_id = f"{config_name}_g{grid_size}_s{seed}"
    raw_filename = f"raw_{config_name}_g{grid_size}_s{seed}.json"
    agg_filename = f"agg_{config_name}_g{grid_size}_s{seed}.json"
    diag_filename = f"diag_{config_name}_g{grid_size}_s{seed}.jsonl"
    raw_path = os.path.join(output_dir, raw_filename)
    agg_path = os.path.join(output_dir, agg_filename)
    diag_path = os.path.join(output_dir, diag_filename)

    env = GridEnv(grid_size=grid_size, max_steps=MAX_STEPS_MAP[grid_size], seed=seed)
    agent = Agent(config, grid_size=grid_size, seed=seed)

    episodes = []
    diag_traces = []
    error_msgs = []

    for ep_id in range(episodes_per_run):
        if task_variant == "shuffled_goal":
            goal_position = generate_shuffled_goal(seed, ep_id, grid_size)
            start_position = STAGE1_START
            env.goal = goal_position
            env.start = start_position
            goal_policy = "shuffled"
        elif task_variant == "corner_to_corner":
            start_position = STAGE1_START
            goal_position = (grid_size - 1, grid_size - 1)
            env.goal = goal_position
            env.start = start_position
            goal_policy = "corner"
        else:
            error_msgs.append(f"Unknown task_variant: {task_variant}")
            break

        try:
            ep, trace = run_episode(
                agent, env, ep_id, run_id, seed,
                task_variant=task_variant,
                start_position=start_position,
                goal_position=goal_position,
                goal_policy=goal_policy,
                diagnostics=True,
            )
            episodes.append(ep)
            diag_traces.extend(trace)
        except Exception as e:
            error_msgs.append(f"Ep{ep_id}: {e}")

        env.reset()
        agent.reset_episode_counters()

    # Write raw episodes
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump([e.to_dict() for e in episodes], f, indent=2, ensure_ascii=False)

    # Write diagnostics trace
    with open(diag_path, "w", encoding="utf-8") as f:
        for entry in diag_traces:
            f.write(json.dumps(entry) + "\n")

    # Compute aggregate metrics
    h5_count = sum(1 for e in episodes if e.horizon_success_h5)
    h10_count = sum(1 for e in episodes if e.horizon_success_h10)
    h20_count = sum(1 for e in episodes if e.horizon_success_h20)
    mgar = sum(e.mgar_numerator for e in episodes) / sum(e.mgar_denominator for e in episodes) if episodes else 0.0

    agg = {
        "run_id": run_id,
        "config": config_name,
        "grid_size": grid_size,
        "seed": seed,
        "num_episodes": len(episodes),
        "h5_success_rate": round(h5_count / len(episodes), 6) if episodes else 0.0,
        "h10_success_rate": round(h10_count / len(episodes), 6) if episodes else 0.0,
        "h20_success_rate": round(h20_count / len(episodes), 6) if episodes else 0.0,
        "mgar": round(mgar, 6),
        "status": "valid" if len(error_msgs) == 0 else "error",
        "errors": error_msgs,
    }
    with open(agg_path, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2, ensure_ascii=False)

    return {
        "config": config_name,
        "grid_size": grid_size,
        "seed": seed,
        "episodes": len(episodes),
        "h5": agg["h5_success_rate"],
        "h10": agg["h10_success_rate"],
        "h20": agg["h20_success_rate"],
        "mgar": agg["mgar"],
        "pass": len(error_msgs) == 0,
        "errors": error_msgs,
    }


def main():
    args = parse_args()

    config_names = [c.strip() for c in args.configs.split(",") if c.strip()]
    configs = {k: v for k, v in ALL_CONFIGS.items() if k in config_names}
    grid_sizes = [int(g.strip()) for g in args.grids.split(",") if g.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    episodes_per_run = args.episodes

    if args.output_dir is not None:
        output_dir = resolve_project_path(args.output_dir)
    else:
        output_dir = DIAGNOSTICS_OUTPUT_DIR_DEFAULT

    total_runs_expected = len(configs) * len(grid_sizes) * len(seeds)
    total_expected = total_runs_expected * episodes_per_run

    # Compute planned files
    planned_files = []
    for config_name in configs:
        for grid_size in grid_sizes:
            for seed in seeds:
                planned_files.append(f"raw_{config_name}_g{grid_size}_s{seed}.json")
                planned_files.append(f"agg_{config_name}_g{grid_size}_s{seed}.json")
                planned_files.append(f"diag_{config_name}_g{grid_size}_s{seed}.jsonl")
    planned_files.append("diagnostics_summary.json")
    planned_file_count = len(planned_files)

    if args.dry_run:
        print("=" * 72)
        print("Diagnostic trace runner (DRY-RUN)")
        print(f"Task variant: {args.task_variant}")
        print(f"Configs: {list(configs.keys())}")
        print(f"Grid sizes: {grid_sizes}")
        print(f"Seeds: {seeds}")
        print(f"Episodes/run: {episodes_per_run}")
        print(f"Expected runs: {total_runs_expected}")
        print(f"Expected episodes: {total_expected}")
        print(f"Output directory: {output_dir}")
        print("=" * 72)
        print("\n*** DRY-RUN MODE ***")
        print(f"Planned runs: {total_runs_expected}")
        print(f"Planned episodes: {total_expected}")
        print(f"Planned output files: {planned_file_count}")

        print(f"\nPlanned output files ({planned_file_count}):")
        for pf in planned_files:
            print(f"  {pf}")

        if os.path.exists(output_dir):
            print(f"\nWARNING: Output directory already exists.")
            sys.exit(1)

        print(f"\nNo safety conflicts detected.")
        print(f"Output directory does not exist.")
        print(f"\nDry-run complete. No episodes executed. No output directory created.")
        print("Exiting with status 0.")
        sys.exit(0)

    # Real execution
    if os.path.exists(output_dir):
        print(f"Output directory already exists: {output_dir}")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=False)

    print("=" * 72)
    print("Diagnostic trace runner")
    print(f"Task variant: {args.task_variant}")
    print(f"Configs: {list(configs.keys())}")
    print(f"Grid sizes: {grid_sizes}")
    print(f"Seeds: {seeds}")
    print(f"Episodes/run: {episodes_per_run}")
    print(f"Expected runs: {total_runs_expected}")
    print(f"Expected episodes: {total_expected}")
    print(f"Output directory: {output_dir}")
    print("=" * 72)

    start_time = time.time()
    all_runs = []
    total_episodes = 0
    run_idx = 0

    for config_name, config in configs.items():
        for grid_size in grid_sizes:
            for seed in seeds:
                run_idx += 1
                result = run_single_config(
                    config_name, config, grid_size, seed,
                    episodes_per_run, output_dir, args.task_variant
                )
                all_runs.append(result)
                total_episodes += result["episodes"]

                pass_label = "PASS" if result["pass"] else "FAIL"
                print(
                    f"  [{run_idx:>2}/{total_runs_expected}] {config_name:>22} "
                    f"g={grid_size:>2} s={seed}: "
                    f"H5={result['h5']:.3f} H10={result['h10']:.3f} H20={result['h20']:.3f} "
                    f"MGAR={result['mgar']:.3f} "
                    f"eps={result['episodes']} -> {pass_label}"
                )

    elapsed = time.time() - start_time

    print(f"\n{'=' * 72}")
    print(f"TOTAL EPISODES: {total_episodes} (expected: {total_expected})")
    print(f"TOTAL RUNS: {len(all_runs)} (expected: {total_runs_expected})")

    passed = sum(1 for r in all_runs if r["pass"])
    failed = sum(1 for r in all_runs if not r["pass"])
    print(f"PASSED: {passed}, FAILED: {failed}")
    print(f"Elapsed: {elapsed:.1f}s")

    # Per-config averages
    per_config_averages = {}
    for config_name in configs:
        config_runs = [r for r in all_runs if r["config"] == config_name and r["pass"]]
        if config_runs:
            per_config_averages[config_name] = {
                "avg_H5": round(sum(r["h5"] for r in config_runs) / len(config_runs), 6),
                "avg_H10": round(sum(r["h10"] for r in config_runs) / len(config_runs), 6),
                "avg_H20": round(sum(r["h20"] for r in config_runs) / len(config_runs), 6),
                "avg_MGAR": round(sum(r["mgar"] for r in config_runs) / len(config_runs), 6),
                "num_runs": len(config_runs),
            }

    all_passed = passed == total_runs_expected and failed == 0

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "prompt_id": "diagnostics",
        "stage": "3_diagnostics",
        "task_variant": args.task_variant,
        "output_dir": output_dir,
        "configs": list(configs.keys()),
        "grid_sizes": grid_sizes,
        "seeds": seeds,
        "episodes_per_run": episodes_per_run,
        "total_runs": len(all_runs),
        "expected_runs": total_runs_expected,
        "total_episodes": total_episodes,
        "expected_episodes": total_expected,
        "passed": passed,
        "failed": failed,
        "elapsed_seconds": round(elapsed, 1),
        "integrity_gate": {
            "all_passed": all_passed,
            "run_count_ok": len(all_runs) == total_runs_expected,
            "episode_count_ok": total_episodes == total_expected,
            "all_passed_runs": passed == total_runs_expected,
        },
        "per_config_averages": per_config_averages,
        "runs": all_runs,
    }

    summary_path = os.path.join(output_dir, "diagnostics_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 72}")
    print(f"Diagnostics complete. Output: {output_dir}")
    print(f"Summary: {summary_path}")
    print(f"all_passed: {all_passed}")

    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
