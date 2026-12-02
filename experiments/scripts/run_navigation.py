"""Formal Baseline Run + Integrity Gate

4 configs x 3 grid sizes x 3 seeds x 100 episodes = 3600 episodes total.

Configs: no_memory, flat_retrieval, static_hierarchy, full_ahm
Grid sizes: [8, 15, 20]
Seeds: [42, 43, 44]
Episodes/config/grid/seed: 100
MAX_STEPS_MAP: {8: 50, 15: 80, 20: 100}

Features:
  - Resume support: skips runs with valid existing aggregate artifacts
  - Error artifact path: writes [] raw + error aggregate on runtime errors
  - Integrity gate: schema, monotonicity, raw-agg consistency, MGAR traceability
  - Partial summary on interruption
"""

import json
import os
import sys
import time
from datetime import datetime, timezone

# Ensure project root is on sys.path so `src` package is importable
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.agents.ahm_agent import ALL_CONFIGS, Agent
from src.environments.gridworld import GridEnv
from src.schema import EPISODE_SCHEMA_FIELDS, AGGREGATE_SCHEMA_FIELDS
from src.environments.validators import (
    build_error_aggregate,
    compute_aggregate_with_validation,
    run_all_validations,
    run_episode_safe,
    validate_mgar_traceability,
    write_error_artifacts,
)

GRID_SIZES = [8, 15, 20]
SEEDS = [42, 43, 44]
EPISODES_PER_RUN = 100
MAX_STEPS_MAP = {8: 50, 15: 80, 20: 100}

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "results", "metrics",
)


def is_run_complete(agg_path: str) -> bool:
    if not os.path.exists(agg_path):
        return False
    try:
        with open(agg_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("status") == "valid" and data.get("num_episodes") == EPISODES_PER_RUN
    except (json.JSONDecodeError, KeyError):
        return False


def run_single_config(config_name, config, grid_size, seed):
    max_steps = MAX_STEPS_MAP[grid_size]
    run_id = f"{config_name}_g{grid_size}_s{seed}"
    raw_filename = f"raw_{config_name}_g{grid_size}_s{seed}.json"
    agg_filename = f"agg_{config_name}_g{grid_size}_s{seed}.json"
    raw_path = os.path.join(OUTPUT_DIR, raw_filename)
    agg_path = os.path.join(OUTPUT_DIR, agg_filename)

    if is_run_complete(agg_path):
        with open(agg_path, "r", encoding="utf-8") as f:
            existing_agg = json.load(f)
        return {
            "config": config_name,
            "grid_size": grid_size,
            "seed": seed,
            "episodes": existing_agg.get("num_episodes", 0),
            "h5": existing_agg.get("h5_success_rate", 0),
            "h10": existing_agg.get("h10_success_rate", 0),
            "h20": existing_agg.get("h20_success_rate", 0),
            "mgar": existing_agg.get("mgar", 0),
            "mono": existing_agg.get("monotonicity_passed", False),
            "status": existing_agg.get("status", "unknown"),
            "errors": [],
            "pass": existing_agg.get("status") == "valid",
            "resumed": True,
        }

    env = GridEnv(grid_size=grid_size, max_steps=max_steps, seed=seed)
    agent = Agent(config, grid_size=grid_size, seed=seed)

    episodes = []
    error_msgs = []
    for ep_id in range(EPISODES_PER_RUN):
        ep, err = run_episode_safe(agent, env, ep_id, run_id, seed)
        if err is not None:
            error_msgs.append(f"Ep{ep_id}: {err}")
        elif ep is not None:
            episodes.append(ep)

    if error_msgs:
        full_error = "; ".join(error_msgs)
        error_agg = build_error_aggregate(run_id, config_name, full_error, raw_path, agg_path)
        write_error_artifacts(error_agg, full_error, raw_path, agg_path)
        return {
            "config": config_name,
            "grid_size": grid_size,
            "seed": seed,
            "episodes": len(episodes),
            "h5": 0.0, "h10": 0.0, "h20": 0.0, "mgar": 0.0,
            "mono": True, "status": "error",
            "errors": error_msgs, "pass": False, "resumed": False,
        }

    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump([e.to_dict() for e in episodes], f, indent=2, ensure_ascii=False)

    agg = compute_aggregate_with_validation(episodes, raw_path, agg_path)

    with open(agg_path, "w", encoding="utf-8") as f:
        json.dump(agg.to_dict(), f, indent=2, ensure_ascii=False)

    validation = run_all_validations(episodes, agg)
    mgar_errs = validate_mgar_traceability(episodes, config_name)
    validation["mgar"] = mgar_errs

    all_errors = []
    for check_name, errs in validation.items():
        all_errors.extend(errs)

    run_pass = len(all_errors) == 0 and agg.status == "valid"

    return {
        "config": config_name,
        "grid_size": grid_size,
        "seed": seed,
        "episodes": len(episodes),
        "h5": agg.h5_success_rate,
        "h10": agg.h10_success_rate,
        "h20": agg.h20_success_rate,
        "mgar": agg.mgar,
        "mono": agg.monotonicity_passed,
        "status": agg.status,
        "errors": all_errors,
        "pass": run_pass,
        "resumed": False,
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    start_time = time.time()

    total_expected = len(ALL_CONFIGS) * len(GRID_SIZES) * len(SEEDS) * EPISODES_PER_RUN
    total_runs_expected = len(ALL_CONFIGS) * len(GRID_SIZES) * len(SEEDS)

    print("=" * 72)
    print("Formal Baseline Run + Integrity Gate")
    print(f"Configs: {list(ALL_CONFIGS.keys())}")
    print(f"Grid sizes: {GRID_SIZES}")
    print(f"Seeds: {SEEDS}")
    print(f"Episodes/run: {EPISODES_PER_RUN}")
    print(f"MAX_STEPS_MAP: {MAX_STEPS_MAP}")
    print(f"Expected runs: {total_runs_expected}")
    print(f"Expected episodes: {total_expected}")
    print("=" * 72)

    all_runs = []
    total_episodes = 0
    run_idx = 0

    for config_name, config in ALL_CONFIGS.items():
        for grid_size in GRID_SIZES:
            for seed in SEEDS:
                run_idx += 1
                result = run_single_config(config_name, config, grid_size, seed)
                all_runs.append(result)
                total_episodes += result["episodes"]

                label = "RESUMED" if result.get("resumed") else "DONE"
                pass_label = "PASS" if result["pass"] else "FAIL"
                print(
                    f"  [{run_idx:>2}/{total_runs_expected}] {config_name:>18} g={grid_size:>2} s={seed}: "
                    f"H5={result['h5']:.3f} H10={result['h10']:.3f} H20={result['h20']:.3f} "
                    f"MGAR={result['mgar']:.3f} mono={'Y' if result['mono'] else 'N'} "
                    f"eps={result['episodes']} {label} → {pass_label}"
                )
                if result["errors"]:
                    for err in result["errors"][:3]:
                        print(f"    ERR: {err}")
                    if len(result["errors"]) > 3:
                        print(f"    ... and {len(result['errors'])-3} more errors")

    elapsed = time.time() - start_time

    print(f"\n{'='*72}")
    print(f"TOTAL EPISODES: {total_episodes} (expected: {total_expected})")
    print(f"TOTAL RUNS: {len(all_runs)} (expected: {total_runs_expected})")

    passed = sum(1 for r in all_runs if r["pass"])
    failed = sum(1 for r in all_runs if not r["pass"])
    resumed = sum(1 for r in all_runs if r.get("resumed"))
    print(f"PASSED: {passed}, FAILED: {failed}, RESUMED: {resumed}")
    print(f"Elapsed: {elapsed:.1f}s ({elapsed/60:.1f}min)")

    print(f"\n--- Integrity Gate ---")

    ep_count_ok = total_episodes == total_expected
    print(f"  Episode count: {total_episodes}/{total_expected} → {'✓' if ep_count_ok else '✗'}")

    run_count_ok = len(all_runs) == total_runs_expected
    print(f"  Run count: {len(all_runs)}/{total_runs_expected} → {'✓' if run_count_ok else '✗'}")

    all_100 = all(r["episodes"] == EPISODES_PER_RUN for r in all_runs if r["status"] == "valid")
    print(f"  Each valid run 100 episodes: {'✓' if all_100 else '✗'}")

    all_mono = all(r["mono"] for r in all_runs if r["status"] == "valid")
    print(f"  H5<=H10<=H20 all valid runs: {'✓' if all_mono else '✗'}")

    no_mem_mgar = all(r["mgar"] == 0.0 for r in all_runs if r["config"] == "no_memory" and r["status"] == "valid")
    print(f"  no_memory MGAR=0: {'✓' if no_mem_mgar else '✗'}")

    all_trace = all(len(r["errors"]) == 0 for r in all_runs if r["status"] == "valid")
    print(f"  All traceability checks pass: {'✓' if all_trace else '✗'}")

    print(f"\n--- Per-Config Cross-Seed Summary ---")
    for config_name in ALL_CONFIGS:
        config_runs = [r for r in all_runs if r["config"] == config_name and r["status"] == "valid"]
        if config_runs:
            avg_h5 = sum(r["h5"] for r in config_runs) / len(config_runs)
            avg_h10 = sum(r["h10"] for r in config_runs) / len(config_runs)
            avg_h20 = sum(r["h20"] for r in config_runs) / len(config_runs)
            avg_mgar = sum(r["mgar"] for r in config_runs) / len(config_runs)
            print(f"  {config_name:>18}: avg_H5={avg_h5:.4f} avg_H10={avg_h10:.4f} avg_H20={avg_h20:.4f} avg_MGAR={avg_mgar:.4f} runs={len(config_runs)}")

    print(f"\n--- Per-Config Per-Grid Cross-Seed Summary ---")
    for config_name in ALL_CONFIGS:
        for grid_size in GRID_SIZES:
            cg_runs = [r for r in all_runs if r["config"] == config_name and r["grid_size"] == grid_size and r["status"] == "valid"]
            if cg_runs:
                avg_h20 = sum(r["h20"] for r in cg_runs) / len(cg_runs)
                avg_mgar = sum(r["mgar"] for r in cg_runs) / len(cg_runs)
                print(f"  {config_name:>18} g={grid_size:>2}: avg_H20={avg_h20:.4f} avg_MGAR={avg_mgar:.4f} seeds={len(cg_runs)}")

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed, 1),
        "total_episodes": total_episodes,
        "expected_episodes": total_expected,
        "total_runs": len(all_runs),
        "expected_runs": total_runs_expected,
        "passed": passed,
        "failed": failed,
        "resumed": resumed,
        "configs": list(ALL_CONFIGS.keys()),
        "grid_sizes": GRID_SIZES,
        "seeds": SEEDS,
        "max_steps_map": MAX_STEPS_MAP,
        "episodes_per_run": EPISODES_PER_RUN,
        "integrity_gate": {
            "episode_count_ok": ep_count_ok,
            "run_count_ok": run_count_ok,
            "all_100_eps": all_100,
            "all_monotonicity": all_mono,
            "no_memory_mgar_zero": no_mem_mgar,
            "all_traceability": all_trace,
        },
        "runs": all_runs,
    }

    summary_path = os.path.join(OUTPUT_DIR, "baseline_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"Summary: {summary_path}")

    gate_pass = ep_count_ok and run_count_ok and all_100 and all_mono and no_mem_mgar and all_trace and failed == 0

    if gate_pass:
        print("\n*** INTEGRITY GATE PASSED — FORMAL BASELINE COMPLETE ***")
    else:
        print("\n*** INTEGRITY GATE FAILED — DO NOT PROCEED ***")
        sys.exit(1)


if __name__ == "__main__":
    main()
