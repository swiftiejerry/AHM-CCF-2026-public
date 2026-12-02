"""Ablation experiment runner for memory component analysis.

Formal ablation runner with integrity gate.

3 ablation configs x 3 grid sizes x 3 seeds x 100 episodes = 2700 episodes total.

Ablation configs:
  - full_ahm_no_semantic: semantic tier disabled (only episodic reads)
  - full_ahm_no_episodic: episodic tier disabled (only semantic reads)
  - full_ahm_no_override: override_probability=0.0

Comparator: revised baseline (full_ahm and static_hierarchy)
Initial baseline is NOT used as comparator.

Features:
  - Resume support
  - Error artifact path
  - Integrity gate
  - Paired comparison against full_ahm baseline
  - CLI support with backward-compatible defaults
  - --dry-run mode: reports planned runs/files without executing episodes
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

# Ensure project root is on sys.path so `src` package is importable
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.agents.ahm_agent import Agent, AgentConfig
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

DEFAULT_GRID_SIZES = [8, 15, 20]
DEFAULT_SEEDS = [42, 43, 44]
DEFAULT_EPISODES_PER_RUN = 100
DEFAULT_MAX_STEPS_MAP = {8: 50, 15: 80, 20: 100}

DEFAULT_OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "results", "metrics",
)

DEFAULT_COMPARATOR_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "results", "metrics",
)

# Accepted artifact directories that must NOT be targeted for writes
ACCEPTED_ARTIFACT_DIRS = [
    "results/metrics",
    "results/analysis",
    "paper/latex",
]

FULL_AHM_NO_SEMANTIC_CONFIG = AgentConfig(
    name="full_ahm_no_semantic",
    use_memory=True,
    memory_retrieval_prob=0.6,
    override_probability=0.3,
    consolidation_threshold=5,
    epsilon=0.1,
    memory_mode="full",
    disable_semantic_retrieval=True,
    disable_episodic_retrieval=False,
)

FULL_AHM_NO_EPISODIC_CONFIG = AgentConfig(
    name="full_ahm_no_episodic",
    use_memory=True,
    memory_retrieval_prob=0.6,
    override_probability=0.3,
    consolidation_threshold=5,
    epsilon=0.1,
    memory_mode="full",
    disable_semantic_retrieval=False,
    disable_episodic_retrieval=True,
)

FULL_AHM_NO_OVERRIDE_CONFIG = AgentConfig(
    name="full_ahm_no_override",
    use_memory=True,
    memory_retrieval_prob=0.6,
    override_probability=0.0,
    consolidation_threshold=5,
    epsilon=0.1,
    memory_mode="full",
    disable_semantic_retrieval=False,
    disable_episodic_retrieval=False,
)

ALL_ABLATION_CONFIGS = {
    "full_ahm_no_semantic": FULL_AHM_NO_SEMANTIC_CONFIG,
    "full_ahm_no_episodic": FULL_AHM_NO_EPISODIC_CONFIG,
    "full_ahm_no_override": FULL_AHM_NO_OVERRIDE_CONFIG,
}


def resolve_project_path(rel_path: str) -> str:
    """Resolve path relative to project root (ccfb_ahm_sprint/)."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.join(script_dir, "..")
    return os.path.normpath(os.path.join(project_root, rel_path))


def check_directory_safety(output_dir: str, default_output_dir: str | None = None) -> list[str]:
    """Check that output_dir is not an accepted artifact directory.

    Allows the script's own legacy default output directory to pass,
    so backward-compatible no-arg invocation continues to work.
    """
    errors = []
    normalized = os.path.normpath(output_dir).replace("\\", "/")
    # Allow the script's own default output directory
    if default_output_dir is not None:
        default_norm = os.path.normpath(default_output_dir).replace("\\", "/")
        if normalized == default_norm or normalized.startswith(default_norm + "/"):
            return errors
    for accepted in ACCEPTED_ARTIFACT_DIRS:
        accepted_norm = os.path.normpath(resolve_project_path(accepted)).replace("\\", "/")
        if normalized == accepted_norm or normalized.startswith(accepted_norm + "/"):
            errors.append(f"OUTPUT_DIR_CONFLICT: {output_dir} overlaps accepted artifact dir {accepted}")
    return errors


def parse_args():
    parser = argparse.ArgumentParser(description="Formal Ablation Runner")
    parser.add_argument("--dry-run", action="store_true",
                        help="Parse args, report planned runs/files, exit before episode execution")
    parser.add_argument("--configs", type=str, default=None,
                        help="Comma-separated config names (default: all ablation configs)")
    parser.add_argument("--grids", type=str, default=None,
                        help="Comma-separated grid sizes (default: 8,15,20)")
    parser.add_argument("--seeds", type=str, default=None,
                        help="Comma-separated seeds (default: 42,43,44)")
    parser.add_argument("--max-steps-grid8", type=int, default=50,
                        help="Max steps for grid 8 (default: 50)")
    parser.add_argument("--max-steps-grid15", type=int, default=80,
                        help="Max steps for grid 15 (default: 80)")
    parser.add_argument("--max-steps-grid20", type=int, default=100,
                        help="Max steps for grid 20 (default: 100)")
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES_PER_RUN,
                        help="Episodes per run (default: 100)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (default: results/metrics/)")
    parser.add_argument("--comparator-dir", type=str, default=None,
                        help="Comparator directory (default: results/metrics/)")
    return parser.parse_args()


def get_config_values(args):
    """Resolve CLI args to config values, preserving backward-compatible defaults."""
    if args.configs is not None:
        config_names = [c.strip() for c in args.configs.split(",") if c.strip()]
        configs = {k: v for k, v in ALL_ABLATION_CONFIGS.items() if k in config_names}
    else:
        configs = ALL_ABLATION_CONFIGS

    if args.grids is not None:
        grid_sizes = [int(g.strip()) for g in args.grids.split(",") if g.strip()]
    else:
        grid_sizes = DEFAULT_GRID_SIZES.copy()

    if args.seeds is not None:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    else:
        seeds = DEFAULT_SEEDS.copy()

    max_steps_map = {}
    for g in grid_sizes:
        if g == 8:
            max_steps_map[g] = args.max_steps_grid8
        elif g == 15:
            max_steps_map[g] = args.max_steps_grid15
        elif g == 20:
            max_steps_map[g] = args.max_steps_grid20
        else:
            max_steps_map[g] = max(10, int(g * 6.25))

    episodes_per_run = args.episodes

    if args.output_dir is not None:
        # Resolve relative paths against project root
        output_dir = resolve_project_path(args.output_dir)
    else:
        output_dir = DEFAULT_OUTPUT_DIR

    if args.comparator_dir is not None:
        # Resolve relative paths against project root
        comparator_dir = resolve_project_path(args.comparator_dir)
    else:
        comparator_dir = DEFAULT_COMPARATOR_DIR

    return configs, grid_sizes, seeds, max_steps_map, episodes_per_run, output_dir, comparator_dir


def is_run_complete(agg_path: str, episodes_per_run: int) -> bool:
    if not os.path.exists(agg_path):
        return False
    try:
        with open(agg_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("status") == "valid" and data.get("num_episodes") == episodes_per_run
    except (json.JSONDecodeError, KeyError):
        return False


def run_single_config(config_name, config, grid_size, seed, max_steps_map, episodes_per_run, output_dir):
    max_steps = max_steps_map[grid_size]
    run_id = f"{config_name}_g{grid_size}_s{seed}"
    raw_filename = f"raw_{config_name}_g{grid_size}_s{seed}.json"
    agg_filename = f"agg_{config_name}_g{grid_size}_s{seed}.json"
    raw_path = os.path.join(output_dir, raw_filename)
    agg_path = os.path.join(output_dir, agg_filename)

    if is_run_complete(agg_path, episodes_per_run):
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
    for ep_id in range(episodes_per_run):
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


def load_comparator_data(comparator_path):
    if not os.path.exists(comparator_path):
        print(f"WARNING: Comparator not found at {comparator_path}")
        return None
    with open(comparator_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    full_ahm_runs = {}
    static_runs = {}
    for r in data["runs"]:
        if r["config"] == "full_ahm" and r["status"] == "valid":
            key = f"{r['grid_size']}_{r['seed']}"
            full_ahm_runs[key] = r
        if r["config"] == "static_hierarchy" and r["status"] == "valid":
            key = f"{r['grid_size']}_{r['seed']}"
            static_runs[key] = r
    return {
        "full_ahm": full_ahm_runs,
        "static_hierarchy": static_runs,
        "static_full_comparison": data.get("static_full_comparison", {}),
    }


def paired_comparison(all_runs, comparator, grid_sizes, seeds):
    print(f"\n{'='*72}")
    print("PAIRED COMPARISON: ABLATION vs FULL_AHM BASELINE")
    print(f"Comparator: {comparator}")
    print(f"{'='*72}")

    results = {"Q1": {}, "Q2": {}, "Q3": {}}

    ablation_configs = {
        "full_ahm_no_semantic": "Q1",
        "full_ahm_no_episodic": "Q2",
        "full_ahm_no_override": "Q3",
    }

    for config_name, q_label in ablation_configs.items():
        ablation_runs = {f"{r['grid_size']}_{r['seed']}": r for r in all_runs if r["config"] == config_name and r["status"] == "valid"}
        full_runs = comparator["full_ahm"]

        comparisons = []
        for grid_size in grid_sizes:
            seed_diffs = []
            for seed in seeds:
                key = f"{grid_size}_{seed}"
                a = ablation_runs.get(key)
                f = full_runs.get(key)
                if a and f:
                    delta_h20 = a["h20"] - f["h20"]
                    delta_mgar = a["mgar"] - f["mgar"]
                    seed_diffs.append({"seed": seed, "delta_h20": delta_h20, "delta_mgar": delta_mgar})
            if seed_diffs:
                mean_dh20 = sum(d["delta_h20"] for d in seed_diffs) / len(seed_diffs)
                mean_dmgar = sum(d["delta_mgar"] for d in seed_diffs) / len(seed_diffs)
                sign_h20 = sum(1 for d in seed_diffs if d["delta_h20"] > 0)
                sign_mgar = sum(1 for d in seed_diffs if d["delta_mgar"] > 0)
                comparisons.append({
                    "grid_size": grid_size,
                    "seeds": len(seed_diffs),
                    "mean_delta_h20": round(mean_dh20, 6),
                    "mean_delta_mgar": round(mean_dmgar, 6),
                    "seed_diffs": seed_diffs,
                    "h20_sign_consistency": f"{sign_h20}/{len(seed_diffs)}",
                    "mgar_sign_consistency": f"{sign_mgar}/{len(seed_diffs)}",
                })
        results[q_label] = comparisons

    for q_label, comparisons in results.items():
        config_name = {v: k for k, v in ablation_configs.items()}[q_label]
        print(f"\n--- {q_label}: {config_name} ---")
        for comp in comparisons:
            h20_str = f"mean_dH20={comp['mean_delta_h20']:+.4f}"
            mgar_str = f"mean_dMGAR={comp['mean_delta_mgar']:+.4f}"
            print(f"  g={comp['grid_size']:>2}: {h20_str} {mgar_str} (n={comp['seeds']} seeds, H20 sign={comp['h20_sign_consistency']}, MGAR sign={comp['mgar_sign_consistency']})")
            for sd in comp["seed_diffs"]:
                print(f"         s={sd['seed']}: dH20={sd['delta_h20']:+.4f} dMGAR={sd['delta_mgar']:+.4f}")

    return results


def print_q4_reference(comparator):
    print(f"\n{'='*72}")
    print("Q4 REFERENCE: FIXED PRIORITY vs DYNAMIC ARBITRATION")
    print("(from revised baseline, no new run needed)")
    print(f"{'='*72}")
    sc = comparator.get("static_full_comparison", {})
    if "comparisons" in sc:
        for comp in sc["comparisons"]:
            g = comp["grid_size"]
            s = comp["seed"]
            diff = "DIFF" if comp.get("different") else "same"
            print(f"  g={g} s={s}: static(H20={comp['static_h20']:.4f} MGAR={comp['static_mgar']:.4f}) vs full(H20={comp['full_h20']:.4f} MGAR={comp['full_mgar']:.4f}) -> {diff}")


def validate_ablation_specific_constraints(output_dir, configs, grid_sizes, seeds):
    checks = {
        "tier_restrictions_ok": True,
        "override_restriction_ok": True,
        "errors": [],
        "observed_tiers": {},
        "observed_overrides": {},
    }

    for config_name in configs:
        tiers = set()
        overrides = set()
        for grid_size in grid_sizes:
            for seed in seeds:
                raw_path = os.path.join(output_dir, f"raw_{config_name}_g{grid_size}_s{seed}.json")
                if not os.path.exists(raw_path):
                    checks["errors"].append(f"Missing raw artifact: {raw_path}")
                    continue
                with open(raw_path, "r", encoding="utf-8") as f:
                    episodes = json.load(f)
                for ep in episodes:
                    tiers.add(ep.get("retrieved_tier"))
                    overrides.add(ep.get("override_used"))
                    if config_name == "full_ahm_no_semantic" and ep.get("retrieved_tier") not in (None, "episodic"):
                        checks["errors"].append(f"{ep.get('run_id')} ep{ep.get('episode_id')}: unexpected tier {ep.get('retrieved_tier')}")
                    if config_name == "full_ahm_no_episodic" and ep.get("retrieved_tier") not in (None, "semantic"):
                        checks["errors"].append(f"{ep.get('run_id')} ep{ep.get('episode_id')}: unexpected tier {ep.get('retrieved_tier')}")
                    if config_name == "full_ahm_no_override" and ep.get("override_used") is not False:
                        checks["errors"].append(f"{ep.get('run_id')} ep{ep.get('episode_id')}: override_used={ep.get('override_used')}")
        checks["observed_tiers"][config_name] = sorted(str(t) for t in tiers)
        checks["observed_overrides"][config_name] = sorted(str(o) for o in overrides)

    checks["tier_restrictions_ok"] = not any(
        "unexpected tier" in err for err in checks["errors"]
    )
    checks["override_restriction_ok"] = not any(
        "override_used=" in err for err in checks["errors"]
    )
    return checks


def main():
    args = parse_args()
    configs, grid_sizes, seeds, max_steps_map, episodes_per_run, output_dir, comparator_dir = get_config_values(args)

    comparator_path = os.path.join(comparator_dir, "revised_baseline_summary.json")

    total_expected = len(configs) * len(grid_sizes) * len(seeds) * episodes_per_run
    total_runs_expected = len(configs) * len(grid_sizes) * len(seeds)

    # Compute planned files for dry-run reporting
    planned_files = []
    for config_name in configs:
        for grid_size in grid_sizes:
            for seed in seeds:
                planned_files.append(f"raw_{config_name}_g{grid_size}_s{seed}.json")
                planned_files.append(f"agg_{config_name}_g{grid_size}_s{seed}.json")
    planned_files.append("ablation_summary.json")

    if args.dry_run:
        print("=" * 72)
        print("Formal Ablation Run + Integrity Gate (DRY-RUN)")
        print(f"Ablation configs: {list(configs.keys())}")
        print(f"Grid sizes: {grid_sizes}")
        print(f"Seeds: {seeds}")
        print(f"Episodes/run: {episodes_per_run}")
        print(f"MAX_STEPS_MAP: {max_steps_map}")
        print(f"Expected runs: {total_runs_expected}")
        print(f"Expected episodes: {total_expected}")
        print(f"Output directory: {output_dir}")
        print(f"Comparator: {comparator_path}")
        print("=" * 72)
        print("\n*** DRY-RUN MODE ***")
        print(f"Planned runs: {total_runs_expected}")
        print(f"Planned episodes: {total_expected}")
        print(f"Planned output files: {len(planned_files)}")
        for pf in planned_files:
            print(f"  {pf}")
        print("\nDry-run complete. No episodes executed. Exiting.")
        sys.exit(0)

    # Safety checks (only for real execution)
    safety_errors = check_directory_safety(output_dir, default_output_dir=DEFAULT_OUTPUT_DIR)
    if safety_errors:
        for err in safety_errors:
            print(f"SAFETY ERROR: {err}")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    comparator = load_comparator_data(comparator_path)
    if comparator is None:
        print("FATAL: Cannot load comparator. Aborting.")
        sys.exit(1)
    print(f"Comparator loaded: {len(comparator['full_ahm'])} full_ahm + {len(comparator['static_hierarchy'])} static_hierarchy runs")

    print("=" * 72)
    print("Formal Ablation Run + Integrity Gate")
    print("(Ablation protocol, 3 ablation configs only)")
    print(f"Ablation configs: {list(configs.keys())}")
    print(f"Grid sizes: {grid_sizes}")
    print(f"Seeds: {seeds}")
    print(f"Episodes/run: {episodes_per_run}")
    print(f"MAX_STEPS_MAP: {max_steps_map}")
    print(f"Expected runs: {total_runs_expected}")
    print(f"Expected episodes: {total_expected}")
    print(f"Output directory: {output_dir}")
    print(f"Comparator: {comparator_path}")
    print("=" * 72)

    start_time = time.time()

    all_runs = []
    total_episodes = 0
    run_idx = 0

    for config_name, config in configs.items():
        for grid_size in grid_sizes:
            for seed in seeds:
                run_idx += 1
                result = run_single_config(config_name, config, grid_size, seed, max_steps_map, episodes_per_run, output_dir)
                all_runs.append(result)
                total_episodes += result["episodes"]

                label = "RESUMED" if result.get("resumed") else "DONE"
                pass_label = "PASS" if result["pass"] else "FAIL"
                print(
                    f"  [{run_idx:>2}/{total_runs_expected}] {config_name:>25} g={grid_size:>2} s={seed}: "
                    f"H5={result['h5']:.3f} H10={result['h10']:.3f} H20={result['h20']:.3f} "
                    f"MGAR={result['mgar']:.3f} mono={'Y' if result['mono'] else 'N'} "
                    f"eps={result['episodes']} {label} -> {pass_label}"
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
    ok_str = "[OK]" if ep_count_ok else "[FAIL]"
    print(f"  Episode count: {total_episodes}/{total_expected} -> {ok_str}")

    run_count_ok = len(all_runs) == total_runs_expected
    ok_str = "[OK]" if run_count_ok else "[FAIL]"
    print(f"  Run count: {len(all_runs)}/{total_runs_expected} -> {ok_str}")

    all_100 = all(r["episodes"] == episodes_per_run for r in all_runs if r["status"] == "valid")
    ok_str = "[OK]" if all_100 else "[FAIL]"
    print(f"  Each valid run 100 episodes: {ok_str}")

    all_mono = all(r["mono"] for r in all_runs if r["status"] == "valid")
    ok_str = "[OK]" if all_mono else "[FAIL]"
    print(f"  H5<=H10<=H20 all valid runs: {ok_str}")

    all_trace = all(len(r["errors"]) == 0 for r in all_runs if r["status"] == "valid")
    ok_str = "[OK]" if all_trace else "[FAIL]"
    print(f"  All traceability checks pass: {ok_str}")

    print(f"\n--- Tier/Override Integrity Checks ---")
    ablation_constraints = validate_ablation_specific_constraints(output_dir, configs, grid_sizes, seeds)
    tier_ok = ablation_constraints["tier_restrictions_ok"]
    override_ok = ablation_constraints["override_restriction_ok"]
    tier_ok_str = "[OK]" if tier_ok else "[FAIL]"
    print(f"  full_ahm_no_semantic retrieved_tier in [None, episodic]: {tier_ok_str}")
    print(f"  full_ahm_no_episodic retrieved_tier in [None, semantic]: {tier_ok_str}")
    override_ok_str = "[OK]" if override_ok else "[FAIL]"
    print(f"  full_ahm_no_override override_used always False: {override_ok_str}")
    if ablation_constraints["errors"]:
        for err in ablation_constraints["errors"][:10]:
            print(f"    ERR: {err}")
        if len(ablation_constraints["errors"]) > 10:
            print(f"    ... and {len(ablation_constraints['errors']) - 10} more errors")

    comparator_traceability_ok = (
        os.path.exists(comparator_path)
    )
    cmp_ok_str = "[OK]" if comparator_traceability_ok else "[FAIL]"
    print(f"  Comparator traceability: {cmp_ok_str}")

    print(f"\n--- Per-Config Cross-Seed Summary ---")
    for config_name in configs:
        config_runs = [r for r in all_runs if r["config"] == config_name and r["status"] == "valid"]
        if config_runs:
            avg_h5 = sum(r["h5"] for r in config_runs) / len(config_runs)
            avg_h10 = sum(r["h10"] for r in config_runs) / len(config_runs)
            avg_h20 = sum(r["h20"] for r in config_runs) / len(config_runs)
            avg_mgar = sum(r["mgar"] for r in config_runs) / len(config_runs)
            print(f"  {config_name:>25}: avg_H5={avg_h5:.4f} avg_H10={avg_h10:.4f} avg_H20={avg_h20:.4f} avg_MGAR={avg_mgar:.4f} runs={len(config_runs)}")

    print(f"\n--- Per-Config Per-Grid Cross-Seed Summary ---")
    for config_name in configs:
        for grid_size in grid_sizes:
            cg_runs = [r for r in all_runs if r["config"] == config_name and r["grid_size"] == grid_size and r["status"] == "valid"]
            if cg_runs:
                avg_h20 = sum(r["h20"] for r in cg_runs) / len(cg_runs)
                avg_mgar = sum(r["mgar"] for r in cg_runs) / len(cg_runs)
                print(f"  {config_name:>25} g={grid_size:>2}: avg_H20={avg_h20:.4f} avg_MGAR={avg_mgar:.4f} seeds={len(cg_runs)}")

    paired_results = paired_comparison(all_runs, comparator, grid_sizes, seeds)
    print_q4_reference(comparator)

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_id": "ablation",
        "description": "Formal ablation run",
        "protocol": "results/protocols/ablation.md",
        "comparator": comparator_path,
        "comparator_is_initial_baseline": False,
        "initial_baseline_not_used_as_comparator": True,
        "elapsed_seconds": round(elapsed, 1),
        "total_episodes": total_episodes,
        "expected_episodes": total_expected,
        "total_runs": len(all_runs),
        "expected_runs": total_runs_expected,
        "passed": passed,
        "failed": failed,
        "resumed": resumed,
        "configs": list(configs.keys()),
        "grid_sizes": grid_sizes,
        "seeds": seeds,
        "max_steps_map": max_steps_map,
        "episodes_per_run": episodes_per_run,
        "integrity_gate": {
            "episode_count_ok": ep_count_ok,
            "run_count_ok": run_count_ok,
            "all_100_eps": all_100,
            "all_monotonicity": all_mono,
            "all_traceability": all_trace,
            "tier_restrictions_ok": tier_ok,
            "override_restriction_ok": override_ok,
            "comparator_traceability_ok": comparator_traceability_ok,
            "observed_tiers": ablation_constraints["observed_tiers"],
            "observed_overrides": ablation_constraints["observed_overrides"],
        },
        "paired_comparison": paired_results,
        "q4_static_full_reference": comparator.get("static_full_comparison", {}),
        "runs": all_runs,
    }

    summary_path = os.path.join(output_dir, "ablation_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nOutput directory: {output_dir}")
    print(f"Summary: {summary_path}")

    gate_pass = ep_count_ok and run_count_ok and all_100 and all_mono and all_trace and tier_ok and override_ok and comparator_traceability_ok and failed == 0

    if gate_pass:
        print(f"\n*** INTEGRITY GATE PASSED - ABLATION COMPLETE ***")
    else:
        print(f"\n*** INTEGRITY GATE FAILED - DO NOT PROCEED ***")
        sys.exit(1)


if __name__ == "__main__":
    main()
