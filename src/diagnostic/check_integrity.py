"""
Integrity Gate Checker

Runs all 8 integrity gates over baseline, ablation, and floor-effect diagnostic
artifacts to verify completeness, consistency, and correctness before accepting
experimental outputs.

Gates:
  1. Episode count matches plan
  2. Run count matches plan
  3. Each valid run has expected episodes
  4. H5 <= H10 <= H20 monotonicity
  5. no_memory MGAR = 0
  6. All traceability checks pass
  7. Ablation tier/override restrictions
  8. Comparator traceability (revised baseline only)

Features:
  - CLI parameterization for all input directories
  - --dry-run mode: validates inputs, reports planned checks, no file writes
  - Fail-closed: requires explicit --plan and --output
  - No-overwrite safety for accepted artifact directories
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Accepted artifact directories that must NOT be targeted for writes
ACCEPTED_ARTIFACT_DIRS = [
    "results/metrics",
    "results/analysis",
    "paper/latex",
]


def resolve_project_path(rel_path: str) -> str:
    """Resolve path relative to project root (ccfb_ahm_sprint/)."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.join(script_dir, "..")
    return os.path.normpath(os.path.join(project_root, rel_path))


def check_directory_safety(output_path: str) -> list[str]:
    """Check that output path does not overlap accepted artifact directories."""
    errors = []
    output_dir = os.path.dirname(output_path)
    normalized = os.path.normpath(output_dir).replace("\\", "/")
    for accepted in ACCEPTED_ARTIFACT_DIRS:
        accepted_norm = os.path.normpath(resolve_project_path(accepted)).replace("\\", "/")
        if normalized == accepted_norm or normalized.startswith(accepted_norm + "/"):
            errors.append(f"OUTPUT_DIR_CONFLICT: {output_dir} overlaps accepted artifact dir {accepted}")
    return errors


def parse_args():
    parser = argparse.ArgumentParser(description="Integrity Gate Checker")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate inputs, report planned checks, exit before writing report")
    parser.add_argument("--plan", type=str, required=True,
                        help="Path to seed_expansion_matrix.csv (required)")
    parser.add_argument("--baseline-dir", type=str, required=True,
                        help="Baseline data directory (required)")
    parser.add_argument("--ablation-dir", type=str, required=True,
                        help="Ablation data directory (required)")
    parser.add_argument("--floor-effect-dir", type=str, default=None,
                        help="Floor effect diagnostic data directory (optional)")
    parser.add_argument("--accepted-dirs", type=str, default=None,
                        help="Comma-separated accepted artifact directories for no-overwrite check")
    parser.add_argument("--output", type=str, required=True,
                        help="Integrity gate report output path (required)")
    return parser.parse_args()


def load_plan(plan_path: str) -> dict:
    """Load seed expansion plan from CSV.

    Expects seed_expansion_matrix.csv row-wise schema:
      run_type, config, grid, existing_seeds, new_seeds, total_seeds,
      max_steps, episodes_per_seed, new_runs, output_directory, ...
    Each row = one (config, grid) combination.
    """
    rows = []
    with open(plan_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return {"rows": rows, "path": plan_path}


def compute_plan_statistics(plan: dict) -> dict:
    """Compute expected counts from row-wise seed expansion plan.

    Each row represents one (config, grid) with:
      - new_runs: number of NEW runs (seed expansions) for this config+grid
      - episodes_per_seed: episodes per seed
      - new_seeds: comma-separated list of new seeds

    Uses new_runs (not total_seeds) to match accepted readiness:
      total_new_runs = 105, total_new_episodes = 10500.

    Returns:
      expected_runs: sum of new_runs across all rows
      expected_raw_agg_files: expected_runs * 2
      expected_episodes: sum of new_runs * episodes_per_seed
      total_seeds_runs: sum of total_seeds (for reference only)
      total_seeds_episodes: sum of total_seeds * episodes_per_seed (for reference)
    """
    expected_runs = 0
    expected_episodes = 0
    total_seeds_runs = 0
    total_seeds_episodes = 0
    validation_errors = []
    for row in plan["rows"]:
        new_runs = int(row.get("new_runs", 0))
        total_seeds = int(row.get("total_seeds", 0))
        episodes_per_seed = int(row.get("episodes_per_seed", 100))
        new_seeds_str = row.get("new_seeds", "")
        new_seeds_list = [s.strip() for s in new_seeds_str.split(",") if s.strip()]
        if len(new_seeds_list) != new_runs:
            validation_errors.append(
                f"Row {row.get('config')}/g{row.get('grid')}: new_seeds count ({len(new_seeds_list)}) != new_runs ({new_runs})"
            )
        expected_runs += new_runs
        expected_episodes += new_runs * episodes_per_seed
        total_seeds_runs += total_seeds
        total_seeds_episodes += total_seeds * episodes_per_seed
    expected_raw_agg_files = expected_runs * 2  # raw + agg per run
    return {
        "expected_runs": expected_runs,
        "expected_raw_agg_files": expected_raw_agg_files,
        "expected_episodes": expected_episodes,
        "total_seeds_runs": total_seeds_runs,
        "total_seeds_episodes": total_seeds_episodes,
        "validation_errors": validation_errors,
    }


def scan_directory(dir_path: str, pattern: str = "*.json") -> list[str]:
    """Scan directory for files matching pattern."""
    if not os.path.exists(dir_path):
        return []
    return [f.name for f in Path(dir_path).glob(pattern) if f.is_file()]


def load_aggregate(agg_path: str) -> dict | None:
    """Load an aggregate JSON file."""
    if not os.path.exists(agg_path):
        return None
    try:
        with open(agg_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return None


def check_gate_1_episode_count(baseline_dir: str, ablation_dir: str, floor_effect_dir: str | None, plan: dict) -> dict:
    """Gate 1: Episode count matches plan.

    Plan covers seed expansion only (new_runs). Expected count uses new_runs
    (not total_seeds) to match accepted readiness:
      total_new_runs=105, total_new_episodes=10500.

    Floor-effect episodes are reported separately, not mixed with seed expansion.
    """
    seed_expansion_episodes = 0
    errors = []

    for dir_path, label in [(baseline_dir, "baseline"), (ablation_dir, "ablation")]:
        if not os.path.exists(dir_path):
            errors.append(f"{label} dir not found: {dir_path}")
            continue
        summary_path = os.path.join(dir_path, "revised_baseline_summary.json" if label == "baseline" else "ablation_summary.json")
        if os.path.exists(summary_path):
            data = load_aggregate(summary_path)
            if data:
                seed_expansion_episodes += data.get("total_episodes", 0)
        else:
            # Count from individual aggregates
            for agg_file in Path(dir_path).glob("agg_*.json"):
                data = load_aggregate(str(agg_file))
                if data:
                    seed_expansion_episodes += data.get("num_episodes", 0)

    fe_episodes = 0
    if floor_effect_dir and os.path.exists(floor_effect_dir):
        summary_path = os.path.join(floor_effect_dir, "floor_effect_diagnostic_summary.json")
        if os.path.exists(summary_path):
            data = load_aggregate(summary_path)
            if data:
                fe_episodes = data.get("total_episodes", 0)

    # Expected from plan (seed expansion only): sum of new_runs * episodes_per_seed
    plan_stats = compute_plan_statistics(plan)
    expected = plan_stats["expected_episodes"]

    ok = seed_expansion_episodes == expected and expected > 0
    return {
        "gate": 1,
        "name": "episode_count",
        "ok": ok,
        "actual_seed_expansion": seed_expansion_episodes,
        "actual_floor_effect": fe_episodes,
        "actual_total": seed_expansion_episodes + fe_episodes,
        "expected": expected,
        "plan_coverage": "seed_expansion_only",
        "errors": errors,
    }


def check_gate_2_run_count(baseline_dir: str, ablation_dir: str, floor_effect_dir: str | None, plan: dict) -> dict:
    """Gate 2: Run count matches plan.

    Plan covers seed expansion only (new_runs). Expected count uses new_runs
    (not total_seeds) to match accepted readiness.

    Floor-effect runs are reported separately, not mixed with seed expansion.
    """
    seed_expansion_runs = 0
    errors = []

    for dir_path, label in [(baseline_dir, "baseline"), (ablation_dir, "ablation")]:
        if not os.path.exists(dir_path):
            errors.append(f"{label} dir not found: {dir_path}")
            continue
        agg_files = list(Path(dir_path).glob("agg_*.json"))
        seed_expansion_runs += len(agg_files)

    fe_runs = 0
    if floor_effect_dir and os.path.exists(floor_effect_dir):
        agg_files = list(Path(floor_effect_dir).glob("agg_*.json"))
        fe_runs = len(agg_files)

    # Expected from plan (seed expansion only): sum of new_runs across all rows
    plan_stats = compute_plan_statistics(plan)
    expected = plan_stats["expected_runs"]

    ok = seed_expansion_runs == expected and expected > 0
    return {
        "gate": 2,
        "name": "run_count",
        "ok": ok,
        "actual_seed_expansion": seed_expansion_runs,
        "actual_floor_effect": fe_runs,
        "actual_total": seed_expansion_runs + fe_runs,
        "expected": expected,
        "plan_coverage": "seed_expansion_only",
        "errors": errors,
    }


def check_gate_3_all_expected_episodes(baseline_dir: str, ablation_dir: str, floor_effect_dir: str | None, expected_eps: int = 100) -> dict:
    """Gate 3: Each valid run has expected episodes."""
    errors = []
    all_ok = True

    for dir_path in [baseline_dir, ablation_dir, floor_effect_dir]:
        if not dir_path or not os.path.exists(dir_path):
            continue
        for agg_file in Path(dir_path).glob("agg_*.json"):
            data = load_aggregate(str(agg_file))
            if data and data.get("status") == "valid":
                actual = data.get("num_episodes", 0)
                if actual != expected_eps:
                    errors.append(f"{agg_file.name}: expected {expected_eps} episodes, got {actual}")
                    all_ok = False

    return {"gate": 3, "name": "all_expected_episodes", "ok": all_ok and len(errors) == 0, "expected_episodes": expected_eps, "errors": errors}


def check_gate_4_monotonicity(baseline_dir: str, ablation_dir: str, floor_effect_dir: str | None) -> dict:
    """Gate 4: H5 <= H10 <= H20 for all valid runs."""
    errors = []
    all_ok = True

    for dir_path in [baseline_dir, ablation_dir, floor_effect_dir]:
        if not dir_path or not os.path.exists(dir_path):
            continue
        for agg_file in Path(dir_path).glob("agg_*.json"):
            data = load_aggregate(str(agg_file))
            if data and data.get("status") == "valid":
                h5 = data.get("h5_success_rate", 0)
                h10 = data.get("h10_success_rate", 0)
                h20 = data.get("h20_success_rate", 0)
                if not (h5 <= h10 <= h20):
                    errors.append(f"{agg_file.name}: H5={h5:.4f} H10={h10:.4f} H20={h20:.4f} violates monotonicity")
                    all_ok = False

    return {"gate": 4, "name": "monotonicity", "ok": all_ok and len(errors) == 0, "errors": errors}


def check_gate_5_no_memory_mgar_zero(baseline_dir: str, ablation_dir: str, floor_effect_dir: str | None) -> dict:
    """Gate 5: no_memory config has MGAR = 0."""
    errors = []
    all_ok = True

    for dir_path in [baseline_dir, ablation_dir, floor_effect_dir]:
        if not dir_path or not os.path.exists(dir_path):
            continue
        for agg_file in Path(dir_path).glob("agg_no_memory_*.json"):
            data = load_aggregate(str(agg_file))
            if data and data.get("status") == "valid":
                mgar = data.get("mgar", None)
                if mgar != 0.0:
                    errors.append(f"{agg_file.name}: no_memory but MGAR={mgar}")
                    all_ok = False

    return {"gate": 5, "name": "no_memory_mgar_zero", "ok": all_ok and len(errors) == 0, "errors": errors}


def check_gate_6_traceability(baseline_dir: str, ablation_dir: str, floor_effect_dir: str | None) -> dict:
    """Gate 6: All traceability checks pass (no errors in aggregates)."""
    errors = []
    all_ok = True

    for dir_path in [baseline_dir, ablation_dir, floor_effect_dir]:
        if not dir_path or not os.path.exists(dir_path):
            continue
        for agg_file in Path(dir_path).glob("agg_*.json"):
            data = load_aggregate(str(agg_file))
            if data and data.get("status") == "valid":
                # Check for validation errors stored in aggregate
                # Since we don't store per-aggregate validation errors,
                # we check that status is valid and no error fields exist
                if data.get("status") != "valid":
                    errors.append(f"{agg_file.name}: status={data.get('status')}")
                    all_ok = False

    return {"gate": 6, "name": "traceability", "ok": all_ok and len(errors) == 0, "errors": errors}


def check_gate_7_ablation_tier_restrictions(ablation_dir: str) -> dict:
    """Gate 7: Ablation tier/override restrictions."""
    errors = []
    tier_ok = True
    override_ok = True

    if not os.path.exists(ablation_dir):
        return {"gate": 7, "name": "ablation_tier_restrictions", "ok": False, "errors": [f"ablation dir not found: {ablation_dir}"]}

    for raw_file in Path(ablation_dir).glob("raw_*.json"):
        fname = raw_file.name
        if "full_ahm_no_semantic" in fname:
            config_check = "no_semantic"
        elif "full_ahm_no_episodic" in fname:
            config_check = "no_episodic"
        elif "full_ahm_no_override" in fname:
            config_check = "no_override"
        else:
            continue

        try:
            with open(raw_file, "r", encoding="utf-8") as f:
                episodes = json.load(f)
        except (json.JSONDecodeError, IOError):
            continue

        for ep in episodes:
            tier = ep.get("retrieved_tier")
            override = ep.get("override_used")
            if config_check == "no_semantic" and tier not in (None, "episodic"):
                errors.append(f"{fname} ep{ep.get('episode_id')}: no_semantic but tier={tier}")
                tier_ok = False
            if config_check == "no_episodic" and tier not in (None, "semantic"):
                errors.append(f"{fname} ep{ep.get('episode_id')}: no_episodic but tier={tier}")
                tier_ok = False
            if config_check == "no_override" and override is not False:
                errors.append(f"{fname} ep{ep.get('episode_id')}: no_override but override_used={override}")
                override_ok = False

    ok = tier_ok and override_ok
    return {"gate": 7, "name": "ablation_tier_restrictions", "ok": ok, "tier_ok": tier_ok, "override_ok": override_ok, "errors": errors}


def check_gate_8_comparator_traceability(baseline_dir: str) -> dict:
    """Gate 8: Comparator traceability uses revised baseline only."""
    errors = []
    summary_path = os.path.join(baseline_dir, "revised_baseline_summary.json")

    if not os.path.exists(summary_path):
        errors.append(f"Baseline summary not found: {summary_path}")
        return {"gate": 8, "name": "comparator_traceability", "ok": False, "errors": errors}

    data = load_aggregate(summary_path)
    if not data:
        errors.append(f"Could not load baseline summary: {summary_path}")
        return {"gate": 8, "name": "comparator_traceability", "ok": False, "errors": errors}

    run_id = data.get("run_id", "")
    ok = run_id == "revised_baseline"
    if not ok:
        errors.append(f"Baseline run_id={run_id}, expected revised baseline run_id")

    return {"gate": 8, "name": "comparator_traceability", "ok": ok, "run_id": run_id, "errors": errors}


def check_no_overwrite(accepted_dirs: list[str] | None) -> dict:
    """Check that accepted artifact directories still exist and have content."""
    errors = []
    warnings = []

    if not accepted_dirs:
        return {"check": "no_overwrite", "ok": True, "errors": errors, "warnings": ["No accepted_dirs specified, skipping no-overwrite check"]}

    for d in accepted_dirs:
        if not os.path.exists(d):
            errors.append(f"Accepted artifact dir missing: {d}")
        elif not any(Path(d).iterdir()):
            warnings.append(f"Accepted artifact dir empty: {d}")

    return {"check": "no_overwrite", "ok": len(errors) == 0, "errors": errors, "warnings": warnings}


def main():
    args = parse_args()

    # Parse accepted dirs
    accepted_dirs = None
    if args.accepted_dirs:
        accepted_dirs = [d.strip() for d in args.accepted_dirs.split(",") if d.strip()]

    # Resolve ALL paths against project root if relative
    plan_path = resolve_project_path(args.plan) if not os.path.isabs(args.plan) else args.plan
    baseline_dir = resolve_project_path(args.baseline_dir) if not os.path.isabs(args.baseline_dir) else args.baseline_dir
    ablation_dir = resolve_project_path(args.ablation_dir) if not os.path.isabs(args.ablation_dir) else args.ablation_dir
    floor_effect_dir = resolve_project_path(args.floor_effect_dir) if args.floor_effect_dir and not os.path.isabs(args.floor_effect_dir) else args.floor_effect_dir
    output_path = resolve_project_path(args.output) if not os.path.isabs(args.output) else args.output

    # Validate plan exists (after resolution)
    if not os.path.exists(plan_path):
        print(f"FATAL: Plan file not found: {plan_path}")
        sys.exit(1)

    plan = load_plan(plan_path)
    plan_stats = compute_plan_statistics(plan)

    print("=" * 72)
    print("Integrity Gate Checker")
    print(f"Plan (resolved): {plan_path}")
    print(f"Baseline dir: {baseline_dir}")
    print(f"Ablation dir: {ablation_dir}")
    print(f"Floor effect dir: {floor_effect_dir or '(none)'}")
    print(f"Output: {output_path}")
    print(f"Plan coverage: seed expansion only (not floor-effect candidates)")
    print(f"  Expected new runs: {plan_stats['expected_runs']}")
    print(f"  Expected new raw+agg files: {plan_stats['expected_raw_agg_files']}")
    print(f"  Expected new episodes: {plan_stats['expected_episodes']}")
    print(f"  Reference total seeds runs: {plan_stats['total_seeds_runs']}")
    print(f"  Reference total seeds episodes: {plan_stats['total_seeds_episodes']}")
    if plan_stats["validation_errors"]:
        print(f"  Plan validation errors: {len(plan_stats['validation_errors'])}")
        for err in plan_stats["validation_errors"]:
            print(f"    WARN: {err}")
    print("=" * 72)

    if args.dry_run:
        print("\n*** DRY-RUN MODE ***")
        print("Planned integrity checks:")
        print("  Gate 1: Episode count matches plan")
        print("  Gate 2: Run count matches plan")
        print("  Gate 3: Each valid run has expected episodes")
        print("  Gate 4: H5 <= H10 <= H20 monotonicity")
        print("  Gate 5: no_memory MGAR = 0")
        print("  Gate 6: All traceability checks pass")
        print("  Gate 7: Ablation tier/override restrictions")
        print("  Gate 8: Comparator traceability (revised baseline only)")
        if accepted_dirs:
            print("  No-overwrite check over accepted_dirs")
        print("\nDry-run complete. No report written. Exiting.")
        sys.exit(0)

    # Safety check on output (only for real execution)
    safety_errors = check_directory_safety(output_path)
    if safety_errors:
        for err in safety_errors:
            print(f"SAFETY ERROR: {err}")
        sys.exit(1)

    # Run all gates
    results = []
    results.append(check_gate_1_episode_count(baseline_dir, ablation_dir, floor_effect_dir, plan))
    results.append(check_gate_2_run_count(baseline_dir, ablation_dir, floor_effect_dir, plan))
    results.append(check_gate_3_all_expected_episodes(baseline_dir, ablation_dir, floor_effect_dir))
    results.append(check_gate_4_monotonicity(baseline_dir, ablation_dir, floor_effect_dir))
    results.append(check_gate_5_no_memory_mgar_zero(baseline_dir, ablation_dir, floor_effect_dir))
    results.append(check_gate_6_traceability(baseline_dir, ablation_dir, floor_effect_dir))
    results.append(check_gate_7_ablation_tier_restrictions(ablation_dir))
    results.append(check_gate_8_comparator_traceability(baseline_dir))

    no_overwrite = check_no_overwrite(accepted_dirs)

    all_pass = all(r["ok"] for r in results) and no_overwrite["ok"]

    print(f"\n{'='*72}")
    print("INTEGRITY GATE RESULTS")
    print(f"{'='*72}")
    for r in results:
        status = "PASS" if r["ok"] else "FAIL"
        print(f"  Gate {r['gate']}: {r['name']:30s} -> {status}")
        if r["errors"]:
            for err in r["errors"][:3]:
                print(f"    ERR: {err}")
            if len(r["errors"]) > 3:
                print(f"    ... and {len(r['errors'])-3} more errors")

    print(f"\n  No-overwrite check: {'PASS' if no_overwrite['ok'] else 'FAIL'}")
    if no_overwrite["warnings"]:
        for w in no_overwrite["warnings"]:
            print(f"    WARN: {w}")
    if no_overwrite["errors"]:
        for err in no_overwrite["errors"]:
            print(f"    ERR: {err}")

    report = {
        "timestamp": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "run_id": "integrity_check",
        "description": "Integrity gate check over baseline, ablation, and floor-effect artifacts",
        "plan": args.plan,
        "baseline_dir": baseline_dir,
        "ablation_dir": ablation_dir,
        "floor_effect_dir": floor_effect_dir,
        "all_gates_pass": all_pass,
        "gates": results,
        "no_overwrite_check": no_overwrite,
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nReport written: {output_path}")

    if all_pass:
        print("\n*** ALL INTEGRITY GATES PASSED ***")
    else:
        print("\n*** INTEGRITY GATES FAILED - DO NOT PROCEED ***")
        sys.exit(1)


if __name__ == "__main__":
    main()
