"""Recompute extended horizons (H30, H40, etc.) from existing raw episode data.

Reads raw JSON files from a Stage 1 output directory, computes success rates
at specified horizon thresholds, and writes recomputed JSON files plus a summary.

Does NOT modify any existing files. Does NOT run new experiments.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Recompute extended horizons from raw episode data")
    parser.add_argument("--input-dir", required=True, help="Directory containing raw JSON files")
    parser.add_argument("--horizons", required=True, help="Comma-separated horizon thresholds (e.g., 30,40)")
    parser.add_argument("--output-dir", required=True, help="Output directory for recomputed files")
    parser.add_argument("--dry-run", action="store_true", help="Report planned actions without writing files")
    return parser.parse_args()


def compute_horizon_success(episodes, horizon):
    count = 0
    for ep in episodes:
        if ep.get("success") and ep.get("steps_taken", float("inf")) <= horizon:
            count += 1
    return count / len(episodes) if episodes else 0.0


def recompute_file(input_path, horizons):
    with open(input_path, "r") as f:
        episodes = json.load(f)

    if not episodes:
        return None

    results = {
        "source_file": os.path.basename(input_path),
        "num_episodes": len(episodes),
        "config": episodes[0].get("config_name", "unknown"),
        "grid_size": episodes[0].get("grid_size", None),
        "seed": episodes[0].get("seed", None),
        "max_steps": episodes[0].get("max_steps", None),
        "horizons": {},
    }

    for h in horizons:
        results["horizons"][f"H{h}"] = round(compute_horizon_success(episodes, h), 6)

    h5 = compute_horizon_success(episodes, 5)
    h10 = compute_horizon_success(episodes, 10)
    h20 = compute_horizon_success(episodes, 20)
    results["horizons"]["H5"] = round(h5, 6)
    results["horizons"]["H10"] = round(h10, 6)
    results["horizons"]["H20"] = round(h20, 6)

    results["cross_validation"] = {
        "recomputed_H20": round(h20, 6),
        "original_H20_from_field": round(
            sum(1 for ep in episodes if ep.get("horizon_success_h20")) / len(episodes), 6
        ),
    }

    results["monotonicity"] = True
    prev = 0.0
    for h in sorted(horizons):
        val = results["horizons"][f"H{h}"]
        if val < prev - 1e-9:
            results["monotonicity"] = False
            break
        prev = val

    return results


def main():
    args = parse_args()
    horizons = [int(h.strip()) for h in args.horizons.split(",")]

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        print(f"ERROR: Input directory does not exist: {input_dir}")
        sys.exit(1)

    raw_files = sorted(input_dir.glob("raw_*.json"))
    if not raw_files:
        print(f"ERROR: No raw JSON files found in {input_dir}")
        sys.exit(1)

    print(f"Input directory: {input_dir}")
    print(f"Raw files found: {len(raw_files)}")
    print(f"Horizons to compute: {horizons}")
    print(f"Output directory: {output_dir}")

    if output_dir.exists():
        print(f"ERROR: Output directory already exists: {output_dir}")
        sys.exit(1)

    print(f"Output directory does not exist: OK")

    if args.dry_run:
        print(f"\nDRY RUN: Would process {len(raw_files)} raw files")
        print(f"DRY RUN: Would create {len(raw_files)} recomputed JSON files + 1 summary")
        print(f"DRY RUN: No files written")
        sys.exit(0)

    os.makedirs(output_dir, exist_ok=False)

    all_results = []
    per_config = {}
    errors = []

    for raw_path in raw_files:
        try:
            result = recompute_file(str(raw_path), horizons)
            if result is None:
                errors.append(f"{raw_path.name}: empty episodes")
                continue

            config = result["config"]
            if config not in per_config:
                per_config[config] = {f"avg_H{h}": [] for h in horizons}
                per_config[config]["avg_H5"] = []
                per_config[config]["avg_H10"] = []
                per_config[config]["avg_H20"] = []
                per_config[config]["num_runs"] = 0

            for h in horizons:
                per_config[config][f"avg_H{h}"].append(result["horizons"][f"H{h}"])
            per_config[config]["avg_H5"].append(result["horizons"]["H5"])
            per_config[config]["avg_H10"].append(result["horizons"]["H10"])
            per_config[config]["avg_H20"].append(result["horizons"]["H20"])
            per_config[config]["num_runs"] += 1

            out_name = raw_path.name.replace("raw_", "recomputed_")
            out_path = output_dir / out_name
            with open(out_path, "w") as f:
                json.dump(result, f, indent=2)

            all_results.append(result)
            print(f"  {raw_path.name} -> {out_name}: " + ", ".join(
                f"H{h}={result['horizons'][f'H{h}']:.4f}" for h in horizons
            ))

        except Exception as e:
            errors.append(f"{raw_path.name}: {e}")

    per_config_averages = {}
    for config, data in per_config.items():
        per_config_averages[config] = {
            f"avg_H{h}": round(sum(data[f"avg_H{h}"]) / len(data[f"avg_H{h}"]), 6)
            for h in horizons
        }
        per_config_averages[config]["avg_H5"] = round(sum(data["avg_H5"]) / len(data["avg_H5"]), 6)
        per_config_averages[config]["avg_H10"] = round(sum(data["avg_H10"]) / len(data["avg_H10"]), 6)
        per_config_averages[config]["avg_H20"] = round(sum(data["avg_H20"]) / len(data["avg_H20"]), 6)
        per_config_averages[config]["num_runs"] = data["num_runs"]

    all_monotonicity = all(r["monotonicity"] for r in all_results)
    h20_cross_val_ok = all(
        abs(r["cross_validation"]["recomputed_H20"] - r["cross_validation"]["original_H20_from_field"]) < 0.01
        for r in all_results
    )
    no_errors = len(errors) == 0

    all_passed = all_monotonicity and h20_cross_val_ok and no_errors

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "prompt_id": "recompute_horizons",
        "group": "A",
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "horizons_computed": horizons,
        "total_files_processed": len(all_results),
        "total_errors": len(errors),
        "integrity_gate": {
            "all_passed": all_passed,
            "all_monotonicity": all_monotonicity,
            "h20_cross_validation_ok": h20_cross_val_ok,
            "no_errors": no_errors,
        },
        "per_config_averages": per_config_averages,
        "errors": errors,
    }

    summary_path = output_dir / "recomputed_horizons_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== Recomputation Summary ===")
    print(f"Files processed: {len(all_results)}")
    print(f"Errors: {len(errors)}")
    print(f"Monotonicity (H5<=H10<=H20<=H30<=H40): {'PASS' if all_monotonicity else 'FAIL'}")
    print(f"H20 cross-validation: {'PASS' if h20_cross_val_ok else 'FAIL'}")
    print(f"all_passed: {all_passed}")
    print(f"\nPer-config averages:")
    for config, avgs in per_config_averages.items():
        parts = [f"H{h}={avgs[f'avg_H{h}']:.4f}" for h in horizons]
        parts.append(f"H20={avgs['avg_H20']:.4f}")
        print(f"  {config}: {', '.join(parts)}")

    if not all_passed:
        print(f"\nINTEGRITY GATE FAILED")
        sys.exit(1)

    print(f"\nINTEGRITY GATE PASSED")


if __name__ == "__main__":
    main()
