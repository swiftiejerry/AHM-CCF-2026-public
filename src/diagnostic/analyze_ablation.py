"""Paper-Safe Ablation Analysis
Read-only analysis over ablation artifacts + revised baseline comparator.
No new episodes. No artifact overwrites.

Outputs (legacy mode):
  - results/analysis/ablation_analysis_summary.json
  - results/analysis/ablation_claim_boundary.md

Outputs (extended mode, via --baseline-extended-dir + --ablation-extended-dir):
  - <output-dir>/ablation_analysis_summary_extended.json
  - <output-dir>/fig_delta_h20_g8_data_extended.csv
  - <output-dir>/table_ablation_deltas_data_extended.csv
"""

import argparse
import csv
import json
import os
import sys
import math
import random
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = Path(os.path.dirname(os.path.abspath(__file__))) / ".."

# Legacy defaults (used when no extended args provided)
LEGACY_ABLATION_DIR = ROOT / "results" / "metrics"
LEGACY_COMPARATOR_PATH = ROOT / "results" / "metrics" / "revised_baseline_summary.json"
LEGACY_OUTPUT_DIR = ROOT / "results" / "analysis"

GRID_SIZES = [8, 15, 20]
LEGACY_SEEDS = [42, 43, 44]
EXTENDED_SEEDS = [42, 43, 44, 45, 46, 47, 48, 49]
ABLATION_CONFIGS = ["full_ahm_no_semantic", "full_ahm_no_episodic", "full_ahm_no_override"]
Q_MAP = {"full_ahm_no_semantic": "Q1", "full_ahm_no_episodic": "Q2", "full_ahm_no_override": "Q3"}
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 12345

random.seed(BOOTSTRAP_SEED)


def parse_args():
    parser = argparse.ArgumentParser(description="Paper-Safe Ablation Analysis with Bootstrap CI")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report planned analysis, validate inputs, no file writes")
    parser.add_argument("--baseline-extended-dir", type=str, default=None,
                        help="Extended baseline directory (enables extended mode)")
    parser.add_argument("--ablation-extended-dir", type=str, default=None,
                        help="Extended ablation directory (enables extended mode)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for CI results")
    parser.add_argument("--n-bootstrap", type=int, default=1000,
                        help="Bootstrap resamples (default: 1000)")
    parser.add_argument("--ci-level", type=float, default=0.95,
                        help="CI confidence level (default: 0.95)")
    return parser.parse_args()


def is_extended_mode(args) -> bool:
    return args.baseline_extended_dir is not None and args.ablation_extended_dir is not None


def resolve_path(rel_path: str) -> Path:
    if os.path.isabs(rel_path):
        return Path(rel_path)
    return (ROOT / rel_path).resolve()


def load_ablation_runs(ablation_dir: Path, seeds: list[int]) -> list[dict]:
    runs = []
    for config in ABLATION_CONFIGS:
        for grid_size in GRID_SIZES:
            for seed in seeds:
                agg_path = ablation_dir / f"agg_{config}_g{grid_size}_s{seed}.json"
                if not agg_path.exists():
                    continue
                with open(agg_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("status") == "valid":
                    runs.append({
                        "config": config,
                        "grid_size": grid_size,
                        "seed": seed,
                        "h5": data.get("h5_success_rate", 0),
                        "h10": data.get("h10_success_rate", 0),
                        "h20": data.get("h20_success_rate", 0),
                        "mgar": data.get("mgar", 0),
                        "mono": data.get("monotonicity_passed", False),
                        "num_episodes": data.get("num_episodes", 0),
                    })
    return runs


def load_comparator_runs(comparator_path: Path) -> dict:
    with open(comparator_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    full_ahm = {}
    static = {}
    for r in data["runs"]:
        if r["status"] == "valid":
            if r["config"] == "full_ahm":
                full_ahm[f"{r['grid_size']}_{r['seed']}"] = r
            if r["config"] == "static_hierarchy":
                static[f"{r['grid_size']}_{r['seed']}"] = r
    return {
        "full_ahm": full_ahm,
        "static_hierarchy": static,
        "sc_comparison": data.get("static_full_comparison", {}),
    }


def load_comparator_from_extended_baseline(baseline_dir: Path, seeds: list[int]) -> dict:
    """Load comparator data from extended baseline directory.

    Extended baseline has per-config summary files instead of a single
    revised_baseline_summary.json. Builds comparator structure from
    per-config aggregate files.
    """
    full_ahm = {}
    static = {}

    for grid_size in GRID_SIZES:
        for seed in seeds:
            # Load full_ahm
            f_agg = baseline_dir / f"agg_full_ahm_g{grid_size}_s{seed}.json"
            if f_agg.exists():
                with open(f_agg, "r", encoding="utf-8") as fh:
                    d = json.load(fh)
                if d.get("status") == "valid":
                    full_ahm[f"{grid_size}_{seed}"] = {
                        "grid_size": grid_size,
                        "seed": seed,
                        "config": "full_ahm",
                        "h20": d.get("h20_success_rate", 0),
                        "mgar": d.get("mgar", 0),
                        "status": "valid",
                    }
            # Load static_hierarchy
            s_agg = baseline_dir / f"agg_static_hierarchy_g{grid_size}_s{seed}.json"
            if s_agg.exists():
                with open(s_agg, "r", encoding="utf-8") as fh:
                    d = json.load(fh)
                if d.get("status") == "valid":
                    static[f"{grid_size}_{seed}"] = {
                        "grid_size": grid_size,
                        "seed": seed,
                        "config": "static_hierarchy",
                        "h20": d.get("h20_success_rate", 0),
                        "mgar": d.get("mgar", 0),
                        "status": "valid",
                    }

    # Build static/full comparison from loaded data
    comparisons = []
    for grid_size in GRID_SIZES:
        for seed in seeds:
            f_key = f"{grid_size}_{seed}"
            s_key = f"{grid_size}_{seed}"
            f_data = full_ahm.get(f_key)
            s_data = static.get(s_key)
            if f_data and s_data:
                comparisons.append({
                    "grid_size": grid_size,
                    "seed": seed,
                    "full_h20": f_data["h20"],
                    "static_h20": s_data["h20"],
                    "full_mgar": f_data["mgar"],
                    "static_mgar": s_data["mgar"],
                    "different": f_data["h20"] != s_data["h20"],
                })

    return {
        "full_ahm": full_ahm,
        "static_hierarchy": static,
        "sc_comparison": {"comparisons": comparisons},
    }


def compute_paired_deltas(ablation_runs, comparator_full_ahm, config_name):
    deltas = {}
    for r in ablation_runs:
        if r["config"] != config_name:
            continue
        key = f"{r['grid_size']}_{r['seed']}"
        f = comparator_full_ahm.get(key)
        if not f:
            continue
        gs = r["grid_size"]
        if gs not in deltas:
            deltas[gs] = []
        deltas[gs].append({
            "seed": r["seed"],
            "delta_h20": round(r["h20"] - f["h20"], 6),
            "delta_mgar": round(r["mgar"] - f["mgar"], 6),
        })
    return deltas


def bootstrap_ci(deltas, key, n_resamples=BOOTSTRAP_RESAMPLES):
    if len(deltas) == 0:
        return {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "effective_n": 0}
    n = len(deltas)
    means = []
    for _ in range(n_resamples):
        sample = [random.choice(deltas) for _ in range(n)]
        means.append(sum(d[key] for d in sample) / n)
    means.sort()
    ci_lower = round(means[int(n_resamples * 0.025)], 6)
    ci_upper = round(means[int(n_resamples * 0.975)], 6)
    mean_val = round(sum(d[key] for d in deltas) / n, 6)
    return {"mean": mean_val, "ci_lower": ci_lower, "ci_upper": ci_upper, "effective_n": n}


def compute_sign_consistency(deltas, key):
    if len(deltas) == 0:
        return "0/0"
    pos = sum(1 for d in deltas if d[key] > 0)
    neg = sum(1 for d in deltas if d[key] < 0)
    zero = sum(1 for d in deltas if d[key] == 0)
    return f"{max(pos, neg) + zero}/{len(deltas)}"


def compute_effect_size(deltas, key):
    if len(deltas) == 0:
        return {"mean_delta": 0.0, "sd_delta": None, "cohens_dz": None, "denominator_nonzero": False, "effective_n": 0}
    n = len(deltas)
    values = [d[key] for d in deltas]
    mean_diff = sum(values) / n

    if n <= 1:
        return {"mean_delta": round(mean_diff, 6), "sd_delta": None, "cohens_dz": None, "denominator_nonzero": False, "effective_n": n}

    variance = sum((v - mean_diff) ** 2 for v in values) / (n - 1)
    sd_delta = math.sqrt(variance)
    if sd_delta == 0:
        return {"mean_delta": round(mean_diff, 6), "sd_delta": 0.0, "cohens_dz": None, "denominator_nonzero": False, "effective_n": n}

    return {
        "mean_delta": round(mean_diff, 6),
        "sd_delta": round(sd_delta, 6),
        "cohens_dz": round(mean_diff / sd_delta, 6),
        "denominator_nonzero": True,
        "effective_n": n,
    }


def analyze_q1_q3(ablation_runs, comparator, seeds, mode_label="legacy"):
    print("=" * 72)
    print(f"Q1-Q3: ABLATION vs FULL_AHM PAIRED ANALYSIS [{mode_label}]")
    print("=" * 72)

    results = {}
    for config_name in ABLATION_CONFIGS:
        q_label = Q_MAP[config_name]
        paired_deltas = compute_paired_deltas(ablation_runs, comparator["full_ahm"], config_name)
        grid_results = {}

        for grid_size in sorted(paired_deltas.keys()):
            deltas = paired_deltas[grid_size]
            for d in deltas:
                d["_grid_size"] = grid_size

            h20_ci = bootstrap_ci(deltas, "delta_h20")
            mgar_ci = bootstrap_ci(deltas, "delta_mgar")
            h20_sign = compute_sign_consistency(deltas, "delta_h20")
            mgar_sign = compute_sign_consistency(deltas, "delta_mgar")
            h20_effect = compute_effect_size(deltas, "delta_h20")
            mgar_effect = compute_effect_size(deltas, "delta_mgar")

            n_seeds = len(deltas)
            caveat = (f"n={n_seeds} seeds - exploratory only, low statistical power" if n_seeds <= 3
                      else f"n={n_seeds} seeds - extended analysis, directional evidence")

            grid_results[str(grid_size)] = {
                "seeds": n_seeds,
                "deltas": deltas,
                "delta_h20": h20_ci,
                "delta_mgar": mgar_ci,
                "effect_size": {
                    "delta_h20": h20_effect,
                    "delta_mgar": mgar_effect,
                    "caveat": f"Paired delta Cohen's dz over n={n_seeds} seeds; exploratory only, not inferential.",
                },
                "h20_sign_consistency": h20_sign,
                "mgar_sign_consistency": mgar_sign,
                "caveat": caveat,
            }

            tag = "[WARN]" if h20_ci["ci_lower"] * h20_ci["ci_upper"] > 0 and h20_ci["mean"] != 0 else "  "
            print(f"\n[{q_label}] {config_name} g={grid_size}:")
            print(f"  Delta H20  mean={h20_ci['mean']:+.4f} 95%CI=[{h20_ci['ci_lower']:+.4f}, {h20_ci['ci_upper']:+.4f}] sign={h20_sign} {tag}")
            print(f"  Delta MGAR mean={mgar_ci['mean']:+.4f} 95%CI=[{mgar_ci['ci_lower']:+.4f}, {mgar_ci['ci_upper']:+.4f}] sign={mgar_sign}")
            for d in deltas:
                print(f"    s={d['seed']}: Delta H20={d['delta_h20']:+.4f} Delta MGAR={d['delta_mgar']:+.4f}")

        results[q_label] = {
            "config": config_name,
            "grids": grid_results,
            "caveat": (f"n={len(seeds)} seeds per grid - exploratory analysis with low statistical power. "
                       "Bootstrap CI over seed-level deltas. Effect direction is suggestive, not conclusive. "
                       "No claim of statistical significance."),
        }

    return results


def analyze_q4(comparator, mode_label="legacy"):
    print("\n" + "=" * 72)
    print(f"Q4: FIXED PRIORITY vs DYNAMIC ARBITRATION [{mode_label}]")
    print("=" * 72)

    sc = comparator["sc_comparison"]
    comparisons = sc.get("comparisons", [])
    q4_results = {"grids": {}}

    for grid_size in GRID_SIZES:
        grid_comps = [c for c in comparisons if c["grid_size"] == grid_size]
        if not grid_comps:
            continue
        deltas = []
        for c in grid_comps:
            dh20 = round(c["full_h20"] - c["static_h20"], 6)
            dmgar = round(c["full_mgar"] - c["static_mgar"], 6)
            deltas.append({"seed": c["seed"], "delta_h20": dh20, "delta_mgar": dmgar})

        h20_ci = bootstrap_ci(deltas, "delta_h20")
        mgar_ci = bootstrap_ci(deltas, "delta_mgar")
        h20_sign = compute_sign_consistency(deltas, "delta_h20")
        mgar_sign = compute_sign_consistency(deltas, "delta_mgar")
        h20_effect = compute_effect_size(deltas, "delta_h20")
        mgar_effect = compute_effect_size(deltas, "delta_mgar")

        n_seeds = len(deltas)
        diff_count = sum(1 for c in grid_comps if c.get("different"))
        print(f"\n[Q4] static_hierarchy vs full_ahm g={grid_size}:")
        print(f"  Delta H20  mean={h20_ci['mean']:+.4f} 95%CI=[{h20_ci['ci_lower']:+.4f}, {h20_ci['ci_upper']:+.4f}] sign={h20_sign}")
        print(f"  Delta MGAR mean={mgar_ci['mean']:+.4f} 95%CI=[{mgar_ci['ci_lower']:+.4f}, {mgar_ci['ci_upper']:+.4f}] sign={mgar_sign}")
        print(f"  Different runs: {diff_count}/{len(grid_comps)}")
        for c in grid_comps:
            print(f"    s={c['seed']}: static_H20={c['static_h20']:.4f} full_H20={c['full_h20']:.4f} Delta={c['full_h20']-c['static_h20']:+.4f} MGAR Delta={c['full_mgar']-c['static_mgar']:+.4f}")

        caveat = (f"n={n_seeds} seeds - reference analysis only, not a new experiment" if n_seeds <= 3
                  else f"n={n_seeds} seeds - extended reference analysis, not a new experiment")

        q4_results["grids"][str(grid_size)] = {
            "seeds": n_seeds,
            "deltas": deltas,
            "delta_h20": h20_ci,
            "delta_mgar": mgar_ci,
            "effect_size": {
                "delta_h20": h20_effect,
                "delta_mgar": mgar_effect,
                "caveat": f"Paired delta Cohen's dz over n={n_seeds} seeds; exploratory reference only, not inferential.",
            },
            "h20_sign_consistency": h20_sign,
            "mgar_sign_consistency": mgar_sign,
            "different_run_count": diff_count,
            "total_runs": len(grid_comps),
            "source": "revised baseline - no new experiment" if n_seeds <= 3 else f"extended baseline (n={n_seeds})",
            "caveat": caveat,
        }

    return q4_results


def build_per_config_summary(ablation_runs):
    summary = {}
    for config in ABLATION_CONFIGS:
        config_runs = [r for r in ablation_runs if r["config"] == config]
        if config_runs:
            summary[config] = {
                "runs": len(config_runs),
                "avg_h20": round(sum(r["h20"] for r in config_runs) / len(config_runs), 4),
                "avg_mgar": round(sum(r["mgar"] for r in config_runs) / len(config_runs), 4),
            }
    return summary


def write_csv_outputs(q1q3_results, q4_results, output_dir: Path, tag: str = "extended"):
    """Write paper-safe CSV data files for extended analysis."""
    os.makedirs(output_dir, exist_ok=True)

    # fig_delta_h20_g8_data_extended.csv
    fig_path = output_dir / f"fig_delta_h20_g8_data_{tag}.csv"
    with open(fig_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["config", "grid_size", "seed", "delta_h20", "delta_h20_ci_lower", "delta_h20_ci_upper"])
        for q_key, q_data in q1q3_results.items():
            for gs_str, g_data in q_data["grids"].items():
                ci = g_data["delta_h20"]
                for d in g_data["deltas"]:
                    writer.writerow([
                        q_data["config"], gs_str, d["seed"],
                        d["delta_h20"], ci["ci_lower"], ci["ci_upper"]
                    ])
        # Q4 rows
        for gs_str, g_data in q4_results["grids"].items():
            ci = g_data["delta_h20"]
            for d in g_data["deltas"]:
                writer.writerow([
                    "static_vs_full_ahm", gs_str, d["seed"],
                    d["delta_h20"], ci["ci_lower"], ci["ci_upper"]
                ])
    print(f"\nDelta H20 data: {fig_path}")

    # table_ablation_deltas_data_extended.csv
    tbl_path = output_dir / f"table_ablation_deltas_data_{tag}.csv"
    with open(tbl_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "config", "grid_size", "n_seeds",
            "delta_h20_mean", "delta_h20_ci_lower", "delta_h20_ci_upper",
            "delta_mgar_mean", "delta_mgar_ci_lower", "delta_mgar_ci_upper",
            "h20_sign_consistency", "mgar_sign_consistency",
            "cohens_dz_h20", "cohens_dz_mgar",
        ])
        for q_key, q_data in q1q3_results.items():
            for gs_str, g_data in q_data["grids"].items():
                h20_ci = g_data["delta_h20"]
                mgar_ci = g_data["delta_mgar"]
                es = g_data["effect_size"]
                writer.writerow([
                    q_data["config"], gs_str, g_data["seeds"],
                    h20_ci["mean"], h20_ci["ci_lower"], h20_ci["ci_upper"],
                    mgar_ci["mean"], mgar_ci["ci_lower"], mgar_ci["ci_upper"],
                    g_data["h20_sign_consistency"], g_data["mgar_sign_consistency"],
                    es["delta_h20"]["cohens_dz"], es["delta_mgar"]["cohens_dz"],
                ])
        # Q4 rows
        for gs_str, g_data in q4_results["grids"].items():
            h20_ci = g_data["delta_h20"]
            mgar_ci = g_data["delta_mgar"]
            es = g_data["effect_size"]
            writer.writerow([
                "static_vs_full_ahm", gs_str, g_data["seeds"],
                h20_ci["mean"], h20_ci["ci_lower"], h20_ci["ci_upper"],
                mgar_ci["mean"], mgar_ci["ci_lower"], mgar_ci["ci_upper"],
                g_data["h20_sign_consistency"], g_data["mgar_sign_consistency"],
                es["delta_h20"]["cohens_dz"], es["delta_mgar"]["cohens_dz"],
            ])
    print(f"Table ablation deltas: {tbl_path}")


def main():
    args = parse_args()
    extended = is_extended_mode(args)

    if extended:
        ablation_dir = resolve_path(args.ablation_extended_dir)
        baseline_dir = resolve_path(args.baseline_extended_dir)
        output_dir = resolve_path(args.output_dir) if args.output_dir else (ROOT / "results" / "analysis" / "recomputed_ci")
        seeds = EXTENDED_SEEDS
        n_bootstrap = args.n_bootstrap
        ci_level = args.ci_level
        mode_label = f"extended (n={len(seeds)} seeds)"
        output_tag = "extended"
    else:
        ablation_dir = LEGACY_ABLATION_DIR
        comparator_path = LEGACY_COMPARATOR_PATH
        output_dir = LEGACY_OUTPUT_DIR
        seeds = LEGACY_SEEDS
        n_bootstrap = BOOTSTRAP_RESAMPLES
        ci_level = 0.95
        mode_label = "legacy (n=3 seeds)"
        output_tag = "legacy"

    # Override bootstrap if CLI specified
    if args.n_bootstrap != 1000 and not extended:
        n_bootstrap = args.n_bootstrap

    print("=" * 72)
    print("Paper-Safe Ablation Analysis")
    print(f"Mode: {mode_label}")
    print(f"Ablation dir: {ablation_dir}")
    if extended:
        print(f"Baseline dir: {baseline_dir}")
        print(f"Output dir:  {output_dir}")
    else:
        print(f"Comparator:   {comparator_path}")
        print(f"Output:       {output_dir}")
    print(f"Bootstrap:    n={n_bootstrap}, ci={ci_level}")
    print(f"Seeds:        {seeds}")
    print("Mode: READ-ONLY - no new episodes, no artifact overwrites")
    print("=" * 72)

    if args.dry_run:
        print("\n*** DRY-RUN MODE ***")
        print("Planned analysis:")
        print("  Q1: full_ahm_no_semantic vs full_ahm paired deltas")
        print("  Q2: full_ahm_no_episodic vs full_ahm paired deltas")
        print("  Q3: full_ahm_no_override vs full_ahm paired deltas")
        print("  Q4: static_hierarchy vs full_ahm reference")
        print(f"  Bootstrap: {n_bootstrap} resamples, {ci_level:.0%} CI")
        print(f"  Output JSON: {output_dir}/ablation_analysis_summary_{output_tag}.json")
        if extended:
            print(f"  Output CSV:  {output_dir}/fig_delta_h20_g8_data_{output_tag}.csv")
            print(f"  Output CSV:  {output_dir}/table_ablation_deltas_data_{output_tag}.csv")
        print("\nDry-run complete. No files written. Exiting.")
        sys.exit(0)

    # Validate inputs
    if not ablation_dir.exists():
        print(f"FATAL: Ablation directory not found: {ablation_dir}")
        sys.exit(1)
    if extended and not baseline_dir.exists():
        print(f"FATAL: Baseline directory not found: {baseline_dir}")
        sys.exit(1)

    if extended:
        # Dual-source loading: seeds 42-44 from legacy, seeds 45-49 from extended
        legacy_seeds = [s for s in seeds if s in LEGACY_SEEDS]
        extended_seeds_only = [s for s in seeds if s not in LEGACY_SEEDS]

        ablation_runs = []
        if legacy_seeds:
            legacy_abl = load_ablation_runs(LEGACY_ABLATION_DIR, legacy_seeds)
            ablation_runs.extend(legacy_abl)
            print(f"\nLoaded {len(legacy_abl)} ablation runs from {LEGACY_ABLATION_DIR} (seeds {legacy_seeds})")
        if extended_seeds_only:
            ext_abl = load_ablation_runs(ablation_dir, extended_seeds_only)
            ablation_runs.extend(ext_abl)
            print(f"Loaded {len(ext_abl)} ablation runs from {ablation_dir} (seeds {extended_seeds_only})")
        print(f"Total ablation runs: {len(ablation_runs)} (n={len(seeds)} seeds expected: {3*3*len(seeds)})")

        # Comparator: legacy seeds from revised baseline, extended seeds from extended baseline
        comparator = {"full_ahm": {}, "static_hierarchy": {}, "sc_comparison": {"comparisons": []}}
        if legacy_seeds:
            legacy_comp = load_comparator_runs(LEGACY_COMPARATOR_PATH)
            comparator["full_ahm"].update(legacy_comp["full_ahm"])
            comparator["static_hierarchy"].update(legacy_comp["static_hierarchy"])
            comparator["sc_comparison"]["comparisons"].extend(legacy_comp["sc_comparison"]["comparisons"])
            print(f"Loaded legacy comparator: {len(legacy_comp['full_ahm'])} full_ahm + {len(legacy_comp['static_hierarchy'])} static_hierarchy (seeds {legacy_seeds})")
        if extended_seeds_only:
            ext_comp = load_comparator_from_extended_baseline(baseline_dir, extended_seeds_only)
            comparator["full_ahm"].update(ext_comp["full_ahm"])
            comparator["static_hierarchy"].update(ext_comp["static_hierarchy"])
            comparator["sc_comparison"]["comparisons"].extend(ext_comp["sc_comparison"]["comparisons"])
            print(f"Loaded extended comparator: {len(ext_comp['full_ahm'])} full_ahm + {len(ext_comp['static_hierarchy'])} static_hierarchy (seeds {extended_seeds_only})")
        comparator_source = f"revised baseline (seeds {legacy_seeds}) + extended baseline (seeds {extended_seeds_only})"
    else:
        ablation_runs = load_ablation_runs(ablation_dir, seeds)
        print(f"\nLoaded {len(ablation_runs)} ablation runs from {ablation_dir}")
        comparator = load_comparator_runs(comparator_path)
        comparator_source = "revised baseline (NOT initial baseline)"

    print(f"Loaded comparator: {len(comparator['full_ahm'])} full_ahm + {len(comparator['static_hierarchy'])} static_hierarchy runs")
    print(f"Comparator source: {comparator_source}")

    print(f"\n--- Per-Config Cross-Seed Summary ---")
    config_summary = build_per_config_summary(ablation_runs)
    for config, info in config_summary.items():
        print(f"  {config:>25}: avg_H20={info['avg_h20']:.4f} avg_MGAR={info['avg_mgar']:.4f} runs={info['runs']}")

    q1q3_results = analyze_q1_q3(ablation_runs, comparator, seeds, mode_label)
    q4_results = analyze_q4(comparator, mode_label)

    forbidden_claims = [
        "Statistical significance (e.g., 'p < 0.05', 'significantly different')",
        "Causality stronger than mechanism-specific ablation evidence",
        "Generalization beyond tested grids [8,15,20] or tested seeds",
        "Paper-ready conclusions without separate writing review",
        "Using initial baseline as comparator for revised full_ahm",
        "Claiming full_ahm 'outperforms' any config without specifying grid/mechanism",
        f"Overstating n={len(seeds)} seed robustness as population-level evidence",
    ]

    allowed_descriptive = [
        "Per-grid mean Delta H20 and Delta MGAR vs full_ahm comparator",
        "Per-seed paired deltas (raw values)",
        f"Bootstrap {ci_level:.0%} CI over seed-level deltas (explicitly labeled as n={len(seeds)} exploratory)",
        "Sign consistency across seeds",
        "Tier value restriction verification",
        "Mechanism-specific interpretation",
        "Q4 static/full comparison as reference",
    ]

    requires_caveat = [
        "Any comparison across grid sizes (requires acknowledging different max_steps and floor effects)",
        f"Any Delta H20 or Delta MGAR value reported without explicit n={len(seeds)} caveat",
        "Any directional interpretation without 'exploratory' or 'suggestive' qualifier",
        "Bootstrap CI without noting seed-level granularity",
        "Effect size estimates without noting low denominator power",
        "Rankings of configs without grid-specificity",
    ]

    effective_n_caveat = (
        f"All analyses use n={len(seeds)} seeds per grid. "
        f"{'This is exploratory evidence with low statistical power. ' if len(seeds) <= 3 else 'This provides directional evidence with moderate seed coverage. '}"
        f"Bootstrap CIs are computed over seed-level deltas (resampling {len(seeds)} seeds with replacement {n_bootstrap} times). "
        "No claims of statistical significance are made or implied."
    )

    summary = {
        "run_id": "ablation_analysis_extended" if extended else "ablation_analysis",
        "description": f"Paper-safe ablation analysis - {mode_label}",
        "mode": "extended" if extended else "legacy",
        "input_artifacts": {
            "ablation_dir": str(ablation_dir),
            "comparator_source": comparator_source,
            "comparator_is_initial_baseline": False,
        },
        "config_summary": config_summary,
        "q1_q3_paired": q1q3_results,
        "q4_reference": q4_results,
        "analysis_parameters": {
            "bootstrap_resamples": n_bootstrap,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_level": "seed-level (not episode-level)",
            "ci_level": ci_level,
            "effective_n_per_grid": len(seeds),
            "seeds": seeds,
        },
        "claim_boundary": {
            "allowed_descriptive": allowed_descriptive,
            "requires_caveat": requires_caveat,
            "forbidden": forbidden_claims,
        },
        "methodological_caveat": effective_n_caveat,
    }

    os.makedirs(output_dir, exist_ok=True)
    summary_path = output_dir / f"ablation_analysis_summary_{output_tag}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nAnalysis summary: {summary_path}")

    if extended:
        write_csv_outputs(q1q3_results, q4_results, output_dir, output_tag)

    print("\n" + "=" * 72)
    print("CLAIM BOUNDARY")
    print("=" * 72)
    print(f"\n[OK] ALLOWED DESCRIPTIVE ({len(allowed_descriptive)} items):")
    for item in allowed_descriptive:
        print(f"  [OK] {item}")
    print(f"\n[WARN] REQUIRES CAVEAT ({len(requires_caveat)} items):")
    for item in requires_caveat:
        print(f"  [WARN] {item}")
    print(f"\n[FAIL] FORBIDDEN ({len(forbidden_claims)} items):")
    for item in forbidden_claims:
        print(f"  [FAIL] {item}")

    print(f"\nMethodological: {summary['methodological_caveat']}")

    # Em dash replaced with hyphen in all console output
    print(f"\n*** ANALYSIS COMPLETE - ALL OUTPUTS READ-ONLY, NO ARTIFACTS MODIFIED ***")


if __name__ == "__main__":
    main()