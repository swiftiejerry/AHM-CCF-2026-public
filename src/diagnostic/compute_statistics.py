"""Statistical computation utilities."""
import json
import os
import sys
import numpy as np
from scipy import stats
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = REPO_ROOT / "results" / "metrics"
ANALYSIS_DIR = REPO_ROOT / "results" / "analysis" / "statistics"

DATA_SOURCES = [
    {
        "domain": "GridWorld-g15",
        "path": METRICS_DIR / "recovery_stage1_g15_shuffled" / "recovery_stage1_summary.json",
        "configs": ["no_memory", "flat_retrieval", "static_hierarchy", "full_ahm"],
        "grid_size_filter": 15,
    },
    {
        "domain": "GridWorld-g11",
        "path": METRICS_DIR / "recovery_stage2_g15" / "recovery_stage2_summary.json",
        "configs": ["no_memory", "flat_retrieval", "static_hierarchy", "full_ahm"],
        "grid_size_filter": 11,
    },
    {
        "domain": "MiniHack-Corridor-R2",
        "path": METRICS_DIR / "minihack_stage1_corridor_r2" / "baseline_summary.json",
        "configs": ["no_memory", "flat_retrieval", "static_hierarchy", "full_ahm"],
        "grid_size_filter": None,
    },
    {
        "domain": "T-Maze-CL3",
        "path": METRICS_DIR / "tmaze_stage1" / "baseline_summary.json",
        "configs": ["no_memory", "flat_retrieval", "static_hierarchy", "full_ahm"],
        "grid_size_filter": None,
    },
]

COMPARISONS = [
    ("no_memory", "flat_retrieval"),
    ("no_memory", "static_hierarchy"),
    ("no_memory", "full_ahm"),
    ("flat_retrieval", "full_ahm"),
    ("static_hierarchy", "full_ahm"),
]

METRICS = ["h5", "h10", "h20"]

N_BOOTSTRAP = 10000
CI_ALPHA = 0.05
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49]


def extract_per_seed_values(runs, config, grid_size_filter, metric):
    vals = {}
    for r in runs:
        if r["config"] != config:
            continue
        if grid_size_filter is not None and r.get("grid_size") != grid_size_filter:
            continue
        vals[r["seed"]] = r[metric]
    return [vals[s] for s in SEEDS if s in vals]


def bootstrap_ci_paired(a, b, n_bootstrap=N_BOOTSTRAP, alpha=CI_ALPHA, rng_seed=42):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    deltas = a - b
    n = len(deltas)
    rng = np.random.default_rng(rng_seed)
    boot_means = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        sample = rng.choice(deltas, size=n, replace=True)
        boot_means[i] = sample.mean()
    lo = np.percentile(boot_means, 100 * alpha / 2)
    hi = np.percentile(boot_means, 100 * (1 - alpha / 2))
    return float(lo), float(hi)


def wilcoxon_paired(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a - b
    if np.all(diff == 0):
        return 1.0
    try:
        _, p = stats.wilcoxon(a, b, alternative="two-sided")
    except ValueError:
        p = 1.0
    return float(p)


def cliffs_delta(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n_a = len(a)
    n_b = len(b)
    more = 0
    less = 0
    for x in a:
        for y in b:
            if x > y:
                more += 1
            elif x < y:
                less += 1
    d = (more - less) / (n_a * n_b)
    return float(d)


def sign_consistency(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    deltas = a - b
    n = len(deltas)
    if n == 0:
        return 0.0, 0, 0
    pos = int(np.sum(deltas > 0))
    neg = int(np.sum(deltas < 0))
    dominant = max(pos, neg)
    return float(dominant / n), pos, neg


def classify_significance(ci_lo, ci_hi, p_value, alpha=CI_ALPHA):
    ci_crosses_zero = ci_lo <= 0 <= ci_hi
    if not ci_crosses_zero and p_value < alpha:
        return "SIGNIFICANT"
    return "NOT_SIGNIFICANT"


def cliffs_delta_magnitude(d):
    ad = abs(d)
    if ad < 0.147:
        return "negligible"
    elif ad < 0.33:
        return "small"
    elif ad < 0.474:
        return "medium"
    else:
        return "large"


def main():
    ANALSIS_DIR = ANALYSIS_DIR
    ANALSIS_DIR.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for source in DATA_SOURCES:
        domain = source["domain"]
        path = source["path"]
        gs_filter = source["grid_size_filter"]

        if not path.exists():
            print(f"WARNING: {path} not found, skipping {domain}")
            continue

        with open(path) as f:
            data = json.load(f)

        runs = data["runs"]
        domain_results = {}

        for cfg_a, cfg_b in COMPARISONS:
            comp_key = f"{cfg_a}_vs_{cfg_b}"
            comp_results = {}

            for metric in METRICS:
                vals_a = extract_per_seed_values(runs, cfg_a, gs_filter, metric)
                vals_b = extract_per_seed_values(runs, cfg_b, gs_filter, metric)

                if len(vals_a) != len(vals_b) or len(vals_a) == 0:
                    print(f"WARNING: seed mismatch for {domain} {comp_key} {metric}: "
                          f"len(a)={len(vals_a)}, len(b)={len(vals_b)}")
                    continue

                mean_a = float(np.mean(vals_a))
                mean_b = float(np.mean(vals_b))
                delta_mean = mean_a - mean_b

                ci_lo, ci_hi = bootstrap_ci_paired(vals_a, vals_b)
                p_value = wilcoxon_paired(vals_a, vals_b)
                cd = cliffs_delta(vals_a, vals_b)
                sc, pos, neg = sign_consistency(vals_a, vals_b)
                sig = classify_significance(ci_lo, ci_hi, p_value)

                comp_results[metric] = {
                    "mean_A": round(mean_a, 6),
                    "mean_B": round(mean_b, 6),
                    "delta_mean": round(delta_mean, 6),
                    "bootstrap_95ci_lo": round(ci_lo, 6),
                    "bootstrap_95ci_hi": round(ci_hi, 6),
                    "ci_crosses_zero": bool(ci_lo <= 0 <= ci_hi),
                    "wilcoxon_p": round(p_value, 6),
                    "cliffs_delta": round(cd, 6),
                    "cliffs_delta_magnitude": cliffs_delta_magnitude(cd),
                    "sign_consistency": round(sc, 4),
                    "sign_positive": pos,
                    "sign_negative": neg,
                    "sign_total": len(vals_a),
                    "significance": sig,
                    "config_A": cfg_a,
                    "config_B": cfg_b,
                    "n_seeds": len(vals_a),
                }

            domain_results[comp_key] = comp_results

        all_results[domain] = domain_results

    summary = {
        "timestamp": __import__("datetime").datetime.now().isoformat(),
        "method": "bootstrap_paired (n=10000) + Wilcoxon signed-rank + Cliff's delta",
        "alpha": CI_ALPHA,
        "seeds": SEEDS,
        "n_bootstrap": N_BOOTSTRAP,
        "significance_criteria": "SIGNIFICANT iff 95% CI does not cross 0 AND p < 0.05",
        "domains": all_results,
    }

    out_path = ANALSIS_DIR / "statistics_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Statistics written to {out_path}")

    critical = all_results.get("GridWorld-g15", {}).get("no_memory_vs_full_ahm", {}).get("h20", {})
    if critical:
        sig = critical.get("significance", "UNKNOWN")
        print(f"\n*** CRITICAL: GridWorld-g15 no_memory vs full_ahm H20 = {sig} ***")
        print(f"    delta={critical['delta_mean']}, CI=[{critical['bootstrap_95ci_lo']}, {critical['bootstrap_95ci_hi']}], p={critical['wilcoxon_p']}")
        if sig == "NOT_SIGNIFICANT":
            print("\n*** T1 TRIGGER: GridWorld g15 main conclusion NOT SIGNIFICANT ***")
            print("*** Must stop and report to human per §7 T1 ***")


if __name__ == "__main__":
    main()
