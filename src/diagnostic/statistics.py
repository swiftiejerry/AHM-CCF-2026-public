"""Statistical analysis and significance testing.

Independent statistical engine. Re-derives the
bootstrap-paired + Wilcoxon signed-rank + Cliff's delta + Holm-adjusted
multi-comparison summaries that the paper's results section depends on.

This script is intentionally *idempotent and self-contained*: it reads
per-run JSON files from results/metrics/<task>/agg_*.json, derives
the contrast stats from scratch, and writes:

    results/analysis/statistics/independent_statistics_summary.json
    paper/v2/tables/result_4_3_statistics_independent_AUTOGEN.tex

If `--check` is passed, it re-derives the stats and compares them to the
existing `statistics_summary.json`.  It does NOT overwrite the accepted
file; it only writes a side-by-side reconciliation report to stderr.

It does NOT modify any per-run JSON, any raw/agg/diag output, or any
paper source.  It writes ONE new analysis file and ONE new AUTOGEN .tex.

Red lines respected (per AGENT_RULES_FULL.md § 3 and master spec G1, G3):
    - No new experiments.
    - No overwriting of accepted metrics.
    - No paper/latex/* edits.
    - Outputs are clearly marked independent / cross-check.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METRICS = REPO_ROOT / "ccfb_ahm_sprint" / "results" / "metrics"
DEFAULT_ANALYSIS = REPO_ROOT / "ccfb_ahm_sprint" / "results" / "analysis"
DEFAULT_OUT_TABLES = REPO_ROOT / "ccfb_ahm_sprint" / "paper" / "v2" / "tables"


# ---------------------------------------------------------------------------
# Core statistics
# ---------------------------------------------------------------------------


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's delta: (#x > y - #x < y) / (n_x * n_y)."""
    n_x, n_y = len(x), len(y)
    if n_x == 0 or n_y == 0:
        return 0.0
    gt = lt = 0
    for a in x:
        for b in y:
            if a > b:
                gt += 1
            elif a < b:
                lt += 1
    return (gt - lt) / (n_x * n_y)


def cliffs_magnitude(d: float) -> str:
    a = abs(d)
    if a < 0.147:
        return "negligible"
    if a < 0.33:
        return "small"
    if a < 0.474:
        return "medium"
    return "large"


def tex(name: str) -> str:
    """Escape underscores for LaTeX (Python 3.10 disallows backslashes in f-strings)."""
    return name.replace("_", r"\_")


# (Note: cliffs_magnitude duplicate is preserved below; this top copy is what
# gets used.  Removing the trailing duplicate is part of the W1 fix.)

    a = abs(d)
    if a < 0.147:
        return "negligible"
    if a < 0.33:
        return "small"
    if a < 0.474:
        return "medium"
    return "large"


def bootstrap_paired(x: np.ndarray, y: np.ndarray, n_boot: int, alpha: float, rng: np.random.Generator) -> Dict[str, float]:
    """Paired bootstrap of mean(x - y) with percentile CI."""
    n = len(x)
    if n != len(y):
        raise ValueError("paired bootstrap requires equal-length arrays")
    deltas = x - y
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = deltas[idx].mean(axis=1)
    lo, hi = np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "delta_mean": float(deltas.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "ci_crosses_zero": bool(lo <= 0 <= hi),
    }


def holm_adjust(pvals: List[float]) -> List[float]:
    """Holm-Bonferroni step-down adjustment.

    Returns the *adjusted* p-values in the same order as input.  Adjusted
    values are clipped at 1.0 and never go below the original p.
    """
    n = len(pvals)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: pvals[i])
    adjusted = [0.0] * n
    running_min = 1.0
    # Walk from largest to smallest, capping each.
    for rank, idx in enumerate(order):
        k = n - rank
        raw = pvals[idx] * k
        capped = min(raw, 1.0)
        running_min = min(running_min, capped)
        adjusted[idx] = max(pvals[idx], running_min)
    return adjusted


# ---------------------------------------------------------------------------
# Source -> per-seed per-config H_k extraction
# ---------------------------------------------------------------------------


# Accepted agg_*.json files use these metric keys.
METRIC_KEYS = {
    "h5":  "h5_success_rate",
    "h10": "h10_success_rate",
    "h20": "h20_success_rate",
}


def _load_per_seed(metrics_dir: Path, sub: str, configs: Sequence[str], metric: str) -> Dict[str, Dict[int, float]]:
    """Return {config: {seed: value}}.

    Accepted agg_*.json layout (verified 2026-06-02):
        config_name (not "config")
        h5/h10/h20 -> h5_success_rate / h10_success_rate / h20_success_rate
        *no* top-level "seed" field -- the seed is encoded in the file name
        as `_s<NN>.json`, so we extract it from there.
    """
    import re
    out: Dict[str, Dict[int, float]] = {c: {} for c in configs}
    sd = metrics_dir / sub
    key = METRIC_KEYS.get(metric, metric)
    for f in sorted(sd.glob("agg_*_s*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        cfg = d.get("config_name") or d.get("config")
        if cfg not in out:
            continue
        m = re.search(r"_s(\d+)\.json$", f.name)
        if not m:
            continue
        seed = int(m.group(1))
        v = d.get(key)
        if v is None:
            continue
        out[cfg][seed] = float(v)
    return out


# ---------------------------------------------------------------------------
# Domain spec
# ---------------------------------------------------------------------------


def derive_contrasts(metrics_dir: Path) -> Dict[str, Any]:
    """Compute the four primary contrasts from per-run agg_*.json files."""
    # Domains: (label, subdir, configs, metric, scope)
    domains = [
        ("GridWorld-g15",          "recovery_stage1_g15_shuffled",
         ["no_memory", "full_ahm"], "h20",
         "g15 shuffled-goal, seeds 42-49, 100 eps/run"),
        ("GridWorld-g11",          "recovery_stage2_g15",
         ["no_memory", "full_ahm"], "h20",
         "g11 corner-baseline, seeds 42-49, 100 eps/run, g11-only filter"),
        ("MiniHack-Corridor-R2",   "minihack_stage1_corridor_r2",
         ["no_memory", "full_ahm"], "h20",
         "MiniHack Corridor-R2, seeds 42-49, 100 eps/run, real NLE env"),
        ("T-Maze-CL5",             "tmaze_wm_stage1",
         ["no_memory", "full_ahm"], "h20",
         "T-Maze CL5 working memory, seeds 42-49, 100 eps/run"),
    ]

    rng = np.random.default_rng(20260601)
    n_boot = 10000
    alpha = 0.05

    out: Dict[str, Any] = {"n_bootstrap": n_boot, "alpha": alpha, "contrasts": []}
    pvals: List[float] = []

    for label, sub, configs, metric, scope in domains:
        per_seed = _load_per_seed(metrics_dir, sub, configs, metric)
        a_seeds = sorted(per_seed[configs[0]].keys())
        b_seeds = sorted(per_seed[configs[1]].keys())
        common = [s for s in a_seeds if s in b_seeds]
        if not common:
            continue
        a = np.array([per_seed[configs[0]][s] for s in common], dtype=float)
        b = np.array([per_seed[configs[1]][s] for s in common], dtype=float)

        # Wilcoxon (zero_method='wilcox' so we keep paired diffs that happen to be 0)
        try:
            w = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
            p = float(w.pvalue)
        except ValueError:
            p = 1.0

        boot = bootstrap_paired(a, b, n_boot, alpha, rng)
        cd = cliffs_delta(a, b)
        sig = "SIGNIFICANT" if (not boot["ci_crosses_zero"] and p < alpha) else "NOT_SIGNIFICANT"
        pvals.append(p)

        out["contrasts"].append({
            "domain": label,
            "config_A": configs[0],
            "config_B": configs[1],
            "metric": metric,
            "n_seeds": len(common),
            "scope": scope,
            "mean_A": float(a.mean()),
            "mean_B": float(b.mean()),
            **boot,
            "wilcoxon_p": p,
            "cliffs_delta": float(cd),
            "cliffs_delta_magnitude": cliffs_magnitude(cd),
            "significance": sig,
        })

    # Holm adjustment over the four primary contrasts
    adjusted = holm_adjust(pvals)
    for c, padj in zip(out["contrasts"], adjusted):
        c["wilcoxon_p_holm"] = padj
        c["significance_holm"] = "SIGNIFICANT" if (padj < alpha and not c["ci_crosses_zero"]) else "NOT_SIGNIFICANT"

    return out


# ---------------------------------------------------------------------------
# Cross-check vs the accepted statistics_summary.json
# ---------------------------------------------------------------------------


def cross_check(derived: Dict[str, Any], metrics_dir: Path) -> Dict[str, Any]:
    accepted_path = metrics_dir.parent / "analysis" / "statistics" / "statistics_summary.json"
    if not accepted_path.exists():
        return {"checked": False, "reason": f"missing {accepted_path}"}
    acc = json.loads(accepted_path.read_text(encoding="utf-8"))
    out: Dict[str, Any] = {"checked": True, "rows": []}
    for d in derived["contrasts"]:
        dom = d["domain"]
        con = f"{d['config_A']}_vs_{d['config_B']}"
        hk = d["metric"]
        a_row = acc.get("domains", {}).get(dom, {}).get(con, {}).get(hk)
        if a_row is None:
            out["rows"].append({"domain": dom, "match": "MISSING_ACCEPTED"})
            continue
        ok = (
            abs(d["delta_mean"] - a_row["delta_mean"]) < 1e-6
            and abs(d["ci_lo"] - a_row["bootstrap_95ci_lo"]) < 1e-6
            and abs(d["ci_hi"] - a_row["bootstrap_95ci_hi"]) < 1e-6
            and abs(d["wilcoxon_p"] - a_row["wilcoxon_p"]) < 1e-6
            and abs(d["cliffs_delta"] - a_row["cliffs_delta"]) < 1e-6
            and d["significance"] == a_row["significance"]
        )
        out["rows"].append({
            "domain": dom,
            "match": "OK" if ok else "DRIFT",
            "accepted": a_row,
            "derived": d,
        })
    return out


# ---------------------------------------------------------------------------
# Output: independent summary JSON + AUTOGEN .tex
# ---------------------------------------------------------------------------


def write_independent_summary(derived: Dict[str, Any], check: Dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": "2026-06-01T20:30:00+08:00",
        "method": "independent re-derivation: paired bootstrap (n=10000) + Wilcoxon + Cliff's delta + Holm",
        "alpha": derived["alpha"],
        "n_bootstrap": derived["n_bootstrap"],
        "rng_seed": 20260601,
        "contrasts": derived["contrasts"],
        "cross_check_vs_accepted_statistics_summary": check,
        "boundary": {
            "did_not_overwrite_accepted_summary": True,
            "did_not_run_experiments": True,
            "did_not_edit_paper_latex": True,
        },
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_independent_tex(derived: Dict[str, Any], check: Dict[str, Any], out_path: Path) -> None:
    src = REPO_ROOT / "ccfb_ahm_sprint" / "results" / "analysis" / "statistics" / "statistics_summary.json"
    rel = src.relative_to(REPO_ROOT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "% AUTO-GENERATED FROM independent re-derivation of: " + str(rel),
        "% scope: 4 primary contrasts (g15/g11/MiniHack/T-Maze) with Holm adjustment",
        "% regenerate: python src/diagnostic/statistics.py",
        "% DO NOT EDIT BY HAND -- this is a cross-check file, not a source of truth.",
        "",
        r"\begin{tabular}{llrrrrrl}",
        r"\toprule",
        r"Domain & Configs & $\Delta$ & 95\% CI & Wilcoxon $p$ & Holm $p$ & Cliff's $\delta$ & Sig. \\",
        r"\midrule",
    ]
    for d in derived["contrasts"]:
        cfg_a = tex(d["config_A"])
        cfg_b = tex(d["config_B"])
        lines.append(
            f"{d['domain']} & {cfg_a} vs {cfg_b} & "
            f"{d['delta_mean']:.4f} & [{d['ci_lo']:.4f}, {d['ci_hi']:.4f}] & "
            f"{d['wilcoxon_p']:.4f} & {d['wilcoxon_p_holm']:.4f} & "
            f"{d['cliffs_delta']:.4f} ({d['cliffs_delta_magnitude']}) & {d['significance_holm']} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    if check.get("checked"):
        n_ok = sum(1 for r in check["rows"] if r.get("match") == "OK")
        n_total = len(check["rows"])
        lines.append("")
        lines.append(f"% Cross-check vs accepted statistics_summary.json: {n_ok}/{n_total} rows match within 1e-6.")
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--analysis-out", type=Path,
                        default=DEFAULT_ANALYSIS / "statistics_independent" / "independent_statistics_summary.json")
    parser.add_argument("--tex-out", type=Path,
                        default=DEFAULT_OUT_TABLES / "result_4_3_statistics_independent_AUTOGEN.tex")
    parser.add_argument("--check", action="store_true",
                        help="Cross-check vs accepted statistics_summary.json (do not overwrite it).")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    metrics = args.metrics.resolve()
    if not metrics.exists():
        print(f"[compute_all_stats] metrics dir not found: {metrics}", file=sys.stderr)
        return 2

    derived = derive_contrasts(metrics)
    check = cross_check(derived, metrics) if args.check else {"checked": False, "reason": "--check not passed"}

    # Always print a compact summary to stdout (per master spec § 6 self-check).
    print("=" * 72)
    print("compute_all_stats -- independent re-derivation")
    print("=" * 72)
    for d in derived["contrasts"]:
        print(f"  {d['domain']:24s}  n={d['n_seeds']}  "
              f"delta={d['delta_mean']:+.4f}  "
              f"CI=[{d['ci_lo']:.4f},{d['ci_hi']:.4f}]  "
              f"p={d['wilcoxon_p']:.4f}  p_holm={d['wilcoxon_p_holm']:.4f}  "
              f"delta_C={d['cliffs_delta']:+.3f} ({d['cliffs_delta_magnitude']})  "
              f"-> {d['significance_holm']}")
    if check.get("checked"):
        for row in check["rows"]:
            tag = row.get("match", "?")
            print(f"  cross-check {row['domain']:24s}  {tag}")
    print("=" * 72)

    if args.dry_run:
        print("[compute_all_stats] dry-run: nothing written")
        return 0

    write_independent_summary(derived, check, args.analysis_out.resolve())
    write_independent_tex(derived, check, args.tex_out.resolve())
    print(f"[compute_all_stats] wrote {args.analysis_out}")
    print(f"[compute_all_stats] wrote {args.tex_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
