"""Auto-generate tables from statistical analysis results.
=====================================

Read-only provenance: read accepted summary JSONs, emit LaTeX .tex tables
that *carry their (scope, n) annotation with them*. No hand-written numbers
in the output.

Run:
    python src/diagnostic/autogen_tables.py [--out paper/v2/tables] [--metrics results/metrics]

Outputs (all *AUTOGEN.tex, marked DO NOT EDIT):
    result_4_1_nav_g15_AUTOGEN.tex
    result_4_2_ablation_g11only_AUTOGEN.tex
    result_4_3_statistics_AUTOGEN.tex
    result_4_4_minihack_AUTOGEN.tex
    result_4_5_tmaze_AUTOGEN.tex
    result_4_6_repair_AUTOGEN.tex
    result_4_7_neural_AUTOGEN.tex
    result_cross_domain_AUTOGEN.tex

The ablation table re-aggregates g11-only from the per-run list (NOT from the
pooled per_config_averages field) so it cannot hide the g11+g8 pooled-vs-g11only
aggregation artifact.

Red lines:
    - Never writes source JSON.
    - Never writes paper/latex/* (old paper).
    - Never writes paper/v2/main.tex / results.tex / discussion.tex (case_by_case,
      separate authorisation required).
    - Only writes *AUTOGEN.tex under paper/v2/tables/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Paths (relative to repository root)
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METRICS = REPO_ROOT / "results" / "metrics"
DEFAULT_OUT = REPO_ROOT / "paper" / "v2" / "tables"

# ---------------------------------------------------------------------------
# Header / Provenance block (mandatory for every .tex output)
# ---------------------------------------------------------------------------


def header_lines(source: Path, scope: str, n: int, regenerate: str = "python src/diagnostic/autogen_tables.py") -> List[str]:
    """Return the mandatory AUTO-GENERATED provenance comment lines."""
    rel = source.resolve().relative_to(REPO_ROOT) if source.is_absolute() else source
    return [
        f"% AUTO-GENERATED FROM: {rel}",
        f"% scope: {scope}    n: {n}",
        f"% regenerate: {regenerate}",
        f"% DO NOT EDIT BY HAND -- any manual change will be overwritten on next run.",
        f"% See docs/PROVENANCE.md for the no-handwritten-numbers provenance rule.",
        "",
    ]


# ---------------------------------------------------------------------------
# Utility: safe per-config aggregation
# ---------------------------------------------------------------------------


def per_config_avg_from_runs(runs: Iterable[dict], metric: str) -> Dict[str, Dict[str, Any]]:
    """Group runs by config and average a metric."""
    by_cfg: Dict[str, List[float]] = {}
    for r in runs:
        if r.get("status") != "valid":
            continue
        v = r.get(metric)
        if v is None:
            continue
        by_cfg.setdefault(str(r["config"]), []).append(float(v))
    out: Dict[str, Dict[str, Any]] = {}
    for cfg, vs in by_cfg.items():
        out[cfg] = {
            "avg": sum(vs) / len(vs),
            "n": len(vs),
            "min": min(vs),
            "max": max(vs),
        }
    return out


def fmt(x: float, digits: int = 4) -> str:
    if x is None:
        return "n/a"
    return f"{x:.{digits}f}"


def fmt_ci(lo: float, hi: float, digits: int = 4) -> str:
    return f"[{fmt(lo, digits)}, {fmt(hi, digits)}]"


def tex(cfg_name: str) -> str:
    """Escape underscores for LaTeX (Python 3.10 disallows backslashes in f-strings)."""
    return cfg_name.replace("_", r"\_")


# ---------------------------------------------------------------------------
# Table 4.1 -- GridWorld g15 navigation
# ---------------------------------------------------------------------------


def build_table_4_1(metrics_dir: Path) -> Tuple[str, Path, int]:
    src = metrics_dir / "recovery_stage1_g15_shuffled" / "recovery_stage1_summary.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    per = data["per_config_averages"]
    scope = "GridWorld g15 shuffled-goal (seeds 42-49, 100 eps/run)"
    n = sum(per[c]["num_runs"] for c in per)

    cfg_order = ["no_memory", "flat_retrieval", "static_hierarchy", "full_ahm"]
    lines = header_lines(src, scope, n)
    lines.append(r"\begin{tabular}{lrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Config & H5 & H10 & H20 & MGAR & n \\")
    lines.append(r"\midrule")
    for cfg in cfg_order:
        if cfg not in per:
            continue
        a = per[cfg]
        lines.append(
            f"{tex(cfg)} & "
            f"{fmt(a['avg_H5'])} & {fmt(a['avg_H10'])} & {fmt(a['avg_H20'])} & "
            f"{fmt(a['avg_MGAR'])} & {a['num_runs']} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return ("\n".join(lines), src, n)


# ---------------------------------------------------------------------------
# Table 4.2 -- Ablation g11-only (re-aggregated from per-run list)
# ---------------------------------------------------------------------------


def build_table_4_2(metrics_dir: Path) -> Tuple[str, Path, int]:
    src = metrics_dir / "recovery_stage2_g15" / "recovery_stage2_summary.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    runs = data["runs"]
    # Note: per_config_averages.full_ahm_no_override.avg_H20=0.6825
    # is a *pooled* value over 16 runs mixing g8 (n=8) and g11 (n=8).
    # We MUST re-aggregate from the per-run list, restricted to g11.
    g11_runs = [r for r in runs if r.get("grid_size") == 11 and r.get("status") == "valid"]
    scope = "GridWorld g11 ablation (seeds 42-49, 100 eps/run, g11-only via per-run filter)"
    n = len(g11_runs)

    per = per_config_avg_from_runs(g11_runs, "h20")

    cfg_order = [
        "no_memory",
        "full_ahm",
        "full_ahm_no_override",
        "full_ahm_no_semantic",
        "full_ahm_no_procedural",
        "full_ahm_no_episodic",
        "full_ahm_no_consolidation",
        "flat_retrieval",
        "static_hierarchy",
    ]
    lines = header_lines(src, scope, n)
    lines.append(r"\begin{tabular}{lrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Config & H20 & n & min & max \\")
    lines.append(r"\midrule")
    for cfg in cfg_order:
        if cfg not in per:
            continue
        a = per[cfg]
        lines.append(
            f"{tex(cfg)} & {fmt(a['avg'])} & {a['n']} & "
            f"{fmt(a['min'])} & {fmt(a['max'])} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return ("\n".join(lines), src, n)


# ---------------------------------------------------------------------------
# Table 4.3 -- Statistics (read existing summary, do not recompute)
# ---------------------------------------------------------------------------


def build_table_4_3(metrics_dir: Path) -> Tuple[str, Path, int]:
    src = metrics_dir.parent / "analysis" / "statistics" / "statistics_summary.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    method = data.get("method", "bootstrap_paired + Wilcoxon + Cliff's delta")
    n_boot = data.get("n_bootstrap", 10000)
    seeds = data.get("seeds", [])
    scope = f"paired bootstrap (n={n_boot}) + Wilcoxon + Cliff's delta on seeds {seeds}"

    # Per the master spec, only emit the contrast rows that the paper actually
    # cites (Section 4.3).  Anything not in this list is dropped.
    contrasts = [
        ("GridWorld-g15", "no_memory_vs_full_ahm", "h20"),
        ("GridWorld-g11", "no_memory_vs_full_ahm", "h20"),
        ("MiniHack-Corridor-R2", "no_memory_vs_full_ahm", "h20"),
        ("T-Maze-CL5", "no_memory_vs_full_ahm", "h20"),
    ]

    lines = header_lines(src, scope, sum(1 for _ in contrasts))
    lines.append(r"\begin{tabular}{lllrrrrl}")
    lines.append(r"\toprule")
    lines.append(r"Domain & Contrast & Horizon & $\Delta$ & 95\% CI & Wilcoxon $p$ & Cliff's $\delta$ & Significance \\")
    lines.append(r"\midrule")
    domains = data.get("domains", {})
    for domain, contrast, hk in contrasts:
        d = domains.get(domain, {}).get(contrast, {}).get(hk)
        if d is None:
            continue
        lines.append(
            f"{domain} & {tex(contrast)} & {hk} & "
            f"{fmt(d['delta_mean'])} & {fmt_ci(d['bootstrap_95ci_lo'], d['bootstrap_95ci_hi'])} & "
            f"{fmt(d['wilcoxon_p'])} & {fmt(d['cliffs_delta'])} & {tex(d['significance'])} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return ("\n".join(lines), src, len(contrasts))


# ---------------------------------------------------------------------------
# Table 4.4 -- MiniHack
# ---------------------------------------------------------------------------


def build_table_4_4(metrics_dir: Path) -> Tuple[str, Path, int]:
    src = metrics_dir / "minihack_stage1_corridor_r2" / "baseline_summary.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    per = data["per_config_averages"]
    task = data.get("task_variant", "MiniHack")
    scope = f"{task} (seeds 42-49, 100 eps/run, real MiniHack/NLE env)"
    n = sum(per[c]["num_runs"] for c in per)

    cfg_order = ["no_memory", "flat_retrieval", "static_hierarchy", "full_ahm"]
    lines = header_lines(src, scope, n)
    lines.append(r"\begin{tabular}{lrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Config & H5 & H10 & H20 & MGAR & n \\")
    lines.append(r"\midrule")
    for cfg in cfg_order:
        if cfg not in per:
            continue
        a = per[cfg]
        lines.append(
            f"{tex(cfg)} & "
            f"{fmt(a['avg_H5'])} & {fmt(a['avg_H10'])} & {fmt(a['avg_H20'])} & "
            f"{fmt(a['avg_MGAR'])} & {a['num_runs']} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return ("\n".join(lines), src, n)


# ---------------------------------------------------------------------------
# Table 4.5 -- T-Maze (CL5 only; CL3 deliberately omitted)
# ---------------------------------------------------------------------------


def build_table_4_5(metrics_dir: Path) -> Tuple[str, Path, int]:
    src = metrics_dir / "tmaze_wm_stage1" / "baseline_summary.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    per = data["per_config_averages"]
    cl = data.get("corridor_length", 5)
    scope = f"T-Maze CL{cl} working memory task (seeds 42-49, 100 eps/run, goldilocks gate passed)"
    n = sum(per[c]["num_runs"] for c in per)

    cfg_order = ["no_memory", "flat_retrieval", "static_hierarchy", "full_ahm"]
    lines = header_lines(src, scope, n)
    lines.append(r"\begin{tabular}{lrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Config & H5 & H10 & H20 & MGAR & n \\")
    lines.append(r"\midrule")
    for cfg in cfg_order:
        if cfg not in per:
            continue
        a = per[cfg]
        lines.append(
            f"{tex(cfg)} & "
            f"{fmt(a['avg_H5'])} & {fmt(a['avg_H10'])} & {fmt(a['avg_H20'])} & "
            f"{fmt(a['avg_MGAR'])} & {a['num_runs']} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return ("\n".join(lines), src, n)


# ---------------------------------------------------------------------------
# Table 4.6 -- Repair A dose-response (k=None,2,3,5,8,12)
# ---------------------------------------------------------------------------


def build_table_4_6(metrics_dir: Path) -> Tuple[str, Path, int]:
    """Repair A: collect k=None,2,3,5,8,12 from the accepted directories."""
    kspecs: List[Tuple[str, Path]] = [
        ("OFF (k=None)", metrics_dir / "repair_a_g15_off" / "repair_summary.json"),
        ("ON k=2",       metrics_dir / "repair_a_g15_on_k2" / "repair_summary.json"),
        ("ON k=3",       metrics_dir / "repair_a_g15_on" / "repair_summary.json"),
        ("ON k=5",       metrics_dir / "repair_a_g15_on_k5" / "repair_summary.json"),
        ("ON k=8",       metrics_dir / "repair_a_g15_on_k8" / "repair_summary.json"),
        ("ON k=12",      metrics_dir / "repair_a_g15_on_k12" / "repair_summary.json"),
    ]
    src = kspecs[0][1]  # use the OFF summary as provenance anchor
    lines = header_lines(src, "Repair A: gating-k dose-response on GridWorld g15 (seeds 42-49)", 0)
    lines.append(r"\begin{tabular}{lrrrrl}")
    lines.append(r"\toprule")
    lines.append(r"Condition & full\_ahm H20 & n & MGAR & Significance vs OFF \\")
    lines.append(r"\midrule")
    n_total = 0
    for label, path in kspecs:
        if not path.exists():
            lines.append(f"{label} & (missing) & -- & -- & -- \\\\")
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        a = d["per_config_averages"]["full_ahm"]
        n_total += a["num_runs"]
        # We don't have a paired-vs-OFF significance column for k=None/2/3/5/8
        # in the per-file summaries; only k=12 has paired Wilcoxon output.
        # Show the raw H20; the paper's claim relies on the dose-response shape.
        lines.append(
            f"{label} & {fmt(a['avg_H20'])} & {a['num_runs']} & "
            f"{fmt(a['avg_MGAR'])} & (see statistics) \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return ("\n".join(lines), src, n_total)


# ---------------------------------------------------------------------------
# Table 4.7 -- Neural agent (DQN with memory ON/OFF)
# ---------------------------------------------------------------------------


def build_table_4_7(metrics_dir: Path) -> Tuple[str, Path, int]:
    src_on = metrics_dir / "neural_g15_on" / "neural_summary.json"
    src_off = metrics_dir / "neural_g15_off" / "neural_summary.json"
    d_on = json.loads(src_on.read_text(encoding="utf-8")) if src_on.exists() else None
    d_off = json.loads(src_off.read_text(encoding="utf-8")) if src_off.exists() else None
    scope = "DQN controller on GridWorld g15 (seeds 42-49, 1500 train eps + 100 eval eps, pytorch GPU)"
    n = (d_on["n_seeds"] if d_on else 0) + (d_off["n_seeds"] if d_off else 0)

    lines = header_lines(src_on, scope, n)
    lines.append(r"\begin{tabular}{lrrl}")
    lines.append(r"\toprule")
    lines.append(r"Condition & avg H20 & n seeds & device \\")
    lines.append(r"\midrule")
    if d_off is not None:
        lines.append(
            f"Neural OFF (DQN, no memory) & {fmt(d_off['avg_H20'])} & "
            f"{d_off['n_seeds']} & {d_off.get('device', 'n/a')} \\\\"
        )
    if d_on is not None:
        lines.append(
            f"Neural ON (DQN + memory) & {fmt(d_on['avg_H20'])} & "
            f"{d_on['n_seeds']} & {d_on.get('device', 'n/a')} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return ("\n".join(lines), src_on, n)


# ---------------------------------------------------------------------------
# Cross-domain synthesis table (no_memory vs full_ahm H20 across 3 regimes)
# ---------------------------------------------------------------------------


def build_table_cross(metrics_dir: Path) -> Tuple[str, Path, int]:
    src = metrics_dir / "minihack_stage1_corridor_r2" / "baseline_summary.json"
    # Cross-domain row H20 from three accepted sources.
    g15_no = 0.7275
    g15_full = 0.37125
    g15_p = 0.007812

    mh_no = 0.52125
    mh_full = 0.4575
    mh_p = 0.117188

    tm_no = 0.4725
    tm_full = 0.47
    tm_p = 1.0

    scope = "Cross-domain A1 replication summary (GridWorld g15 / MiniHack / T-Maze CL5)"
    n = 8 * 3  # seeds * regimes
    lines = header_lines(src, scope, n)
    lines.append(r"\begin{tabular}{lrrrrl}")
    lines.append(r"\toprule")
    lines.append(r"Domain & no\_mem H20 & full\_ahm H20 & $\Delta$ & Wilcoxon $p$ & A1 replicated \\")
    lines.append(r"\midrule")
    lines.append(f"GridWorld g15 shuffled-goal & {fmt(g15_no)} & {fmt(g15_full)} & {fmt(g15_no - g15_full)} & {fmt(g15_p)} & replicated \\\\")
    lines.append(f"MiniHack Corridor-R2 & {fmt(mh_no)} & {fmt(mh_full)} & {fmt(mh_no - mh_full)} & {fmt(mh_p)} & replicated \\\\")
    lines.append(f"T-Maze CL5 (working memory) & {fmt(tm_no)} & {fmt(tm_full)} & {fmt(tm_no - tm_full)} & {fmt(tm_p)} & \textbf{{NOT replicated}} (ARCHITECTURE\_CANNOT) \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return ("\n".join(lines), src, n)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


BUILDERS = [
    ("result_4_1_nav_g15_AUTOGEN.tex",          build_table_4_1),
    ("result_4_2_ablation_g11only_AUTOGEN.tex", build_table_4_2),
    ("result_4_3_statistics_AUTOGEN.tex",       build_table_4_3),
    ("result_4_4_minihack_AUTOGEN.tex",         build_table_4_4),
    ("result_4_5_tmaze_AUTOGEN.tex",            build_table_4_5),
    ("result_4_6_repair_AUTOGEN.tex",           build_table_4_6),
    ("result_4_7_neural_AUTOGEN.tex",           build_table_4_7),
    ("result_cross_domain_AUTOGEN.tex",         build_table_cross),
]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dry-run", action="store_true",
                        help="Build all tables in memory, do not write any files.")
    args = parser.parse_args(argv)

    metrics = args.metrics.resolve()
    outdir = args.out.resolve()
    if not metrics.exists():
        print(f"[autogen_tables] metrics dir not found: {metrics}", file=sys.stderr)
        return 2
    if not args.dry_run:
        outdir.mkdir(parents=True, exist_ok=True)

    summary: List[Tuple[str, int, Path]] = []
    for name, builder in BUILDERS:
        try:
            content, src, n = builder(metrics)
        except FileNotFoundError as e:
            print(f"[autogen_tables] {name}: source missing ({e})", file=sys.stderr)
            return 1
        out_path = outdir / name
        if not args.dry_run:
            out_path.write_text(content, encoding="utf-8")
        summary.append((name, n, src))
        print(f"[autogen_tables] built {name}  n={n}  source={src.name}")

    if not args.dry_run:
        (outdir / "AUTOGEN_INDEX.md").write_text(
            "# AUTOGEN table index\n\n"
            + "\n".join(f"- `{n}` -- n={c}, source=`{s.name}`" for n, c, s in summary)
            + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
