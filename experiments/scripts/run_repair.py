"""Diagnosis-driven repair runner.

Reuses the EXACT baseline per-run functions so that, with repair switches OFF,
output is byte-identical to the baselines:
  * Fix A (navigation): run_recovery_stage1.run_single_config  (g15 shuffled_goal)
  * Fix B (working memory): run_tmaze.run_single                (T-Maze cl=5)

The ONLY variable between OFF and ON is the repair switch on the AgentConfig.

Usage:
  python run_repair.py --fix a --mode off --output-dir <dir>
  python run_repair.py --fix a --mode on  --gate-k 3 --output-dir <dir>
  python run_repair.py --fix b --mode off --output-dir <dir>
  python run_repair.py --fix b --mode on  --output-dir <dir>
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from datetime import datetime, timezone

# Ensure project root is on sys.path so `src` package is importable
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.agents.ahm_agent import ALL_CONFIGS
# Note: run_recovery_stage1 module not yet available in src/
# from src.diagnostic import run_recovery_stage1 as rrs
# For now, import run_tmaze from the experiments scripts
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_tmaze as rtm

SEEDS = [42, 43, 44, 45, 46, 47, 48, 49]
CONFIGS = ["no_memory", "flat_retrieval", "static_hierarchy", "full_ahm"]
EPISODES = 100


def parse_args():
    p = argparse.ArgumentParser(description="Repair runner")
    p.add_argument("--fix", choices=["a", "b"], required=True)
    p.add_argument("--mode", choices=["off", "on"], required=True)
    p.add_argument("--gate-k", type=int, default=3, help="Fix A retrieval_gate_k when ON")
    p.add_argument("--configs", nargs="+", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--episodes", type=int, default=EPISODES)
    p.add_argument("--output-dir", type=str, required=True)
    return p.parse_args()


def _switched_config(name: str, fix: str, mode: str, gate_k: int):
    """Clone an authorized config and flip exactly one repair switch (or none)."""
    cfg = copy.deepcopy(ALL_CONFIGS[name])
    if mode == "on" and name == "full_ahm":
        if fix == "a":
            cfg.retrieval_gate_k = gate_k
        elif fix == "b":
            cfg.clue_in_key = True
    return cfg


def _run_fix_a(configs, seeds, episodes, out_dir, fix, mode, gate_k):
    """Navigation g15 shuffled_goal, reusing run_recovery_stage1.run_single_config."""
    os.makedirs(out_dir, exist_ok=True)
    plan = rrs.Stage1Plan(
        env_mode="grid",
        configs={k: _switched_config(k, fix, mode, gate_k) for k in configs},
        grid_sizes=[15],
        seeds=seeds,
        episodes_per_run=episodes,
        output_dir=out_dir,
        summary_filename="repair_summary.json",
        summary_aliases=[],
        task_variant=rrs.GRID_TASK_VARIANT,
        task_name=None,
    )
    runs = []
    for cname, cfg in plan.configs.items():
        for seed in seeds:
            r = rrs.run_single_config(plan, cname, cfg, 15, seed)
            runs.append({
                "config_name": cname, "seed": seed,
                "h5": r["h5"], "h10": r["h10"], "h20": r["h20"],
                "mgar": r["mgar"], "mono": r["mono"], "pass": r["pass"],
                "resumed": r["resumed"], "episodes": r["episodes"],
            })
            print(f"  {cname:>16} s{seed}: H20={r['h20']:.4f} MGAR={r['mgar']:.4f} {'RESUMED' if r['resumed'] else 'DONE'}")
    return runs


def _run_fix_b(configs, seeds, episodes, out_dir, fix, mode, gate_k):
    """T-Maze cl=5, reusing run_tmaze.run_single."""
    from pathlib import Path
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    runs = []
    for cname in configs:
        cfg = _switched_config(cname, fix, mode, gate_k)
        for seed in seeds:
            agg = rtm.run_single(cname, cfg, 5, 50, seed, episodes, od)
            runs.append({
                "config_name": cname, "seed": seed,
                "h5": agg["h5_success_rate"], "h10": agg["h10_success_rate"],
                "h20": agg["h20_success_rate"], "mgar": agg["mgar"],
                "mono": agg.get("monotonicity_passed", True), "pass": agg["pass"],
                "resumed": agg.get("resumed", False), "episodes": agg.get("num_episodes", episodes),
            })
            print(f"  {cname:>16} s{seed}: H20={agg['h20_success_rate']:.4f} MGAR={agg['mgar']:.4f}")
    return runs


def main():
    args = parse_args()
    configs = args.configs or CONFIGS
    seeds = args.seeds or SEEDS
    episodes = args.episodes
    out_dir = os.path.abspath(args.output_dir)

    print(f"Repair runner: fix={args.fix} mode={args.mode} gate_k={args.gate_k if args.mode=='on' and args.fix=='a' else '-'}")
    print(f"Configs={configs} seeds={seeds} episodes={episodes}")
    print(f"Output: {out_dir}")

    if args.fix == "a":
        runs = _run_fix_a(configs, seeds, episodes, out_dir, args.fix, args.mode, args.gate_k)
        task = "grid_g15_shuffled_goal"
    else:
        runs = _run_fix_b(configs, seeds, episodes, out_dir, args.fix, args.mode, args.gate_k)
        task = "tmaze_cl5"

    per_config = {}
    for c in configs:
        cr = [r for r in runs if r["config_name"] == c]
        if cr:
            per_config[c] = {
                "avg_H5": round(sum(r["h5"] for r in cr) / len(cr), 6),
                "avg_H10": round(sum(r["h10"] for r in cr) / len(cr), 6),
                "avg_H20": round(sum(r["h20"] for r in cr) / len(cr), 6),
                "avg_MGAR": round(sum(r["mgar"] for r in cr) / len(cr), 6),
                "num_runs": len(cr),
                "per_seed_H20": {r["seed"]: r["h20"] for r in cr},
            }

    ig = {"checks": {}}
    ig["checks"]["runs"] = len(runs) == len(configs) * len(seeds)
    ig["checks"]["failed_zero"] = sum(1 for r in runs if not r["pass"]) == 0
    ig["checks"]["resumed_zero"] = sum(1 for r in runs if r["resumed"]) == 0
    ig["checks"]["h20_numeric"] = all(isinstance(r["h20"], (int, float)) for r in runs)
    ig["checks"]["monotonicity"] = all(r["mono"] for r in runs)
    ig["checks"]["no_memory_mgar_zero"] = all(r["mgar"] == 0 for r in runs if r["config_name"] == "no_memory")
    ig["all_passed"] = all(ig["checks"].values())

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "phase": "repair",
        "fix": args.fix, "mode": args.mode,
        "gate_k": args.gate_k if (args.mode == "on" and args.fix == "a") else None,
        "task": task,
        "configs": configs, "seeds": seeds, "episodes_per_run": episodes,
        "total_runs": len(runs), "expected_runs": len(configs) * len(seeds),
        "total_episodes": sum(r["episodes"] for r in runs),
        "passed": sum(1 for r in runs if r["pass"]),
        "failed": sum(1 for r in runs if not r["pass"]),
        "resumed": sum(1 for r in runs if r["resumed"]),
        "per_config_averages": per_config,
        "integrity_gate": ig,
        "runs": runs,
    }
    with open(os.path.join(out_dir, "repair_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nrepair_summary.json written. integrity_gate.all_passed={ig['all_passed']}")
    for c in configs:
        if c in per_config:
            print(f"  {c:>16}: avg_H20={per_config[c]['avg_H20']:.4f}")


if __name__ == "__main__":
    main()
