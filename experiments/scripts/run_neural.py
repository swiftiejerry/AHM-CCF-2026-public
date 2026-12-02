"""Neural DQN runner.

Trains DQN OFF (pure neural) or ON (retrieval memory) on g15, 8 seeds (42-49),
writes per-seed raw (train curve + eval), agg, and a summary with paired-ready
per-seed H20. The ONLY difference between OFF and ON runs is --memory.

Run:
  python run_neural.py --mode off --out <dir>
  python run_neural.py --mode on  --out <dir>
"""
from __future__ import annotations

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

import torch
from src.agents.neural_agent import DQNConfig, train_dqn, input_dim

SEEDS = [42, 43, 44, 45, 46, 47, 48, 49]


def parse_args():
    p = argparse.ArgumentParser(description="Neural DQN runner")
    p.add_argument("--mode", choices=["off", "on"], required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--train-episodes", type=int, default=1500)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main():
    args = parse_args()
    seeds = args.seeds or SEEDS
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    use_memory = (args.mode == "on")

    device = "cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    print(f"Neural agent runner: mode={args.mode} use_memory={use_memory} device={device}")
    print(f"interpreter={sys.executable} torch={torch.__version__} cuda={torch.cuda.is_available()}")
    print(f"seeds={seeds} train_eps={args.train_episodes} input_dim={input_dim(use_memory)}")

    runs = []
    t0 = time.time()
    for seed in seeds:
        cfg = DQNConfig(use_memory=use_memory, train_episodes=args.train_episodes, device=device)
        curve, ev, in_dim = train_dqn(cfg, seed, eval_episodes=args.eval_episodes)
        raw = {
            "seed": seed, "mode": args.mode, "use_memory": use_memory,
            "input_dim": in_dim,
            "train_curve": [{"episode": e, "avg_reward": r, "success_rate": s} for (e, r, s) in curve],
            "eval": ev,
            "hyperparams": {
                "hidden": cfg.hidden, "lr": cfg.lr, "gamma": cfg.gamma,
                "epsilon_start": cfg.epsilon_start, "epsilon_end": cfg.epsilon_end,
                "epsilon_decay_steps": cfg.epsilon_decay_steps, "buffer_size": cfg.buffer_size,
                "batch_size": cfg.batch_size, "target_update": cfg.target_update,
                "train_episodes": cfg.train_episodes, "warmup": cfg.warmup,
                "grid_size": cfg.grid_size, "max_steps": cfg.max_steps,
            },
        }
        with open(os.path.join(out, f"raw_{args.mode}_g15_s{seed}.json"), "w", encoding="utf-8") as f:
            json.dump(raw, f, indent=2, ensure_ascii=False)
        agg = {
            "seed": seed, "mode": args.mode,
            "h5_success_rate": ev["h5_success_rate"],
            "h10_success_rate": ev["h10_success_rate"],
            "h20_success_rate": ev["h20_success_rate"],
            "success_rate": ev["success_rate"],
            "final_train_success": curve[-1][2] if curve else None,
            "input_dim": in_dim,
        }
        with open(os.path.join(out, f"agg_{args.mode}_g15_s{seed}.json"), "w", encoding="utf-8") as f:
            json.dump(agg, f, indent=2, ensure_ascii=False)
        runs.append(agg)
        print(f"  seed={seed}: H20={ev['h20_success_rate']:.4f} succ={ev['success_rate']:.4f} "
              f"final_train_succ={curve[-1][2] if curve else 'NA'} in_dim={in_dim}")

    h20s = [r["h20_success_rate"] for r in runs]
    avg_h20 = sum(h20s) / len(h20s)
    ig = {
        "seeds_match": sorted([r["seed"] for r in runs]) == sorted(seeds),
        "n_seeds": len(runs),
        "h20_numeric": all(isinstance(r["h20_success_rate"], (int, float)) for r in runs),
        "monotonic": all(r["h5_success_rate"] <= r["h10_success_rate"] <= r["h20_success_rate"] for r in runs),
    }
    ig["all_passed"] = bool(ig["seeds_match"] and ig["h20_numeric"] and ig["monotonic"])
    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "phase": "neural", "mode": args.mode, "use_memory": use_memory,
        "task": "g15_shuffled_goal", "device": device,
        "interpreter": sys.executable, "torch": torch.__version__,
        "seeds": seeds, "n_seeds": len(runs),
        "train_episodes": args.train_episodes, "eval_episodes": args.eval_episodes,
        "input_dim": input_dim(use_memory),
        "avg_H20": round(avg_h20, 6),
        "per_seed_H20": {r["seed"]: r["h20_success_rate"] for r in runs},
        "integrity_gate": ig,
        "elapsed_seconds": round(time.time() - t0, 1),
        "runs": runs,
    }
    with open(os.path.join(out, "neural_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nneural_summary.json written. avg_H20={avg_h20:.4f} integrity={ig['all_passed']} "
          f"elapsed={summary['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
