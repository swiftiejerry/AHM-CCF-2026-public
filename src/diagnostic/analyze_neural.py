"""Paired analysis: neural DQN ON vs OFF on g15 H20.

Reads neural_g15_off / neural_g15_on summaries, runs paired Wilcoxon
+ bootstrap CI on per-seed H20, and emits the verdict
(MEMORY_HARMFUL_REPLICATED / CAPACITY_DEPENDENT / NOT_SIGNIFICANT).
"""
import json, sys
import numpy as np
from scipy import stats

BASE = "results/metrics"
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49]


def load(mode):
    s = json.load(open(f"{BASE}/neural_g15_{mode}/neural_summary.json", encoding="utf-8"))
    h = {int(k): v for k, v in s["per_seed_H20"].items()}
    return s, np.array([h[seed] for seed in SEEDS])


def main():
    soff, off = load("off")
    son, on = load("on")
    print("=== NEURAL DQN g15: ON vs OFF (paired, 8 seeds) ===")
    print("seeds       :", SEEDS)
    print("OFF H20     :", list(off), "mean=%.4f" % off.mean())
    print("ON  H20     :", list(on), "mean=%.4f" % on.mean())
    d = on - off
    print("delta(ON-OFF):", [round(x, 3) for x in d], "mean=%.4f" % d.mean())
    print("sign ON<OFF (harmful) in %d/8 ; ON>OFF in %d/8" % (int(np.sum(on < off)), int(np.sum(on > off))))
    print("OFF integrity:", soff["integrity_gate"]["all_passed"], "| ON integrity:", son["integrity_gate"]["all_passed"])
    print("OFF seeds_match:", soff["integrity_gate"]["seeds_match"], "| ON seeds_match:", son["integrity_gate"]["seeds_match"])

    if np.all(d == 0):
        print("all deltas zero -> NOT_SIGNIFICANT")
        verdict = "NOT_SIGNIFICANT"
    else:
        # two-sided + directional Wilcoxon
        w_two, p_two = stats.wilcoxon(on, off)
        w_less, p_less = stats.wilcoxon(on, off, alternative="less")  # ON < OFF (harmful)
        rng = np.random.default_rng(42)
        boot = [np.mean(rng.choice(d, size=len(d), replace=True)) for _ in range(10000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print("Wilcoxon two-sided p=%.4f" % p_two)
        print("Wilcoxon (ON<OFF harmful) p=%.4f" % p_less)
        print("bootstrap 95%% CI of mean delta = [%.4f, %.4f]" % (lo, hi))
        harmful_sign = int(np.sum(on < off))
        if p_less < 0.05 and hi < 0 and harmful_sign >= 6:
            verdict = "MEMORY_HARMFUL_REPLICATED"
        elif p_two >= 0.05:
            verdict = "CAPACITY_DEPENDENT (ON approx OFF -> neural agent learned to ignore harmful memory)"
        elif on.mean() > off.mean():
            verdict = "CAPACITY_DEPENDENT (ON > OFF)"
        else:
            verdict = "NOT_SIGNIFICANT"
    print("VERDICT=", verdict)


if __name__ == "__main__":
    main()
