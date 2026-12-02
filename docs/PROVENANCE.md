# Data Provenance

This document maps every quantitative claim in the paper to its source data file.

## Navigation (Section 4.1)

| Claim | Value | Source File |
|-------|-------|-------------|
| no_memory H20 (g15) | 0.728 | `results/metrics/navigation_harm.json` |
| full_ahm H20 (g15) | 0.371 | `results/metrics/navigation_harm.json` |
| flat_retrieval H20 (g15) | 0.254 | `results/metrics/navigation_harm.json` |
| static_hierarchy H20 (g15) | 0.315 | `results/metrics/navigation_harm.json` |
| Δ (no_memory − full_ahm) | −0.356 | Computed from above |
| p-value (paired bootstrap) | 0.008 | `results/metrics/statistics_summary.json` |

## Ablation (Section 4.2)

| Claim | Value | Source File |
|-------|-------|-------------|
| no_override H20 (g11) | 0.366 | `results/metrics/ablation_panel.json` |
| no_semantic H20 (g11) | 0.235 | `results/metrics/ablation_panel.json` |
| no_episodic H20 (g11) | 0.361 | `results/metrics/ablation_panel.json` |
| no_procedural H20 (g11) | 0.385 | `results/metrics/ablation_panel.json` |
| no_consolidation H20 (g11) | 0.309 | `results/metrics/ablation_panel.json` |
| full_ahm H20 (g11) | 0.170 | `results/metrics/ablation_panel.json` |
| no_memory H20 (g11) | 0.346 | `results/metrics/ablation_panel.json` |

## Statistics (Section 4.3)

| Claim | Value | Source File |
|-------|-------|-------------|
| g15 Δ | 0.356 | `results/metrics/statistics_summary.json` |
| g15 p-value | 0.008 | `results/metrics/statistics_summary.json` |
| g11 Δ | 0.176 | `results/metrics/statistics_summary.json` |
| g11 p-value | 0.055 | `results/metrics/statistics_summary.json` |
| MiniHack Δ | 0.064 | `results/metrics/statistics_summary.json` |
| MiniHack p-value | 0.117 | `results/metrics/statistics_summary.json` |
| T-Maze Δ | 0.003 | `results/metrics/statistics_summary.json` |
| T-Maze p-value | 0.703 | `results/metrics/statistics_summary.json` |

## Cross-Domain (Section 4.4)

| Claim | Value | Source File |
|-------|-------|-------------|
| MiniHack no_memory H20 | 0.521 | `results/metrics/crossdomain_minihack.json` |
| MiniHack full_ahm H20 | 0.458 | `results/metrics/crossdomain_minihack.json` |

## Working Memory (Section 4.5)

| Claim | Value | Source File |
|-------|-------|-------------|
| T-Maze no_memory H20 (CL5) | 0.473 | `results/metrics/working_memory_tmaze.json` |
| T-Maze full_ahm H20 (CL5) | 0.470 | `results/metrics/working_memory_tmaze.json` |

## Repair (Section 4.6)

| Claim | Value | Source File |
|-------|-------|-------------|
| OFF (k=None) H20 | 0.371 | `results/metrics/repair_dose_response.json` |
| ON k=2 H20 | 0.410 | `results/metrics/repair_dose_response.json` |
| ON k=3 H20 | 0.414 | `results/metrics/repair_dose_response.json` |
| ON k=5 H20 | 0.556 | `results/metrics/repair_dose_response.json` |
| ON k=8 H20 | 0.628 | `results/metrics/repair_dose_response.json` |
| Repair p-value (k=5) | 0.004 | `results/metrics/repair_dose_response.json` |

## Capacity Dependence (Section 4.7)

| Claim | Value | Source File |
|-------|-------|-------------|
| DQN OFF H20 | 0.854 | `results/metrics/capacity_dependent.json` |
| DQN ON H20 | 0.855 | `results/metrics/capacity_dependent.json` |
| DQN Δ | +0.001 | Computed from above |
| DQN p-value | 1.000 | Wilcoxon test |

## Notes

- All H20 values are averaged over 8 seeds (42-49) unless otherwise noted.
- Statistical tests use paired bootstrap with Holm correction.
- The `task_summary.csv` in `results/metrics/` provides a single-table overview.
- Raw per-seed data is available upon request (not included due to size).
