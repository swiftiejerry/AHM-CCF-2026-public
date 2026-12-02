# Reproduction Guide

## Environment Setup

```bash
conda create -n ahm python=3.10 -y
conda activate ahm
pip install -r requirements.txt
```

### MiniHack (Optional)

MiniHack requires a Linux environment with NLE installed:

```bash
pip install nle minihack
```

See the MiniHack documentation for Docker-based setup if you are on Windows/macOS.

---

## Quick Start (5 minutes)

Run a small-scale diagnostic probe:

```bash
# Stage 1: Navigation baseline (3 seeds, 100 episodes each)
python experiments/scripts/run_navigation.py --grid-size 15 --seeds 42 43 44 --episodes 100

# Stage 2: Diagnostic trace
python experiments/scripts/run_diagnosis.py --task-variant navigation --grids 15

# Stage 3: Repair probe
python experiments/scripts/run_repair.py --task-variant navigation --grid-size 15
```

---

## Full Reproduction

The complete experiment suite uses 8 seeds (42-49) and multiple grid sizes:

```bash
bash experiments/scripts/run_all.sh
```

### Expected Runtime

| Experiment | Seeds | Episodes/Seed | Approx. Time |
|-----------|-------|---------------|-------------|
| Navigation (g8/g11/g15/g20) | 8 | 100 | ~30 min |
| Ablation (g11) | 8 | 100 | ~20 min |
| MiniHack Corridor | 8 | 100 | ~2 hr |
| T-Maze (CL5/CL7) | 8 | 100 | ~15 min |
| Repair (k-sweep) | 8 | 100 | ~1 hr |
| Neural (DQN) | 8 | 1500 train + 100 eval | ~4 hr |

Total: approximately 8-10 hours on a single GPU/CPU.

---

## Verifying Results

All numbers in the paper can be verified against the summary JSON files in `results/metrics/`:

```bash
# Check navigation harm
python -c "import json; d=json.load(open('results/metrics/navigation_harm.json')); print(d)"

# Check statistical tests
python -c "import json; d=json.load(open('results/metrics/statistics_summary.json')); print(d)"
```

See [docs/PROVENANCE.md](PROVENANCE.md) for the full claim-to-data mapping.

---

## Regenerating Tables and Figures

```bash
# Auto-generate result tables
python src/diagnostic/autogen_tables.py

# Regenerate figures
python paper/scripts/fig1_framework_pipeline.py
python paper/scripts/fig2_g15_harm_boxplot.py
python paper/scripts/fig3_repair_dose_response.py
python paper/scripts/fig4_capacity_dependent.py
python paper/scripts/fig5_task_suite_overview.py
```
