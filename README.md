# Disentangling Coupling, Dosage, and Evaluation Artifacts in Hierarchical Associative Memory for Spatial Navigation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24745586.svg)](https://doi.org/10.5281/zenodo.24745586)

**[Preprint — Under Review]**

> **TL;DR**: First auditable diagnostic protocol for hierarchical memory in RL
> agents. Memory significantly *harms* navigation (H20 0.728→0.371, Δ=−0.356,
> p=0.008); is *inert* on working memory; harm is *repairable* (dose-response
> p=0.004) and *capacity-dependent* (learnable agents ignore it).

[📊 Results](#key-results) · [🔬 Reproduce](docs/REPRODUCE.md) · [🧭 Framework](docs/FRAMEWORK.md)

---

## Key Results

| Task | No-Memory H20 | Full-AHM H20 | Δ | p-value | Verdict |
|------|:---:|:---:|:---:|:---:|:---:|
| Navigation (g15) | 0.728 | 0.371 | −0.356 | 0.008 | **Memory Hurts** |
| Ablation (g11) | 0.346 | 0.170 | −0.176 | 0.055 | Not Significant |
| MiniHack Corridor | 0.521 | 0.458 | −0.064 | 0.117 | Not Significant |
| T-Maze CL5 | 0.473 | 0.470 | −0.003 | 0.703 | Not Significant |
| Synthetic Conflict | 0.670 | 0.305 | −0.365 | <0.001 | Memory Hurts (controlled, seed-sensitive)† |

> † The synthetic-conflict task exhibits strong but **seed-sensitive** harm and is
> reported as a *controlled existence case*, not a primary empirical claim. The
> primary harm result is the GridWorld g15 navigation task. See `docs/PROVENANCE.md`
> and the paper's Limitations section. The g11 ablation panel likewise does not
> single out any single component as the dominant harm source.

**Three findings**: (1) Memory hurts when retrieval conflicts with task policy; (2) harm is absent on working-memory tasks; (3) harm is repairable via retrieval gating and capacity-dependent.

---

## Three-Stage Diagnostic Framework

```
Stage 1: BASELINE     Stage 2: DIAGNOSIS      Stage 3: REPAIR
 ┌──────────┐         ┌──────────────┐        ┌──────────────┐
 │ Run all  │ ──GO──▶ │ Ablate +     │ ──GO──▶│ Override     │
 │ configs  │         │ Trace harm   │        │ retrieval    │
 └──────────┘         └──────────────┘        └──────────────┘
                      STOP if no signal       STOP if not repairable
```

See [docs/FRAMEWORK.md](docs/FRAMEWORK.md) for full pipeline details.

---

## Installation

```bash
conda create -n ahm python=3.10 -y
conda activate ahm
pip install -r requirements.txt
```

For MiniHack experiments, additional setup is required (see [docs/REPRODUCE.md](docs/REPRODUCE.md)).

---

## Quick Start

Run a 5-minute diagnostic probe on GridWorld g15:

```bash
python experiments/scripts/run_navigation.py --grid-size 15 --seeds 42 43 44 --episodes 100
python experiments/scripts/run_diagnosis.py --task-variant navigation --grids 15
```

---

## Reproduction

Full experiment reproduction guide: [docs/REPRODUCE.md](docs/REPRODUCE.md)

---

## Repository Structure

```
├── src/                # Core implementation
│   ├── agents/         # AHM agent, memory, DQN, LSTM-DQN
│   ├── environments/   # GridWorld, MiniHack, T-Maze, Synthetic
│   ├── diagnostic/     # Ablation, trace, statistics
│   ├── repair/         # Retrieval gate, gate policy
│   └── schema.py       # Data schemas
├── experiments/        # Experiment scripts and configs
│   └── scripts/        # run_navigation, run_diagnosis, run_repair
├── results/            # Aggregated results
│   ├── metrics/        # Core JSON + task_summary.csv
│   └── figures/        # Result figures
├── memory_diagnostics/ # CLI diagnostic tool
├── docs/               # Documentation
└── tests/              # Test suite
```

*Note: The accompanying manuscript PDF is under preprint review and archived separately.*

---

## Citation

```bibtex
@software{zuo2026ahmdisentangling,
  title={Disentangling Coupling, Dosage, and Evaluation Artifacts in Hierarchical Associative Memory for Spatial Navigation},
  author={Zuo, Dian-Dian},
  year={2026},
  publisher={Zenodo},
  version={v1.0.0},
  doi={10.5281/zenodo.24745586},
  url={https://doi.org/10.5281/zenodo.24745586}
}
```

---

## License

This project is licensed under the [MIT License](LICENSE).
