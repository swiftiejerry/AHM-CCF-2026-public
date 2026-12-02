#!/bin/bash
# Run all core experiments for the AHM diagnostic framework
set -e

echo "=== Stage 1: Navigation Baseline ==="
python experiments/scripts/run_navigation.py

echo "=== Stage 2: Diagnostic Trace ==="
python experiments/scripts/run_diagnosis.py

echo "=== Stage 3: Repair ==="
python experiments/scripts/run_repair.py

echo "=== All experiments complete ==="
