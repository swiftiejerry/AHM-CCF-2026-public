"""Tests for Synthetic Retrieval-Conflict Probe (P0-P7)."""

import sys
import os
import json
import tempfile
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.environments.env_synthetic_conflict import SyntheticRetrievalConflictEnv, run_synthetic_episode
try:
    from src.runners.synthetic_conflict_probe import (
        run_probe_config,
        evaluate_probes,
        run_variant,
        VARIANTS,
        PROBE_SEEDS,
        PROBE_EPISODES,
    )
except ImportError:
    # Runner script not available in public release; define fallback constants
    # so that the test module can still be collected.
    run_probe_config = None  # type: ignore
    evaluate_probes = None  # type: ignore
    run_variant = None  # type: ignore
    VARIANTS = {}  # type: ignore
    PROBE_SEEDS = [42, 43, 44, 45, 46, 47, 48, 49]
    PROBE_EPISODES = 50


class TestProbeConfig:
    """Test individual probe configuration runs."""

    @pytest.mark.skipif(run_probe_config is None, reason="runner not available in public release")
    def test_no_memory_probe(self):
        result = run_probe_config(
            "no_memory", "none", [42], 10,
            VARIANTS["v1a"],
        )
        assert result["simulation_mode"] == "no_memory"
        assert result["total_episodes"] == 10
        assert 0 <= result["h20_mean"] <= 1.0

    @pytest.mark.skipif(run_probe_config is None, reason="runner not available in public release")
    def test_flat_retrieval_probe(self):
        result = run_probe_config(
            "flat_retrieval", "none", [42], 10,
            VARIANTS["v1a"],
        )
        assert result["simulation_mode"] == "flat_retrieval"
        assert result["total_episodes"] == 10

    @pytest.mark.skipif(run_probe_config is None, reason="runner not available in public release")
    def test_full_ahm_probe(self):
        result = run_probe_config(
            "full_ahm", "none", [42], 10,
            VARIANTS["v1a"],
        )
        assert result["simulation_mode"] == "full_ahm"
        assert result["total_episodes"] == 10

    @pytest.mark.skipif(run_probe_config is None, reason="runner not available in public release")
    def test_gated_probe(self):
        result = run_probe_config(
            "full_ahm", "ignore_all", [42], 10,
            VARIANTS["v1a"],
        )
        assert result["total_episodes"] == 10


@pytest.mark.skipif(evaluate_probes is None, reason="runner not available in public release")
class TestProbeEvaluation:
    """Test P0-P7 evaluation logic."""

    def _make_mock_results(self, nomem_h20=0.5, flatret_h20=0.3, fullahm_h20=0.35,
                           gated_h20=0.5, conflict_frac=0.5, path_len=10):
        return {
            "nomem": {
                "h20_mean": nomem_h20,
                "mean_path_length": path_len,
                "conflict_episode_fraction": 0.0,
                "total_episodes": 400,
                "num_successful": 200,
                "simulation_mode": "no_memory",
                "gate_mode": "none",
                "episodes": [],
                "step_diagnostics": [],
            },
            "flatret": {
                "h20_mean": flatret_h20,
                "mean_path_length": 12,
                "conflict_episode_fraction": conflict_frac,
                "total_episodes": 400,
                "num_successful": 150,
                "simulation_mode": "flat_retrieval",
                "gate_mode": "none",
                "episodes": [],
                "step_diagnostics": [
                    {"dist_to_goal": 2, "steps_remaining": 28, "is_at_trap": True,
                     "retrieval_action": 3, "controller_action": 0, "final_action": 3,
                     "override_decision": "allow", "failure_label": "TRAP_TRIGGERED",
                     "memory_reads": 1, "memory_writes": 1, "retrieval_age": 5,
                     "tier_selected": "flat", "env_executed_action": 3,
                     "passed_action": 3},
                ],
            },
            "fullahm": {
                "h20_mean": fullahm_h20,
                "mean_path_length": 11,
                "conflict_episode_fraction": 0.4,
                "total_episodes": 400,
                "num_successful": 160,
                "simulation_mode": "full_ahm",
                "gate_mode": "none",
                "episodes": [],
                "step_diagnostics": [],
            },
            "gated": {
                "h20_mean": gated_h20,
                "mean_path_length": 10,
                "conflict_episode_fraction": 0.0,
                "total_episodes": 400,
                "num_successful": 200,
                "simulation_mode": "full_ahm",
                "gate_mode": "ignore_all",
                "episodes": [],
                "step_diagnostics": [],
            },
        }

    def test_p0_goldilocks_pass(self):
        r = self._make_mock_results(nomem_h20=0.5)
        probes = evaluate_probes(r["nomem"], r["flatret"], r["fullahm"], r["gated"])
        assert probes["P0_nomem_goldilocks"]["verdict"] == "PASS"

    def test_p0_floor(self):
        r = self._make_mock_results(nomem_h20=0.2)
        probes = evaluate_probes(r["nomem"], r["flatret"], r["fullahm"], r["gated"])
        assert probes["P0_nomem_goldilocks"]["verdict"] == "FLOOR"

    def test_p0_ceiling(self):
        r = self._make_mock_results(nomem_h20=0.8)
        probes = evaluate_probes(r["nomem"], r["flatret"], r["fullahm"], r["gated"])
        assert probes["P0_nomem_goldilocks"]["verdict"] == "CEILING"

    def test_p1_path_sanity_pass(self):
        r = self._make_mock_results(path_len=10)
        probes = evaluate_probes(r["nomem"], r["flatret"], r["fullahm"], r["gated"])
        assert probes["P1_nomem_path_sanity"]["verdict"] == "PASS"

    def test_p1_path_too_short(self):
        r = self._make_mock_results(path_len=3)
        probes = evaluate_probes(r["nomem"], r["flatret"], r["fullahm"], r["gated"])
        assert probes["P1_nomem_path_sanity"]["verdict"] == "FAIL"

    def test_p2_conflict_trigger_pass(self):
        r = self._make_mock_results(conflict_frac=0.5)
        probes = evaluate_probes(r["nomem"], r["flatret"], r["fullahm"], r["gated"])
        assert probes["P2_retrieval_conflict_trigger"]["verdict"] == "PASS"

    def test_p2_conflict_trigger_fail(self):
        r = self._make_mock_results(conflict_frac=0.1)
        probes = evaluate_probes(r["nomem"], r["flatret"], r["fullahm"], r["gated"])
        assert probes["P2_retrieval_conflict_trigger"]["verdict"] == "FAIL"

    def test_p3_signal_present_pass(self):
        r = self._make_mock_results(nomem_h20=0.5, flatret_h20=0.3)
        probes = evaluate_probes(r["nomem"], r["flatret"], r["fullahm"], r["gated"])
        assert probes["P3_signal_present"]["verdict"] == "PASS"

    def test_p3_signal_missing(self):
        r = self._make_mock_results(nomem_h20=0.5, flatret_h20=0.48)
        probes = evaluate_probes(r["nomem"], r["flatret"], r["fullahm"], r["gated"])
        assert probes["P3_signal_present"]["verdict"] == "FAIL"

    def test_p4_fullahm_not_broken(self):
        r = self._make_mock_results()
        probes = evaluate_probes(r["nomem"], r["flatret"], r["fullahm"], r["gated"])
        assert probes["P4_fullahm_not_broken"]["verdict"] == "PASS"

    def test_p5_memory_hurts(self):
        r = self._make_mock_results(nomem_h20=0.5, flatret_h20=0.3, conflict_frac=0.5)
        probes = evaluate_probes(r["nomem"], r["flatret"], r["fullahm"], r["gated"])
        assert probes["P5_memory_contribution_interpretable"]["signal_class"] == "MEMORY_HURTS"
        assert probes["P5_memory_contribution_interpretable"]["verdict"] == "PASS"

    def test_p5_memory_helps(self):
        r = self._make_mock_results(nomem_h20=0.3, flatret_h20=0.5, conflict_frac=0.5)
        probes = evaluate_probes(r["nomem"], r["flatret"], r["fullahm"], r["gated"])
        assert probes["P5_memory_contribution_interpretable"]["signal_class"] == "MEMORY_HELPS"
        assert probes["P5_memory_contribution_interpretable"]["verdict"] == "PASS"

    def test_p6_gated_sanity_pass(self):
        r = self._make_mock_results(nomem_h20=0.5, gated_h20=0.5)
        probes = evaluate_probes(r["nomem"], r["flatret"], r["fullahm"], r["gated"])
        assert probes["P6_gated_sanity"]["verdict"] == "PASS"

    def test_p6_gated_sanity_fail(self):
        r = self._make_mock_results(nomem_h20=0.5, gated_h20=0.7)
        probes = evaluate_probes(r["nomem"], r["flatret"], r["fullahm"], r["gated"])
        assert probes["P6_gated_sanity"]["verdict"] == "FAIL"

    def test_p7_diagnostics_pass(self):
        r = self._make_mock_results()
        probes = evaluate_probes(r["nomem"], r["flatret"], r["fullahm"], r["gated"])
        assert probes["P7_diagnostics_compatibility"]["verdict"] == "PASS"


@pytest.mark.skipif(run_variant is None, reason="runner not available in public release")
class TestVariantRun:
    """Test variant execution with minimal episodes."""

    def test_v1a_runs(self):
        """Quick smoke test - just verify run_variant returns valid structure."""
        result = run_variant("v1a_quick", {
            "grid_size": 5,
            "max_steps": 20,
            "trap_pos": (2, 2),
            "conflict_probability": 0.8,
            "epsilon": 0.1,
            "override_probability": 0.3,
            "gate_distance_k": 3,
            "retrieval_radius": 2,
            "memory_retrieval_prob": 0.6,
            "randomize_start_goal": True,
        })
        assert "probes" in result
        assert "overall" in result["probes"]
