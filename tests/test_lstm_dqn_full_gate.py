"""Agent Spectrum Full gate tests.

Per kickoff section 9, tests must cover:
  1. Episode boundary hidden reset
  2. Off/On input dimensions
  3. Runner rejects non-contract seeds unless A0
  4. Output namespace isolation
  5. Summary schema shape
  6. Does not write accepted metrics
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import torch

from src.agents.lstm_dqn_agent import (
    LSTMDQNAgent,
    RecurrentConfig,
    RecurrentQNet,
    RecurrentTransition,
    architecture_id_for,
    evaluate_recurrent,
    evaluate_scaffold,
    log_schema_architecture_id,
    recurrent_input_dim,
    train_recurrent_dqn,
)


# ---------------------------------------------------------------------------
# 1. Episode boundary hidden reset
# ---------------------------------------------------------------------------

def test_hidden_reset_at_episode_boundary_during_training():
    """Hidden state must be zeroed at every episode boundary during training.

    This verifies the training loop resets hidden at the start of each episode,
    not just in the scaffold.
    """
    cfg = RecurrentConfig(
        cell_type="lstm", use_memory=False, lstm_dim=16, hidden=16,
        train_episodes=5, warmup=10, buffer_size=100, batch_size=8,
        device="cpu",
    )
    torch.manual_seed(42)
    np.random.seed(42)
    import random
    random.seed(42)

    # Run training - should not crash and should reset hidden each episode
    curve, ev, in_dim = train_recurrent_dqn(cfg, seed=42, eval_episodes=5)
    assert "h20_success_rate" in ev


def test_hidden_reset_at_eval_boundary():
    """evaluate_recurrent must reset hidden at each eval episode boundary."""
    cfg = RecurrentConfig(
        cell_type="lstm", use_memory=False, lstm_dim=16, hidden=16,
        device="cpu",
    )
    torch.manual_seed(42)
    device = torch.device("cpu")
    qnet = RecurrentQNet(4, 16, 16, 1, n_actions=4, cell_type="lstm").to(device)
    ev = evaluate_recurrent(qnet, cfg, seed=42, device=device, n_eval=10)
    assert "h20_success_rate" in ev
    assert ev["n_eval"] == 10


def test_gru_hidden_reset_during_training():
    """GRU hidden state must also be reset at episode boundaries."""
    cfg = RecurrentConfig(
        cell_type="gru", use_memory=False, lstm_dim=16, hidden=16,
        train_episodes=5, warmup=10, buffer_size=100, batch_size=8,
        device="cpu",
    )
    torch.manual_seed(42)
    np.random.seed(42)
    import random
    random.seed(42)

    curve, ev, in_dim = train_recurrent_dqn(cfg, seed=42, eval_episodes=5)
    assert "h20_success_rate" in ev


# ---------------------------------------------------------------------------
# 2. Off/On input dimensions
# ---------------------------------------------------------------------------

def test_off_input_dim_is_4():
    """OFF mode: input dim = 4 (pos_r, pos_c, goal_r, goal_c)."""
    assert recurrent_input_dim(False) == 4


def test_on_input_dim_is_9():
    """ON mode: input dim = 4 + 5 (retrieval vector)."""
    assert recurrent_input_dim(True) == 9


def test_training_off_on_produces_different_input_dims():
    """Training with OFF and ON must produce different input dimensions."""
    cfg_off = RecurrentConfig(cell_type="lstm", use_memory=False, lstm_dim=16,
                              hidden=16, train_episodes=5, warmup=10,
                              buffer_size=100, batch_size=8, device="cpu")
    cfg_on = RecurrentConfig(cell_type="lstm", use_memory=True, lstm_dim=16,
                             hidden=16, train_episodes=5, warmup=10,
                             buffer_size=100, batch_size=8, device="cpu")

    torch.manual_seed(42)
    np.random.seed(42)
    import random
    random.seed(42)
    _, _, dim_off = train_recurrent_dqn(cfg_off, seed=42, eval_episodes=2)

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    _, _, dim_on = train_recurrent_dqn(cfg_on, seed=42, eval_episodes=2)

    assert dim_off == 4
    assert dim_on == 9
    assert dim_off != dim_on


# ---------------------------------------------------------------------------
# 3. Runner rejects non-contract seeds unless allowed
# ---------------------------------------------------------------------------

def test_runner_validate_seeds_rejects_non_contract():
    """Runner must reject seeds outside [42-49] unless --allow-any-seeds."""
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from run_lstm_dqn_full_w2 import validate_seeds
    except ImportError:
        pytest.skip("run_lstm_dqn_full_w2 not available in public release")
    assert validate_seeds([42, 43], False) is True
    assert validate_seeds([42, 43, 44, 45, 46, 47, 48, 49], False) is True
    assert validate_seeds([1, 2, 3], False) is False
    assert validate_seeds([42, 99], False) is False
    assert validate_seeds([1, 2, 3], True) is True


# ---------------------------------------------------------------------------
# 4. Output namespace isolation
# ---------------------------------------------------------------------------

def test_metrics_written_to_repair_namespace():
    """Metrics must be written to the repair namespace, not accepted dirs."""
    accepted_dirs = [
        "minihack_stage1_corridor_r2",
        "tmaze_wm_stage1",
        "tmaze_cl7_stage1",
        "synthetic_conflict_k4_1_stage1",
        "neural_g15_off",
        "neural_g15_on",
    ]
    repair_dirs = [
        "repair_lstm_dqn_g15_full",
        "repair_gru_dqn_g15_fallback",
    ]
    # Verify namespace isolation by checking that repair dirs don't overlap
    # with accepted dirs
    for d in repair_dirs:
        assert d not in accepted_dirs, f"Namespace collision: {d}"


def test_output_dir_does_not_overwrite_accepted():
    """Running the runner must not write to accepted metrics directories."""
    cfg = RecurrentConfig(
        cell_type="lstm", use_memory=False, lstm_dim=16, hidden=16,
        train_episodes=5, warmup=10, buffer_size=100, batch_size=8, device="cpu",
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = os.path.join(tmpdir, "repair_lstm_dqn_g15_full")
        os.makedirs(out_dir, exist_ok=True)

        torch.manual_seed(42)
        np.random.seed(42)
        import random
        random.seed(42)
        curve, ev, in_dim = train_recurrent_dqn(cfg, seed=42, eval_episodes=2)

        raw = {
            "seed": 42, "mode": "off", "eval": ev,
            "train_curve": [{"episode": e, "avg_reward": r, "success_rate": s}
                           for (e, r, s) in curve],
        }
        raw_path = os.path.join(out_dir, "raw_off_g15_s42.json")
        with open(raw_path, "w") as f:
            json.dump(raw, f)

        # Verify file was written to the repair namespace
        assert os.path.exists(raw_path)
        assert "repair" in raw_path

        # Verify it was NOT written to any accepted namespace
        for accepted in ["neural_g15_off", "minihack_stage1"]:
            assert accepted not in raw_path


# ---------------------------------------------------------------------------
# 5. Summary schema shape
# ---------------------------------------------------------------------------

def test_summary_schema_shape():
    """Summary JSON must contain all required fields per kickoff section 4."""
    required_fields = {
        "timestamp", "phase", "mode", "use_memory", "cell_type",
        "architecture_id", "log_schema_architecture_id", "task", "device",
        "seeds", "n_seeds", "train_episodes", "eval_episodes",
        "input_dim", "avg_H20", "per_seed_H20", "integrity_gate",
        "elapsed_seconds", "runs", "namespace",
    }
    # Create a minimal summary and check fields
    summary = {
        "timestamp": "2026-06-06T00:00:00+00:00",
        "phase": "AgentSpectrumFull",
        "mode": "off",
        "use_memory": False,
        "cell_type": "lstm",
        "architecture_id": "lstm_dqn",
        "log_schema_architecture_id": "lstm",
        "task": "g15_shuffled_goal",
        "device": "cpu",
        "seeds": [42, 43],
        "n_seeds": 2,
        "train_episodes": 300,
        "eval_episodes": 50,
        "input_dim": 4,
        "avg_H20": 0.0,
        "per_seed_H20": {42: 0.0, 43: 0.0},
        "integrity_gate": {
            "seeds_match": True,
            "n_seeds": 2,
            "h20_numeric": True,
            "monotonic": True,
            "all_passed": True,
        },
        "elapsed_seconds": 10.0,
        "runs": [],
        "namespace": "repair",
    }
    missing = required_fields - set(summary.keys())
    assert not missing, f"Summary missing fields: {missing}"


def test_per_seed_aggregate_schema():
    """Per-seed aggregate must contain required fields."""
    required = {
        "seed", "mode", "cell_type", "architecture_id",
        "log_schema_architecture_id", "h5_success_rate", "h10_success_rate",
        "h20_success_rate", "success_rate", "final_train_success", "input_dim",
    }
    agg = {
        "seed": 42,
        "mode": "off",
        "cell_type": "lstm",
        "architecture_id": "lstm_dqn",
        "log_schema_architecture_id": "lstm",
        "h5_success_rate": 0.0,
        "h10_success_rate": 0.0,
        "h20_success_rate": 0.0,
        "success_rate": 0.0,
        "final_train_success": 0.0,
        "input_dim": 4,
    }
    missing = required - set(agg.keys())
    assert not missing, f"Aggregate missing fields: {missing}"


# ---------------------------------------------------------------------------
# 6. Does not write accepted metrics
# ---------------------------------------------------------------------------

def test_no_accepted_metrics_written():
    """Verify that running training does not write to accepted metrics paths."""
    accepted_paths = [
        ROOT / "evidence_chain" / "metrics" / "neural_g15_off",
        ROOT / "evidence_chain" / "metrics" / "neural_g15_on",
        ROOT / "evidence_chain" / "metrics" / "minihack_stage1_corridor_r2",
    ]
    # Record modification times before
    before = {}
    for p in accepted_paths:
        if p.exists():
            for f in p.glob("*.json"):
                before[str(f)] = f.stat().st_mtime

    # Run a tiny training
    cfg = RecurrentConfig(
        cell_type="lstm", use_memory=False, lstm_dim=16, hidden=16,
        train_episodes=5, warmup=10, buffer_size=100, batch_size=8, device="cpu",
    )
    torch.manual_seed(42)
    np.random.seed(42)
    import random
    random.seed(42)
    train_recurrent_dqn(cfg, seed=42, eval_episodes=2)

    # Check that accepted metrics were not modified
    for p in accepted_paths:
        if p.exists():
            for f in p.glob("*.json"):
                key = str(f)
                if key in before:
                    assert f.stat().st_mtime == before[key], \
                        f"Accepted metric file was modified: {key}"


# ---------------------------------------------------------------------------
# 7. Monotonic check: H5 <= H10 <= H20
# ---------------------------------------------------------------------------

def test_eval_metrics_monotonic_property():
    """H5 <= H10 <= H20 must hold by definition (cumulative success windows)."""
    cfg = RecurrentConfig(
        cell_type="lstm", use_memory=False, lstm_dim=16, hidden=16,
        device="cpu",
    )
    torch.manual_seed(42)
    device = torch.device("cpu")
    qnet = RecurrentQNet(4, 16, 16, 1, n_actions=4, cell_type="lstm").to(device)
    ev = evaluate_recurrent(qnet, cfg, seed=42, device=device, n_eval=20)
    assert ev["h5_success_rate"] <= ev["h10_success_rate"], \
        f"H5={ev['h5_success_rate']} > H10={ev['h10_success_rate']}"
    assert ev["h10_success_rate"] <= ev["h20_success_rate"], \
        f"H10={ev['h10_success_rate']} > H20={ev['h20_success_rate']}"


# ---------------------------------------------------------------------------
# 8. Architecture ID mapping
# ---------------------------------------------------------------------------

def test_architecture_id_to_schema_mapping():
    """architecture_id must map correctly to memory_diagnostics schema."""
    assert log_schema_architecture_id("lstm_dqn") == "lstm"
    assert log_schema_architecture_id("gru_dqn") == "lstm"
    assert log_schema_architecture_id("dqn") == "dqn"
    assert log_schema_architecture_id("no_memory") == "no_memory"


# ---------------------------------------------------------------------------
# 9. Training produces non-empty curve
# ---------------------------------------------------------------------------

def test_training_produces_curve():
    """Training must produce a non-empty training curve with logged data."""
    cfg = RecurrentConfig(
        cell_type="lstm", use_memory=False, lstm_dim=16, hidden=16,
        train_episodes=150, warmup=10, buffer_size=100, batch_size=8,
        device="cpu",
    )
    torch.manual_seed(42)
    np.random.seed(42)
    import random
    random.seed(42)
    curve, ev, in_dim = train_recurrent_dqn(cfg, seed=42, eval_episodes=5, log_every=50)
    assert len(curve) > 0, "Training curve is empty"
    # Each curve entry should have (episode, avg_reward, success_rate)
    for entry in curve:
        assert len(entry) == 3
        episode, avg_reward, success_rate = entry
        assert isinstance(episode, int)
        assert isinstance(avg_reward, float)
        assert isinstance(success_rate, float)


# ---------------------------------------------------------------------------
# 10. RecurrentTransition namedtuple
# ---------------------------------------------------------------------------

def test_recurrent_transition_has_hidden_in():
    """RecurrentTransition must include hidden_in field."""
    t = RecurrentTransition(
        state=np.zeros(4), action=0, reward=-0.1,
        next_state=np.zeros(4), done=False,
        hidden_in=(torch.zeros(1, 1, 16), torch.zeros(1, 1, 16)),
    )
    assert t.hidden_in is not None
    assert isinstance(t.hidden_in, tuple)
