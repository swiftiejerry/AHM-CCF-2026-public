"""Smoke tests for ``src/agents/lstm_dqn_agent.py`` (C, NEW FILE).

Per kickoff §4 verification contract:
  1. import
  2. constructor
  3. forward / select_action
  4. hidden-state reset at episode boundary

These are CHEAP tests. No 8-seed full training. No convergence claim.
"""
from __future__ import annotations

import sys
from pathlib import Path

# ensure repo root is importable (mirrors tests/memory_diagnostics/test_imports.py)
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import torch

from src.agents.lstm_dqn_agent import (
    CELL_TYPES,
    LSTMDQNAgent,
    RecurrentConfig,
    RecurrentQNet,
    architecture_id_for,
    evaluate_scaffold,
    log_schema_architecture_id,
    recurrent_input_dim,
)


# ---------------------------------------------------------------------------
# 1. import
# ---------------------------------------------------------------------------

def test_module_imports():
    """All public symbols are importable."""
    assert RecurrentConfig is not None
    assert RecurrentQNet is not None
    assert LSTMDQNAgent is not None
    assert callable(evaluate_scaffold)
    assert callable(architecture_id_for)
    assert callable(log_schema_architecture_id)
    assert callable(recurrent_input_dim)
    assert CELL_TYPES == ("lstm", "gru")


# ---------------------------------------------------------------------------
# 2. constructor
# ---------------------------------------------------------------------------

def test_constructor_lstm_off():
    cfg = RecurrentConfig(cell_type="lstm", use_memory=False, lstm_dim=32, device="cpu")
    agent = LSTMDQNAgent(cfg)
    assert agent.architecture_id == "lstm_dqn"
    assert agent.cfg.cell_type == "lstm"
    assert isinstance(agent.qnet, RecurrentQNet)
    assert agent.qnet.cell_type == "lstm"
    assert agent.in_dim == 4  # OFF: base 4-dim state


def test_constructor_gru_on():
    cfg = RecurrentConfig(cell_type="gru", use_memory=True, lstm_dim=32, device="cpu")
    agent = LSTMDQNAgent(cfg)
    assert agent.architecture_id == "gru_dqn"
    assert agent.qnet.cell_type == "gru"
    # ON: base 4 + retrieval 5 = 9
    assert agent.in_dim == 4 + 5


def test_constructor_invalid_cell_type_rejected():
    with pytest.raises(ValueError):
        RecurrentConfig(cell_type="rnn", device="cpu")


def test_constructor_invalid_dim_rejected():
    with pytest.raises(ValueError):
        RecurrentConfig(cell_type="lstm", lstm_dim=0, device="cpu")
    with pytest.raises(ValueError):
        RecurrentConfig(cell_type="gru", num_layers=0, device="cpu")


# ---------------------------------------------------------------------------
# 3. forward / select_action
# ---------------------------------------------------------------------------

def test_forward_single_step_shape():
    net = RecurrentQNet(in_dim=4, hidden=16, lstm_dim=32, num_layers=1,
                        n_actions=4, cell_type="lstm")
    x = torch.randn(1, 4)
    h = net.init_hidden(batch_size=1, device="cpu")
    q, new_h = net(x, h)
    assert q.shape == (1, 4)
    h_t, c_t = new_h
    assert h_t.shape == (1, 1, 32)
    assert c_t.shape == (1, 1, 32)


def test_forward_sequence_shape():
    """LSTM must support (batch, seq_len, in_dim) for future BPTT training."""
    net = RecurrentQNet(in_dim=4, hidden=16, lstm_dim=32, num_layers=1,
                        n_actions=4, cell_type="lstm")
    x = torch.randn(1, 5, 4)  # batch=1, seq=5, in=4
    h = net.init_hidden(batch_size=1, device="cpu")
    q, new_h = net(x, h)
    assert q.shape == (1, 5, 4)


def test_forward_gru_hidden_shape():
    net = RecurrentQNet(in_dim=4, hidden=16, lstm_dim=32, num_layers=1,
                        n_actions=4, cell_type="gru")
    x = torch.randn(1, 4)
    h = net.init_hidden(batch_size=1, device="cpu")
    q, new_h = net(x, h)
    assert q.shape == (1, 4)
    assert new_h.shape == (1, 1, 32)  # GRU: single tensor, not tuple


def test_select_action_lstm_returns_valid_int():
    cfg = RecurrentConfig(cell_type="lstm", use_memory=False, lstm_dim=32, device="cpu")
    torch.manual_seed(0)
    agent = LSTMDQNAgent(cfg)
    s = np.array([0.0, 0.0, 0.5, 0.5], dtype=np.float32)
    a = agent.select_action(s, epsilon=0.0)
    assert isinstance(a, int)
    assert 0 <= a <= 3


def test_select_action_gru_on_returns_valid_int():
    cfg = RecurrentConfig(cell_type="gru", use_memory=True, lstm_dim=32, device="cpu")
    torch.manual_seed(0)
    agent = LSTMDQNAgent(cfg)
    s = np.zeros(9, dtype=np.float32)  # 4 base + 5 retrieval
    a = agent.select_action(s, epsilon=0.0)
    assert isinstance(a, int)
    assert 0 <= a <= 3


def test_select_action_updates_hidden_in_place():
    """After select_action, agent.hidden must NOT be the same Python object as
    init_hidden returned (it should be a new tensor with updated values)."""
    cfg = RecurrentConfig(cell_type="lstm", use_memory=False, lstm_dim=32, device="cpu")
    torch.manual_seed(0)
    agent = LSTMDQNAgent(cfg)
    h0 = agent.hidden
    s = np.array([0.1, 0.2, 0.7, 0.8], dtype=np.float32)
    agent.select_action(s, epsilon=0.0)
    # The hidden tuple contains tensors; their data must have changed.
    if isinstance(agent.hidden, tuple):
        h_t, c_t = agent.hidden
        assert not torch.equal(h_t, h0[0])
        assert not torch.equal(c_t, h0[1])
    else:
        assert not torch.equal(agent.hidden, h0)


# ---------------------------------------------------------------------------
# 4. hidden-state reset at episode boundary (kickoff §3 contract)
# ---------------------------------------------------------------------------

def test_hidden_reset_makes_initial_action_deterministic():
    """After ``reset()``, the action on the same initial state must equal the
    action at the very start of a previous episode.

    This is the core kickoff §3 contract: hidden state must be zeroed at every
    episode boundary so that trajectories do not leak across episodes. If the
    hidden state were carried over, the second ``select_action`` would produce
    a different action (it would be conditioned on the prior episode's hidden
    dynamics).
    """
    cfg = RecurrentConfig(cell_type="lstm", use_memory=False, lstm_dim=32,
                          hidden=16, device="cpu")
    torch.manual_seed(123)
    agent = LSTMDQNAgent(cfg)
    s0 = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)

    # First "episode": record action at step 0, then run a few more steps.
    agent.reset()
    a0_first = agent.select_action(s0, epsilon=0.0)
    for _ in range(5):
        _ = agent.select_action(s0, epsilon=0.0)

    # Second "episode": reset, then take the action on the same initial state.
    agent.reset()
    a0_second = agent.select_action(s0, epsilon=0.0)

    assert a0_first == a0_second, (
        f"hidden state leaked across episode boundary: "
        f"a0_first={a0_first} a0_second={a0_second}"
    )


def test_hidden_reset_clears_hidden_to_zero():
    """After ``reset()``, the hidden state must be exactly zero."""
    cfg = RecurrentConfig(cell_type="lstm", use_memory=False, lstm_dim=16, device="cpu")
    torch.manual_seed(0)
    agent = LSTMDQNAgent(cfg)
    # Dirty the hidden by running 10 forward passes.
    for i in range(10):
        s = np.array([i * 0.1, 0.5, 1.0, 1.0], dtype=np.float32)
        _ = agent.select_action(s, epsilon=0.0)
    # Now reset; hidden must be all zeros.
    agent.reset()
    if isinstance(agent.hidden, tuple):
        h_t, c_t = agent.hidden
        assert torch.allclose(h_t, torch.zeros_like(h_t))
        assert torch.allclose(c_t, torch.zeros_like(c_t))
    else:
        assert torch.allclose(agent.hidden, torch.zeros_like(agent.hidden))


def test_hidden_reset_gru():
    """Same reset contract for GRU."""
    cfg = RecurrentConfig(cell_type="gru", use_memory=False, lstm_dim=16, device="cpu")
    torch.manual_seed(0)
    agent = LSTMDQNAgent(cfg)
    for i in range(5):
        s = np.array([i * 0.1, 0.5, 1.0, 1.0], dtype=np.float32)
        _ = agent.select_action(s, epsilon=0.0)
    agent.reset()
    assert torch.allclose(agent.hidden, torch.zeros_like(agent.hidden))


def test_scaffold_eval_resets_hidden_between_episodes():
    """End-to-end check via ``evaluate_scaffold`` (1 episode, with reset)."""
    cfg = RecurrentConfig(cell_type="lstm", use_memory=False, lstm_dim=16,
                          hidden=16, max_steps=20, device="cpu")
    result = evaluate_scaffold(cfg, n_episodes=1)
    assert result["n_episodes"] == 1
    assert 0.0 <= result["success_rate"] <= 1.0
    # Critical: evaluate_scaffold must complete without raising (i.e. reset
    # happened cleanly between episodes).


# ---------------------------------------------------------------------------
# 5. diagnostics contract (architecture registry)
# ---------------------------------------------------------------------------

def test_diagnostics_contains_registry_fields():
    cfg = RecurrentConfig(cell_type="lstm", use_memory=False, lstm_dim=32, device="cpu")
    agent = LSTMDQNAgent(cfg)
    diag = agent.diagnostics()
    required = {
        "architecture_id", "architecture_class", "controller_type",
        "memory_type", "has_recurrence", "has_learnable_ignore",
        "trainable", "new_file_required", "forbidden_edits", "status",
        "evidence_path",
    }
    missing = required - set(diag.keys())
    assert not missing, f"diagnostics missing fields: {missing}"


def test_diagnostics_values_match_config():
    cfg = RecurrentConfig(cell_type="gru", use_memory=True, lstm_dim=32, device="cpu")
    agent = LSTMDQNAgent(cfg)
    diag = agent.diagnostics()
    assert diag["architecture_id"] == "gru_dqn"
    assert diag["architecture_class"] == "recurrent"
    assert diag["controller_type"] == "gru"
    assert diag["memory_type"] == "retrieval_neural"
    assert diag["has_recurrence"] is True
    assert diag["trainable"] is True
    # Forbidden edits must include legacy src/agents files
    for forbidden in [
        "src/agents/ahm_agent.py",
        "src/agents/ahm_memory.py",
        "src/agents/neural_agent.py",
    ]:
        assert forbidden in diag["forbidden_edits"]


# ---------------------------------------------------------------------------
# 6. architecture_id helpers
# ---------------------------------------------------------------------------

def test_architecture_id_for_supported():
    assert architecture_id_for("lstm") == "lstm_dqn"
    assert architecture_id_for("gru") == "gru_dqn"


def test_architecture_id_for_unsupported():
    with pytest.raises(ValueError):
        architecture_id_for("rnn")


def test_log_schema_architecture_id_coalesces_recurrent_to_lstm():
    """Per architecture registry, lstm_dqn/gru_dqn/drqn all map to the existing
    log_schema_v1.json enum value ``"lstm"``."""
    assert log_schema_architecture_id("lstm_dqn") == "lstm"
    assert log_schema_architecture_id("gru_dqn") == "lstm"
    assert log_schema_architecture_id("drqn") == "lstm"


def test_log_schema_architecture_id_passes_through_others():
    assert log_schema_architecture_id("dqn") == "dqn"
    assert log_schema_architecture_id("no_memory") == "no_memory"
    assert log_schema_architecture_id("fixed_ahm") == "fixed_ahm"


# ---------------------------------------------------------------------------
# 7. recurrent_input_dim matches DQN input dim
# ---------------------------------------------------------------------------

def test_recurrent_input_dim_matches_dqn():
    """The recurrent agent's input dim must match ``neural_agent.input_dim`` so
    that the OFF/ON toggle is dimensionally stable."""
    assert recurrent_input_dim(False) == 4
    assert recurrent_input_dim(True) == 4 + 5
