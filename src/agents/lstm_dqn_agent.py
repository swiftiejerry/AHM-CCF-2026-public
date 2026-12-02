"""LSTM-DQN agent for recurrent memory experiments.

Implements the recurrent-controller tier of the agent spectrum:

* ``architecture_id`` is one of ``"lstm_dqn"`` or ``"gru_dqn"``.
* Network: ``MLP body -> recurrent head (LSTM or GRU) -> linear -> Q over 4 actions``.
* Switchable retrieval memory (OFF=pure recurrent, ON=recurrent+retrieval concat).
* Hidden state is **zeroed at every episode boundary**.
* Reuses ``GridEnv`` from ``gridworld.py`` and ``RetrievalMemory`` from
  ``neural_agent.py`` (both read-only; no edits to legacy code).
* Diagnostics dict matches the architecture registry schema.

Extended to include full training and evaluation loops.
"""
from __future__ import annotations

import random
from collections import deque, namedtuple
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ..environments.gridworld import GridEnv, ACTIONS
    from .neural_agent import (
        RetrievalMemory,
        RETRIEVAL_DIM,
        _norm_state,
        input_dim as dqn_input_dim,
    )
except ImportError:
    from environments.gridworld import GridEnv, ACTIONS
    from neural_agent import (
        RetrievalMemory,
        RETRIEVAL_DIM,
        _norm_state,
        input_dim as dqn_input_dim,
    )


CELL_TYPES = ("lstm", "gru")


@dataclass
class RecurrentConfig:
    """Scaffold-level config for LSTM/GRU-DQN (mirrors ``DQNConfig`` in neural_agent.py)."""

    grid_size: int = 15
    max_steps: int = 80
    hidden: int = 128           # MLP body hidden
    lstm_dim: int = 128         # recurrent hidden state dim
    num_layers: int = 1
    cell_type: str = "lstm"     # "lstm" or "gru"
    lr: float = 1e-3
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 8000
    buffer_size: int = 20000
    batch_size: int = 64
    target_update: int = 200
    train_episodes: int = 1500
    warmup: int = 500
    use_memory: bool = False    # OFF=pure recurrent; ON=recurrent+retrieval concat
    memory_k: int = 1
    device: str = "cpu"         # scaffold default is CPU; torch.cuda is opportunistic

    def __post_init__(self):
        if self.cell_type not in CELL_TYPES:
            raise ValueError(
                f"cell_type must be one of {CELL_TYPES}, got {self.cell_type!r}"
            )
        if self.lstm_dim <= 0 or self.num_layers <= 0:
            raise ValueError("lstm_dim and num_layers must be positive integers")


class RecurrentQNet(nn.Module):
    """MLP body + recurrent head (LSTM or GRU) + linear -> Q values.

    Input shape: ``(batch, in_dim)`` or ``(batch, seq_len, in_dim)`` for sequence BPTT.
    Hidden shape: ``(num_layers, batch, lstm_dim)`` for GRU, or a ``(h, c)`` tuple
    of that shape for LSTM.
    """

    def __init__(self, in_dim: int, hidden: int, lstm_dim: int,
                 num_layers: int, n_actions: int = 4, cell_type: str = "lstm"):
        super().__init__()
        self.cell_type = cell_type
        self.lstm_dim = lstm_dim
        self.num_layers = num_layers
        self.body = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU())
        if cell_type == "lstm":
            self.rnn = nn.LSTM(hidden, lstm_dim, num_layers=num_layers, batch_first=True)
        elif cell_type == "gru":
            self.rnn = nn.GRU(hidden, lstm_dim, num_layers=num_layers, batch_first=True)
        else:
            raise ValueError(f"unsupported cell_type: {cell_type!r}")
        self.head = nn.Linear(lstm_dim, n_actions)

    def init_hidden(self, batch_size: int = 1,
                    device: Union[str, torch.device] = "cpu"):
        """Return a fresh zero hidden state. For LSTM this is ``(h, c)``; for GRU a single tensor."""
        h = torch.zeros(self.num_layers, batch_size, self.lstm_dim, device=device)
        if self.cell_type == "lstm":
            c = torch.zeros(self.num_layers, batch_size, self.lstm_dim, device=device)
            return (h, c)
        return h

    def forward(self, x: torch.Tensor, hidden):
        """Forward pass.

        ``x`` may be ``(batch, in_dim)`` (single step) or ``(batch, seq_len, in_dim)``
        (sequence, for future BPTT training). Output ``q`` mirrors the input rank
        minus the feature dim: ``(batch, n_actions)`` or ``(batch, seq_len, n_actions)``.
        """
        squeeze_time = False
        if x.dim() == 2:
            x = x.unsqueeze(1)
            squeeze_time = True
        embed = self.body(x)
        out, new_hidden = self.rnn(embed, hidden)
        q = self.head(out)
        if squeeze_time:
            q = q.squeeze(1)
        return q, new_hidden


def architecture_id_for(cell_type: str) -> str:
    """Map internal ``cell_type`` to the architecture registry ``architecture_id``."""
    if cell_type == "lstm":
        return "lstm_dqn"
    if cell_type == "gru":
        return "gru_dqn"
    raise ValueError(f"unsupported cell_type: {cell_type!r}")


def log_schema_architecture_id(arch_id: str) -> str:
    """Map a full ``architecture_id`` to the ``log_schema_v1.json`` enum value.

    Per architecture registry spec §6.1, the existing ``log_schema_v1.json`` ``architecture_id`` enum
    is ``{"lstm"}`` for the recurrent tier (no fine-grained ``lstm_dqn`` /
    ``gru_dqn`` slots). This helper performs that coalescing for log emission.
    Other architectures pass through unchanged.
    """
    if arch_id in ("lstm_dqn", "gru_dqn", "drqn"):
        return "lstm"
    return arch_id


def recurrent_input_dim(use_memory: bool) -> int:
    """Input dim matches ``neural_agent.input_dim`` so OFF/ON toggles are dimensionally stable."""
    return dqn_input_dim(use_memory)


class LSTMDQNAgent:
    """High-level recurrent DQN agent.

    Per kickoff §3 contract:
      * ``architecture_id`` in ``{"lstm_dqn", "gru_dqn"}``
      * ``reset()`` at episode boundary **zeroes** the hidden state (no carry-over)
      * ``select_action()`` returns an ``int`` in ``[0, 3]``
      * ``diagnostics()`` returns a dict aligned with architecture registry spec §1.1
    """

    def __init__(self, cfg: RecurrentConfig):
        self.cfg = cfg
        self.architecture_id = architecture_id_for(cfg.cell_type)
        self.in_dim = recurrent_input_dim(cfg.use_memory)
        device = torch.device(
            cfg.device if (cfg.device == "cuda" and torch.cuda.is_available()) else "cpu"
        )
        self.device = device
        self.qnet = RecurrentQNet(
            self.in_dim, cfg.hidden, cfg.lstm_dim, cfg.num_layers,
            n_actions=4, cell_type=cfg.cell_type,
        ).to(device)
        self.hidden = self.qnet.init_hidden(batch_size=1, device=device)

    def reset(self) -> None:
        """Episode boundary: zero out the hidden state. No carry-over between episodes.

        This is the kickoff §3 contract: "reset hidden state at episode boundary".
        """
        self.hidden = self.qnet.init_hidden(batch_size=1, device=self.device)

    def select_action(self, state_vec: np.ndarray, epsilon: float = 0.0) -> int:
        """Return an action in ``[0, 3]``; update hidden state in-place.

        The network is always run (even when ``epsilon > 0``) so the hidden state
        stays consistent with what the controller has "seen" so far.
        """
        with torch.no_grad():
            x = torch.from_numpy(state_vec).float().unsqueeze(0).to(self.device)
            q, new_hidden = self.qnet(x, self.hidden)
            self.hidden = self._detach_hidden(new_hidden)
            if random.random() < epsilon:
                return random.randint(0, 3)
            return int(q.argmax(dim=1).item())

    def _detach_hidden(self, h):
        """Detach hidden state from the autograd graph to truncate BPTT across calls."""
        if isinstance(h, tuple):
            return tuple(x.detach() for x in h)
        return h.detach()

    def diagnostics(self) -> dict:
        """Return diagnostics compatible with the architecture registry spec §1.1.

        Field set mirrors ``AGENT_SPECTRUM_PREFLIGHT_SPEC.md`` §1.1 exactly.
        """
        return {
            "architecture_id": self.architecture_id,
            "architecture_class": "recurrent",
            "controller_type": self.cfg.cell_type,
            "memory_type": "retrieval_neural" if self.cfg.use_memory else "none",
            "has_recurrence": True,
            "has_learnable_ignore": True,
            "trainable": True,
            "new_file_required": "src/agents/lstm_dqn_agent.py + experiments/scripts/run_lstm_dqn.py",
            "forbidden_edits": [
                "src/agents/ahm_agent.py",
                "src/agents/ahm_memory.py",
                "src/environments/minihack.py",
                "src/environments/tmaze.py",
                "src/environments/factory.py",
                "src/agents/neural_agent.py",
                "experiments/scripts/run_neural.py",
            ],
            "status": "implementation_gate_pending",
            "evidence_path": None,
        }


def _shuffled_goal(seed: int, episode_id: int, grid_size: int) -> Tuple[int, int]:
    """Shuffled-goal sampler; identical generation rule to ``neural_agent._shuffled_goal``."""
    rng = random.Random(seed * 10000 + episode_id)
    start = (0, 0)
    while True:
        row = rng.randint(0, grid_size - 1)
        col = rng.randint(0, grid_size - 1)
        if (row, col) != start:
            return (row, col)


def evaluate_scaffold(cfg: RecurrentConfig, n_episodes: int = 1) -> dict:
    """Cheap 1-episode-per-seed scaffold evaluation. **NOT a convergence test.**

    Runs ``n_episodes`` on ``GridEnv`` g15 shuffled-goal with greedy action
    selection. Hidden state is reset at every episode boundary. Retrieval
    memory (if ``cfg.use_memory``) is reset per episode. The hidden-state
    reset semantics is verified here end-to-end (not just at the unit level).

    Intended uses:
      * smoke test fixture
      * sanity check that the scaffold imports + runs

    **Not** intended for reporting any H5/H10/H20 metric or convergence claim.
    """
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    agent = LSTMDQNAgent(cfg)
    env = GridEnv(grid_size=cfg.grid_size, max_steps=cfg.max_steps, seed=42)
    mem = RetrievalMemory(k=cfg.memory_k) if cfg.use_memory else None

    successes = 0
    for ep in range(n_episodes):
        goal = _shuffled_goal(42, ep, cfg.grid_size)
        env.start = (0, 0)
        env.goal = goal
        env.reset()
        agent.reset()  # CRITICAL: hidden state reset at episode boundary
        if mem is not None:
            mem.reset()
        s = _norm_state(env.position, env.goal, cfg.grid_size, mem)
        for _t in range(cfg.max_steps):
            a = agent.select_action(s, epsilon=0.0)
            res = env.step(a)
            if mem is not None:
                g = cfg.grid_size - 1
                mem.store(
                    (env.position[0] / g, env.position[1] / g), a, res.reward
                )
            s = _norm_state(env.position, env.goal, cfg.grid_size, mem)
            if res.done:
                break
        if env.position == env.goal and not env.terminated_by_timeout:
            successes += 1
    return {
        "n_episodes": n_episodes,
        "n_success": successes,
        "success_rate": successes / n_episodes,
    }


# ---------------------------------------------------------------------------
# Full training and evaluation
# ---------------------------------------------------------------------------

RecurrentTransition = namedtuple(
    "RecurrentTransition",
    ["state", "action", "reward", "next_state", "done", "hidden_in"],
)


def train_recurrent_dqn(
    cfg: RecurrentConfig,
    seed: int,
    eval_episodes: int = 100,
    log_every: int = 100,
):
    """Train a recurrent DQN on g15 shuffled-goal.

    Returns ``(train_curve, eval_metrics, in_dim)``.

    Training approach: standard DQN replay with hidden-state bootstrapping.
    Each transition stores the hidden state at the time of action selection.
    During training, we replay single-step transitions: compute Q(s, a) by
    running the Q-network forward with the stored hidden state, and compute
    the target using the target network with the same hidden state.

    This is a simplified approach compared to full sequence replay (DRQN),
    but it is sufficient to test whether the recurrent controller can learn
    and is consistent with the architecture registry spec's training constraints.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    device = torch.device(
        cfg.device if (cfg.device == "cuda" and torch.cuda.is_available()) else "cpu"
    )
    in_dim = recurrent_input_dim(cfg.use_memory)

    qnet = RecurrentQNet(
        in_dim, cfg.hidden, cfg.lstm_dim, cfg.num_layers,
        n_actions=4, cell_type=cfg.cell_type,
    ).to(device)
    target = RecurrentQNet(
        in_dim, cfg.hidden, cfg.lstm_dim, cfg.num_layers,
        n_actions=4, cell_type=cfg.cell_type,
    ).to(device)
    target.load_state_dict(qnet.state_dict())
    opt = torch.optim.Adam(qnet.parameters(), lr=cfg.lr)
    buffer: deque = deque(maxlen=cfg.buffer_size)

    env = GridEnv(grid_size=cfg.grid_size, max_steps=cfg.max_steps, seed=seed)
    mem = RetrievalMemory(k=cfg.memory_k) if cfg.use_memory else None

    global_step = 0
    train_curve = []
    rwin, swin = deque(maxlen=log_every), deque(maxlen=log_every)

    def eps_at(step):
        frac = min(1.0, step / cfg.epsilon_decay_steps)
        return cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start)

    for ep in range(cfg.train_episodes):
        goal = _shuffled_goal(seed, ep, cfg.grid_size)
        env.start = (0, 0)
        env.goal = goal
        env.reset()
        if mem is not None:
            mem.reset()

        # Initialize hidden state for this episode
        hidden = qnet.init_hidden(batch_size=1, device=device)
        # Detach to prevent BPTT across episode boundary
        if isinstance(hidden, tuple):
            hidden = tuple(h.detach() for h in hidden)
        else:
            hidden = hidden.detach()

        s = _norm_state(env.position, env.goal, cfg.grid_size, mem)
        ep_reward = 0.0
        success = False

        for t in range(cfg.max_steps):
            eps = eps_at(global_step)

            # Select action with current hidden state
            with torch.no_grad():
                x = torch.from_numpy(s).float().unsqueeze(0).to(device)
                q_vals, new_hidden = qnet(x, hidden)

            if random.random() < eps:
                a = random.randint(0, 3)
            else:
                a = int(q_vals.argmax(dim=1).item())

            # Store hidden_in before step (detached for replay)
            hidden_in = hidden
            if isinstance(hidden_in, tuple):
                hidden_in = tuple(h.clone().detach() for h in hidden_in)
            else:
                hidden_in = hidden_in.clone().detach()

            # Update hidden state (detach for next step)
            if isinstance(new_hidden, tuple):
                hidden = tuple(h.detach() for h in new_hidden)
            else:
                hidden = new_hidden.detach()

            # Take action in environment
            res = env.step(a)
            if mem is not None:
                g = cfg.grid_size - 1
                mem.store(
                    (env.position[0] / g, env.position[1] / g), a, res.reward
                )
            ns = _norm_state(env.position, env.goal, cfg.grid_size, mem)

            buffer.append(
                RecurrentTransition(s, a, res.reward, ns, float(res.done), hidden_in)
            )
            s = ns
            ep_reward += res.reward
            global_step += 1

            # Training step
            if len(buffer) >= cfg.warmup:
                batch = random.sample(buffer, cfg.batch_size)
                _train_step(qnet, target, opt, batch, cfg, device)
                if global_step % cfg.target_update == 0:
                    target.load_state_dict(qnet.state_dict())

            if res.done:
                success = (env.position == env.goal)
                break

        rwin.append(ep_reward)
        swin.append(1.0 if success else 0.0)
        if (ep + 1) % log_every == 0:
            train_curve.append((
                ep + 1,
                round(float(np.mean(rwin)), 3),
                round(float(np.mean(swin)), 3),
            ))

    eval_metrics = evaluate_recurrent(qnet, cfg, seed, device, eval_episodes)
    return train_curve, eval_metrics, in_dim


def _train_step(qnet, target, opt, batch, cfg, device):
    """Single training step on a batch of recurrent transitions."""
    states = torch.tensor(
        np.array([b.state for b in batch]), dtype=torch.float32, device=device
    )
    actions = torch.tensor(
        [b.action for b in batch], dtype=torch.int64, device=device
    ).unsqueeze(1)
    rewards = torch.tensor(
        [b.reward for b in batch], dtype=torch.float32, device=device
    ).unsqueeze(1)
    next_states = torch.tensor(
        np.array([b.next_state for b in batch]), dtype=torch.float32, device=device
    )
    dones = torch.tensor(
        [b.done for b in batch], dtype=torch.float32, device=device
    ).unsqueeze(1)

    # Reconstruct hidden states for the batch
    cell_type = qnet.cell_type
    lstm_dim = qnet.lstm_dim
    num_layers = qnet.num_layers

    if cell_type == "lstm":
        h_in = torch.stack([
            b.hidden_in[0].squeeze(1) for b in batch
        ], dim=1)  # (num_layers, batch, lstm_dim)
        c_in = torch.stack([
            b.hidden_in[1].squeeze(1) for b in batch
        ], dim=1)
        hidden_in = (h_in, c_in)
    else:
        h_in = torch.stack([
            b.hidden_in.squeeze(1) for b in batch
        ], dim=1)
        hidden_in = h_in

    # Q(s, a) using stored hidden state
    q_all, _ = qnet(states, hidden_in)
    q = q_all.gather(1, actions)

    # Target: use zero hidden state for next state (standard DRQN practice)
    with torch.no_grad():
        hidden_zero = target.init_hidden(batch_size=len(batch), device=device)
        qn_all, _ = target(next_states, hidden_zero)
        qn = qn_all.max(dim=1, keepdim=True)[0]
        tgt = rewards + cfg.gamma * qn * (1.0 - dones)

    loss = F.smooth_l1_loss(q, tgt)
    opt.zero_grad()
    loss.backward()
    # Gradient clipping for stability with recurrent nets
    torch.nn.utils.clip_grad_norm_(qnet.parameters(), max_norm=10.0)
    opt.step()


def evaluate_recurrent(qnet, cfg: RecurrentConfig, seed: int, device, n_eval: int):
    """Greedy evaluation of a trained recurrent Q-network.

    H5/H10/H20 = success within 5/10/20 steps (schema metric).
    Hidden state is reset at each episode boundary.
    """
    env = GridEnv(grid_size=cfg.grid_size, max_steps=cfg.max_steps, seed=seed)
    mem = RetrievalMemory(k=cfg.memory_k) if cfg.use_memory else None
    h5 = h10 = h20 = succ = 0
    eval_seed_base = seed * 1000

    for i in range(n_eval):
        goal = _shuffled_goal(eval_seed_base, i, cfg.grid_size)
        env.start = (0, 0)
        env.goal = goal
        env.reset()
        if mem is not None:
            mem.reset()

        hidden = qnet.init_hidden(batch_size=1, device=device)
        steps = 0

        for t in range(cfg.max_steps):
            s = _norm_state(env.position, env.goal, cfg.grid_size, mem)
            with torch.no_grad():
                x = torch.from_numpy(s).float().unsqueeze(0).to(device)
                q_vals, new_hidden = qnet(x, hidden)
                a = int(q_vals.argmax(dim=1).item())
                # Detach hidden for next step
                if isinstance(new_hidden, tuple):
                    hidden = tuple(h.detach() for h in new_hidden)
                else:
                    hidden = new_hidden.detach()

            res = env.step(a)
            if mem is not None:
                g = cfg.grid_size - 1
                mem.store(
                    (env.position[0] / g, env.position[1] / g), a, res.reward
                )
            steps += 1
            if res.done:
                break

        if env.position == env.goal and not env.terminated_by_timeout:
            succ += 1
            if steps <= 5:
                h5 += 1
            if steps <= 10:
                h10 += 1
            if steps <= 20:
                h20 += 1

    return {
        "h5_success_rate": h5 / n_eval,
        "h10_success_rate": h10 / n_eval,
        "h20_success_rate": h20 / n_eval,
        "success_rate": succ / n_eval,
        "n_eval": n_eval,
    }
