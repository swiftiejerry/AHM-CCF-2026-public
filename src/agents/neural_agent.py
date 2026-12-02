"""DQN agent for capacity-dependent experiments.

Validates the "memory harmful" diagnosis on a learnable neural RL agent, to
remove the "toy agent (greedy+lookup)" relevance weakness.

Design:
  * Small DQN: MLP over [pos_r, pos_c, goal_r, goal_c] (same observation as the
    toy agent, normalized to [0,1]) -> Q over 4 actions.
  * Standard DQN triple: replay buffer + epsilon decay + target network.
  * Switchable retrieval memory: OFF = pure DQN; ON = concat a retrieval vector
    (nearest-neighbour historical transition for the current position) onto the
    state. The ONLY difference between OFF and ON is this concat.
  * Reuses GridEnv g15 shuffled-goal, H20 metric for comparability.

Does NOT import or modify the toy ahm_agent.py / ahm_memory.py.
"""
from __future__ import annotations

import random
from collections import deque, namedtuple
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ..environments.gridworld import GridEnv, ACTIONS
except ImportError:
    from environments.gridworld import GridEnv, ACTIONS

Transition = namedtuple("Transition", ["state", "action", "reward", "next_state", "done"])

# Retrieval vector width when memory is ON: [ret_action_onehot(4), ret_value(1)] = 5
RETRIEVAL_DIM = 5


@dataclass
class DQNConfig:
    grid_size: int = 15
    max_steps: int = 80
    hidden: int = 128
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
    use_memory: bool = False          # OFF=pure DQN; ON=retrieval concat (the only ON/OFF diff)
    memory_k: int = 1                 # nearest-neighbour count for retrieval
    device: str = "cuda"


class QNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int, n_actions: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class RetrievalMemory:
    """Episodic key-value store for the ON condition.

    Key = observed position (normalized). Value = (action_taken, return-to-go
    proxy via reward). At decision time we retrieve the nearest-neighbour stored
    entry for the current position and emit a [action_onehot(4), value(1)] vector.

    This is the neural analogue of the toy agent's position->action associative
    memory: it injects "what action did I take in a similar state before".
    The bet (spec §3.3): can the neural net learn to ignore this when it misleads?
    """

    def __init__(self, k: int = 1):
        self.k = k
        self.keys: list[tuple[float, float]] = []   # normalized positions
        self.actions: list[int] = []
        self.values: list[float] = []

    def reset(self):
        self.keys.clear()
        self.actions.clear()
        self.values.clear()

    def store(self, pos_norm: tuple[float, float], action: int, value: float):
        self.keys.append(pos_norm)
        self.actions.append(action)
        self.values.append(value)

    def retrieve(self, pos_norm: tuple[float, float]) -> np.ndarray:
        vec = np.zeros(RETRIEVAL_DIM, dtype=np.float32)
        if not self.keys:
            return vec  # empty memory -> zero vector (still concatenated, R2 dim stable)
        # nearest neighbour by squared distance over normalized position
        kp = np.array(self.keys, dtype=np.float32)
        d = np.sum((kp - np.array(pos_norm, dtype=np.float32)) ** 2, axis=1)
        idx = int(np.argmin(d))
        a = self.actions[idx]
        vec[a] = 1.0
        vec[4] = self.values[idx]
        return vec


def _norm_state(pos, goal, grid_size, mem: RetrievalMemory | None):
    """Observation vector. Base = [pos_r,pos_c,goal_r,goal_c]/(grid-1).
    With memory: append retrieval vector (the ONLY ON/OFF difference)."""
    g = grid_size - 1
    base = np.array([pos[0] / g, pos[1] / g, goal[0] / g, goal[1] / g], dtype=np.float32)
    if mem is None:
        return base
    pos_norm = (pos[0] / g, pos[1] / g)
    ret = mem.retrieve(pos_norm)
    return np.concatenate([base, ret])


def input_dim(use_memory: bool) -> int:
    return 4 + (RETRIEVAL_DIM if use_memory else 0)


def _shuffled_goal(seed: int, episode_id: int, grid_size: int) -> tuple[int, int]:
    """Identical goal generation to the toy baseline (run_recovery_stage1)."""
    rng = random.Random(seed * 10000 + episode_id)
    start = (0, 0)
    while True:
        row = rng.randint(0, grid_size - 1)
        col = rng.randint(0, grid_size - 1)
        if (row, col) != start:
            return (row, col)


def train_dqn(cfg: DQNConfig, seed: int, eval_episodes: int = 100, log_every: int = 100):
    """Train a DQN on g15 shuffled-goal. Returns (train_curve, eval_metrics).

    The ONLY behavioural difference between OFF and ON is cfg.use_memory, which
    toggles the retrieval concat. Network shape adapts via input_dim; everything
    else (lr, gamma, epsilon schedule, buffer, steps, seed) is identical (R2).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    device = torch.device(cfg.device if (cfg.device == "cuda" and torch.cuda.is_available()) else "cpu")
    in_dim = input_dim(cfg.use_memory)

    qnet = QNet(in_dim, cfg.hidden).to(device)
    target = QNet(in_dim, cfg.hidden).to(device)
    target.load_state_dict(qnet.state_dict())
    opt = torch.optim.Adam(qnet.parameters(), lr=cfg.lr)
    buffer: deque = deque(maxlen=cfg.buffer_size)

    env = GridEnv(grid_size=cfg.grid_size, max_steps=cfg.max_steps, seed=seed)
    mem = RetrievalMemory(k=cfg.memory_k) if cfg.use_memory else None

    global_step = 0
    train_curve = []  # (episode, avg_reward_window, success_window)
    rwin, swin = deque(maxlen=log_every), deque(maxlen=log_every)

    def eps_at(step):
        frac = min(1.0, step / cfg.epsilon_decay_steps)
        return cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start)

    def act(state_vec, step, training=True):
        eps = eps_at(step) if training else 0.0
        if training and random.random() < eps:
            return random.randint(0, 3)
        with torch.no_grad():
            q = qnet(torch.from_numpy(state_vec).float().unsqueeze(0).to(device))
            return int(q.argmax(dim=1).item())

    for ep in range(cfg.train_episodes):
        goal = _shuffled_goal(seed, ep, cfg.grid_size)
        env.start = (0, 0); env.goal = goal
        env.reset()
        if mem is not None:
            mem.reset()
        s = _norm_state(env.position, env.goal, cfg.grid_size, mem)
        ep_reward = 0.0
        success = False
        for t in range(cfg.max_steps):
            a = act(s, global_step, training=True)
            res = env.step(a)
            if mem is not None:
                g = cfg.grid_size - 1
                mem.store((env.position[0] / g, env.position[1] / g), a, res.reward)
            ns = _norm_state(env.position, env.goal, cfg.grid_size, mem)
            buffer.append(Transition(s, a, res.reward, ns, float(res.done)))
            s = ns
            ep_reward += res.reward
            global_step += 1

            if len(buffer) >= cfg.warmup:
                batch = random.sample(buffer, cfg.batch_size)
                bs = torch.tensor(np.array([b.state for b in batch]), dtype=torch.float32, device=device)
                ba = torch.tensor([b.action for b in batch], dtype=torch.int64, device=device).unsqueeze(1)
                br = torch.tensor([b.reward for b in batch], dtype=torch.float32, device=device).unsqueeze(1)
                bns = torch.tensor(np.array([b.next_state for b in batch]), dtype=torch.float32, device=device)
                bd = torch.tensor([b.done for b in batch], dtype=torch.float32, device=device).unsqueeze(1)
                q = qnet(bs).gather(1, ba)
                with torch.no_grad():
                    qn = target(bns).max(dim=1, keepdim=True)[0]
                    tgt = br + cfg.gamma * qn * (1.0 - bd)
                loss = F.smooth_l1_loss(q, tgt)
                opt.zero_grad(); loss.backward(); opt.step()
                if global_step % cfg.target_update == 0:
                    target.load_state_dict(qnet.state_dict())

            if res.done:
                success = (env.position == env.goal)
                break
        rwin.append(ep_reward); swin.append(1.0 if success else 0.0)
        if (ep + 1) % log_every == 0:
            train_curve.append((ep + 1, round(float(np.mean(rwin)), 3), round(float(np.mean(swin)), 3)))

    eval_metrics = evaluate(qnet, cfg, seed, device, eval_episodes)
    return train_curve, eval_metrics, in_dim


def evaluate(qnet, cfg: DQNConfig, seed: int, device, n_eval: int):
    """Greedy evaluation. H5/H10/H20 = success within 5/10/20 steps (schema metric)."""
    env = GridEnv(grid_size=cfg.grid_size, max_steps=cfg.max_steps, seed=seed)
    mem = RetrievalMemory(k=cfg.memory_k) if cfg.use_memory else None
    h5 = h10 = h20 = succ = 0
    eval_seed_base = seed * 1000  # distinct, deterministic eval goals per seed
    for i in range(n_eval):
        goal = _shuffled_goal(eval_seed_base, i, cfg.grid_size)
        env.start = (0, 0); env.goal = goal
        env.reset()
        if mem is not None:
            mem.reset()
        steps = 0
        for t in range(cfg.max_steps):
            s = _norm_state(env.position, env.goal, cfg.grid_size, mem)
            with torch.no_grad():
                a = int(qnet(torch.from_numpy(s).float().unsqueeze(0).to(device)).argmax(dim=1).item())
            res = env.step(a)
            if mem is not None:
                g = cfg.grid_size - 1
                mem.store((env.position[0] / g, env.position[1] / g), a, res.reward)
            steps += 1
            if res.done:
                break
        if env.position == env.goal and not env.terminated_by_timeout:
            succ += 1
            if steps <= 5: h5 += 1
            if steps <= 10: h10 += 1
            if steps <= 20: h20 += 1
    return {
        "h5_success_rate": h5 / n_eval,
        "h10_success_rate": h10 / n_eval,
        "h20_success_rate": h20 / n_eval,
        "success_rate": succ / n_eval,
        "n_eval": n_eval,
    }


