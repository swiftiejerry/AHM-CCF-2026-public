"""Synthetic Mixed-Retrieval Environment.

Dead-end trap design where greedy oscillates:
- Wall at (0,6),(1,5),(1,6) creates dead end at (0,5)
- From (0,4), greedy says RIGHT (distance 9), but (0,5) is a trap
- From (0,5), only valid move is LEFT back to (0,4) -> oscillation!
- Correct path: DOWN from (0,4) to (1,4), then detour around walls
- Memory at (0,4):
  Helpful: DOWN (avoids dead end)
  Harmful: RIGHT (enters dead end trap)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

try:
    from .base import BaseEnv, StepResult
except ImportError:
    from base import BaseEnv, StepResult

ACTIONS = [(0, 1), (0, -1), (1, 0), (-1, 0)]
ACTION_NAMES = ["right", "left", "down", "up"]
A_RIGHT, A_LEFT, A_DOWN, A_UP = 0, 1, 2, 3


@dataclass
class MixedMemoryEntry:
    position: tuple[int, int]
    action: int
    quality: str


class SyntheticMixedRetrievalEnv(BaseEnv):
    """Mixed-retrieval with dead-end trap where greedy oscillates."""

    env_name = "synthetic_mixed_retrieval"

    def __init__(
        self,
        grid_size: int = 8,
        max_steps: int = 25,
        seed: int = 42,
        helpful_probability: float = 0.5,
        retrieval_radius: int = 4,
        memory_retrieval_prob: float = 0.9,
        epsilon: float = 0.15,
        **kwargs,
    ):
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.seed = seed
        self.helpful_probability = helpful_probability
        self.retrieval_radius = retrieval_radius
        self.memory_retrieval_prob = memory_retrieval_prob
        self.epsilon = epsilon

        self.start = (0, 0)
        self.goal = (grid_size - 1, grid_size - 1)
        self._walls: set[tuple[int, int]] = set()

        self.position = self.start
        self.steps_taken = 0
        self.cumulative_reward = 0.0
        self.done = False
        self.terminated_by_timeout = False
        self._memory: list[MixedMemoryEntry] = []
        self._memory_reads = 0
        self._last_diagnostic: dict = {}
        self._agent_rng = random.Random(seed)

        self._decision_point = (0, 4)
        self._trap_position = (0, 5)

    def reset(self) -> tuple[int, int]:
        self.start = (0, 0)
        self.goal = (self.grid_size - 1, self.grid_size - 1)
        self.position = self.start
        self.steps_taken = 0
        self.cumulative_reward = 0.0
        self.done = False
        self.terminated_by_timeout = False
        self._last_diagnostic = {}
        self._agent_rng = random.Random(self.seed)

        self._build_maze()
        self._memory = []
        self._memory_reads = 0
        self._preload_advice()

        return self.position

    def _build_maze(self):
        """Build maze with dead-end trap at (0,5).

        Walls: (0,6),(1,5),(1,6) - creates dead end at (0,5).
        From (0,5), only valid move is LEFT to (0,4).
        Greedy from (0,4) says RIGHT (distance 9 < 10 for DOWN).
        But RIGHT leads to trap -> oscillation -> timeout.
        Correct: DOWN from (0,4) to (1,4), detour around walls.
        """
        gs = self.grid_size
        self._walls = set()
        if gs >= 7:
            self._walls.add((0, 6))
            self._walls.add((1, 5))
            self._walls.add((1, 6))
        self._decision_point = (0, min(4, gs - 2))
        self._trap_position = (0, min(5, gs - 1))

    def _preload_advice(self):
        """Store ONE advice entry at the decision point.

        Only store at the decision point to avoid noise from irrelevant positions.
        Helpful: DOWN (correct detour, avoids dead end)
        Harmful: RIGHT (greedy but leads to dead end trap)
        """
        dp = self._decision_point
        if dp is None:
            return

        is_helpful = self.rng.random() < self.helpful_probability
        if is_helpful:
            self._memory.append(MixedMemoryEntry(dp, A_DOWN, "helpful"))
        else:
            self._memory.append(MixedMemoryEntry(dp, A_RIGHT, "harmful"))

    def greedy_action(self, pos, goal):
        best_action = A_RIGHT
        best_dist = float("inf")
        for a in range(4):
            dr, dc = ACTIONS[a]
            nr, nc = pos[0] + dr, pos[1] + dc
            if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                if (nr, nc) not in self._walls:
                    dist = abs(nr - goal[0]) + abs(nc - goal[1])
                    if dist < best_dist:
                        best_dist = dist
                        best_action = a
        return best_action

    def manhattan(self, p1, p2):
        return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

    def compute_controller_action(self):
        if self._agent_rng.random() < self.epsilon:
            valid = self.get_valid_actions()
            return self._agent_rng.choice(valid)
        return self.greedy_action(self.position, self.goal)

    def retrieve_from_memory(self):
        self._memory_reads += 1
        if self._agent_rng.random() > self.memory_retrieval_prob:
            return None, None, None
        if not self._memory:
            return None, None, None
        best = min(self._memory, key=lambda m: self.manhattan(m.position, self.position))
        if self.manhattan(best.position, self.position) > self.retrieval_radius:
            return None, None, None
        age = self.rng.randint(0, 3) if best.quality == "helpful" else self.rng.randint(10, 20)
        return best.action, age, best.quality

    def get_valid_actions(self):
        valid = []
        for i, (dr, dc) in enumerate(ACTIONS):
            nr, nc = self.position[0] + dr, self.position[1] + dc
            if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                if (nr, nc) not in self._walls:
                    valid.append(i)
        return valid if valid else list(range(4))

    def step(self, action_idx):
        if self.done:
            return StepResult(self.position, 0.0, True, self.manhattan(self.position, self.goal))

        wall_hit = False
        dr, dc = ACTIONS[action_idx]
        nr, nc = self.position[0] + dr, self.position[1] + dc
        if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size and (nr, nc) not in self._walls:
            self.position = (nr, nc)
        else:
            wall_hit = True

        self.steps_taken += 1
        new_dist = self.manhattan(self.position, self.goal)

        reward = -0.1
        success = False
        if self.position == self.goal:
            reward, success, self.done = 1.0, True, True
        elif self.steps_taken >= self.max_steps:
            self.done = True
            self.terminated_by_timeout = True

        self.cumulative_reward += reward
        self._last_diagnostic = {"wall_hit": wall_hit, "success": success}
        return StepResult(self.position, reward, self.done, new_dist)

    def get_last_diagnostic(self):
        return self._last_diagnostic
