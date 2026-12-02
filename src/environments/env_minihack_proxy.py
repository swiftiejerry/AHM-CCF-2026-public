from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

try:
    from .base import BaseEnv, StepResult
    from .gridworld import ACTIONS
except ImportError:
    from base import BaseEnv, StepResult
    from gridworld import ACTIONS


@dataclass
class MiniHackProxyLayout:
    river_row: int
    bridge_col: int


class MiniHackProxyEnv(BaseEnv):
    env_name = "minihack_proxy"

    def __init__(
        self,
        task: str = "MiniHack-River-Narrow-v0",
        seed: int = 42,
        grid_size: int = 8,
        max_steps: int = 80,
        start: Optional[tuple[int, int]] = None,
        goal: Optional[tuple[int, int]] = None,
    ):
        self.task = task
        self.seed = seed
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.start = start or (0, 0)
        self.goal = goal or (grid_size - 1, grid_size - 1)
        self.rng = random.Random(seed)

        self._episode_index = 0
        self._layout = self._build_layout(seed)

        self.position = self.start
        self.steps_taken = 0
        self.cumulative_reward = 0.0
        self.done = False
        self.terminated_by_timeout = False

    def _build_layout(self, salt: int) -> MiniHackProxyLayout:
        if self.grid_size <= 2:
            return MiniHackProxyLayout(river_row=0, bridge_col=0)
        river_row = max(1, min(self.grid_size - 2, self.grid_size // 2))
        bridge_rng = random.Random(self.seed * 1000 + salt)
        bridge_col = bridge_rng.randint(1, self.grid_size - 2)
        return MiniHackProxyLayout(river_row=river_row, bridge_col=bridge_col)

    def _blocked(self, position: tuple[int, int]) -> bool:
        if self.task != "MiniHack-River-Narrow-v0":
            return False
        if position[0] != self._layout.river_row:
            return False
        return position[1] != self._layout.bridge_col

    def reset(self) -> tuple[int, int]:
        self._episode_index += 1
        self._layout = self._build_layout(self._episode_index)
        self.position = self.start
        self.steps_taken = 0
        self.cumulative_reward = 0.0
        self.done = False
        self.terminated_by_timeout = False
        return self.position

    def step(self, action_idx: int) -> StepResult:
        if self.done:
            return StepResult(
                position=self.position,
                reward=0.0,
                done=True,
                manhattan_to_goal=self.get_manhattan_distance(),
            )

        dr, dc = ACTIONS[action_idx]
        new_r = max(0, min(self.grid_size - 1, self.position[0] + dr))
        new_c = max(0, min(self.grid_size - 1, self.position[1] + dc))
        candidate = (new_r, new_c)

        reward = -0.1
        if self._blocked(candidate):
            candidate = self.position
            reward = -0.2

        self.position = candidate
        self.steps_taken += 1

        dist = self.get_manhattan_distance()
        if self.position == self.goal:
            reward = 1.0
            self.done = True
        elif self.steps_taken >= self.max_steps:
            self.done = True
            self.terminated_by_timeout = True

        self.cumulative_reward += reward

        return StepResult(
            position=self.position,
            reward=reward,
            done=self.done,
            manhattan_to_goal=dist,
        )

    def get_valid_actions(self) -> list[int]:
        valid = []
        for i, (dr, dc) in enumerate(ACTIONS):
            nr = max(0, min(self.grid_size - 1, self.position[0] + dr))
            nc = max(0, min(self.grid_size - 1, self.position[1] + dc))
            if not self._blocked((nr, nc)):
                valid.append(i)
        if not valid:
            valid = list(range(4))
        return valid
