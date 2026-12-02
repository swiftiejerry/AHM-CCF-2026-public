"""GridWorld navigation environment."""
import random
from typing import Optional

try:
    from .base import BaseEnv, StepResult
except ImportError:
    from base import BaseEnv, StepResult


ACTIONS = [(0, 1), (0, -1), (1, 0), (-1, 0)]
ACTION_NAMES = ["right", "left", "down", "up"]


class GridEnv(BaseEnv):
    env_name = "grid"

    def __init__(
        self,
        grid_size: int = 8,
        start: Optional[tuple[int, int]] = None,
        goal: Optional[tuple[int, int]] = None,
        max_steps: int = 50,
        seed: int = 42,
    ):
        self.grid_size = grid_size
        self.start = start or (0, 0)
        self.goal = goal or (grid_size - 1, grid_size - 1)
        self.max_steps = max_steps
        self.rng = random.Random(seed)

        self.position = self.start
        self.steps_taken = 0
        self.cumulative_reward = 0.0
        self.done = False
        self.terminated_by_timeout = False

    def reset(self) -> tuple[int, int]:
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
                manhattan_to_goal=self._manhattan(),
            )

        dr, dc = ACTIONS[action_idx]
        new_r = max(0, min(self.grid_size - 1, self.position[0] + dr))
        new_c = max(0, min(self.grid_size - 1, self.position[1] + dc))
        self.position = (new_r, new_c)
        self.steps_taken += 1

        dist = self._manhattan()
        reward = -0.1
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

    def _manhattan(self) -> int:
        return abs(self.position[0] - self.goal[0]) + abs(
            self.position[1] - self.goal[1]
        )

    def get_valid_actions(self) -> list[int]:
        valid = []
        for i, (dr, dc) in enumerate(ACTIONS):
            nr = self.position[0] + dr
            nc = self.position[1] + dc
            if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                valid.append(i)
        if not valid:
            valid = list(range(4))
        return valid
