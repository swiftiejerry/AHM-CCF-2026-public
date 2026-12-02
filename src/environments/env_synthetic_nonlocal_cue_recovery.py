"""Non-local cue retrieval recovery environment.

This is a small T-maze style diagnostic environment. The environment only
executes the action supplied to ``step``; controller, retrieval, and gating
logic live in the runner.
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
A_RIGHT, A_LEFT, A_DOWN, A_UP = 0, 1, 2, 3

CUE_LEFT = 0
CUE_RIGHT = 1


@dataclass
class CueMemoryEntry:
    cue_key: int
    branch_action: int
    age: int
    quality: str


class NonlocalCueRecoveryEnv(BaseEnv):
    """Cue-dependent T-maze with controllable memory corruption."""

    env_name = "nonlocal_cue_recovery"

    def __init__(
        self,
        corridor_length: int = 6,
        max_steps: int = 30,
        seed: int = 42,
        helpful_fraction: float = 0.5,
        memory_retrieval_prob: float = 0.9,
        forced_cue: Optional[int] = None,
        noise_rate: float = 0.0,
    ):
        self.corridor_length = corridor_length
        self.grid_size = 3
        self.max_steps = max_steps
        self.seed = seed
        self.rng = random.Random(seed)
        self.helpful_fraction = helpful_fraction
        self.memory_retrieval_prob = memory_retrieval_prob
        self.forced_cue = forced_cue
        self.noise_rate = noise_rate

        self.start = (1, 0)
        self._junction = (1, corridor_length)
        self._arm_up = (0, corridor_length)
        self._arm_down = (2, corridor_length)

        self.cue = CUE_LEFT
        self.goal = self._junction
        self.position = self.start
        self.steps_taken = 0
        self.cumulative_reward = 0.0
        self.done = False
        self.terminated_by_timeout = False
        self._success = False
        self._memory: list[CueMemoryEntry] = []

    def reset(self) -> tuple[int, int]:
        self.cue = (
            self.forced_cue
            if self.forced_cue is not None
            else self.rng.choice([CUE_LEFT, CUE_RIGHT])
        )
        self.position = self.start
        self.goal = self._junction
        self.steps_taken = 0
        self.cumulative_reward = 0.0
        self.done = False
        self.terminated_by_timeout = False
        self._success = False
        self._memory = []
        self._preload_memory()
        return self.position

    def _preload_memory(self) -> None:
        correct_branch = A_UP if self.cue == CUE_LEFT else A_DOWN
        wrong_branch = A_DOWN if self.cue == CUE_LEFT else A_UP
        wrong_cue = CUE_RIGHT if self.cue == CUE_LEFT else CUE_LEFT

        is_helpful = self.rng.random() < self.helpful_fraction
        if is_helpful:
            cue_key = self.cue
            branch_action = correct_branch
            age = self.rng.randint(0, 2)
            quality = "helpful"
        else:
            cue_key = wrong_cue
            branch_action = wrong_branch
            age = self.rng.randint(10, 20)
            quality = "harmful"

        # Noise intentionally breaks cue_match == helpful. For helpful entries,
        # keep cue_match but corrupt the action. For harmful entries, keep a
        # fresh-looking correct action with cue match to test age/cue shortcuts.
        if self.rng.random() < self.noise_rate:
            if is_helpful:
                cue_key = self.cue
                branch_action = wrong_branch
                age = self.rng.randint(0, 2)
                quality = "harmful"
            else:
                cue_key = self.cue
                branch_action = correct_branch
                age = self.rng.randint(0, 5)
                quality = "helpful"

        self._memory.append(CueMemoryEntry(cue_key, branch_action, age, quality))

    def get_observed_cue(self) -> Optional[int]:
        # The cue is visible only near the beginning, not at the junction.
        row, col = self.position
        if col < 2:
            return CUE_LEFT if row == 0 else CUE_RIGHT
        return None

    def greedy_action(self, pos: tuple[int, int], goal: tuple[int, int]) -> int:
        row, col = pos
        goal_row, goal_col = goal
        if col < goal_col:
            return A_RIGHT
        if row < goal_row:
            return A_DOWN
        if row > goal_row:
            return A_UP
        return A_RIGHT

    def get_valid_actions(self) -> list[int]:
        row, col = self.position
        if (row, col) == self._junction:
            return [A_UP, A_DOWN]
        if row == 1 and 0 <= col < self.corridor_length:
            return [A_RIGHT] if col == 0 else [A_RIGHT, A_LEFT]
        return [A_RIGHT, A_LEFT, A_DOWN, A_UP]

    def step(self, action_idx: int) -> StepResult:
        if self.done:
            return StepResult(self.position, 0.0, True, self.get_manhattan_distance())

        row, col = self.position
        delta_row, delta_col = ACTIONS[action_idx]
        new_row, new_col = row + delta_row, col + delta_col
        if 0 <= new_row < self.grid_size and 0 <= new_col <= self.corridor_length + 1:
            self.position = (new_row, new_col)

        self.steps_taken += 1

        correct_arm = self._arm_up if self.cue == CUE_LEFT else self._arm_down
        wrong_arm = self._arm_down if self.cue == CUE_LEFT else self._arm_up

        reward = -0.1
        if self.position == correct_arm:
            reward = 1.0
            self._success = True
            self.done = True
        elif self.position == wrong_arm:
            reward = -1.0
            self.done = True
        elif self.steps_taken >= self.max_steps:
            self.done = True
            self.terminated_by_timeout = True

        self.cumulative_reward += reward
        return StepResult(self.position, reward, self.done, self.get_manhattan_distance())

    def get_last_diagnostic(self) -> dict:
        return {"success": self._success, "cue": self.cue}

