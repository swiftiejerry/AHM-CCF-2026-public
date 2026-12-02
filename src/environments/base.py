"""Base environment interface for diagnostic experiments."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class StepResult:
    position: tuple[int, int]
    reward: float
    done: bool
    manhattan_to_goal: int


class BaseEnv(ABC):
    env_name: str = "base"

    grid_size: int
    start: tuple[int, int]
    goal: tuple[int, int]
    position: tuple[int, int]
    max_steps: int
    steps_taken: int
    cumulative_reward: float
    done: bool
    terminated_by_timeout: bool

    @abstractmethod
    def reset(self):
        raise NotImplementedError

    @abstractmethod
    def step(self, action_idx: int) -> StepResult:
        raise NotImplementedError

    @abstractmethod
    def get_valid_actions(self) -> list[int]:
        raise NotImplementedError

    def get_agent_position(self) -> tuple[int, int]:
        return self.position

    def get_goal_position(self) -> tuple[int, int]:
        return self.goal

    def get_start_position(self) -> tuple[int, int]:
        return self.start

    def get_grid_size(self) -> int:
        return self.grid_size

    def get_manhattan_distance(
        self,
        position: Optional[tuple[int, int]] = None,
        goal: Optional[tuple[int, int]] = None,
    ) -> int:
        pos = position if position is not None else self.position
        target = goal if goal is not None else self.goal
        return abs(pos[0] - target[0]) + abs(pos[1] - target[1])

    def is_done(self) -> bool:
        return self.done

    def is_timeout(self) -> bool:
        return self.terminated_by_timeout

