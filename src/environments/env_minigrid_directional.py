"""MiniGrid direction-aware diagnostic wrapper.

RCA diagnostic wrapper. This wrapper exposes 4 compass-direction actions
that align with the Agent's GridWorld ACTIONS deltas:

  GridWorld ACTIONS = [(0,1), (0,-1), (1,0), (-1,0)] = [right, left, down, up]

The old wrapper (env_minigrid.py) mapped these indices to MiniGrid's
[turn_left, turn_right, forward, done] — a complete mismatch. The Agent's
greedy heuristic thought action 0 meant "move right" but MiniGrid executed
"turn left". This is the root cause of the H20=0.0 floor result.

This wrapper fixes the mismatch by:
  - Action 0 = move_east  (delta 0,+1) → internally: turn east + forward
  - Action 1 = move_west  (delta 0,-1) → internally: turn west + forward
  - Action 2 = move_south (delta +1,0) → internally: turn south + forward
  - Action 3 = move_north (delta -1,0) → internally: turn north + forward

Each compass action internally handles orientation, so the Agent's greedy
heuristic correctly computes Manhattan distance and picks the right direction.

This is DIAGNOSTIC ONLY. If this wrapper succeeds where the old one fails,
the MiniGrid floor result is WRAPPER_POLICY_MISMATCH, not task-family failure.

Constraints honored (per kickoff):
  - Does NOT modify ahm_agent.py, ahm_memory.py, minihack.py, tmaze.py,
    factory.py, or env_minigrid.py.
  - New file only.
  - Allows all 7 RCA candidate tasks (5 easier + 2 old).
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

try:
    from .base import BaseEnv, StepResult
except ImportError:
    from base import BaseEnv, StepResult


class MiniGridDependencyError(RuntimeError):
    pass


# 4 compass-direction actions ALIGNED with GridWorld's ACTIONS deltas.
# GridWorld: [(0,1), (0,-1), (1,0), (-1,0)] = [right, left, down, up]
# We use the same index-to-delta mapping so the Agent's greedy heuristic
# picks the correct compass direction.
#   0 = move_east   (delta 0,+1, col+1)
#   1 = move_west   (delta 0,-1, col-1)
#   2 = move_south  (delta +1,0, row+1)
#   3 = move_north  (delta -1,0, row-1)
ACTIONS = [
    (0, 1),   # 0 move_east  (right)
    (0, -1),  # 1 move_west  (left)
    (1, 0),   # 2 move_south (down)
    (-1, 0),  # 3 move_north (up)
]
ACTION_NAMES = ["move_east", "move_west", "move_south", "move_north"]

# Mapping from our compass action index to the MiniGrid agent_dir needed.
# MiniGrid agent_dir: 0=east, 1=south, 2=west, 3=north
# Our actions:        0=east, 1=west,  2=south, 3=north
_COMPASS_TO_MG_DIR = {
    0: 0,  # move_east  -> agent_dir=0 (east)
    1: 2,  # move_west  -> agent_dir=2 (west)
    2: 1,  # move_south -> agent_dir=1 (south)
    3: 3,  # move_north -> agent_dir=3 (north)
}

# RCA candidate tasks (5 easier + 2 old for comparison).
RCA_CANDIDATE_TASKS = {
    "MiniGrid-Empty-5x5-v0": "RCA-E5",
    "MiniGrid-Empty-6x6-v0": "RCA-E6",
    "MiniGrid-Empty-8x8-v0": "RCA-E8",
    "MiniGrid-FourRooms-v0": "RCA-FR",
    "MiniGrid-SimpleCrossingS9N1-v0": "RCA-SC",
    "MiniGrid-DoorKey-8x8-v0": "RCA-DK",
    "MiniGrid-MultiRoom-N2-S4-v0": "RCA-MR",
}


class MiniGridDirectionalEnv(BaseEnv):
    """Direction-aware MiniGrid wrapper for RCA diagnostics.

    Each compass-direction action internally:
      1. Reads current agent_dir from MiniGrid
      2. Computes shortest turn sequence to face target direction
      3. Executes turn(s) + forward in one logical step
      4. Returns final position/reward/done

    This makes the Agent's greedy heuristic (which picks the action
    that minimizes Manhattan distance to goal) work correctly for
    MiniGrid navigation.
    """

    env_name = "minigrid_directional"

    def __init__(
        self,
        task: str = "MiniGrid-Empty-5x5-v0",
        seed: int = 42,
        max_steps: int = 100,
    ):
        if task not in RCA_CANDIDATE_TASKS:
            raise MiniGridDependencyError(
                f"Task '{task}' is not in the RCA candidate task set "
                f"{sorted(RCA_CANDIDATE_TASKS.keys())}."
            )

        self.task = task
        self.seed = int(seed)
        self.max_steps = int(max_steps)
        self.grid_size = 8  # Refined on reset.
        self.start: tuple[int, int] = (0, 0)
        self.goal: tuple[int, int] = (0, 0)
        self.position: tuple[int, int] = (0, 0)
        self.steps_taken = 0
        self.cumulative_reward = 0.0
        self.done = False
        self.terminated_by_timeout = False
        self._last_reward = 0.0
        self._last_terminated = False
        self._last_truncated = False
        self._internal_mg_steps = 0

        try:
            import gymnasium as gym_api
        except ImportError as exc:
            raise MiniGridDependencyError(
                "MiniGrid fallback requires gymnasium."
            ) from exc

        try:
            import minigrid  # noqa: F401
        except ImportError as exc:
            raise MiniGridDependencyError(
                "MiniGrid fallback requires the 'minigrid' package."
            ) from exc

        self._gym = gym_api
        self._env = self._gym.make(task)
        try:
            self._env.action_space.seed(self.seed)
        except Exception:
            pass

    # -- BaseEnv lifecycle -------------------------------------------------

    def reset(self) -> tuple[int, int]:
        try:
            reset_result = self._env.reset(seed=self.seed)
        except TypeError:
            reset_result = self._env.reset()
        obs = reset_result[0] if isinstance(reset_result, tuple) else reset_result
        self._update_state_from_obs(obs)
        self.steps_taken = 0
        self.cumulative_reward = 0.0
        self.done = False
        self.terminated_by_timeout = False
        self._last_reward = 0.0
        self._last_terminated = False
        self._last_truncated = False
        self._internal_mg_steps = 0
        self.start = self.position
        return self.position

    def step(self, action_idx: int) -> StepResult:
        """Execute one compass-direction action.

        Internally: turn to face target direction, then step forward.
        Each compass action counts as ONE logical step for the outer loop,
        but may consume 1-3 MiniGrid steps internally.
        """
        if self.done:
            return StepResult(
                position=self.position,
                reward=0.0,
                done=True,
                manhattan_to_goal=self.get_manhattan_distance(),
            )

        # Clamp to 4 compass actions.
        if action_idx not in (0, 1, 2, 3):
            action_idx = 0

        target_dir = _COMPASS_TO_MG_DIR[action_idx]
        step_reward = 0.0
        step_done = False

        # Phase 1: Turn to face target direction.
        current_dir = self._get_agent_dir()
        turns_needed = (target_dir - current_dir) % 4
        if turns_needed == 3:
            # Turn left once instead of right 3 times.
            obs, r, term, trunc, info = self._mg_step(0)  # left
            step_reward += float(r)
            self._internal_mg_steps += 1
            if term or trunc:
                step_done = True
        elif turns_needed == 2:
            for _ in range(2):
                obs, r, term, trunc, info = self._mg_step(0)  # left
                step_reward += float(r)
                self._internal_mg_steps += 1
                if term or trunc:
                    step_done = True
                    break
        elif turns_needed == 1:
            obs, r, term, trunc, info = self._mg_step(1)  # right
            step_reward += float(r)
            self._internal_mg_steps += 1
            if term or trunc:
                step_done = True
        # turns_needed == 0: already facing correct direction.

        # Phase 2: Step forward (if not already done from turning).
        if not step_done:
            obs, r, term, trunc, info = self._mg_step(2)  # forward
            step_reward += float(r)
            self._internal_mg_steps += 1
            if term or trunc:
                step_done = True

        self._last_reward = step_reward
        self.steps_taken += 1
        self.cumulative_reward += step_reward

        timeout = self.steps_taken >= self.max_steps
        if timeout:
            self.done = True
            self.terminated_by_timeout = True
        elif step_done:
            self.done = True
            self.terminated_by_timeout = False

        return StepResult(
            position=self.position,
            reward=step_reward,
            done=self.done,
            manhattan_to_goal=self.get_manhattan_distance(),
        )

    # -- BaseEnv action helpers -------------------------------------------

    def get_valid_actions(self) -> list[int]:
        return [0, 1, 2, 3]

    def get_action_deltas(self) -> list[tuple[int, int]]:
        return list(ACTIONS)

    def is_success(self) -> bool:
        return bool(self._last_terminated and self._last_reward > 0)

    def close(self) -> None:
        try:
            self._env.close()
        except Exception:
            pass

    # -- internals ---------------------------------------------------------

    def _get_agent_dir(self) -> int:
        """Read current agent direction from MiniGrid.

        MiniGrid agent_dir: 0=east, 1=south, 2=west, 3=north.
        """
        try:
            return int(self._env.unwrapped.agent_dir)
        except Exception:
            return 0

    def _mg_step(self, mg_action: int):
        """Execute a single MiniGrid action and return the 5-tuple."""
        step_result = self._env.step(mg_action)
        if len(step_result) == 5:
            obs, reward, terminated, truncated, info = step_result
        else:
            obs, reward, done, info = step_result
            terminated = bool(done)
            truncated = False

        self._last_terminated = bool(terminated)
        self._last_truncated = bool(truncated)
        self._update_state_from_obs(obs)

        return obs, reward, terminated, truncated, info

    def _update_state_from_obs(self, obs: Any) -> None:
        """Pull (position, goal, grid_size) from MiniGrid internal state."""
        GOAL_TYPE_NAME = "goal"
        try:
            base = self._env.unwrapped
            grid = getattr(base, "grid", None)
            width = getattr(base, "width", None)
            height = getattr(base, "height", None)
            if width and height:
                self.grid_size = max(int(width), int(height))
            agent_pos = getattr(base, "agent_pos", None)
            if agent_pos is not None:
                self.position = (int(agent_pos[1]), int(agent_pos[0]))
            if grid is not None and width and height:
                for r in range(int(height) - 1, -1, -1):
                    found: Optional[Tuple[int, int]] = None
                    for c in range(int(width) - 1, -1, -1):
                        cell = grid.get(c, r)
                        if cell is None:
                            continue
                        cell_type = getattr(cell, "type", None)
                        if cell_type == GOAL_TYPE_NAME:
                            found = (r, c)
                            break
                    if found is not None:
                        self.goal = found
                        break
        except Exception:
            return
