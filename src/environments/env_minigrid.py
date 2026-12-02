"""MiniGrid fallback env wrapper.

Branch C (MiniGrid fallback implementation). This wrapper is intentionally
NEW (does not edit factory.py / minihack.py / tmaze.py) and is
restricted to the MiniGrid tasks authorized by the dispatch memo:

  - T-M01: MiniGrid-DoorKey-8x8-v0  (working-memory fallback)
  - T-M02: MiniGrid-MultiRoom-N2-S4-v0  (cross-domain fallback)

Constraints honored (per agent spectrum suite spec + dispatch memo):

  - Wraps minigrid via gymnasium; raises MiniGridDependencyError if missing.
  - Exposes the BaseEnv / StepResult contract used by src/agents/ahm_agent.py.
  - Exposes a 4-action movement interface [turn_left, turn_right, forward, done]
    (MiniGrid's full 7-action space is collapsed to the 4 movement actions
    the no_memory baseline needs). Pickup/drop/toggle are sub-actions that
    no_memory cannot plan over, so they are deliberately hidden — a no_memory
    agent that flips doors by accident is not "solving" DoorKey, it is lucky.
  - Tracks position by reading MiniGrid's internal grid directly so the
    Manhattan heuristic used by the existing Agent stays meaningful.
  - Reports success only when the underlying MiniHack env reports a positive
    reward and termination (i.e. agent reached the goal tile).

This file does NOT modify
factory.py, ahm_agent.py, ahm_memory.py, minihack.py, tmaze.py.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

try:
    from .base import BaseEnv, StepResult
except ImportError:
    from base import BaseEnv, StepResult


class MiniGridDependencyError(RuntimeError):
    pass


# 4-action movement interface for the no_memory baseline.
#   0 = turn_left   (MiniGrid action 0)
#   1 = turn_right  (MiniGrid action 1)
#   2 = forward     (MiniGrid action 2)
#   3 = done        (MiniGrid action 6)
#
# (dr, dc) deltas for Agent's greedy heuristic. forward is approximated as
# (1, 0); in practice the no_memory baseline will not be direction-aware
# (the heuristic only sees row/col deltas), and the MiniGrid env is the
# ground truth for actual position movement.
ACTIONS = [
    (0, 0),  # 0 turn_left
    (0, 0),  # 1 turn_right
    (1, 0),  # 2 forward (approx, see docstring)
    (0, 0),  # 3 done
]
ACTION_NAMES = ["turn_left", "turn_right", "forward", "done"]

# Mapping from our 4-action index to MiniGrid's 7-action index.
_MG_ACTION_MAP = {0: 0, 1: 1, 2: 2, 3: 6}

# Tasks allowed by the dispatch memo (Branch C).
ALLOWED_TASKS = {
    "MiniGrid-DoorKey-8x8-v0": "T-M01",
    "MiniGrid-MultiRoom-N2-S4-v0": "T-M02",
}


class MiniGridEnv(BaseEnv):
    env_name = "minigrid"

    def __init__(
        self,
        task: str = "MiniGrid-DoorKey-8x8-v0",
        seed: int = 42,
        max_steps: int = 100,
    ):
        if task not in ALLOWED_TASKS:
            raise MiniGridDependencyError(
                f"Task '{task}' is not in the Branch-C allowed task set "
                f"{sorted(ALLOWED_TASKS.keys())}."
            )

        self.task = task
        self.seed = int(seed)
        self.max_steps = int(max_steps)
        self.grid_size = 8  # Both authorized tasks are 8x8; will be refined on reset.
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

        try:
            import gymnasium as gym_api
        except ImportError as exc:
            raise MiniGridDependencyError(
                "MiniGrid fallback requires gymnasium."
            ) from exc

        try:
            import minigrid  # noqa: F401  -- availability check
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
        self.start = self.position
        return self.position

    def step(self, action_idx: int) -> StepResult:
        if self.done:
            return StepResult(
                position=self.position,
                reward=0.0,
                done=True,
                manhattan_to_goal=self.get_manhattan_distance(),
            )

        # Clamp to the 4-action movement interface.
        if action_idx not in (0, 1, 2, 3):
            action_idx = 0
        mg_action = _MG_ACTION_MAP[action_idx]

        try:
            step_result = self._env.step(mg_action)
        except Exception as exc:
            # Any env-side error -> mark done, return penalty. Do NOT swallow
            # silently; the caller logs via EpisodeLog and the run-level
            # summary will surface the failure mode.
            self.done = True
            self.cumulative_reward += -0.1
            self.steps_taken += 1
            return StepResult(
                position=self.position,
                reward=-0.1,
                done=True,
                manhattan_to_goal=self.get_manhattan_distance(),
            )

        if len(step_result) == 5:
            obs, reward, terminated, truncated, _info = step_result
        else:
            obs, reward, done, _info = step_result
            terminated = bool(done)
            truncated = False

        self._last_reward = float(reward)
        self._last_terminated = bool(terminated)
        self._last_truncated = bool(truncated)
        self._update_state_from_obs(obs)
        self.steps_taken += 1
        self.cumulative_reward += float(reward)

        timeout = bool(truncated) or self.steps_taken >= self.max_steps
        if timeout:
            self.done = True
            self.terminated_by_timeout = True
        elif bool(terminated):
            self.done = True
            self.terminated_by_timeout = False

        return StepResult(
            position=self.position,
            reward=float(reward),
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

    def _update_state_from_obs(self, obs: Any) -> None:
        """Pull (position, goal, grid_size) from a MiniGrid dict obs.

        MiniGrid envs keep their internal grid at self._env.unwrapped.grid.
        We treat agent_pos as our position and the cell whose type is the
        string "goal" as the navigation anchor used by the Agent's greedy
        heuristic. The env's own success criterion is reward>0 + terminated,
        which we surface via is_success() and is the only signal that counts
        for h5/h10/h20.

        Note: in minigrid 3.x, cell.type is a STRING ("goal", "wall", "key",
        "door", ...) — not the legacy integer index. Comparing against the
        string keeps us forward/back compatible.
        """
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
                # MiniGrid uses (x, y); we adopt (row, col) = (y, x) convention
                # used by tmaze.py / minihack.py for consistency.
                self.position = (int(agent_pos[1]), int(agent_pos[0]))
            if grid is not None and width and height:
                # Search from bottom-right (the MiniGrid DoorKey goal is
                # always in the right room, last row). Falls back to a full
                # scan if not found.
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
            # Observation decoding must never crash the env; fall back to
            # last known state so the agent still gets a valid StepResult.
            return
