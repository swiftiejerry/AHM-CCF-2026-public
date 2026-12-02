"""MiniHack environment adapter."""
from __future__ import annotations

from typing import Any, Optional

try:
    from .base import BaseEnv, StepResult
except ImportError:
    from base import BaseEnv, StepResult


class MiniHackDependencyError(RuntimeError):
    pass


class MiniHackEnv(BaseEnv):
    env_name = "minihack"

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
        self.position = self.start
        self.steps_taken = 0
        self.cumulative_reward = 0.0
        self.done = False
        self.terminated_by_timeout = False
        self._last_obs: Any = None
        self._last_reward = 0.0
        self._last_terminated = False
        self._last_truncated = False
        self._action_deltas = [
            (-1, 0),  # N
            (0, 1),   # E
            (1, 0),   # S
            (0, -1),  # W
            (-1, 1),  # NE
            (1, 1),   # SE
            (1, -1),  # SW
            (-1, -1), # NW
        ]

        try:
            import minihack  # noqa: F401
        except ImportError as exc:
            raise MiniHackDependencyError(
                "Real MiniHack validation requires the 'minihack' package and its "
                "'nle' dependency. The local proxy environment is intentionally not "
                "used for env='minihack'."
            ) from exc

        try:
            import gymnasium as gym_api
        except ImportError:
            try:
                import gym as gym_api
            except ImportError as exc:
                raise MiniHackDependencyError(
                    "Real MiniHack validation requires gymnasium or gym."
                ) from exc

        self._gym = gym_api
        self._env = self._make_env(task, seed)

    def _make_env(self, task: str, seed: int):
        kwargs = {
            "observation_keys": ("glyphs", "chars", "blstats", "message"),
            "savedir": None,
            "max_episode_steps": self.max_steps,
        }
        try:
            import minihack  # noqa: F401
            from minihack.navigation import MOVE_ACTIONS

            kwargs["actions"] = tuple(MOVE_ACTIONS)
        except ImportError:
            pass

        try:
            env = self._gym.make(task, **kwargs)
        except TypeError:
            env = self._gym.make(task)

        try:
            env.action_space.seed(seed)
        except Exception:
            pass
        return env

    def reset(self):
        reset_result = self._env.reset(seed=self.seed)
        obs = reset_result[0] if isinstance(reset_result, tuple) else reset_result
        self._last_obs = obs
        self.steps_taken = 0
        self.cumulative_reward = 0.0
        self.done = False
        self.terminated_by_timeout = False
        self._last_reward = 0.0
        self._last_terminated = False
        self._last_truncated = False
        self._update_state_from_obs(obs)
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

        result = self._env.step(action_idx)
        if len(result) == 5:
            obs, reward, terminated, truncated, _info = result
            done = bool(terminated or truncated)
            timeout = bool(truncated)
        else:
            obs, reward, done, _info = result
            terminated = done
            truncated = False
            timeout = False

        self._last_obs = obs
        self._last_reward = float(reward)
        self._last_terminated = bool(terminated)
        self._last_truncated = bool(truncated)
        self.steps_taken += 1
        self._update_state_from_obs(obs)
        self.done = bool(done)
        self.terminated_by_timeout = bool(timeout or self.steps_taken >= self.max_steps)
        if self.steps_taken >= self.max_steps:
            self.done = True

        self.cumulative_reward += float(reward)
        return StepResult(
            position=self.position,
            reward=float(reward),
            done=self.done,
            manhattan_to_goal=self.get_manhattan_distance(),
        )

    def get_valid_actions(self) -> list[int]:
        try:
            n = int(self._env.action_space.n)
        except Exception:
            n = len(self._action_deltas)
        return list(range(min(n, len(self._action_deltas))))

    def get_action_deltas(self) -> list[tuple[int, int]]:
        return self._action_deltas[: len(self.get_valid_actions())]

    def is_success(self) -> bool:
        return bool(self._last_terminated and self._last_reward > 0)

    def close(self) -> None:
        try:
            self._env.close()
        except Exception:
            pass

    def _update_state_from_obs(self, obs) -> None:
        if not isinstance(obs, dict):
            return

        blstats = obs.get("blstats")
        if blstats is not None and len(blstats) >= 2:
            x = int(blstats[0])
            y = int(blstats[1])
            self.position = (y, x)

        chars = obs.get("chars")
        if chars is not None:
            try:
                rows, cols = chars.shape[:2]
                self.grid_size = max(int(rows), int(cols))
                terrain_cells = []
                for r in range(int(rows)):
                    for c in range(int(cols)):
                        ch = chr(int(chars[r][c]))
                        if ch == ">":
                            self.goal = (r, c)
                            return
                        if ch in ".}`{}":
                            terrain_cells.append((r, c))
                if self.task == "MiniHack-River-Narrow-v0" and terrain_cells:
                    min_r = min(r for r, _ in terrain_cells)
                    min_c = min(c for _, c in terrain_cells)
                    self.goal = (min_r + 2, min_c + 24)
            except Exception:
                return
