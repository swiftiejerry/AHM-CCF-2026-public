"""Environment factory for creating task instances."""
from __future__ import annotations

try:
    from .base import BaseEnv
    from .gridworld import GridEnv
    from .minihack import MiniHackEnv
    from .env_minihack_proxy import MiniHackProxyEnv
    from .tmaze import TMazeEnv
except ImportError:
    from base import BaseEnv
    from gridworld import GridEnv
    from minihack import MiniHackEnv
    from env_minihack_proxy import MiniHackProxyEnv
    from tmaze import TMazeEnv


def create_env(env_name: str, config: dict | None = None) -> BaseEnv:
    cfg = config or {}
    key = env_name.lower().strip()

    if key in {"grid", "gridworld"}:
        return GridEnv(
            grid_size=cfg.get("grid_size", 8),
            start=cfg.get("start"),
            goal=cfg.get("goal"),
            max_steps=cfg.get("max_steps", 50),
            seed=cfg.get("seed", 42),
        )

    if key in {"minihack", "minihack-river-narrow-v0"}:
        return MiniHackEnv(
            task=cfg.get("task", "MiniHack-River-Narrow-v0"),
            seed=cfg.get("seed", 42),
            grid_size=cfg.get("grid_size", 8),
            max_steps=cfg.get("max_steps", 80),
            start=cfg.get("start"),
            goal=cfg.get("goal"),
        )

    if key in {"minihack_proxy", "minihack-proxy"}:
        return MiniHackProxyEnv(
            task=cfg.get("task", "MiniHack-River-Narrow-v0"),
            seed=cfg.get("seed", 42),
            grid_size=cfg.get("grid_size", 8),
            max_steps=cfg.get("max_steps", 80),
            start=cfg.get("start"),
            goal=cfg.get("goal"),
        )

    if key in {"tmaze", "t-maze", "t_maze"}:
        return TMazeEnv(
            corridor_length=cfg.get("corridor_length", 5),
            max_steps=cfg.get("max_steps", 50),
            seed=cfg.get("seed", 42),
        )

    raise ValueError(f"Unsupported environment '{env_name}'")
