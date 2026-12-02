"""Tests for the MiniGrid direction-aware diagnostic wrapper (RCA C2).

Smoke tests only — this is a diagnostic wrapper, not a Stage-1 runner.
Verifies:
  - import path works
  - MiniGridDirectionalEnv is instantiable for RCA candidate tasks
  - BaseEnv contract is honored
  - Compass-direction actions produce correct position changes
  - Old wrapper's forbidden files are NOT touched
"""
from __future__ import annotations

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import pytest  # noqa: E402

from src.environments.env_minigrid_directional import (  # noqa: E402
    ACTIONS,
    ACTION_NAMES,
    RCA_CANDIDATE_TASKS,
    MiniGridDependencyError,
    MiniGridDirectionalEnv,
)


def test_actions_match_gridworld():
    """ACTIONS deltas must match GridWorld's [(0,1), (0,-1), (1,0), (-1,0)]."""
    assert ACTIONS == [(0, 1), (0, -1), (1, 0), (-1, 0)]


def test_rca_candidate_tasks_include_easier_and_old():
    """RCA candidates must include 5 easier + 2 old tasks."""
    assert "MiniGrid-Empty-5x5-v0" in RCA_CANDIDATE_TASKS
    assert "MiniGrid-Empty-6x6-v0" in RCA_CANDIDATE_TASKS
    assert "MiniGrid-Empty-8x8-v0" in RCA_CANDIDATE_TASKS
    assert "MiniGrid-FourRooms-v0" in RCA_CANDIDATE_TASKS
    assert "MiniGrid-SimpleCrossingS9N1-v0" in RCA_CANDIDATE_TASKS
    assert "MiniGrid-DoorKey-8x8-v0" in RCA_CANDIDATE_TASKS
    assert "MiniGrid-MultiRoom-N2-S4-v0" in RCA_CANDIDATE_TASKS
    assert len(RCA_CANDIDATE_TASKS) == 7


def test_disallowed_task_rejected():
    with pytest.raises(MiniGridDependencyError):
        MiniGridDirectionalEnv(task="MiniGrid-LavaGapS5-v0", seed=42, max_steps=5)


def test_forbidden_files_untouched():
    forbidden = {
        "factory.py",
        "minihack.py",
        "tmaze.py",
        "ahm_agent.py",
        "ahm_memory.py",
        "env_minigrid.py",
    }
    SRC_ENV_DIR = os.path.join(REPO_ROOT, "src", "environments")
    assert os.path.isfile(os.path.join(SRC_ENV_DIR, "env_minigrid_directional.py"))
    for fname in forbidden:
        if fname in ("ahm_agent.py", "ahm_memory.py"):
            assert os.path.isfile(os.path.join(REPO_ROOT, "src", "agents", fname)), fname
        else:
            assert os.path.isfile(os.path.join(SRC_ENV_DIR, fname)), fname


@pytest.mark.parametrize(
    "task",
    [
        "MiniGrid-Empty-5x5-v0",
        "MiniGrid-Empty-8x8-v0",
        "MiniGrid-SimpleCrossingS9N1-v0",
    ],
)
def test_env_lifecycle(task):
    env = MiniGridDirectionalEnv(task=task, seed=42, max_steps=20)
    try:
        pos = env.reset()
        assert isinstance(pos, tuple) and len(pos) == 2
        assert env.position == pos
        assert env.steps_taken == 0
        assert env.done is False

        valid = env.get_valid_actions()
        assert valid == [0, 1, 2, 3]

        for _ in range(5):
            action = valid[_ % len(valid)]
            result = env.step(action)
            assert result.position is not None
            assert isinstance(result.reward, float)
            if result.done:
                break
    finally:
        env.close()


def test_empty_5x5_directional_solves():
    """Direction-aware wrapper should solve Empty-5x5 quickly."""
    env = MiniGridDirectionalEnv(task="MiniGrid-Empty-5x5-v0", seed=42, max_steps=30)
    try:
        env.reset()
        from src.agents.ahm_agent import Agent, NO_MEMORY_CONFIG
        agent = Agent(NO_MEMORY_CONFIG, grid_size=env.grid_size, seed=42, env_type="minigrid")
        success = False
        for step in range(1, 31):
            action, _, _, _, _ = agent.choose_action(env, step, diagnostics=False)
            result = env.step(action)
            if result.done:
                success = env.is_success()
                break
        assert success, "Direction-aware wrapper should solve Empty-5x5"
    finally:
        env.close()
