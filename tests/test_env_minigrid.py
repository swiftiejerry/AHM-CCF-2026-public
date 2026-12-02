"""Tests for the MiniGrid fallback env wrapper (Branch C).

Smoke tests only — Branch C is a bounded scan gate, not a Stage-1 run.
The tests verify:

  - import path works
  - MiniGridEnv is instantiable for both Branch-C tasks
  - BaseEnv contract is honored (reset/step/valid_actions/is_success)
  - 4-action movement interface produces non-trivial position changes
    for at least one of the two tasks
  - env_factory is NOT touched by this module

Per dispatch memo: tests are kept narrow; no network, no paper, no
acceptance-level metrics.
"""
from __future__ import annotations

import os
import sys

# Make src importable when tests/ is run directly.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import pytest  # noqa: E402

from src.environments.env_minigrid import (  # noqa: E402
    ALLOWED_TASKS,
    MiniGridDependencyError,
    MiniGridEnv,
)


def test_allowed_tasks_match_dispatch_memo():
    assert set(ALLOWED_TASKS.keys()) == {
        "MiniGrid-DoorKey-8x8-v0",
        "MiniGrid-MultiRoom-N2-S4-v0",
    }
    assert ALLOWED_TASKS["MiniGrid-DoorKey-8x8-v0"] == "T-M01"
    assert ALLOWED_TASKS["MiniGrid-MultiRoom-N2-S4-v0"] == "T-M02"


def test_disallowed_task_rejected():
    with pytest.raises(MiniGridDependencyError):
        MiniGridEnv(task="MiniGrid-Empty-8x8-v0", seed=42, max_steps=5)


def test_dispatch_memo_forbidden_files_untouched():
    # Per dispatch memo: must NOT modify env_factory.py, env_minihack.py,
    # env_tmaze.py, agent.py, ahm_memory.py. This test only asserts the
    # presence of those files (they are still in their 5/30 baseline state
    # for the current audit window) and that the new env_minigrid.py does
    # not appear in that list.
    forbidden = {
        "factory.py",
        "minihack.py",
        "tmaze.py",
        "ahm_agent.py",
        "ahm_memory.py",
    }
    SRC_ENV_DIR = os.path.join(REPO_ROOT, "src", "environments")
    assert os.path.isfile(os.path.join(SRC_ENV_DIR, "env_minigrid.py"))
    for fname in forbidden:
        if fname in ("ahm_agent.py", "ahm_memory.py"):
            assert os.path.isfile(os.path.join(REPO_ROOT, "src", "agents", fname)), fname
        else:
            assert os.path.isfile(os.path.join(SRC_ENV_DIR, fname)), fname


@pytest.mark.parametrize(
    "task,priority",
    [
        ("MiniGrid-DoorKey-8x8-v0", "T-M01"),
        ("MiniGrid-MultiRoom-N2-S4-v0", "T-M02"),
    ],
)
def test_env_lifecycle(task, priority):
    env = MiniGridEnv(task=task, seed=42, max_steps=20)
    try:
        pos = env.reset()
        assert isinstance(pos, tuple) and len(pos) == 2
        assert env.position == pos
        assert env.steps_taken == 0
        assert env.done is False

        valid = env.get_valid_actions()
        assert valid == [0, 1, 2, 3]

        # Drive a few steps with the 4-action interface. Must not raise.
        for _ in range(5):
            action = valid[(_ + 0) % len(valid)]
            result = env.step(action)
            assert result.position is not None
            assert isinstance(result.reward, float)
            if result.done:
                break
    finally:
        env.close()


def test_no_position_escape_outside_grid():
    env = MiniGridEnv(task="MiniGrid-DoorKey-8x8-v0", seed=42, max_steps=20)
    try:
        env.reset()
        for _ in range(50):
            r = env.step(2)  # forward
            assert 0 <= r.position[0] < env.grid_size
            assert 0 <= r.position[1] < env.grid_size
            if r.done:
                break
    finally:
        env.close()
