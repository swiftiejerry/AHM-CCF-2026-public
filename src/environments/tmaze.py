"""T-Maze working memory environment."""
from __future__ import annotations

import random
from typing import Optional

try:
    from .base import BaseEnv, StepResult
except ImportError:
    from base import BaseEnv, StepResult

ACTIONS = [(0, 1), (0, -1), (1, 0), (-1, 0)]
ACTION_NAMES = ["right", "left", "down", "up"]

# Action indices (shared global convention, see gridworld.py)
A_RIGHT = 0
A_LEFT = 1
A_DOWN = 2
A_UP = 3


class TMazeEnv(BaseEnv):
    """Anti-collaboration T-Maze for honest working-memory probing.

    Physical layout (single horizontal corridor on row 1, two vertical arms at the end):

        cue segment            delay segment        junction + arms
        col 0 .. clue_cols-1   clue_cols .. L-1      col L
        ----------------------------------------------------
        row0:                                        arm_top    = (0, L)
        row1: ===== corridor (agent walks left->right) ====J=== junction = (1, L)
        row2:                                        arm_bottom = (2, L)

    Anti-collaboration guarantees (R-NC):
      * Cue segment does NOT lock the action: valid_actions = [right, left]
        (>=2 options, identical for clue=left/right) -> env never forces the
        agent toward the answer.
      * Junction is two-way open: valid_actions = [up, down] (both arms legal),
        and identical for both clues.
      * env.goal during navigation points to the *junction* (neutral, both arms
        equidistant), never to the correct arm -> greedy policy gets no leak.
      * The only clue channel is the *observable agent row* inside the cue
        segment (row 0 for left, row 2 for right). This is what the existing
        record_step/retrieve pipeline can store, with NO change to agent/memory.
    """

    env_name = "tmaze"

    def __init__(
        self,
        corridor_length: int = 5,
        max_steps: int = 50,
        seed: int = 42,
        forced_clue: Optional[int] = None,
        clue_cols: int = 2,
    ):
        self.corridor_length = corridor_length
        # clue is visible for the first `clue_cols` columns of the corridor,
        # then hidden for the remaining "delay" columns before the junction.
        self.clue_cols = max(1, min(clue_cols, corridor_length))
        self.grid_size = max(corridor_length + 1, 3)
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.forced_clue = forced_clue

        self._junction = (1, corridor_length)
        self._arm_top = (0, corridor_length)
        self._arm_bottom = (2, corridor_length)
        self.start = (1, 0)

        self.clue_direction: int = 0
        self.position = self.start
        self.goal = self._junction
        self.steps_taken = 0
        self.cumulative_reward = 0.0
        self.done = False
        self.terminated_by_timeout = False
        self._passed_junction = False
        self._success = False

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def reset(self) -> tuple[int, int]:
        self.clue_direction = (
            self.forced_clue
            if self.forced_clue is not None
            else self.rng.choice([0, 1])
        )
        self.position = self.start
        self.goal = self._junction
        self.steps_taken = 0
        self.cumulative_reward = 0.0
        self.done = False
        self.terminated_by_timeout = False
        self._passed_junction = False
        self._success = False
        return self.get_agent_position()

    # ------------------------------------------------------------------
    # observation helpers
    # ------------------------------------------------------------------
    def _in_cue_segment(self, position: tuple[int, int]) -> bool:
        r, c = position
        return r == 1 and 0 <= c < self.clue_cols

    def get_agent_position(self) -> tuple[int, int]:
        # Inside the cue segment the agent observes its row shifted to encode
        # the clue (row 0 = left, row 2 = right). This is the ONLY clue channel
        # and it is a genuine observable state difference (R-NC 3.3), not a
        # forced action.
        if self._in_cue_segment(self.position):
            r, c = self.position
            clue_row = 0 if self.clue_direction == 0 else 2
            return (clue_row, c)
        return self.position

    def get_goal_position(self) -> tuple[int, int]:
        # Navigation goal = junction (neutral; both arms are equidistant from it,
        # so a greedy policy gets NO directional hint about the correct arm).
        # Only after termination do we expose the correct arm, purely for
        # bookkeeping/success accounting; the agent never acts on it.
        if self.done:
            return self._correct_arm()
        return self._junction

    def get_valid_actions(self) -> list[int]:
        r, c = self.position
        # At the junction: both arms open, clue-independent.
        if (r, c) == self._junction:
            return [A_UP, A_DOWN]
        # Inside the corridor (cue + delay segments): forward/backward only,
        # >=2 options, identical for both clues, never locked to one direction.
        if r == 1 and 0 <= c < self.corridor_length:
            if c == 0:
                return [A_RIGHT, A_LEFT]  # left stays in place (wall), still 2 legal idx
            return [A_RIGHT, A_LEFT]
        # On an arm cell (terminal-ish) fall back to all (won't be used post-done)
        return [A_RIGHT, A_LEFT, A_UP, A_DOWN]

    # ------------------------------------------------------------------
    # dynamics
    # ------------------------------------------------------------------
    def _is_corridor_cell(self, r: int, c: int) -> bool:
        return r == 1 and 0 <= c <= self.corridor_length

    def step(self, action_idx: int) -> StepResult:
        if self.done:
            return StepResult(
                position=self.get_agent_position(),
                reward=0.0,
                done=True,
                manhattan_to_goal=self._observable_distance(),
            )

        valid = self.get_valid_actions()
        if action_idx not in valid:
            action_idx = valid[0]

        r, c = self.position

        if (r, c) == self._junction:
            # Commit to an arm.
            if action_idx == A_UP:
                self.position = self._arm_top
            elif action_idx == A_DOWN:
                self.position = self._arm_bottom
            # any other (shouldn't happen) keeps position
        else:
            dr, dc = ACTIONS[action_idx]
            nr, nc = r + dr, c + dc
            if self._is_corridor_cell(nr, nc):
                self.position = (nr, nc)
            # otherwise blocked (wall): stay in place, still consumes a step

        self.steps_taken += 1

        if self.position == self._junction:
            self._passed_junction = True

        reward = -0.1
        self._success = False

        if self.position == self._arm_top or self.position == self._arm_bottom:
            if self.position == self._correct_arm():
                reward = 1.0
                self._success = True
            else:
                reward = -1.0
                self._success = False
            self.done = True

        if not self.done and self.steps_taken >= self.max_steps:
            self.done = True
            self.terminated_by_timeout = True

        self.cumulative_reward += reward

        return StepResult(
            position=self.get_agent_position(),
            reward=reward,
            done=self.done,
            manhattan_to_goal=self._observable_distance(),
        )

    # ------------------------------------------------------------------
    # accounting helpers
    # ------------------------------------------------------------------
    def is_success(self) -> bool:
        return self._success

    def _correct_arm(self) -> tuple[int, int]:
        return self._arm_top if self.clue_direction == 0 else self._arm_bottom

    def _observable_distance(self) -> int:
        # Manhattan distance from the *observable* position to the *navigation*
        # goal (junction during nav). Inside the cue segment the observable row
        # is shifted, which is fine: it is the genuine observation the agent
        # would use, and the junction goal remains arm-neutral.
        obs = self.get_agent_position()
        goal = self._junction if not self.done else self._correct_arm()
        return abs(obs[0] - goal[0]) + abs(obs[1] - goal[1])

    def get_clue_direction(self) -> int:
        return self.clue_direction

    def get_clue_label(self) -> str:
        return "left" if self.clue_direction == 0 else "right"

    def get_passed_junction(self) -> bool:
        return self._passed_junction
