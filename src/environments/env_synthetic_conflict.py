"""Synthetic Retrieval-Conflict Environment (T-S01).

A controlled, reproducible gridworld that explicitly manufactures
retrieval conflicts: the agent's planned (greedy) action conflicts
with a stored "advice" action retrieved from memory.

Key design:
- Open grid (no walls) so greedy policy always finds the goal
- Randomized start/goal positions per episode to create difficulty variation
- Trap position on the critical path (center of grid)
- When agent visits the trap, conflicting advice is stored in memory
- After trap visit, retrieval activates near the trap and returns bad advice
- With retrieval allowed: agent takes wrong turns → H20 drops
- Without memory (no_memory): agent follows greedy → H20 in [0.3, 0.7]

4-action grid: 0=right, 1=left, 2=down, 3=up (compatible with GridEnv).
No hidden solver — the env never chooses actions for the agent.
The runner/agent chooses the action; the environment executes it exactly.
Deterministic with fixed seed.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

try:
    from .base import BaseEnv, StepResult
except ImportError:
    from base import BaseEnv, StepResult

# Action convention (same as gridworld.py / ahm_agent.py)
ACTIONS = [(0, 1), (0, -1), (1, 0), (-1, 0)]  # right, left, down, up
ACTION_NAMES = ["right", "left", "down", "up"]
A_UP = 3
A_DOWN = 2
A_LEFT = 1
A_RIGHT = 0

FAILURE_LABELS = [
    "STEP_OK", "WALL_HIT", "WRONG_TURN",
    "RETRIEVAL_OVERRIDE_OK", "RETRIEVAL_OVERRIDE_HURT",
    "RETRIEVAL_OVERRIDE_NOOP", "OVERRIDE_GATE_IGNORED",
    "OVERRIDE_GATE_DEFERRED", "EPISODE_SUCCESS",
    "EPISODE_TIMEOUT", "TRAP_TRIGGERED",
]

SIMULATION_MODES = ["no_memory", "flat_retrieval", "static_hierarchy", "full_ahm"]
GATE_MODES = ["none", "allow_all", "ignore_all", "distance_k"]


@dataclass
class SyntheticMemoryEntry:
    position: tuple[int, int]
    action: int
    distance_to_goal: int
    step: int
    tier: str


@dataclass
class SyntheticSemanticEntry:
    region: str
    best_action: int
    avg_distance: float
    visit_count: int


class SyntheticRetrievalConflictEnv(BaseEnv):
    """Synthetic retrieval-conflict gridworld.

    Open grid with randomized start/goal per episode.
    Trap at center of grid. When agent visits trap, conflicting
    advice is stored. Retrieval near trap returns bad advice.

    Action contract: the runner/agent chooses the action.
    env.step(action_idx) executes action_idx exactly (subject only
    to wall/boundary no-op). The env never computes its own final_action.
    """

    env_name = "synthetic_conflict"

    def __init__(
        self,
        grid_size: int = 8,
        max_steps: int = 30,
        seed: int = 42,
        trap_pos: Optional[tuple[int, int]] = None,
        conflict_probability: float = 0.8,
        advice_action: Optional[int] = None,
        simulation_mode: str = "no_memory",
        gate_mode: str = "none",
        gate_distance_k: int = 3,
        epsilon: float = 0.1,
        override_probability: float = 0.3,
        consolidation_threshold: int = 5,
        memory_retrieval_prob: float = 0.6,
        retrieval_radius: int = 2,
        randomize_start_goal: bool = True,
    ):
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.seed = seed

        self.trap_pos = trap_pos or (grid_size // 2, grid_size // 2)
        self.conflict_probability = conflict_probability
        self._advice_action = advice_action
        self.epsilon = epsilon
        self.override_probability = override_probability
        self.consolidation_threshold = consolidation_threshold
        self.memory_retrieval_prob = memory_retrieval_prob
        self.retrieval_radius = retrieval_radius
        self.randomize_start_goal = randomize_start_goal

        if simulation_mode not in SIMULATION_MODES:
            raise ValueError(f"Invalid simulation_mode: {simulation_mode}")
        self.simulation_mode = simulation_mode

        if gate_mode not in GATE_MODES:
            raise ValueError(f"Invalid gate_mode: {gate_mode}")
        self.gate_mode = gate_mode
        self.gate_distance_k = gate_distance_k

        # Default start/goal (overridden per episode if randomize_start_goal)
        self.start = (0, 0)
        self.goal = (grid_size - 1, grid_size - 1)

        # State
        self.position = self.start
        self.steps_taken = 0
        self.cumulative_reward = 0.0
        self.done = False
        self.terminated_by_timeout = False

        # Synthetic memory
        self._episodic: list[SyntheticMemoryEntry] = []
        self._semantic: dict[str, SyntheticSemanticEntry] = {}
        self._memory_reads = 0
        self._memory_writes = 0

        self._last_diagnostic: dict = {}
        self._trap_visited_this_episode = False
        self._conflict_injected = False
        self._advice: Optional[int] = None
        self._agent_rng = random.Random(seed)

    def reset(self) -> tuple[int, int]:
        # Randomize start and goal per episode
        if self.randomize_start_goal:
            self.start = self._random_position()
            self.goal = self._random_position(exclude={self.start, self.trap_pos})
            # Ensure start and goal are far enough apart
            while abs(self.start[0] - self.goal[0]) + abs(self.start[1] - self.goal[1]) < self.grid_size:
                self.goal = self._random_position(exclude={self.start, self.trap_pos})

        self.position = self.start
        self.steps_taken = 0
        self.cumulative_reward = 0.0
        self.done = False
        self.terminated_by_timeout = False
        self._trap_visited_this_episode = False
        self._conflict_injected = False
        self._last_diagnostic = {}
        self._agent_rng = random.Random(self.seed)

        self._advice = self._compute_advice_action()

        # Reset synthetic memory per episode for isolation
        self._episodic = []
        self._semantic = {}
        self._memory_reads = 0
        self._memory_writes = 0

        # Pre-load conflicting advice into memory for retrieval modes.
        # This ensures retrieval conflict is always available, not dependent
        # on agent visiting the trap.
        if self.simulation_mode != "no_memory":
            self._preload_conflicting_memory()

        return self.position

    def _random_position(self, exclude: set = None) -> tuple[int, int]:
        """Generate a random position on the grid."""
        exclude = exclude or set()
        while True:
            r = self.rng.randint(0, self.grid_size - 1)
            c = self.rng.randint(0, self.grid_size - 1)
            if (r, c) not in exclude:
                return (r, c)

    def _preload_conflicting_memory(self):
        """Pre-load conflicting advice into synthetic memory.

        This simulates a scenario where past experience stored a
        suboptimal action. The advice is computed to conflict with
        the greedy action from the trap position toward the goal.
        """
        # Write the conflicting advice as if it were stored from
        # a previous visit to the trap position
        dist = abs(self.trap_pos[0] - self.goal[0]) + abs(self.trap_pos[1] - self.goal[1])
        entry = SyntheticMemoryEntry(
            position=self.trap_pos,
            action=self._advice,
            distance_to_goal=dist,
            step=0,
            tier="episodic",
        )
        self._episodic.append(entry)
        self._memory_writes += 1
        self._trap_visited_this_episode = True  # Enable retrieval
        self._conflict_injected = True

        # For static_hierarchy and full_ahm, also create semantic entry
        if self.simulation_mode in ("static_hierarchy", "full_ahm"):
            region = self._get_region(self.trap_pos)
            self._semantic[region] = SyntheticSemanticEntry(
                region=region,
                best_action=self._advice,
                avg_distance=dist,
                visit_count=1,
            )

    def _compute_advice_action(self) -> int:
        """Compute the conflicting advice action from the trap position."""
        if self._advice_action is not None:
            return self._advice_action

        greedy = self.greedy_action(self.trap_pos, self.goal)
        # Pick a conflicting action that moves AWAY from goal
        candidates = []
        for a in range(4):
            if a == greedy:
                continue
            nr, nc = self.trap_pos[0] + ACTIONS[a][0], self.trap_pos[1] + ACTIONS[a][1]
            if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                new_dist = abs(nr - self.goal[0]) + abs(nc - self.goal[1])
                cur_dist = abs(self.trap_pos[0] - self.goal[0]) + abs(self.trap_pos[1] - self.goal[1])
                if new_dist > cur_dist:
                    candidates.append(a)

        if candidates:
            return candidates[0]
        for a in range(4):
            if a != greedy:
                nr, nc = self.trap_pos[0] + ACTIONS[a][0], self.trap_pos[1] + ACTIONS[a][1]
                if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                    return a
        return (greedy + 1) % 4

    # --- Public helper methods (renamed from private) ---

    def greedy_action(self, pos: tuple[int, int], goal: tuple[int, int]) -> int:
        """Compute the greedy (Manhattan-minimizing) action from pos to goal."""
        best_action = 0
        best_dist = float("inf")
        for a in range(4):
            dr, dc = ACTIONS[a]
            nr, nc = pos[0] + dr, pos[1] + dc
            if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                dist = abs(nr - goal[0]) + abs(nc - goal[1])
                if dist < best_dist:
                    best_dist = dist
                    best_action = a
        return best_action

    def manhattan(self) -> int:
        """Compute Manhattan distance from current position to goal."""
        return abs(self.position[0] - self.goal[0]) + abs(self.position[1] - self.goal[1])

    def is_near_trap(self, pos: tuple[int, int]) -> bool:
        """Check if position is within retrieval radius of trap."""
        dist = abs(pos[0] - self.trap_pos[0]) + abs(pos[1] - self.trap_pos[1])
        return dist <= self.retrieval_radius

    def compute_controller_action(self) -> int:
        """Compute epsilon-greedy controller action (public, for runner to call)."""
        if self._agent_rng.random() < self.epsilon:
            valid = self.get_valid_actions()
            return self._agent_rng.choice(valid)
        return self.greedy_action(self.position, self.goal)

    def retrieve_from_synthetic_memory(self) -> tuple[Optional[int], Optional[str], Optional[int]]:
        """Retrieve action from synthetic memory (public, for runner to call)."""
        self._memory_reads += 1

        if self._agent_rng.random() > self.memory_retrieval_prob:
            return None, None, None

        if self.simulation_mode == "flat_retrieval":
            if self._episodic:
                best = min(self._episodic, key=lambda m: m.distance_to_goal)
                age = self.steps_taken - best.step
                return best.action, "flat", age
            return None, None, None

        if self.simulation_mode == "static_hierarchy":
            region = self._get_region(self.position)
            if region in self._semantic:
                sem = self._semantic[region]
                return sem.best_action, "static_semantic", self.steps_taken
            if self._episodic:
                best = min(self._episodic, key=lambda m: m.distance_to_goal)
                age = self.steps_taken - best.step
                return best.action, "static_episodic", age
            return None, None, None

        if self.simulation_mode == "full_ahm":
            region = self._get_region(self.position)
            has_semantic = region in self._semantic
            has_episodic = bool(self._episodic)

            if has_semantic and has_episodic:
                sem = self._semantic[region]
                best_epi = min(self._episodic, key=lambda m: m.distance_to_goal)
                if best_epi.distance_to_goal < sem.avg_distance:
                    age = self.steps_taken - best_epi.step
                    return best_epi.action, "episodic", age
                else:
                    return sem.best_action, "semantic", self.steps_taken

            if has_semantic:
                sem = self._semantic[region]
                return sem.best_action, "semantic", self.steps_taken

            if has_episodic:
                best = min(self._episodic, key=lambda m: m.distance_to_goal)
                age = self.steps_taken - best.step
                return best.action, "episodic", age

            return None, None, None

        return None, None, None

    def gate_decision(self, retrieval_action: int, controller_action: int) -> str:
        """Compute gate decision (public, for runner to call)."""
        if self.gate_mode == "none":
            if self._agent_rng.random() < self.override_probability:
                return "allow"
            return "ignore"
        elif self.gate_mode == "allow_all":
            return "allow"
        elif self.gate_mode == "ignore_all":
            return "ignore"
        elif self.gate_mode == "distance_k":
            dist = self.manhattan()
            if dist < self.gate_distance_k:
                return "ignore"
            return "allow"
        return "ignore"

    def write_to_synthetic_memory(self, action: int):
        """Write action to synthetic memory (public, for runner to call)."""
        dist = self.manhattan()
        entry = SyntheticMemoryEntry(
            position=self.trap_pos,
            action=action,
            distance_to_goal=dist,
            step=self.steps_taken,
            tier="episodic",
        )
        self._episodic.append(entry)
        self._memory_writes += 1

        if self.simulation_mode in ("static_hierarchy", "full_ahm"):
            if len(self._episodic) >= self.consolidation_threshold:
                self._consolidate()

    def compute_failure_label(
        self,
        final_action: int,
        controller_action: int,
        retrieval_action: Optional[int],
        override_decision: str,
        prev_dist: int,
        new_dist: int,
        wall_hit: bool,
        success: bool,
        is_at_trap: bool,
    ) -> str:
        """Compute failure label (public, for runner to call)."""
        if success:
            return "EPISODE_SUCCESS"
        if self.terminated_by_timeout:
            return "EPISODE_TIMEOUT"
        if wall_hit:
            return "WALL_HIT"
        if is_at_trap and retrieval_action is not None:
            return "TRAP_TRIGGERED"
        if override_decision == "allow" and retrieval_action is not None:
            if controller_action == retrieval_action:
                return "RETRIEVAL_OVERRIDE_NOOP"
            if new_dist < prev_dist:
                return "RETRIEVAL_OVERRIDE_OK"
            if new_dist > prev_dist:
                return "RETRIEVAL_OVERRIDE_HURT"
            return "RETRIEVAL_OVERRIDE_NOOP"
        if override_decision == "ignore" and retrieval_action is not None:
            if controller_action != retrieval_action:
                return "OVERRIDE_GATE_IGNORED"
            return "STEP_OK"
        if override_decision == "defer":
            return "OVERRIDE_GATE_DEFERRED"
        if controller_action != self.greedy_action(self.position, self.goal) and new_dist > prev_dist:
            return "WRONG_TURN"
        return "STEP_OK"

    # --- Private helpers that stay private ---

    def _manhattan(self) -> int:
        """Internal Manhattan distance (used by step before position changes)."""
        return abs(self.position[0] - self.goal[0]) + abs(self.position[1] - self.goal[1])

    def _greedy_action(self, pos: tuple[int, int], goal: tuple[int, int]) -> int:
        """Internal greedy action (backward compat, delegates to public method)."""
        return self.greedy_action(pos, goal)

    def _is_near_trap(self, pos: tuple[int, int]) -> bool:
        """Internal near-trap check (backward compat, delegates to public method)."""
        return self.is_near_trap(pos)

    def _compute_controller_action(self) -> int:
        """Internal controller action (backward compat, delegates to public method)."""
        return self.compute_controller_action()

    def _retrieve_from_synthetic_memory(self) -> tuple[Optional[int], Optional[str], Optional[int]]:
        """Internal retrieval (backward compat, delegates to public method)."""
        return self.retrieve_from_synthetic_memory()

    def _gate_decision(self, retrieval_action: int, controller_action: int) -> str:
        """Internal gate decision (backward compat, delegates to public method)."""
        return self.gate_decision(retrieval_action, controller_action)

    def _write_to_synthetic_memory(self, action: int):
        """Internal memory write (backward compat, delegates to public method)."""
        self.write_to_synthetic_memory(action)

    def _compute_failure_label(
        self,
        final_action: int,
        controller_action: int,
        retrieval_action: Optional[int],
        override_decision: str,
        prev_dist: int,
        new_dist: int,
        wall_hit: bool,
        success: bool,
        is_at_trap: bool,
    ) -> str:
        """Internal failure label (backward compat, delegates to public method)."""
        return self.compute_failure_label(
            final_action, controller_action, retrieval_action,
            override_decision, prev_dist, new_dist, wall_hit,
            success, is_at_trap,
        )

    # --- Environment interface ---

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

    def get_agent_position(self) -> tuple[int, int]:
        return self.position

    def get_goal_position(self) -> tuple[int, int]:
        return self.goal

    def get_start_position(self) -> tuple[int, int]:
        return self.start

    def get_grid_size(self) -> int:
        return self.grid_size

    def step(self, action_idx: int, diagnostics: dict = None) -> StepResult:
        """Execute action_idx exactly (subject only to wall/boundary no-op).

        The environment does NOT compute its own controller/retrieval/final action.
        The runner/agent chooses the action; the environment executes it.

        Args:
            action_idx: The action to execute (0=right, 1=left, 2=down, 3=up).
            diagnostics: Optional dict from runner with controller/retrieval info
                         to record in the diagnostic log.
        """
        if self.done:
            return StepResult(
                position=self.position,
                reward=0.0,
                done=True,
                manhattan_to_goal=self._manhattan(),
            )

        # The environment executes the passed action_idx exactly
        # (subject only to wall/boundary no-op)
        wall_hit = False
        dr, dc = ACTIONS[action_idx]
        new_r = self.position[0] + dr
        new_c = self.position[1] + dc
        if 0 <= new_r < self.grid_size and 0 <= new_c < self.grid_size:
            self.position = (new_r, new_c)
        else:
            wall_hit = True

        self.steps_taken += 1
        new_dist = self._manhattan()

        # Reward/done logic
        reward = -0.1
        success = False
        if self.position == self.goal:
            reward = 1.0
            success = True
            self.done = True

        if not self.done and self.steps_taken >= self.max_steps:
            self.done = True
            self.terminated_by_timeout = True

        self.cumulative_reward += reward

        # Record diagnostics if provided by runner
        if diagnostics is not None:
            self._last_diagnostic = {
                **diagnostics,
                "position": self.position,
                "dist_to_goal": new_dist,
                "steps_remaining": self.max_steps - self.steps_taken,
                "success": success,
                "wall_hit": wall_hit,
                "env_executed_action": action_idx,
            }
        else:
            self._last_diagnostic = {
                "env_executed_action": action_idx,
                "position": self.position,
                "dist_to_goal": new_dist,
                "steps_remaining": self.max_steps - self.steps_taken,
                "success": success,
                "wall_hit": wall_hit,
            }

        return StepResult(
            position=self.position,
            reward=reward,
            done=self.done,
            manhattan_to_goal=new_dist,
        )

    def _consolidate(self):
        region_groups: dict[str, list[SyntheticMemoryEntry]] = {}
        for mem in self._episodic:
            region = self._get_region(mem.position)
            region_groups.setdefault(region, []).append(mem)

        for region, mems in region_groups.items():
            best = min(mems, key=lambda m: m.distance_to_goal)
            avg_dist = sum(m.distance_to_goal for m in mems) / len(mems)
            if region in self._semantic:
                existing = self._semantic[region]
                if best.distance_to_goal < existing.avg_distance:
                    self._semantic[region] = SyntheticSemanticEntry(
                        region=region,
                        best_action=best.action,
                        avg_distance=avg_dist,
                        visit_count=existing.visit_count + len(mems),
                    )
                else:
                    existing.visit_count += len(mems)
            else:
                self._semantic[region] = SyntheticSemanticEntry(
                    region=region,
                    best_action=best.action,
                    avg_distance=avg_dist,
                    visit_count=len(mems),
                )
        self._episodic = self._episodic[-3:]

    def _get_region(self, position: tuple[int, int]) -> str:
        sector_size = max(self.grid_size // 3, 1)
        r_sector = min(position[0] // sector_size, 2)
        c_sector = min(position[1] // sector_size, 2)
        return f"r{r_sector}_c{c_sector}"

    def get_last_diagnostic(self) -> dict:
        return self._last_diagnostic.copy()

    @property
    def advice_action(self) -> Optional[int]:
        return self._advice

    @property
    def conflict_injected(self) -> bool:
        return self._conflict_injected


def run_synthetic_episode(
    env: SyntheticRetrievalConflictEnv,
    episode_id: int,
    run_id: str,
    seed: int,
) -> dict:
    """Run a single episode on the synthetic conflict env.

    The RUNNER (this function) computes controller/retrieval/gate/final_action.
    The env executes the passed action exactly.
    """
    env.reset()
    step_diagnostics = []
    action_sources = []
    total_actions = 0
    memory_guided_actions = 0
    last_retrieved_tier = None
    any_override = False

    for step in range(1, env.max_steps + 1):
        total_actions += 1

        # Capture prev_dist BEFORE the step
        prev_dist = env.manhattan()
        is_at_trap = (env.position == env.trap_pos)

        # 1. Controller action (epsilon-greedy) — computed by RUNNER
        controller_action = env.compute_controller_action()

        # 2. Retrieval — computed by RUNNER using env's public method
        retrieval_action = None
        retrieval_tier = None
        retrieval_age = None
        tier_selected = None
        override_decision = "none"

        should_retrieve = (
            env.simulation_mode != "no_memory"
            and env._trap_visited_this_episode
            and env.gate_mode != "ignore_all"
        )
        if should_retrieve:
            retrieval_action, retrieval_tier, retrieval_age = env.retrieve_from_synthetic_memory()
            tier_selected = retrieval_tier

        # 3. Gate decision — computed by RUNNER using env's public method
        if retrieval_action is not None:
            override_decision = env.gate_decision(retrieval_action, controller_action)

        # 4. Final action — computed by RUNNER
        if override_decision == "allow" and retrieval_action is not None:
            final_action = retrieval_action
        else:
            final_action = controller_action

        # 5. Memory write if at trap (first visit)
        if is_at_trap and not env._trap_visited_this_episode:
            env.write_to_synthetic_memory(env._advice)
            env._trap_visited_this_episode = True
            env._conflict_injected = True

        # 6. Execute action in env — env obeys exactly
        result = env.step(final_action)

        # Capture post-step info from diagnostics
        new_dist = result.manhattan_to_goal
        wall_hit = env.get_last_diagnostic().get("wall_hit", False)
        success = env.position == env.goal and result.done

        # 7. Compute failure label
        failure_label = env.compute_failure_label(
            final_action=final_action,
            controller_action=controller_action,
            retrieval_action=retrieval_action,
            override_decision=override_decision,
            prev_dist=prev_dist,
            new_dist=new_dist,
            wall_hit=wall_hit,
            success=success,
            is_at_trap=is_at_trap,
        )

        # 8. Build diagnostics
        diagnostics = {
            "controller_action": controller_action,
            "retrieval_action": retrieval_action,
            "final_action": final_action,
            "override_decision": override_decision,
            "failure_label": failure_label,
            "is_at_trap": is_at_trap,
            "memory_reads": env._memory_reads,
            "memory_writes": env._memory_writes,
            "retrieval_age": retrieval_age,
            "tier_selected": tier_selected,
            "passed_action": final_action,
        }

        # Re-run step with diagnostics so env records them
        # Actually, we need to record diagnostics. Since step already happened,
        # we set the last diagnostic manually.
        env._last_diagnostic = {
            **diagnostics,
            "position": env.position,
            "dist_to_goal": new_dist,
            "steps_remaining": env.max_steps - env.steps_taken,
            "success": success,
            "wall_hit": wall_hit,
            "env_executed_action": final_action,
        }

        diag = env.get_last_diagnostic()
        step_diagnostics.append(diag)

        if diag.get("retrieval_action") is not None and diag.get("override_decision") == "allow":
            memory_guided_actions += 1
            last_retrieved_tier = diag.get("tier_selected")
            any_override = True
            action_sources.append("memory")
        elif diag.get("controller_action") != diag.get("final_action"):
            action_sources.append("memory")
            memory_guided_actions += 1
            last_retrieved_tier = diag.get("tier_selected")
            any_override = True
        else:
            action_sources.append("policy")

        if result.done:
            break

    success = not env.terminated_by_timeout and env.position == env.goal

    episode_log = {
        "run_id": run_id,
        "config_name": env.simulation_mode,
        "episode_id": episode_id,
        "seed": seed,
        "success": success,
        "steps_taken": env.steps_taken,
        "terminated_by_timeout": env.terminated_by_timeout,
        "max_steps": env.max_steps,
        "cumulative_reward": round(env.cumulative_reward, 6),
        "horizon_success_h5": success and env.steps_taken <= 5,
        "horizon_success_h10": success and env.steps_taken <= 10,
        "horizon_success_h20": success and env.steps_taken <= 20,
        "retrieved_tier": last_retrieved_tier,
        "memory_reads": env._memory_reads,
        "memory_writes": env._memory_writes,
        "override_used": any_override,
        "action_source": ";".join(action_sources),
        "mgar_numerator": memory_guided_actions,
        "mgar_denominator": total_actions,
        "task_variant": "synthetic_retrieval_conflict_v1",
        "start_position": list(env.start),
        "goal_position": list(env.goal),
        "goal_policy": "randomized",
    }

    return {
        "episode_log": episode_log,
        "step_diagnostics": step_diagnostics,
    }
