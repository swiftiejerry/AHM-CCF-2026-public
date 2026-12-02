"""AHM agent with hierarchical external memory."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

try:
    from .ahm_memory import AHMMemory
    from ..environments.base import BaseEnv
    from ..environments.gridworld import ACTIONS, ACTION_NAMES
    from ..schema import EpisodeLog
except ImportError:
    from ahm_memory import AHMMemory
    from environments.base import BaseEnv
    from environments.gridworld import ACTIONS, ACTION_NAMES
    from schema import EpisodeLog


def _coerce_position(value) -> tuple[int, int]:
    if value is None:
        return (0, 0)
    if isinstance(value, tuple):
        return value
    if isinstance(value, list) and len(value) == 2:
        return (int(value[0]), int(value[1]))
    return tuple(value)  # type: ignore[arg-type]


def _resolve_grid_size(env: BaseEnv, fallback: int | None = None) -> int:
    if fallback is not None and fallback > 0:
        return fallback
    if hasattr(env, "get_grid_size"):
        try:
            grid_size = int(env.get_grid_size())
            if grid_size > 0:
                return grid_size
        except Exception:
            pass
    grid_size = getattr(env, "grid_size", 0)
    return int(grid_size) if grid_size else 1


def _resolve_position(env: BaseEnv) -> tuple[int, int]:
    if hasattr(env, "get_agent_position"):
        try:
            return _coerce_position(env.get_agent_position())
        except Exception:
            pass
    return _coerce_position(getattr(env, "position", (0, 0)))


def _resolve_goal(env: BaseEnv) -> tuple[int, int]:
    if hasattr(env, "get_goal_position"):
        try:
            return _coerce_position(env.get_goal_position())
        except Exception:
            pass
    return _coerce_position(getattr(env, "goal", (0, 0)))


def _resolve_start(env: BaseEnv) -> tuple[int, int]:
    if hasattr(env, "get_start_position"):
        try:
            return _coerce_position(env.get_start_position())
        except Exception:
            pass
    return _coerce_position(getattr(env, "start", (0, 0)))


@dataclass(init=False)
class AgentConfig:
    config_name: str
    use_memory: bool = False
    memory_retrieval_prob: float = 0.6
    override_probability: float = 0.3
    consolidation_threshold: int = 5
    epsilon: float = 0.1
    memory_mode: str = "full"
    disable_semantic_retrieval: bool = False
    disable_episodic_retrieval: bool = False
    store_procedural: bool = True
    # Repair switches (default OFF -> baseline behavior unchanged).
    retrieval_gate_k: Optional[int] = None  # repair A: gate memory when dist_to_goal < k
    clue_in_key: bool = False               # repair B: augment memory key with observed clue

    def __init__(
        self,
        config_name: Optional[str] = None,
        name: Optional[str] = None,
        use_memory: bool = False,
        memory_retrieval_prob: float = 0.6,
        override_probability: float = 0.3,
        consolidation_threshold: int = 5,
        epsilon: float = 0.1,
        memory_mode: str = "full",
        disable_semantic_retrieval: bool = False,
        disable_episodic_retrieval: bool = False,
        store_procedural: bool = True,
        retrieval_gate_k: Optional[int] = None,
        clue_in_key: bool = False,
    ):
        self.config_name = config_name or name or "unknown"
        self.use_memory = use_memory
        self.memory_retrieval_prob = memory_retrieval_prob
        self.override_probability = override_probability
        self.consolidation_threshold = consolidation_threshold
        self.epsilon = epsilon
        self.memory_mode = memory_mode
        self.disable_semantic_retrieval = disable_semantic_retrieval
        self.disable_episodic_retrieval = disable_episodic_retrieval
        self.store_procedural = store_procedural
        self.retrieval_gate_k = retrieval_gate_k
        self.clue_in_key = clue_in_key

    @property
    def name(self) -> str:
        return self.config_name


NO_MEMORY_CONFIG = AgentConfig(
    name="no_memory",
    use_memory=False,
    memory_mode="none",
)

FLAT_RETRIEVAL_CONFIG = AgentConfig(
    name="flat_retrieval",
    use_memory=True,
    memory_retrieval_prob=0.6,
    override_probability=0.3,
    consolidation_threshold=999999,
    epsilon=0.1,
    memory_mode="flat",
)

STATIC_HIERARCHY_CONFIG = AgentConfig(
    name="static_hierarchy",
    use_memory=True,
    memory_retrieval_prob=0.6,
    override_probability=0.3,
    consolidation_threshold=5,
    epsilon=0.1,
    memory_mode="static",
)

FULL_AHM_CONFIG = AgentConfig(
    name="full_ahm",
    use_memory=True,
    memory_retrieval_prob=0.6,
    override_probability=0.3,
    consolidation_threshold=5,
    epsilon=0.1,
    memory_mode="full",
)

FULL_AHM_NO_SEMANTIC_CONFIG = AgentConfig(
    name="full_ahm_no_semantic",
    use_memory=True,
    memory_retrieval_prob=0.6,
    override_probability=0.3,
    consolidation_threshold=5,
    epsilon=0.1,
    memory_mode="full",
    disable_semantic_retrieval=True,
)

FULL_AHM_NO_EPISODIC_CONFIG = AgentConfig(
    name="full_ahm_no_episodic",
    use_memory=True,
    memory_retrieval_prob=0.6,
    override_probability=0.3,
    consolidation_threshold=5,
    epsilon=0.1,
    memory_mode="full",
    disable_episodic_retrieval=True,
)

FULL_AHM_NO_OVERRIDE_CONFIG = AgentConfig(
    name="full_ahm_no_override",
    use_memory=True,
    memory_retrieval_prob=0.0,
    override_probability=0.0,
    consolidation_threshold=5,
    epsilon=0.1,
    memory_mode="full",
)

FULL_AHM_NO_PROCEDURAL_CONFIG = AgentConfig(
    name="full_ahm_no_procedural",
    use_memory=True,
    memory_retrieval_prob=0.6,
    override_probability=0.3,
    consolidation_threshold=5,
    epsilon=0.1,
    memory_mode="full",
    store_procedural=False,
)

FULL_AHM_NO_CONSOLIDATION_CONFIG = AgentConfig(
    name="full_ahm_no_consolidation",
    use_memory=True,
    memory_retrieval_prob=0.6,
    override_probability=0.3,
    consolidation_threshold=999999,
    epsilon=0.1,
    memory_mode="full",
)

ALL_CONFIGS = {
    "no_memory": NO_MEMORY_CONFIG,
    "flat_retrieval": FLAT_RETRIEVAL_CONFIG,
    "static_hierarchy": STATIC_HIERARCHY_CONFIG,
    "full_ahm": FULL_AHM_CONFIG,
    "full_ahm_no_semantic": FULL_AHM_NO_SEMANTIC_CONFIG,
    "full_ahm_no_episodic": FULL_AHM_NO_EPISODIC_CONFIG,
    "full_ahm_no_override": FULL_AHM_NO_OVERRIDE_CONFIG,
    "full_ahm_no_procedural": FULL_AHM_NO_PROCEDURAL_CONFIG,
    "full_ahm_no_consolidation": FULL_AHM_NO_CONSOLIDATION_CONFIG,
}


class Agent:
    def __init__(
        self,
        config: AgentConfig,
        grid_size: int | None = None,
        seed: int = 42,
        env_type: str = "grid",
    ):
        self.config = config
        self.grid_size = grid_size or 0
        self.env_type = env_type
        self.rng = random.Random(seed)

        self.memory: Optional[AHMMemory] = None
        if config.use_memory:
            self.memory = AHMMemory(
                consolidation_threshold=config.consolidation_threshold,
                override_probability=config.override_probability,
                memory_mode=config.memory_mode,
                disable_semantic_retrieval=config.disable_semantic_retrieval,
                disable_episodic_retrieval=config.disable_episodic_retrieval,
                clue_in_key=config.clue_in_key,
            )

    def choose_action(
        self,
        env: BaseEnv,
        step: int,
        diagnostics: bool = False,
    ) -> tuple[int, str, Optional[str], bool, Optional[dict]]:
        diag = None
        if diagnostics:
            diag = {
                "step": step,
                "state": _resolve_position(env),
                "goal": _resolve_goal(env),
            }
            # Pre-compute per-step diagnostic fields
            # that do NOT consume RNG. These are recorded only when
            # diagnostics=True and do NOT affect the action selection
            # sequence.
            _pos = _resolve_position(env)
            _goal = _resolve_goal(env)
            diag["dist_to_goal"] = abs(_pos[0] - _goal[0]) + abs(_pos[1] - _goal[1])
            diag["steps_remaining"] = max(
                0, int(getattr(env, "max_steps", 0)) - step + 1
            )
            diag["memory_reads_so_far"] = (
                int(self.memory.read_count) if self.memory is not None else 0
            )
            diag["memory_writes_so_far"] = (
                int(self.memory.write_count) if self.memory is not None else 0
            )

        resolved_grid_size = _resolve_grid_size(env, self.grid_size)
        self.grid_size = resolved_grid_size

        # Repair A (retrieval gate): when enabled and within k Manhattan steps of
        # the goal, skip memory retrieval and fall through to greedy policy. OFF
        # (retrieval_gate_k is None) short-circuits here with zero side effects,
        # so the baseline code path and RNG draw sequence are unchanged.
        gate_active = False
        if self.config.retrieval_gate_k is not None:
            cur = _resolve_position(env)
            goal = _resolve_goal(env)
            dist_to_goal = abs(cur[0] - goal[0]) + abs(cur[1] - goal[1])
            gate_active = dist_to_goal < self.config.retrieval_gate_k

        if self.config.use_memory and self.memory is not None and not gate_active:
            current_position = _resolve_position(env)
            retrieval = self.memory.retrieve(
                current_position, resolved_grid_size, self.rng
            )
            if retrieval is not None and self.rng.random() < self.config.memory_retrieval_prob:
                action, tier, override_used = retrieval
                if diagnostics and diag is not None:
                    diag["tier_selected"] = tier
                    diag["override_applied"] = override_used
                    diag["memory_guided_action"] = True
                    diag["semantic_available"] = self.memory.has_semantic()
                    diag["episodic_available"] = self.memory.has_episodic()
                    diag["procedural_available"] = self.memory.has_procedural()
                    # Per-step OverrideGate fields. controller_action
                    # is NOT consultable in the memory branch without
                    # consuming additional RNG, so we record null +
                    # missing_reason (honest reporting). retrieval_age is NOT
                    # exposed by AHMMemory.retrieve(); we record null +
                    # missing_reason (honest reporting). final_action = action.
                    # override_decision = "allow" because the memory-suggested
                    # action was accepted as the agent's action this step.
                    diag["final_action"] = action
                    diag["action_source"] = "memory"
                    diag["retrieval_target"] = action
                    diag["controller_action"] = None
                    diag["controller_action_missing_reason"] = (
                        "memory_path_taken_controller_branch_not_consulted_"
                        "to_preserve_RNG_sequence"
                    )
                    diag["retrieval_age"] = None
                    diag["retrieval_age_missing_reason"] = (
                        "AHMMemory_retrieve_does_not_expose_age_RNG_preserving_no_fabrication"
                    )
                    diag["override_decision"] = "allow"
                    diag["override_decision_source"] = (
                        "agent_accepted_memory_action_this_step"
                    )
                return action, "memory", tier, override_used, diag

        valid = env.get_valid_actions()
        if self.rng.random() < self.config.epsilon:
            action = self.rng.choice(valid)
            if diagnostics and diag is not None:
                diag["tier_selected"] = None
                diag["override_applied"] = False
                diag["memory_guided_action"] = False
                diag["semantic_available"] = self.memory.has_semantic() if self.memory else False
                diag["episodic_available"] = self.memory.has_episodic() if self.memory else False
                diag["procedural_available"] = self.memory.has_procedural() if self.memory else False
                # Per-step OverrideGate fields for epsilon-greedy
                # fallback. controller_action = action because the agent's
                # chosen action IS the controller's chosen action. retrieval
                # was NOT consulted -> retrieval_target / retrieval_age = null
                # + missing_reason. override_decision = "ignore" because the
                # agent did NOT take the retrieval path this step.
                diag["final_action"] = action
                diag["action_source"] = "epsilon_greedy"
                diag["retrieval_target"] = None
                diag["retrieval_target_missing_reason"] = (
                    "no_retrieval_in_this_step_epsilon_greedy_branch"
                )
                diag["controller_action"] = action
                diag["controller_source"] = "epsilon_greedy"
                diag["retrieval_age"] = None
                diag["retrieval_age_missing_reason"] = (
                    "no_retrieval_in_this_step"
                )
                diag["override_decision"] = "ignore"
                diag["override_decision_source"] = (
                    "agent_did_not_take_memory_path_this_step"
                )
            return action, "epsilon_greedy", None, False, diag

        current_position = _resolve_position(env)
        goal_position = _resolve_goal(env)
        best_action = valid[0]
        best_dist = float("inf")
        for a in valid:
            dr, dc = ACTIONS[a]
            nr = current_position[0] + dr
            nc = current_position[1] + dc
            if 0 <= nr < resolved_grid_size and 0 <= nc < resolved_grid_size:
                dist = abs(nr - goal_position[0]) + abs(nc - goal_position[1])
                if dist < best_dist:
                    best_dist = dist
                    best_action = a

        if diagnostics and diag is not None:
            diag["tier_selected"] = None
            diag["override_applied"] = False
            diag["memory_guided_action"] = False
            diag["semantic_available"] = self.memory.has_semantic() if self.memory else False
            diag["episodic_available"] = self.memory.has_episodic() if self.memory else False
            diag["procedural_available"] = self.memory.has_procedural() if self.memory else False
            # Per-step OverrideGate fields for the greedy-policy
            # path. controller_action = action because the agent's chosen
            # action IS the controller's greedy action. retrieval was NOT
            # consulted -> retrieval_target / retrieval_age = null +
            # missing_reason. override_decision = "ignore".
            diag["final_action"] = best_action
            diag["action_source"] = "policy"
            diag["retrieval_target"] = None
            diag["retrieval_target_missing_reason"] = (
                "no_retrieval_in_this_step_greedy_policy_branch"
            )
            diag["controller_action"] = best_action
            diag["controller_source"] = "greedy"
            diag["retrieval_age"] = None
            diag["retrieval_age_missing_reason"] = (
                "no_retrieval_in_this_step"
            )
            diag["override_decision"] = "ignore"
            diag["override_decision_source"] = (
                "agent_did_not_take_memory_path_this_step"
            )
        return best_action, "policy", None, False, diag

    def record_step(
        self,
        position: tuple[int, int],
        distance: int,
        action: int,
        reward: float,
        step: int,
    ):
        if self.memory is not None:
            self.memory.store_episodic(
                position,
                distance,
                action,
                reward,
                step,
                grid_size=self.grid_size or 8,
            )

    def record_episode(
        self,
        start_region: str,
        goal_region: str,
        actions: list[int],
        success: bool,
    ):
        if self.memory is not None and self.config.store_procedural:
            self.memory.store_procedural(start_region, goal_region, actions, success)

    def reset_episode_counters(self):
        if self.memory is not None:
            self.memory.reset_counters()

    def get_memory_reads(self) -> int:
        if self.memory is not None:
            return self.memory.read_count
        return 0

    def get_memory_writes(self) -> int:
        if self.memory is not None:
            return self.memory.write_count
        return 0

    def get_last_retrieved_tier(self) -> Optional[str]:
        if self.memory is not None:
            return self.memory.last_retrieved_tier
        return None

    def get_last_override_used(self) -> bool:
        if self.memory is not None:
            return self.memory.last_override_used
        return False


def run_episode(
    agent: Agent,
    env: BaseEnv,
    episode_id: int,
    run_id: str,
    seed: int,
    task_variant: str = "default",
    start_position: tuple[int, int] | None = None,
    goal_position: tuple[int, int] | None = None,
    goal_policy: str = "corner",
    diagnostics: bool = False,
) -> EpisodeLog | tuple[EpisodeLog, list[dict]]:
    agent.reset_episode_counters()
    env.reset()

    action_sources: list[str] = []
    action_list: list[int] = []
    total_actions = 0
    memory_guided_actions = 0
    last_retrieved_tier: Optional[str] = None
    any_override = False
    diag_trace: list[dict] = []

    for step in range(1, env.max_steps + 1):
        total_actions += 1

        action, source, tier, override, diag = agent.choose_action(
            env, step, diagnostics=diagnostics
        )
        action_sources.append(source)
        action_list.append(action)

        if source == "memory":
            memory_guided_actions += 1
            last_retrieved_tier = tier
            if override:
                any_override = True

        if diagnostics and diag is not None:
            diag["episode_id"] = episode_id
            diag["config"] = agent.config.name
            diag["grid_size"] = agent.grid_size or env.get_grid_size()
            diag["task_variant"] = task_variant
            diag["action_taken"] = action
            diag["action_source"] = source
            diag_trace.append(diag)

        result = env.step(action)

        agent.record_step(
            _resolve_position(env),
            result.manhattan_to_goal,
            action,
            result.reward,
            step,
        )

        if result.done:
            break

    success = not env.terminated_by_timeout and _resolve_position(env) == _resolve_goal(env)
    steps_taken = env.steps_taken

    if agent.config.use_memory and agent.memory is not None:
        start_region = agent.memory._get_region(_resolve_start(env), env.get_grid_size())
        goal_region = agent.memory._get_region(_resolve_goal(env), env.get_grid_size())
        agent.record_episode(start_region, goal_region, action_list, success)

    recorded_start = start_position if start_position is not None else _resolve_start(env)
    recorded_goal = goal_position if goal_position is not None else _resolve_goal(env)

    log = EpisodeLog(
        run_id=run_id,
        config_name=agent.config.name,
        episode_id=episode_id,
        seed=seed,
        success=success,
        steps_taken=steps_taken,
        terminated_by_timeout=env.terminated_by_timeout,
        max_steps=env.max_steps,
        cumulative_reward=round(env.cumulative_reward, 6),
        horizon_success_h5=success and steps_taken <= 5,
        horizon_success_h10=success and steps_taken <= 10,
        horizon_success_h20=success and steps_taken <= 20,
        retrieved_tier=last_retrieved_tier,
        memory_reads=agent.get_memory_reads(),
        memory_writes=agent.get_memory_writes(),
        override_used=any_override,
        action_source=";".join(action_sources),
        mgar_numerator=memory_guided_actions,
        mgar_denominator=total_actions,
        task_variant=task_variant,
        start_position=recorded_start,
        goal_position=recorded_goal,
        goal_policy=goal_policy,
    )
    if diagnostics:
        return log, diag_trace
    return log
