"""AHM diagnostic framework — core package."""

from .environments.base import BaseEnv, StepResult
from .environments.gridworld import GridEnv
from .environments.minihack import MiniHackDependencyError, MiniHackEnv
from .environments.env_minihack_proxy import MiniHackProxyEnv
from .environments.factory import create_env
from .agents.ahm_memory import AHMMemory
from .schema import EpisodeLog, AggregateMetrics
from .agents.ahm_agent import Agent, AgentConfig
from .environments.validators import (
    validate_monotonicity,
    validate_raw_aggregate_consistency,
    validate_mgar_traceability,
    validate_schema_completeness,
    validate_failure_handling,
    compute_aggregate,
    compute_aggregate_with_validation,
    run_episode_safe,
    construct_timeout_episode,
    construct_monotonicity_failure_episodes,
    construct_mismatched_aggregate,
    build_error_aggregate,
    write_error_artifacts,
    validate_or_mark_aggregate,
)
