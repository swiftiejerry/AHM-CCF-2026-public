"""Data schemas for episode logs and aggregate metrics."""
from dataclasses import asdict, dataclass
from typing import Optional


EPISODE_SCHEMA_FIELDS = [
    "run_id",
    "config_name",
    "episode_id",
    "seed",
    "success",
    "steps_taken",
    "terminated_by_timeout",
    "max_steps",
    "cumulative_reward",
    "horizon_success_h5",
    "horizon_success_h10",
    "horizon_success_h20",
    "retrieved_tier",
    "memory_reads",
    "memory_writes",
    "override_used",
    "action_source",
    "mgar_numerator",
    "mgar_denominator",
    # Stage 1 shuffled-goal traceability fields
    "task_variant",
    "start_position",
    "goal_position",
    "goal_policy",
]

AGGREGATE_SCHEMA_FIELDS = [
    "run_id",
    "config_name",
    "num_episodes",
    "h5_success_rate",
    "h10_success_rate",
    "h20_success_rate",
    "mgar",
    "mean_steps_taken",
    "timeout_rate",
    "total_retrieval_count",
    "monotonicity_passed",
    "raw_episode_log_path",
    "aggregate_output_path",
    "status",
]


@dataclass
class EpisodeLog:
    run_id: str
    config_name: str
    episode_id: int
    seed: int
    success: bool
    steps_taken: Optional[int]
    terminated_by_timeout: bool
    max_steps: int
    cumulative_reward: float
    horizon_success_h5: bool
    horizon_success_h10: bool
    horizon_success_h20: bool
    retrieved_tier: Optional[str]
    memory_reads: int
    memory_writes: int
    override_used: bool
    action_source: str
    mgar_numerator: int
    mgar_denominator: int
    # Stage 1 shuffled-goal traceability fields
    task_variant: str = "default"
    start_position: tuple[int, int] = (0, 0)
    goal_position: tuple[int, int] = (7, 7)
    goal_policy: str = "corner"

    def to_dict(self) -> dict:
        d = asdict(self)
        # Convert tuples to lists for JSON serialization
        d["start_position"] = list(d["start_position"])
        d["goal_position"] = list(d["goal_position"])
        return d

    @staticmethod
    def field_count() -> int:
        return len(EPISODE_SCHEMA_FIELDS)

    @staticmethod
    def field_names() -> list[str]:
        return list(EPISODE_SCHEMA_FIELDS)


@dataclass
class AggregateMetrics:
    run_id: str
    config_name: str
    num_episodes: int
    h5_success_rate: float
    h10_success_rate: float
    h20_success_rate: float
    mgar: float
    mean_steps_taken: float
    timeout_rate: float
    total_retrieval_count: int
    monotonicity_passed: bool
    raw_episode_log_path: str
    aggregate_output_path: str
    status: str

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def field_count() -> int:
        return len(AGGREGATE_SCHEMA_FIELDS)

    @staticmethod
    def field_names() -> list[str]:
        return list(AGGREGATE_SCHEMA_FIELDS)
