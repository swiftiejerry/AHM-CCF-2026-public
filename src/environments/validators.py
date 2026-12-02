"""Validation and aggregation utilities for episode logs."""
import traceback
from dataclasses import replace
from typing import Optional
try:
    from ..schema import EpisodeLog, AggregateMetrics, EPISODE_SCHEMA_FIELDS, AGGREGATE_SCHEMA_FIELDS
except ImportError:
    from schema import EpisodeLog, AggregateMetrics, EPISODE_SCHEMA_FIELDS, AGGREGATE_SCHEMA_FIELDS


def validate_schema_completeness(episodes: list[EpisodeLog]) -> list[str]:
    errors = []
    for i, ep in enumerate(episodes):
        ep_dict = ep.to_dict()
        for field_name in EPISODE_SCHEMA_FIELDS:
            if field_name not in ep_dict:
                errors.append(f"Ep{i}: missing field '{field_name}'")
        if ep.config_name == "no_memory":
            if ep.memory_reads != 0:
                errors.append(f"Ep{i}: no_memory but memory_reads={ep.memory_reads}")
            if ep.memory_writes != 0:
                errors.append(f"Ep{i}: no_memory but memory_writes={ep.memory_writes}")
            if ep.retrieved_tier is not None:
                errors.append(f"Ep{i}: no_memory but retrieved_tier={ep.retrieved_tier}")
            if ep.override_used:
                errors.append(f"Ep{i}: no_memory but override_used=True")
        if ep.config_name == "flat_retrieval":
            if ep.retrieved_tier is not None and ep.retrieved_tier != "flat":
                errors.append(f"Ep{i}: flat_retrieval but retrieved_tier={ep.retrieved_tier} (expected 'flat' or None)")
        if ep.config_name == "static_hierarchy":
            if ep.retrieved_tier is not None and not ep.retrieved_tier.startswith("static_"):
                errors.append(f"Ep{i}: static_hierarchy but retrieved_tier={ep.retrieved_tier} (expected 'static_*' or None)")
        if ep.config_name == "full_ahm":
            if ep.retrieved_tier is not None and ep.retrieved_tier not in ("semantic", "episodic"):
                errors.append(f"Ep{i}: full_ahm but retrieved_tier={ep.retrieved_tier} (expected 'semantic'/'episodic' or None)")
    return errors


def validate_aggregate_schema_completeness(agg: AggregateMetrics) -> list[str]:
    errors = []
    agg_dict = agg.to_dict()
    for field_name in AGGREGATE_SCHEMA_FIELDS:
        if field_name not in agg_dict:
            errors.append(f"Aggregate missing field '{field_name}'")
    return errors


def validate_monotonicity(agg: AggregateMetrics) -> list[str]:
    errors = []
    if not (agg.h5_success_rate <= agg.h10_success_rate <= agg.h20_success_rate):
        errors.append(
            f"Monotonicity violated: H5={agg.h5_success_rate:.6f} "
            f"H10={agg.h10_success_rate:.6f} H20={agg.h20_success_rate:.6f}"
        )
    if not agg.monotonicity_passed:
        if agg.h5_success_rate <= agg.h10_success_rate <= agg.h20_success_rate:
            errors.append(
                "monotonicity_passed=False but H5<=H10<=H20 holds — flag mismatch"
            )
    else:
        if not (agg.h5_success_rate <= agg.h10_success_rate <= agg.h20_success_rate):
            errors.append(
                "monotonicity_passed=True but H5<=H10<=H20 violated — flag mismatch"
            )
    return errors


def validate_raw_aggregate_consistency(
    episodes: list[EpisodeLog], agg: AggregateMetrics
) -> list[str]:
    errors = []
    n = len(episodes)
    if n == 0:
        errors.append("No episodes to validate")
        return errors

    h5 = sum(1 for e in episodes if e.horizon_success_h5) / n
    h10 = sum(1 for e in episodes if e.horizon_success_h10) / n
    h20 = sum(1 for e in episodes if e.horizon_success_h20) / n

    if abs(h5 - agg.h5_success_rate) > 1e-5:
        errors.append(f"H5 mismatch: raw={h5:.6f} agg={agg.h5_success_rate:.6f}")
    if abs(h10 - agg.h10_success_rate) > 1e-5:
        errors.append(f"H10 mismatch: raw={h10:.6f} agg={agg.h10_success_rate:.6f}")
    if abs(h20 - agg.h20_success_rate) > 1e-5:
        errors.append(f"H20 mismatch: raw={h20:.6f} agg={agg.h20_success_rate:.6f}")

    total_num = sum(e.mgar_numerator for e in episodes)
    total_den = sum(e.mgar_denominator for e in episodes)
    mgar = total_num / total_den if total_den > 0 else 0.0
    if abs(mgar - agg.mgar) > 1e-5:
        errors.append(f"MGAR mismatch: raw={mgar:.6f} agg={agg.mgar:.6f}")

    mean_steps = sum(e.steps_taken for e in episodes) / n
    if abs(mean_steps - agg.mean_steps_taken) > 1e-5:
        errors.append(
            f"mean_steps_taken mismatch: raw={mean_steps:.6f} agg={agg.mean_steps_taken:.6f}"
        )

    timeout_rate = sum(1 for e in episodes if e.terminated_by_timeout) / n
    if abs(timeout_rate - agg.timeout_rate) > 1e-5:
        errors.append(
            f"timeout_rate mismatch: raw={timeout_rate:.6f} agg={agg.timeout_rate:.6f}"
        )

    total_retrieval = sum(e.memory_reads for e in episodes)
    if total_retrieval != agg.total_retrieval_count:
        errors.append(
            f"total_retrieval_count mismatch: raw={total_retrieval} agg={agg.total_retrieval_count}"
        )

    for i, ep in enumerate(episodes):
        if ep.success and ep.steps_taken is not None:
            if ep.horizon_success_h5 != (ep.steps_taken <= 5):
                errors.append(
                    f"Ep{i} H5 logic wrong: steps={ep.steps_taken} h5={ep.horizon_success_h5}"
                )
            if ep.horizon_success_h10 != (ep.steps_taken <= 10):
                errors.append(
                    f"Ep{i} H10 logic wrong: steps={ep.steps_taken} h10={ep.horizon_success_h10}"
                )
            if ep.horizon_success_h20 != (ep.steps_taken <= 20):
                errors.append(
                    f"Ep{i} H20 logic wrong: steps={ep.steps_taken} h20={ep.horizon_success_h20}"
                )
        else:
            if ep.horizon_success_h5 or ep.horizon_success_h10 or ep.horizon_success_h20:
                errors.append(f"Ep{i} failed/timeout but horizon_success=True")

    return errors


def validate_mgar_traceability(
    episodes: list[EpisodeLog], config_name: str
) -> list[str]:
    errors = []
    for i, ep in enumerate(episodes):
        if ep.mgar_denominator <= 0:
            errors.append(f"Ep{i} mgar_denominator=0")
            continue

        if config_name == "no_memory":
            if ep.mgar_numerator != 0:
                errors.append(
                    f"Ep{i} no_memory but mgar_numerator={ep.mgar_numerator}"
                )

        if ep.mgar_numerator > ep.mgar_denominator:
            errors.append(
                f"Ep{i} mgar_numerator({ep.mgar_numerator}) > denominator({ep.mgar_denominator})"
            )

        sources = ep.action_source.split(";")
        memory_count = sum(1 for s in sources if s == "memory")
        if memory_count != ep.mgar_numerator:
            errors.append(
                f"Ep{i} action_source memory count({memory_count}) "
                f"!= mgar_numerator({ep.mgar_numerator})"
            )

    return errors


def validate_failure_handling(
    episodes: list[EpisodeLog], agg: AggregateMetrics
) -> list[str]:
    errors = []

    for i, ep in enumerate(episodes):
        if ep.terminated_by_timeout and ep.success:
            errors.append(f"Ep{i}: terminated_by_timeout=True but success=True")

        if ep.terminated_by_timeout and ep.steps_taken != ep.max_steps:
            errors.append(
                f"Ep{i}: timeout but steps_taken({ep.steps_taken}) != max_steps({ep.max_steps})"
            )

        if not ep.success and not ep.terminated_by_timeout:
            if ep.steps_taken < ep.max_steps:
                errors.append(
                    f"Ep{i}: failed without timeout but steps_taken({ep.steps_taken}) < max_steps({ep.max_steps})"
                )

    if agg.status not in ("valid", "invalid", "error", "empty_log", "aggregate_mismatch"):
        errors.append(f"Aggregate status '{agg.status}' is not a recognized status")

    if agg.status == "valid" and not agg.monotonicity_passed:
        errors.append("Aggregate status='valid' but monotonicity_passed=False")

    return errors


def compute_aggregate(
    episodes: list[EpisodeLog],
    raw_path: str,
    agg_path: str,
) -> AggregateMetrics:
    n = len(episodes)
    if n == 0:
        return AggregateMetrics(
            run_id="empty",
            config_name="unknown",
            num_episodes=0,
            h5_success_rate=0.0,
            h10_success_rate=0.0,
            h20_success_rate=0.0,
            mgar=0.0,
            mean_steps_taken=0.0,
            timeout_rate=0.0,
            total_retrieval_count=0,
            monotonicity_passed=True,
            raw_episode_log_path=raw_path,
            aggregate_output_path=agg_path,
            status="empty_log",
        )

    h5_rate = sum(1 for e in episodes if e.horizon_success_h5) / n
    h10_rate = sum(1 for e in episodes if e.horizon_success_h10) / n
    h20_rate = sum(1 for e in episodes if e.horizon_success_h20) / n

    total_num = sum(e.mgar_numerator for e in episodes)
    total_den = sum(e.mgar_denominator for e in episodes)
    mgar = total_num / total_den if total_den > 0 else 0.0

    mean_steps = sum(e.steps_taken for e in episodes) / n
    timeout_rate = sum(1 for e in episodes if e.terminated_by_timeout) / n
    total_retrieval = sum(e.memory_reads for e in episodes)

    mono = h5_rate <= h10_rate <= h20_rate

    if not mono:
        status = "invalid"
    else:
        status = "valid"

    config_name = episodes[0].config_name
    run_id = episodes[0].run_id

    return AggregateMetrics(
        run_id=run_id,
        config_name=config_name,
        num_episodes=n,
        h5_success_rate=round(h5_rate, 6),
        h10_success_rate=round(h10_rate, 6),
        h20_success_rate=round(h20_rate, 6),
        mgar=round(mgar, 6),
        mean_steps_taken=round(mean_steps, 6),
        timeout_rate=round(timeout_rate, 6),
        total_retrieval_count=total_retrieval,
        monotonicity_passed=mono,
        raw_episode_log_path=raw_path,
        aggregate_output_path=agg_path,
        status=status,
    )


def compute_aggregate_with_validation(
    episodes: list[EpisodeLog],
    raw_path: str,
    agg_path: str,
) -> AggregateMetrics:
    agg = compute_aggregate(episodes, raw_path, agg_path)

    if agg.status == "empty_log":
        return agg

    consistency_errors = validate_raw_aggregate_consistency(episodes, agg)
    if consistency_errors:
        agg = replace(agg, status="aggregate_mismatch")

    return agg


def run_episode_safe(
    agent,
    env,
    episode_id: int,
    run_id: str,
    seed: int,
    task_variant: str = "default",
    start_position: tuple[int, int] | None = None,
    goal_position: tuple[int, int] | None = None,
    goal_policy: str = "corner",
) -> tuple[Optional[EpisodeLog], Optional[str]]:
    try:
        ep = run_episode_unsafe(
            agent, env, episode_id, run_id, seed,
            task_variant=task_variant,
            start_position=start_position,
            goal_position=goal_position,
            goal_policy=goal_policy,
        )
        return ep, None
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {str(exc)}"
        tb = traceback.format_exc()
        error_msg_full = f"{error_msg}\n{tb}"
        return None, error_msg_full


def run_episode_unsafe(
    agent,
    env,
    episode_id: int,
    run_id: str,
    seed: int,
    task_variant: str = "default",
    start_position: tuple[int, int] | None = None,
    goal_position: tuple[int, int] | None = None,
    goal_policy: str = "corner",
) -> EpisodeLog:
    try:
        from ..agents.ahm_agent import run_episode
    except ImportError:
        from agents.ahm_agent import run_episode
    return run_episode(
        agent, env, episode_id, run_id, seed,
        task_variant=task_variant,
        start_position=start_position,
        goal_position=goal_position,
        goal_policy=goal_policy,
    )


def construct_timeout_episode(
    episode_id: int,
    run_id: str,
    config_name: str,
    seed: int,
    max_steps: int,
    task_variant: str = "default",
    start_position: tuple[int, int] = (0, 0),
    goal_position: tuple[int, int] = (7, 7),
    goal_policy: str = "corner",
) -> EpisodeLog:
    return EpisodeLog(
        run_id=run_id,
        config_name=config_name,
        episode_id=episode_id,
        seed=seed,
        success=False,
        steps_taken=max_steps,
        terminated_by_timeout=True,
        max_steps=max_steps,
        cumulative_reward=round(-0.1 * max_steps, 6),
        horizon_success_h5=False,
        horizon_success_h10=False,
        horizon_success_h20=False,
        retrieved_tier=None,
        memory_reads=0,
        memory_writes=0,
        override_used=False,
        action_source="",
        mgar_numerator=0,
        mgar_denominator=max_steps,
        task_variant=task_variant,
        start_position=start_position,
        goal_position=goal_position,
        goal_policy=goal_policy,
    )


def construct_monotonicity_failure_episodes(
    run_id: str,
    config_name: str,
    seed: int,
    max_steps: int,
) -> list[EpisodeLog]:
    return [
        EpisodeLog(
            run_id=run_id,
            config_name=config_name,
            episode_id=0,
            seed=seed,
            success=True,
            steps_taken=3,
            terminated_by_timeout=False,
            max_steps=max_steps,
            cumulative_reward=0.7,
            horizon_success_h5=True,
            horizon_success_h10=False,
            horizon_success_h20=False,
            retrieved_tier=None,
            memory_reads=0,
            memory_writes=0,
            override_used=False,
            action_source="policy;policy;policy",
            mgar_numerator=0,
            mgar_denominator=3,
            task_variant="default",
            start_position=(0, 0),
            goal_position=(7, 7),
            goal_policy="corner",
        ),
        EpisodeLog(
            run_id=run_id,
            config_name=config_name,
            episode_id=1,
            seed=seed,
            success=True,
            steps_taken=8,
            terminated_by_timeout=False,
            max_steps=max_steps,
            cumulative_reward=0.2,
            horizon_success_h5=False,
            horizon_success_h10=True,
            horizon_success_h20=False,
            retrieved_tier=None,
            memory_reads=0,
            memory_writes=0,
            override_used=False,
            action_source="policy;policy;policy;policy;policy;policy;policy;policy",
            mgar_numerator=0,
            mgar_denominator=8,
            task_variant="default",
            start_position=(0, 0),
            goal_position=(7, 7),
            goal_policy="corner",
        ),
        EpisodeLog(
            run_id=run_id,
            config_name=config_name,
            episode_id=2,
            seed=seed,
            success=True,
            steps_taken=15,
            terminated_by_timeout=False,
            max_steps=max_steps,
            cumulative_reward=-0.5,
            horizon_success_h5=False,
            horizon_success_h10=False,
            horizon_success_h20=True,
            retrieved_tier=None,
            memory_reads=0,
            memory_writes=0,
            override_used=False,
            action_source="policy" * 15,
            mgar_numerator=0,
            mgar_denominator=15,
            task_variant="default",
            start_position=(0, 0),
            goal_position=(7, 7),
            goal_policy="corner",
        ),
    ]


def construct_mismatched_aggregate(
    episodes: list[EpisodeLog],
    raw_path: str,
    agg_path: str,
) -> AggregateMetrics:
    agg = compute_aggregate(episodes, raw_path, agg_path)
    return replace(
        agg,
        h5_success_rate=0.999,
        status="valid",
    )


def build_error_aggregate(
    run_id: str,
    config_name: str,
    error_message: str,
    raw_path: str,
    agg_path: str,
) -> AggregateMetrics:
    return AggregateMetrics(
        run_id=run_id,
        config_name=config_name,
        num_episodes=0,
        h5_success_rate=0.0,
        h10_success_rate=0.0,
        h20_success_rate=0.0,
        mgar=0.0,
        mean_steps_taken=0.0,
        timeout_rate=0.0,
        total_retrieval_count=0,
        monotonicity_passed=True,
        raw_episode_log_path=raw_path,
        aggregate_output_path=agg_path,
        status="error",
    )


def write_error_artifacts(
    error_agg: AggregateMetrics,
    error_message: str,
    raw_path: str,
    agg_path: str,
) -> None:
    import json
    agg_dict = error_agg.to_dict()
    agg_dict["error_message"] = error_message
    agg_dict["error_type"] = error_message.split(":")[0] if error_message else "unknown"
    with open(agg_path, "w", encoding="utf-8") as f:
        json.dump(agg_dict, f, indent=2, ensure_ascii=False)
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump([], f, ensure_ascii=False)


def validate_or_mark_aggregate(
    episodes: list[EpisodeLog],
    agg: AggregateMetrics,
) -> AggregateMetrics:
    consistency_errors = validate_raw_aggregate_consistency(episodes, agg)
    if consistency_errors:
        return replace(agg, status="aggregate_mismatch")
    return agg


def run_all_validations(
    episodes: list[EpisodeLog],
    agg: AggregateMetrics,
) -> dict[str, list[str]]:
    results = {}

    results["schema"] = validate_schema_completeness(episodes)
    results["aggregate_schema"] = validate_aggregate_schema_completeness(agg)
    results["monotonicity"] = validate_monotonicity(agg)
    results["raw_aggregate"] = validate_raw_aggregate_consistency(episodes, agg)
    results["mgar"] = validate_mgar_traceability(episodes, agg.config_name)
    results["failure"] = validate_failure_handling(episodes, agg)

    return results
