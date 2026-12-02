"""Retrieval gate for overriding harmful memory retrieval.

Deterministic baseline gate implementation. This is a spec gate
implementation, NOT a held-out trained model. The purpose is to lock the
contract for:

    OverrideGate(obs, retrieval, controller, state) -> {"allow", "ignore", "defer"}

so that downstream consumers can rely on a frozen per-step interface.

Rule table (deterministic baseline):

    if required field missing:            -> "ignore"
    if steps_remaining < 3:               -> "ignore"
    if controller_action == retrieval_target:  -> "allow"
    if dist_to_goal is small AND retrieval_age is large: -> "ignore"
    otherwise:                            -> "defer"

Public surface
--------------

* ``OverrideDecision`` — Literal-typed string enum.
* ``ObsFeatures``, ``RetrievalOutput``, ``ControllerOutput``, ``AgentState`` —
  input dataclasses.
* ``OverrideGate`` — the gate class with ``decide(...)`` returning the
  decision string.
* ``feature_vector(...)`` — builds the feature vector from the same inputs.
* ``validate_feature_vector(...)`` — raises ``ValueError`` on invalid values.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence


# ---------------------------------------------------------------------------
# Decision type
# ---------------------------------------------------------------------------

OverrideDecision = Literal["allow", "ignore", "defer"]

ALLOW: OverrideDecision = "allow"
IGNORE: OverrideDecision = "ignore"
DEFER: OverrideDecision = "defer"

VALID_DECISIONS: tuple[OverrideDecision, ...] = (ALLOW, IGNORE, DEFER)


# ---------------------------------------------------------------------------
# Decision thresholds (constants — exposed for downstream calibration only)
# ---------------------------------------------------------------------------

#: Steps remaining below this are treated as "too close to horizon to risk
#: retrieval override" (reasoning: last steps must be deterministic).
STEPS_REMAINING_FLOOR: int = 3

#: Manhattan distance below this is "near goal" — retrieval_age dominates.
NEAR_GOAL_DISTANCE: int = 3

#: Retrieval age above this combined with NEAR_GOAL_DISTANCE is the known-harm
#: combo: retrieval is stale AND agent is already close to goal.
RETRIEVAL_AGE_STALE: int = 5

#: Window for "recent history" rolling counts (recent_allow_count etc).
RECENT_WINDOW: int = 10

#: Allowed one-hot size for tier_selected (semantic/episodic/procedural).
TIER_OH_DIM: int = 3

#: Allowed one-hot size for task_stage (early/mid/late).
TASK_STAGE_OH_DIM: int = 3


# ---------------------------------------------------------------------------
# Input dataclasses (intentionally decoupled from src.schema)
# ---------------------------------------------------------------------------


@dataclass
class ObsFeatures:
    """Observation-derived features per retrieval gate spec §2.1."""

    position: Optional[tuple[int, int]] = None
    goal_position: Optional[tuple[int, int]] = None
    dist_to_goal: Optional[int] = None
    steps_remaining: Optional[int] = None
    task_variant: Optional[str] = None
    task_id: Optional[str] = None

    def is_complete(self) -> bool:
        """True when the *required* fields for the gate are present.

        Required: dist_to_goal, steps_remaining. (Controller_action
        requirement is enforced at decide() time.)
        """
        return self.dist_to_goal is not None and self.steps_remaining is not None


@dataclass
class RetrievalOutput:
    """Retrieval-side output per retrieval gate spec §2.2."""

    tier_selected: Optional[str] = None  # "semantic" | "episodic" | "procedural"
    retrieval_target: Optional[int] = None
    retrieval_age: Optional[int] = None
    tier_age_proxy: Optional[int] = None
    semantic_available: bool = False
    episodic_available: bool = False
    procedural_available: bool = False
    tier_count_used: Optional[int] = None

    def is_complete(self) -> bool:
        """Required: retrieval_target. retrieval_age required for stale-check."""
        return self.retrieval_target is not None and self.retrieval_age is not None


@dataclass
class ControllerOutput:
    """Controller-side output per retrieval gate spec §2.3."""

    controller_action: Optional[int] = None
    controller_q_proxy: Optional[float] = None
    controller_source: Optional[str] = None  # "greedy"|"dqn"|"epsilon"

    def is_complete(self) -> bool:
        return self.controller_action is not None


@dataclass
class AgentState:
    """Episode-internal rolling stats per retrieval gate spec §2.4."""

    steps_taken: int = 0
    success_so_far: Optional[bool] = None
    recent_override_hurt_count: int = 0
    recent_allow_count: int = 0
    memory_reads_so_far: int = 0
    memory_writes_so_far: int = 0
    task_stage: Optional[str] = None  # "early"|"mid"|"late"

    def is_complete(self) -> bool:
        return self.steps_taken >= 0


# ---------------------------------------------------------------------------
# Field-tag table (kickoff §3 — 6 required fields, each tagged)
# ---------------------------------------------------------------------------

FIELD_TAG_TABLE: dict[str, str] = {
    # dist_to_goal is currently computed at runtime in retrieval_gate_k path
    # but is NOT written to EpisodeLog per-step. Needs new per-step log field.
    "dist_to_goal": "NEEDS_NEW_LOG_FIELDS",
    # retrieval_target: log_schema_v1 already declares the *episode-level*
    # placeholder; per-step population still requires agent integration.
    # Spec / kickoff says AVAILABLE_PER_STEP (log_schema_v1 already declared).
    "retrieval_target": "AVAILABLE_PER_STEP",
    # controller_action: log_schema_v1 already declares the *episode-level*
    # placeholder; per-step population requires agent integration.
    "controller_action": "AVAILABLE_PER_STEP",
    # final_action: log_schema_v1 already declares; per-step population
    # requires agent integration.
    "final_action": "AVAILABLE_PER_STEP",
    # override_decision: EpisodeLog has no override_decision field; the
    # action_source discriminator is coarser. Needs new per-step log field.
    "override_decision": "NEEDS_NEW_LOG_FIELDS",
    # retrieval_age: not present in EpisodeLog at all. Needs new per-step
    # log field.
    "retrieval_age": "NEEDS_NEW_LOG_FIELDS",
}


# Optional fields (kickoff §3)
OPTIONAL_FIELD_TAGS: dict[str, str] = {
    "steps_remaining": "AVAILABLE_NOW",  # max_steps - steps_taken derivable
    "tier_selected": "AVAILABLE_PER_STEP",
    "recent_override_hurt_count": "NEEDS_NEW_LOG_FIELDS",
    "recent_allow_count": "NEEDS_NEW_LOG_FIELDS",
    "memory_reads_so_far": "AVAILABLE_NOW",  # EpisodeLog.memory_reads
    "memory_writes_so_far": "AVAILABLE_NOW",  # EpisodeLog.memory_writes
}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _ensure_finite_number(name: str, value: Any) -> float:
    """Validate a numeric input: not None, not NaN, not Inf."""
    if value is None:
        raise ValueError(f"{name!r} is required (None)")
    try:
        f = float(value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name!r} must be numeric, got {value!r}") from e
    if math.isnan(f) or math.isinf(f):
        raise ValueError(f"{name!r} must be finite, got {value!r}")
    return f


def _ensure_int(name: str, value: Any) -> int:
    if value is None:
        raise ValueError(f"{name!r} is required (None)")
    if isinstance(value, bool):
        # bool is a subclass of int in Python; treat explicitly
        raise ValueError(f"{name!r} must be int, got bool {value!r}")
    try:
        i = int(value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name!r} must be int, got {value!r}") from e
    return i


def validate_feature_vector(x: Sequence[float]) -> None:
    """Validate the feature vector. Raises ``ValueError`` on any defect.

    Used by ``OverrideGate.feature_vector`` and the smoke tests.

    Rules:
      * length must be > 0
      * every entry must be finite (not NaN, not Inf)
      * no None
    """
    if x is None:
        raise ValueError("feature_vector is None")
    if not isinstance(x, (list, tuple)):
        raise ValueError(f"feature_vector must be list/tuple, got {type(x).__name__}")
    if len(x) == 0:
        raise ValueError("feature_vector is empty")
    for i, v in enumerate(x):
        if v is None:
            raise ValueError(f"feature_vector[{i}] is None")
        try:
            f = float(v)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"feature_vector[{i}] must be numeric, got {v!r}"
            ) from e
        if math.isnan(f) or math.isinf(f):
            raise ValueError(f"feature_vector[{i}] must be finite, got {v!r}")


# ---------------------------------------------------------------------------
# One-hot helpers (fixed dim = 3, vocabulary locked)
# ---------------------------------------------------------------------------

_TIER_VOCAB: tuple[str, ...] = ("semantic", "episodic", "procedural")
_STAGE_VOCAB: tuple[str, ...] = ("early", "mid", "late")


def _tier_one_hot(tier: Optional[str]) -> list[float]:
    if tier is None:
        return [0.0, 0.0, 0.0]
    try:
        idx = _TIER_VOCAB.index(tier)
    except ValueError:
        # unknown tier — encode as all-zero (caller is responsible for
        # schema-validation of the tier string)
        return [0.0, 0.0, 0.0]
    v = [0.0, 0.0, 0.0]
    v[idx] = 1.0
    return v


def _stage_one_hot(stage: Optional[str]) -> list[float]:
    if stage is None:
        return [0.0, 0.0, 0.0]
    try:
        idx = _STAGE_VOCAB.index(stage)
    except ValueError:
        return [0.0, 0.0, 0.0]
    v = [0.0, 0.0, 0.0]
    v[idx] = 1.0
    return v


# ---------------------------------------------------------------------------
# Feature vector construction
# ---------------------------------------------------------------------------


def feature_vector(
    obs: ObsFeatures,
    retrieval: RetrievalOutput,
    controller: ControllerOutput,
    state: AgentState,
    *,
    max_steps: int = 50,
) -> list[float]:
    """Build the ≤16-dim feature vector per retrieval gate spec §3.

    Order (matches spec):

        0  dist_to_goal
        1  steps_remaining
        2  is_near_goal
        3  retrieval_age
        4  tier_selected_oh[0]  (semantic)
        5  tier_selected_oh[1]  (episodic)
        6  tier_selected_oh[2]  (procedural)
        7  controller_action == retrieval_target
        8  dist_to_goal < retrieval_age
        9  task_stage_oh[0]  (early)
       10  task_stage_oh[1]  (mid)
       11  task_stage_oh[2]  (late)
       12  recent_override_hurt_count
       13  recent_allow_count
       14  memory_reads_so_far / max_steps
       15  memory_writes_so_far / max_steps

    Total = 16 dimensions.

    Note: if any of the *required* fields are missing, this function still
    returns a vector with zeros in the missing slots. Validation of the
    underlying fields is enforced separately by :func:`validate_feature_vector`
    and by :meth:`OverrideGate.decide` (which short-circuits to IGNORE).
    """
    if max_steps <= 0:
        raise ValueError(f"max_steps must be > 0, got {max_steps}")

    dist = 0.0 if obs.dist_to_goal is None else float(obs.dist_to_goal)
    steps_rem = 0.0 if obs.steps_remaining is None else float(obs.steps_remaining)
    is_near = 1.0 if (
        obs.dist_to_goal is not None and obs.dist_to_goal < NEAR_GOAL_DISTANCE
    ) else 0.0

    r_age = 0.0 if retrieval.retrieval_age is None else float(retrieval.retrieval_age)
    tier_oh = _tier_one_hot(retrieval.tier_selected)

    agree = 0.0
    if (
        controller.controller_action is not None
        and retrieval.retrieval_target is not None
        and int(controller.controller_action) == int(retrieval.retrieval_target)
    ):
        agree = 1.0

    dist_lt_age = 0.0
    if (
        obs.dist_to_goal is not None
        and retrieval.retrieval_age is not None
        and obs.dist_to_goal < retrieval.retrieval_age
    ):
        dist_lt_age = 1.0

    stage_oh = _stage_one_hot(state.task_stage)

    recent_hurt = float(state.recent_override_hurt_count)
    recent_allow = float(state.recent_allow_count)

    reads = float(state.memory_reads_so_far) / float(max_steps)
    writes = float(state.memory_writes_so_far) / float(max_steps)

    return [
        dist, steps_rem, is_near,
        r_age,
        *tier_oh,
        agree,
        dist_lt_age,
        *stage_oh,
        recent_hurt, recent_allow,
        reads, writes,
    ]


# ---------------------------------------------------------------------------
# OverrideGate — deterministic baseline
# ---------------------------------------------------------------------------


class OverrideGate:
    """Deterministic baseline OverrideGate.

    Decision order is fixed:

        1. required field missing              -> "ignore"
        2. steps_remaining < STEPS_REMAINING_FLOOR  -> "ignore"
        3. controller_action == retrieval_target    -> "allow"
        4. dist_to_goal small AND retrieval_age large -> "ignore"
        5. otherwise                           -> "defer"

    This class is *stateless* w.r.t. the policy — it does not learn. The
    learned policy will subclass / compose this.
    """

    #: Re-export thresholds so tests / downstream can read them.
    STEPS_REMAINING_FLOOR: int = STEPS_REMAINING_FLOOR
    NEAR_GOAL_DISTANCE: int = NEAR_GOAL_DISTANCE
    RETRIEVAL_AGE_STALE: int = RETRIEVAL_AGE_STALE

    def __init__(
        self,
        *,
        steps_remaining_floor: int = STEPS_REMAINING_FLOOR,
        near_goal_distance: int = NEAR_GOAL_DISTANCE,
        retrieval_age_stale: int = RETRIEVAL_AGE_STALE,
    ) -> None:
        if steps_remaining_floor < 1:
            raise ValueError(
                f"steps_remaining_floor must be >= 1, got {steps_remaining_floor}"
            )
        if near_goal_distance < 0:
            raise ValueError(
                f"near_goal_distance must be >= 0, got {near_goal_distance}"
            )
        if retrieval_age_stale < 0:
            raise ValueError(
                f"retrieval_age_stale must be >= 0, got {retrieval_age_stale}"
            )
        self.steps_remaining_floor = steps_remaining_floor
        self.near_goal_distance = near_goal_distance
        self.retrieval_age_stale = retrieval_age_stale

    # ----- input completeness -----

    @staticmethod
    def _required_fields_present(
        obs: ObsFeatures,
        retrieval: RetrievalOutput,
        controller: ControllerOutput,
    ) -> bool:
        return (
            obs.is_complete()
            and retrieval.is_complete()
            and controller.is_complete()
        )

    # ----- main entry -----

    def decide(
        self,
        obs: ObsFeatures,
        retrieval: RetrievalOutput,
        controller: ControllerOutput,
        state: AgentState,
    ) -> OverrideDecision:
        """Return the decision string. See class docstring for rule order."""
        # 1) Required fields missing -> ignore
        if not self._required_fields_present(obs, retrieval, controller):
            return IGNORE

        # Re-validate numerics; do not silently propagate NaN/Inf.
        # (Defensive: callers may construct obs with non-int ints etc.)
        try:
            dist = _ensure_int("dist_to_goal", obs.dist_to_goal)
            steps_rem = _ensure_int("steps_remaining", obs.steps_remaining)
            r_age = _ensure_int("retrieval_age", retrieval.retrieval_age)
            r_target = _ensure_int("retrieval_target", retrieval.retrieval_target)
            c_action = _ensure_int("controller_action", controller.controller_action)
        except ValueError:
            return IGNORE

        # 2) Too close to horizon -> ignore
        if steps_rem < self.steps_remaining_floor:
            return IGNORE

        # 3) Controller agrees with retrieval -> allow
        if c_action == r_target:
            return ALLOW

        # 4) Near goal + stale retrieval -> ignore (known-harm combo)
        if (
            dist < self.near_goal_distance
            and r_age > self.retrieval_age_stale
        ):
            return IGNORE

        # 5) Otherwise defer
        return DEFER

    # ----- feature vector pass-through -----

    def features(
        self,
        obs: ObsFeatures,
        retrieval: RetrievalOutput,
        controller: ControllerOutput,
        state: AgentState,
        *,
        max_steps: int = 50,
    ) -> list[float]:
        x = feature_vector(obs, retrieval, controller, state, max_steps=max_steps)
        # We do not raise on missing fields here; the gate already covers that
        # via decide(). The vector still validates numerics for non-None
        # entries (because the helpers convert None -> 0). So we just sanity
        # check finiteness of the resulting vector.
        validate_feature_vector(x)
        return x


# ---------------------------------------------------------------------------
# Convenience: asdict for log writer (intentionally not importing schema.py)
# ---------------------------------------------------------------------------


def step_decision_record(
    *,
    step_index: int,
    obs: ObsFeatures,
    retrieval: RetrievalOutput,
    controller: ControllerOutput,
    state: AgentState,
    decision: OverrideDecision,
    final_action: Optional[int] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build a JSON-serializable record for one per-step OverrideGate call.

    This record conforms to the field set described in
    ``memory_diagnostics/schemas/repair_step_log_schema_v1.json`` and
    retrieval gate spec §2 — the 6 required fields are always emitted (with null for
    missing values, so downstream consumers can spot incompleteness).

    Parameters
    ----------
    final_action:
        Action actually executed after OverrideGate resolution. The
        OverrideGate itself does not execute actions; the agent integrates
        the decision and writes the final action back. Pass None when the
        caller does not have this yet (e.g. pre-execution logging).
    """
    if decision not in VALID_DECISIONS:
        raise ValueError(f"invalid decision {decision!r}")

    rec: dict[str, Any] = {
        "step_index": int(step_index),
        "dist_to_goal": obs.dist_to_goal,
        "retrieval_target": retrieval.retrieval_target,
        "controller_action": controller.controller_action,
        "final_action": final_action,
        "override_decision": decision,
        "retrieval_age": retrieval.retrieval_age,
        # optional fields
        "steps_remaining": obs.steps_remaining,
        "tier_selected": retrieval.tier_selected,
        "recent_override_hurt_count": state.recent_override_hurt_count,
        "recent_allow_count": state.recent_allow_count,
        "memory_reads_so_far": state.memory_reads_so_far,
        "memory_writes_so_far": state.memory_writes_so_far,
    }
    if extra:
        rec["extra"] = dict(extra)
    return rec
