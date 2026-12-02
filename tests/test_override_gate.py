"""Smoke tests for OverrideGate + repair log schema.

Kickoff §5: "feature vector validation / allow/ignore/defer decision cases (1 each)".
Dispatch memo: smoke + tag coverage.

These tests do NOT require any external services. They run in <1s and prove:
  1. feature vector validation rejects NaN/Inf/None/wrong-type entries.
  2. decide() returns 'ignore' for missing required fields.
  3. decide() returns 'ignore' when steps_remaining < floor.
  4. decide() returns 'allow' when controller_action == retrieval_target.
  5. decide() returns 'ignore' when dist_to_goal small AND retrieval_age large.
  6. decide() returns 'defer' in the residual case.
  7. The 6 required fields are present in the field-tag table and tagged
     per kickoff §3 (NEEDS_NEW_LOG_FIELDS / AVAILABLE_PER_STEP / etc).
  8. The repair_step_log_schema_v1.json file exists, is valid JSON Schema,
     and validates a well-formed record.
  9. validate_repair_step_log_record rejects missing required keys.
 10. Tag distribution across required+optional fields is consistent.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from src.repair.retrieval_gate import (  # noqa: E402
    ALLOW,
    DEFER,
    IGNORE,
    AgentState,
    ControllerOutput,
    FIELD_TAG_TABLE,
    NEAR_GOAL_DISTANCE,
    ObsFeatures,
    OverrideGate,
    RetrievalOutput,
    RETRIEVAL_AGE_STALE,
    STEPS_REMAINING_FLOOR,
    feature_vector,
    step_decision_record,
    validate_feature_vector,
)
from src.repair.repair_log_schema import (  # noqa: E402
    OPTIONAL_FIELDS,
    REQUIRED_FIELDS,
    REQUIRED_RECORD_KEYS,
    REPAIR_LOG_FIELDS_V1_ADDITIVE,
    build_repair_step_log_record,
    load_repair_step_log_schema,
    schema_path,
    tag_distribution,
    validate_repair_step_log_record,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _complete_obs(**overrides) -> ObsFeatures:
    base = dict(
        position=(0, 0),
        goal_position=(7, 7),
        dist_to_goal=4,
        steps_remaining=10,
        task_variant="shuffled_goal",
        task_id="grid_g15",
    )
    base.update(overrides)
    return ObsFeatures(**base)


def _complete_retrieval(**overrides) -> RetrievalOutput:
    base = dict(
        tier_selected="semantic",
        retrieval_target=1,
        retrieval_age=1,
        tier_age_proxy=1,
        semantic_available=True,
        episodic_available=False,
        procedural_available=False,
        tier_count_used=1,
    )
    base.update(overrides)
    return RetrievalOutput(**base)


def _complete_controller(**overrides) -> ControllerOutput:
    base = dict(
        controller_action=0,
        controller_q_proxy=None,
        controller_source="greedy",
    )
    base.update(overrides)
    return ControllerOutput(**base)


def _default_state(**overrides) -> AgentState:
    base = dict(
        steps_taken=5,
        success_so_far=None,
        recent_override_hurt_count=0,
        recent_allow_count=0,
        memory_reads_so_far=1,
        memory_writes_so_far=0,
        task_stage="mid",
    )
    base.update(overrides)
    return AgentState(**base)


# ---------------------------------------------------------------------------
# 1. Feature-vector validation
# ---------------------------------------------------------------------------


def test_feature_vector_valid_passes():
    x = feature_vector(
        _complete_obs(),
        _complete_retrieval(),
        _complete_controller(),
        _default_state(),
    )
    assert isinstance(x, list)
    assert len(x) == 16
    validate_feature_vector(x)


@pytest.mark.parametrize(
    "bad_vector",
    [
        [float("nan"), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [float("inf"), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, float("-inf")],
    ],
    ids=["nan_at_0", "inf_at_0", "neg_inf_at_15"],
)
def test_feature_vector_rejects_non_finite(bad_vector):
    with pytest.raises(ValueError):
        validate_feature_vector(bad_vector)


def test_feature_vector_rejects_none():
    with pytest.raises(ValueError):
        validate_feature_vector([0, 0, None, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])


def test_feature_vector_rejects_empty():
    with pytest.raises(ValueError):
        validate_feature_vector([])


def test_feature_vector_rejects_non_list():
    with pytest.raises(ValueError):
        validate_feature_vector("not a list")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2-6. decide() decision branches
# ---------------------------------------------------------------------------


def test_decide_ignore_when_required_field_missing():
    """dist_to_goal is None -> ignore."""
    obs = _complete_obs(dist_to_goal=None)
    decision = OverrideGate().decide(
        obs, _complete_retrieval(), _complete_controller(), _default_state()
    )
    assert decision == IGNORE


def test_decide_ignore_when_steps_remaining_too_small():
    """steps_remaining < STEPS_REMAINING_FLOOR (3) -> ignore."""
    obs = _complete_obs(steps_remaining=2)
    decision = OverrideGate().decide(
        obs, _complete_retrieval(), _complete_controller(), _default_state()
    )
    assert decision == IGNORE


def test_decide_ignore_when_controller_action_missing():
    obs = _complete_obs()
    controller = _complete_controller(controller_action=None)
    decision = OverrideGate().decide(
        obs, _complete_retrieval(), controller, _default_state()
    )
    assert decision == IGNORE


def test_decide_allow_when_controller_matches_retrieval():
    """controller_action == retrieval_target -> allow."""
    obs = _complete_obs(dist_to_goal=10, steps_remaining=20)
    retrieval = _complete_retrieval(retrieval_target=2, retrieval_age=1)
    controller = _complete_controller(controller_action=2)
    decision = OverrideGate().decide(
        obs, retrieval, controller, _default_state()
    )
    assert decision == ALLOW


def test_decide_ignore_when_near_goal_and_stale_retrieval():
    """dist_to_goal < NEAR_GOAL_DISTANCE (3) AND retrieval_age > STALE (5) -> ignore."""
    obs = _complete_obs(dist_to_goal=2, steps_remaining=20)
    retrieval = _complete_retrieval(
        retrieval_target=1, retrieval_age=10
    )
    controller = _complete_controller(controller_action=0)  # disagree
    decision = OverrideGate().decide(
        obs, retrieval, controller, _default_state()
    )
    assert decision == IGNORE


def test_decide_defer_in_residual_case():
    """dist large, retrieval fresh, controller disagrees -> defer."""
    obs = _complete_obs(dist_to_goal=10, steps_remaining=20)
    retrieval = _complete_retrieval(retrieval_target=1, retrieval_age=1)
    controller = _complete_controller(controller_action=0)  # disagree
    decision = OverrideGate().decide(
        obs, retrieval, controller, _default_state()
    )
    assert decision == DEFER


# ---------------------------------------------------------------------------
# 7. Field-tag table: 6 required fields, each tagged per kickoff §3
# ---------------------------------------------------------------------------


REQUIRED_FIELD_NAMES: tuple[str, ...] = (
    "dist_to_goal",
    "retrieval_target",
    "controller_action",
    "final_action",
    "override_decision",
    "retrieval_age",
)


def test_required_field_count_is_six():
    assert len(REQUIRED_FIELDS) == 6
    assert set(REQUIRED_FIELDS.keys()) == set(REQUIRED_FIELD_NAMES)


def test_required_field_tags_match_kickoff():
    # kickoff §3 + dispatch memo tag table:
    expected = {
        "dist_to_goal": "NEEDS_NEW_LOG_FIELDS",
        "retrieval_target": "AVAILABLE_PER_STEP",
        "controller_action": "AVAILABLE_PER_STEP",
        "final_action": "AVAILABLE_PER_STEP",
        "override_decision": "NEEDS_NEW_LOG_FIELDS",
        "retrieval_age": "NEEDS_NEW_LOG_FIELDS",
    }
    for name, expected_tag in expected.items():
        assert FIELD_TAG_TABLE[name] == expected_tag, (
            f"field {name}: expected {expected_tag}, got {FIELD_TAG_TABLE[name]}"
        )
        assert REQUIRED_FIELDS[name].tag == expected_tag


def test_tag_distribution_includes_all_tags_in_use():
    dist = tag_distribution()
    assert dist["NEEDS_NEW_LOG_FIELDS"] >= 3  # dist_to_goal, override_decision, retrieval_age (required) + recent_* (optional)
    assert dist["AVAILABLE_PER_STEP"] >= 3  # retrieval_target, controller_action, final_action (required) + tier_selected (optional)
    assert dist["AVAILABLE_NOW"] >= 3  # steps_remaining, memory_reads_so_far, memory_writes_so_far
    # OUT_OF_SCOPE may be 0; that's fine for this batch
    assert sum(dist.values()) == len(REQUIRED_FIELDS) + len(OPTIONAL_FIELDS)


# ---------------------------------------------------------------------------
# 8. JSON Schema file exists and validates a well-formed record
# ---------------------------------------------------------------------------


def test_repair_step_log_schema_file_exists():
    p = schema_path()
    assert p.exists(), f"schema file missing: {p}"
    assert p.name == "repair_step_log_schema_v1.json"


def test_repair_step_log_schema_is_valid_json_schema_shape():
    s = load_repair_step_log_schema()
    assert s["type"] == "object"
    for k in REQUIRED_FIELD_NAMES:
        assert k in s["properties"], f"schema missing property {k!r}"
    assert set(s["required"]) == set(REQUIRED_FIELD_NAMES) | {"step_index"}


def test_step_decision_record_round_trips_through_validator():
    obs = _complete_obs()
    ret = _complete_retrieval()
    ctrl = _complete_controller()
    state = _default_state()
    gate = OverrideGate()
    decision = gate.decide(obs, ret, ctrl, state)
    rec = step_decision_record(
        step_index=7,
        obs=obs,
        retrieval=ret,
        controller=ctrl,
        state=state,
        decision=decision,
        final_action=ret.retrieval_target,
    )
    ok, errs = validate_repair_step_log_record(rec)
    assert ok, f"record failed validation: {errs}"
    # All 6 required fields are present
    for k in REQUIRED_FIELD_NAMES:
        assert k in rec
    # Round-trip through JSON to ensure JSON-serializable
    json.dumps(rec)


# ---------------------------------------------------------------------------
# 9. validate_repair_step_log_record rejects missing / bad inputs
# ---------------------------------------------------------------------------


def test_validate_repair_step_log_record_rejects_missing_keys():
    bad = {"step_index": 0}  # missing all 6 required fields
    ok, errs = validate_repair_step_log_record(bad)
    assert not ok
    assert len(errs) >= 6  # one per missing required key


def test_validate_repair_step_log_record_rejects_bad_decision():
    rec = build_repair_step_log_record(
        step_index=0,
        dist_to_goal=5,
        retrieval_target=1,
        controller_action=0,
        final_action=0,
        override_decision="BOGUS",
        retrieval_age=1,
    )
    ok, errs = validate_repair_step_log_record(rec)
    assert not ok
    assert any("override_decision" in e for e in errs)


def test_validate_repair_step_log_record_rejects_negative_step_index():
    rec = build_repair_step_log_record(
        step_index=-1,
        dist_to_goal=5,
        retrieval_target=1,
        controller_action=0,
        final_action=0,
        override_decision="defer",
        retrieval_age=1,
    )
    ok, errs = validate_repair_step_log_record(rec)
    assert not ok


# ---------------------------------------------------------------------------
# 10. Additive extension payload is non-empty and references the 6 fields
# ---------------------------------------------------------------------------


def test_additive_extension_payload_present():
    assert "per_step_repair" in REPAIR_LOG_FIELDS_V1_ADDITIVE
    props = REPAIR_LOG_FIELDS_V1_ADDITIVE["per_step_repair"]["properties"]
    for k in REQUIRED_FIELD_NAMES:
        assert k in props, f"additive extension missing {k!r}"


# ---------------------------------------------------------------------------
# 11. Constants exposed by override_gate match kickoff §4
# ---------------------------------------------------------------------------


def test_constants_match_kickoff():
    assert STEPS_REMAINING_FLOOR == 3
    assert NEAR_GOAL_DISTANCE == 3
    assert RETRIEVAL_AGE_STALE == 5


# ---------------------------------------------------------------------------
# 12. Gate is deterministic (no RNG, no hidden state)
# ---------------------------------------------------------------------------


def test_gate_is_deterministic():
    gate = OverrideGate()
    obs = _complete_obs()
    ret = _complete_retrieval(retrieval_target=1, retrieval_age=1)
    ctrl = _complete_controller(controller_action=0)
    state = _default_state()
    d1 = gate.decide(obs, ret, ctrl, state)
    d2 = gate.decide(obs, ret, ctrl, state)
    d3 = gate.decide(obs, ret, ctrl, state)
    assert d1 == d2 == d3 == DEFER  # disagree + dist large + retrieval fresh -> defer
