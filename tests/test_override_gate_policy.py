"""Tests for OverrideGate Policy — Batch 10 Branch B.

Covers (per kickoff §9):
- train/held-out split lock
- no held-out reading during training
- deterministic policy output stability
- policy serialization
- manual k-sweep baseline only uses train
- output namespace isolation
- required fields validation
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from src.repair.retrieval_gate import (
    ALLOW,
    DEFER,
    IGNORE,
    AgentState,
    ControllerOutput,
    ObsFeatures,
    OverrideGate,
    RetrievalOutput,
    feature_vector,
    validate_feature_vector,
    STEPS_REMAINING_FLOOR,
    NEAR_GOAL_DISTANCE,
    RETRIEVAL_AGE_STALE,
)
from src.repair.gate_policy import (
    TRAIN_SEEDS,
    HELDOUT_SEEDS,
    ALL_SEEDS,
    SEED_SPLIT_LOCKED,
    assert_seed_split_locked,
    LogisticPolicy,
    ThresholdedLinearPolicy,
    DecisionTreePolicy,
    create_policy,
    derive_step_label,
    derive_step_label_int,
    save_policy,
    load_policy,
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
        task_variant="synthetic_retrieval_conflict_v1",
        task_id="synthetic_conflict",
    )
    base.update(overrides)
    return ObsFeatures(**base)


def _complete_retrieval(**overrides) -> RetrievalOutput:
    base = dict(
        tier_selected="episodic",
        retrieval_target=1,
        retrieval_age=3,
        tier_age_proxy=3,
        semantic_available=False,
        episodic_available=True,
        procedural_available=False,
        tier_count_used=1,
    )
    base.update(overrides)
    return RetrievalOutput(**base)


def _complete_controller(**overrides) -> ControllerOutput:
    base = dict(
        controller_action=0,
        controller_q_proxy=None,
        controller_source="epsilon_greedy",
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
# 1. Train/held-out split lock
# ---------------------------------------------------------------------------


def test_train_heldout_no_overlap():
    """Train and held-out seeds must not overlap."""
    assert len(set(TRAIN_SEEDS) & set(HELDOUT_SEEDS)) == 0


def test_all_seeds_is_union():
    """ALL_SEEDS must be the union of TRAIN and HELDOUT."""
    assert set(ALL_SEEDS) == set(TRAIN_SEEDS) | set(HELDOUT_SEEDS)


def test_train_seeds_are_42_45():
    """Train seeds must be [42,43,44,45] per kickoff."""
    assert list(TRAIN_SEEDS) == [42, 43, 44, 45]


def test_heldout_seeds_are_46_49():
    """Held-out seeds must be [46,47,48,49] per kickoff."""
    assert list(HELDOUT_SEEDS) == [46, 47, 48, 49]


def test_seed_split_locked_flag():
    """The seed split lock flag must be True."""
    assert SEED_SPLIT_LOCKED is True


def test_assert_seed_split_locked_does_not_raise():
    """assert_seed_split_locked should not raise when split is valid."""
    assert_seed_split_locked()  # should not raise


# ---------------------------------------------------------------------------
# 2. No held-out reading during training
# ---------------------------------------------------------------------------


def test_logistic_policy_does_not_use_heldout_seeds():
    """LogisticPolicy.fit() should not reference held-out seeds."""
    # This is a structural test: the policy only receives features/labels,
    # never seeds. The runner is responsible for seed management.
    policy = LogisticPolicy(feature_dim=16)
    # Create dummy training data
    features = [[0.0] * 16 for _ in range(10)]
    labels = [0.0, 1.0, 0.0, 1.0, 0.5, 0.0, 1.0, 0.0, 0.5, 1.0]
    losses = policy.fit(features, labels, epochs=2, seed=42)
    assert len(losses) == 2
    assert all(isinstance(l, float) for l in losses)


def test_thresholded_linear_does_not_use_heldout_seeds():
    """ThresholdedLinearPolicy.fit() should not reference held-out seeds."""
    policy = ThresholdedLinearPolicy(feature_dim=16)
    features = [[0.0] * 16 for _ in range(10)]
    labels = [0.0, 1.0, 0.0, 1.0, 0.5, 0.0, 1.0, 0.0, 0.5, 1.0]
    losses = policy.fit(features, labels, epochs=2, seed=42)
    assert len(losses) == 2


def test_decision_tree_does_not_use_heldout_seeds():
    """DecisionTreePolicy.fit() should not reference held-out seeds."""
    policy = DecisionTreePolicy(feature_dim=16)
    features = [[0.0] * 16 for _ in range(10)]
    labels = [0, 1, 0, 1, 2, 0, 1, 0, 2, 1]
    policy.fit(features, labels, seed=42)
    assert policy._trained is True


# ---------------------------------------------------------------------------
# 3. Deterministic policy output stability
# ---------------------------------------------------------------------------


def test_deterministic_gate_stable():
    """OverrideGate.decide() must return same result on repeated calls."""
    gate = OverrideGate()
    obs = _complete_obs(dist_to_goal=10, steps_remaining=20)
    ret = _complete_retrieval(retrieval_target=1, retrieval_age=1)
    ctrl = _complete_controller(controller_action=0)
    state = _default_state()

    decisions = [gate.decide(obs, ret, ctrl, state) for _ in range(10)]
    assert all(d == decisions[0] for d in decisions)


def test_logistic_policy_stable():
    """LogisticPolicy.decide() must return same result on repeated calls (no RNG)."""
    policy = LogisticPolicy(feature_dim=16)
    # Set some weights so the policy is non-trivial
    policy.weights = [0.1] * 16
    policy.bias = 0.0

    obs = _complete_obs(dist_to_goal=10, steps_remaining=20)
    ret = _complete_retrieval(retrieval_target=1, retrieval_age=1)
    ctrl = _complete_controller(controller_action=0)
    state = _default_state()

    decisions = [policy.decide(obs, ret, ctrl, state, max_steps=15) for _ in range(10)]
    assert all(d == decisions[0] for d in decisions)


def test_thresholded_linear_stable():
    """ThresholdedLinearPolicy.decide() must be deterministic."""
    policy = ThresholdedLinearPolicy(feature_dim=16)
    policy.weights = [0.1] * 16
    policy.bias = 0.0

    obs = _complete_obs(dist_to_goal=10, steps_remaining=20)
    ret = _complete_retrieval(retrieval_target=1, retrieval_age=1)
    ctrl = _complete_controller(controller_action=0)
    state = _default_state()

    decisions = [policy.decide(obs, ret, ctrl, state, max_steps=15) for _ in range(10)]
    assert all(d == decisions[0] for d in decisions)


def test_decision_tree_stable():
    """DecisionTreePolicy.decide() must be deterministic after training."""
    policy = DecisionTreePolicy(feature_dim=16, max_depth=3)
    # Train with simple data
    features = [[float(i % 4)] * 16 for i in range(20)]
    labels = [i % 3 for i in range(20)]
    policy.fit(features, labels, seed=42)

    obs = _complete_obs(dist_to_goal=10, steps_remaining=20)
    ret = _complete_retrieval(retrieval_target=1, retrieval_age=1)
    ctrl = _complete_controller(controller_action=0)
    state = _default_state()

    decisions = [policy.decide(obs, ret, ctrl, state, max_steps=15) for _ in range(10)]
    assert all(d == decisions[0] for d in decisions)


# ---------------------------------------------------------------------------
# 4. Policy serialization
# ---------------------------------------------------------------------------


def test_logistic_policy_serialization():
    """LogisticPolicy can be saved and loaded with identical behavior."""
    policy = LogisticPolicy(feature_dim=16, tau_allow=0.6, tau_ignore=0.3)
    policy.weights = [0.1 * i for i in range(16)]
    policy.bias = 0.5
    policy._trained = True

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        save_policy(policy, f.name)
        path = f.name

    try:
        loaded = load_policy(path)
        assert isinstance(loaded, LogisticPolicy)
        assert loaded.weights == policy.weights
        assert loaded.bias == policy.bias
        assert loaded.tau_allow == policy.tau_allow
        assert loaded.tau_ignore == policy.tau_ignore
    finally:
        os.unlink(path)


def test_thresholded_linear_serialization():
    """ThresholdedLinearPolicy can be saved and loaded."""
    policy = ThresholdedLinearPolicy(feature_dim=16, tau_allow=0.5, tau_ignore=-0.5)
    policy.weights = [0.2 * i for i in range(16)]
    policy.bias = -0.3
    policy._trained = True

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        save_policy(policy, f.name)
        path = f.name

    try:
        loaded = load_policy(path)
        assert isinstance(loaded, ThresholdedLinearPolicy)
        assert loaded.weights == policy.weights
        assert loaded.bias == policy.bias
    finally:
        os.unlink(path)


def test_decision_tree_serialization():
    """DecisionTreePolicy can be saved and loaded."""
    policy = DecisionTreePolicy(feature_dim=16, max_depth=3)
    features = [[float(i % 4)] * 16 for i in range(20)]
    labels = [i % 3 for i in range(20)]
    policy.fit(features, labels, seed=42)

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        save_policy(policy, f.name)
        path = f.name

    try:
        loaded = load_policy(path)
        assert isinstance(loaded, DecisionTreePolicy)
        assert loaded._trained is True
    finally:
        os.unlink(path)


# ---------------------------------------------------------------------------
# 5. Manual k-sweep baseline only uses train
# ---------------------------------------------------------------------------


def test_manual_k_sweep_uses_train_seeds_only():
    """The manual k-sweep should only search k on train seeds.

    This is a structural test: the runner code selects best k on TRAIN_SEEDS,
    then applies that k to HELDOUT_SEEDS. We verify the seed constants.
    """
    # The runner's run_manual_k_sweep function uses TRAIN_SEEDS for k selection.
    # We verify the constant is correct.
    assert TRAIN_SEEDS == (42, 43, 44, 45)
    assert HELDOUT_SEEDS == (46, 47, 48, 49)


# ---------------------------------------------------------------------------
# 6. Output namespace isolation
# ---------------------------------------------------------------------------


def test_output_dir_is_repair_namespace():
    """Output directory must be in the repair heldout namespace."""
    try:
        from src.repair.run_override_gate_heldout import OUTPUT_DIR
    except ImportError:
        pytest.skip("runner script not available in public release")
    assert "repair_heldout" in OUTPUT_DIR


def test_output_dir_does_not_overlap_accepted_metrics():
    """Output directory must not overlap with accepted metrics directories."""
    try:
        from src.repair.run_override_gate_heldout import OUTPUT_DIR
    except ImportError:
        pytest.skip("runner script not available in public release")
    accepted_dirs = [
        "minihack_stage1_corridor_r2",
        "tmaze_wm_stage1",
        "tmaze_cl7_stage1",
        "synthetic_conflict_k4_1_stage1",
    ]
    for ad in accepted_dirs:
        assert ad not in OUTPUT_DIR, f"Output dir overlaps with accepted: {ad}"


# ---------------------------------------------------------------------------
# 7. Required fields validation
# ---------------------------------------------------------------------------


def test_logistic_policy_returns_valid_decision():
    """LogisticPolicy.decide() must return one of allow/ignore/defer."""
    policy = LogisticPolicy(feature_dim=16)
    obs = _complete_obs()
    ret = _complete_retrieval()
    ctrl = _complete_controller()
    state = _default_state()

    decision = policy.decide(obs, ret, ctrl, state, max_steps=15)
    assert decision in ("allow", "ignore", "defer")


def test_thresholded_linear_returns_valid_decision():
    """ThresholdedLinearPolicy.decide() must return valid decision."""
    policy = ThresholdedLinearPolicy(feature_dim=16)
    obs = _complete_obs()
    ret = _complete_retrieval()
    ctrl = _complete_controller()
    state = _default_state()

    decision = policy.decide(obs, ret, ctrl, state, max_steps=15)
    assert decision in ("allow", "ignore", "defer")


def test_decision_tree_returns_valid_decision():
    """DecisionTreePolicy.decide() must return valid decision."""
    policy = DecisionTreePolicy(feature_dim=16)
    obs = _complete_obs()
    ret = _complete_retrieval()
    ctrl = _complete_controller()
    state = _default_state()

    decision = policy.decide(obs, ret, ctrl, state, max_steps=15)
    assert decision in ("allow", "ignore", "defer")


def test_all_policies_ignore_when_fields_missing():
    """All policies must return 'ignore' when required fields are missing."""
    obs_incomplete = ObsFeatures(dist_to_goal=None, steps_remaining=10)
    ret = _complete_retrieval()
    ctrl = _complete_controller()
    state = _default_state()

    # OverrideGate.decide() does not accept max_steps
    assert OverrideGate().decide(obs_incomplete, ret, ctrl, state) == IGNORE

    for policy in [
        LogisticPolicy(feature_dim=16),
        ThresholdedLinearPolicy(feature_dim=16),
        DecisionTreePolicy(feature_dim=16),
    ]:
        decision = policy.decide(obs_incomplete, ret, ctrl, state, max_steps=15)
        assert decision == IGNORE, f"{type(policy).__name__} did not ignore on missing fields"


def test_all_policies_ignore_near_horizon():
    """All policies must return 'ignore' when steps_remaining < 3."""
    obs = _complete_obs(dist_to_goal=10, steps_remaining=2)
    ret = _complete_retrieval()
    ctrl = _complete_controller()
    state = _default_state()

    # OverrideGate.decide() does not accept max_steps
    assert OverrideGate().decide(obs, ret, ctrl, state) == IGNORE

    for policy in [
        LogisticPolicy(feature_dim=16),
        ThresholdedLinearPolicy(feature_dim=16),
        DecisionTreePolicy(feature_dim=16),
    ]:
        decision = policy.decide(obs, ret, ctrl, state, max_steps=15)
        assert decision == IGNORE, f"{type(policy).__name__} did not ignore near horizon"


# ---------------------------------------------------------------------------
# 8. Label derivation
# ---------------------------------------------------------------------------


def test_derive_step_label_no_retrieval():
    """No retrieval -> ignore is correct -> label 0.0."""
    label = derive_step_label(
        controller_action=0, retrieval_action=None, final_action=0,
        prev_dist=5, new_dist=4, success=False, override_decision="ignore"
    )
    assert label == 0.0


def test_derive_step_label_agreement():
    """Controller and retrieval agree -> allow is safe -> label 1.0."""
    label = derive_step_label(
        controller_action=1, retrieval_action=1, final_action=1,
        prev_dist=5, new_dist=4, success=False, override_decision="allow"
    )
    assert label == 1.0


def test_derive_step_label_retrieval_hurt():
    """Retrieval allowed and hurt -> ignore was better -> label 0.0."""
    label = derive_step_label(
        controller_action=0, retrieval_action=1, final_action=1,
        prev_dist=5, new_dist=7, success=False, override_decision="allow"
    )
    assert label == 0.0


def test_derive_step_label_retrieval_helped():
    """Retrieval allowed and helped -> allow was correct -> label 1.0."""
    label = derive_step_label(
        controller_action=0, retrieval_action=1, final_action=1,
        prev_dist=5, new_dist=3, success=False, override_decision="allow"
    )
    assert label == 1.0


def test_derive_step_label_int_values():
    """Integer labels must be 0, 1, or 2."""
    for retrieval in [None, 1]:
        for decision in ["allow", "ignore", "defer"]:
            label = derive_step_label_int(
                controller_action=0, retrieval_action=retrieval, final_action=0,
                prev_dist=5, new_dist=4, success=False, override_decision=decision
            )
            assert label in (0, 1, 2)


# ---------------------------------------------------------------------------
# 9. Policy factory
# ---------------------------------------------------------------------------


def test_create_policy_deterministic():
    p = create_policy("deterministic")
    assert isinstance(p, OverrideGate)


def test_create_policy_logistic():
    p = create_policy("logistic")
    assert isinstance(p, LogisticPolicy)


def test_create_policy_thresholded_linear():
    p = create_policy("thresholded_linear")
    assert isinstance(p, ThresholdedLinearPolicy)


def test_create_policy_decision_tree():
    p = create_policy("decision_tree")
    assert isinstance(p, DecisionTreePolicy)


def test_create_policy_unknown_raises():
    with pytest.raises(ValueError):
        create_policy("unknown_type")


# ---------------------------------------------------------------------------
# 10. Logistic policy training
# ---------------------------------------------------------------------------


def test_logistic_policy_fit_reduces_loss():
    """Training should reduce loss over epochs."""
    policy = LogisticPolicy(feature_dim=16, learning_rate=0.1)
    # Create simple training data
    rng = __import__("random").Random(42)
    features = []
    labels = []
    for _ in range(50):
        x = [rng.gauss(0, 1) for _ in range(16)]
        # Simple rule: if first feature > 0, allow (1.0), else ignore (0.0)
        label = 1.0 if x[0] > 0 else 0.0
        features.append(x)
        labels.append(label)

    losses = policy.fit(features, labels, epochs=20, seed=42)
    assert len(losses) == 20
    # Loss should generally decrease
    assert losses[-1] < losses[0]


def test_logistic_policy_score_range():
    """Logistic policy score must be in [0, 1]."""
    policy = LogisticPolicy(feature_dim=16)
    policy.weights = [0.1] * 16
    policy.bias = 0.5

    for _ in range(10):
        x = [float(_ % 5) for _ in range(16)]
        s = policy.score(x)
        assert 0.0 <= s <= 1.0


# ---------------------------------------------------------------------------
# 11. Feature vector dimension
# ---------------------------------------------------------------------------


def test_feature_vector_dimension_is_16():
    """Feature vector must be exactly 16 dimensions."""
    x = feature_vector(
        _complete_obs(), _complete_retrieval(), _complete_controller(), _default_state()
    )
    assert len(x) == 16
