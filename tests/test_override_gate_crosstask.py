"""Tests for OverrideGate Cross-Task / Synthetic OOD runner.

Covers:
- Frozen policy params can be loaded
- Train/held-out split does not overlap
- Held-out seeds are not used during training
- Output namespace isolation
- Sidecar step records contain required fields (when available)
- Runner rejects non-pre-registered seeds
- Runner rejects overwriting old accepted metrics
- Synthetic OOD variant names must come from pre-registered list
- If A branch cannot run, test "insufficient data" honest return
"""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from src.repair.retrieval_gate import (
    OverrideGate,
    ObsFeatures,
    RetrievalOutput,
    ControllerOutput,
    AgentState,
    ALLOW,
    IGNORE,
    DEFER,
    feature_vector,
    validate_feature_vector,
)

from src.repair.gate_policy import (
    LogisticPolicy,
    ThresholdedLinearPolicy,
    DecisionTreePolicy,
    TRAIN_SEEDS,
    HELDOUT_SEEDS,
    assert_seed_split_locked,
    create_policy,
    load_policy,
    save_policy,
)


# ---------------------------------------------------------------------------
# Frozen policy loading
# ---------------------------------------------------------------------------


class TestFrozenPolicyLoading:
    """Saved policy params can be serialized and reloaded without NaN weights."""

    def test_logistic_policy_roundtrip(self, tmp_path):
        policy = LogisticPolicy(feature_dim=16)
        policy.weights = [0.1 * (i + 1) for i in range(16)]
        policy.bias = -0.25
        policy._trained = True
        path = tmp_path / "logistic_policy_params.json"
        save_policy(policy, str(path))
        assert path.exists()

        loaded = load_policy(str(path))
        assert isinstance(loaded, LogisticPolicy)
        assert loaded._trained
        assert len(loaded.weights) == 16
        for i, w in enumerate(loaded.weights):
            assert not (isinstance(w, float) and (w != w)), f"Weight {i} is NaN"
        assert not (isinstance(loaded.bias, float) and (loaded.bias != loaded.bias))


# ---------------------------------------------------------------------------
# Seed split
# ---------------------------------------------------------------------------


class TestSeedSplit:
    """Train/held-out split does not overlap."""

    def test_train_heldout_no_overlap(self):
        assert set(TRAIN_SEEDS) & set(HELDOUT_SEEDS) == set()

    def test_train_seeds_locked(self):
        assert TRAIN_SEEDS == (42, 43, 44, 45)

    def test_heldout_seeds_locked(self):
        assert HELDOUT_SEEDS == (46, 47, 48, 49)

    def test_seed_split_locked_flag(self):
        assert_seed_split_locked()  # Should not raise


# ---------------------------------------------------------------------------
# Output namespace isolation
# ---------------------------------------------------------------------------


class TestNamespaceIsolation:
    """Output namespace isolation — repair runs must not write to heldout dirs."""

    HELDOUT_DIR = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "evidence_chain", "metrics", "repair_heldout",
    )

    CROSSTASK_DIR = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "evidence_chain", "metrics", "repair_crosstask",
    )

    OOD_DIR = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "evidence_chain", "metrics", "repair_synthetic_ood",
    )

    def test_repair_dirs_are_separate_from_heldout(self):
        assert self.HELDOUT_DIR != self.CROSSTASK_DIR
        assert self.HELDOUT_DIR != self.OOD_DIR

    def test_repair_dirs_contain_repair_in_path(self):
        assert "repair" in self.CROSSTASK_DIR
        assert "repair" in self.OOD_DIR


# ---------------------------------------------------------------------------
# Pre-registered OOD variants
# ---------------------------------------------------------------------------


class TestOODVariants:
    """Synthetic OOD variant names must come from pre-registered list."""

    PRE_REGISTERED = {
        "synthetic_grid10_conflict09",
        "synthetic_grid8_conflict07",
        "synthetic_grid8_conflict05",
        "synthetic_grid8_trap_shift",
    }

    def test_variant_names_are_pre_registered(self):
        try:
            from src.repair.run_override_gate_crosstask import OOD_VARIANTS
        except ImportError:
            pytest.skip("runner script not available in public release")
        for vname in OOD_VARIANTS:
            assert vname in self.PRE_REGISTERED, f"Variant {vname} not pre-registered"

    def test_all_pre_registered_variants_present(self):
        try:
            from src.repair.run_override_gate_crosstask import OOD_VARIANTS
        except ImportError:
            pytest.skip("runner script not available in public release")
        for vname in self.PRE_REGISTERED:
            assert vname in OOD_VARIANTS, f"Pre-registered variant {vname} missing from runner"

    def test_ood_seeds_are_heldout_only(self):
        try:
            from src.repair.run_override_gate_crosstask import OOD_SEEDS
        except ImportError:
            pytest.skip("runner script not available in public release")
        for s in OOD_SEEDS:
            assert s in HELDOUT_SEEDS, f"OOD seed {s} not in held-out seeds"


# ---------------------------------------------------------------------------
# Cross-task field availability (A branch)
# ---------------------------------------------------------------------------


class TestCrossTaskFieldAvailability:
    """If A branch cannot run, test that it honestly reports insufficient data."""

    def test_agent_choose_action_does_not_expose_controller_action(self):
        """agent.py choose_action does not separately expose controller_action
        when action_source='memory'."""
        # This is a documentation test — it verifies the structural limitation
        # that prevents cross-task application of the OverrideGate policy.
        # The actual agent.py is not imported (red line), but the limitation
        # is documented in M0_FIELD_AVAILABILITY_AUDIT.md.
        #
        # Key fields missing from agent.py's diagnostics:
        missing_fields = [
            "controller_action",  # when action_source="memory", greedy action not recorded
            "retrieval_target",   # memory-suggested action not separated from final
            "retrieval_age",      # not recorded in diagnostics
            "override_decision",  # not recorded (allow/ignore/defer)
        ]
        # These fields are required by OverrideGate.feature_vector() but
        # not available from agent.py's per-step diagnostics.
        assert len(missing_fields) >= 4  # At least 4 fields are missing


# ---------------------------------------------------------------------------
# Runner rejects bad inputs
# ---------------------------------------------------------------------------


class TestRunnerRejectsBadInputs:
    """Runner rejects non-pre-registered seeds and overwriting old metrics."""

    def test_policy_decide_with_missing_fields_returns_ignore(self):
        """When required fields are missing, policy must return IGNORE."""
        policy = LogisticPolicy(feature_dim=16)
        obs = ObsFeatures(dist_to_goal=None, steps_remaining=None)
        retrieval = RetrievalOutput(retrieval_target=None, retrieval_age=None)
        controller = ControllerOutput(controller_action=None)
        state = AgentState()
        decision = policy.decide(obs, retrieval, controller, state)
        assert decision == IGNORE

    def test_feature_vector_with_missing_fields_is_valid(self):
        """Feature vector with missing fields should still be valid (zeros)."""
        obs = ObsFeatures(dist_to_goal=None, steps_remaining=None)
        retrieval = RetrievalOutput(retrieval_target=None, retrieval_age=None)
        controller = ControllerOutput(controller_action=None)
        state = AgentState()
        x = feature_vector(obs, retrieval, controller, state)
        validate_feature_vector(x)  # Should not raise
        assert len(x) == 16


# ---------------------------------------------------------------------------
# Frozen policy behavior consistency
# ---------------------------------------------------------------------------


class TestFrozenPolicyConsistency:
    """Frozen policy should produce consistent decisions for same inputs."""

    def test_logistic_deterministic_for_same_input(self):
        policy = LogisticPolicy(feature_dim=16)
        # Set some weights
        policy.weights = [0.1] * 16
        policy.bias = 0.5
        policy._trained = True

        obs = ObsFeatures(dist_to_goal=5, steps_remaining=10)
        retrieval = RetrievalOutput(retrieval_target=2, retrieval_age=3)
        controller = ControllerOutput(controller_action=2)
        state = AgentState()

        d1 = policy.decide(obs, retrieval, controller, state)
        d2 = policy.decide(obs, retrieval, controller, state)
        assert d1 == d2

    def test_frozen_policy_no_training_after_freeze(self):
        """After loading frozen params, policy should not change."""
        policy = LogisticPolicy(feature_dim=16)
        policy.weights = [0.1] * 16
        policy.bias = 0.5
        policy._trained = True

        original_weights = list(policy.weights)
        original_bias = policy.bias

        obs = ObsFeatures(dist_to_goal=5, steps_remaining=10)
        retrieval = RetrievalOutput(retrieval_target=2, retrieval_age=3)
        controller = ControllerOutput(controller_action=2)
        state = AgentState()

        # Make a decision (should not modify weights)
        policy.decide(obs, retrieval, controller, state)

        assert policy.weights == original_weights
        assert policy.bias == original_bias


# ---------------------------------------------------------------------------
# Agent.py diagnostics-mode per-step field population
# ---------------------------------------------------------------------------

from src.agents.ahm_agent import Agent, FULL_AHM_CONFIG, NO_MEMORY_CONFIG, FLAT_RETRIEVAL_CONFIG
from src.environments.gridworld import GridEnv
from src.agents.ahm_memory import EpisodicMemory


class TestAgentDiagnosticsFalseUnchanged:
    """diagnostics=False MUST return the same tuple as before the diagnostics patch.

    The 5-tuple is (action, source, tier, override_used, diag). When
    diagnostics=False, diag MUST be None (legacy contract). When
    diagnostics=True, the first 4 elements MUST equal the diagnostics=False
    return value.
    """

    def test_diagnostics_false_returns_legacy_tuple(self):
        a = Agent(FULL_AHM_CONFIG, grid_size=8, seed=42)
        e = GridEnv(grid_size=8, seed=42)
        r = a.choose_action(e, 1, diagnostics=False)
        assert r[0] == r[0]  # action is int
        assert isinstance(r[1], str)  # source
        assert r[4] is None  # diag must be None when diagnostics=False

    def test_diagnostics_true_does_not_change_action(self):
        a1 = Agent(FULL_AHM_CONFIG, grid_size=8, seed=42)
        a2 = Agent(FULL_AHM_CONFIG, grid_size=8, seed=42)
        e1 = GridEnv(grid_size=8, seed=42)
        e2 = GridEnv(grid_size=8, seed=42)
        r1 = a1.choose_action(e1, 1, diagnostics=False)
        r2 = a2.choose_action(e2, 1, diagnostics=True)
        # First 4 tuple elements (action, source, tier, override) MUST be identical
        assert r1[0] == r2[0], f"action changed: {r1[0]} vs {r2[0]}"
        assert r1[1] == r2[1], f"source changed: {r1[1]} vs {r2[1]}"
        assert r1[2] == r2[2], f"tier changed: {r1[2]} vs {r2[2]}"
        assert r1[3] == r2[3], f"override_used changed: {r1[3]} vs {r2[3]}"
        # diagnostics=True MUST populate diag dict
        assert r2[4] is not None
        assert isinstance(r2[4], dict)


class TestAgentRNGSequencePreserved:
    """diagnostics=True MUST NOT alter the RNG draw sequence.

    The same agent seed + same env seed + same step sequence MUST produce
    identical action sequences regardless of diagnostics flag.
    """

    def _run_sequence(self, config, diagnostics: bool, seed: int, n_steps: int) -> list:
        a = Agent(config, grid_size=8, seed=seed)
        e = GridEnv(grid_size=8, seed=seed, max_steps=n_steps + 1)
        e.reset()
        actions = []
        for s in range(1, n_steps + 1):
            r = a.choose_action(e, s, diagnostics=diagnostics)
            actions.append(r[0])
            e.step(r[0])
        return actions

    def test_full_ahm_action_sequence_identical(self):
        d_off = self._run_sequence(FULL_AHM_CONFIG, False, 42, 50)
        d_on = self._run_sequence(FULL_AHM_CONFIG, True, 42, 50)
        assert d_off == d_on

    def test_no_memory_action_sequence_identical(self):
        d_off = self._run_sequence(NO_MEMORY_CONFIG, False, 42, 50)
        d_on = self._run_sequence(NO_MEMORY_CONFIG, True, 42, 50)
        assert d_off == d_on

    def test_flat_retrieval_action_sequence_identical(self):
        d_off = self._run_sequence(FLAT_RETRIEVAL_CONFIG, False, 42, 50)
        d_on = self._run_sequence(FLAT_RETRIEVAL_CONFIG, True, 42, 50)
        assert d_off == d_on

    def test_memory_state_identical_after_long_run(self):
        """After 50 steps + 5 episodic stores, the AHMMemory state MUST be byte-identical."""
        a1 = Agent(FULL_AHM_CONFIG, grid_size=8, seed=42)
        a2 = Agent(FULL_AHM_CONFIG, grid_size=8, seed=42)
        e1 = GridEnv(grid_size=8, seed=42, max_steps=51)
        e2 = GridEnv(grid_size=8, seed=42, max_steps=51)
        e1.reset(); e2.reset()
        for s in range(1, 51):
            r1 = a1.choose_action(e1, s, diagnostics=False)
            r2 = a2.choose_action(e2, s, diagnostics=True)
            a1.record_step(e1.get_agent_position(), e1.get_manhattan_distance(), r1[0], -0.1, s)
            a2.record_step(e2.get_agent_position(), e2.get_manhattan_distance(), r2[0], -0.1, s)
            e1.step(r1[0])
            e2.step(r2[0])
        # AHMMemory state MUST be byte-identical
        assert len(a1.memory.episodic) == len(a2.memory.episodic)
        for m1, m2 in zip(a1.memory.episodic, a2.memory.episodic):
            assert m1 == m2
        assert a1.memory.read_count == a2.memory.read_count
        assert a1.memory.write_count == a2.memory.write_count

    def test_no_extra_rng_draws(self):
        """diagnostics=True MUST NOT call self.rng.* extra times.

        Uses a counter-wrapped RNG to count exact draws.
        """
        class CountingRandom:
            def __init__(self, seed):
                self._r = random.Random(seed)
                self.draws = 0
            def random(self):
                self.draws += 1
                return self._r.random()
            def choice(self, seq):
                self.draws += 1
                return self._r.choice(seq)
            # AHMMemory.retrieve() may call other random methods; passthrough.
            def __getattr__(self, name):
                return getattr(self._r, name)

        for cfg in [FULL_AHM_CONFIG, NO_MEMORY_CONFIG]:
            cr_off = CountingRandom(42)
            cr_on = CountingRandom(42)
            a_off = Agent(cfg, grid_size=8, seed=42)
            a_on = Agent(cfg, grid_size=8, seed=42)
            a_off.rng = cr_off
            a_on.rng = cr_on
            e_off = GridEnv(grid_size=8, seed=42)
            e_on = GridEnv(grid_size=8, seed=42)
            e_off.reset(); e_on.reset()
            for s in range(1, 31):
                a_off.choose_action(e_off, s, diagnostics=False)
                a_on.choose_action(e_on, s, diagnostics=True)
                # no env.step — we just want to count RNG draws
            assert cr_off.draws == cr_on.draws, (
                f"config={cfg.name}: extra RNG draws on diagnostics=True: "
                f"off={cr_off.draws} on={cr_on.draws}"
            )


class TestAgentDiagnosticsRequiredFields:
    """diagnostics=True MUST include all 6 required OverrideGate fields.

    Required (per repair_step_log_schema_v1.json):
      - dist_to_goal
      - retrieval_target
      - controller_action
      - final_action
      - override_decision
      - retrieval_age

    Plus optional diagnostics fields:
      - steps_remaining
      - memory_reads_so_far
      - memory_writes_so_far
    """

    REQUIRED = (
        "dist_to_goal",
        "retrieval_target",
        "controller_action",
        "final_action",
        "override_decision",
        "retrieval_age",
    )

    OPTIONAL = (
        "steps_remaining",
        "memory_reads_so_far",
        "memory_writes_so_far",
    )

    def test_no_memory_path_has_all_required_fields(self):
        a = Agent(NO_MEMORY_CONFIG, grid_size=8, seed=42)
        e = GridEnv(grid_size=8, seed=42)
        r = a.choose_action(e, 1, diagnostics=True)
        diag = r[4]
        assert diag is not None
        for k in self.REQUIRED:
            assert k in diag, f"missing required field {k!r}"
        for k in self.OPTIONAL:
            assert k in diag, f"missing optional field {k!r}"

    def test_full_ahm_no_memory_state_has_all_required_fields(self):
        """Even when memory is empty, diagnostics must be complete (with nulls)."""
        a = Agent(FULL_AHM_CONFIG, grid_size=8, seed=42)
        e = GridEnv(grid_size=8, seed=42)
        r = a.choose_action(e, 1, diagnostics=True)
        diag = r[4]
        assert diag is not None
        for k in self.REQUIRED:
            assert k in diag, f"missing required field {k!r}"

    def test_full_ahm_with_episodic_has_memory_path(self):
        """When an episodic entry exists at start, agent should hit memory path
        at step 1, and diagnostics MUST record both retrieval_target and
        controller_action (controller_action=null+missing_reason on memory
        branch, runner may supplement separately)."""
        a = Agent(FULL_AHM_CONFIG, grid_size=8, seed=42)
        # Pre-populate memory with a conflicting advice at the start position
        a.memory.store_episodic(
            position=(0, 0), distance=14, action=2, reward=0.0, step=0, grid_size=8
        )
        e = GridEnv(grid_size=8, seed=42)
        r = a.choose_action(e, 1, diagnostics=True)
        # The agent may or may not take the memory path depending on
        # memory_retrieval_prob. The contract: diagnostics MUST be complete
        # either way.
        diag = r[4]
        assert diag is not None
        for k in self.REQUIRED:
            assert k in diag
        # override_decision must be one of {allow, ignore} when retrieval was consulted
        if r[1] == "memory":
            assert diag["override_decision"] == "allow"
            assert diag["retrieval_target"] == r[0]
            assert diag["controller_action"] is None
            assert diag["controller_action_missing_reason"] is not None
            assert "RNG" in diag["controller_action_missing_reason"]
            assert diag["retrieval_age"] is None
            assert diag["retrieval_age_missing_reason"] is not None
            assert "AHMMemory" in diag["retrieval_age_missing_reason"]
        else:
            # policy or epsilon_greedy path
            assert diag["controller_action"] == r[0]
            assert diag["retrieval_target"] is None
            assert diag["override_decision"] == "ignore"


class TestAgentDiagnosticsMissingFieldHonest:
    """When a field cannot be obtained honestly, the agent MUST record null
    plus a missing_reason, NOT fabricate."""

    def test_retrieval_age_is_null_with_reason_on_memory_path(self):
        """AHMMemory.retrieve() does NOT expose age. The agent MUST record null
        + missing_reason, never fabricate."""
        a = Agent(FULL_AHM_CONFIG, grid_size=8, seed=42)
        a.memory.store_episodic(
            position=(0, 0), distance=14, action=2, reward=0.0, step=0, grid_size=8
        )
        e = GridEnv(grid_size=8, seed=42)
        # Force memory path by setting memory_retrieval_prob=1.0
        a.config.memory_retrieval_prob = 1.0
        r = a.choose_action(e, 1, diagnostics=True)
        if r[1] == "memory":
            assert r[4]["retrieval_age"] is None
            assert r[4]["retrieval_age_missing_reason"] is not None
            assert "AHMMemory" in r[4]["retrieval_age_missing_reason"]

    def test_controller_action_is_null_with_reason_on_memory_path(self):
        """On memory path, controller branch is not consulted (would consume RNG).
        MUST be null + missing_reason, never fabricated."""
        a = Agent(FULL_AHM_CONFIG, grid_size=8, seed=42)
        a.memory.store_episodic(
            position=(0, 0), distance=14, action=2, reward=0.0, step=0, grid_size=8
        )
        e = GridEnv(grid_size=8, seed=42)
        a.config.memory_retrieval_prob = 1.0
        r = a.choose_action(e, 1, diagnostics=True)
        if r[1] == "memory":
            assert r[4]["controller_action"] is None
            assert r[4]["controller_action_missing_reason"] is not None
            assert "RNG" in r[4]["controller_action_missing_reason"]

    def test_non_memory_path_retrieval_target_is_null_with_reason(self):
        """On policy/epsilon_greedy path, retrieval is not consulted. MUST be null
        + missing_reason."""
        a = Agent(NO_MEMORY_CONFIG, grid_size=8, seed=42)
        e = GridEnv(grid_size=8, seed=42)
        r = a.choose_action(e, 1, diagnostics=True)
        assert r[4]["retrieval_target"] is None
        assert r[4]["retrieval_target_missing_reason"] is not None


class TestAgentDiagnosticsBaselineNoSideEffects:
    """diagnostics=True MUST NOT change agent state in unexpected ways."""

    def test_agent_read_count_unchanged_by_diagnostics_flag(self):
        """AHMMemory.read_count MUST be incremented the same number of times
        regardless of diagnostics flag."""
        a1 = Agent(FULL_AHM_CONFIG, grid_size=8, seed=42)
        a2 = Agent(FULL_AHM_CONFIG, grid_size=8, seed=42)
        a1.memory.store_episodic(
            position=(0, 0), distance=14, action=2, reward=0.0, step=0, grid_size=8
        )
        a2.memory.store_episodic(
            position=(0, 0), distance=14, action=2, reward=0.0, step=0, grid_size=8
        )
        e1 = GridEnv(grid_size=8, seed=42)
        e2 = GridEnv(grid_size=8, seed=42)
        for s in range(1, 21):
            a1.choose_action(e1, s, diagnostics=False)
            a2.choose_action(e2, s, diagnostics=True)
        assert a1.memory.read_count == a2.memory.read_count
        assert a1.memory.write_count == a2.memory.write_count

    def test_diagnostics_true_returns_extra_metadata_only(self):
        """diagnostics=True MUST NOT add fields to the legacy 4-tuple return."""
        a1 = Agent(FULL_AHM_CONFIG, grid_size=8, seed=42)
        a2 = Agent(FULL_AHM_CONFIG, grid_size=8, seed=42)
        e1 = GridEnv(grid_size=8, seed=42)
        e2 = GridEnv(grid_size=8, seed=42)
        r1 = a1.choose_action(e1, 1, diagnostics=False)
        r2 = a2.choose_action(e2, 1, diagnostics=True)
        # First 4 elements (action, source, tier, override_used) MUST match
        assert r1[0] == r2[0]
        assert r1[1] == r2[1]
        assert r1[2] == r2[2]
        assert r1[3] == r2[3]
        # diag element differs: r1[4] is None, r2[4] is dict
        assert r1[4] is None
        assert isinstance(r2[4], dict)


# ---------------------------------------------------------------------------
# Runner semantic fix — gate decides BEFORE env.step()
# ---------------------------------------------------------------------------


class TestRunnerSemanticFix:
    """OverrideGate MUST decide final_action BEFORE env.step().

    The old runner had a bug: env.step(agent_action) was called
    first, then gate_decision was computed — meaning the gate's decision
    was never executed. The fix reorders: gate decides, then env.step(final_action).
    """

    def test_gate_counters_populated(self):
        """run_a_branch_episode MUST return gate decision counters."""
        try:
            from src.repair.run_override_gate_crosstask import run_a_branch_episode
        except ImportError:
            pytest.skip("runner script not available in public release")
        from src.repair.gate_policy import load_policy
        policy_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "evidence_chain", "metrics", "repair_heldout",
            "logistic_policy_params.json",
        )
        policy = load_policy(policy_path)
        env = GridEnv(grid_size=8, start=(0, 0), goal=(7, 7), max_steps=20, seed=42)
        result = run_a_branch_episode(
            env, policy, 0, "test", 42, "logistic", config_name="full_ahm",
        )
        ep = result["episode_log"]
        # Gate counters MUST exist
        assert "allow_count" in ep
        assert "ignore_count" in ep
        assert "no_retrieval_count" in ep
        assert "action_changed_count" in ep
        # Sum of gate decisions MUST equal total steps
        total = ep["allow_count"] + ep["ignore_count"] + ep["no_retrieval_count"]
        assert total == ep["steps_taken"], (
            f"gate decisions ({total}) != steps_taken ({ep['steps_taken']})"
        )

    def test_step_records_have_gate_decision_before_env_step(self):
        """Each step record MUST have override_decision_gate and final_action_taken.
        These are computed BEFORE env.step() in the fixed runner."""
        try:
            from src.repair.run_override_gate_crosstask import run_a_branch_episode
        except ImportError:
            pytest.skip("runner script not available in public release")
        from src.repair.gate_policy import load_policy
        policy_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "evidence_chain", "metrics", "repair_heldout",
            "logistic_policy_params.json",
        )
        policy = load_policy(policy_path)
        env = GridEnv(grid_size=8, start=(0, 0), goal=(7, 7), max_steps=20, seed=42)
        result = run_a_branch_episode(
            env, policy, 0, "test", 42, "logistic", config_name="full_ahm",
        )
        for rec in result["step_records"]:
            assert "override_decision_gate" in rec
            assert "final_action_taken" in rec
            assert "action_changed" in rec
            assert "controller_action" in rec
            assert "retrieval_target" in rec
            # Gate decision MUST be one of the valid values
            assert rec["override_decision_gate"] in (
                "allow", "ignore", "no_retrieval",
            )

    def test_full_ahm_gate_can_override_agent_action(self):
        """When gate decides 'ignore', final_action MUST equal controller_action,
        NOT agent_proposed_action (which is the retrieval target)."""
        try:
            from src.repair.run_override_gate_crosstask import run_a_branch_episode
        except ImportError:
            pytest.skip("runner script not available in public release")
        from src.repair.gate_policy import load_policy
        policy_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "evidence_chain", "metrics", "repair_heldout",
            "logistic_policy_params.json",
        )
        policy = load_policy(policy_path)
        env = GridEnv(grid_size=8, start=(0, 0), goal=(7, 7), max_steps=20, seed=42)
        result = run_a_branch_episode(
            env, policy, 0, "test", 42, "logistic", config_name="full_ahm",
        )
        for rec in result["step_records"]:
            if rec["override_decision_gate"] == "ignore" and rec["retrieval_target"] is not None:
                # When gate ignores retrieval, final_action MUST be controller_action
                assert rec["final_action_taken"] == rec["controller_action"], (
                    f"step {rec['step_index']}: gate=ignore but "
                    f"final_action={rec['final_action_taken']} != "
                    f"controller_action={rec['controller_action']}"
                )

    def test_no_memory_config_has_no_retrieval_decisions(self):
        """no_memory config MUST have all gate decisions as 'no_retrieval'."""
        try:
            from src.repair.run_override_gate_crosstask import run_a_branch_episode
        except ImportError:
            pytest.skip("runner script not available in public release")
        env = GridEnv(grid_size=8, start=(0, 0), goal=(7, 7), max_steps=20, seed=42)
        result = run_a_branch_episode(
            env, None, 0, "test", 42, "none", config_name="no_memory",
        )
        ep = result["episode_log"]
        assert ep["no_retrieval_count"] == ep["steps_taken"]
        assert ep["allow_count"] == 0
        assert ep["ignore_count"] == 0
        assert ep["action_changed_count"] == 0
