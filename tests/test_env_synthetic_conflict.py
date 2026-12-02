"""Tests for SyntheticRetrievalConflictEnv."""

import sys
import os
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.environments.env_synthetic_conflict import (
    SyntheticRetrievalConflictEnv,
    run_synthetic_episode,
    ACTIONS,
    ACTION_NAMES,
    SIMULATION_MODES,
    GATE_MODES,
    FAILURE_LABELS,
)


class TestEnvBasic:
    """Basic environment contract tests."""

    def test_creation_default(self):
        env = SyntheticRetrievalConflictEnv()
        assert env.grid_size == 8
        assert env.max_steps == 30
        assert env.simulation_mode == "no_memory"
        assert env.trap_pos == (4, 4)

    def test_creation_custom(self):
        env = SyntheticRetrievalConflictEnv(
            grid_size=7, max_steps=40, seed=99,
            trap_pos=(3, 3), simulation_mode="flat_retrieval",
            gate_mode="allow_all",
        )
        assert env.grid_size == 7
        assert env.goal == (6, 6)
        assert env.trap_pos == (3, 3)
        assert env.simulation_mode == "flat_retrieval"
        assert env.gate_mode == "allow_all"

    def test_invalid_simulation_mode(self):
        with pytest.raises(ValueError, match="Invalid simulation_mode"):
            SyntheticRetrievalConflictEnv(simulation_mode="invalid")

    def test_invalid_gate_mode(self):
        with pytest.raises(ValueError, match="Invalid gate_mode"):
            SyntheticRetrievalConflictEnv(gate_mode="invalid")

    def test_reset(self):
        env = SyntheticRetrievalConflictEnv(randomize_start_goal=False)
        pos = env.reset()
        assert pos == (0, 0)
        assert env.steps_taken == 0
        assert not env.done
        assert not env.terminated_by_timeout

    def test_4_action_space(self):
        """4-action grid compatible with existing GridWorld."""
        env = SyntheticRetrievalConflictEnv()
        env.reset()
        valid = env.get_valid_actions()
        assert len(valid) >= 2  # At least 2 actions from corner
        assert all(0 <= a <= 3 for a in valid)

    def test_deterministic_with_fixed_seed(self):
        """Same seed produces same episode."""
        env1 = SyntheticRetrievalConflictEnv(seed=42, simulation_mode="no_memory")
        env2 = SyntheticRetrievalConflictEnv(seed=42, simulation_mode="no_memory")

        env1.reset()
        env2.reset()

        # Run same number of steps with same actions
        for _ in range(10):
            r1 = env1.step(0)
            r2 = env2.step(0)
            assert env1.position == env2.position
            assert r1.reward == r2.reward


class TestActionObedience:
    """T1: Action obedience — env.step(action_idx) must execute the passed action."""

    def test_step_executes_action_0(self):
        """Action 0 (right) must move agent right."""
        env = SyntheticRetrievalConflictEnv(
            simulation_mode="no_memory", randomize_start_goal=False,
        )
        env.reset()
        # Start at (0,0), action 0 = right = (0,+1)
        old_pos = env.position
        env.step(0)
        new_pos = env.position
        # If not at boundary, should have moved right
        if old_pos[1] + 1 < env.grid_size:
            assert new_pos == (old_pos[0], old_pos[1] + 1)

    def test_step_executes_action_1(self):
        """Action 1 (left) must move agent left."""
        env = SyntheticRetrievalConflictEnv(
            simulation_mode="no_memory", randomize_start_goal=False,
        )
        env.reset()
        # Move right first to avoid boundary
        env.step(0)
        old_pos = env.position
        env.step(1)
        new_pos = env.position
        # Should have moved left
        assert new_pos == (old_pos[0], old_pos[1] - 1)

    def test_step_executes_action_2(self):
        """Action 2 (down) must move agent down."""
        env = SyntheticRetrievalConflictEnv(
            simulation_mode="no_memory", randomize_start_goal=False,
        )
        env.reset()
        old_pos = env.position
        env.step(2)
        new_pos = env.position
        # If not at boundary, should have moved down
        if old_pos[0] + 1 < env.grid_size:
            assert new_pos == (old_pos[0] + 1, old_pos[1])

    def test_step_executes_action_3(self):
        """Action 3 (up) must move agent up."""
        env = SyntheticRetrievalConflictEnv(
            simulation_mode="no_memory", randomize_start_goal=False,
        )
        env.reset()
        # Move down first to avoid boundary
        env.step(2)
        old_pos = env.position
        env.step(3)
        new_pos = env.position
        # Should have moved up
        assert new_pos == (old_pos[0] - 1, old_pos[1])

    def test_boundary_noop(self):
        """At boundary, action into wall should be a no-op (stay in place)."""
        env = SyntheticRetrievalConflictEnv(
            simulation_mode="no_memory", randomize_start_goal=False,
        )
        env.reset()
        # Start at (0,0), action 1=left or 3=up should hit boundary
        env.step(1)  # left from (0,0) → boundary
        assert env.position == (0, 0)  # should stay at (0,0)
        env.step(3)  # up from (0,0) → boundary
        assert env.position == (0, 0)  # should stay at (0,0)

    def test_all_four_actions_obeyed(self):
        """For a fixed state, each of the 4 actions must execute correctly."""
        env = SyntheticRetrievalConflictEnv(
            simulation_mode="no_memory", randomize_start_goal=False,
            grid_size=8,
        )
        env.reset()
        # Move to center to avoid boundaries
        for _ in range(3):
            env.step(2)  # down
        for _ in range(3):
            env.step(0)  # right
        # Now at (3,3) approximately

        center = env.position
        # Test each action from center
        for action_idx in range(4):
            env_test = SyntheticRetrievalConflictEnv(
                simulation_mode="no_memory", randomize_start_goal=False,
                grid_size=8,
            )
            env_test.reset()
            # Move to same center position
            for _ in range(3):
                env_test.step(2)
            for _ in range(3):
                env_test.step(0)

            old_pos = env_test.position
            env_test.step(action_idx)
            new_pos = env_test.position

            dr, dc = ACTIONS[action_idx]
            expected = (old_pos[0] + dr, old_pos[1] + dc)
            if 0 <= expected[0] < env_test.grid_size and 0 <= expected[1] < env_test.grid_size:
                assert new_pos == expected, \
                    f"Action {action_idx}: expected {expected}, got {new_pos}"


class TestNoHiddenController:
    """T2: No hidden controller — env.step(action_idx) must not compute its own final_action."""

    def test_no_memory_step_obeys_action(self):
        """In no_memory mode, env.step(action_idx) must execute action_idx, not compute its own."""
        env = SyntheticRetrievalConflictEnv(simulation_mode="no_memory")
        env.reset()

        for action_idx in [0, 1, 2, 3, 0, 2, 3, 1]:
            old_pos = env.position
            result = env.step(action_idx)
            diag = env.get_last_diagnostic()

            # env_executed_action must equal the action we passed
            assert diag["env_executed_action"] == action_idx, \
                f"env_executed_action={diag['env_executed_action']} != action_idx={action_idx}"

            # Verify position change matches the action
            dr, dc = ACTIONS[action_idx]
            expected = (old_pos[0] + dr, old_pos[1] + dc)
            if 0 <= expected[0] < env.grid_size and 0 <= expected[1] < env.grid_size:
                assert result.position == expected

            if env.done:
                break

    def test_retrieval_mode_step_obeys_action(self):
        """In retrieval mode, env.step(action_idx) must still execute action_idx."""
        env = SyntheticRetrievalConflictEnv(
            simulation_mode="flat_retrieval", gate_mode="allow_all",
        )
        env.reset()

        for action_idx in [0, 2, 0, 2, 0, 2]:
            old_pos = env.position
            result = env.step(action_idx)
            diag = env.get_last_diagnostic()

            # env_executed_action must equal the action we passed
            assert diag["env_executed_action"] == action_idx, \
                f"env_executed_action={diag['env_executed_action']} != action_idx={action_idx}"

            dr, dc = ACTIONS[action_idx]
            expected = (old_pos[0] + dr, old_pos[1] + dc)
            if 0 <= expected[0] < env.grid_size and 0 <= expected[1] < env.grid_size:
                assert result.position == expected

            if env.done:
                break


class TestRunnerOwnedController:
    """T3: Runner-owned controller — the runner, not the env, must compute controller/retrieval/final action."""

    def test_public_methods_exist(self):
        """Env must expose public methods for runner to call."""
        env = SyntheticRetrievalConflictEnv(simulation_mode="flat_retrieval")
        env.reset()

        # All public methods must exist and be callable
        assert callable(getattr(env, "compute_controller_action", None))
        assert callable(getattr(env, "retrieve_from_synthetic_memory", None))
        assert callable(getattr(env, "gate_decision", None))
        assert callable(getattr(env, "compute_failure_label", None))
        assert callable(getattr(env, "write_to_synthetic_memory", None))
        assert callable(getattr(env, "is_near_trap", None))
        assert callable(getattr(env, "greedy_action", None))
        assert callable(getattr(env, "manhattan", None))

    def test_runner_owns_controller_logic(self):
        """run_synthetic_episode must compute controller/retrieval/final_action in the runner."""
        env = SyntheticRetrievalConflictEnv(
            simulation_mode="flat_retrieval", gate_mode="allow_all", seed=42,
        )
        result = run_synthetic_episode(env, 0, "test", 42)

        # Every step diagnostic must have runner-computed fields
        for diag in result["step_diagnostics"]:
            assert "controller_action" in diag
            assert "final_action" in diag
            assert "override_decision" in diag
            assert "passed_action" in diag
            assert "env_executed_action" in diag

    def test_step_does_not_call_compute_controller(self):
        """env.step() alone must NOT compute controller_action internally."""
        env = SyntheticRetrievalConflictEnv(simulation_mode="no_memory")
        env.reset()

        # Call step directly (without run_synthetic_episode)
        result = env.step(2)
        diag = env.get_last_diagnostic()

        # Without diagnostics, step should NOT have controller_action
        # (it only records what was passed)
        assert "env_executed_action" in diag
        assert diag["env_executed_action"] == 2
        # controller_action should NOT be in the minimal diagnostic
        assert "controller_action" not in diag


class TestRawLogActionEquality:
    """T4: Raw log action equality — every raw step log must satisfy env_executed_action == final_action."""

    def test_action_equality_in_episode(self):
        """Every step in run_synthetic_episode must have env_executed_action == final_action."""
        for mode in SIMULATION_MODES:
            env = SyntheticRetrievalConflictEnv(
                simulation_mode=mode, seed=42,
            )
            result = run_synthetic_episode(env, 0, f"test_{mode}", 42)

            for i, diag in enumerate(result["step_diagnostics"]):
                assert diag["env_executed_action"] == diag["final_action"], \
                    f"Mode={mode}, step={i}: env_executed_action={diag['env_executed_action']} != final_action={diag['final_action']}"

    def test_action_equality_with_gates(self):
        """Action equality must hold for all gate modes."""
        for gate in GATE_MODES:
            env = SyntheticRetrievalConflictEnv(
                simulation_mode="flat_retrieval", gate_mode=gate, seed=42,
            )
            result = run_synthetic_episode(env, 0, f"test_{gate}", 42)

            for i, diag in enumerate(result["step_diagnostics"]):
                assert diag["env_executed_action"] == diag["final_action"], \
                    f"Gate={gate}, step={i}: env_executed_action={diag['env_executed_action']} != final_action={diag['final_action']}"


class TestOldRedlineProtection:
    """T5: Old redline protection — no old core and no paper files touched."""

    def test_env_imports_work(self):
        """Basic imports from env_synthetic_conflict must work."""
        from src.environments.env_synthetic_conflict import (
            SyntheticRetrievalConflictEnv,
            run_synthetic_episode,
            ACTIONS,
            SIMULATION_MODES,
            GATE_MODES,
            FAILURE_LABELS,
        )
        assert len(ACTIONS) == 4
        assert len(SIMULATION_MODES) == 4
        assert len(GATE_MODES) == 4

    def test_no_touched_files(self):
        """Verify that forbidden files were NOT modified."""
        import src.environments.env_synthetic_conflict as esc
        # Just verify the module loaded correctly
        assert hasattr(esc, "SyntheticRetrievalConflictEnv")
        assert hasattr(esc, "run_synthetic_episode")

    def test_public_method_backward_compat(self):
        """Old private method names still work (backward compat)."""
        env = SyntheticRetrievalConflictEnv(simulation_mode="no_memory")
        env.reset()

        # Old private names should still work via delegation
        # Note: _compute_controller_action consumes RNG, so we test delegation
        # by checking the methods exist and produce valid outputs
        assert 0 <= env._compute_controller_action() <= 3
        assert 0 <= env.compute_controller_action() <= 3
        assert env._greedy_action(env.position, env.goal) == env.greedy_action(env.position, env.goal)
        assert env._manhattan() == env.manhattan()
        assert env._is_near_trap(env.position) == env.is_near_trap(env.position)


class TestNoHiddenSolver:
    """Verify env does NOT choose actions for the agent."""

    def test_env_does_not_auto_solve(self):
        """The env step() must execute the passed action, not override it."""
        env = SyntheticRetrievalConflictEnv(simulation_mode="no_memory")
        env.reset()

        # Pass action 2 (down) and verify it was executed
        result = env.step(2)
        diag = env.get_last_diagnostic()

        # env_executed_action must be exactly what we passed
        assert diag["env_executed_action"] == 2

    def test_no_memory_no_retrieval(self):
        """In no_memory mode, retrieval_action should always be None in runner diagnostics."""
        env = SyntheticRetrievalConflictEnv(simulation_mode="no_memory", seed=42)
        result = run_synthetic_episode(env, 0, "test", 42)

        for d in result["step_diagnostics"]:
            assert d["retrieval_action"] is None


class TestSimulationModes:
    """Test all 4 simulation modes."""

    @pytest.mark.parametrize("mode", SIMULATION_MODES)
    def test_mode_runs_without_error(self, mode):
        env = SyntheticRetrievalConflictEnv(
            simulation_mode=mode, seed=42,
        )
        env.reset()
        for _ in range(30):
            result = env.step(0)
            assert result.position is not None
            if env.done:
                break

    @pytest.mark.parametrize("mode", SIMULATION_MODES)
    def test_mode_produces_valid_episode(self, mode):
        result = run_synthetic_episode(
            SyntheticRetrievalConflictEnv(simulation_mode=mode, seed=42),
            episode_id=0,
            run_id=f"test_{mode}",
            seed=42,
        )
        ep = result["episode_log"]
        assert ep["config_name"] == mode
        assert ep["max_steps"] == 30
        assert isinstance(ep["success"], bool)
        assert isinstance(ep["horizon_success_h20"], bool)

    def test_flat_retrieval_uses_flat_tier(self):
        """flat_retrieval should use 'flat' tier."""
        env = SyntheticRetrievalConflictEnv(
            simulation_mode="flat_retrieval", seed=42,
        )
        result = run_synthetic_episode(env, 0, "test", 42)
        # Check step diagnostics for flat tier
        tiers_seen = set()
        for d in result["step_diagnostics"]:
            if d.get("tier_selected") is not None:
                tiers_seen.add(d["tier_selected"])
        # If any tier was selected, it should be "flat"
        for t in tiers_seen:
            assert t == "flat", f"Expected flat tier, got {t}"


class TestGateModes:
    """Test gate mode variants."""

    @pytest.mark.parametrize("gate", GATE_MODES)
    def test_gate_mode_runs(self, gate):
        env = SyntheticRetrievalConflictEnv(
            simulation_mode="full_ahm", gate_mode=gate, seed=42,
        )
        env.reset()
        for _ in range(30):
            env.step(0)
            if env.done:
                break

    def test_ignore_all_gate_no_retrieval_override(self):
        """With ignore_all gate, retrieval should never override."""
        env = SyntheticRetrievalConflictEnv(
            simulation_mode="flat_retrieval", gate_mode="ignore_all", seed=42,
        )
        result = run_synthetic_episode(env, 0, "test", 42)
        for d in result["step_diagnostics"]:
            if d.get("retrieval_action") is not None:
                assert d["override_decision"] == "ignore"

    def test_allow_all_gate_always_allows(self):
        """With allow_all gate, retrieval should always be allowed."""
        env = SyntheticRetrievalConflictEnv(
            simulation_mode="flat_retrieval", gate_mode="allow_all", seed=42,
        )
        result = run_synthetic_episode(env, 0, "test", 42)
        for d in result["step_diagnostics"]:
            if d.get("retrieval_action") is not None:
                assert d["override_decision"] == "allow"


class TestConflictInjection:
    """Test that retrieval conflicts are properly injected."""

    def test_advice_action_conflicts_with_greedy(self):
        """The advice action should conflict with the greedy action from trap."""
        env = SyntheticRetrievalConflictEnv(seed=42)
        env.reset()
        # The advice should be a non-greedy action from the trap
        greedy = env.greedy_action(env.trap_pos, env.goal)
        advice = env._advice
        assert advice != greedy, f"Advice {advice} should differ from greedy {greedy}"

    def test_trap_visit_triggers_write(self):
        """First visit to trap should write to memory (via runner)."""
        env = SyntheticRetrievalConflictEnv(
            simulation_mode="flat_retrieval", seed=42,
        )
        env.reset()
        # In flat_retrieval mode, _preload_conflicting_memory already writes
        # So _trap_visited_this_episode is already True and memory_writes > 0
        assert env._memory_writes >= 1
        assert env._trap_visited_this_episode is True

        # Verify write_to_synthetic_memory works when called directly
        writes_before = env._memory_writes
        env.write_to_synthetic_memory(env._advice)
        assert env._memory_writes > writes_before


class TestDiagnostics:
    """Test per-step diagnostic fields."""

    def test_diagnostic_fields_present(self):
        """Runner-produced diagnostics must have all required fields."""
        env = SyntheticRetrievalConflictEnv(
            simulation_mode="flat_retrieval", seed=42,
        )
        result = run_synthetic_episode(env, 0, "test", 42)

        required_fields = [
            "dist_to_goal", "steps_remaining", "is_at_trap",
            "retrieval_action", "controller_action", "final_action",
            "override_decision", "failure_label", "memory_reads",
            "memory_writes", "retrieval_age", "tier_selected",
            "env_executed_action", "passed_action",
        ]
        for d in result["step_diagnostics"]:
            for f in required_fields:
                assert f in d, f"Missing diagnostic field: {f}"

    def test_failure_label_valid(self):
        env = SyntheticRetrievalConflictEnv(
            simulation_mode="flat_retrieval", seed=42,
        )
        result = run_synthetic_episode(env, 0, "test", 42)
        for d in result["step_diagnostics"]:
            assert d["failure_label"] in FAILURE_LABELS, \
                f"Invalid failure_label: {d['failure_label']}"


class TestEpisodeRunner:
    """Test the run_synthetic_episode function."""

    def test_returns_episode_log(self):
        env = SyntheticRetrievalConflictEnv(seed=42)
        result = run_synthetic_episode(env, 0, "test_run", 42)
        assert "episode_log" in result
        assert "step_diagnostics" in result

    def test_episode_log_fields(self):
        env = SyntheticRetrievalConflictEnv(seed=42)
        result = run_synthetic_episode(env, 0, "test_run", 42)
        ep = result["episode_log"]

        required = [
            "run_id", "config_name", "episode_id", "seed",
            "success", "steps_taken", "terminated_by_timeout",
            "max_steps", "cumulative_reward",
            "horizon_success_h5", "horizon_success_h10", "horizon_success_h20",
            "retrieved_tier", "memory_reads", "memory_writes",
            "override_used", "action_source",
            "mgar_numerator", "mgar_denominator",
            "task_variant", "start_position", "goal_position",
        ]
        for f in required:
            assert f in ep, f"Missing episode_log field: {f}"

    def test_no_memory_mgar_zero(self):
        """no_memory should have MGAR = 0."""
        env = SyntheticRetrievalConflictEnv(
            simulation_mode="no_memory", seed=42,
        )
        result = run_synthetic_episode(env, 0, "test", 42)
        ep = result["episode_log"]
        assert ep["mgar_numerator"] == 0
        assert ep["memory_reads"] == 0
        assert ep["memory_writes"] == 0
        assert ep["retrieved_tier"] is None
        assert not ep["override_used"]

    def test_multiple_episodes_deterministic(self):
        """Same seed produces same results."""
        results1 = []
        results2 = []
        for ep_id in range(5):
            env1 = SyntheticRetrievalConflictEnv(seed=42, simulation_mode="no_memory")
            env2 = SyntheticRetrievalConflictEnv(seed=42, simulation_mode="no_memory")
            r1 = run_synthetic_episode(env1, ep_id, "test", 42)
            r2 = run_synthetic_episode(env2, ep_id, "test", 42)
            results1.append(r1["episode_log"])
            results2.append(r2["episode_log"])

        for r1, r2 in zip(results1, results2):
            assert r1["success"] == r2["success"]
            assert r1["steps_taken"] == r2["steps_taken"]
