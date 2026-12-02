"""Learned gate policy for automatic retrieval control.

Implements learned policies that replace manual k-sweep with automatic
per-step gating decisions. Two policy families:

1. Deterministic baseline gate (inherited from OverrideGate)
2. Logistic / thresholded-linear policy (learned on train seeds)

Optional fallback:
3. Shallow decision tree (≤5 depth)

Policy training uses ONLY train seeds [42,43,44,45].
Held-out seeds [46,47,48,49] are evaluated ONLY after policy freeze.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

try:
    from .retrieval_gate import (
        OverrideGate,
        OverrideDecision,
        ObsFeatures,
        RetrievalOutput,
        ControllerOutput,
        AgentState,
        ALLOW,
        IGNORE,
        DEFER,
        STEPS_REMAINING_FLOOR,
        NEAR_GOAL_DISTANCE,
        RETRIEVAL_AGE_STALE,
        feature_vector,
        validate_feature_vector,
        step_decision_record,
    )
except ImportError:
    from retrieval_gate import (
        OverrideGate,
        OverrideDecision,
        ObsFeatures,
        RetrievalOutput,
        ControllerOutput,
        AgentState,
        ALLOW,
        IGNORE,
        DEFER,
        STEPS_REMAINING_FLOOR,
        NEAR_GOAL_DISTANCE,
        RETRIEVAL_AGE_STALE,
        feature_vector,
        validate_feature_vector,
        step_decision_record,
    )


# ---------------------------------------------------------------------------
# Seed split lock — MUST NOT be modified after policy training
# ---------------------------------------------------------------------------

TRAIN_SEEDS: tuple[int, ...] = (42, 43, 44, 45)
HELDOUT_SEEDS: tuple[int, ...] = (46, 47, 48, 49)
ALL_SEEDS: tuple[int, ...] = TRAIN_SEEDS + HELDOUT_SEEDS

SEED_SPLIT_LOCKED: bool = True


def assert_seed_split_locked() -> None:
    """Raise if the seed split has been tampered with."""
    if not SEED_SPLIT_LOCKED:
        raise RuntimeError("Seed split is not locked!")
    if set(TRAIN_SEEDS) & set(HELDOUT_SEEDS):
        raise RuntimeError(
            f"Train and held-out seeds overlap: "
            f"train={TRAIN_SEEDS}, heldout={HELDOUT_SEEDS}"
        )


# ---------------------------------------------------------------------------
# Policy types
# ---------------------------------------------------------------------------

PolicyType = Literal["deterministic", "logistic", "thresholded_linear", "decision_tree"]


# ---------------------------------------------------------------------------
# Logistic Policy
# ---------------------------------------------------------------------------


class LogisticPolicy:
    """Logistic regression policy for OverrideGate.

    Learns a weight vector w and bias b such that:
        score = sigmoid(w . x + b)
        if score >= tau_allow -> "allow"
        elif score < tau_ignore -> "ignore"
        else -> "defer"

    Training uses gradient descent on cross-entropy loss with
    per-step labels derived from episode outcomes.
    """

    def __init__(
        self,
        feature_dim: int = 16,
        learning_rate: float = 0.01,
        tau_allow: float = 0.6,
        tau_ignore: float = 0.3,
        l2_reg: float = 0.001,
    ) -> None:
        self.feature_dim = feature_dim
        self.learning_rate = learning_rate
        self.tau_allow = tau_allow
        self.tau_ignore = tau_ignore
        self.l2_reg = l2_reg

        # Initialize weights
        self.weights: list[float] = [0.0] * feature_dim
        self.bias: float = 0.0

        self._trained = False

    @staticmethod
    def _sigmoid(x: float) -> float:
        if x >= 0:
            return 1.0 / (1.0 + math.exp(-x))
        else:
            ex = math.exp(x)
            return ex / (1.0 + ex)

    def score(self, x: list[float]) -> float:
        """Compute policy score for feature vector x."""
        if len(x) != self.feature_dim:
            raise ValueError(
                f"Feature dim mismatch: expected {self.feature_dim}, got {len(x)}"
            )
        z = self.bias + sum(w * xi for w, xi in zip(self.weights, x))
        return self._sigmoid(z)

    def decide(
        self,
        obs: ObsFeatures,
        retrieval: RetrievalOutput,
        controller: ControllerOutput,
        state: AgentState,
        *,
        max_steps: int = 50,
    ) -> OverrideDecision:
        """Make a gating decision using the learned logistic policy."""
        # Safety net: required fields missing -> ignore
        if not (obs.is_complete() and retrieval.is_complete() and controller.is_complete()):
            return IGNORE

        # Safety net: too close to horizon
        if obs.steps_remaining is not None and obs.steps_remaining < STEPS_REMAINING_FLOOR:
            return IGNORE

        x = feature_vector(obs, retrieval, controller, state, max_steps=max_steps)
        s = self.score(x)

        if s >= self.tau_allow:
            return ALLOW
        elif s < self.tau_ignore:
            return IGNORE
        else:
            return DEFER

    def train_step(
        self,
        x: list[float],
        label: float,
    ) -> float:
        """One gradient descent step. label ∈ {0.0, 1.0} where 1.0=allow, 0.0=ignore.

        Returns the cross-entropy loss before the update.
        """
        if len(x) != self.feature_dim:
            raise ValueError(
                f"Feature dim mismatch: expected {self.feature_dim}, got {len(x)}"
            )

        z = self.bias + sum(w * xi for w, xi in zip(self.weights, x))
        pred = self._sigmoid(z)

        # Cross-entropy loss
        eps = 1e-7
        loss = -(label * math.log(pred + eps) + (1.0 - label) * math.log(1.0 - pred + eps))

        # Gradient
        error = pred - label  # d(loss)/d(z)

        # Update weights with L2 regularization
        for i in range(self.feature_dim):
            grad = error * x[i] + self.l2_reg * self.weights[i]
            self.weights[i] -= self.learning_rate * grad

        # Update bias (no regularization)
        self.bias -= self.learning_rate * error

        return loss

    def fit(
        self,
        features: list[list[float]],
        labels: list[float],
        epochs: int = 10,
        seed: int = 42,
    ) -> list[float]:
        """Train the logistic policy on the given data.

        Returns per-epoch average loss.
        """
        if len(features) != len(labels):
            raise ValueError("features and labels must have same length")

        rng = random.Random(seed)
        indices = list(range(len(features)))
        epoch_losses: list[float] = []

        for epoch in range(epochs):
            rng.shuffle(indices)
            total_loss = 0.0
            for idx in indices:
                loss = self.train_step(features[idx], labels[idx])
                total_loss += loss
            avg_loss = total_loss / len(features) if features else 0.0
            epoch_losses.append(avg_loss)

        self._trained = True
        return epoch_losses

    def get_params(self) -> dict[str, Any]:
        """Serialize policy parameters."""
        return {
            "policy_type": "logistic",
            "feature_dim": self.feature_dim,
            "weights": self.weights,
            "bias": self.bias,
            "tau_allow": self.tau_allow,
            "tau_ignore": self.tau_ignore,
            "learning_rate": self.learning_rate,
            "l2_reg": self.l2_reg,
            "trained": self._trained,
        }

    def load_params(self, params: dict[str, Any]) -> None:
        """Load policy parameters from dict."""
        if params.get("policy_type") != "logistic":
            raise ValueError(f"Expected logistic policy, got {params.get('policy_type')}")
        self.weights = params["weights"]
        self.bias = params["bias"]
        self.tau_allow = params["tau_allow"]
        self.tau_ignore = params["tau_ignore"]
        self._trained = params.get("trained", True)


# ---------------------------------------------------------------------------
# Thresholded Linear Policy
# ---------------------------------------------------------------------------


class ThresholdedLinearPolicy:
    """Thresholded linear policy for OverrideGate.

    Computes a linear score and applies thresholds:
        score = w . x + b
        if score >= tau_allow -> "allow"
        elif score < tau_ignore -> "ignore"
        else -> "defer"

    This is a simpler variant of logistic — no sigmoid, just raw linear output.
    Useful when the logistic sigmoid compresses the signal too much.
    """

    def __init__(
        self,
        feature_dim: int = 16,
        learning_rate: float = 0.01,
        tau_allow: float = 0.5,
        tau_ignore: float = -0.5,
        l2_reg: float = 0.001,
    ) -> None:
        self.feature_dim = feature_dim
        self.learning_rate = learning_rate
        self.tau_allow = tau_allow
        self.tau_ignore = tau_ignore
        self.l2_reg = l2_reg

        self.weights: list[float] = [0.0] * feature_dim
        self.bias: float = 0.0
        self._trained = False

    def score(self, x: list[float]) -> float:
        if len(x) != self.feature_dim:
            raise ValueError(
                f"Feature dim mismatch: expected {self.feature_dim}, got {len(x)}"
            )
        return self.bias + sum(w * xi for w, xi in zip(self.weights, x))

    def decide(
        self,
        obs: ObsFeatures,
        retrieval: RetrievalOutput,
        controller: ControllerOutput,
        state: AgentState,
        *,
        max_steps: int = 50,
    ) -> OverrideDecision:
        if not (obs.is_complete() and retrieval.is_complete() and controller.is_complete()):
            return IGNORE
        if obs.steps_remaining is not None and obs.steps_remaining < STEPS_REMAINING_FLOOR:
            return IGNORE

        x = feature_vector(obs, retrieval, controller, state, max_steps=max_steps)
        s = self.score(x)

        if s >= self.tau_allow:
            return ALLOW
        elif s < self.tau_ignore:
            return IGNORE
        else:
            return DEFER

    def train_step(self, x: list[float], label: float) -> float:
        """MSE-based gradient step. label ∈ {0.0, 1.0}."""
        if len(x) != self.feature_dim:
            raise ValueError(
                f"Feature dim mismatch: expected {self.feature_dim}, got {len(x)}"
            )

        z = self.bias + sum(w * xi for w, xi in zip(self.weights, x))
        error = z - label
        loss = error * error

        for i in range(self.feature_dim):
            grad = 2.0 * error * x[i] + self.l2_reg * self.weights[i]
            self.weights[i] -= self.learning_rate * grad
        self.bias -= self.learning_rate * 2.0 * error

        return loss

    def fit(
        self,
        features: list[list[float]],
        labels: list[float],
        epochs: int = 10,
        seed: int = 42,
    ) -> list[float]:
        if len(features) != len(labels):
            raise ValueError("features and labels must have same length")

        rng = random.Random(seed)
        indices = list(range(len(features)))
        epoch_losses: list[float] = []

        for epoch in range(epochs):
            rng.shuffle(indices)
            total_loss = 0.0
            for idx in indices:
                loss = self.train_step(features[idx], labels[idx])
                total_loss += loss
            avg_loss = total_loss / len(features) if features else 0.0
            epoch_losses.append(avg_loss)

        self._trained = True
        return epoch_losses

    def get_params(self) -> dict[str, Any]:
        return {
            "policy_type": "thresholded_linear",
            "feature_dim": self.feature_dim,
            "weights": self.weights,
            "bias": self.bias,
            "tau_allow": self.tau_allow,
            "tau_ignore": self.tau_ignore,
            "learning_rate": self.learning_rate,
            "l2_reg": self.l2_reg,
            "trained": self._trained,
        }

    def load_params(self, params: dict[str, Any]) -> None:
        if params.get("policy_type") != "thresholded_linear":
            raise ValueError(f"Expected thresholded_linear, got {params.get('policy_type')}")
        self.weights = params["weights"]
        self.bias = params["bias"]
        self.tau_allow = params["tau_allow"]
        self.tau_ignore = params["tau_ignore"]
        self._trained = params.get("trained", True)


# ---------------------------------------------------------------------------
# Shallow Decision Tree Policy (optional fallback)
# ---------------------------------------------------------------------------


class DecisionTreePolicy:
    """Shallow decision tree policy (≤5 depth).

    Uses simple axis-aligned splits on the feature vector.
    Trained using a greedy information-gain approach on train data.

    Each leaf stores a distribution over {allow, ignore, defer}.
    At inference, the leaf's majority class is returned.
    """

    MAX_DEPTH = 5

    def __init__(self, feature_dim: int = 16, max_depth: int = 5) -> None:
        self.feature_dim = feature_dim
        self.max_depth = min(max_depth, self.MAX_DEPTH)
        self._tree: Optional[dict] = None
        self._trained = False

    def decide(
        self,
        obs: ObsFeatures,
        retrieval: RetrievalOutput,
        controller: ControllerOutput,
        state: AgentState,
        *,
        max_steps: int = 50,
    ) -> OverrideDecision:
        if not (obs.is_complete() and retrieval.is_complete() and controller.is_complete()):
            return IGNORE
        if obs.steps_remaining is not None and obs.steps_remaining < STEPS_REMAINING_FLOOR:
            return IGNORE

        x = feature_vector(obs, retrieval, controller, state, max_steps=max_steps)
        return self._predict(x)

    def _predict(self, x: list[float]) -> OverrideDecision:
        if self._tree is None:
            return DEFER  # untrained -> defer

        node = self._tree
        while "decision" not in node:
            feat_idx = node["feature_idx"]
            threshold = node["threshold"]
            if x[feat_idx] <= threshold:
                node = node["left"]
            else:
                node = node["right"]

        return node["decision"]

    def fit(
        self,
        features: list[list[float]],
        labels: list[int],  # 0=ignore, 1=allow, 2=defer
        seed: int = 42,
    ) -> None:
        """Build the decision tree greedily."""
        self._tree = self._build_tree(features, labels, depth=0)
        self._trained = True

    def _build_tree(
        self,
        features: list[list[float]],
        labels: list[int],
        depth: int,
    ) -> dict:
        # Count label distribution
        counts = [0, 0, 0]  # ignore, allow, defer
        for lbl in labels:
            counts[lbl] += 1

        # Stopping conditions
        if depth >= self.max_depth or len(set(labels)) <= 1 or len(labels) < 5:
            majority = counts.index(max(counts))
            decision_map: list[OverrideDecision] = [IGNORE, ALLOW, DEFER]
            return {"decision": decision_map[majority], "counts": counts}

        # Find best split
        best_gain = -1.0
        best_feat = 0
        best_thresh = 0.0
        best_left_idx: list[int] = []
        best_right_idx: list[int] = []

        parent_entropy = self._entropy(counts)

        for feat_idx in range(self.feature_dim):
            # Try a few thresholds based on percentiles
            values = sorted(set(features[i][feat_idx] for i in range(len(features))))
            if len(values) <= 1:
                continue

            # Sample thresholds
            step = max(1, len(values) // 5)
            thresholds = values[::step]
            if values[-1] not in thresholds:
                thresholds.append(values[-1])

            for thresh in thresholds:
                left_idx = [i for i in range(len(features)) if features[i][feat_idx] <= thresh]
                right_idx = [i for i in range(len(features)) if features[i][feat_idx] > thresh]

                if not left_idx or not right_idx:
                    continue

                left_counts = [0, 0, 0]
                for i in left_idx:
                    left_counts[labels[i]] += 1
                right_counts = [0, 0, 0]
                for i in right_idx:
                    right_counts[labels[i]] += 1

                n = len(labels)
                gain = parent_entropy - (
                    len(left_idx) / n * self._entropy(left_counts)
                    + len(right_idx) / n * self._entropy(right_counts)
                )

                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat_idx
                    best_thresh = thresh
                    best_left_idx = left_idx
                    best_right_idx = right_idx

        if best_gain <= 0.001:
            majority = counts.index(max(counts))
            decision_map2: list[OverrideDecision] = [IGNORE, ALLOW, DEFER]
            return {"decision": decision_map2[majority], "counts": counts}

        left_features = [features[i] for i in best_left_idx]
        left_labels = [labels[i] for i in best_left_idx]
        right_features = [features[i] for i in best_right_idx]
        right_labels = [labels[i] for i in best_right_idx]

        return {
            "feature_idx": best_feat,
            "threshold": best_thresh,
            "gain": best_gain,
            "left": self._build_tree(left_features, left_labels, depth + 1),
            "right": self._build_tree(right_features, right_labels, depth + 1),
        }

    @staticmethod
    def _entropy(counts: list[int]) -> float:
        total = sum(counts)
        if total == 0:
            return 0.0
        ent = 0.0
        for c in counts:
            if c > 0:
                p = c / total
                ent -= p * math.log2(p)
        return ent

    def get_params(self) -> dict[str, Any]:
        return {
            "policy_type": "decision_tree",
            "feature_dim": self.feature_dim,
            "max_depth": self.max_depth,
            "trained": self._trained,
            "tree": self._tree,
        }

    def load_params(self, params: dict[str, Any]) -> None:
        if params.get("policy_type") != "decision_tree":
            raise ValueError(f"Expected decision_tree, got {params.get('policy_type')}")
        self._tree = params["tree"]
        self._trained = params.get("trained", True)


# ---------------------------------------------------------------------------
# Policy factory
# ---------------------------------------------------------------------------


def create_policy(policy_type: PolicyType, **kwargs: Any) -> Any:
    """Create a policy instance by type name."""
    if policy_type == "deterministic":
        return OverrideGate(**kwargs)
    elif policy_type == "logistic":
        return LogisticPolicy(**kwargs)
    elif policy_type == "thresholded_linear":
        return ThresholdedLinearPolicy(**kwargs)
    elif policy_type == "decision_tree":
        return DecisionTreePolicy(**kwargs)
    else:
        raise ValueError(f"Unknown policy type: {policy_type}")


# ---------------------------------------------------------------------------
# Label derivation from episode diagnostics
# ---------------------------------------------------------------------------


def derive_step_label(
    controller_action: int,
    retrieval_action: Optional[int],
    final_action: int,
    prev_dist: int,
    new_dist: int,
    success: bool,
    override_decision: str,
) -> float:
    """Derive a training label for the logistic/thresholded-linear policy.

    Returns:
        1.0 if retrieval should have been allowed (allow was correct)
        0.0 if retrieval should have been ignored (ignore was correct)
        0.5 for defer/uncertain

    Logic:
    - If controller and retrieval agree, allow is safe -> 1.0
    - If retrieval was allowed and hurt (dist increased), ignore was better -> 0.0
    - If retrieval was allowed and helped (dist decreased), allow was correct -> 1.0
    - If no retrieval, label based on whether controller action was good -> 0.0 (ignore)
    - Otherwise -> 0.5 (defer)
    """
    if retrieval_action is None:
        # No retrieval available -> ignore is correct
        return 0.0

    if controller_action == retrieval_action:
        # Agreement -> allow is safe
        return 1.0

    if override_decision == "allow":
        if new_dist < prev_dist:
            # Retrieval helped -> allow was correct
            return 1.0
        elif new_dist > prev_dist:
            # Retrieval hurt -> ignore was better
            return 0.0
        else:
            # No change -> uncertain
            return 0.5

    if override_decision == "ignore":
        if new_dist < prev_dist or new_dist == prev_dist:
            # Controller was at least as good -> ignore was correct
            return 0.0
        else:
            # Controller was worse -> maybe allow would have been better
            return 0.5

    # defer or other
    return 0.5


def derive_step_label_int(
    controller_action: int,
    retrieval_action: Optional[int],
    final_action: int,
    prev_dist: int,
    new_dist: int,
    success: bool,
    override_decision: str,
) -> int:
    """Derive integer label for decision tree. 0=ignore, 1=allow, 2=defer."""
    if retrieval_action is None:
        return 0  # ignore

    if controller_action == retrieval_action:
        return 1  # allow

    if override_decision == "allow":
        if new_dist < prev_dist:
            return 1  # allow
        elif new_dist > prev_dist:
            return 0  # ignore
        else:
            return 2  # defer

    if override_decision == "ignore":
        if new_dist <= prev_dist:
            return 0  # ignore
        else:
            return 2  # defer

    return 2  # defer


# ---------------------------------------------------------------------------
# Policy serialization
# ---------------------------------------------------------------------------


def save_policy(policy: Any, path: str) -> None:
    """Save policy parameters to JSON."""
    params = policy.get_params()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)


def load_policy(path: str) -> Any:
    """Load policy from JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        params = json.load(f)

    policy_type = params.get("policy_type", "deterministic")
    if policy_type == "logistic":
        policy = LogisticPolicy(feature_dim=params.get("feature_dim", 16))
    elif policy_type == "thresholded_linear":
        policy = ThresholdedLinearPolicy(feature_dim=params.get("feature_dim", 16))
    elif policy_type == "decision_tree":
        policy = DecisionTreePolicy(feature_dim=params.get("feature_dim", 16))
    else:
        raise ValueError(f"Unknown policy type: {policy_type}")

    policy.load_params(params)
    return policy
