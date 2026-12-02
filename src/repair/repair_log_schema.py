"""Repair step log schema helpers.

This module is the Python-side companion to
``memory_diagnostics/schemas/repair_step_log_schema_v1.json``.

It provides:

* :class:`RepairStepLogField` — the per-step field table with availability
  tags (``AVAILABLE_NOW`` / ``AVAILABLE_PER_STEP`` / ``NEEDS_NEW_LOG_FIELDS``
  / ``OUT_OF_SCOPE``). This is the *single source of truth* for the 6
  required fields and the optional fields.
* :func:`required_fields` / :func:`optional_fields` — return the tagged
  field tables.
* :func:`build_repair_step_log_record` — a JSON-serializable builder that
  produces a record conforming to ``repair_step_log_schema_v1.json``.
* :func:`validate_repair_step_log_record` — minimal structural validator
  (used by tests + downstream consumers). This validator is *lightweight* —
  for full JSON-schema validation, use
  :func:`memory_diagnostics.schemas.validate_against_name`.

This module is intentionally **independent** of ``src.schema``.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterable, Literal, Optional


# ---------------------------------------------------------------------------
# Tag enum
# ---------------------------------------------------------------------------

FieldTag = Literal[
    "AVAILABLE_NOW",
    "AVAILABLE_PER_STEP",
    "NEEDS_NEW_LOG_FIELDS",
    "OUT_OF_SCOPE",
]

VALID_TAGS: tuple[FieldTag, ...] = (
    "AVAILABLE_NOW",
    "AVAILABLE_PER_STEP",
    "NEEDS_NEW_LOG_FIELDS",
    "OUT_OF_SCOPE",
)


# ---------------------------------------------------------------------------
# Field metadata
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RepairStepLogField:
    name: str
    tag: FieldTag
    required: bool
    description: str
    py_type: str = "Any"  # informational

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Required field table (kickoff §3 — exactly 6)
# ---------------------------------------------------------------------------


REQUIRED_FIELDS: dict[str, RepairStepLogField] = {
    "dist_to_goal": RepairStepLogField(
        name="dist_to_goal",
        tag="NEEDS_NEW_LOG_FIELDS",
        required=True,
        description=(
            "Manhattan distance from current position to goal. "
            "Currently computed at runtime in retrieval_gate_k path but NOT "
            "written to EpisodeLog per-step. Requires new per-step log "
            "field; cannot be derived from existing EpisodeLog fields."
        ),
        py_type="int",
    ),
    "retrieval_target": RepairStepLogField(
        name="retrieval_target",
        tag="AVAILABLE_PER_STEP",
        required=True,
        description=(
            "Action suggested by memory retrieval (semantic/episodic/"
            "procedural/flat). log_schema_v1.json already declares this "
            "field; per-step population requires agent integration "
            "(populate per step in agent.choose_action)."
        ),
        py_type="int | str | null",
    ),
    "controller_action": RepairStepLogField(
        name="controller_action",
        tag="AVAILABLE_PER_STEP",
        required=True,
        description=(
            "Controller raw action (the would-be action if retrieval is "
            "ignored). log_schema_v1.json already declares this field; "
            "per-step population requires agent integration."
        ),
        py_type="int | str | null",
    ),
    "final_action": RepairStepLogField(
        name="final_action",
        tag="AVAILABLE_PER_STEP",
        required=True,
        description=(
            "Action actually executed after OverrideGate resolution. "
            "log_schema_v1.json already declares this field; per-step "
            "population requires agent integration."
        ),
        py_type="int | str | null",
    ),
    "override_decision": RepairStepLogField(
        name="override_decision",
        tag="NEEDS_NEW_LOG_FIELDS",
        required=True,
        description=(
            "OverrideGate decision: 'allow' / 'ignore' / 'defer'. "
            "EpisodeLog has only a coarser action_source discriminator. "
            "Requires new per-step log field."
        ),
        py_type="'allow' | 'ignore' | 'defer' | null",
    ),
    "retrieval_age": RepairStepLogField(
        name="retrieval_age",
        tag="NEEDS_NEW_LOG_FIELDS",
        required=True,
        description=(
            "Number of steps since the retrieved memory entry was written. "
            "Not present in EpisodeLog at all. Requires new per-step log "
            "field."
        ),
        py_type="int | null",
    ),
}


# ---------------------------------------------------------------------------
# Optional field table
# ---------------------------------------------------------------------------


OPTIONAL_FIELDS: dict[str, RepairStepLogField] = {
    "steps_remaining": RepairStepLogField(
        name="steps_remaining",
        tag="AVAILABLE_NOW",
        required=False,
        description=(
            "max_steps - steps_taken. Derivable from existing EpisodeLog "
            "fields; technically AVAILABLE_NOW but per-step derivation is "
            "still recommended for clean join with other per-step fields."
        ),
        py_type="int | null",
    ),
    "tier_selected": RepairStepLogField(
        name="tier_selected",
        tag="AVAILABLE_PER_STEP",
        required=False,
        description=(
            "Which memory tier was selected for retrieval this step. "
            "Currently only available at episode level (retrieved_tier). "
            "Per-step population requires agent/memory integration."
        ),
        py_type="'semantic' | 'episodic' | 'procedural' | 'flat' | null",
    ),
    "recent_override_hurt_count": RepairStepLogField(
        name="recent_override_hurt_count",
        tag="NEEDS_NEW_LOG_FIELDS",
        required=False,
        description=(
            "Rolling-window count of steps where allow_retrieval was later "
            "shown to hurt (lagged 1 step). Not in EpisodeLog. Requires "
            "new per-step log field + post-step feedback loop."
        ),
        py_type="int | null",
    ),
    "recent_allow_count": RepairStepLogField(
        name="recent_allow_count",
        tag="NEEDS_NEW_LOG_FIELDS",
        required=False,
        description=(
            "Rolling-window count of 'allow' decisions in the last K steps. "
            "Not in EpisodeLog. Requires new per-step log field."
        ),
        py_type="int | null",
    ),
    "memory_reads_so_far": RepairStepLogField(
        name="memory_reads_so_far",
        tag="AVAILABLE_NOW",
        required=False,
        description=(
            "Episode-aggregate memory reads. Available from "
            "EpisodeLog.memory_reads (per-episode, not per-step)."
        ),
        py_type="int | null",
    ),
    "memory_writes_so_far": RepairStepLogField(
        name="memory_writes_so_far",
        tag="AVAILABLE_NOW",
        required=False,
        description=(
            "Episode-aggregate memory writes. Available from "
            "EpisodeLog.memory_writes (per-episode, not per-step)."
        ),
        py_type="int | null",
    ),
}


# Sanity: 6 required fields exactly (per kickoff §3 + dispatch memo).
assert len(REQUIRED_FIELDS) == 6, (
    f"REQUIRED_FIELDS must have exactly 6 entries, got {len(REQUIRED_FIELDS)}"
)


# ---------------------------------------------------------------------------
# Tag distribution helper (for reports)
# ---------------------------------------------------------------------------


def tag_distribution() -> dict[str, int]:
    """Count fields per tag across required + optional tables."""
    counts: dict[str, int] = {t: 0 for t in VALID_TAGS}
    for f in REQUIRED_FIELDS.values():
        counts[f.tag] += 1
    for f in OPTIONAL_FIELDS.values():
        counts[f.tag] += 1
    return counts


# ---------------------------------------------------------------------------
# Record builder
# ---------------------------------------------------------------------------


#: Names that must appear in every repair-step-log record.
REQUIRED_RECORD_KEYS: tuple[str, ...] = tuple(REQUIRED_FIELDS.keys())


def build_repair_step_log_record(
    *,
    step_index: int,
    dist_to_goal: Optional[int],
    retrieval_target: Optional[int],
    controller_action: Optional[int],
    final_action: Optional[int],
    override_decision: Optional[str],
    retrieval_age: Optional[int],
    steps_remaining: Optional[int] = None,
    tier_selected: Optional[str] = None,
    recent_override_hurt_count: Optional[int] = None,
    recent_allow_count: Optional[int] = None,
    memory_reads_so_far: Optional[int] = None,
    memory_writes_so_far: Optional[int] = None,
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build a JSON-serializable per-step record.

    The 6 required fields are always present in the output (use null for
    missing values). Optional fields are included only when supplied, so
    the record shape is minimal but extensible.

    Validation of types is delegated to
    :func:`validate_repair_step_log_record` (called separately by the
    writer/tests).
    """
    rec: dict[str, Any] = {
        "step_index": int(step_index),
        "dist_to_goal": dist_to_goal,
        "retrieval_target": retrieval_target,
        "controller_action": controller_action,
        "final_action": final_action,
        "override_decision": override_decision,
        "retrieval_age": retrieval_age,
    }
    if steps_remaining is not None:
        rec["steps_remaining"] = int(steps_remaining)
    if tier_selected is not None:
        rec["tier_selected"] = str(tier_selected)
    if recent_override_hurt_count is not None:
        rec["recent_override_hurt_count"] = int(recent_override_hurt_count)
    if recent_allow_count is not None:
        rec["recent_allow_count"] = int(recent_allow_count)
    if memory_reads_so_far is not None:
        rec["memory_reads_so_far"] = int(memory_reads_so_far)
    if memory_writes_so_far is not None:
        rec["memory_writes_so_far"] = int(memory_writes_so_far)
    if extra:
        rec["extra"] = dict(extra)
    return rec


# ---------------------------------------------------------------------------
# Lightweight structural validator
# ---------------------------------------------------------------------------


def validate_repair_step_log_record(rec: Any) -> tuple[bool, list[str]]:
    """Validate a per-step record. Returns (ok, errors).

    Lightweight validator: checks key presence and basic type constraints.
    For full JSON-schema validation, use
    :func:`memory_diagnostics.schemas.validate_against_name` with
    ``"repair_step_log_schema_v1"``.
    """
    errors: list[str] = []
    if not isinstance(rec, dict):
        return False, [f"record must be dict, got {type(rec).__name__}"]

    for k in REQUIRED_RECORD_KEYS:
        if k not in rec:
            errors.append(f"missing required key {k!r}")

    if "step_index" not in rec:
        errors.append("missing required key 'step_index'")
    else:
        si = rec["step_index"]
        if not isinstance(si, int) or isinstance(si, bool) or si < 0:
            errors.append(f"step_index must be non-negative int, got {si!r}")

    od = rec.get("override_decision")
    if od is not None and od not in ("allow", "ignore", "defer"):
        errors.append(
            f"override_decision must be 'allow'|'ignore'|'defer'|null, got {od!r}"
        )

    # Numeric fields: must be int (or None) where present
    for k in (
        "dist_to_goal",
        "retrieval_age",
        "steps_remaining",
        "recent_override_hurt_count",
        "recent_allow_count",
        "memory_reads_so_far",
        "memory_writes_so_far",
    ):
        v = rec.get(k)
        if v is not None:
            if isinstance(v, bool) or not isinstance(v, int):
                errors.append(f"{k} must be int|null, got {v!r}")
            elif v < 0 and k in ("retrieval_age", "steps_remaining",
                                 "recent_override_hurt_count",
                                 "recent_allow_count",
                                 "memory_reads_so_far",
                                 "memory_writes_so_far"):
                errors.append(f"{k} must be >= 0, got {v!r}")

    # retrieval_target / controller_action / final_action: int | str | None
    for k in ("retrieval_target", "controller_action", "final_action"):
        v = rec.get(k)
        if v is not None and not isinstance(v, (int, str)):
            errors.append(f"{k} must be int|str|null, got {v!r}")

    return (len(errors) == 0), errors


# ---------------------------------------------------------------------------
# JSON-Schema loader (best-effort; falls back to a stub message)
# ---------------------------------------------------------------------------


_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCHEMA_PATH = _REPO_ROOT / "memory_diagnostics" / "schemas" / "repair_step_log_schema_v1.json"


def load_repair_step_log_schema() -> dict[str, Any]:
    """Load the JSON Schema for repair-step-log records.

    Reads from ``memory_diagnostics/schemas/repair_step_log_schema_v1.json``.
    Raises ``FileNotFoundError`` if the schema is missing (signals a
    broken deliverable).
    """
    if not _SCHEMA_PATH.exists():
        raise FileNotFoundError(
            f"repair step log schema not found: {_SCHEMA_PATH}"
        )
    return json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))


def schema_path() -> Path:
    """Return the absolute path of the repair-step-log JSON Schema."""
    return _SCHEMA_PATH


# ---------------------------------------------------------------------------
# Field-tag export for log_schema_v1.json additive extension (D owns this)
# ---------------------------------------------------------------------------


# Additive-extension snippet that may be merged into log_schema_v1.json by
# downstream consumers (Branch C, Branch E). The actual merge must be done
# with backward compat in mind (additionalProperties: false in v1 must
# become more permissive or the new fields must be declared inside the
# existing `properties` dict).
#
# Note: this function does NOT mutate log_schema_v1.json. It only returns
# the patch payload for the additive extension.

REPAIR_LOG_FIELDS_V1_ADDITIVE: dict[str, Any] = {
    "per_step_repair": {
        "type": ["object", "null"],
        "description": (
            "Additive extension: per-step OverrideGate fields. Nullable "
            "for legacy summaries; populated when the new per-step log "
            "writer is in effect."
        ),
        "properties": {
            "step_index": {"type": "integer", "minimum": 0},
            "dist_to_goal": {"type": ["integer", "null"]},
            "retrieval_target": {"type": ["string", "integer", "null"]},
            "controller_action": {"type": ["string", "integer", "null"]},
            "final_action": {"type": ["string", "integer", "null"]},
            "override_decision": {
                "type": ["string", "null"],
                "enum": ["allow", "ignore", "defer", None],
            },
            "retrieval_age": {"type": ["integer", "null"], "minimum": 0},
            "steps_remaining": {"type": ["integer", "null"], "minimum": 0},
            "tier_selected": {
                "type": ["string", "null"],
                "enum": ["semantic", "episodic", "procedural", "flat", None],
            },
            "recent_override_hurt_count": {"type": ["integer", "null"], "minimum": 0},
            "recent_allow_count": {"type": ["integer", "null"], "minimum": 0},
            "memory_reads_so_far": {"type": ["integer", "null"], "minimum": 0},
            "memory_writes_so_far": {"type": ["integer", "null"], "minimum": 0},
        },
    },
}
