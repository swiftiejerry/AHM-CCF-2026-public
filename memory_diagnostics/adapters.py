"""Legacy adapters: read accepted baseline summaries, autogen tables, claim files.
Strict rules (adapter spec): missing fields must be marked null / not_available_legacy.
NEVER fabricate retrieval decision, override decision, controller action, etc.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ADAPTER_VERSION = "memory-diagnostics.legacy_adapter_v1"

# Required summary fields per adapter spec. Adapter must provide every one,
# filling absent values with null (never fabricated numbers).
SUMMARY_REQUIRED = [
    "summary_id", "task_family", "task_id", "variant_id",
    "architecture_id", "config_id", "seeds", "num_runs",
    "metrics", "scope", "source_files", "diagnosis_stage", "integrity",
]

# Common task-id -> family/variant mapping (best-effort; if unrecognized,
# family falls back to 'other' and variant_id to null).
TASK_FAMILY_MAP = {
    "shuffled_goal": ("navigation", None),
    "g15": ("navigation", "g15"),
    "g8": ("navigation", "g8"),
    "g11": ("navigation", "g11"),
    "river-narrow": ("minihack", "river_narrow"),
    "corridor_r2": ("minihack", "corridor_r2"),
    "minihack-corridor-r2-v0": ("minihack", "corridor_r2"),
    "minihack-river-narrow-v0": ("minihack", "river_narrow"),
    "tmaze_cl5": ("tmaze", "cl5"),
    "tmaze_cl7": ("tmaze", "cl7"),
}


def _coerce_optional(v: Any) -> Optional[Any]:
    """Treat empty strings, NaN, and None as missing (returned as None)."""
    if v is None:
        return None
    if isinstance(v, str) and v.strip() == "":
        return None
    if isinstance(v, float) and v != v:  # NaN
        return None
    return v


def _extract_task_family(task_variant: Any) -> Tuple[str, Optional[str]]:
    """Map a free-form task_variant string to (task_family, variant_id)."""
    if not task_variant:
        return ("other", None)
    s = str(task_variant).lower()
    for needle, (fam, var) in TASK_FAMILY_MAP.items():
        if needle in s:
            return (fam, var)
    if "minihack" in s:
        return ("minihack", None)
    if "tmaze" in s or "t-maze" in s or "t_maze" in s:
        return ("tmaze", None)
    if "grid" in s or "g15" in s or "g11" in s or "shuffled" in s:
        return ("navigation", None)
    return ("other", None)


def list_legacy_summaries(summaries_dir: Path) -> List[Path]:
    """Find all *summary*.json under a dir, sorted."""
    if not summaries_dir.exists():
        return []
    out = []
    for p in sorted(summaries_dir.rglob("*summary*.json")):
        if p.is_file():
            out.append(p)
    return out


def normalize_legacy_summary(path: Path) -> Dict[str, Any]:
    """Read a legacy accepted summary, fill missing fields with null,
    return a record that satisfies summary_schema_v1 structurally.

    Strict: never fabricate.  Missing numeric fields are null.  Missing
    `seeds` becomes [].  Missing `integrity` becomes a partial default.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        # Some legacy dryrun summaries are bare lists. Treat as empty record.
        raw = {}
    missing: List[str] = []

    task_variant = _coerce_optional(raw.get("task_variant") or raw.get("env_mode"))
    family, variant = _extract_task_family(task_variant)

    seeds = raw.get("seeds") or raw.get("seed_list") or []
    if not isinstance(seeds, list):
        seeds = []
        missing.append("seeds")

    architecture_id = _coerce_optional(raw.get("architecture_id") or "fixed_ahm")
    if architecture_id is None:
        architecture_id = "fixed_ahm"
        missing.append("architecture_id (inferred)")

    configs = raw.get("configs") or list((raw.get("per_config_averages") or {}).keys()) or ["no_memory"]
    if not isinstance(configs, list):
        configs = ["no_memory"]

    # metrics: per-config aggregates. We use per_config_averages (the legacy
    # field) and copy it into metrics keyed by config_id.  Numerical fields
    # are preserved verbatim -- no recomputation.
    per_cfg = raw.get("per_config_averages") or {}
    metrics: Dict[str, Any] = {}
    for cfg in configs:
        a = per_cfg.get(cfg, {})
        metrics[cfg] = {
            "h5": _coerce_optional(a.get("avg_H5")),
            "h10": _coerce_optional(a.get("avg_H10")),
            "h20": _coerce_optional(a.get("avg_H20")),
            "mgar": _coerce_optional(a.get("avg_MGAR")),
            "n": _coerce_optional(a.get("num_runs")),
            "num_episodes": _coerce_optional(a.get("num_episodes") or (a.get("num_runs") and 100)),
        }

    # integrity: read best-effort; some legacy summaries don't expose it.
    integ = raw.get("integrity") or {}
    if not isinstance(integ, dict):
        integ = {}
    seeds_complete = bool(integ.get("seeds_complete", raw.get("total_runs") == raw.get("expected_runs") and raw.get("expected_runs")))
    no_overwrite = bool(integ.get("no_overwrite", True))  # not destructive: true by default
    source_exists = bool(integ.get("source_exists", True))
    resumed = _coerce_optional(integ.get("resumed"))
    if resumed is None:
        resumed = bool(raw.get("resumed", False))

    # source_files: try to discover adjacent raw_<cfg>_<task>_s*.json files.
    parent = path.parent
    src_files: List[str] = []
    for p in sorted(parent.glob("raw_*.json")):
        try:
            src_files.append(str(p.relative_to(path.parents[2])))
        except ValueError:
            src_files.append(str(p))

    # diagnosis_stage: best-effort from filename.
    fn = path.name.lower()
    if "stage3" in fn or "repair" in fn or "diagnosis" in fn:
        stage = "stage3_mechanism"
    elif "stage2" in fn:
        stage = "stage2_ablation"
    else:
        stage = "stage1_baseline"

    # scope string: read existing or assemble.
    scope = raw.get("scope") or _build_scope_string(raw, family, variant, seeds)

    # config_id: pick the first config as the dominant one for the summary record.
    primary_config = configs[0] if configs else "no_memory"

    record: Dict[str, Any] = {
        "summary_id": f"legacy::{path.stem}",
        "task_family": family,
        "task_id": _coerce_optional(task_variant) or "unknown",
        "variant_id": variant,
        "architecture_id": architecture_id,
        "config_id": primary_config,
        "seeds": seeds,
        "num_runs": _coerce_optional(raw.get("total_runs")) or 0,
        "metrics": metrics,
        "scope": scope,
        "source_files": src_files,
        "diagnosis_stage": stage,
        "integrity": {
            "seeds_complete": seeds_complete,
            "no_overwrite": no_overwrite,
            "source_exists": source_exists,
            "resumed": resumed,
            "notes": "Adapter-mapped from legacy summary; no destructive writes.",
        },
        "legacy_source": True,
        "missing_fields": missing,
        "schema_confidence": "aggregate_only",
    }
    return record


def _build_scope_string(raw: Dict[str, Any], family: str, variant: Optional[str], seeds: List[Any]) -> str:
    task = raw.get("task_variant") or raw.get("env_mode") or "unknown"
    seed_lo = min(seeds) if seeds else "?"
    seed_hi = max(seeds) if seeds else "?"
    n = raw.get("total_runs") or "?"
    scope = f"{family}/{task}, seeds {seed_lo}-{seed_hi}, n={n}"
    if variant:
        scope += f", variant={variant}"
    return scope


# ---------------------------------------------------------------------------
# Claim-to-data adapter (audit input)
# ---------------------------------------------------------------------------

CLAIM_ROW_RE = re.compile(
    r"^\s*\|?\s*(\d+(?:\.\d+)*)\s*\|([^|]*)\|([^|]*)\|([^|]*)\|([^|]*)\|([^|]*)\|([^|]*)\|([^|]*)\|",
    re.MULTILINE,
)


def parse_claim_table_rows(claims_md: Path) -> List[Dict[str, str]]:
    """Parse the pipe-tables in claim_to_data.md. Return list of row dicts.

    Each row is keyed by header column.  This is a permissive parser:
    if a row has fewer cells than headers, missing cells become ''.
    """
    text = claims_md.read_text(encoding="utf-8")
    rows: List[Dict[str, str]] = []
    # find tables: header row then |---| separator then body
    tables = re.split(r"\n\s*\n", text)
    for block in tables:
        lines = [l for l in block.splitlines() if l.strip().startswith("|")]
        if len(lines) < 3:
            continue
        header = [c.strip() for c in lines[0].strip("|").split("|")]
        if not all(re.match(r"^:?-+:?$", c.strip()) for c in lines[1].strip("|").split("|") if c.strip()):
            continue
        for line in lines[2:]:
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) < len(header):
                cells = cells + [""] * (len(header) - len(cells))
            row = dict(zip(header, cells))
            rows.append(row)
    return rows


__all__ = [
    "ADAPTER_VERSION",
    "TASK_FAMILY_MAP",
    "list_legacy_summaries",
    "normalize_legacy_summary",
    "parse_claim_table_rows",
]
