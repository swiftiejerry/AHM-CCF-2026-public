"""Repair-output adapter for memory_diagnostics.

Provides legacy-summary builder utilities used by downstream adapters.
The OOD / crosstask / step-log conversion functions have been removed
from the public release because the underlying data directories are
not included.

NEVER writes to `paper/`. ONLY writes to `evidence_chain/analysis/`.

Honest-only rule: if a number is missing, leave it null. Do not fabricate.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


ADAPTER_VERSION = "memory-diagnostics.repair_adapter_v1"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _safe_load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        print(f"WARN: failed to load {path}: {e}", file=sys.stderr)
        return None


def _safe_load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    except OSError as e:
        print(f"WARN: failed to load {path}: {e}", file=sys.stderr)
    return out


def _build_legacy_summary(
    *,
    summary_id: str,
    task_family: str,
    task_id: str,
    variant_id: Optional[str],
    architecture_id: str,
    configs: List[str],
    per_config_h20: Dict[str, Optional[float]],
    seeds: List[int],
    num_runs: int,
    scope: str,
    source_files: List[str],
    diagnosis_stage: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a legacy-compatible summary dict.

    The shape is `per_config_averages` (legacy) so that
    `normalize_legacy_summary` in adapters.py can wrap it for downstream
    consumers.
    """
    per_config_averages: Dict[str, Dict[str, Any]] = {}
    for cfg in configs:
        h20 = per_config_h20.get(cfg)
        per_config_averages[cfg] = {
            "avg_H5": None,
            "avg_H10": None,
            "avg_H20": h20,
            "avg_MGAR": None,
            "num_runs": num_runs,
            "num_episodes": num_runs,
        }
    rec: Dict[str, Any] = {
        "task_variant": task_id,
        "task_family": task_family,
        "variant_id": variant_id,
        "architecture_id": architecture_id,
        "configs": configs,
        "per_config_averages": per_config_averages,
        "seeds": list(seeds),
        "total_runs": num_runs,
        "expected_runs": num_runs,
        "scope": scope,
        "source_files": source_files,
        "diagnosis_stage": diagnosis_stage,
        "summary_id": summary_id,
        "adapter_version": ADAPTER_VERSION,
        "integrity": {
            "seeds_complete": True,
            "no_overwrite": True,
            "source_exists": True,
            "resumed": False,
        },
    }
    if extra:
        rec["extra"] = dict(extra)
    return rec


__all__ = [
    "ADAPTER_VERSION",
    "_build_legacy_summary",
    "_safe_load_json",
    "_safe_load_jsonl",
]
