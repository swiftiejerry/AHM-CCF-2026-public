"""Stage 1/2/3 diagnosis from normalized legacy summaries.

Output (per diagnostic spec):
    diagnosis_summary.json
    stage1_baseline_screen.json
    stage2_ablation_memory_delta.json
    stage3_mechanism_repair_recommendation.json
    integrity_report.json
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .adapters import list_legacy_summaries, normalize_legacy_summary
from .schemas import validate_against_name

GOLDILOCKS_LO = 0.3
GOLDILOCKS_HI = 0.9


def _ts() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stage1_baseline(record: Dict[str, Any]) -> Dict[str, Any]:
    """Pick the config with the most h20 data (prefer 'no_memory' as anchor)."""
    metrics = record.get("metrics") or {}
    # anchor: prefer no_memory for screen; fallback to first config
    anchor_cfg = "no_memory" if "no_memory" in metrics else (next(iter(metrics), None))
    if anchor_cfg is None:
        return {
            "summary_id": record["summary_id"],
            "task_family": record["task_family"],
            "task_id": record["task_id"],
            "variant_id": record["variant_id"],
            "h5": None, "h10": None, "h20": None,
            "n": 0, "scope": record["scope"],
            "goldilocks_lo": GOLDILOCKS_LO,
            "goldilocks_hi": GOLDILOCKS_HI,
            "verdict": "MISSING_DATA",
            "notes": "No per_config_averages present in legacy source.",
        }
    a = metrics.get(anchor_cfg, {})
    h20 = a.get("h20")
    h10 = a.get("h10")
    h5 = a.get("h5")
    n = a.get("n") or record.get("num_runs") or 0
    if h20 is None:
        verdict = "MISSING_DATA"
    elif h20 < GOLDILOCKS_LO:
        verdict = "FLOOR"
    elif h20 > GOLDILOCKS_HI:
        verdict = "CEILING"
    else:
        verdict = "GOLDILOCKS"
    return {
        "summary_id": record["summary_id"],
        "task_family": record["task_family"],
        "task_id": record["task_id"],
        "variant_id": record["variant_id"],
        "h5": h5, "h10": h10, "h20": h20,
        "n": n, "scope": record["scope"],
        "goldilocks_lo": GOLDILOCKS_LO,
        "goldilocks_hi": GOLDILOCKS_HI,
        "verdict": verdict,
        "notes": f"Anchor config: {anchor_cfg}; Goldilocks=[{GOLDILOCKS_LO}, {GOLDILOCKS_HI}]",
    }


def _stage2_ablation(record: Dict[str, Any]) -> Dict[str, Any]:
    metrics = record.get("metrics") or {}
    base = metrics.get("no_memory") or {}
    # candidate: prefer full_ahm; else first non-no_memory
    cand_cfg = "full_ahm" if "full_ahm" in metrics else (
        next((c for c in metrics if c != "no_memory"), None)
    )
    cand = metrics.get(cand_cfg, {}) if cand_cfg else {}
    h20_base = base.get("h20")
    h20_cand = cand.get("h20")
    h10_base = base.get("h10")
    h10_cand = cand.get("h10")
    h5_base = base.get("h5")
    h5_cand = cand.get("h5")
    n = base.get("n") or 0
    if h20_base is None or h20_cand is None:
        verdict = "UNKNOWN"
    else:
        delta = h20_cand - h20_base
        if abs(delta) < 0.02:
            verdict = "NO_SIGNAL"
        elif delta < 0:
            verdict = "MEMORY_HURTS"
        else:
            verdict = "MEMORY_HELPS"
    return {
        "summary_id": record["summary_id"],
        "baseline_config": "no_memory",
        "candidate_config": cand_cfg or "none",
        "delta_h5": (h5_cand - h5_base) if (h5_base is not None and h5_cand is not None) else None,
        "delta_h10": (h10_cand - h10_base) if (h10_base is not None and h10_cand is not None) else None,
        "delta_h20": (h20_cand - h20_base) if (h20_base is not None and h20_cand is not None) else None,
        "n_pair": n,
        "scope": record["scope"],
        "verdict": verdict,
        "notes": f"Baseline=no_memory, candidate={cand_cfg}; small |<0.02| treated as NO_SIGNAL.",
    }


def _stage3_mechanism(s1: Dict[str, Any], s2: Dict[str, Any], record: Dict[str, Any]) -> Dict[str, Any]:
    if s2["verdict"] == "MEMORY_HURTS":
        # override-harm proxy: 1 - (full_ahm / no_memory) at H20, clipped to [0, 2]
        h20_base = record.get("metrics", {}).get("no_memory", {}).get("h20")
        h20_cand = record.get("metrics", {}).get("full_ahm", {}).get("h20")
        harm = None
        if h20_base and h20_cand is not None and h20_base > 0:
            harm = max(0.0, min(2.0, 1.0 - (h20_cand / h20_base)))
        label = "OVERRIDE_HURT"
        rec = "REPAIR_GATE"
    elif s2["verdict"] == "MEMORY_HELPS":
        label = "RETRIEVAL_IGNORED"  # narrative: AHM 'helps' is the capacity-boundary story
        rec = "REDUCE_OVERRIDE"
        harm = None
    elif s1["verdict"] == "FLOOR":
        label = "TASK_HARD"
        rec = "TASK_REDESIGN"
        harm = None
    elif s1["verdict"] == "CEILING":
        label = "TASK_TRIVIAL"
        rec = "TASK_REDESIGN"
        harm = None
    else:
        label = "UNKNOWN"
        rec = "INSUFFICIENT_DATA"
        harm = None

    return {
        "summary_id": record["summary_id"],
        "label": label,
        "evidence_links": record.get("source_files") or [],
        "override_harm_score": harm,
        "repair_recommendation": rec,
        "notes": "Stage 3 derived from Stage 1 verdict + Stage 2 verdict. Override harm score computed only when MEMORY_HURTS; else null.",
    }


def _integrity(record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "summary_id": record["summary_id"],
        "seeds_complete": record["integrity"]["seeds_complete"],
        "no_overwrite": record["integrity"]["no_overwrite"],
        "source_exists": record["integrity"]["source_exists"],
        "notes": f"legacy_source={record.get('legacy_source')}, missing_fields={record.get('missing_fields')}",
    }


def run_diagnose(
    summaries_dir: Path,
    out_dir: Path,
    task_family: Optional[str] = None,
    task_id: Optional[str] = None,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = list_legacy_summaries(summaries_dir)

    stage1_list, stage2_list, stage3_list, integ_list, summary_list = [], [], [], [], []
    validation_failures: List[str] = []
    summaries_processed = 0

    for p in paths:
        try:
            rec = normalize_legacy_summary(p)
        except Exception as e:
            print(f"WARN: failed to normalize {p}: {e}", file=sys.stderr)
            continue
        if task_family and rec["task_family"] != task_family:
            continue
        if task_id and rec["task_id"] != task_id:
            continue

        # validate the record (advisory; tolerate soft fails)
        ok, errs = validate_against_name(rec, "summary_schema_v1")
        if not ok:
            validation_failures.append(f"{p.name}: {'; '.join(errs[:3])}")

        s1 = _stage1_baseline(rec)
        s2 = _stage2_ablation(rec)
        s3 = _stage3_mechanism(s1, s2, rec)
        integ = _integrity(rec)

        stage1_list.append(s1)
        stage2_list.append(s2)
        stage3_list.append(s3)
        integ_list.append(integ)
        summary_list.append({
            "summary_id": rec["summary_id"],
            "task_family": rec["task_family"],
            "task_id": rec["task_id"],
            "variant_id": rec["variant_id"],
            "architecture_id": rec["architecture_id"],
            "verdict": s1["verdict"],
            "memory_verdict": s2["verdict"],
            "label": s3["label"],
            "scope": rec["scope"],
            "n": s1["n"],
        })
        summaries_processed += 1

    diagnosis_summary = {
        "timestamp": _ts(),
        "adapter_version": "memory-diagnostics.legacy_adapter_v1",
        "summaries_processed": summaries_processed,
        "summaries_input": len(paths),
        "validation_failures": validation_failures,
        "summary": summary_list,
    }

    # write per-record jsonl (one record per line) + per-stage lists
    (out_dir / "diagnosis_summary.json").write_text(
        json.dumps(diagnosis_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "stage1_baseline_screen.json").write_text(
        json.dumps(stage1_list, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "stage2_ablation_memory_delta.json").write_text(
        json.dumps(stage2_list, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "stage3_mechanism_repair_recommendation.json").write_text(
        json.dumps(stage3_list, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "integrity_report.json").write_text(
        json.dumps({
            "timestamp": _ts(),
            "summaries_processed": summaries_processed,
            "validation_failures_count": len(validation_failures),
            "validation_failures": validation_failures,
            "missing_fields_seen": sorted({
                f for r in [normalize_legacy_summary(p) for p in paths]
                for f in (r.get("missing_fields") or [])
            }),
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"diagnose: processed {summaries_processed} summaries; wrote 5 files to {out_dir}")
    if validation_failures:
        print(f"diagnose: {len(validation_failures)} validation warnings (advisory).", file=sys.stderr)
    return 0


__all__ = ["run_diagnose", "GOLDILOCKS_LO", "GOLDILOCKS_HI"]
