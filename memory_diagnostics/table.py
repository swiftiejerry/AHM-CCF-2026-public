"""Staging table generation. NEVER writes to paper/. Each table carries
an AUTO-GENERATED provenance header per provenance spec.

Two formats: latex (default) and markdown.

Per P9_REPAIR_GATE:
- Filename collision: output filename must be derived from the source
  *relative* path under the input dir, not just `p.stem`.  Two
  `baseline_summary.json` files in different subdirs must NOT overwrite
  each other.
- Fixture pollution: inputs under `tests/memory_diagnostics/fixtures/`
  are NEVER written to production staging.  The runner detects the
  fixture path and skips + records the skip in INDEX.json.
- Index integrity: `summaries_input`, `tables_written` and
  `summaries_skipped` are all recorded so the audit can verify
  `tables_on_disk == summaries_input - summaries_skipped`.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .adapters import list_legacy_summaries, normalize_legacy_summary


# Fixture paths to be excluded from production staging output.
# Detected by substring match against the resolved input path; this is
# intentionally simple and conservative.
FIXTURE_PATH_MARKERS = (
    "tests/memory_diagnostics/fixtures",
    "tests\\memory_diagnostics\\fixtures",
    "/memory_diagnostics/tests/fixtures",
    "\\memory_diagnostics\\tests\\fixtures",
)


def _ts() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_fixture_path(p: Path) -> bool:
    s = str(p.resolve()).replace("\\", "/").lower()
    return any(marker.replace("\\", "/").lower() in s for marker in FIXTURE_PATH_MARKERS)


def _safe_slug(s: str) -> str:
    """Make a filename-safe slug from a path-derived string.

    Replaces any character outside [A-Za-z0-9._-] with '_' and collapses
    runs of '_'.  Preserves the parent/stem boundary by NOT collapsing
    the '__' separator we deliberately introduce.
    """
    out = re.sub(r"[^A-Za-z0-9._-]", "_", s)
    out = re.sub(r"_+", "_", out).strip("_")
    return out or "unknown"


def _output_basename(p: Path, summaries_dir: Path) -> str:
    """Build a unique output basename for a source summary path.

    Strategy: take the source path's *relative* path under
    `summaries_dir`, drop the `.json` suffix, replace path separators
    with `__` so the parent context is preserved.  Examples:

        summaries_dir = evidence_chain/metrics
        p = .../recovery_stage1_g15_shuffled/recovery_stage1_summary.json
        -> "recovery_stage1_g15_shuffled__recovery_stage1_summary"

        summaries_dir = tests/memory_diagnostics/fixtures
        p = .../sample_summary_g15.json
        -> "fixtures__sample_summary_g15"   (will be filtered out for staging)

    Falls back to p.stem if relative computation fails.
    """
    try:
        rel = p.resolve().relative_to(summaries_dir.resolve())
    except ValueError:
        return _safe_slug(p.stem)
    # drop the .json suffix and convert path separators to '__'
    rel_no_ext = rel.with_suffix("")
    parts = list(rel_no_ext.parts)
    if parts and parts[0] == rel_no_ext.name and len(parts) == 1:
        # file is at the root of summaries_dir; use just the stem
        return _safe_slug(parts[0])
    if len(parts) >= 2:
        parent_part = _safe_slug(parts[0])
        stem_part = _safe_slug(parts[-1])
        return f"{parent_part}__{stem_part}"
    return _safe_slug(parts[0]) if parts else _safe_slug(p.stem)


def _provenance_header(source: Path, scope: str, n: int, regenerate_cmd: str) -> List[str]:
    """Mandatory AUTO-GENERATED header lines."""
    return [
        f"% AUTO-GENERATED FROM: {source}",
        f"% scope: {scope}",
        f"% n: {n}",
        f"% regenerate: {regenerate_cmd}",
        f"% schema_version: v1",
        f"% generated_at: {_ts()}",
        f"% DO NOT EDIT BY HAND -- any manual change will be overwritten on next run.",
        "",
    ]


def _build_baseline_table(record: Dict[str, Any], source: Path, fmt: str, regenerate_cmd: str) -> str:
    metrics = record.get("metrics") or {}
    configs = list(metrics.keys())
    n = record.get("num_runs", 0)
    scope = record.get("scope", "unknown")
    body_lines: List[str] = []
    if fmt == "latex":
        body_lines.extend(_provenance_header(source, scope, n, regenerate_cmd))
        body_lines.append(r"\begin{tabular}{lrrrr}")
        body_lines.append(r"\toprule")
        body_lines.append(r"Config & H5 & H10 & H20 & n \\")
        body_lines.append(r"\midrule")
        for cfg in configs:
            a = metrics[cfg]
            h5 = a.get("h5"); h10 = a.get("h10"); h20 = a.get("h20"); nn = a.get("n")
            body_lines.append(
                f"{cfg} & "
                + " & ".join([
                    f"{h5:.4f}" if isinstance(h5, (int, float)) else "n/a",
                    f"{h10:.4f}" if isinstance(h10, (int, float)) else "n/a",
                    f"{h20:.4f}" if isinstance(h20, (int, float)) else "n/a",
                    str(nn) if nn is not None else "n/a",
                ])
                + r" \\"
            )
        body_lines.append(r"\bottomrule")
        body_lines.append(r"\end{tabular}")
    else:
        body_lines.append(f"<!-- AUTO-GENERATED FROM: {source} | scope: {scope} | n: {n} -->")
        body_lines.append(f"<!-- regenerate: {regenerate_cmd} -->")
        body_lines.append("")
        body_lines.append(f"## {record['task_id']} ({record['task_family']})")
        body_lines.append("")
        body_lines.append("| Config | H5 | H10 | H20 | n |")
        body_lines.append("|--------|-----|------|------|---|")
        for cfg in configs:
            a = metrics[cfg]
            h5 = a.get("h5"); h10 = a.get("h10"); h20 = a.get("h20"); nn = a.get("n")
            body_lines.append("| " + cfg + " | "
                + " | ".join([
                    f"{h5:.4f}" if isinstance(h5, (int, float)) else "n/a",
                    f"{h10:.4f}" if isinstance(h10, (int, float)) else "n/a",
                    f"{h20:.4f}" if isinstance(h20, (int, float)) else "n/a",
                    str(nn) if nn is not None else "n/a",
                ])
                + " |")
    return "\n".join(body_lines)


def run_table(
    summaries_dir: Path,
    out_dir: Path,
    task_family: Optional[str] = None,
    output_format: str = "latex",
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = list_legacy_summaries(summaries_dir)
    regenerate_cmd = (
        f"python -m memory_diagnostics table --summaries {summaries_dir} --out {out_dir} --format {output_format}"
    )
    ext = "tex" if output_format == "latex" else "md"

    written: List[str] = []
    skipped: List[Dict[str, str]] = []  # {"path": ..., "reason": "..."}
    used_basenames: Dict[str, str] = {}  # basename -> source path that claimed it

    for p in paths:
        if _is_fixture_path(p):
            skipped.append({"path": str(p), "reason": "fixture_path_excluded"})
            print(f"WARN: skipping fixture source from production staging: {p}", file=sys.stderr)
            continue

        try:
            rec = normalize_legacy_summary(p)
        except Exception as e:
            skipped.append({"path": str(p), "reason": f"normalize_failed: {e}"})
            print(f"WARN: failed to normalize {p}: {e}", file=sys.stderr)
            continue
        if task_family and rec["task_family"] != task_family:
            continue

        # collision-safe basename: <parent_dir>__<stem>
        base = _output_basename(p, summaries_dir)
        if base in used_basenames:
            # This should not happen with the new slug logic (since the
            # parent context is in the slug), but we still guard against
            # true duplicates -- e.g. two summaries with the exact same
            # relative path (which would only happen with strange input).
            skipped.append({"path": str(p), "reason": f"basename_already_used_by:{used_basenames[base]}"})
            print(f"WARN: skipping duplicate basename for {p}", file=sys.stderr)
            continue
        used_basenames[base] = str(p)

        out_path = out_dir / f"{base}_AUTO.{ext}"
        body = _build_baseline_table(rec, p, output_format, regenerate_cmd)
        out_path.write_text(body, encoding="utf-8")
        written.append(str(out_path.relative_to(out_dir)))

    (out_dir / "INDEX.json").write_text(
        json.dumps({
            "timestamp": _ts(),
            "regenerate_command": regenerate_cmd,
            "summaries_input": len(paths),
            "tables_written": written,
            "summaries_skipped": skipped,
            "format": output_format,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"table: wrote {len(written)} staging table(s) to {out_dir} (format={output_format}); "
        f"skipped {len(skipped)} input(s); input summaries={len(paths)}"
    )
    return 0


__all__ = ["run_table", "_is_fixture_path", "_output_basename"]
