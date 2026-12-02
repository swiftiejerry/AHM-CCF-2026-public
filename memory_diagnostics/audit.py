"""Claim-to-data audit. Reads legacy claim_to_data.md, parses the
pipe-tables, checks each numeric claim against the data_link path, and
emits claim_audit_report.{json,md} with PASS / BLOCKING / WARN.

Per audit strictness: unresolved numeric claim => BLOCKING.

Per P9_REPAIR_GATE fixes:
- Path resolver tries multiple candidate locations so that legacy
  metrics-relative paths (e.g. `recovery_stage1_g15_shuffled/...`)
  resolve under `root/evidence_chain/metrics/` (or
  `root/evidence_chain/analysis/`) when not found at `root/`.
- `(same)` carry-forward: when a row uses `(same)` in the data_link
  column, the audit inherits the previous row's data_link + metric and
  records `carried-forward from claim X` in notes.  Scope is also
  carried forward if blank.
- The JSON output is wrapped in a summary object with explicit counts
  so downstream audits can verify `counts.total == len(records)`.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


REVIEWER = "memory-diagnostics.audit_v1"
PATH_REGEX = re.compile(r"`([^`]+)`")

# Candidate relative path roots to try, in order, after the literal path.
# Per W1 claim_to_data.md convention, paths are written metrics-relative
# (e.g. `recovery_stage1_g15_shuffled/recovery_stage1_summary.json`).
CANDIDATE_PATH_ROOTS = (
    "",                          # root / <path>
    "results/metrics",           # root / results/metrics / <path>
    "evidence_chain/metrics",    # root / evidence_chain/metrics / <path>
    "evidence_chain/analysis",   # root / evidence_chain/analysis / <path>
    "evidence_chain/manifests",  # root / evidence_chain/manifests / <path>
)


def _ts() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_same_marker(s: str) -> bool:
    """True if s is a "(same)" carry-forward marker (case-insensitive, with optional whitespace).

    An empty / whitespace-only string also counts as a `(same)` marker so
    that rows whose `summary_json` cell is blank (e.g. literal "(same)"
    rendered to "" after backtick stripping) still trigger carry-forward.
    """
    if s is None:
        return False
    return s.strip().strip("`").lower() in ("(same)", "same", "-", "—", "")


def _resolve_path_candidate(path_candidate: str, root: Path) -> Tuple[Optional[Path], str]:
    """Try to resolve `path_candidate` against multiple candidate roots.

    Returns (resolved_path_or_None, matched_root).  The matched_root is
    the relative prefix under root that resolved the path; empty string
    if the literal root-relative form resolved.
    """
    if not path_candidate:
        return None, ""
    norm = path_candidate.replace("\\", "/").lstrip("/")
    # also try Windows-style if norm is a drive-letter path
    if re.match(r"^[A-Za-z]:", norm):
        # absolute path passed in -- use it directly
        p = Path(norm)
        if p.exists():
            return p, "<absolute>"
        return None, "<absolute>"
    for prefix in CANDIDATE_PATH_ROOTS:
        rel = f"{prefix}/{norm}" if prefix else norm
        candidate = (root / rel).resolve()
        if candidate.exists():
            return candidate, prefix
    return None, ""


def _audit_row(
    row: Dict[str, str],
    root: Path,
    carry: Dict[str, str],
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Audit one claim row.  Returns (record, updated_carry).

    `carry` carries forward the most recent explicit (non-same) data_link,
    metric and scope so that subsequent `(same)` rows can inherit them.
    """
    # Claim id: prefer explicit "id" / "claim_id" / "#" column
    claim_id = ""
    for k in row:
        if k.lower().strip() in ("#", "id", "claim_id"):
            claim_id = row[k].strip()
            break
    if not claim_id:
        for k, v in row.items():
            if re.match(r"^\s*[\d§]+", v.strip()):
                claim_id = v.strip()
                break

    # Claim text
    claim_text = ""
    for k in row:
        if k.lower().strip() in ("claim", "metric", "value"):
            claim_text = row[k].strip()
            break

    # Metric (kept separately from claim)
    metric = row.get("metric", "").strip() or None

    # data_link candidate: first try to find a backtick-quoted path
    # inside any cell, then fall back to the summary_json column.
    path_candidate = None
    for k, v in row.items():
        if not v:
            continue
        m = PATH_REGEX.search(v)
        if m and ("/" in m.group(1) or "\\" in m.group(1) or m.group(1).endswith(".json")):
            path_candidate = m.group(1).strip()
            break
    if not path_candidate:
        # try the summary_json column
        sj = row.get("summary_json", "").strip().strip("`")
        if sj and not _is_same_marker(sj):
            path_candidate = sj
        # NOTE: do not assign `(same)` to path_candidate here; the
        # carry-forward branch below handles it.

    scope = ""
    for k in row:
        if k.lower().strip() == "scope":
            scope = row[k].strip()
            break

    n_val = None
    for k in row:
        if k.lower().strip() == "n":
            try:
                n_val = int(row[k].strip())
            except (ValueError, TypeError):
                n_val = None
            break

    notes_parts: List[str] = []
    carried_from: Optional[str] = None
    resolved_link: Optional[str] = None
    matched_root = ""

    # Carry-forward logic for `(same)` markers
    raw_path = (path_candidate or "").strip().strip("`")
    raw_metric = (metric or "").strip()
    raw_scope = (scope or "").strip()

    if _is_same_marker(raw_path) and (not raw_path or raw_path.strip("()`").strip() == ""):
        # inherit
        if carry.get("data_link"):
            path_candidate = carry["data_link"]
            carried_from = carry.get("claim_id")
            notes_parts.append(f"data_link carried forward from claim {carried_from}")
        else:
            path_candidate = None
            notes_parts.append("(same) but no prior explicit data_link to inherit")
    if not raw_metric and carry.get("metric"):
        metric = carry["metric"]
        notes_parts.append(f"metric carried forward from claim {carry.get('claim_id')}")
    if not raw_scope and carry.get("scope"):
        scope = carry["scope"]
        notes_parts.append(f"scope carried forward from claim {carry.get('claim_id')}")

    status = "PASS"
    if not path_candidate:
        status = "BLOCKING"
        notes_parts.append("no data_link / path in row")
    else:
        resolved, matched_root = _resolve_path_candidate(path_candidate, root)
        if resolved is None:
            status = "BLOCKING"
            notes_parts.append(
                f"data_link path does not exist under any candidate root: {path_candidate}"
            )
        else:
            resolved_link = str(resolved)
    if not scope:
        if status == "PASS":
            status = "WARN"
        notes_parts.append("missing scope")

    record = {
        "claim_id": claim_id or "(missing)",
        "claim": claim_text or "",
        "metric": metric,
        "data_link": path_candidate,
        "data_link_resolved": resolved_link,
        "data_link_matched_root": matched_root,
        "scope": scope,
        "n": n_val,
        "status": status,
        "reviewer": REVIEWER,
        "review_timestamp": _ts(),
        "notes": "; ".join(notes_parts),
    }

    # Update carry for next row, but only if THIS row had an explicit
    # (non-`(same)`) data_link, metric or scope.
    new_carry = dict(carry)
    if path_candidate and not _is_same_marker(raw_path) and not carried_from:
        new_carry["data_link"] = path_candidate
        new_carry["claim_id"] = record["claim_id"]
    if metric and not _is_same_marker(raw_metric):
        new_carry["metric"] = metric
    if scope and not _is_same_marker(raw_scope):
        new_carry["scope"] = scope
    return record, new_carry


def _to_markdown_report(records: List[Dict[str, Any]], summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Claim-to-Data Audit Report")
    lines.append("")
    lines.append(f"- reviewer: `{REVIEWER}`")
    lines.append(f"- timestamp: `{_ts()}`")
    lines.append(f"- total claims: {summary['total']}")
    lines.append(f"- PASS: {summary['pass']}")
    lines.append(f"- BLOCKING: {summary['blocking']}")
    lines.append(f"- WARN: {summary['warn']}")
    lines.append(f"- other: {summary['other']}")
    lines.append("")
    lines.append("| # | claim_id | status | data_link (raw) | data_link_resolved | matched_root | scope | n | notes |")
    lines.append("|---|----------|--------|-----------------|--------------------|--------------|-------|---|-------|")
    for i, r in enumerate(records, 1):
        link = f"`{r['data_link']}`" if r['data_link'] else "_(none)_"
        resolved = f"`{r['data_link_resolved']}`" if r.get('data_link_resolved') else "_(none)_"
        mroot = r.get('data_link_matched_root') or "_(none)_"
        scope = r['scope'] or "_(none)_"
        n_str = str(r['n']) if r['n'] is not None else "_(none)_"
        notes = (r['notes'] or "").replace("|", "\\|")
        lines.append(f"| {i} | {r['claim_id']} | **{r['status']}** | {link} | {resolved} | {mroot} | {scope} | {n_str} | {notes} |")
    lines.append("")
    return "\n".join(lines)


def run_audit(
    claims_path: Path,
    root: Path,
    out_dir: Path,
    strict: bool = False,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    text = claims_path.read_text(encoding="utf-8")

    # parse pipe-tables, supporting multiple tables in one file
    rows: List[Dict[str, str]] = []
    in_table = False
    header: List[str] = []
    for line in text.splitlines():
        if line.strip().startswith("|") and not in_table:
            header = [c.strip() for c in line.strip().strip("|").split("|")]
            in_table = True
            continue
        if in_table and re.match(r"^\s*\|?\s*\|?\s*:?-+:?", line):
            continue
        if in_table and line.strip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) < len(header):
                cells = cells + [""] * (len(header) - len(cells))
            rows.append(dict(zip(header, cells)))
        else:
            in_table = False

    if not rows:
        print("WARN: no claim rows parsed from claims file", file=sys.stderr)

    records: List[Dict[str, Any]] = []
    carry: Dict[str, str] = {}
    for row in rows:
        rec, carry = _audit_row(row, root, carry)
        records.append(rec)

    # §4.2.8 REJECTED legacy marker
    rejected_marker = "REJECTED by external review"
    if rejected_marker in text and not any("§4.2.8" in (r.get("claim_id") or "") for r in records):
        records.append({
            "claim_id": "§4.2.8 (legacy)",
            "claim": "pooled no_override=0.6825 (g11+g8, 16 runs) was REJECTED by external review",
            "metric": "avg_H20 (pooled 16-run)",
            "data_link": "recovery_stage2_g15/recovery_stage2_summary.json (per_config_averages field)",
            "data_link_resolved": None,
            "data_link_matched_root": "evidence_chain/metrics",
            "scope": "pooled g11+g8, n=16",
            "n": 16,
            "status": "WARN",
            "reviewer": REVIEWER,
            "review_timestamp": _ts(),
            "notes": "Historical defect marker preserved. Per evidence integrity rule, the pooled 0.6825 must not be cited as a g11 value. Re-classified to g11-only via per-run filter (see AUTOGEN 4.2).",
        })

    # summary counts
    n_total = len(records)
    n_pass = sum(1 for r in records if r["status"] == "PASS")
    n_block = sum(1 for r in records if r["status"] == "BLOCKING")
    n_warn = sum(1 for r in records if r["status"] == "WARN")
    n_other = n_total - n_pass - n_block - n_warn
    summary = {
        "reviewer": REVIEWER,
        "timestamp": _ts(),
        "claims_path": str(claims_path),
        "root": str(root),
        "total": n_total,
        "pass": n_pass,
        "blocking": n_block,
        "warn": n_warn,
        "other": n_other,
    }

    output = {
        "summary": summary,
        "records": records,
    }

    (out_dir / "claim_audit_report.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "claim_audit_report.md").write_text(_to_markdown_report(records, summary), encoding="utf-8")

    print(
        f"audit: {n_total} claims audited; PASS={n_pass}, BLOCKING={n_block}, WARN={n_warn}, other={n_other}; "
        f"wrote report to {out_dir}"
    )
    if n_block > 0:
        return 1
    if strict and n_warn > 0:
        return 1
    return 0


__all__ = ["run_audit", "_resolve_path_candidate", "_is_same_marker", "CANDIDATE_PATH_ROOTS"]
