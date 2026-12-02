"""memory-diagnostics CLI entry point.

Usage:
    python -m memory_diagnostics --help
    python -m memory_diagnostics diagnose --summaries <dir> --out <dir>
    python -m memory_diagnostics table    --summaries <dir> --out <dir>
    python -m memory_diagnostics audit    --claims <claim_to_data.md> --root <repo>

Exit codes:
    0 : PASS
    1 : validation/audit FAIL
    2 : missing input
    3 : redline/risky output path
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .diagnose import run_diagnose
from .table import run_table
from .audit import run_audit
from .adapters import (
    ADAPTER_VERSION,
    list_legacy_summaries,
    normalize_legacy_summary,
)
from .schemas import (
    load_schema,
    validate_payload,
    SCHEMAS_DIR,
)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="memory-diagnostics",
        description="memory-diagnostics foundation CLI (v0.1.0, evidence integrity).",
    )
    p.add_argument(
        "--version", action="store_true",
        help="Print adapter/schema version and exit.",
    )

    sub = p.add_subparsers(dest="command", required=False)

    # diagnose
    pd = sub.add_parser("diagnose", help="Stage 1/2/3 diagnosis from legacy summaries.")
    pd.add_argument("--summaries", type=Path, required=True, help="Dir of accepted summary JSONs (read-only).")
    pd.add_argument("--out", type=Path, required=True, help="Output dir for diagnosis JSONs.")
    pd.add_argument("--task-family", type=str, default=None, help="Filter to a single task family.")
    pd.add_argument("--task-id", type=str, default=None, help="Filter to a single task id.")

    # table
    pt = sub.add_parser("table", help="Generate staging LaTeX/markdown tables (paper-excluded).")
    pt.add_argument("--summaries", type=Path, required=True, help="Dir of accepted summary JSONs.")
    pt.add_argument("--out", type=Path, required=True, help="Staging output dir (must NOT be under paper/).")
    pt.add_argument("--task-family", type=str, default=None, help="Filter to a single task family.")
    pt.add_argument("--format", choices=["latex", "markdown"], default="latex")

    # audit
    pa = sub.add_parser("audit", help="Claim-to-data audit.")
    pa.add_argument("--claims", type=Path, required=True, help="Path to claim_to_data.md.")
    pa.add_argument("--root", type=Path, required=True, help="Repo root for resolving data_link paths.")
    pa.add_argument("--out", type=Path, required=True, help="Output dir for claim_audit_report.{json,md}.")
    pa.add_argument("--strict", action="store_true", help="Treat WARN as FAIL.")

    return p


def _is_under_paper(p: Path) -> bool:
    """Reject any output that targets the paper directory. Per evidence integrity rule.

    Check both POSIX and Windows separators because Path.resolve() uses
    the platform-native separator and we may receive mixed inputs.
    """
    s = str(p.resolve()).lower()
    norm = s.replace("\\", "/")
    return any(seg in norm for seg in ("/paper/latex/", "/paper/v2/", "/paper/archive/"))


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.version or args.command is None:
        print(f"memory-diagnostics {ADAPTER_VERSION}")
        print(f"schemas: {SCHEMAS_DIR}")
        return 0

    if args.command == "diagnose":
        if not args.summaries.exists():
            print(f"ERROR: --summaries dir does not exist: {args.summaries}", file=sys.stderr)
            return 2
        if _is_under_paper(args.out):
            print(f"ERROR: --out path is under paper/ (redline EI-R3): {args.out}", file=sys.stderr)
            return 3
        return run_diagnose(
            summaries_dir=args.summaries,
            out_dir=args.out,
            task_family=args.task_family,
            task_id=args.task_id,
        )

    if args.command == "table":
        if not args.summaries.exists():
            print(f"ERROR: --summaries dir does not exist: {args.summaries}", file=sys.stderr)
            return 2
        if _is_under_paper(args.out):
            print(f"ERROR: --out path is under paper/ (redline EI-R3): {args.out}", file=sys.stderr)
            return 3
        return run_table(
            summaries_dir=args.summaries,
            out_dir=args.out,
            task_family=args.task_family,
            output_format=args.format,
        )

    if args.command == "audit":
        if not args.claims.exists():
            print(f"ERROR: --claims file does not exist: {args.claims}", file=sys.stderr)
            return 2
        if _is_under_paper(args.out):
            print(f"ERROR: --out path is under paper/ (redline EI-R3): {args.out}", file=sys.stderr)
            return 3
        return run_audit(
            claims_path=args.claims,
            root=args.root,
            out_dir=args.out,
            strict=args.strict,
        )

    print(f"ERROR: unknown command: {args.command}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
