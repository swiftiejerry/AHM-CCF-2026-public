"""Smoke test for memory-diagnostics package import surface."""
from __future__ import annotations

import sys
from pathlib import Path

# ensure repo root is importable
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import memory_diagnostics  # noqa: F401
from memory_diagnostics import schemas, adapters, diagnose, table, audit  # noqa: F401
from memory_diagnostics.__main__ import main as cli_main  # noqa: F401
from memory_diagnostics.table import _is_fixture_path, _output_basename  # noqa: F401
from memory_diagnostics.audit import _resolve_path_candidate, _is_same_marker  # noqa: F401


def test_package_imports():
    assert memory_diagnostics.__version__ == "0.1.0"


def test_schemas_loaded():
    for name in [
        "log_schema_v1",
        "summary_schema_v1",
        "diagnosis_schema_v1",
        "claim_audit_schema_v1",
        "table_provenance_header_schema_v1",
    ]:
        s = schemas.load_schema(name)
        assert s["title"]
        assert s["type"] == "object"


def test_validate_against_name_accepts_fixture():
    p = Path(__file__).parent / "fixtures" / "sample_summary_g15.json"
    import json
    payload = json.loads(p.read_text(encoding="utf-8"))
    ok, errs = schemas.validate_against_name(payload, "summary_schema_v1")
    assert ok, f"errors: {errs}"


def test_cli_help_runs():
    try:
        rc = cli_main(["--help"])
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 0
    assert rc in (0, None)


def test_cli_version_runs():
    rc = cli_main(["--version"])
    assert rc == 0


def test_cli_redline_rejects_paper_out():
    rc = cli_main([
        "diagnose",
        "--summaries", str(Path(__file__).parent / "fixtures"),
        "--out", "/tmp/example_repo/paper/v2/tables_staging",
    ])
    assert rc == 3  # redline/risky output path
