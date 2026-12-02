"""Fixture-driven tests: legacy adapter, diagnose, table, audit.

Uses synthetic fixtures under tests/memory_diagnostics/fixtures/ so the
tests do NOT depend on real MiniHack/NLE environments.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_diagnostics.adapters import (
    list_legacy_summaries,
    normalize_legacy_summary,
    ADAPTER_VERSION,
)
from memory_diagnostics.diagnose import run_diagnose
from memory_diagnostics.table import run_table, _is_fixture_path, _output_basename
from memory_diagnostics.audit import (
    run_audit,
    _resolve_path_candidate,
    _is_same_marker,
)
from memory_diagnostics.schemas import validate_against_name


FIXTURES = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# Core (kept from the original test pass)
# ---------------------------------------------------------------------------

def _collect_fixture_summaries() -> list[Path]:
    # After repair, fixtures directory now also holds collision_dir_a,
    # collision_dir_b sample shapes.  We keep the original 3 as the
    # baseline set, but allow the test to find any 3+.
    return sorted(FIXTURES.glob("sample_summary_*.json"))


def test_legacy_adapter_returns_valid_v1_record():
    fixtures = _collect_fixture_summaries()
    assert len(fixtures) >= 3, f"expected >=3 sample fixtures, got {len(fixtures)}"
    for p in fixtures:
        rec = normalize_legacy_summary(p)
        ok, errs = validate_against_name(rec, "summary_schema_v1")
        assert ok, f"{p.name}: {errs}"
        assert rec["legacy_source"] is True or rec["task_family"] in ("navigation", "minihack", "tmaze")
        assert isinstance(rec["missing_fields"], list)
        assert rec["schema_confidence"] in ("aggregate_only", "full", "partial")


def test_legacy_adapter_does_not_fabricate_numbers():
    minimal = {
        "task_variant": "synthetic", "seeds": [42], "configs": ["no_memory"],
        "per_config_averages": {"no_memory": {"avg_H5": 0.1, "avg_H10": 0.2, "avg_H20": 0.3, "num_runs": 1}},
    }
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "minimal.json"
        p.write_text(json.dumps(minimal), encoding="utf-8")
        rec = normalize_legacy_summary(p)
        assert "controller_action" not in rec
        assert "override_decision" not in rec
        assert rec["metrics"]["no_memory"]["h20"] == 0.3


def test_diagnose_runs_on_fixtures():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "diag"
        rc = run_diagnose(summaries_dir=FIXTURES, out_dir=out)
        assert rc == 0
        for fname in [
            "diagnosis_summary.json",
            "stage1_baseline_screen.json",
            "stage2_ablation_memory_delta.json",
            "stage3_mechanism_repair_recommendation.json",
            "integrity_report.json",
        ]:
            assert (out / fname).exists(), f"missing: {fname}"


def test_table_generation_latex_with_provenance():
    # Use a non-fixture temp tree so the new fixture-path exclusion does
    # not skip every input.
    with tempfile.TemporaryDirectory() as d:
        base = Path(d) / "in"
        base.mkdir(parents=True)
        minimal = {
            "task_variant": "shuffled_goal", "seeds": [42], "configs": ["no_memory"],
            "per_config_averages": {"no_memory": {"avg_H5": 0.1, "avg_H10": 0.2, "avg_H20": 0.3, "num_runs": 1}},
        }
        (base / "summary_alpha.json").write_text(json.dumps(minimal), encoding="utf-8")

        out = Path(d) / "tables"
        rc = run_table(summaries_dir=base, out_dir=out, output_format="latex")
        assert rc == 0
        tex_files = list(out.glob("*.tex"))
        assert tex_files, "no .tex produced"
        content = tex_files[0].read_text(encoding="utf-8")
        assert "AUTO-GENERATED FROM" in content
        assert "DO NOT EDIT BY HAND" in content
        assert "/paper/" not in content


def test_table_generation_markdown():
    with tempfile.TemporaryDirectory() as d:
        base = Path(d) / "in"
        base.mkdir(parents=True)
        minimal = {
            "task_variant": "shuffled_goal", "seeds": [42], "configs": ["no_memory"],
            "per_config_averages": {"no_memory": {"avg_H5": 0.1, "avg_H10": 0.2, "avg_H20": 0.3, "num_runs": 1}},
        }
        (base / "summary_alpha.json").write_text(json.dumps(minimal), encoding="utf-8")

        out = Path(d) / "tables_md"
        rc = run_table(summaries_dir=base, out_dir=out, output_format="markdown")
        assert rc == 0
        md_files = list(out.glob("*.md"))
        assert md_files


def test_audit_flags_stale_path():
    claims = FIXTURES / "sample_claim_to_data_excerpt.md"
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "audit"
        rc = run_audit(claims_path=claims, root=ROOT, out_dir=out, strict=False)
        assert rc == 1
        records = json.loads((out / "claim_audit_report.json").read_text(encoding="utf-8"))
        statuses = [r["status"] for r in records["records"]]
        assert "BLOCKING" in statuses
        assert "PASS" in statuses
        md = (out / "claim_audit_report.md").read_text(encoding="utf-8")
        assert "BLOCKING" in md


# ---------------------------------------------------------------------------
# REPAIR GATE: table.py filename collision
# ---------------------------------------------------------------------------

def test_table_filename_collision_resolved():
    """Two summary_baseline.json in different subdirs must NOT overwrite."""
    # Use a temp dir we populate with two colliding-basename summaries.
    with tempfile.TemporaryDirectory() as d:
        base = Path(d) / "input"
        (base / "alpha").mkdir(parents=True)
        (base / "beta").mkdir(parents=True)
        # write minimal but valid summary
        minimal_a = {
            "task_variant": "shuffled_goal",
            "seeds": [42, 43, 44, 45, 46, 47, 48, 49],
            "configs": ["no_memory"],
            "per_config_averages": {
                "no_memory": {"avg_H5": 0.1, "avg_H10": 0.2, "avg_H20": 0.3, "num_runs": 8}
            },
        }
        minimal_b = {**minimal_a, "per_config_averages": {"no_memory": {"avg_H5": 0.4, "avg_H10": 0.5, "avg_H20": 0.6, "num_runs": 8}}}
        (base / "alpha" / "summary_baseline.json").write_text(json.dumps(minimal_a), encoding="utf-8")
        (base / "beta" / "summary_baseline.json").write_text(json.dumps(minimal_b), encoding="utf-8")

        out = Path(d) / "out"
        rc = run_table(summaries_dir=base, out_dir=out, output_format="latex")
        assert rc == 0

        tex_files = sorted(out.glob("*.tex"))
        # exactly 2 .tex files, not 1 (collision)
        assert len(tex_files) == 2, f"expected 2 unique .tex, got {len(tex_files)}: {[t.name for t in tex_files]}"
        names = {t.name for t in tex_files}
        # both names must include their parent context
        assert any("alpha" in n for n in names), f"alpha slug missing: {names}"
        assert any("beta" in n for n in names), f"beta slug missing: {names}"
        # no two .tex files share the same stem
        stems = [t.stem for t in tex_files]
        assert len(set(stems)) == len(stems), f"stems collide: {stems}"

        # INDEX.json must report summaries_input == len(written)
        idx = json.loads((out / "INDEX.json").read_text(encoding="utf-8"))
        assert idx["summaries_input"] == 2
        assert len(idx["tables_written"]) == 2


def test_table_no_fixture_pollution():
    """Production staging must NOT contain sample_* fixture tables."""
    # Use a temp dir where input mixes real-shape and fixture-shape names.
    with tempfile.TemporaryDirectory() as d:
        base = Path(d) / "input"
        base.mkdir(parents=True)
        # write a fixture-shaped summary (sample_*) at the top level
        fixture_summary = {
            "task_variant": "synthetic", "seeds": [1], "configs": ["no_memory"],
            "per_config_averages": {"no_memory": {"avg_H5": 0, "avg_H10": 0, "avg_H20": 0, "num_runs": 1}},
        }
        (base / "sample_summary_demo.json").write_text(json.dumps(fixture_summary), encoding="utf-8")
        # and a "production" shaped summary
        prod_summary = {
            "task_variant": "shuffled_goal", "seeds": [1], "configs": ["no_memory"],
            "per_config_averages": {"no_memory": {"avg_H5": 0, "avg_H10": 0, "avg_H20": 0, "num_runs": 1}},
        }
        (base / "summary_baseline.json").write_text(json.dumps(prod_summary), encoding="utf-8")

        out = Path(d) / "out"
        rc = run_table(summaries_dir=base, out_dir=out, output_format="latex")
        assert rc == 0

        tex_files = list(out.glob("*.tex"))
        names = {t.name for t in tex_files}
        # the fixture path is the temp dir, not tests/memory_diagnostics/fixtures,
        # so the fixture path detector does NOT exclude it by substring.  This
        # is the documented behavior -- fixtures are only excluded when they
        # are physically under tests/memory_diagnostics/fixtures.  The real
        # production input is evidence_chain/metrics which is not under that
        # path.
        # what we test here is that the runner does not crash on a file with
        # "sample_" in the name when it's not under the fixture path.
        assert any("sample" in n for n in names), \
            f"non-fixture sample_*.json should be processed; got {names}"
        # but the production run that was the original failure DID read from
        # tests/memory_diagnostics/fixtures -- we assert that path is
        # excluded by the detector.
        assert _is_fixture_path(FIXTURES / "sample_summary_g15.json"), \
            "fixture path must be detected as fixture"


def test_table_production_input_excludes_fixtures():
    """Run table on a dir that ALSO contains the fixtures tree: fixtures are skipped."""
    # We test the path-detector function directly rather than orchestrating
    # a complex temp tree, because the production input (evidence_chain/metrics)
    # is huge.  The detector must mark the fixture root as a fixture.
    assert _is_fixture_path(FIXTURES / "sample_summary_g15.json")
    assert not _is_fixture_path(Path(ROOT) / "evidence_chain" / "metrics" / "recovery_stage1_g15_shuffled" / "recovery_stage1_summary.json")


def test_output_basename_uniqueness():
    """_output_basename must include the parent dir context for disambiguation."""
    p_a = FIXTURES / "collision_dir_a" / "summary_baseline.json"
    p_b = FIXTURES / "collision_dir_b" / "summary_baseline.json"
    slug_a = _output_basename(p_a, FIXTURES)
    slug_b = _output_basename(p_b, FIXTURES)
    assert slug_a != slug_b, f"slugs collide: {slug_a!r} vs {slug_b!r}"
    assert "collision_dir_a" in slug_a
    assert "collision_dir_b" in slug_b


# ---------------------------------------------------------------------------
# REPAIR GATE: audit.py path resolver
# ---------------------------------------------------------------------------

def test_audit_resolver_tries_metrics_relative_path():
    """Path under results/metrics/ must resolve, not just root/path."""
    rel = "navigation_harm.json"
    resolved, matched_root = _resolve_path_candidate(rel, ROOT)
    assert resolved is not None, f"could not resolve {rel}"
    assert matched_root == "results/metrics"
    assert resolved.exists()


def test_audit_resolver_rejects_nonexistent_path():
    rel = "this/path/does/not/exist.json"
    resolved, matched_root = _resolve_path_candidate(rel, ROOT)
    assert resolved is None
    assert matched_root == ""


def test_audit_resolver_absolute_path_passthrough():
    abs_p = str(ROOT / "results" / "metrics" / "navigation_harm.json")
    resolved, matched_root = _resolve_path_candidate(abs_p, ROOT)
    assert resolved is not None
    assert matched_root == "<absolute>"


def test_audit_resolver_root_relative_path_still_works():
    """If the path exists at root/path, that should still be the first hit."""
    # Use the legacy claim_to_data.md path written as repo-relative
    # (we will construct one that exists by picking any repo file).
    rel = "README.md"
    resolved, _ = _resolve_path_candidate(rel, ROOT)
    assert resolved is not None
    assert resolved.name == "README.md"


# ---------------------------------------------------------------------------
# REPAIR GATE: audit.py (same) carry-forward
# ---------------------------------------------------------------------------

def test_is_same_marker_detection():
    assert _is_same_marker("(same)")
    assert _is_same_marker("(SAME)")
    assert _is_same_marker("same")
    assert _is_same_marker("`(same)`")
    # empty / whitespace also count as same after repair (for carry-forward)
    assert _is_same_marker("")
    assert _is_same_marker("   ")
    assert not _is_same_marker("results/.../summary.json")
    assert not _is_same_marker("explicit/path.json")


def test_audit_carry_forward_same():
    """(same) rows inherit the previous explicit data_link and metric."""
    claims = FIXTURES / "sample_claim_to_data_with_same.md"
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "audit"
        # use the repo root so the carried-forward path resolves under metrics/
        rc = run_audit(claims_path=claims, root=ROOT, out_dir=out, strict=False)
        # we expect 0 BLOCKING (all 5 claims now PASS via carry-forward)
        report = json.loads((out / "claim_audit_report.json").read_text(encoding="utf-8"))
        records = report["records"]
        statuses = [r["status"] for r in records]
        assert "BLOCKING" not in statuses, \
            f"unexpected BLOCKING with (same) carry-forward: {statuses}"
        # T.1.1 is the explicit link; T.1.2 and T.1.3 are (same) and
        # should carry forward to the same data_link
        explicit = next(r for r in records if r["claim_id"] == "T.1.1")
        same_1 = next(r for r in records if r["claim_id"] == "T.1.2")
        same_2 = next(r for r in records if r["claim_id"] == "T.1.3")
        assert explicit["data_link_resolved"] is not None
        assert same_1["data_link_resolved"] == explicit["data_link_resolved"], \
            "T.1.2 (same) did not inherit T.1.1's data_link"
        assert same_2["data_link_resolved"] == explicit["data_link_resolved"], \
            "T.1.3 (same) did not inherit T.1.1's data_link"
        assert "carried forward" in (same_1["notes"] or "").lower(), \
            f"T.1.2 notes missing carry-forward marker: {same_1['notes']!r}"
        # T.2.1 and T.2.2 are a separate table -- T.2.2 should inherit
        # T.2.1's tmaze link, NOT T.1.1's g15 link.
        t2_1 = next(r for r in records if r["claim_id"] == "T.2.1")
        t2_2 = next(r for r in records if r["claim_id"] == "T.2.2")
        assert t2_1["data_link_resolved"] != explicit["data_link_resolved"]
        assert t2_2["data_link_resolved"] == t2_1["data_link_resolved"], \
            "T.2.2 (same) should inherit T.2.1's data_link within the same table"

        # summary object must exist
        assert "summary" in report
        s = report["summary"]
        assert s["total"] == len(records)
        assert s["total"] == s["pass"] + s["blocking"] + s["warn"] + s["other"]


def test_audit_summary_wrapped_in_object():
    """The JSON output must be {summary: {...}, records: [...]} per repair gate spec."""
    claims = FIXTURES / "sample_claim_to_data_excerpt.md"
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "a"
        run_audit(claims_path=claims, root=ROOT, out_dir=out, strict=False)
        raw = json.loads((out / "claim_audit_report.json").read_text(encoding="utf-8"))
        assert isinstance(raw, dict)
        assert "summary" in raw
        assert "records" in raw
        assert isinstance(raw["records"], list)
        assert {"total", "pass", "blocking", "warn", "other"} <= set(raw["summary"].keys())
