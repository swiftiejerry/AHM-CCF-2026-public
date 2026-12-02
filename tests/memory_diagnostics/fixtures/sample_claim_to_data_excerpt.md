# Claim-to-Data Test Fixture (synthetic)

This file mirrors the structure of the claim_to_data.md audit file.
It must NOT be used as a real claim file; it exists only to exercise the
audit CLI.

## Section 4.1 — Navigation (test rows)

| # | claim | metric | summary_json | scope | n | review_status | paper_uses_value |
|---|-------|--------|--------------|-------|---|---------------|------------------|
| T.1.1 | no_memory H20=0.7275 | avg_H20 | `tests/memory_diagnostics/fixtures/sample_summary_g15.json` | g15 shuffled-goal, seeds 42-49 | 8 | REVIEWED | YES |
| T.1.2 | full_ahm H20=0.3713 | avg_H20 | `tests/memory_diagnostics/fixtures/sample_summary_g15.json` | g15 shuffled-goal, seeds 42-49 | 8 | REVIEWED | YES |

## Section 4.2 — Anti-delegation (test rows)

| # | claim | metric | summary_json | scope | n | review_status | paper_uses_value |
|---|-------|--------|--------------|-------|---|---------------|------------------|
| T.2.1 | tmaze no_memory H20=0.4725 | avg_H20 | `tests/memory_diagnostics/fixtures/sample_summary_tmaze_cl5.json` | tmaze_cl5, seeds 42-49 | 8 | REVIEWED | YES |

## Section 4.3 — Stale path (intentionally BLOCKING)

| # | claim | metric | summary_json | scope | n | review_status | paper_uses_value |
|---|-------|--------|--------------|-------|---|---------------|------------------|
| T.3.1 | bogus metric | avg_H20 | `tests/memory_diagnostics/fixtures/does_not_exist.json` | n/a | 0 | PENDING | NO |
