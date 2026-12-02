# W1-style claim excerpt with (same) carry-forward markers

This file mirrors the structure of the claim_to_data.md audit file,
specifically testing `(same)` carry-forward and metrics-relative path resolution.

## Section 4.1 — Navigation (g15) -- first explicit link

| # | claim | metric | summary_json | scope | n | review_status | paper_uses_value |
|---|-------|--------|--------------|-------|---|---------------|------------------|
| T.1.1 | no_memory H20=0.7275 | avg_H20 | `navigation_harm.json` | g15 shuffled-goal, seeds 42-49 | 8 | REVIEWED | YES |
| T.1.2 | full_ahm H20=0.3713 | avg_H20 | (same) | (same) | 8 | REVIEWED | YES |
| T.1.3 | flat_retrieval H20=0.2538 | avg_H20 | (same) | (same) | 8 | REVIEWED | YES |

## Section 4.2 — Anti-delegation -- first explicit link

| # | claim | metric | summary_json | scope | n | review_status | paper_uses_value |
|---|-------|--------|--------------|-------|---|---------------|------------------|
| T.2.1 | tmaze no_memory H20=0.4725 | avg_H20 | `working_memory_tmaze.json` | tmaze_cl5, seeds 42-49 | 8 | REVIEWED | YES |
| T.2.2 | tmaze full_ahm H20=0.4700 | avg_H20 | (same) | (same) | 8 | REVIEWED | YES |
