"""memory-diagnostics: minimal provenance and diagnosis CLI for hierarchical
associative memory experiments.

Evidence integrity foundation. v1.0 (2026-06-02).
Three CLI subcommands:
    diagnose : Stage 1/2/3 diagnosis from legacy summaries.
    table    : Regenerate staging LaTeX tables (no paper writes).
    audit    : Claim-to-data audit (legacy claim_to_data.md compatible).

This package is a *foundation*; it does not run experiments and does not
edit the paper. It only reads accepted summaries and writes to the
`evidence_chain/analysis/` namespace.
"""
__version__ = "0.1.0"
