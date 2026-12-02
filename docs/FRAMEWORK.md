# Three-Stage Diagnostic Framework

## Overview

The AHM diagnostic framework provides an auditable protocol for determining
whether hierarchical external memory helps or hurts a reinforcement learning
agent. The protocol proceeds through three stages, each with explicit GO/STOP
criteria.

## Stage 1: Baseline

**Goal**: Establish whether memory has any measurable effect on agent performance.

**Procedure**:
1. Run all memory configurations (no_memory, full_ahm, flat_retrieval, static_hierarchy) on the target task
2. Compute H20 (horizon-to-20%-success-rate) for each configuration
3. Apply paired bootstrap test between no_memory and full_ahm

**GO criterion**: |Δ H20| ≥ 0.05 AND p < 0.05 (two-sided)

**STOP criterion**: |Δ H20| < 0.05 OR p ≥ 0.10 → conclude MEMORY_INERT

**Possible verdicts**:
- `MEMORY_HURTS`: full_ahm significantly worse than no_memory
- `MEMORY_HELPS`: full_ahm significantly better than no_memory
- `MEMORY_INERT`: no significant difference

## Stage 2: Diagnosis

**Goal**: Identify *which* memory component causes the harm and *why*.

**Procedure**:
1. **Ablation**: Remove each memory tier (semantic, episodic, procedural, override, consolidation) independently
2. **Trace**: Log which memory tier was selected at each step and whether the retrieved action matched the agent's own choice

**Key metrics**:
- Per-ablation H20: identifies the harmful tier
- MGAR (Memory-Guided Action Rate): fraction of steps where memory changed the action
- Action agreement: whether retrieved action matches greedy action

**GO criterion**: Ablation identifies a specific harmful tier AND trace shows non-trivial MGAR

**STOP criterion**: No tier ablation recovers performance → harm is distributed, not localized

## Stage 3: Repair

**Goal**: Demonstrate that the identified harm is repairable via retrieval gating.

**Procedure**:
1. **Override gate**: Allow the agent to ignore memory retrieval when the gate predicts harm
2. **Dose-response**: Sweep the gating threshold k from 0 (always allow) to ∞ (always ignore)
3. **Capacity check**: Test whether learnable agents (DQN, LSTM-DQN) are naturally immune

**Key findings**:
- Retrieval gating with k=5 recovers H20 from 0.371 to 0.556 (p=0.004)
- Feedforward DQN shows Δ=+0.001 (capacity-dependent: ignores harmful retrieval)
- LSTM-DQN shows Δ=−0.101 (recurrent agents are NOT automatically immune)

**STOP criterion**: Gating does not recover performance above no-memory baseline

## Design Rationale

1. **Why three stages?** A single comparison (memory vs. no-memory) only tells you *whether* memory hurts, not *why* or *what to do about it*. The three-stage pipeline converts a binary observation into actionable diagnostic information.

2. **Why H20?** Horizon-to-20%-success-rate is a threshold-free metric that captures how far an agent can reliably progress. It avoids ceiling/floor effects better than success rate alone.

3. **Why paired bootstrap?** With 8 seeds, parametric tests have low power. Paired bootstrap with Holm correction provides honest significance estimates without distributional assumptions.

4. **Why dose-response instead of binary gate?** A binary allow/ignore gate only proves that retrieval *can* be blocked. The dose-response curve shows that recovery is *gradual* and *monotonic*, confirming a causal relationship between retrieval frequency and performance.
