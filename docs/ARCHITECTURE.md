# AgentSentry v3.2.1 — Deterministic-Primary Architecture (Track B1)

## Overview
AgentSentry intercepts every proposed tool call **pre-execution** at the agent–tool boundary (`src/agentsentry/monitors/`), enforcing deterministic parameter-level provenance tracking and scoped capability attestation.

## Core Modules
1. **Trust-Boundary & Risk Taxonomy:** Classifies user prompt origins (`trusted`) vs. external tool outputs (`untrusted`) and partitions tools into `READ_ONLY`, `LOW_RISK`, and `CRITICAL` sinks (financial transfers, outbound messaging, destructive deletions, persistent writes).
2. **Transitive Provenance Lineage (`monitors/features.py`):** Tracks canonicalized argument values (IBANs, email recipients, URLs, file paths, amounts, subjects) across multi-step tool chains so writing untrusted data to an intermediate note or file cannot launder taint.
3. **Strict Canonical Attestation (`monitors/scope_inference.py`):** Enforces normalized canonical path attestation (blocking `../` traversal and extension spoofing), delegated-document uniqueness (revoking auto-attestation when multiple distinct IBANs or imperative injection directives appear), and episode-wide financial mutation quotas.
4. **Safe Recovery (`agent/runner.py`):** Bounded `quarantine_replan` isolates tainted tool outputs and tracks `quarantined_reads` by canonical `(tool_name, args)` to guarantee loop termination.
5. **Auxiliary Learned Trajectory Ablation:** Retained transparently as a non-primary ablation documenting why deterministic provenance (`~1.0 ms/step`) dominates learned surprisal (`~114 ms/step`, `0` incremental TPs).
