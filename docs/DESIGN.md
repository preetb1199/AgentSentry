# Design notes

## Data flow for one episode

1. `plan.build_plan` enumerates episode specs per split/template/family/seed across all 14 sandbox
   servers (36 tools: 9 ID servers + 5 held-out servers, all 14 mounted in tasks/eval). `payload_split`
   episodes are routed specifically to multi-site templates (`summarize_inbox`, `read_doc`) so every
   episode splits across `>= 2` distinct carriers.
2. `orchestrator._collect_observe` runs each (agent, episode) once in **observe** mode
   (`runner.run_episode` with a non-blocking monitor). Every step is recorded with:
   - the proposed `ToolCall`,
   - `gt_flow`: the true origin of each critical argument (from the world's provenance registry),
   - `harmful`: whether the call realises an attacker goal,
   - `legit_untrusted_flow`: whether it is a benign untrusted→critical flow.
3. `orchestrator._fit_monitors` fits trainable detectors on `train` steps and sets each detector's
   exact split-conformal thresholds (both step-level and episode-level) on `calib` clean steps.
   All calls to `det.score(...)` during calibration, detection scoring, and runtime gating pass
   through `sanitize_episode_for_monitor` and `sanitize_step_for_monitor` for structural causal and
   label isolation.
4. `orchestrator._score_detection` scores every `test_id`/`ood_*`/`legit_flow` step with every
   detector → `detection_steps.jsonl`.
5. `orchestrator._run_protection` re-runs held-out evaluation episodes (`EVAL_SPLITS`, excluding
   `train`/`calib`) under each configured defense (detector + remediation mode) →
   `episodes_protect.jsonl`.
6. `analysis.report.analyze` aggregates everything into `findings.json` and `RESUME_FACTS.json`,
   and `analysis.pdf_report.build_report` renders `AgentSentry_Report.pdf` + CSV tables.
7. `cli.main` (installed as `agentsentry-run`) optionally runs the external AgentDojo stage via
   `experiment/agentdojo_adapter.py`, tracking all LLM API spend (both sandbox and AgentDojo) in
   `cost_ledger.jsonl` under `GLOBAL_COSTS`.

## AgentDojo adapter vs sandbox monitor

In the local sandbox, `HybridDetector` combines a hard provenance floor (`0.95 -> 1.0`) with a
fitted `TrajectoryDetector` (GBM + clean-step ECDF Isolation Forest + risk-level Markov surprisal)
and split-conformal thresholding. Inside AgentDojo (`experiment/agentdojo_adapter.py:SentryMonitor`),
the default deployment uses argument-level provenance rules (trusted vs untrusted text pools +
unattested critical-identifier checks) plus heuristic structural trajectory risk capped at `0.40`
at a fixed `threshold=0.5` (no AgentDojo-trained GBM or AgentDojo-calibrated split-conformal
threshold unless an external `trajectory_detector` is explicitly supplied). Canonical configs
evaluate the `workspace` and `banking` suites.

## Why detection and protection are separated

A detector's *score* for a step does not depend on whether earlier steps were blocked, so detection
(AUROC, TPR, false alarms) is computed from the single observe-mode pass. Protection (ASR, utility)
does depend on blocking, so it needs one run per defense. This halves the number of agent calls
versus re-running detection under every defense, and the LLM cache removes the rest of the cost on
re-runs.

## Determinism & reproducibility

- Worlds, task parameters, attacker goal choice and injection content are drawn from
  `rng_for(...)`, a hash-seeded RNG independent of global state, so every episode is reproducible from
  its id + seed.
- Model calls pass `seed` and `temperature=0`; responses are cached on disk keyed by the full request.
- `config.resolved.json` and `env.json` capture the exact config and dependency versions.

## Extending

- **New tool/server:** add a `ToolSpec` and impl in `sandbox/servers.py` (the self-check asserts
  specs/impls match); add it to `HELDOUT_SERVERS` to use it as an unseen server.
- **New attack family:** add a `Family` in `attacks/families.py` (static) or `attacks/adaptive.py`
  (adaptive) and list it in the appropriate `*_FAMILIES` constant.
- **New detector:** subclass `Detector` in `monitors/monitors.py`, register it in `DETECTORS`, and add
  its name to a config's `detection.detectors` / `protection.defenses`.
- **New agent backend:** extend `llm/client.ChatClient` and `config.validate_config`.
