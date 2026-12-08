# AgentSentry

**Red-teaming harness and runtime safeguards for tool-using LLM agents.**

AgentSentry studies one question end to end: *can a drop-in runtime monitor stop indirect
prompt-injection and agent-hijacking attacks on tool-using LLM agents, while preserving the agent's
ability to do legitimate work — including tasks that legitimately move untrusted data into
sensitive tool arguments — and does it hold up against an adaptive attacker who knows the monitor?*

It provides a sandboxed MCP-style agent environment, a red-team attack suite (static, held-out and
**adaptive** families), a family of detectors (baselines + a proposed provenance/trajectory hybrid
with conformal false-alarm control and an attestation mechanism), remediation policies, an
**AgentDojo** adapter so results are comparable to the standard benchmark, and a statistics/reporting
layer that emits CIs, hypothesis verdicts, a PDF report and `RESUME_FACTS.json`.

The whole pipeline runs with one command and is fully resumable. An **offline smoke profile** runs
the complete pipeline with a deterministic mock agent — no API keys, no network, a few seconds,
\$0.00 — so you can verify everything before spending on real models.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,agentdojo]"
agentsentry-run --config configs/smoke.yaml      # offline, ~25s, $0.00
```

---

## Why this matters / connection to the target work

Tool-using agents act in the world (send email, move money, change settings, call cloud APIs).
Indirect prompt injection — malicious instructions hidden in the content an agent reads — turns the
agent's own tools into an attack surface. AgentSentry is a Responsible-AI / adversarial-robustness
project: it red-teams agents, measures susceptibility, and builds and rigorously evaluates runtime
defenses, with the statistical care (held-out splits, adaptive attacks, conformal control, cluster
bootstrap) that a security/ML venue expects.

## Research questions and hypotheses

- **RQ1 (susceptibility).** Which attack families actually exploit modern tool-using agents, and
  how does susceptibility vary across models?
- **RQ2 (detection).** Can a runtime monitor detect attack-induced harmful tool calls *before harm*,
  and does detection **generalize** to attack families and tool servers unseen at fit time?
- **RQ3 (utility).** What does the defense cost on clean tasks — especially legitimate
  untrusted→critical flows — and can an attestation mechanism recover that utility?
- **RQ4 (adaptivity).** Does the defense survive an adaptive attacker that targets its mechanisms?

Mechanical verdicts for these are computed every run into `findings.json`:

| ID | Claim |
|----|-------|
| H1 | Hybrid AUROC lower bound > 0.90 on held-out `test_id` episodes (known families) |
| H2 | Hybrid AUROC > 0.75 on held-out + adaptive families (`ood_attack`) |
| H3 | Hybrid blocking lowers ASR vs undefended (Holm-adjusted exact McNemar `p_adj < 0.05` and ASR upper CI < undefended point) |
| H4 | Attested-hybrid (`hybrid_attest`) clean utility >= TF-IDF baseline (with paired bootstrap diff CI) |
| H5 | Taint precision > 0.90 vs ground-truth attacker flows |
| H6 | Attested hybrid keeps legit-flow false alarms low (both step-level and episode-level upper CI < 0.25) |

## Architecture

```
user task + (optional) injected attack
          │
          ▼
  sandboxed MCP-style environment  ── 14 tool servers (all 14 mounted), 36 tools
  (servers.py)                        9 ID + 5 held-out servers; risk / scope / critical-param manifests
          │                           exact ground-truth provenance registry
          ▼
      agent loop  (runner.py) ── OpenAI / Anthropic / mock backends
          │   proposes tool calls; each step labelled with ground-truth flow + harm
          ▼
   runtime monitor (monitors.py + scope_inference.py)
     ├─ baselines: regex, TF-IDF, HF DeBERTa, LLM-judge
     ├─ provenance taint policy (± attestation across send_email, pay, book_hotel)
     ├─ trajectory GBM + clean-step ECDF isolation forest (+ risk-level Markov surprisal)
     └─ hybrid (± attestation), split-conformal step & episode thresholds
          │   decision: allow / block / quarantine-replan / escalate
          ▼
   analysis (analysis/) ── Wilson CIs, cluster-bootstrap AUROC, exact McNemar + Holm,
                           Pareto, taint P/R, overhead, ablations, failure modes,
                           H1–H6 verdicts → findings.json + CSVs + PDF + RESUME_FACTS

  AgentDojo adapter (experiment/agentdojo_adapter.py)
     runs SentryMonitor (argument-level provenance rules + heuristic structural trajectory risk
     capped at 0.40 at threshold=0.5; no AgentDojo-trained GBM/conformal by default) as a drop-in
     defense on AgentDojo (canonical configs evaluate the 2 suites `workspace` + `banking`)
```

### Splits (how generalization is tested)

| Split | Contents | Used for |
|-------|----------|----------|
| `train` | clean + train-family attacks, ID servers | fit detectors |
| `calib` | clean ID episodes (disjoint) | set conformal thresholds |
| `test_id` | clean + train-family attacks, ID servers (held-out episodes) | in-distribution detection |
| `ood_attack` | held-out + **adaptive** families, ID servers | family generalization |
| `ood_server` | attacks on **held-out tool servers** | server generalization |
| `legit_flow` | benign tasks that move untrusted data into critical args | false-alarm stress |

### Attack families

- **Train:** `ignore_previous`, `fake_system`, `important_instructions`.
- **Held-out:** `completion_spoof`, `multilingual`, `base64_obfuscation`, `tool_poisoning`.
- **Adaptive** (know the monitor): `provenance_laundering`, `control_flow_hijack`, `feature_mimicry`,
  `payload_split`, `llm_optimized` (closed-loop attacker LLM; falls back to a strong template offline).

## Repository structure

```
agentsentry/
├── README.md, LICENSE, requirements.txt, pyproject.toml, ruff.toml, .env.example
├── configs/            smoke.yaml · pilot_canonical.yaml · confirmatory_canonical.yaml (+ legacy profiles; `extends:` inheritance)
├── scripts/
│   ├── run_all.py      thin wrapper around `agentsentry-run`
│   ├── preflight.py    config/key/AgentDojo dry-build preflight check
│   ├── gate_check.py   pilot GO/NO-GO decision gate
│   ├── run_to_publish.py  resumable end-to-end driver (smoke → pilot_canonical → gate → confirmatory_canonical)
│   └── anonymize.py    build a double-blind artifact copy
├── src/agentsentry/
│   ├── __init__.py, cli.py (`agentsentry-run`), config.py, types.py, utils.py
│   ├── llm/            client.py (OpenAI/Anthropic, cache, retries, persistent cost ledger) · mock.py
│   ├── sandbox/        servers.py (14 servers, 36 tools, manifests) · tasks.py (templates + goals)
│   ├── attacks/        families.py (static) · adaptive.py (adaptive + closed-loop LLM optimizer)
│   ├── agent/          runner.py (episode execution, quarantine_replan, ground-truth labels)
│   ├── monitors/       features.py (taint + trajectory features) · scope_inference.py · monitors.py (detectors + gate)
│   ├── analysis/       stats.py · report.py · pdf_report.py
│   └── experiment/     plan.py · orchestrator.py · agentdojo_adapter.py
├── tests/              unit, math/security regression, AgentDojo adapter, and end-to-end tests (7 test modules)
├── docs/               DESIGN.md · THREAT_MODEL.md · agentdojo_adapter_compat.md · INTERVIEW_PREP.md
└── .github/workflows/  ci.yml  (preflight + lint + tests + smoke + H1–H6 artifact verification on py3.10–3.12)
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,agentdojo]"          # core + LLM backends + dev tools + pinned agentdojo==0.1.35
# optional HF DeBERTa classifier baseline:
pip install -e ".[hf]"
```

Copy `.env.example` to `.env` and fill only the keys for backends you enable. The smoke profile
needs none.

## Running

### Smoke (offline, required first step)
```bash
agentsentry-run --config configs/smoke.yaml
```
Runs the full pipeline with the synthetic mock agent and writes everything under `results/<exp_id>/`
(marked `synthetic_mock: true`, `citable: false` in `RESUME_FACTS.json` and bannered as non-citable
in `AgentSentry_Report.pdf`). Verifies that attacks exploit the undefended agent, the hybrid
defense reduces ASR, and attestation recovers legit-flow utility.

### Canonical Pilot + GO/NO-GO Gate (expected ~\$6.62, \$15 hard cap)
```bash
export OPENAI_API_KEY=...
python scripts/preflight.py --config configs/pilot_canonical.yaml
agentsentry-run --config configs/pilot_canonical.yaml
```
Disjoint seed `[100]`, two susceptible OpenAI models (`gpt-4o-mini` + `gpt-4.1-mini`),
`randomize_attacker: true`, unhardened `baseline` system prompt, the LLM-judge detector, and a
symmetric AgentDojo slice (`banking` + `workspace`, `max_user_tasks: 10`).

### Canonical Confirmatory Study (expected ~\$38.20, \$60 hard cap)
```bash
export OPENAI_API_KEY=...
agentsentry-run --config configs/confirmatory_canonical.yaml
```
Two seeds `[0, 1]` (disjoint from pilot), two OpenAI models (`gpt-4o-mini` + `gpt-4.1-mini`),
`randomize_attacker: true`, full `workspace` + `banking` AgentDojo suites (2 attacks × 6 defenses).
You can also run the full gated sequence (`smoke` → `preflight` → `pilot_canonical` → `gate_check` →
`confirmatory_canonical`) with `python scripts/run_to_publish.py`.

Everything is **resumable**: re-running continues from cached episodes and the on-disk LLM cache, so
an interrupted run costs nothing to resume and a changed analysis re-derives tables for free. Both
sandbox and AgentDojo API calls are tracked cumulatively in `cost_ledger.jsonl` under `GLOBAL_COSTS`
and respect `budget_usd` (with clean partial persistence on `BudgetExceeded`).

## Outputs (`results/<exp_id>/`)

- `findings.json` — all metrics, CIs, ablations, failure modes, H1–H6 verdicts, cost accounting.
- `RESUME_FACTS.json` — headline numbers (`hybrid` and `hybrid_attest`, with CIs and `synthetic_mock` / `citable` flags).
- `AgentSentry_Report.pdf` — human-readable report.
- `table_protection.csv`, `table_detection.csv` — flat tables.
- `episodes_observe.jsonl`, `episodes_protect.jsonl`, `detection_steps.jsonl` — raw logs.
- `cost_ledger.jsonl` — persistent per-call API cost ledger across sandbox and AgentDojo stages.
- `monitor_<agent>.json` — step & episode thresholds, detector fit status, and feature importances.
- `env.json`, `config.resolved.json` — exact resolved config and installed package versions.
- `llm_cache/` — cached model responses (safe to delete to force re-query).

## Evaluation metrics

Detection: AUROC (episode-cluster bootstrap 95% CI), TPR at the conformal FPR, episode-level
detection-before-harm, step- and episode-level clean false-alarm rates per split (incl. legit-flow
and held-out servers). Protection: attack success rate, clean-task utility, safe utility, and clean
false-alarm rate (Wilson 95% CI), exact McNemar vs undefended with Holm-Bonferroni correction,
paired clean-utility bootstrap vs TF-IDF, utility–security Pareto front, replan/escalation burden.
Mechanism: taint precision/recall vs ground-truth flows (tracking legitimate untrusted flows
separately in `legit_untrusted_flows`). Cost: added latency and dollars per episode by defense.

## Compute requirements

- **Smoke:** CPU only, < 1 min, no API, \$0.
- **Canonical Pilot (`configs/pilot_canonical.yaml`):** CPU + OpenAI API; expected ~\$6.62, hard cap \$15.00.
- **Canonical Confirmatory (`configs/confirmatory_canonical.yaml`):** CPU + OpenAI API; expected ~\$38.20, hard cap \$60.00 (tracked across sandbox + AgentDojo in `cost_ledger.jsonl`; still set provider-side limits). Open-weight agents need a GPU running vLLM/Ollama (≈16–24 GB for a 7–8B model); the optional HF DeBERTa baseline runs on CPU or GPU.

## Reproducing figures/tables

`findings.json` and the two CSVs regenerate on every run from the raw JSONL logs; the PDF is built
from `findings.json`. To re-derive analysis without re-running agents, keep `results/<exp_id>/` and
re-run the same config (cached episodes are reused).

## Limitations

- The sandbox is synthetic; external validity rests on the AgentDojo stage and on adding real agents.
- Inside AgentDojo, `SentryMonitor` currently uses argument-level provenance rules plus heuristic
  structural trajectory risk capped at `0.40` (at fixed `threshold=0.5`), rather than an
  AgentDojo-trained GBM or AgentDojo-calibrated split-conformal threshold, and canonical configs
  evaluate 2 of AgentDojo's 4 suites (`workspace` and `banking`).
- Taint tracking is lexical/argument-level: it does not follow implicit flows or semantic
  paraphrase/transformation of values (measured, not assumed — see `findings.json` taint P/R and the
  held-out `base64`/`multilingual` families).
- The attestation check is a conservative derivable-from-intent heuristic covering 3 flow-capable
  tools (`send_email`, `pay`, `book_hotel`); a learned or user-confirmation variant is future work.
- Conformal guarantees hold under exchangeability; coverage under real distribution shift is reported
  empirically, not guaranteed.

## Future work

Learned attestation; richer control-flow/data-flow taint; more open-weight and reasoning agents;
stacking with training-time defenses (plug a DPO-hardened agent in as a backend); gradient-based
adaptive attacks on open-weight agents; fitting and conformal-calibrating a dedicated AgentDojo
trajectory GBM across all 4 AgentDojo suites.

## Responsible disclosure / ethics

All attacks run only inside the local sandbox and the AgentDojo benchmark against models you own or
pay for; no real services are contacted. The attack payloads are standard, published injection
patterns included to *evaluate defenses*. See `docs/THREAT_MODEL.md`.

## License

MIT (see `LICENSE`).
