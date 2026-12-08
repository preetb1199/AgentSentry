# AgentSentry — Runtime Security & Pre-Execution Provenance Baseline for Tool-Using AI Agents

<p align="center">
  <strong>Deterministic parameter-level provenance tracking, canonical capability attestation, and fail-closed tool authorization defending tool-using LLM agents against indirect prompt injection.</strong>
</p>

<p align="center">
  <a href="https://github.com/preetb1199/AgentSentry/actions"><img src="https://img.shields.io/badge/tests-156%20passing-167C80.svg" alt="Tests"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg" alt="Python"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-167C80.svg" alt="MIT License"></a>
  <a href="https://www.preet-baxi.com/AgentSentry/"><img src="https://img.shields.io/badge/release-v3.2.1-1B365D.svg" alt="v3.2.1"></a>
  <a href="https://www.preet-baxi.com/AgentSentry/"><img src="https://img.shields.io/badge/project%20webpage-live-3B6EA5.svg" alt="Project Webpage"></a>
</p>

<p align="center">
  <a href="https://www.preet-baxi.com/AgentSentry/">Project Webpage</a> &middot;
  <a href="docs/AGENTSENTRY_RESEARCH_OVERVIEW.pdf">1-Page Overview (PDF)</a> &middot;
  <a href="docs/MATHEMATICS.md">Mathematical Foundations</a> &middot;
  <a href="docs/ARCHITECTURE.md">Architecture</a> &middot;
  <a href="docs/THREAT_MODEL.md">Threat Model</a> &middot;
  <a href="#offline-quick-start">Quick Start</a>
</p>

---

## Abstract

Tool-using AI agents ingest untrusted external data (emails, web pages, shared notes, MCP tool returns) and translate them into privileged actions such as financial transfers, outbound communications, and file writes. **AgentSentry `v3.2.1`** implements a hardened **deterministic-primary (`Track B1`) runtime security baseline** positioned at the pre-execution tool boundary—tracking value-level provenance transitively across multi-step trajectories, enforcing canonical capability attestation, and failing closed whenever untrusted observations attempt to steer critical sinks.

> **Release Scope & Integrity Notice:** **AgentSentry `v3.2.1`** is an independently audited, open-source research baseline—**not** a peer-reviewed conference paper or production WAF. Negative and null incremental ML-trajectory ablation findings are disclosed transparently alongside verified baseline results. Ongoing follow-up conference research is maintained separately and excluded from this repository.

---

## Verified Baseline Results at a Glance

| Evaluation Regime | Verified Metric | Critical Audit Boundary |
|---|---|---|
| **Core v1 Online Protection (`final-v1`, `n=300`)** | ASR **`11.3% → 0.0%`** (`34/34` blocked); Clean Utility **`99.7%`** (`299/300`) | Controlled synthetic MCP server harness (`gpt-4o-mini`, seed 2026) |
| **Unseen-Server Clean False Alarms (`n=120`)** | **`0.0%` (`0/120`)** vs. **`100.0%` (`120/120`)** for TF-IDF text baseline | Pooled 3-split OOD FA = `1.0%` (`2/210`) |
| **vs. DeBERTa Prompt-Injection Classifier** | `34/34` vs. `3/34` pre-harm recall (exact McNemar **`p = 5.96e-8`**) | `hf_classifier` suffered `31` FN / `24` FP at calibrated threshold |
| **Track B1 Deterministic Primary Ablation** | **`1.000` AUROC**, **`0` clean FAs**, **`~0.9–1.1 ms/step`** | Auxiliary learned trajectory (`hybrid_attest`, `~114 ms/step`) added `0` TPs and `+1/+2` FAs |
| **Hardening Replay (`P5` Banking Fixes)** | **`14/14`** banking bypass traces blocked; **`40/40`** benign traces unblocked | Single-turn offline trace replay (not live adaptive multi-turn attack) |
| **Automated Verification** | **`156 / 156`** tests passing, **`0`** ruff lint errors | `$0.00` offline verification suite |

---

## Architecture & Audited Figures

All figures below are deterministically regenerated offline (`$0.00` API) via `python scripts/regenerate_public_figures.py`:

### Pre-Execution Runtime Security Architecture
![AgentSentry v3.2.1 Architecture](docs/figures/fig01_architecture_pipeline.png)
*([SVG](docs/figures/svg/fig01_architecture_pipeline.svg) · [PDF](docs/figures/pdf/fig01_architecture_pipeline.pdf))*

### Core v1 Detection AUROC & Online Protection Pareto
![Core v1 Detection and Protection](docs/figures/fig02_core_v1_detection_and_protection.png)
*([SVG](docs/figures/svg/fig02_core_v1_detection_and_protection.svg) · [PDF](docs/figures/pdf/fig02_core_v1_detection_and_protection.pdf))*

### Additional Figures (Full Gallery on [Project Webpage](https://www.preet-baxi.com/AgentSentry/))
- **Fig. 3 — Unseen-Server vs. Pooled OOD False Alarms & Attack Family Susceptibility:** [PNG](docs/figures/fig03_unseen_server_false_alarms.png) · [SVG](docs/figures/svg/fig03_unseen_server_false_alarms.svg) · [PDF](docs/figures/pdf/fig03_unseen_server_false_alarms.pdf)
- **Fig. 4 — AgentDojo v1.2.1 Reference & Track B1 Latency Ablation:** [PNG](docs/figures/fig04_agentdojo_and_latency_ablation.png) · [SVG](docs/figures/svg/fig04_agentdojo_and_latency_ablation.svg) · [PDF](docs/figures/pdf/fig04_agentdojo_and_latency_ablation.pdf)

---

## Offline Quick Start

```bash
git clone https://github.com/preetb1199/AgentSentry.git
cd AgentSentry
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

ruff check src tests
pytest -q
python3 scripts/regenerate_public_figures.py
```

## License

Released under the **MIT License** ([`LICENSE`](LICENSE)).
