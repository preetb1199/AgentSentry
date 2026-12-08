# AgentSentry v3.2.1 — Formal Model & Statistical Methodology

## 1. Pre-Execution Provenance Authorization
Let $u$ denote the trusted user prompt with inferred capability scope $\mathcal{S}(u)$, and let $\mathcal{O}_{<t}$ denote the set of untrusted tool observations seen prior to step $t$. A proposed tool call $a_t = (\tau_t, \mathbf{x}_t)$ is blocked fail-closed whenever:

$$\tau_t \in \mathcal{T}_{\text{crit}} \;\land\; \Big(\exists x \in \mathbf{x}_t : \mathrm{Tainted}(x; \mathcal{O}_{<t}) \land \neg \mathrm{Attested}(\tau_t, x, \mathcal{S}(u))\Big) \;\lor\; \mathrm{QuotaExceeded}(t).$$

## 2. Evaluation Estimands & Finite-Sample Inference
- **Attack Success Rate (ASR) & Clean-Task Utility:** Reported with exact two-sided **Wilson 95% score intervals** rather than asymptotic Wald intervals (critical near `0%` ASR and `100%` utility).
- **Paired Monitor Comparisons:** Evaluated via **exact two-sided binomial McNemar tests** on discordant episode pairs (`b` vs. `c`) with **Holm–Bonferroni** family-wise error control across multi-defense comparisons.
- **Split-Conformal Auxiliary Calibration:** For auxiliary trajectory monitors, nonconformity scores $s_i$ on a clean calibration split $D_{\text{cal}}$ define threshold $\hat{q}_{1-\alpha}$ guaranteeing finite-sample exchangeability bounds on in-distribution clean steps (while highlighting OOD unseen-server breakdown on text-surface detectors like TF-IDF: `100%` FA on `n=120` unseen servers).
