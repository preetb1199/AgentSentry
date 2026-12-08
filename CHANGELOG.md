# Changelog — AgentSentry

## v3.2.1 (2026-12) — Public Baseline Release
- Adopted **Track B1** deterministic provenance + scoped attestation as primary runtime enforcement (`~1.0 ms/step`, `1.000` replay AUROC).
- Hardened canonical path attestation, structured YAML/JSON parsing, delegated-document uniqueness, episode financial mutation quotas, and `quarantine_replan` loop termination.
- Added deterministic 300-DPI public figure suite (`scripts/regenerate_public_figures.py`), 1-page overview PDF, and GitHub Pages site.
- Verified `156/156` offline tests and `0` ruff lint issues.
