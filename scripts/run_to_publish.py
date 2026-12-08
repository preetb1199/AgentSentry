#!/usr/bin/env python
"""Master autonomous driver: takes AgentSentry from nothing to publication-grade results in one
command, resuming through crashes and stopping cheaply if the pilot shows no real effect.

Pipeline:
  0. smoke     — offline sanity (mock agent, free). Must produce findings.json.
  1. preflight — config valid, keys present, all AgentDojo pipelines dry-build (no spend).
  2. pilot     — run configs/pilot_canonical.yaml on real models (cheap). Resumable; retried on crash.
  3. gate      — scripts/gate_check on the pilot: does the monitor beat baselines on AgentDojo?
                 GO -> continue. NO-GO -> stop and report (do NOT spend the publication budget).
  4. publish   — run configs/confirmatory_canonical.yaml at full scale. Resumable; retried on crash.
  5. report    — consolidate; print where everything is.

Every stage is idempotent: re-invoking this script continues from the furthest completed stage, and
each run_all invocation resumes from cached episodes/traces, so retries cost nothing.

Usage (typical, unattended):
    python scripts/run_to_publish.py
    python scripts/run_to_publish.py --skip-gate          # force the publish run regardless of pilot
    python scripts/run_to_publish.py --pilot-only         # stop after pilot + gate
    python scripts/run_to_publish.py --max-retries 20
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentsentry.config import experiment_id, load_config  # noqa: E402
from agentsentry.utils import get_logger, write_json  # noqa: E402

log = get_logger("run_to_publish")

PILOT_CONFIG = ROOT / "configs" / "pilot_canonical.yaml"
PUBLISH_CONFIG = ROOT / "configs" / "confirmatory_canonical.yaml"
SMOKE_CONFIG = ROOT / "configs" / "smoke.yaml"


def results_dir(config_path: Path) -> Path:
    cfg = load_config(config_path)
    return Path(cfg["output_dir"]) / experiment_id(cfg)


def _completed(config_path: Path) -> bool:
    """A run is complete when its findings.json exists and, if AgentDojo is enabled, its results too."""
    cfg = load_config(config_path)
    rd = results_dir(config_path)
    if not (rd / "findings.json").exists():
        return False
    if cfg.get("agentdojo", {}).get("enabled"):
        adj = rd / "agentdojo_results.json"
        findings = json.loads((rd / "findings.json").read_text())
        if not adj.exists() and "agentdojo" not in findings:
            return False
    return True


def run_cmd(cmd: list[str]) -> int:
    log.info("$ %s", " ".join(cmd))
    return subprocess.call(cmd)


def run_stage_with_retries(config_path: Path, max_retries: int, backoff: int) -> bool:
    """Invoke run_all for a config, retrying on failure. Resumable, so retries are cheap."""
    if _completed(config_path):
        log.info("stage %s already complete (%s) — skipping", config_path.name, results_dir(config_path))
        return True
    for attempt in range(1, max_retries + 1):
        rc = run_cmd([sys.executable, str(ROOT / "scripts" / "run_all.py"), "--config", str(config_path)])
        if rc == 0 and _completed(config_path):
            log.info("stage %s complete on attempt %d", config_path.name, attempt)
            return True
        log.warning("stage %s attempt %d failed (rc=%d); resuming in %ds", config_path.name, attempt, rc, backoff)
        time.sleep(backoff)
    log.error("stage %s did not complete after %d attempts", config_path.name, max_retries)
    return False


def gate(pilot_dir: Path) -> tuple[bool, dict]:
    sys.path.insert(0, str(ROOT / "scripts"))
    from gate_check import evaluate

    v = evaluate(pilot_dir)
    return v["go"], v


def main() -> int:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-gate", action="store_true", help="Run the publish stage even if the gate says NO-GO.")
    ap.add_argument("--pilot-only", action="store_true", help="Stop after the pilot + gate.")
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--max-retries", type=int, default=15)
    ap.add_argument("--backoff", type=int, default=120)
    args = ap.parse_args()

    progress = ROOT / "run_to_publish.progress.json"
    state = json.loads(progress.read_text()) if progress.exists() else {}

    def save(**kw):
        state.update(kw)
        write_json(progress, state)

    # 0. smoke
    if not args.skip_smoke:
        log.info("=== STAGE 0: offline smoke ===")
        if not run_stage_with_retries(SMOKE_CONFIG, max_retries=2, backoff=5):
            log.error("smoke failed — aborting before any spend.")
            return 1
        save(smoke="done")

    # 1. preflight
    log.info("=== STAGE 1: preflight (keys + dry-build) ===")
    rc = run_cmd([sys.executable, str(ROOT / "scripts" / "preflight.py"), "--config", str(PILOT_CONFIG)])
    if rc != 0:
        log.error("preflight failed — fix the reported issues (usually missing API keys) and re-run.")
        return 1
    save(preflight="done")

    # 2. pilot
    log.info("=== STAGE 2: pilot (pilot_canonical) ===")
    if not run_stage_with_retries(PILOT_CONFIG, args.max_retries, args.backoff):
        return 1
    pilot_dir = results_dir(PILOT_CONFIG)
    save(pilot="done", pilot_dir=str(pilot_dir))

    # 3. gate
    log.info("=== STAGE 3: decision gate ===")
    go, verdict = gate(pilot_dir)
    write_json(pilot_dir / "gate_verdict.json", verdict)
    for r in verdict.get("reasons", []):
        log.info("gate: %s", r)
    save(gate="GO" if go else "NO-GO", gate_verdict=verdict)

    if args.pilot_only:
        log.info("pilot-only: stopping after gate (%s).", "GO" if go else "NO-GO")
        _final_report(pilot_dir, None, go, verdict)
        return 0 if go else 2

    if not go and not args.skip_gate:
        log.warning("GATE = NO-GO. Not spending the publication budget. See reasons above and "
                    "%s. Re-run with --skip-gate to override, or adjust the method and re-pilot.",
                    pilot_dir / "gate_verdict.json")
        _final_report(pilot_dir, None, go, verdict)
        return 2

    # 4. publish
    log.info("=== STAGE 4: publication run ===")
    if not run_stage_with_retries(PUBLISH_CONFIG, args.max_retries, args.backoff):
        return 1
    pub_dir = results_dir(PUBLISH_CONFIG)
    save(publish="done", publish_dir=str(pub_dir))

    # 5. report
    _final_report(pilot_dir, pub_dir, go, verdict)
    return 0


def _final_report(pilot_dir: Path, pub_dir: Path | None, go: bool, verdict: dict) -> None:
    print("\n" + "=" * 60)
    print("AgentSentry run_to_publish — summary")
    print("=" * 60)
    print(f"Pilot results : {pilot_dir}")
    print(f"Gate verdict  : {'GO' if go else 'NO-GO'}")
    for r in verdict.get("reasons", []):
        print("   -", r)
    if pub_dir is not None:
        print(f"Publish results: {pub_dir}")
        try:
            f = json.loads((pub_dir / "findings.json").read_text())
            print(f"Publish API cost (sandbox + AgentDojo, tracked): ${f.get('api_cost_usd', 0):.2f}")
            for h, v in f.get("hypotheses", {}).items():
                status = str(v.get("status", "pass" if v.get("verdict") else "fail")).upper()
                print(f"   {h}: {status}")
            print(f"Report PDF    : {pub_dir / 'AgentSentry_Report.pdf'}")
        except Exception as e:
            print(f"(could not read publish findings: {e})")
    print("Tracked spend is persisted in cost_ledger.jsonl; reconcile final billing against provider dashboards.")


if __name__ == "__main__":
    raise SystemExit(main())
