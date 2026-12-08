#!/usr/bin/env python
"""Preflight checks run before any paid stage: config validity, required API keys, and an offline
dry-build of every AgentDojo pipeline (the step that caught the API-shape crashes last time).

Exit 0 if safe to spend; non-zero with a clear reason otherwise.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentsentry.config import load_config  # noqa: E402
from agentsentry.utils import get_logger  # noqa: E402

log = get_logger("preflight")


def main() -> int:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    problems: list[str] = []

    # 1. Required API keys for the configured agents + judge + provider poller.
    needed = set()
    for a in cfg["agents"]:
        if a["backend"] in ("openai_compat", "anthropic"):
            needed.add(a.get("api_key_env", "OPENAI_API_KEY"))
    judge = cfg.get("detection", {}).get("judge")
    if judge:
        needed.add(judge.get("api_key_env", "OPENAI_API_KEY"))
    if cfg.get("provider_poll_openrouter"):
        needed.add(str(cfg.get("provider_poll_api_key_env", "OPENROUTER_API_KEY")))
    for env in sorted(needed):
        if not os.environ.get(env):
            problems.append(f"missing API key env var: {env}")

    # 2. Optional ML detector dependencies (hf_deberta requires transformers + torch).
    det_names = [str(d) for d in cfg.get("detection", {}).get("detectors", [])]
    prot_defs = [str(d).split(":", 1)[0] for d in cfg.get("protection", {}).get("defenses", [])]
    if "hf_deberta" in det_names or "hf_deberta" in prot_defs:
        for pkg in ("transformers", "torch"):
            try:
                __import__(pkg)
            except Exception as e:
                problems.append(f"hf_deberta enabled but cannot import {pkg}: {type(e).__name__}: {e}")

    # 3. AgentDojo dry-build (only if that stage is enabled and the library is importable).
    if cfg.get("agentdojo", {}).get("enabled"):
        try:
            from agentsentry.experiment import agentdojo_adapter as ad
        except Exception as e:
            problems.append(f"cannot import agentdojo adapter: {e}")
            ad = None
        if ad and ad.available():
            default_defenses = cfg["agentdojo"].get("defenses", [])
            model_defenses = cfg["agentdojo"].get("model_defenses", {})
            threshold = float(cfg["agentdojo"].get("monitor_threshold", 0.5))
            built = 0
            for spec in cfg["agents"]:
                if spec["backend"] != "openai_compat":
                    continue
                defenses = model_defenses.get(spec["name"], default_defenses)
                for d in defenses:
                    try:
                        p = ad.build_pipeline(spec, d, threshold=threshold)
                        assert getattr(p, "name", None)
                        built += 1
                    except Exception as e:
                        problems.append(f"AgentDojo pipeline build failed [{spec['name']}/{d}]: "
                                        f"{type(e).__name__}: {e}")
            log.info("dry-built %d AgentDojo pipelines", built)
        elif ad:
            log.warning("agentdojo not importable; the AgentDojo stage will be skipped at runtime.")

    if problems:
        print("PREFLIGHT FAILED:")
        for p in problems:
            print(" -", p)
        return 1
    print("PREFLIGHT OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
