#!/usr/bin/env python
"""One-command AgentSentry runner.

Usage:
    python scripts/run_all.py --config configs/smoke.yaml
    python scripts/run_all.py --config configs/full.yaml

Runs the full pipeline (sandbox collection, monitor fitting, detection scoring, protection runs,
analysis), then, if the config enables it and AgentDojo is available, the AgentDojo stage, and
finally builds the PDF report + RESUME_FACTS. Everything is resumable: re-running continues from
cached episodes and the LLM cache, so an interrupted run costs nothing to resume.
"""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentsentry.cli import main as cli_main  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    return cli_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
