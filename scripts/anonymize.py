#!/usr/bin/env python
"""Produce an anonymized copy of the repo for double-blind artifact submission.

Copies the repo to a target directory, removing results/, logs/, caches, .env*, *.log and .git,
and scrubbing local home paths (/Users/<user>, /home/<user>) plus custom --scrub old=new tokens
from text files. Review the output before uploading to Anonymous GitHub.

Usage:
    python scripts/anonymize.py --out ../agentsentry_anon --scrub "Author Name=Anonymous"
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {
    ".git", "results", "logs", "__pycache__", ".venv", ".venv-hf", "venv", ".hf_cache",
    ".pytest_cache", ".ruff_cache", "dist", "build", "htmlcov",
}
SKIP_FILES = {".DS_Store", "run_to_publish.progress.json", ".coverage"}
SKIP_SUFFIXES = {".zip", ".log"}
TEXT_SUFFIXES = {
    ".py", ".md", ".txt", ".yaml", ".yml", ".toml", ".cfg",
    ".patch", ".json", ".jsonl", ".csv",
}
HOME_PATH_RE = re.compile(r"/(Users|home)/[^/\s\"'`]+")

# Add author-specific tokens to scrub here before submission (or pass --scrub old=new).
SCRUB: dict[str, str] = {
    # "Your Name": "Anonymous",
    # "youruser": "anon",
}


def scrub_text(text: str, extra_scrub: dict[str, str] | None = None) -> str:
    text = HOME_PATH_RE.sub(r"/\1/anon", text)
    rules = {**SCRUB, **(extra_scrub or {})}
    for old, new in rules.items():
        if old:
            text = re.sub(re.escape(old), new, text)
    return text


def anonymize_repo(root: Path, out: Path, extra_scrub: dict[str, str] | None = None) -> None:
    out = out.resolve()
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing {out}")
    out.mkdir(parents=True)

    for p in root.rglob("*"):
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel.parts):
            continue
        if p.is_dir():
            continue
        if p.name in SKIP_FILES or p.name.startswith(".env") or p.suffix in SKIP_SUFFIXES:
            continue
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix in TEXT_SUFFIXES:
            text = p.read_text(encoding="utf-8", errors="ignore")
            dest.write_text(scrub_text(text, extra_scrub), encoding="utf-8")
        else:
            shutil.copy2(p, dest)


def _parse_scrub(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--scrub expects 'old=new', got {item!r}")
        old, new = item.split("=", 1)
        out[old] = new
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--scrub",
        action="append",
        default=[],
        metavar="OLD=NEW",
        help="Additional literal token replacement (repeatable).",
    )
    args = ap.parse_args(argv)
    extra = _parse_scrub(args.scrub)
    out = Path(args.out).resolve()
    anonymize_repo(ROOT, out, extra_scrub=extra)
    print(f"Anonymized copy written to {out}. Review it, then push to Anonymous GitHub.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
