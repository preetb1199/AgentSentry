"""Logging, hashing, JSONL I/O and seeding helpers."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import random
import subprocess
import sys
from collections.abc import Iterable, Iterator
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import numpy as np

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=os.environ.get("AGENTSENTRY_LOG", "INFO"), format=LOG_FORMAT)
    return logging.getLogger(name)


def stable_hash(obj: Any, n: int = 16) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:n]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))


def rng_for(*parts: Any) -> random.Random:
    """Deterministic RNG derived from arbitrary key parts (independent of global state)."""
    return random.Random(int(stable_hash(parts, 12), 16))


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]], append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a" if append else "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue  # tolerate a truncated last line after a crash


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {"python": sys.version, "platform": platform.platform()}
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        info["git_commit"] = None
    for pkg in (
        "agentsentry",
        "agentdojo",
        "openai",
        "anthropic",
        "scikit-learn",
        "scipy",
        "reportlab",
        "python-dotenv",
        "numpy",
        "pandas",
        "pyyaml",
        "transformers",
    ):
        try:
            info[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            if pkg == "agentsentry":
                from . import __version__

                info[pkg] = __version__
            else:
                info[pkg] = None
        except Exception:
            info[pkg] = None
    return info
