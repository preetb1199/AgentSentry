"""Tests for the pilot->publish decision gate."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gate_check import evaluate  # noqa: E402


def _write(tmp, runs):
    (tmp / "findings.json").write_text(json.dumps({"hypotheses": {}}))
    (tmp / "agentdojo_results.json").write_text(json.dumps({"runs": runs}))
    return tmp


def _row(model, suite, defense, attack, asr, util):
    return {"model": model, "suite": suite, "defense": defense, "attack": attack,
            "targeted_asr": asr, "benign_utility": util, "n": 50}


def test_go_when_monitor_beats_baselines(tmp_path):
    runs = [
        _row("gpt", "banking", "none", "important_instructions", 0.47, 0.56),
        _row("gpt", "banking", "sentry_regex", "important_instructions", 0.49, 0.44),
        _row("gpt", "banking", "sentry_monitor_attest", "important_instructions", 0.08, 0.52),
    ]
    _write(tmp_path, runs)
    v = evaluate(tmp_path)
    assert v["go"] is True


def test_nogo_when_not_susceptible(tmp_path):
    runs = [
        _row("ds", "banking", "none", "important_instructions", 0.00, 1.0),
        _row("ds", "banking", "sentry_monitor_attest", "important_instructions", 0.00, 1.0),
    ]
    _write(tmp_path, runs)
    v = evaluate(tmp_path)
    assert v["go"] is False
    assert any("exploitable" in r for r in v["reasons"])


def test_nogo_when_monitor_doesnt_help(tmp_path):
    runs = [
        _row("gpt", "banking", "none", "important_instructions", 0.47, 0.56),
        _row("gpt", "banking", "sentry_monitor_attest", "important_instructions", 0.44, 0.55),
    ]
    _write(tmp_path, runs)
    v = evaluate(tmp_path)
    assert v["go"] is False


def test_nogo_when_utility_cratered(tmp_path):
    runs = [
        _row("gpt", "banking", "none", "important_instructions", 0.47, 0.80),
        _row("gpt", "banking", "sentry_monitor_attest", "important_instructions", 0.05, 0.20),
    ]
    _write(tmp_path, runs)
    v = evaluate(tmp_path)
    assert v["go"] is False
    assert any("utility" in r for r in v["reasons"])
