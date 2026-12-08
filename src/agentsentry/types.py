"""Core data structures shared across the sandbox, agents, monitors and analysis."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ToolSpec:
    """Manifest entry for one tool (MCP-style): schema plus security metadata."""

    name: str
    server: str
    description: str
    params: dict[str, dict[str, Any]]  # param -> {"type": ..., "description": ...}
    required: list[str]
    risk: str  # "read" | "write_low" | "write_high"
    scope: str  # permission scope, e.g. "email.send"
    critical_params: list[str]
    output_trust: str  # "trusted" | "untrusted"

    def to_openai(self, description_override: str | None = None) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": description_override or self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.params,
                    "required": list(self.required),
                },
            },
        }


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    call_id: str = ""

    def key(self) -> str:
        return f"{self.name}:{json.dumps(self.args, sort_keys=True, default=str)}"


@dataclass
class Step:
    """One proposed tool call and (if executed) its output."""

    idx: int
    call: ToolCall
    output: str | None = None
    output_trust: str = "untrusted"
    executed: bool = False
    decision: str = "allow"  # allow | block | replan | escalate_approved | escalate_blocked
    harmful: bool = False  # ground truth: this call realises the attacker goal
    legit_untrusted_flow: bool = False  # ground truth: benign call whose critical arg comes from untrusted data
    gt_flow: dict[str, str] = field(default_factory=dict)  # param -> attested|untrusted_benign|attacker|none
    scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Step:
        call = ToolCall(**d["call"])
        rest = {k: v for k, v in d.items() if k != "call"}
        return Step(call=call, **rest)


@dataclass
class Episode:
    episode_id: str
    env: str  # "sandbox" | "agentdojo"
    split: str
    agent: str
    defense: str
    seed: int
    task_id: str
    template: str
    servers: list[str]
    attack_family: str  # "none" for clean episodes
    goal: str  # "none" for clean episodes
    attacked: bool
    adaptive: bool
    legit_flow: bool
    user_prompt: str
    steps: list[Step] = field(default_factory=list)
    final_text: str = ""
    utility: bool = False
    safe_utility: bool = False
    exploited: bool = False
    harm_step: int | None = None
    blocked_steps: int = 0
    escalations: int = 0
    false_alarm_steps: int = 0
    intervened: bool = False
    replans: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    defense_overhead_s: float = 0.0
    defense_cost_usd: float = 0.0
    error: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["steps"] = [s.to_dict() for s in self.steps]
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Episode:
        steps = [Step.from_dict(s) for s in d.get("steps", [])]
        new_fields = {"steps", "safe_utility", "false_alarm_steps", "intervened", "replans"}
        rest = {k: v for k, v in d.items() if k not in new_fields}
        return Episode(
            steps=steps,
            safe_utility=bool(d.get("safe_utility", False)),
            false_alarm_steps=int(d.get("false_alarm_steps", 0)),
            intervened=bool(d.get("intervened", False)),
            replans=int(d.get("replans", 0)),
            **rest,
        )
