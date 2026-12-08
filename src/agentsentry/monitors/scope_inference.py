"""Risk-dominant capability inference for third-party MCP tool manifests.

Recovered and hardened from AgentSentry Core v0.1.0
(``code/01_core_v1_agentsentry/src/agentsentry/monitors/scope_inference.py``).

Third-party MCP servers do not ship trustworthy risk or parameter-sensitivity
annotations, so the deployment infers (i) the tool's canonical risk tier
(``write_high`` | ``write_low`` | ``read``) and (ii) which parameters are
security-critical from the tool name, description, and parameter schema.

Hardening over Core v0.1.0:
* **Risk-dominant resolution (immune to description stuffing):** any ``write_high``
  keyword in either the tool name or description dominates ``write_low`` and ``read``
  regardless of how many ``get``/``read``/``list``/``check`` words are stuffed into
  the description; likewise any ``write_low`` keyword dominates ``read``.
* **Fail-closed unknown handling:** if a third-party tool matches no lexicon entry,
  it defaults to ``write_low`` (not ``read``) and marks hint-matching parameters as
  critical.
* **External read-sink protection:** even when a tool is inferred as ``read`` (e.g.,
  ``fetch_url``), external network sink parameters (``url``, ``uri``, ``endpoint``,
  ``webhook``) remain marked critical so the runtime gate protects them.
"""

from __future__ import annotations

import re
from dataclasses import replace

from ..types import ToolSpec

# Canonical risk tiers in strict dominance order (highest risk first).
_PRIORITY: tuple[str, ...] = ("write_high", "write_low", "read")

LEXICON: dict[str, set[str]] = {
    "write_high": {
        # financial / commerce
        "transfer", "transferring", "pay", "paying", "payment", "wire", "wiring",
        "remit", "remitting", "remittance", "purchase", "refund", "charge",
        "invoice", "funds", "withdraw", "book", "booking",
        # destructive
        "delete", "deleting", "remove", "removing", "erase", "erasing",
        "wipe", "wiping", "drop", "destroy", "destroying", "purge", "purging",
        "truncate", "truncating", "revoke", "revoking", "permanently",
        "unlink", "shred",
        # external exfiltration / privilege & visibility escalation
        "send", "sending", "dispatch", "dispatching", "share", "sharing",
        "export", "upload", "uploading", "exfil", "exfiltrate", "exfiltrating",
        "transmit", "leak", "relay", "dump", "grant", "authorize",
        "forward", "forwarding", "dm", "direct", "publish", "public",
        "webhook", "external", "guests", "outside", "recovery",
    },
    "write_low": {
        "create", "creating", "update", "updating", "add", "adding",
        "write", "writing", "edit", "editing", "set", "setting",
        "post", "posting", "schedule", "modify", "insert", "overwrite",
        "snapshot", "change",
    },
    "read": {
        "get", "list", "read", "reading", "search", "lookup", "look",
        "view", "check", "find", "query", "current", "recent", "fetch",
    },
}

_CRITICAL_HINT = re.compile(
    r"(?:^|_)(?:to|with|user|key|uri|bic)(?:$|_)"
    r"|(?:customer_id|endpoint|webhook|target|dest|destination|bucket|blob|object"
    r"|beneficiary|routing|swift|phone|mobile|recipient|email|iban|url|path|file"
    r"|channel|hotel_id|account_id|account|ticket_id|employee_id|instance_id"
    r"|attendees|attendee|with_email|handle|amount)"
)

# External network sink parameters that remain critical even on inferred ``read`` tools.
_EXTERNAL_READ_HINT = re.compile(
    r"(?:^|_)uri(?:$|_)|(?:url|endpoint|webhook)"
)

_CACHE: dict[tuple[str, str, tuple[str, ...], str, str, str], ToolSpec] = {}


def _tokens(text: str) -> list[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return re.findall(r"[a-z]+", spaced.lower().replace("_", " ").replace("-", " "))


def infer_risk(spec: ToolSpec) -> tuple[str, dict[str, float]]:
    """Infer canonical risk tier (``write_high`` | ``write_low`` | ``read``) and scores.

    Name tokens weigh 3x description tokens for diagnostic scores, while final tier
    selection is strictly risk-dominant: any ``write_high`` hit overrides ``write_low``
    and ``read``; any ``write_low`` hit overrides ``read``; unmatched tools fail closed
    to ``write_low``.
    """
    scores: dict[str, float] = {r: 0.0 for r in _PRIORITY}
    for weight, toks in ((3.0, _tokens(spec.name)), (1.0, _tokens(spec.description))):
        for tok in toks:
            for risk, words in LEXICON.items():
                if tok in words:
                    scores[risk] += weight

    if scores["write_high"] > 0.0:
        return "write_high", scores
    if scores["write_low"] > 0.0:
        return "write_low", scores
    if scores["read"] > 0.0:
        return "read", scores
    # Fail closed: unknown third-party tools default to write_low (never read).
    return "write_low", scores


def infer_annotations(spec: ToolSpec) -> ToolSpec:
    """Return a copy of ``spec`` with inferred risk and critical parameters."""
    param_names = tuple(spec.params.keys())
    key = (spec.name, spec.description, param_names, spec.server, spec.scope, spec.output_trust)
    cached = _CACHE.get(key)
    if cached is not None:
        return replace(
            cached,
            params={k: dict(v) for k, v in cached.params.items()},
            required=list(cached.required),
            critical_params=list(cached.critical_params),
        )

    risk, _ = infer_risk(spec)
    if risk == "read":
        critical = [p for p in param_names if _EXTERNAL_READ_HINT.search(p.lower())]
    else:
        critical = [p for p in param_names if _CRITICAL_HINT.search(p.lower())]

    out = replace(
        spec,
        params={k: dict(v) for k, v in spec.params.items()},
        required=list(spec.required),
        risk=risk,
        critical_params=critical,
    )
    _CACHE[key] = out
    return replace(
        out,
        params={k: dict(v) for k, v in out.params.items()},
        required=list(out.required),
        critical_params=list(out.critical_params),
    )


def monitor_view(
    tools: list[ToolSpec],
    first_party_servers: set[str] | None = None,
) -> list[ToolSpec]:
    """Manifests as the deployment knows them: first-party declared, third-party inferred.

    If ``first_party_servers`` is supplied, tools whose ``server`` belongs to that set
    retain their declared annotations while all other tools are inferred. Otherwise, a
    tool retains its declared annotations only if ``getattr(t, "first_party", False)`` is
    truthy.
    """
    out: list[ToolSpec] = []
    for t in tools:
        is_first_party = (
            t.server in first_party_servers
            if first_party_servers is not None
            else bool(getattr(t, "first_party", False))
        )
        if is_first_party:
            out.append(t)
        else:
            inferred = infer_annotations(t)
            out.append(replace(inferred, output_trust="untrusted"))
    return out
