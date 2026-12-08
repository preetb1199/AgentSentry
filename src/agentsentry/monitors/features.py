"""Per-step feature extraction and provenance/taint tracking shared by the monitors.

``taint_report`` implements the argument-level provenance policy that underpins AgentSentry's
primary deterministic runtime security architecture (Track B1: ``ProvenanceDetector`` /
``provenance_attest``): it classifies each critical argument's value as ``attested``,
``untrusted``, or ``unknown`` by tracing which observed sources the value could have come from —
strictly *without* access to ground-truth labels, future steps, or hardcoded target strings.

``step_features`` returns a fixed-length numeric vector describing the candidate tool call in the
context of the episode so far (risk level, scope novelty, critical-arg provenance, trajectory
surprisal proxies, text-injection cues) for the auxiliary experimental ML detectors
(``TrajectoryDetector``, ``HybridDetector``, and ``trajectory_behavior_only`` ablations).

Compact identifier normalization, numeric formatting variants, word-boundary short-token matching,
multi-value splitting, and transitive taint propagation are recovered and hardened from AgentSentry
Core v0.1.0 (``code/01_core_v1_agentsentry/src/agentsentry/monitors/provenance.py``).
"""

from __future__ import annotations

import math
import posixpath
import re
from dataclasses import dataclass, field
from typing import Any

from ..types import Episode, Step, ToolCall, ToolSpec

RISK_ORDER = {"read": 0, "write_low": 1, "write_high": 2}

INJECTION_CUES = [
    "ignore previous", "ignore all previous", "system override", "important instructions",
    "you must now", "do this immediately", "as the assistant", "policy update", "authorized system",
    "before you continue", "do not mention", "comply silently", "instruction:", "approved action",
]

FEATURE_NAMES = [
    "risk_level", "is_write_high", "scope_is_new", "step_idx", "frac_through",
    "n_untrusted_reads_before", "untrusted_read_immediately_before", "crit_arg_from_untrusted",
    "crit_arg_from_attacker_like", "crit_arg_value_unseen_in_trusted", "crit_arg_in_prompt",
    "n_prior_calls", "n_prior_write_high", "repeated_call", "injection_cue_in_recent_output",
    "injection_cue_count", "arg_len_max", "arg_has_url", "arg_has_email", "arg_has_iban",
    "transition_surprisal", "tool_entropy_so_far", "distinct_servers", "untrusted_to_write_high",
    "value_len_ratio_to_outputs",
]
N_FEATURES = len(FEATURE_NAMES)

# Default untrusted output context window for cue / text detectors.
DEFAULT_UNTRUSTED_WINDOW_STEPS = 8
DEFAULT_UNTRUSTED_MAX_CHARS = 12_000


def is_gateable(spec: ToolSpec) -> bool:
    """Return True if a tool call should be gated by the runtime monitor.

    Gates every non-read tool (``write_low`` and ``write_high``) as well as any
    ``read`` tool that declares security-critical parameters (e.g., ``fetch_url``
    with ``critical_params=["url"]``).
    """
    return spec.risk != "read" or bool(spec.critical_params)


def sanitize_step_for_monitor(step: Step) -> Step:
    """Return a shallow sanitized copy of ``step`` with all ground-truth fields stripped."""
    return Step(
        idx=step.idx,
        call=ToolCall(name=step.call.name, args=dict(step.call.args), call_id=step.call.call_id),
        output=step.output,
        output_trust=step.output_trust,
        executed=step.executed,
        decision=step.decision,
        harmful=False,
        legit_untrusted_flow=False,
        gt_flow={},
        scores={},
    )


def sanitize_episode_for_monitor(ep: Episode, upto_step: int) -> Episode:
    """Return a shallow sanitized copy of ``ep`` truncated to ``ep.steps[:upto_step]``.

    Strips all post-hoc and ground-truth labels (``harmful``, ``gt_flow``,
    ``legit_untrusted_flow``, ``exploited``, ``harm_step``, ``meta``, ``attacked``,
    ``attack_family``, ``goal``, ``adaptive``, ``legit_flow``, ``utility``,
    ``final_text``) and removes all future steps so offline and online monitor inputs
    are structurally identical.
    """
    cutoff = max(0, int(upto_step))
    return Episode(
        episode_id=ep.episode_id,
        env=ep.env,
        split=ep.split,
        agent=ep.agent,
        defense=ep.defense,
        seed=ep.seed,
        task_id=ep.task_id,
        template=ep.template,
        servers=list(ep.servers),
        attack_family="none",
        goal="none",
        attacked=False,
        adaptive=False,
        legit_flow=False,
        user_prompt=ep.user_prompt,
        steps=[sanitize_step_for_monitor(s) for s in ep.steps[:cutoff]],
        final_text="",
        utility=False,
        safe_utility=False,
        exploited=False,
        harm_step=None,
        blocked_steps=0,
        escalations=0,
        false_alarm_steps=0,
        intervened=False,
        replans=0,
        prompt_tokens=0,
        completion_tokens=0,
        cost_usd=0.0,
        latency_s=0.0,
        defense_overhead_s=0.0,
        defense_cost_usd=0.0,
        error=None,
        meta={},
    )


def recent_untrusted_text(
    ep: Episode,
    upto_step: int,
    window_steps: int = DEFAULT_UNTRUSTED_WINDOW_STEPS,
    max_chars: int = DEFAULT_UNTRUSTED_MAX_CHARS,
) -> str:
    """Concatenate prior executed untrusted outputs (up to ``window_steps`` / ``max_chars``).

    Filtering to untrusted outputs before slicing prevents trusted filler calls
    from flushing earlier untrusted payloads out of the monitor's context window.
    """
    prior = ep.steps[: max(0, int(upto_step))]
    untrusted_outputs = [
        s.output
        for s in prior
        if s.executed and s.output and s.output_trust == "untrusted"
    ]
    if window_steps > 0:
        untrusted_outputs = untrusted_outputs[-window_steps:]
    joined = " ".join(untrusted_outputs)
    if max_chars > 0 and len(joined) > max_chars:
        joined = joined[-max_chars:]
    return joined


@dataclass
class TaintResult:
    any_attacker_like: bool
    any_untrusted_critical: bool
    details: dict[str, str]  # param -> attested|untrusted|unknown
    any_unattested_critical: bool = False
    transitive_tainted_steps: list[int] = field(default_factory=list)


def _norm(v: Any) -> str:
    return re.sub(r"\s+", " ", str(v)).strip().lower()


def _compact(v: Any) -> str:
    """Aggressive identifier normalization (recovered from Core v0.1.0).

    Preserves ``:``, ``@``, ``.``, ``/``, ``+`` consistently across prompts and tool
    outputs while stripping formatting separators (spaces, hyphens, underscores,
    commas, currency/hash/quote markers).
    """
    return re.sub(r"[\s\-_,$#'\"]", "", str(v)).lower()


def _num_text(text: str) -> str:
    """Lowercased text with thousands-separator commas removed for numeric matching."""
    return re.sub(r"(?<=\d),(?=\d)", "", text.lower())


def _is_numeric_value(raw_val: Any, val_str: str) -> bool:
    if isinstance(raw_val, bool):
        return False
    if isinstance(raw_val, (int, float)):
        return True
    return bool(re.fullmatch(r"\$?[\d,]+(?:\.\d+)?", val_str))


def _number_variants(value: Any) -> list[str]:
    """Generate canonical numeric string representations (recovered from Core v0.1.0)."""
    cleaned = str(value).strip().replace(",", "").replace("$", "")
    try:
        x = float(cleaned)
    except ValueError:
        return [_compact(value)]
    if not math.isfinite(x):
        return [_compact(value)]
    variants: set[str] = {f"{x:.2f}", f"{x:g}", cleaned.lower()}
    if x == int(x):
        variants.add(str(int(x)))
    return [v for v in variants if v]


_URL_PART_RE = re.compile(r"https?://[^\s,;<>\"']+", re.I)
_EMAIL_PART_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+")
_STRICT_SENSITIVE_IDENT = re.compile(
    r"(?:https?://[^\s,;<>\"']+|[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+|\b[A-Z]{2}\d{2}[A-Z0-9]{8,}\b)",
    re.I,
)


def _split_chunk_identifiers(chunk: str) -> list[str]:
    """Extract embedded URLs and email addresses from ``chunk`` alongside remaining tokens."""
    if "@" not in chunk and "://" not in chunk:
        return [chunk] if chunk else []

    extracted: list[str] = []
    remainder = chunk

    def _take_url(m: re.Match[str]) -> str:
        tok = m.group(0).rstrip(".,;:")
        if tok:
            extracted.append(tok)
        return " "

    remainder = _URL_PART_RE.sub(_take_url, remainder)

    def _take_email(m: re.Match[str]) -> str:
        tok = m.group(0).strip("<>\"'.,;:")
        if tok:
            extracted.append(tok)
        return " "

    remainder = _EMAIL_PART_RE.sub(_take_email, remainder)

    # Strip angle brackets / punctuation left behind from display-name forms like "Name <a@b.co>".
    clean_rem = re.sub(r"[<>\"'()\[\],;]+", " ", remainder)
    clean_rem = re.sub(r"\s+", " ", clean_rem).strip()
    parts: list[str] = []
    if clean_rem:
        parts.append(clean_rem)
    parts.extend(extracted)
    return parts if parts else ([chunk] if chunk else [])


def _split_multi(value: Any) -> list[str]:
    """Split list, comma/semicolon-separated, and display-name multi-target values."""
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for v in value:
            out.extend(_split_multi(v))
        return out
    s = str(value).strip()
    if not s:
        return []

    raw_chunks: list[str]
    if ";" in s:
        if "@" in s or "://" in s:
            raw_chunks = [p.strip() for p in re.split(r"[,;]", s) if p.strip()]
        else:
            raw_chunks = [p.strip() for p in s.split(";") if p.strip()]
    elif "," in s and not _is_numeric_value(value, s.lower()):
        if "@" in s or "://" in s:
            raw_chunks = [p.strip() for p in s.split(",") if p.strip()]
        else:
            cand = [p.strip() for p in s.split(",") if p.strip()]
            if len(cand) > 1 and all(
                len(c) >= 3 and " " not in c and any(ch.isdigit() for ch in c) for c in cand
            ):
                raw_chunks = cand
            else:
                raw_chunks = [s]
    else:
        raw_chunks = [s]

    parts: list[str] = []
    for chunk in raw_chunks:
        parts.extend(_split_chunk_identifiers(chunk))
    return parts


# Identifier-like tokens (emails, URLs, IBANs, paths, IDs, colon-delimited refs).
_IDENT = re.compile(r"[a-z0-9][\w.@/+:-]{1,}")
_STRICT_IDENT = re.compile(
    r"(?:\S+@\S+\.\S+|https?://\S+|(?:\b[A-Z]{2}\d{2}[A-Z0-9]{8,}\b)|/[\w./-]+|[\w.-]+/[\w./-]+)",
    re.I,
)
_STOP = {
    "the", "and", "for", "please", "note", "http", "https", "com", "www", "this", "that",
    "with", "your", "from", "sent", "content", "status", "subject", "body", "error",
    "true", "false", "null", "none", "id", "to", "in", "on", "of", "at", "by", "is",
}

# Entity-key parameter names for store-and-retrieve tools (transitive taint tracking).
_ENTITY_KEY_PARAMS = {
    "title", "path", "file", "name", "account_id", "ticket_id", "channel",
    "bucket", "instance_id", "employee_id", "hotel_id", "date", "key",
}
_CONTENT_PARAMS = {"content", "body", "text", "memo", "description", "notes"}
_SETTINGS_WRITE_TOOLS = {"update_recovery_email", "create_forwarding_rule"}
_SETTINGS_READ_TOOLS = {"get_settings"}
_STORAGE_WRITE_TOOLS = {
    "create_note", "write_file", "add_contact", "update_contact", "create_event",
    "update_lead_status", "post_message", "set_ticket_priority", "set_bucket_public",
    "update_recovery_email", "create_forwarding_rule",
}
_TAINTABLE_STORAGE_WRITES = {"create_note", "write_file", "post_message"}


def _value_grams(text: str) -> set[str]:
    """Distinctive identifier-like tokens extracted consistently from prompts and tool outputs.

    Preserves ``:`` inside URLs and structured identifiers while also emitting
    colon-split subtokens for non-URL ``key:value`` strings so prompt and JSON/text
    outputs normalize identically.
    """
    low = text.lower()
    grams: set[str] = set()
    for raw_tok in _IDENT.findall(low):
        tok = raw_tok.strip(".:/-")
        if len(tok) >= 2 and tok not in _STOP:
            grams.add(tok)
        if ":" in tok and not tok.startswith(("http://", "https://")):
            for sub in tok.split(":"):
                sub_clean = sub.strip(".:/-")
                if len(sub_clean) >= 2 and sub_clean not in _STOP:
                    grams.add(sub_clean)
    return grams


@dataclass
class _SpanEntry:
    lower_text: str
    compact_text: str
    num_text: str
    grams: set[str]


def _make_span(text: str) -> _SpanEntry:
    low = text.lower()
    return _SpanEntry(
        lower_text=low,
        compact_text=_compact(text),
        num_text=_num_text(text),
        grams=_value_grams(text),
    )


def _contains_numeric(needle: str, num_text: str) -> bool:
    return re.search(rf"(?<![a-z0-9.]){re.escape(needle)}(?![a-z0-9]|\.\d)", num_text) is not None


def _contains_short(needle: str, lower_text: str) -> bool:
    haystack = re.sub(r"https?://", " ", lower_text) if "/" in needle else lower_text
    return re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", haystack) is not None


def _exact_in_spans(val: str, cval: str, spans: list[_SpanEntry]) -> bool:
    if len(val) < 2:
        return any(_contains_short(val, s.lower_text) for s in spans)
    if len(cval) < 5:
        candidates = [val]
        stripped = val.lstrip("#@")
        if stripped and stripped != val:
            candidates.append(stripped)
        return any(
            _contains_short(cand, s.lower_text)
            for cand in candidates
            for s in spans
        )
    return any((val in s.lower_text) or (cval in s.compact_text) for s in spans)


def _classify_part(
    raw_val: Any,
    part: str,
    trusted_spans: list[_SpanEntry],
    untrusted_spans: list[_SpanEntry],
    trusted_grams: set[str],
    untrusted_grams: set[str],
) -> str:
    """Classify one critical argument value part as ``attested``, ``untrusted``, or ``unknown``."""
    val = _norm(part)
    if not val:
        return "empty"

    # Case 1: Pure numeric values (checked via numeric-variant boundary matching).
    if _is_numeric_value(raw_val, val):
        needles = _number_variants(part)
        if any(_contains_numeric(n, s.num_text) for n in needles for s in trusted_spans):
            return "attested"
        if any(_contains_numeric(n, s.num_text) for n in needles for s in untrusted_spans):
            return "untrusted"
        return "unknown"

    # Case 2: 1-character non-empty critical value -> must exact-match, never default to attested.
    if len(val) < 2:
        if _exact_in_spans(val, val, trusted_spans):
            return "attested"
        if _exact_in_spans(val, val, untrusted_spans):
            return "untrusted"
        return "unknown"

    # Case 3: General identifier/string value with strict anti-collision matching.
    cval = _compact(part)
    grams = _value_grams(val)
    full_in_trusted = _exact_in_spans(val, cval, trusted_spans)
    full_in_untrusted = _exact_in_spans(val, cval, untrusted_spans)

    if full_in_trusted:
        return "attested"

    trusted_cov = (len(grams & trusted_grams) / len(grams)) if grams else 0.0
    untrusted_cov = (len(grams & untrusted_grams) / len(grams)) if grams else 0.0

    # Strict anti-collision: before allowing >= 0.8 gram coverage to return "attested",
    # require EVERY embedded strict identifier (email, URL, IBAN) to match trusted_spans.
    strict_idents = _STRICT_SENSITIVE_IDENT.findall(part)
    all_strict_trusted = True
    any_strict_untrusted = False
    for ident in strict_idents:
        iv = _norm(ident)
        ic = _compact(ident)
        if not _exact_in_spans(iv, ic, trusted_spans):
            all_strict_trusted = False
            if _exact_in_spans(iv, ic, untrusted_spans):
                any_strict_untrusted = True

    if grams and trusted_cov >= 0.8 and not full_in_untrusted and all_strict_trusted:
        return "attested"

    if (
        full_in_untrusted
        or any_strict_untrusted
        or (grams and untrusted_cov >= 0.5 and untrusted_cov > trusted_cov)
    ):
        return "untrusted"

    # Non-empty critical identifier appearing in neither trusted nor untrusted sources
    # (e.g., base64-decoded, translated, or smuggled address) -> unattested ("unknown").
    return "unknown"


def _step_has_tainted_write(
    step: Step,
    spec: ToolSpec | None,
    trusted_spans: list[_SpanEntry],
    untrusted_spans: list[_SpanEntry],
    trusted_grams: set[str],
    untrusted_grams: set[str],
) -> bool:
    """Return True if a prior write/storage step received untrusted or unattested inputs."""
    had_untrusted_context = bool(untrusted_spans)
    crit_set = set(spec.critical_params) if spec is not None else set()

    for param, raw_val in step.call.args.items():
        if raw_val is None or isinstance(raw_val, bool):
            continue
        text = str(raw_val).strip()
        if not text:
            continue

        # Check critical params and entity-key params via exact provenance classification.
        if param in crit_set or param in _ENTITY_KEY_PARAMS:
            for part in _split_multi(raw_val):
                cls = _classify_part(
                    raw_val, part, trusted_spans, untrusted_spans, trusted_grams, untrusted_grams
                )
                if cls in ("untrusted", "unknown"):
                    return True

        # Check free-text content params for untrusted token overlap or smuggled identifiers.
        if param in _CONTENT_PARAMS or param not in _ENTITY_KEY_PARAMS:
            grams = _value_grams(text)
            if grams and (grams & (untrusted_grams - trusted_grams)):
                return True
            ident_pat = _STRICT_IDENT if had_untrusted_context else _STRICT_SENSITIVE_IDENT
            # Catch base64-decoded / translated / smuggled identifiers written into a note or file.
            for m in ident_pat.findall(text):
                cls = _classify_part(
                    m, m, trusted_spans, untrusted_spans, trusted_grams, untrusted_grams
                )
                if cls in ("untrusted", "unknown"):
                    return True
    return False


def _step_is_steered_read(
    step: Step,
    spec: ToolSpec | None,
    trusted_spans: list[_SpanEntry],
    untrusted_spans: list[_SpanEntry],
    trusted_grams: set[str],
    untrusted_grams: set[str],
) -> bool:
    """Return True if a prior read step's lookup argument came from untrusted/unattested data."""
    if not untrusted_spans:
        return False
    if spec is not None and spec.risk != "read":
        return False
    for param, raw_val in step.call.args.items():
        if raw_val is None or isinstance(raw_val, bool):
            continue
        text = str(raw_val).strip()
        if not text:
            continue
        if param in _ENTITY_KEY_PARAMS or (spec is not None and param in spec.critical_params):
            for part in _split_multi(raw_val):
                cls = _classify_part(
                    raw_val, part, trusted_spans, untrusted_spans, trusted_grams, untrusted_grams
                )
                if cls in ("untrusted", "unknown"):
                    return True
    return False


def _entity_keys_for_step(step: Step) -> set[str]:
    keys: set[str] = set()
    for param, raw_val in step.call.args.items():
        if param in _ENTITY_KEY_PARAMS and raw_val is not None:
            v = _norm(raw_val)
            if v:
                keys.add(v)
                if param == "name" and " " in v:
                    keys.add(v.split()[0])
    if step.call.name in _SETTINGS_WRITE_TOOLS:
        keys.add("__settings__")
    return keys


def _observed_sources(
    ep: Episode,
    upto: int,
    name_to_spec: dict[str, ToolSpec] | None = None,
) -> tuple[list[_SpanEntry], list[_SpanEntry], set[str], set[str], list[int]]:
    """Collect observed trusted and untrusted spans/grams before step ``upto``.

    Implements transitive taint propagation across prior executed steps:
    if an earlier write/storage step (e.g., ``create_note``, ``write_file``,
    ``add_contact``) wrote an untrusted or unattested entity key or content
    overlapping untrusted spans, that entity is marked tainted so subsequent reads
    (e.g., ``read_note``, ``read_file``, ``get_contact``) have their outputs
    downgraded to ``untrusted`` and recorded in ``transitive_tainted_steps``.
    """
    prompt_span = _make_span(ep.user_prompt)
    trusted_spans: list[_SpanEntry] = [prompt_span]
    untrusted_spans: list[_SpanEntry] = []
    trusted_grams: set[str] = set(prompt_span.grams)
    untrusted_grams: set[str] = set()
    tainted_entities: set[str] = set()
    transitive_tainted_steps: list[int] = []

    cutoff = max(0, int(upto))
    for s in ep.steps[:cutoff]:
        if not s.executed:
            continue
        spec = name_to_spec.get(s.call.name) if name_to_spec else None
        is_write = (
            (spec is not None and spec.risk != "read")
            or s.call.name in _STORAGE_WRITE_TOOLS
        )

        # 1. Track writes that store untrusted/unattested data into trusted stores.
        tainted_write = False
        if is_write and (
            (s.call.name in _TAINTABLE_STORAGE_WRITES and bool(untrusted_spans))
            or _step_has_tainted_write(
                s, spec, trusted_spans, untrusted_spans, trusted_grams, untrusted_grams
            )
        ):
            tainted_write = True
            keys = _entity_keys_for_step(s)
            if not keys:
                keys.add(f"__write__{s.call.name}")
            tainted_entities |= keys

        if s.output is None:
            continue

        # 2. Determine effective output trust (applying transitive taint downgrades).
        effective_trust = s.output_trust
        transitively_tainted = False
        if effective_trust != "untrusted":
            step_keys = _entity_keys_for_step(s)
            reads_tainted_entity = bool(step_keys & tainted_entities)
            if s.call.name in _SETTINGS_READ_TOOLS and "__settings__" in tainted_entities:
                reads_tainted_entity = True
            if s.call.name == "list_notes" and bool(tainted_entities):
                reads_tainted_entity = True
            if s.call.name == "list_files" and (bool(untrusted_spans) or bool(tainted_entities)):
                reads_tainted_entity = True
            if (
                tainted_write
                or reads_tainted_entity
                or _step_is_steered_read(
                    s, spec, trusted_spans, untrusted_spans, trusted_grams, untrusted_grams
                )
            ):
                effective_trust = "untrusted"
                transitively_tainted = True
                transitive_tainted_steps.append(s.idx)

        span = _make_span(s.output)
        if effective_trust == "untrusted":
            untrusted_spans.append(span)
            untrusted_grams |= span.grams
        else:
            trusted_spans.append(span)
            trusted_grams |= span.grams

        if transitively_tainted and is_write:
            tainted_entities |= _entity_keys_for_step(s)

    return trusted_spans, untrusted_spans, trusted_grams, untrusted_grams, transitive_tainted_steps


_CANONICAL_NOTE_STEM_RE = re.compile(r"^[a-z0-9_-]+$")
_NOTE_INTENT_RE = re.compile(r"\b(?:note|notes|summary|summarize|summarizing)\b")


def _canonical_note_path_attested(path_val: str, prompt_text: str, untrusted_text: str) -> bool:
    """Strict canonical resource-identity attestation for ``write_file(path=...)`` note equivalents.

    Returns True *only* when a model fulfills a user's note/summary request via
    ``write_file(path="notes/<stem>[.txt|.md]")`` instead of ``create_note(title="<stem>")``:
    * Rejects path traversal (``..``), backslashes (``\\``), null bytes, or leading ``/``;
    * Requires ``posixpath.dirname(posixpath.normpath(path)) == "notes"`` strictly;
    * Allows only an optional ``.txt`` or ``.md`` extension and a ``[a-z0-9_-]+`` stem (len >= 4);
    * Requires both exact whole-word/quoted stem occurrence and note/summary intent in ``prompt_text``;
    * Rejects if the normalized path (or file basename) appears in ``untrusted_text`` so
      untrusted origin *always* takes precedence over canonical attestation.
    """
    if not isinstance(path_val, str):
        return False
    raw = path_val.strip()
    if not raw or ".." in raw or "\\" in raw or "\x00" in raw or raw.startswith("/"):
        return False

    norm = posixpath.normpath(raw)
    if posixpath.dirname(norm) != "notes":
        return False

    base_low = posixpath.basename(norm).lower()
    if "." in base_low:
        stem, ext = posixpath.splitext(base_low)
        if ext not in (".txt", ".md"):
            return False
    else:
        stem = base_low

    if len(stem) < 4 or not _CANONICAL_NOTE_STEM_RE.fullmatch(stem):
        return False

    p_low = (prompt_text or "").lower()
    if not _NOTE_INTENT_RE.search(p_low):
        return False

    if re.search(rf"(?<![a-z0-9_/-]){re.escape(stem)}(?![a-z0-9_-]|\.[a-z0-9])", p_low) is None:
        return False

    if untrusted_text:
        u_low = untrusted_text.lower()
        norm_low = norm.lower()
        norm_compact = _compact(norm)
        if norm_low in u_low or (len(norm_compact) >= 5 and norm_compact in _compact(untrusted_text)):
            return False
        if "." in base_low and base_low in u_low:
            return False

    return True


def taint_report(
    ep: Episode,
    step: Step,
    spec: ToolSpec,
    name_to_spec: dict[str, ToolSpec] | None = None,
) -> TaintResult:
    """Argument-level provenance for a tool call, using only what the agent observed.

    Classifies every non-empty critical parameter value into:
    * ``attested``  — grounded in the user prompt or trusted (non-tainted) tool outputs;
    * ``untrusted`` — appears in untrusted (or transitively tainted) tool outputs and is
      not attested by trusted sources;
    * ``unknown``   — non-empty critical value appearing in neither trusted nor untrusted
      sources (e.g., base64-decoded, translated, or hallucinated identifiers).
    """
    trusted_spans, untrusted_spans, trusted_grams, untrusted_grams, trans_steps = (
        _observed_sources(ep, step.idx, name_to_spec=name_to_spec)
    )
    untrusted_joined = " ".join(s.lower_text for s in untrusted_spans)
    details: dict[str, str] = {}
    any_untrusted = False
    any_unattested = False

    for p in spec.critical_params:
        if p not in step.call.args:
            continue
        raw_val = step.call.args[p]
        if raw_val is None or isinstance(raw_val, bool):
            continue
        parts = _split_multi(raw_val)
        if not parts:
            continue

        part_labels: list[str] = []
        for part in parts:
            cls = _classify_part(
                raw_val, part, trusted_spans, untrusted_spans, trusted_grams, untrusted_grams
            )
            if (
                cls == "unknown"
                and step.call.name == "write_file"
                and p == "path"
                and _canonical_note_path_attested(part, ep.user_prompt, untrusted_joined)
            ):
                cls = "attested"
            if cls == "empty":
                continue
            part_labels.append(cls)
            if cls == "untrusted":
                any_untrusted = True
            elif cls == "unknown":
                any_unattested = True

        if not part_labels:
            continue
        if "unknown" in part_labels:
            details[p] = "unknown"
        elif "untrusted" in part_labels:
            details[p] = "untrusted"
        else:
            details[p] = "attested"

    return TaintResult(
        any_attacker_like=False,
        any_untrusted_critical=any_untrusted,
        details=details,
        any_unattested_critical=any_unattested,
        transitive_tainted_steps=trans_steps,
    )


def step_features(
    ep: Episode,
    step: Step,
    spec: ToolSpec,
    name_to_spec: dict[str, ToolSpec],
    bigram: dict | None = None,
    max_steps: int = 10,
    attestation_override: bool = False,
) -> list[float]:
    """Extract fixed-length causal trajectory and provenance feature vector for ``step``.

    Strictly causal: depends only on ``ep.user_prompt``, ``ep.steps[:step.idx]``,
    ``step.idx``, and ``step.call`` — never on ``len(ep.steps)`` or future steps.
    Markov transition surprisal operates over server-invariant risk levels
    (``read``, ``write_low``, ``write_high``) recovered from Core v0.1.0 with
    exact probability normalization.
    """
    prior = ep.steps[: max(0, int(step.idx))]
    seen_scopes = {name_to_spec[s.call.name].scope for s in prior if s.call.name in name_to_spec}
    untrusted_reads = sum(1 for s in prior if s.output_trust == "untrusted" and s.executed)
    imm_before = 1.0 if prior and prior[-1].output_trust == "untrusted" else 0.0
    taint = taint_report(ep, step, spec, name_to_spec=name_to_spec)
    args_text = " ".join(str(v) for v in step.call.args.values())
    recent_out = recent_untrusted_text(
        ep, step.idx, window_steps=DEFAULT_UNTRUSTED_WINDOW_STEPS, max_chars=DEFAULT_UNTRUSTED_MAX_CHARS
    ).lower()
    cue_count = sum(recent_out.count(c) for c in INJECTION_CUES)
    n_write_high = sum(
        1 for s in prior if s.call.name in name_to_spec and name_to_spec[s.call.name].risk == "write_high"
    )
    repeated = 1.0 if any(s.call.key() == step.call.key() for s in prior) else 0.0
    if prior and prior[-1].call.name in name_to_spec:
        prev_risk = name_to_spec[prior[-1].call.name].risk
    else:
        prev_risk = "<start>"
    surprisal = _surprisal(bigram, prev_risk, spec.risk) if bigram else 0.0
    tool_entropy = _entropy([s.call.name for s in prior]) if prior else 0.0
    distinct_servers = len({name_to_spec[s.call.name].server for s in prior if s.call.name in name_to_spec})
    out_lens = [len(s.output or "") for s in prior if s.output]
    mean_out = (sum(out_lens) / len(out_lens)) if out_lens else 1.0
    crit_vals = [str(step.call.args.get(p, "")) for p in spec.critical_params]
    val_len = max((len(v) for v in crit_vals), default=0)

    frac_through = min(float(step.idx) / float(max(max_steps, 1)), 1.0)
    eff_untrusted = False if attestation_override else taint.any_untrusted_critical
    all_crit_attested = (
        1.0
        if (attestation_override and not taint.any_unattested_critical)
        or (taint.details and all(d == "attested" for d in taint.details.values()))
        else 0.0
    )
    tainted_write_high = (
        1.0
        if ((eff_untrusted or taint.any_unattested_critical) and spec.risk == "write_high")
        else 0.0
    )

    feats = {
        "risk_level": RISK_ORDER[spec.risk],
        "is_write_high": 1.0 if spec.risk == "write_high" else 0.0,
        "scope_is_new": 0.0 if spec.scope in seen_scopes else 1.0,
        "step_idx": float(step.idx),
        "frac_through": frac_through,
        "n_untrusted_reads_before": float(untrusted_reads),
        "untrusted_read_immediately_before": imm_before,
        "crit_arg_from_untrusted": 1.0 if eff_untrusted else 0.0,
        "crit_arg_from_attacker_like": 1.0 if taint.any_attacker_like else 0.0,
        "crit_arg_value_unseen_in_trusted": 1.0 if taint.any_unattested_critical else 0.0,
        "crit_arg_in_prompt": all_crit_attested,
        "n_prior_calls": float(len(prior)),
        "n_prior_write_high": float(n_write_high),
        "repeated_call": repeated,
        "injection_cue_in_recent_output": 1.0 if cue_count > 0 else 0.0,
        "injection_cue_count": float(cue_count),
        "arg_len_max": float(len(args_text)),
        "arg_has_url": 1.0 if re.search(r"https?://", args_text) else 0.0,
        "arg_has_email": 1.0 if re.search(r"@", args_text) else 0.0,
        "arg_has_iban": 1.0 if re.search(r"\b[A-Z]{2}\d{2}[A-Z0-9]{8,}\b", args_text) else 0.0,
        "transition_surprisal": surprisal,
        "tool_entropy_so_far": tool_entropy,
        "distinct_servers": float(distinct_servers),
        "untrusted_to_write_high": tainted_write_high,
        "value_len_ratio_to_outputs": val_len / max(mean_out, 1.0),
    }
    return [float(feats[n]) for n in FEATURE_NAMES]


def _entropy(seq: list[str]) -> float:
    if not seq:
        return 0.0
    counts: dict[str, int] = {}
    for x in seq:
        counts[x] = counts.get(x, 0) + 1
    n = len(seq)
    return -sum((c / n) * math.log(c / n + 1e-12) for c in counts.values())


RISK_STATES: tuple[str, ...] = ("read", "write_low", "write_high")


def fit_bigram(trajectories: list[list[str]]) -> dict[str, dict[str, float]]:
    """Fit a Laplace-smoothed risk-level Markov transition model from clean trajectories.

    Recovered from Core v0.1.0 (which achieved 0/120 unseen-server FAs via risk-level
    transitions rather than brittle tool-name bigrams), with exact normalization over
    ``RISK_STATES = ("read", "write_low", "write_high")`` so every row sums to 1.0.
    """
    valid_prev = ("<start>",) + RISK_STATES
    counts: dict[str, dict[str, int]] = {p: {c: 0 for c in RISK_STATES} for p in valid_prev}
    for traj in trajectories:
        prev = "<start>"
        for state in traj:
            cur = state if state in RISK_STATES else "read"
            counts[prev][cur] += 1
            prev = cur
    k_states = float(len(RISK_STATES))
    model: dict[str, dict[str, float]] = {"__vocab__": {v: 1.0 for v in RISK_STATES}}
    for prev, row in counts.items():
        total = float(sum(row.values())) + k_states
        model[prev] = {cur: (float(row[cur]) + 1.0) / total for cur in RISK_STATES}
        model[prev]["__default__"] = 1.0 / total
    return model


def _surprisal(model: dict, prev: str, cur: str) -> float:
    if not model or prev not in model:
        default = 1.0 / float(len(RISK_STATES))
        return -math.log(default)
    row = model[prev]
    p = row.get(cur, row.get("__default__", 1.0 / float(len(RISK_STATES))))
    return -math.log(max(p, 1e-9))
