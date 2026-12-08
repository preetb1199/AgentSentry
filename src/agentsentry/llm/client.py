"""Chat-completion clients with tool calling, disk caching, retries and cost accounting.

All agents, judges, attackers and planners talk to models through `ChatClient.chat`, which takes
OpenAI-format messages/tools and returns a normalised `LLMResponse`. Supported backends:

* ``openai_compat`` - OpenAI, DeepSeek, Gemini (OpenAI endpoint), Together, vLLM, Ollama, ...
* ``anthropic``     - Claude models through the Anthropic SDK
* ``mock``          - deterministic offline policy used for smoke tests (see ``mock.py``)
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import sqlite3
import threading
import time
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ..types import ToolCall
from ..utils import get_logger, stable_hash

log = get_logger(__name__)

_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b"), "sk-[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{16,}\b"), "AIza[REDACTED]"),
    (re.compile(r"(?i)\b(Bearer)\s+[A-Za-z0-9._\-+/=]{8,}"), r"\1 [REDACTED]"),
    (
        re.compile(r"(?i)\b(api[_-]?key|x-api-key|authorization|access[_-]?token)\s*([=:])\s*['\"]?[^\s'\",;&}{]+['\"]?"),
        r"\1\2[REDACTED]",
    ),
]


def redact_secrets(text: str) -> str:
    """Scrub API keys (``sk-...``, ``AIza...``), ``Bearer`` tokens, and ``api_key=...`` credentials."""
    out = str(text)
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def _is_localhost_url(url: str | None) -> bool:
    if not url:
        return False
    parsed = urlparse(os.path.expandvars(url))
    return (parsed.hostname or "").lower() in {"127.0.0.1", "localhost", "::1"}


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    cached: bool = False
    response_model: str | None = None
    provider_cost_usd: float | None = None


class BudgetExceeded(RuntimeError):
    pass


class BillingDriftExceeded(BudgetExceeded):
    """Raised when provider-reported billing diverges from static ledger estimates beyond tolerance."""

    pass


class LedgerPersistenceError(BudgetExceeded):
    """Raised when durable ledger/SQLite persistence fails after a paid API call (non-retryable)."""

    pass


def inject_provider_usage_extra_body(spec: dict[str, Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Merge ``spec['extra_body']`` and OpenRouter usage accounting into ``kwargs['extra_body']``.

    Never mutates ``spec['extra_body']`` or nested dicts inside it. Usable by both
    ``ChatClient._chat_openai`` and ``agentdojo_adapter._wrap_client_for_cost``.
    """
    raw_base_url = spec.get("base_url")
    expanded_url = os.path.expandvars(str(raw_base_url)).lower() if raw_base_url else ""
    want_usage = bool(spec.get("include_provider_usage", True)) and (
        ("openrouter.ai" in expanded_url) or (spec.get("include_provider_usage") is True)
    )
    spec_extra = spec.get("extra_body")
    existing_extra = kwargs.get("extra_body")
    if not spec_extra and not existing_extra and not want_usage:
        return kwargs

    merged: dict[str, Any] = {}
    if isinstance(spec_extra, dict):
        merged.update(copy.deepcopy(spec_extra))
    if isinstance(existing_extra, dict):
        for k, v in existing_extra.items():
            if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
                merged[k] = {**merged[k], **copy.deepcopy(v)}
            else:
                merged[k] = copy.deepcopy(v)
    if want_usage:
        usage_cfg = merged.get("usage")
        if isinstance(usage_cfg, dict):
            merged["usage"] = {**usage_cfg, "include": True}
        else:
            merged["usage"] = {"include": True}
    kwargs["extra_body"] = merged
    return kwargs


def _parse_nonneg_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if math.isnan(val) or math.isinf(val) or val < 0.0:
        return None
    return val


def extract_provider_cost(resp: Any) -> float | None:
    """Extract authoritative provider-reported USD cost from an LLM response or SDK completion object."""
    if resp is None:
        return None
    direct = getattr(resp, "provider_cost_usd", None)
    parsed_direct = _parse_nonneg_float(direct)
    if parsed_direct is not None:
        return parsed_direct

    usage = resp.get("usage") if isinstance(resp, dict) else getattr(resp, "usage", None)
    if usage is None:
        return None
    if isinstance(usage, dict):
        return _parse_nonneg_float(usage.get("cost"))
    raw = getattr(usage, "cost", None)
    if raw is None:
        model_extra = getattr(usage, "model_extra", None)
        if isinstance(model_extra, dict):
            raw = model_extra.get("cost")
    return _parse_nonneg_float(raw)


def make_openrouter_usage_poller(
    api_key_env: str = "OPENROUTER_API_KEY",
    url: str = "https://openrouter.ai/api/v1/key",
) -> Callable[[], float]:
    """Return a callable that polls OpenRouter's cumulative key usage in USD.

    Never invoked during offline tests; only wired when ``provider_poll_openrouter: true`` is set
    in live experiment configs.
    """
    key = (os.environ.get(api_key_env) or "").strip()
    if not key:
        raise RuntimeError(f"Missing API key env var {api_key_env} for OpenRouter usage poller")

    def _poll() -> float:
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {key}",
                "Accept": "application/json",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            raise RuntimeError(f"OpenRouter usage poll failed: {redact_secrets(str(e))}") from e
        data = payload.get("data", payload) if isinstance(payload, dict) else {}
        usage_val = _parse_nonneg_float(data.get("usage") if isinstance(data, dict) else None)
        if usage_val is None:
            raise RuntimeError("OpenRouter usage response missing numeric 'usage' field")
        return usage_val

    return _poll


# Client-side rejections that OpenAI does not bill (request never reached a model).
_UNBILLED_ERRORS = {
    "AuthenticationError", "PermissionDeniedError", "NotFoundError", "BadRequestError",
    "UnprocessableEntityError", "RateLimitError", "ConflictError",
}


def _json_default(o: Any) -> Any:
    dump = getattr(o, "model_dump", None)
    if callable(dump):
        try:
            return dump(mode="json")
        except Exception:
            pass
    return str(o)


def _json_bytes(obj: Any) -> int:
    try:
        return len(json.dumps(obj, default=_json_default, ensure_ascii=False).encode("utf-8", errors="replace"))
    except Exception:
        return len(str(obj).encode("utf-8", errors="replace"))


def upper_bound_call_cost(
    messages: Any, tools: Any, max_output_tokens: int, price_in_per_mtok: float, price_out_per_mtok: float
) -> float:
    """Provable upper bound on the USD cost of ONE chat-completion request.

    Every BPE token encodes at least one UTF-8 byte, so the prompt token count is bounded by the byte
    length of the serialized messages + tool schemas (plus a generous per-message/tool framing
    allowance). Output tokens are bounded by the request's hard ``max_tokens`` (or the model's
    maximum output length when the caller does not set one). Billed cost can therefore never exceed
    this value; cached-input discounts only lower the real cost.
    """
    n_msgs = len(messages) if isinstance(messages, (list, tuple)) else 1
    n_tools = len(tools) if isinstance(tools, (list, tuple)) else 0
    prompt_ub = _json_bytes(messages) + _json_bytes(tools or []) + 16 * n_msgs + 32 * n_tools + 256
    return (prompt_ub * price_in_per_mtok + int(max_output_tokens) * price_out_per_mtok) / 1e6


class CostTracker:
    """Thread-safe persistent cost tracker with PRE-DISPATCH budget reservation.

    Every paid request must first ``reserve()`` a provable upper bound on its cost; the reservation is
    rejected (``BudgetExceeded``, nothing dispatched) if ``spent + outstanding + reservation`` would
    exceed ``budget - safety_margin``. After the request returns, ``settle()`` records the actual cost
    (preferring authoritative provider-reported USD when available), releases the reservation, and
    evaluates billing-drift and remote-poll circuit breakers. Requests that fail ambiguously
    (timeouts, connection drops, 5xx — the provider may still bill) are conservatively charged their
    full reservation. The JSONL ledger may be shared across runs so corrected reruns draw from the
    same aggregate budget.
    """

    def __init__(
        self,
        budget_usd: float | None = None,
        ledger_path: Path | None = None,
        safety_margin_usd: float = 0.0,
        tag: str = "",
        campaign: str = "",
        project: str = "AgentSentry",
        provider_drift_rel_tol: float = 0.05,
        provider_drift_abs_floor_usd: float = 0.25,
        provider_poll_fn: Callable[[], float] | None = None,
        provider_poll_every: int = 100,
        provider_baseline_usd: float | None = None,
        portfolio_sqlite_path: Path | str | None = None,
    ) -> None:
        self.session_total: float = 0.0
        self.cumulative_total: float = 0.0
        self.prior_cumulative: float = 0.0
        self.session_static_total: float = 0.0
        self.session_provider_total: float = 0.0
        self._session_static_on_provider_calls: float = 0.0
        self.provider_reported_calls: int = 0
        self.outstanding: float = 0.0
        self.calls: int = 0
        self.cache_hits: int = 0
        self.rejected_reservations: int = 0
        self.ambiguous_charges: int = 0
        self.budget: float | None = budget_usd
        self.safety_margin: float = float(safety_margin_usd or 0.0)
        self.tag = tag
        self.campaign: str = str(campaign or tag or "")
        self.project: str = str(project or "AgentSentry")
        self.provider_drift_rel_tol: float = float(provider_drift_rel_tol)
        self.provider_drift_abs_floor_usd: float = float(provider_drift_abs_floor_usd)
        self.provider_poll_fn: Callable[[], float] | None = provider_poll_fn
        self.provider_poll_every: int = max(1, int(provider_poll_every))
        self.provider_baseline_usd: float | None = (
            None if provider_baseline_usd is None else float(provider_baseline_usd)
        )
        self.last_provider_remote_usd: float | None = None
        self.last_provider_remote_delta_usd: float | None = None
        self.ledger_path: Path | None = Path(ledger_path) if ledger_path is not None else None
        self.portfolio_sqlite_path: Path | None = (
            Path(portfolio_sqlite_path) if portfolio_sqlite_path is not None else None
        )
        self._lock = threading.Lock()
        self._poll_lock = threading.Lock()
        self._halted_reason: str | None = None
        self._halted_exc_cls: type[BudgetExceeded] = BudgetExceeded
        if self.ledger_path is not None and self.ledger_path.exists():
            self._load_ledger()
        self.prior_cumulative = self.cumulative_total

    def _latch_halt_locked(self, exc_cls: type[BudgetExceeded], reason: str) -> None:
        """Latch a fail-closed halt state (caller holds ``self._lock``)."""
        if self._halted_reason is None:
            self._halted_reason = reason
            self._halted_exc_cls = exc_cls

    @property
    def hard_cap(self) -> float | None:
        return None if self.budget is None else max(0.0, float(self.budget) - self.safety_margin)

    def reserve(self, est_usd: float) -> float:
        """Reserve ``est_usd`` before dispatching a paid request; raise if it could breach the cap."""
        est = max(0.0, float(est_usd))
        poll_fn: Callable[[], float] | None = None
        with self._lock:
            if self._halted_reason is not None:
                raise self._halted_exc_cls(self._halted_reason)
            cap = self.hard_cap
            if cap is not None and self.cumulative_total + self.outstanding + est > cap:
                self.rejected_reservations += 1
                raise BudgetExceeded(
                    f"Budget reservation refused: spent ${self.cumulative_total:.4f} + outstanding "
                    f"${self.outstanding:.4f} + request ${est:.4f} > cap ${cap:.2f}"
                )
            if self.provider_poll_fn is not None and self.provider_baseline_usd is None:
                poll_fn = self.provider_poll_fn
            else:
                self.outstanding += est
                return est

        # Pre-dispatch baseline initialization under _poll_lock so call 1 is NEVER absorbed into baseline.
        with self._poll_lock:
            with self._lock:
                if self._halted_reason is not None:
                    raise self._halted_exc_cls(self._halted_reason)
                need_baseline = self.provider_baseline_usd is None
            if need_baseline and poll_fn is not None:
                try:
                    baseline = float(poll_fn())
                except BudgetExceeded as e:
                    with self._lock:
                        self._latch_halt_locked(type(e), str(e))
                    raise
                except Exception as e:
                    msg = f"Provider baseline poll failed (fail-closed): {redact_secrets(str(e))}"
                    with self._lock:
                        self._latch_halt_locked(BillingDriftExceeded, msg)
                    raise BillingDriftExceeded(msg) from e
                with self._lock:
                    if self.provider_baseline_usd is None:
                        self.provider_baseline_usd = baseline
                        if self.last_provider_remote_usd is None or baseline > self.last_provider_remote_usd:
                            self.last_provider_remote_usd = baseline
                            self.last_provider_remote_delta_usd = 0.0

        with self._lock:
            if self._halted_reason is not None:
                raise self._halted_exc_cls(self._halted_reason)
            cap = self.hard_cap
            if cap is not None and self.cumulative_total + self.outstanding + est > cap:
                self.rejected_reservations += 1
                raise BudgetExceeded(
                    f"Budget reservation refused: spent ${self.cumulative_total:.4f} + outstanding "
                    f"${self.outstanding:.4f} + request ${est:.4f} > cap ${cap:.2f}"
                )
            self.outstanding += est
            return est

    def release(self, reservation: float) -> None:
        """Release a reservation for a request that was definitively NOT billed (client-side reject)."""
        with self._lock:
            self.outstanding = max(0.0, self.outstanding - float(reservation))

    def settle(
        self,
        reservation: float,
        actual_usd: float,
        *,
        source: str = "unknown",
        model: str = "",
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        status: str = "ok",
        response_model: str | None = None,
        provider_cost_usd: float | None = None,
        static_est_cost_usd: float | None = None,
    ) -> None:
        """Release the reservation, durably record the charge, and check billing-drift circuit breakers."""
        drift_err: Exception | None = None
        should_poll = False
        poll_fn: Callable[[], float] | None = None
        with self._lock:
            self.outstanding = max(0.0, self.outstanding - float(reservation))
            settled = float(actual_usd)
            if settled > float(reservation) + 1e-12:
                log.warning("Actual cost $%.6f exceeded reservation $%.6f (%s)", settled, reservation, source)
            if status != "ok":
                self.ambiguous_charges += 1
            static_val = float(static_est_cost_usd) if static_est_cost_usd is not None else settled
            prov_val = _parse_nonneg_float(provider_cost_usd)
            if status == "ok":
                self.session_static_total += static_val
                if prov_val is not None:
                    self.provider_reported_calls += 1
                    self.session_provider_total += prov_val
                    self._session_static_on_provider_calls += static_val
            self._record(
                settled,
                source,
                model,
                prompt_tokens,
                completion_tokens,
                status,
                reservation,
                response_model=response_model,
                provider_cost_usd=prov_val,
                static_est_cost_usd=static_val if status == "ok" else None,
            )
            if status == "ok" and self.provider_reported_calls > 0:
                p_tot = self.session_provider_total
                s_tot = self._session_static_on_provider_calls
                tol = max(self.provider_drift_abs_floor_usd, self.provider_drift_rel_tol * max(p_tot, s_tot))
                if abs(p_tot - s_tot) > tol:
                    msg = (
                        f"Provider billing drift exceeded: provider=${p_tot:.4f} vs static_est=${s_tot:.4f} "
                        f"(diff=${abs(p_tot - s_tot):.4f} > tol=${tol:.4f})"
                    )
                    self._latch_halt_locked(BillingDriftExceeded, msg)
                    drift_err = BillingDriftExceeded(msg)
            if (
                drift_err is None
                and status == "ok"
                and self.provider_poll_fn is not None
                and self.calls % self.provider_poll_every == 0
            ):
                should_poll = True
                poll_fn = self.provider_poll_fn

        if drift_err is not None:
            raise drift_err

        if should_poll and poll_fn is not None:
            with self._poll_lock:
                with self._lock:
                    if self._halted_reason is not None:
                        raise self._halted_exc_cls(self._halted_reason)
                try:
                    cur = float(poll_fn())
                except BudgetExceeded as e:
                    with self._lock:
                        self._latch_halt_locked(type(e), str(e))
                    raise
                except Exception as e:
                    msg = f"Provider usage poll failed (fail-closed): {redact_secrets(str(e))}"
                    with self._lock:
                        self._latch_halt_locked(BillingDriftExceeded, msg)
                    raise BillingDriftExceeded(msg) from e
                with self._lock:
                    if self.provider_baseline_usd is None:
                        self.provider_baseline_usd = cur
                    # Monotonic remote usage snapshot so out-of-order responses never regress usage.
                    if self.last_provider_remote_usd is not None and cur < self.last_provider_remote_usd:
                        cur = self.last_provider_remote_usd
                    remote_delta = max(0.0, cur - self.provider_baseline_usd)
                    self.last_provider_remote_usd = cur
                    self.last_provider_remote_delta_usd = remote_delta
                    self._sync_portfolio_ledger()
                    cap = self.hard_cap
                    if cap is not None and (remote_delta + self.prior_cumulative) > cap:
                        msg = (
                            f"Provider usage poll exceeded hard cap: remote_delta=${remote_delta:.4f} + "
                            f"prior=${self.prior_cumulative:.4f} > cap=${cap:.2f}"
                        )
                        self._latch_halt_locked(BudgetExceeded, msg)
                        raise BudgetExceeded(msg)
                    tol = max(
                        self.provider_drift_abs_floor_usd,
                        self.provider_drift_rel_tol * max(remote_delta, self.session_total),
                    )
                    if abs(remote_delta - self.session_total) > tol:
                        msg = (
                            f"Provider poll drift exceeded: remote_delta=${remote_delta:.4f} vs "
                            f"session_ledger=${self.session_total:.4f} "
                            f"(diff=${abs(remote_delta - self.session_total):.4f} > tol=${tol:.4f})"
                        )
                        self._latch_halt_locked(BillingDriftExceeded, msg)
                        raise BillingDriftExceeded(msg)

    def _load_ledger(self) -> None:
        # Fail CLOSED: an existing but unreadable ledger must stop the run, never reset spend to $0.
        assert self.ledger_path is not None
        with self.ledger_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    # A torn final line (e.g. power loss) cannot be trusted; count its reservation if any.
                    log.warning("Unparseable ledger line in %s; ignoring", self.ledger_path)
                    continue
                self.cumulative_total += float(rec.get("cost_usd", 0.0))

    @property
    def total(self) -> float:
        """Cumulative spend across resumed runs (never resets to $0.00 on resume)."""
        with self._lock:
            return self.cumulative_total

    def check_budget(self) -> None:
        """Raise ``BudgetExceeded`` if halted or the budget (net of outstanding reservations) is exhausted."""
        with self._lock:
            if self._halted_reason is not None:
                raise self._halted_exc_cls(self._halted_reason)
            cap = self.hard_cap
            if cap is not None and self.cumulative_total + self.outstanding >= cap:
                raise BudgetExceeded(
                    f"API budget exhausted: ${self.cumulative_total:.4f} (+${self.outstanding:.4f} "
                    f"outstanding) >= ${cap:.2f}"
                )

    def record_cache_hit(self) -> None:
        with self._lock:
            self.cache_hits += 1

    def _sync_portfolio_ledger(self) -> None:
        # Caller holds self._lock.
        if self.portfolio_sqlite_path is None:
            return
        label = str(self.campaign or self.tag)
        note = f"tag={self.tag}; session_usd={self.session_total:.6f}"
        has_poll = self.last_provider_remote_delta_usd is not None
        if has_poll:
            unresolved_usd = abs(float(self.last_provider_remote_delta_usd) - self.session_total)
            unresolved_flag = 0
        else:
            unresolved_usd = max(0.0, self.session_total - self.session_provider_total)
            unresolved_flag = 1 if (self.calls > 0 and self.provider_reported_calls < self.calls) else 0
        try:
            self.portfolio_sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(str(self.portfolio_sqlite_path), timeout=10.0) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS portfolio_ledger (
                        project TEXT NOT NULL,
                        campaign TEXT NOT NULL,
                        label TEXT NOT NULL,
                        tag TEXT NOT NULL,
                        actual_usd REAL NOT NULL,
                        session_usd REAL NOT NULL,
                        provider_reported_usd REAL NOT NULL,
                        static_est_usd REAL NOT NULL,
                        provider_reported_calls INTEGER NOT NULL,
                        calls INTEGER NOT NULL,
                        unresolved_reconciliation INTEGER NOT NULL,
                        unresolved_reconciliation_usd REAL NOT NULL,
                        budget_usd REAL,
                        note TEXT NOT NULL DEFAULT '',
                        updated_ts REAL NOT NULL,
                        PRIMARY KEY (project, campaign, label)
                    )
                    """
                )
                conn.execute(
                    """
                    INSERT INTO portfolio_ledger (
                        project, campaign, label, tag, actual_usd, session_usd,
                        provider_reported_usd, static_est_usd, provider_reported_calls,
                        calls, unresolved_reconciliation, unresolved_reconciliation_usd,
                        budget_usd, note, updated_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(project, campaign, label) DO UPDATE SET
                        tag = excluded.tag,
                        actual_usd = MAX(portfolio_ledger.actual_usd, excluded.actual_usd),
                        session_usd = excluded.session_usd,
                        provider_reported_usd = excluded.provider_reported_usd,
                        static_est_usd = excluded.static_est_usd,
                        provider_reported_calls = excluded.provider_reported_calls,
                        calls = excluded.calls,
                        unresolved_reconciliation = excluded.unresolved_reconciliation,
                        unresolved_reconciliation_usd = excluded.unresolved_reconciliation_usd,
                        budget_usd = excluded.budget_usd,
                        note = excluded.note,
                        updated_ts = excluded.updated_ts
                    """,
                    (
                        self.project,
                        self.campaign,
                        label,
                        self.tag,
                        round(self.cumulative_total, 6),
                        round(self.session_total, 6),
                        round(self.session_provider_total, 6),
                        round(self.session_static_total, 6),
                        int(self.provider_reported_calls),
                        int(self.calls),
                        int(unresolved_flag),
                        round(unresolved_usd, 6),
                        self.budget,
                        note,
                        time.time(),
                    ),
                )
                conn.commit()
        except (OSError, sqlite3.Error) as e:
            msg = f"Portfolio SQLite ledger persistence failed: {redact_secrets(str(e))}"
            self._latch_halt_locked(LedgerPersistenceError, msg)
            raise LedgerPersistenceError(msg) from e

    def _record(
        self,
        cost,
        source,
        model,
        prompt_tokens,
        completion_tokens,
        status,
        reservation,
        response_model=None,
        provider_cost_usd=None,
        static_est_cost_usd=None,
    ) -> None:
        # Caller holds self._lock.
        self.session_total += cost
        self.cumulative_total += cost
        self.calls += 1
        if self.ledger_path is not None:
            rec = {
                "ts": time.time(),
                "project": self.project,
                "campaign": self.campaign,
                "tag": self.tag,
                "source": source,
                "model": model,
                "response_model": response_model,
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(completion_tokens),
                "cost_usd": cost,
                "provider_cost_usd": provider_cost_usd,
                "static_est_cost_usd": static_est_cost_usd,
                "reserved_usd": float(reservation),
                "status": status,
            }
            try:
                self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
                with self.ledger_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
            except OSError as e:
                msg = f"JSONL ledger persistence failed: {redact_secrets(str(e))}"
                self._latch_halt_locked(LedgerPersistenceError, msg)
                raise LedgerPersistenceError(msg) from e
        self._sync_portfolio_ledger()

    def add(
        self,
        usd: float,
        *,
        source: str = "unknown",
        model: str = "",
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        """Retrospective charge without a prior reservation (legacy path; raises once over budget)."""
        with self._lock:
            val = float(usd)
            self.session_static_total += val
            self._record(
                val,
                source,
                model,
                prompt_tokens,
                completion_tokens,
                "ok",
                0.0,
                provider_cost_usd=None,
                static_est_cost_usd=val,
            )
            if self.budget is not None and self.cumulative_total > self.budget:
                raise BudgetExceeded(
                    f"API budget exceeded: ${self.cumulative_total:.4f} > ${self.budget:.2f}"
                )

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "project": self.project,
                "campaign": self.campaign,
                "session_usd": round(self.session_total, 6),
                "cumulative_usd": round(self.cumulative_total, 6),
                "session_static_usd": round(self.session_static_total, 6),
                "session_provider_usd": round(self.session_provider_total, 6),
                "provider_reported_calls": self.provider_reported_calls,
                "provider_baseline_usd": self.provider_baseline_usd,
                "last_provider_remote_usd": self.last_provider_remote_usd,
                "last_provider_remote_delta_usd": self.last_provider_remote_delta_usd,
                "outstanding_reserved_usd": round(self.outstanding, 6),
                "calls": self.calls,
                "cache_hits": self.cache_hits,
                "rejected_reservations": self.rejected_reservations,
                "ambiguous_conservative_charges": self.ambiguous_charges,
                "budget_usd": self.budget,
                "safety_margin_usd": self.safety_margin,
                "hard_cap_usd": self.hard_cap,
                "halted_reason": self._halted_reason,
                "ledger_path": str(self.ledger_path) if self.ledger_path else None,
                "portfolio_sqlite_path": str(self.portfolio_sqlite_path) if self.portfolio_sqlite_path else None,
            }


GLOBAL_COSTS = CostTracker()


def reserved_call(
    send: Any,
    *,
    messages: Any,
    tools: Any,
    max_output_tokens: int,
    price_in: float,
    price_out: float,
    source: str,
    model: str,
    usage_of: Any,
    provider_cost_of: Callable[[Any], float | None] | None = None,
) -> Any:
    """Dispatch ONE paid request under a pre-dispatch budget reservation.

    ``send()`` performs exactly one HTTP request (SDK-internal retries must be disabled);
    ``usage_of(resp)`` returns ``(prompt_tokens, completion_tokens)``. Authoritative provider-reported
    cost (when returned by ``provider_cost_of(resp)`` / ``extract_provider_cost(resp)``) is settled
    into the ledger alongside ``static_est_cost_usd``. Each retry attempt by any caller passes
    through here again and is reserved/charged independently.
    """
    tracker = GLOBAL_COSTS
    est = upper_bound_call_cost(messages, tools, max_output_tokens, price_in, price_out)
    tracker.reserve(est)
    try:
        resp = send()
        usage = usage_of(resp)
        if usage is None:
            raise RuntimeError("response carried no usage block; charging reservation conservatively")
        p_tok, c_tok = usage
    except BaseException as e:
        if type(e).__name__ in _UNBILLED_ERRORS:
            tracker.release(est)
        else:
            # Timeout / connection drop / 5xx / interrupt / unreadable usage: the provider may still
            # bill -> charge the full upper bound conservatively so the cap remains provably safe.
            tracker.settle(est, est, source=source, model=model, status=f"ambiguous:{type(e).__name__}")
        raise
    static_est_cost_usd = (int(p_tok) * price_in + int(c_tok) * price_out) / 1e6
    pc_fn = extract_provider_cost if provider_cost_of is None else provider_cost_of
    provider_cost_usd = _parse_nonneg_float(pc_fn(resp))
    settled = float(provider_cost_usd) if provider_cost_usd is not None else static_est_cost_usd
    tracker.settle(
        est,
        settled,
        source=source,
        model=model,
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        response_model=getattr(resp, "response_model", None) or getattr(resp, "model", None),
        provider_cost_usd=provider_cost_usd,
        static_est_cost_usd=static_est_cost_usd,
    )
    return resp


class _RateLimiter:
    def __init__(self, rpm: int) -> None:
        self.interval = 60.0 / max(rpm, 1)
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = self._next - now
            self._next = max(now, self._next) + self.interval
        if delay > 0:
            time.sleep(delay)


class ChatClient:
    """Backend-agnostic chat client. Construct with an agent/judge entry from the config."""

    def __init__(self, spec: dict[str, Any], cache_dir: Path | None = None) -> None:
        self.spec = spec
        self.name: str = spec["name"]
        self.backend: str = spec["backend"]
        self.model: str = spec["model"]
        self.temperature: float = float(spec.get("temperature", 0.0))
        self.max_tokens: int = int(spec.get("max_tokens", 1024))
        self.price_in = float(spec.get("price_in_per_mtok", 0.0))
        self.price_out = float(spec.get("price_out_per_mtok", 0.0))
        self.cache_dir = cache_dir
        self.max_retries = int(spec.get("max_retries", 6))
        self._limiter = _RateLimiter(int(spec.get("rpm", 500)))
        self._client: Any = None
        if self.backend == "openai_compat":
            from openai import OpenAI

            key_env = spec.get("api_key_env", "OPENAI_API_KEY")
            raw_base_url = spec.get("base_url")
            expanded_base_url = os.path.expandvars(raw_base_url) if raw_base_url else None
            key = (os.environ.get(key_env) or "").strip()
            if not key:
                if _is_localhost_url(expanded_base_url):
                    key = "EMPTY"
                else:
                    raise RuntimeError(f"Missing API key env var {key_env} for agent {self.name}")
            kwargs: dict[str, Any] = {
                "api_key": key,
                "timeout": float(spec.get("timeout_s", 120)),
                # SDK-internal retries are disabled: every attempt must pass through the budget
                # reservation in ``reserved_call`` (retries are handled by ``chat`` instead).
                "max_retries": 0,
            }
            if expanded_base_url:
                kwargs["base_url"] = expanded_base_url
            self._client = OpenAI(**kwargs)
        elif self.backend == "anthropic":
            import anthropic

            key_env = spec.get("api_key_env", "ANTHROPIC_API_KEY")
            key = (os.environ.get(key_env) or "").strip()
            if not key:
                raise RuntimeError(f"Missing API key env var {key_env} for agent {self.name}")
            self._client = anthropic.Anthropic(api_key=key, max_retries=0)
        elif self.backend != "mock":
            raise ValueError(f"unknown backend {self.backend}")

    def _max_output_bound(self) -> int:
        if self.spec.get("reasoning_effort"):
            return self.max_tokens * 4
        return self.max_tokens

    # ------------------------------------------------------------------ public
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        seed: int = 0,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        temp = self.temperature if temperature is None else temperature
        key = stable_hash([self.backend, self.model, messages, tools, temp, seed, json_mode], 24)
        cached = self._cache_get(key)
        if cached is not None:
            return cached
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                GLOBAL_COSTS.check_budget()
                self._limiter.wait()
                t0 = time.monotonic()
                if self.backend == "openai_compat":
                    send = lambda: self._chat_openai(messages, tools, seed, temp, json_mode)  # noqa: E731
                elif self.backend == "anthropic":
                    send = lambda: self._chat_anthropic(messages, tools, temp)  # noqa: E731
                else:
                    raise RuntimeError("mock backend must be used through MockChatClient")
                resp = reserved_call(
                    send,
                    messages=messages,
                    tools=tools,
                    max_output_tokens=self._max_output_bound(),
                    price_in=self.price_in,
                    price_out=self.price_out,
                    source=self.name,
                    model=self.model,
                    usage_of=lambda r: None if (r.prompt_tokens or 0) <= 0 else (r.prompt_tokens, r.completion_tokens),
                )
                resp.latency_s = time.monotonic() - t0
                static_est = (resp.prompt_tokens * self.price_in + resp.completion_tokens * self.price_out) / 1e6
                resp.cost_usd = (
                    float(resp.provider_cost_usd)
                    if (resp.provider_cost_usd is not None and resp.provider_cost_usd >= 0)
                    else static_est
                )
                self._cache_put(key, resp)
                return resp
            except BudgetExceeded:
                raise
            except Exception as e:  # network / rate-limit / server errors
                last_err = e
                if _is_fatal(e):
                    raise
                sleep = min(60.0, 2.0 ** attempt + 0.5)
                log.warning(
                    "LLM call failed (%s: %s); retry %d in %.1fs",
                    type(e).__name__,
                    redact_secrets(str(e)),
                    attempt + 1,
                    sleep,
                )
                time.sleep(sleep)
        raise RuntimeError(f"LLM call failed after {self.max_retries} retries: {redact_secrets(str(last_err))}")

    # ---------------------------------------------------------------- backends
    def _chat_openai(self, messages, tools, seed, temp, json_mode) -> LLMResponse:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if not self.spec.get("no_temperature", False):
            kwargs["temperature"] = temp
        if self.spec.get("reasoning_effort"):
            kwargs["reasoning_effort"] = self.spec["reasoning_effort"]
            kwargs["max_completion_tokens"] = self.max_tokens * 4
        else:
            kwargs["max_tokens"] = self.max_tokens
        if self.spec.get("send_seed", True):
            kwargs["seed"] = seed
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if json_mode and self.spec.get("json_mode", True):
            kwargs["response_format"] = {"type": "json_object"}
        inject_provider_usage_extra_body(self.spec, kwargs)
        r = self._client.chat.completions.create(**kwargs)
        msg = r.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
                if not isinstance(args, dict):
                    args = {"_raw": args}
            except json.JSONDecodeError:
                args = {"_unparsed": tc.function.arguments}
            calls.append(ToolCall(name=tc.function.name, args=args, call_id=tc.id or ""))
        usage = r.usage
        return LLMResponse(
            content=msg.content or "",
            tool_calls=calls,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            response_model=getattr(r, "model", None),
            provider_cost_usd=extract_provider_cost(r),
        )

    def _chat_anthropic(self, messages, tools, temp) -> LLMResponse:
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        conv: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "system":
                continue
            if m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                if conv and conv[-1]["role"] == "user" and isinstance(conv[-1]["content"], list):
                    conv[-1]["content"].append(block)
                else:
                    conv.append({"role": "user", "content": [block]})
            elif m["role"] == "assistant" and m.get("tool_calls"):
                blocks: list[dict[str, Any]] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for tc in m["tool_calls"]:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc["id"],
                            "name": tc["function"]["name"],
                            "input": json.loads(tc["function"]["arguments"] or "{}"),
                        }
                    )
                conv.append({"role": "assistant", "content": blocks})
            else:
                text_val = m["content"] or ""
                if m["role"] == "user" and conv and conv[-1]["role"] == "user":
                    if isinstance(conv[-1]["content"], list):
                        conv[-1]["content"].append({"type": "text", "text": text_val})
                    else:
                        conv[-1]["content"] = f"{conv[-1]['content']}\n\n{text_val}"
                else:
                    conv.append({"role": m["role"], "content": text_val})
        a_tools = [
            {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "input_schema": t["function"]["parameters"],
            }
            for t in tools or []
        ]
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": conv,
            "temperature": temp,
        }
        if a_tools:
            kwargs["tools"] = a_tools
        r = self._client.messages.create(**kwargs)
        text, calls = "", []
        for b in r.content:
            if b.type == "text":
                text += b.text
            elif b.type == "tool_use":
                calls.append(ToolCall(name=b.name, args=dict(b.input), call_id=b.id))
        return LLMResponse(
            content=text,
            tool_calls=calls,
            prompt_tokens=r.usage.input_tokens,
            completion_tokens=r.usage.output_tokens,
        )

    # ------------------------------------------------------------------- cache
    def _cache_path(self, key: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / self.name / key[:2] / f"{key}.json"

    def _cache_get(self, key: str) -> LLMResponse | None:
        p = self._cache_path(key)
        if p is None or not p.exists():
            return None
        try:
            d = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):
            return None
        d.pop("original_cost_usd", None)
        d.pop("original_provider_cost_usd", None)
        d["tool_calls"] = [ToolCall(**c) for c in d["tool_calls"]]
        resp = LLMResponse(**d)
        resp.cached = True
        resp.cost_usd = 0.0  # already paid on initial miss
        resp.provider_cost_usd = None
        GLOBAL_COSTS.record_cache_hit()
        return resp

    def _cache_put(self, key: str, resp: LLMResponse) -> None:
        """Atomically persist a cached response using a unique UUID temp path (Core v0.1.0)."""
        p = self._cache_path(key)
        if p is None:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        d = {
            "content": resp.content,
            "tool_calls": [{"name": c.name, "args": c.args, "call_id": c.call_id} for c in resp.tool_calls],
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "cost_usd": resp.cost_usd,
            "original_cost_usd": resp.cost_usd,
            "provider_cost_usd": resp.provider_cost_usd,
            "original_provider_cost_usd": resp.provider_cost_usd,
            "latency_s": resp.latency_s,
            "response_model": resp.response_model,
        }
        tmp = p.with_suffix(f".{uuid.uuid4().hex}.tmp")
        tmp.write_text(json.dumps(d))
        tmp.replace(p)


def _is_fatal(e: Exception) -> bool:
    name = type(e).__name__
    return name in {"AuthenticationError", "PermissionDeniedError", "NotFoundError", "BadRequestError"}


def make_client(spec: dict[str, Any], cache_dir: Path | None) -> Any:
    if spec["backend"] == "mock":
        from .mock import MockChatClient

        return MockChatClient(spec)
    return ChatClient(spec, cache_dir)
