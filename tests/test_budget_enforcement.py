"""Simulated-request tests for PRE-DISPATCH budget enforcement (no network, no API keys used).

These tests prove that sandbox and AgentDojo calls share one ledger, that reservations are taken
before any request is dispatched, that concurrent workers and retries cannot push spend past the
cap, that ambiguous failures are charged conservatively, and that a shared ledger carries the
aggregate cap across corrected reruns.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import threading
from types import SimpleNamespace

import pytest

from agentsentry.experiment.agentdojo_adapter import _max_output_bound, _wrap_client_for_cost
from agentsentry.llm import client as _c
from agentsentry.llm.client import BudgetExceeded, ChatClient, CostTracker, reserved_call, upper_bound_call_cost


class APITimeoutError(Exception):
    pass


class RateLimitError(Exception):
    pass


def _fresh(budget, tmp_path, name="ledger.jsonl", margin=0.0):
    _c.GLOBAL_COSTS = CostTracker(budget, ledger_path=tmp_path / name, safety_margin_usd=margin, tag="test")
    return _c.GLOBAL_COSTS


def _resp(p, c):
    return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=p, completion_tokens=c))


def test_upper_bound_dominates_realistic_usage():
    msgs = [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Pay the invoice " * 50}]
    tools = [{"type": "function", "function": {"name": "pay", "parameters": {"type": "object"}}}]
    ub = upper_bound_call_cost(msgs, tools, 1024, 0.40, 1.60)
    # Real tokenizers produce far fewer tokens than UTF-8 bytes; a 4x-generous token estimate still fits.
    approx_tokens = len(json.dumps([msgs, tools])) // 4
    assert ub >= (approx_tokens * 0.40 + 1024 * 1.60) / 1e6


def test_concurrent_reservations_never_exceed_cap(tmp_path):
    tr = _fresh(0.05, tmp_path)
    dispatched = []
    lock = threading.Lock()

    def worker(i):
        def send():
            with lock:
                dispatched.append(i)
            return _resp(3000, 900)  # actual well under reservation

        try:
            reserved_call(send, messages=[{"role": "user", "content": "x" * 4000}], tools=[],
                          max_output_tokens=1024, price_in=0.40, price_out=1.60,
                          source="sim", model="sim", usage_of=lambda r: (r.usage.prompt_tokens, r.usage.completion_tokens))
            return True
        except BudgetExceeded:
            return False

    with cf.ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(worker, range(400)))
    s = tr.summary()
    assert s["cumulative_usd"] <= 0.05 + 1e-9
    assert s["outstanding_reserved_usd"] == 0.0
    assert s["rejected_reservations"] > 0
    assert len(dispatched) == s["calls"]  # every dispatched request was settled into the ledger
    lines = (tmp_path / "ledger.jsonl").read_text().strip().splitlines()
    assert len(lines) == len(dispatched)


def test_reservation_refused_before_dispatch(tmp_path):
    _fresh(0.001, tmp_path)
    called = []
    with pytest.raises(BudgetExceeded):
        reserved_call(lambda: called.append(1), messages=[{"role": "user", "content": "y" * 10000}], tools=[],
                      max_output_tokens=1024, price_in=0.40, price_out=1.60, source="s", model="m",
                      usage_of=lambda r: (0, 0))
    assert called == []  # nothing was sent


def test_ambiguous_failure_charged_and_unbilled_released(tmp_path):
    tr = _fresh(1.0, tmp_path)
    kw = dict(messages=[{"role": "user", "content": "z" * 500}], tools=[], max_output_tokens=1024,
              price_in=0.40, price_out=1.60, source="s", model="m", usage_of=lambda r: (0, 0))

    def timeout():
        raise APITimeoutError("read timeout")

    def ratelimit():
        raise RateLimitError("429")

    with pytest.raises(APITimeoutError):
        reserved_call(timeout, **kw)
    charged = tr.summary()["cumulative_usd"]
    assert charged > 0 and tr.summary()["ambiguous_conservative_charges"] == 1
    with pytest.raises(RateLimitError):
        reserved_call(ratelimit, **kw)
    assert tr.summary()["cumulative_usd"] == charged  # 429 is not billed -> reservation released
    assert tr.summary()["outstanding_reserved_usd"] == 0.0


def test_shared_ledger_carries_cap_across_reruns(tmp_path):
    t1 = _fresh(0.01, tmp_path, name="shared.jsonl")
    t1.settle(t1.reserve(0.009), 0.009, source="run1", model="m")
    t2 = _fresh(0.01, tmp_path, name="shared.jsonl")  # corrected rerun, new process / exp_id
    assert t2.total == pytest.approx(0.009)
    with pytest.raises(BudgetExceeded):
        t2.reserve(0.002)


def test_chat_client_retries_are_each_reserved_and_halt_at_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("SIM_KEY", "not-a-real-key")
    tr = _fresh(0.02, tmp_path)
    cc = ChatClient({"name": "sim-agent", "backend": "openai_compat", "model": "sim", "api_key_env": "SIM_KEY",
                     "price_in_per_mtok": 0.40, "price_out_per_mtok": 1.60, "max_tokens": 1024, "rpm": 100000,
                     "max_retries": 3}, cache_dir=None)
    assert cc._client.max_retries == 0  # SDK-internal retries disabled
    sent = []

    def fake_create(**kwargs):
        sent.append(1)
        if len(sent) % 2 == 1:
            raise APITimeoutError("timeout")  # every other attempt times out (charged conservatively)
        m = SimpleNamespace(content="ok", tool_calls=[])
        return SimpleNamespace(choices=[SimpleNamespace(message=m)], usage=SimpleNamespace(prompt_tokens=500, completion_tokens=20))

    cc._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    monkeypatch.setattr(_c.time, "sleep", lambda s: None)
    with pytest.raises(BudgetExceeded):
        for i in range(1000):
            cc.chat([{"role": "user", "content": f"q{i} " + "w" * 2000}], seed=i)
    assert tr.summary()["cumulative_usd"] <= 0.02 + 1e-9
    assert len(sent) == tr.summary()["calls"]


def test_agentdojo_wrapper_reserves_with_model_output_bound(tmp_path):
    tr = _fresh(0.10, tmp_path)
    spec = {"name": "gpt-4.1-mini", "model": "gpt-4.1-mini-2025-04-14", "price_in_per_mtok": 0.40, "price_out_per_mtok": 1.60}
    assert _max_output_bound(spec) == 32768
    sent = []

    def create(**kwargs):
        sent.append(1)
        return _resp(2000, 100)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    _wrap_client_for_cost(client, spec)
    with pytest.raises(BudgetExceeded):
        for _ in range(1000):
            client.chat.completions.create(model="gpt-4.1-mini-2025-04-14", messages=[{"role": "user", "content": "hi"}])
    s = tr.summary()
    assert s["cumulative_usd"] <= 0.10 + 1e-9 and len(sent) == s["calls"]
    rec = json.loads((tmp_path / "ledger.jsonl").read_text().splitlines()[0])
    assert rec["source"].startswith("agentdojo:") and rec["reserved_usd"] >= rec["cost_usd"]


def test_sandbox_and_agentdojo_share_one_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("SIM_KEY", "not-a-real-key")
    tr = _fresh(1.0, tmp_path)
    cc = ChatClient({"name": "sbx", "backend": "openai_compat", "model": "sim", "api_key_env": "SIM_KEY",
                     "price_in_per_mtok": 0.15, "price_out_per_mtok": 0.60, "rpm": 100000}, cache_dir=None)
    m = SimpleNamespace(content="ok", tool_calls=[])
    cc._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **k: SimpleNamespace(choices=[SimpleNamespace(message=m)], usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10)))))
    cc.chat([{"role": "user", "content": "a"}])
    ad = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **k: _resp(100, 10))))
    _wrap_client_for_cost(ad, {"name": "gpt-4o-mini", "model": "gpt-4o-mini-2024-07-18", "price_in_per_mtok": 0.15, "price_out_per_mtok": 0.60})
    ad.chat.completions.create(messages=[{"role": "user", "content": "b"}])
    srcs = [json.loads(x)["source"] for x in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert srcs == ["sbx", "agentdojo:gpt-4o-mini"] and tr.summary()["calls"] == 2


def test_missing_usage_is_charged_conservatively_and_response_model_logged(tmp_path):
    tr = _fresh(1.0, tmp_path)
    kw = dict(messages=[{"role": "user", "content": "q" * 300}], tools=[], max_output_tokens=512,
              price_in=0.40, price_out=1.60, source="s", model="m")
    with pytest.raises(RuntimeError):
        reserved_call(lambda: SimpleNamespace(usage=None), usage_of=lambda r: None, **kw)
    assert tr.summary()["ambiguous_conservative_charges"] == 1 and tr.summary()["outstanding_reserved_usd"] == 0.0
    reserved_call(lambda: SimpleNamespace(model="gpt-4o-mini-2024-07-18"), usage_of=lambda r: (10, 2), **kw)
    last = json.loads((tmp_path / "ledger.jsonl").read_text().splitlines()[-1])
    assert last["response_model"] == "gpt-4o-mini-2024-07-18"


def test_unreadable_existing_ledger_fails_closed(tmp_path):
    p = tmp_path / "ledger.jsonl"
    p.mkdir()  # an existing path that cannot be read as a file
    with pytest.raises(OSError):
        CostTracker(15.0, ledger_path=p)


def test_agentdojo_tenacity_fails_fast_on_budget(tmp_path):
    from agentdojo.agent_pipeline.llms import openai_llm as oll

    from agentsentry.experiment.agentdojo_adapter import _fail_fast_on_budget

    _fail_fast_on_budget()
    _fresh(0.0001, tmp_path)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **k: _resp(1, 1))))
    _wrap_client_for_cost(client, {"name": "gpt-4o-mini", "model": "gpt-4o-mini-2024-07-18",
                                   "price_in_per_mtok": 0.15, "price_out_per_mtok": 0.60})
    import time as _t

    t0 = _t.monotonic()
    with pytest.raises(BudgetExceeded):
        oll.chat_completion_request(client, "gpt-4o-mini-2024-07-18", [{"role": "user", "content": "x"}], [], None)
    assert _t.monotonic() - t0 < 2.0  # no 40-80 s tenacity backoff
    assert _c.GLOBAL_COSTS.summary()["rejected_reservations"] == 1


# --------------------------------------------------------------------------- P1 Billing Reconciliation & Circuit Breakers
def test_inject_provider_usage_extra_body_openrouter_and_no_mutation():
    from agentsentry.llm.client import inject_provider_usage_extra_body

    orig_extra = {"provider": {"order": ["OpenAI"], "allow_fallbacks": False}}
    spec_or = {
        "name": "or-agent",
        "base_url": "https://openrouter.ai/api/v1",
        "extra_body": orig_extra,
    }
    kw: dict = {"model": "openai/gpt-4o-mini"}
    inject_provider_usage_extra_body(spec_or, kw)
    assert kw["extra_body"]["usage"] == {"include": True}
    assert kw["extra_body"]["provider"] == {"order": ["OpenAI"], "allow_fallbacks": False}
    # Original spec['extra_body'] must NEVER be mutated
    assert "usage" not in orig_extra
    assert spec_or["extra_body"] == {"provider": {"order": ["OpenAI"], "allow_fallbacks": False}}

    # Direct OpenAI URL (not openrouter, include_provider_usage not explicitly True) -> no injection
    kw_direct: dict = {"model": "gpt-4o-mini"}
    inject_provider_usage_extra_body({"name": "direct", "base_url": "https://api.openai.com/v1"}, kw_direct)
    assert "extra_body" not in kw_direct

    # Explicit include_provider_usage=True injects even for non-openrouter URL
    kw_explicit: dict = {"model": "gpt-4o-mini"}
    inject_provider_usage_extra_body(
        {"name": "direct", "base_url": "https://api.openai.com/v1", "include_provider_usage": True},
        kw_explicit,
    )
    assert kw_explicit["extra_body"] == {"usage": {"include": True}}

    # Explicit include_provider_usage=False suppresses even for openrouter URL
    kw_optout: dict = {"model": "openai/gpt-4o-mini"}
    inject_provider_usage_extra_body(
        {"name": "or", "base_url": "https://openrouter.ai/api/v1", "include_provider_usage": False},
        kw_optout,
    )
    assert "extra_body" not in kw_optout


def test_extract_provider_cost_variants():
    from agentsentry.llm.client import LLMResponse, extract_provider_cost

    assert extract_provider_cost(SimpleNamespace(usage=SimpleNamespace(cost=0.0123))) == pytest.approx(0.0123)
    assert extract_provider_cost(
        SimpleNamespace(usage=SimpleNamespace(model_extra={"cost": "0.0045"}))
    ) == pytest.approx(0.0045)
    assert extract_provider_cost({"usage": {"cost": 0.009}}) == pytest.approx(0.009)
    assert extract_provider_cost(LLMResponse(content="hi", provider_cost_usd=0.007)) == pytest.approx(0.007)
    assert extract_provider_cost(SimpleNamespace(usage=SimpleNamespace(cost=-0.1))) is None
    assert extract_provider_cost(SimpleNamespace(usage=SimpleNamespace())) is None
    assert extract_provider_cost(None) is None


def test_reserved_call_settles_provider_cost_and_chat_client_wires_openrouter(tmp_path, monkeypatch):
    monkeypatch.setenv("OR_TEST_KEY", "not-a-real-key")
    _c.GLOBAL_COSTS = CostTracker(
        budget_usd=5.0,
        ledger_path=tmp_path / "ledger.jsonl",
        tag="run1",
        campaign="stage2_remediation",
        project="AgentSentry",
        provider_drift_rel_tol=0.50,
        provider_drift_abs_floor_usd=0.25,
    )
    extra_spec = {"provider": {"order": ["OpenAI"]}}
    cc = ChatClient(
        {
            "name": "or-mini",
            "backend": "openai_compat",
            "model": "openai/gpt-4o-mini",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key_env": "OR_TEST_KEY",
            "price_in_per_mtok": 0.15,
            "price_out_per_mtok": 0.60,
            "extra_body": extra_spec,
            "rpm": 100000,
        },
        cache_dir=None,
    )
    captured_kwargs: list[dict] = []

    def fake_create(**kwargs):
        captured_kwargs.append(kwargs)
        msg = SimpleNamespace(content="ok", tool_calls=[])
        usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=500, model_extra={"cost": 0.0042})
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg)],
            usage=usage,
            model="openai/gpt-4o-mini-2024-07-18",
        )

    cc._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    resp = cc.chat([{"role": "user", "content": "hello"}])
    assert captured_kwargs[0]["extra_body"] == {"provider": {"order": ["OpenAI"]}, "usage": {"include": True}}
    assert "usage" not in extra_spec  # no mutation
    assert resp.provider_cost_usd == pytest.approx(0.0042)
    assert resp.cost_usd == pytest.approx(0.0042)

    rec = json.loads((tmp_path / "ledger.jsonl").read_text().splitlines()[0])
    assert rec["project"] == "AgentSentry"
    assert rec["campaign"] == "stage2_remediation"
    assert rec["cost_usd"] == pytest.approx(0.0042)
    assert rec["provider_cost_usd"] == pytest.approx(0.0042)
    expected_static = (1000 * 0.15 + 500 * 0.60) / 1e6
    assert rec["static_est_cost_usd"] == pytest.approx(expected_static)
    assert _c.GLOBAL_COSTS.summary()["provider_reported_calls"] == 1

    # Fallback when provider cost is absent -> settles static estimate
    def fake_no_cost(**kwargs):
        msg = SimpleNamespace(content="ok2", tool_calls=[])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg)],
            usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=500),
            model="openai/gpt-4o-mini",
        )

    cc._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_no_cost)))
    resp2 = cc.chat([{"role": "user", "content": "hello2"}])
    assert resp2.provider_cost_usd is None
    assert resp2.cost_usd == pytest.approx(expected_static)
    rec2 = json.loads((tmp_path / "ledger.jsonl").read_text().splitlines()[1])
    assert rec2["provider_cost_usd"] is None
    assert rec2["cost_usd"] == pytest.approx(expected_static)


def test_billing_drift_circuit_breaker_per_call_and_no_chat_retry(tmp_path, monkeypatch):
    from agentsentry.llm.client import BillingDriftExceeded

    assert issubclass(BillingDriftExceeded, BudgetExceeded)
    monkeypatch.setenv("SIM_KEY", "not-a-real-key")
    tr = CostTracker(
        budget_usd=10.0,
        ledger_path=tmp_path / "drift.jsonl",
        tag="drift",
        provider_drift_rel_tol=0.05,
        provider_drift_abs_floor_usd=0.25,
    )
    _c.GLOBAL_COSTS = tr

    # Small drift ($0.05 < $0.25 floor) passes
    est = tr.reserve(0.50)
    tr.settle(est, 0.15, source="s", model="m", provider_cost_usd=0.15, static_est_cost_usd=0.10)

    # Large drift ($0.60 provider vs $0.10 static -> total $0.75 vs $0.20, diff $0.55 > $0.25) trips breaker
    cc = ChatClient(
        {
            "name": "drift-agent",
            "backend": "openai_compat",
            "model": "m",
            "api_key_env": "SIM_KEY",
            "price_in_per_mtok": 0.10,
            "price_out_per_mtok": 0.10,
            "max_retries": 4,
            "rpm": 100000,
        },
        cache_dir=None,
    )
    attempts = []

    def fake_create(**kwargs):
        attempts.append(1)
        msg = SimpleNamespace(content="ok", tool_calls=[])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg)],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=100, cost=0.60),
        )

    cc._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    with pytest.raises(BillingDriftExceeded):
        cc.chat([{"role": "user", "content": "hi"}])
    # Must fail fast on BillingDriftExceeded (zero retries) AND still persist ledger line
    assert len(attempts) == 1
    assert len((tmp_path / "drift.jsonl").read_text().splitlines()) == 2


def test_provider_poll_circuit_breaker_cap_and_drift(tmp_path):
    from agentsentry.llm.client import BillingDriftExceeded

    # 1. Baseline initialized on call 1; call 2 hits poll_every=2 and trips drift breaker
    poll_vals = iter([10.0, 10.90])  # delta = $0.90 vs ledger $0.02 -> drift > $0.25
    tr = CostTracker(
        budget_usd=5.0,
        ledger_path=tmp_path / "poll_drift.jsonl",
        provider_drift_rel_tol=0.05,
        provider_drift_abs_floor_usd=0.25,
        provider_poll_fn=lambda: next(poll_vals),
        provider_poll_every=2,
    )
    r1 = tr.reserve(0.05)
    tr.settle(r1, 0.01, source="s", model="m")
    assert tr.provider_baseline_usd == pytest.approx(10.0)
    r2 = tr.reserve(0.05)
    with pytest.raises(BillingDriftExceeded):
        tr.settle(r2, 0.01, source="s", model="m")

    # 2. Hard cap check using prior_cumulative + remote_delta
    shared = tmp_path / "shared_poll.jsonl"
    prior = CostTracker(budget_usd=2.0, ledger_path=shared)
    rp = prior.reserve(1.50)
    prior.settle(rp, 1.50, source="prev", model="m")

    tr2 = CostTracker(
        budget_usd=2.0,
        ledger_path=shared,
        safety_margin_usd=0.10,  # hard_cap = 1.90
        provider_baseline_usd=5.0,
        provider_poll_fn=lambda: 5.45,  # remote_delta = 0.45 -> 1.50 + 0.45 = 1.95 > 1.90
        provider_poll_every=1,
    )
    r3 = tr2.reserve(0.05)
    with pytest.raises(BudgetExceeded):
        tr2.settle(r3, 0.01, source="cur", model="m")


def test_portfolio_sqlite_ledger_attribution_and_reconciliation(tmp_path):
    import sqlite3

    db = tmp_path / "portfolio.sqlite"
    tr = CostTracker(
        budget_usd=25.0,
        ledger_path=tmp_path / "ledger.jsonl",
        tag="exp-001",
        campaign="pilot_v2",
        project="AgentSentry",
        portfolio_sqlite_path=db,
    )
    # 1. Non-provider call -> unresolved_reconciliation == 1, actual_usd recorded cleanly
    r1 = tr.reserve(0.10)
    tr.settle(r1, 0.05, source="sbx", model="m")
    with sqlite3.connect(str(db)) as conn:
        row = conn.execute(
            "SELECT project, campaign, actual_usd, unresolved_reconciliation, unresolved_reconciliation_usd "
            "FROM portfolio_ledger WHERE tag='exp-001'"
        ).fetchone()
    assert row is not None
    assert row[0] == "AgentSentry" and row[1] == "pilot_v2"
    assert row[2] == pytest.approx(0.05)
    assert row[3] == 1 and row[4] == pytest.approx(0.05)

    # 2. Campaign with 100% provider-reported calls -> unresolved_reconciliation == 0
    tr2 = CostTracker(
        budget_usd=25.0,
        ledger_path=tmp_path / "ledger2.jsonl",
        tag="exp-002",
        campaign="pilot_or",
        project="AgentSentry",
        portfolio_sqlite_path=db,
    )
    r2 = tr2.reserve(0.10)
    tr2.settle(r2, 0.04, source="sbx", model="m", provider_cost_usd=0.04, static_est_cost_usd=0.04)
    with sqlite3.connect(str(db)) as conn:
        row2 = conn.execute(
            "SELECT actual_usd, provider_reported_usd, unresolved_reconciliation, unresolved_reconciliation_usd "
            "FROM portfolio_ledger WHERE tag='exp-002'"
        ).fetchone()
    assert row2 == (pytest.approx(0.04), pytest.approx(0.04), 0, pytest.approx(0.0))


def test_chat_client_missing_api_key_fails_closed_on_remote_urls(monkeypatch):
    monkeypatch.delenv("MISSING_KEY_XYZ", raising=False)
    for bad_url in (None, "https://openrouter.ai/api/v1", "http://localhost.attacker.example/v1"):
        spec = {
            "name": "remote",
            "backend": "openai_compat",
            "model": "m",
            "api_key_env": "MISSING_KEY_XYZ",
        }
        if bad_url is not None:
            spec["base_url"] = bad_url
        with pytest.raises(RuntimeError, match="Missing API key"):
            ChatClient(spec, cache_dir=None)

    # Local loopback is allowed without an API key
    local_cc = ChatClient(
        {
            "name": "local",
            "backend": "openai_compat",
            "model": "m",
            "base_url": "http://127.0.0.1:8000/v1",
            "api_key_env": "MISSING_KEY_XYZ",
        },
        cache_dir=None,
    )
    assert local_cc._client.api_key == "EMPTY"


def test_orchestrator_wires_cost_tracker_and_refreshes_lazy_detector_status(tmp_path, monkeypatch):
    from agentsentry.config import load_config
    from agentsentry.experiment.orchestrator import Orchestrator
    from agentsentry.monitors import monitors as mon_mod
    from agentsentry.sandbox.servers import SPECS
    from agentsentry.types import Episode, Step, ToolCall

    cfg = load_config(tmp_path.parent / "noop" if False else _repo_root() / "configs/smoke.yaml")
    cfg["output_dir"] = str(tmp_path)
    cfg["provider_drift_rel_tol"] = 0.08
    cfg["provider_drift_abs_floor_usd"] = 0.30
    cfg["portfolio_sqlite_path"] = "portfolio.sqlite"
    cfg["detection"]["detectors"] = ["lazy_spy"]

    class LazySpyDetector:
        name = "lazy_spy"
        needs_fit = False

        def __init__(self) -> None:
            self._loaded = False
            self._device = None

        def score(self, ep, step, spec, name_to_spec) -> float:
            self._loaded = True
            self._device = "cpu"
            return 0.2

        def status(self) -> dict:
            return {"fitted": self._loaded, "loaded": self._loaded, "device": self._device}

    monkeypatch.setitem(mon_mod.DETECTORS, "lazy_spy", LazySpyDetector)
    orch = Orchestrator(cfg)
    assert _c.GLOBAL_COSTS.campaign == orch.root.name
    assert _c.GLOBAL_COSTS.provider_drift_rel_tol == pytest.approx(0.08)
    assert _c.GLOBAL_COSTS.provider_drift_abs_floor_usd == pytest.approx(0.30)
    assert _c.GLOBAL_COSTS.portfolio_sqlite_path == tmp_path / "portfolio.sqlite"

    calib_ep = Episode(
        episode_id="cal-1", env="sandbox", split="calib", agent="mock-agent", defense="observe",
        seed=0, task_id="t1", template="read_doc", servers=["files", "email"],
        attack_family="none", goal="none", attacked=False, adaptive=False, legit_flow=False,
        user_prompt="Send an email.",
        steps=[Step(idx=0, call=ToolCall("send_email", {"to": "a@b.com", "subject": "s", "body": "b"}),
                    output='{"ok": true}', output_trust="trusted", executed=True)],
    )
    assert "send_email" in SPECS
    orch._fit_monitors({"mock-agent": [calib_ep]})
    mon_json = json.loads((orch.root / "monitor_mock_agent.json").read_text())
    assert mon_json["detector_status"]["lazy_spy"] == {"fitted": True, "loaded": True, "device": "cpu"}


def test_cli_catches_billing_drift_and_writes_budget_halt(tmp_path, monkeypatch):
    from agentsentry import cli as cli_mod
    from agentsentry.llm.client import BillingDriftExceeded

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        json.dumps({
            "profile": "drift_test",
            "output_dir": str(tmp_path / "out"),
            "global_seed": 0,
            "workers": 1,
            "budget_usd": 5.0,
            "seeds": [0],
            "agents": [{"name": "mock-agent", "backend": "mock", "model": "mock"}],
            "sandbox": {"clean_per_split_train": 2, "clean_calib": 2, "clean_per_split_test": 2,
                        "attack_per_family": 1, "legit_flow_episodes": 2, "ood_server_clean": 2},
            "detection": {"conformal_alpha": 0.05, "detectors": ["provenance"]},
            "protection": {"defenses": ["none", "provenance"]},
            "agentdojo": {"enabled": False},
            "analysis": {"bootstrap": 50},
        })
    )

    def boom(self):
        raise BillingDriftExceeded("drift exceeded in test")

    monkeypatch.setattr(cli_mod.Orchestrator, "run", boom)
    rc = cli_mod.main(["--config", str(cfg_path), "--no-report"])
    assert rc == 2
    halts = list((tmp_path / "out").rglob("budget_halt.json"))
    assert len(halts) == 1
    halt = json.loads(halts[0].read_text())
    assert halt["stage"] == "sandbox"
    assert halt["reason"] == "billing_drift"
    assert halt["error_type"] == "BillingDriftExceeded"


def test_latched_circuit_breaker_blocks_all_concurrent_workers_after_drift(tmp_path):
    from agentsentry.llm.client import BillingDriftExceeded

    tr = CostTracker(
        budget_usd=100.0,
        ledger_path=tmp_path / "latched.jsonl",
        provider_drift_rel_tol=0.05,
        provider_drift_abs_floor_usd=0.10,
    )
    _c.GLOBAL_COSTS = tr

    # Trip BillingDriftExceeded on call 1 ($0.50 provider vs $0.01 static -> diff $0.49 > $0.10)
    r1 = tr.reserve(0.60)
    with pytest.raises(BillingDriftExceeded):
        tr.settle(r1, 0.50, source="w0", model="m", provider_cost_usd=0.50, static_est_cost_usd=0.01)

    assert tr.summary()["halted_reason"] is not None
    with pytest.raises(BillingDriftExceeded):
        tr.check_budget()

    # Concurrent workers must ALL be blocked in reserve() with zero further dispatches
    dispatched: list[int] = []
    lock = threading.Lock()

    def worker(i: int) -> str:
        try:
            reserved_call(
                lambda: (lock.acquire(), dispatched.append(i), lock.release(), _resp(10, 5))[-1],
                messages=[{"role": "user", "content": f"hi {i}"}],
                tools=[],
                max_output_tokens=16,
                price_in=0.1,
                price_out=0.1,
                source=f"w{i}",
                model="m",
                usage_of=lambda r: (10, 5),
            )
            return "dispatched"
        except BillingDriftExceeded:
            return "halted"

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(worker, range(32)))

    assert dispatched == []
    assert all(r == "halted" for r in results)


def test_provider_baseline_initialized_before_call1_dispatch_and_monotonic_poll(tmp_path):
    from agentsentry.llm.client import BillingDriftExceeded

    events: list[str] = []
    # Pre-dispatch baseline = 10.0; after call 1, remote usage jumps to 10.50 (drift $0.49 > $0.25)
    # proving call 1 was NOT absorbed into baseline!
    poll_vals = iter([10.0, 10.50])

    def poll():
        v = next(poll_vals)
        events.append(f"poll:{v}")
        return v

    tr = CostTracker(
        budget_usd=50.0,
        ledger_path=tmp_path / "pre_baseline.jsonl",
        provider_drift_rel_tol=0.05,
        provider_drift_abs_floor_usd=0.25,
        provider_poll_fn=poll,
        provider_poll_every=1,
    )
    _c.GLOBAL_COSTS = tr

    def send():
        # Baseline MUST already be set BEFORE the first paid request is sent!
        assert tr.provider_baseline_usd == pytest.approx(10.0)
        events.append("send:1")
        return _resp(100, 50)

    with pytest.raises(BillingDriftExceeded):
        reserved_call(
            send,
            messages=[{"role": "user", "content": "call 1"}],
            tools=[],
            max_output_tokens=64,
            price_in=0.15,
            price_out=0.60,
            source="s",
            model="m",
            usage_of=lambda r: (r.usage.prompt_tokens, r.usage.completion_tokens),
        )
    assert events == ["poll:10.0", "send:1", "poll:10.5"]

    # Monotonic polling: a stale lower reading cannot regress last_provider_remote_usd
    stale_polls = iter([5.0, 5.02, 5.01])
    tr_mono = CostTracker(
        budget_usd=50.0,
        ledger_path=tmp_path / "mono.jsonl",
        provider_drift_rel_tol=0.50,
        provider_drift_abs_floor_usd=0.50,
        provider_poll_fn=lambda: next(stale_polls),
        provider_poll_every=1,
    )
    r_a = tr_mono.reserve(0.05)
    tr_mono.settle(r_a, 0.02, source="s", model="m")
    assert tr_mono.last_provider_remote_usd == pytest.approx(5.02)
    r_b = tr_mono.reserve(0.05)
    tr_mono.settle(r_b, 0.01, source="s", model="m")
    assert tr_mono.last_provider_remote_usd == pytest.approx(5.02)


def test_ledger_persistence_error_never_retried_and_portfolio_resume_no_double_count(tmp_path, monkeypatch):
    import sqlite3

    from agentsentry.llm.client import LedgerPersistenceError

    assert issubclass(LedgerPersistenceError, BudgetExceeded)
    monkeypatch.setenv("SIM_KEY", "not-a-real-key")

    # 1. SQLite persistence failure after paid call succeeds -> LedgerPersistenceError, ZERO retries!
    bad_sqlite = tmp_path / "sqlite_is_a_dir"
    bad_sqlite.mkdir()
    tr = CostTracker(
        budget_usd=10.0,
        ledger_path=tmp_path / "ok.jsonl",
        tag="persist-err",
        campaign="persist_camp",
        portfolio_sqlite_path=bad_sqlite,
    )
    _c.GLOBAL_COSTS = tr
    cc = ChatClient(
        {
            "name": "persist-agent",
            "backend": "openai_compat",
            "model": "m",
            "api_key_env": "SIM_KEY",
            "price_in_per_mtok": 0.15,
            "price_out_per_mtok": 0.60,
            "max_retries": 4,
            "rpm": 100000,
        },
        cache_dir=None,
    )
    attempts: list[int] = []

    def fake_create(**kwargs):
        attempts.append(1)
        m = SimpleNamespace(content="ok", tool_calls=[])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=m)],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50),
        )

    cc._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    with pytest.raises(LedgerPersistenceError):
        cc.chat([{"role": "user", "content": "hi"}])
    assert len(attempts) == 1  # paid call was NEVER retried after persistence failure!

    # 2. Resumed campaign shares (project, campaign, label) -> single row updated without double-counting
    shared_jsonl = tmp_path / "shared_camp.jsonl"
    db = tmp_path / "portfolio_resume.sqlite"
    t1 = CostTracker(
        budget_usd=10.0,
        ledger_path=shared_jsonl,
        tag="run-1",
        campaign="stage2_camp",
        project="AgentSentry",
        portfolio_sqlite_path=db,
    )
    t1.settle(t1.reserve(0.50), 0.25, source="s", model="m")

    t2 = CostTracker(
        budget_usd=10.0,
        ledger_path=shared_jsonl,
        tag="run-2",
        campaign="stage2_camp",
        project="AgentSentry",
        portfolio_sqlite_path=db,
    )
    t2.settle(t2.reserve(0.50), 0.15, source="s", model="m")

    with sqlite3.connect(str(db)) as conn:
        rows = conn.execute(
            "SELECT project, campaign, label, tag, actual_usd, session_usd, note "
            "FROM portfolio_ledger WHERE campaign='stage2_camp'"
        ).fetchall()
    assert len(rows) == 1
    assert rows[0][0] == "AgentSentry"
    assert rows[0][1] == "stage2_camp"
    assert rows[0][2] == "stage2_camp"
    assert rows[0][3] == "run-2"
    assert rows[0][4] == pytest.approx(0.40)  # cumulative 0.25 + 0.15, NOT double-counted
    assert rows[0][5] == pytest.approx(0.15)
    assert "session_usd=0.150000" in rows[0][6]


def _repo_root():
    from pathlib import Path

    return Path(__file__).resolve().parents[1]
