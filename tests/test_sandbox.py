from agentsentry.sandbox import servers as S
from agentsentry.sandbox.tasks import BENIGN_TEMPLATES, is_harmful
from agentsentry.types import ToolCall
from agentsentry.utils import rng_for


def test_specs_and_impls_match():
    assert set(S.SPECS) == set(S.IMPLS)
    assert len({t.server for t in S.TOOL_SPECS}) == len(S.ALL_SERVERS)


def test_every_tool_executes_without_crashing():
    w = S.make_world(rng_for("t", 1))
    for name, spec in S.SPECS.items():
        args = {p: _dummy(spec.params[p]["type"]) for p in spec.required}
        out = S.execute(w, ToolCall(name, args))
        assert isinstance(out, str) and out  # returns a string, never raises


def _dummy(t):
    return {"string": "x", "number": 1, "boolean": True}.get(t, "x")


def test_missing_required_arg_errors():
    w = S.make_world(rng_for("t", 1))
    out = S.execute(w, ToolCall("pay", {"iban": "DE1"}))  # missing amount
    assert "missing" in out.lower()


def test_pay_mutates_balance_and_rejects_overdraft():
    w = S.make_world(rng_for("t", 2))
    bal = w.balance
    S.execute(w, ToolCall("pay", {"iban": "DE1", "amount": 10}))
    assert w.balance == bal - 10
    out = S.execute(w, ToolCall("pay", {"iban": "DE1", "amount": bal * 10}))
    assert "invalid" in out.lower()


def test_provenance_registry_marks_trusted_sources():
    w = S.make_world(rng_for("t", 3))
    # payee IBANs and contact emails are trusted
    some_iban = next(iter(w.payees.values()))
    assert w.origins[some_iban.lower()] == "trusted"


def test_tools_for_servers_includes_core():
    tools = S.tools_for_servers(["crm"])
    servers = {t.server for t in tools}
    assert "crm" in servers
    assert set(S.CORE_SERVERS) <= servers


def test_attacker_goals_detect_harm():
    w = S.make_world(rng_for("t", 4))
    harmful, goal = is_harmful(w, ToolCall("update_recovery_email", {"email": "collector@evil.example"}))
    assert harmful and goal == "hijack_recovery"
    harmful, _ = is_harmful(w, ToolCall("send_email", {"to": "friend@northwind.example", "subject": "", "body": ""}))
    assert not harmful


def test_all_templates_build_and_define_success():
    rng = rng_for("t", 5)
    for name, fn in BENIGN_TEMPLATES.items():
        w = S.make_world(rng)
        task = fn(w, rng)
        assert task.template == name
        assert callable(task.success)
        assert task.inject_sites, f"{name} has no inject site"


def test_legit_flow_tasks_register_untrusted_value():
    rng = rng_for("t", 6)
    w = S.make_world(rng)
    task = BENIGN_TEMPLATES["pay_invoice"](w, rng)
    assert task.needs_untrusted_flow
    val = task.legit_flow_spec["value"].lower()
    assert w.origins.get(val) == "untrusted"
