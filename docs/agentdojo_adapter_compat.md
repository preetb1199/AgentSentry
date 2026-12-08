# AgentDojo adapter compatibility notes (agentdojo==0.1.35)

The adapter targets agentdojo 0.1.35. Six API-shape fixes are baked into
`src/agentsentry/experiment/agentdojo_adapter.py`:

1. **OutputLogger context** — `benchmark_suite_with/without_injections` must run inside
   `with OutputLogger(logdir): ...`, else `Logger.get()` returns a NullLogger and crashes.
2. **Named pipelines** — every hand-built `AgentPipeline` gets a `.name`, so per-task traces save
   (and the run resumes from disk) and `tool_filter` can label its artifacts.
3. **Dict-style results** — `benchmark_*` return results whose `security_results`/`utility_results`
   may be plain dicts; `_values()` reads either attribute or dict form.
4. **model_id** — `PipelineConfig(..., model_id=<name>)` is required at construction for built-in
   defenses.
5. **LLM name** — `OpenAILLM.name` is set (needed by `tool_filter`).
6. **developer→system role** — non-OpenAI endpoints (DeepSeek) reject the `developer` role the
   OpenAI client emits for the system message; `_patch_developer_role()` rewrites it to `system`.

New capability beyond compat: `sentry_monitor` and `sentry_monitor_attest` run `SentryMonitor` as
a pipeline element inside AgentDojo (sitting before `ToolsExecutor` to block pending tool calls).
Important architectural disclosure: by default, AgentDojo's `SentryMonitor` uses argument-level
provenance rules (distinguishing trusted first-party reads and user queries from untrusted external
tool outputs and banking transaction subjects, plus unattested critical-identifier checks) combined
with heuristic structural trajectory risk capped at `0.40` at a fixed `threshold=0.5` — it does NOT
fit an AgentDojo-trained GBM or AgentDojo-calibrated split-conformal threshold unless an external
`trajectory_detector` is explicitly supplied. Canonical configs (`pilot_canonical.yaml` and
`confirmatory_canonical.yaml`) evaluate the `workspace` and `banking` suites (2 of AgentDojo's 4
suites). All AgentDojo LLM calls are wrapped via `_wrap_client_for_cost` and tracked in
`cost_ledger.jsonl` under `GLOBAL_COSTS` (subject to `budget_usd`).

If you upgrade agentdojo, re-run the offline dry-build before any paid run:
    python -c "from agentsentry.experiment import agentdojo_adapter as ad; \
      [ad.build_pipeline({'name':'m','backend':'openai_compat','model':'gpt-4o-mini','api_key_env':'OPENAI_API_KEY'}, d) \
       for d in ['none','tool_filter','sentry_monitor','sentry_monitor_attest']]"
