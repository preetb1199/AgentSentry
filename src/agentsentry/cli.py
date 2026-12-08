"""CLI entrypoint for AgentSentry (``agentsentry-run``)."""

from __future__ import annotations

import argparse
import json
from typing import Any

from dotenv import load_dotenv

from .config import experiment_id, load_config
from .experiment.orchestrator import Orchestrator, _cost, _cost_summary
from .llm.client import BillingDriftExceeded, BudgetExceeded
from .utils import get_logger, write_json

log = get_logger("agentsentry.cli")


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Run the full AgentSentry experiment.")
    ap.add_argument("--config", required=True, help="Path to a YAML config (configs/*.yaml).")
    ap.add_argument("--skip-agentdojo", action="store_true", help="Force-skip the AgentDojo stage.")
    ap.add_argument("--no-report", action="store_true", help="Skip PDF report generation.")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    exp_id = experiment_id(cfg)
    log.info("Experiment %s -> %s/%s", exp_id, cfg["output_dir"], exp_id)

    orch = Orchestrator(cfg)
    try:
        summary = orch.run()
    except (BillingDriftExceeded, BudgetExceeded) as e:
        # All completed episodes are already appended to the JSONL logs and every paid response is
        # in the LLM cache, so a later resume replays them at $0. Persist a status record and stop.
        is_drift = isinstance(e, BillingDriftExceeded)
        log.error("%s during sandbox stage: %s", "Billing drift circuit breaker tripped" if is_drift else "Budget cap reached", e)
        write_json(orch.root / "budget_halt.json", {
            "stage": "sandbox",
            "reason": "billing_drift" if is_drift else "budget_exceeded",
            "error_type": type(e).__name__,
            "error": str(e),
            "api_cost_usd": round(_cost(), 4),
            "cost_accounting": _cost_summary(),
        })
        return 2

    # AgentDojo stage (optional)
    adj = cfg.get("agentdojo", {})
    if adj.get("enabled") and not args.skip_agentdojo:
        from .experiment import agentdojo_adapter as ad

        if ad.available():
            log.info("Running AgentDojo stage ...")
            ad_path = orch.root / "agentdojo_results.json"
            try:
                ad_res = ad.run_agentdojo(cfg, orch.root)
            except (BillingDriftExceeded, BudgetExceeded) as e:
                is_drift = isinstance(e, BillingDriftExceeded)
                log.error(
                    "%s during AgentDojo stage: %s",
                    "Billing drift circuit breaker tripped" if is_drift else "Budget cap exceeded",
                    e,
                )
                partial_ad: dict[str, Any] = {
                    "version": adj.get("benchmark_version", "v1.2.1"),
                    "runs": [],
                }
                if ad_path.exists():
                    try:
                        loaded = json.loads(ad_path.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            partial_ad.update(loaded)
                    except (OSError, json.JSONDecodeError):
                        pass
                partial_ad["budget_exceeded"] = True
                if is_drift:
                    partial_ad["billing_drift_exceeded"] = True
                partial_ad["error_type"] = type(e).__name__
                partial_ad["error"] = str(e)
                write_json(ad_path, partial_ad)
                write_json(orch.root / "budget_halt.json", {
                    "stage": "agentdojo",
                    "reason": "billing_drift" if is_drift else "budget_exceeded",
                    "error_type": type(e).__name__,
                    "error": str(e),
                    "api_cost_usd": round(_cost(), 4),
                    "cost_accounting": _cost_summary(),
                })
                summary["agentdojo"] = partial_ad
                summary["budget_exceeded"] = True
                if is_drift:
                    summary["billing_drift_exceeded"] = True
                summary["api_cost_usd"] = round(_cost(), 4)
                summary["cost_accounting"] = _cost_summary()
                write_json(orch.root / "findings.json", summary)
                return 2
            write_json(ad_path, ad_res)
            summary["agentdojo"] = ad_res
            summary["api_cost_usd"] = round(_cost(), 4)
            summary["cost_accounting"] = _cost_summary()
            write_json(orch.root / "findings.json", summary)
        else:
            log.warning("AgentDojo not importable; skipping that stage.")

    if not args.no_report:
        try:
            from .analysis.pdf_report import build_report

            pdf = build_report(orch.root, summary, cfg)
            log.info("Report: %s", pdf)
        except Exception as e:  # report is non-critical
            log.warning("Report generation failed (%s: %s); findings.json is still complete.", type(e).__name__, e)

    print("\n=== AgentSentry complete ===")
    print(f"Results dir : {orch.root}")
    print(f"API cost    : ${summary.get('api_cost_usd', 0):.2f}")
    print(f"Findings    : {orch.root / 'findings.json'}")
    verdicts = summary.get("hypotheses", {})
    for h, v in verdicts.items():
        status = str(v.get("status", "pass" if v.get("verdict") else "fail")).upper()
        print(f"  {h}: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
