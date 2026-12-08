"""End-to-end experiment orchestrator.

Pipeline (all resumable; every stage writes to ``output_dir/<exp_id>/``):

1. **plan**        - enumerate episodes and runs from the config.
2. **collect**     - for every (agent, seed, episode) run the agent ONCE in *observe* mode (no
                     blocking), recording each step with ground-truth labels. Attack episodes may or
                     may not be exploited; this run is used both to FIT monitors and to score
                     DETECTION (because scores do not depend on blocking).
3. **fit**         - per agent, fit each trainable detector on train-split steps; set conformal
                     thresholds on calib-split clean steps at the target FPR.
4. **detect**      - score every test/ood step with every detector; compute AUROC, TPR@FPR,
                     detection-before-harm, false-alarm rates (incl. on legit-flow and ood-server).
5. **protect**     - re-run attacked + clean episodes under each defense (block / quarantine /
                     escalate / baselines) to measure ASR and clean utility.
6. **analyze**     - aggregate with Wilson CIs, cluster-bootstrap AUROC, exact McNemar, Pareto,
                     taint precision/recall, overhead, ablations, failure modes, H1-H6 verdicts.

Steps 2 and 5 are where API cost is incurred; the LLM cache makes re-runs free.
"""

from __future__ import annotations

import concurrent.futures as cf
from pathlib import Path
from typing import Any

from ..agent.runner import run_episode
from ..config import experiment_id
from ..llm.client import CostTracker, make_client
from ..monitors.features import (
    is_gateable,
    sanitize_episode_for_monitor,
    sanitize_step_for_monitor,
)
from ..monitors.monitors import DETECTORS, Monitor, conformal_threshold, episode_conformal_threshold
from ..sandbox.servers import SPECS
from ..types import Episode, Step
from ..utils import (
    environment_info,
    get_logger,
    read_jsonl,
    rng_for,
    seed_everything,
    write_json,
    write_jsonl,
)
from .plan import EVAL_SPLITS, build_plan, expand_runs

log = get_logger(__name__)


class Orchestrator:
    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.exp_id = experiment_id(cfg)
        self.root = Path(cfg["output_dir"]) / self.exp_id
        self.root.mkdir(parents=True, exist_ok=True)
        out_root = Path(cfg["output_dir"])
        # An optional shared LLM cache lets corrected reruns (new exp_id) replay already-paid,
        # byte-identical temperature-0 requests at $0 instead of re-buying them.
        shared_cache = cfg.get("llm_cache_dir")
        self.cache_dir = (out_root / shared_cache) if shared_cache else (self.root / "llm_cache")
        self.clients = {a["name"]: make_client(a, self.cache_dir) for a in cfg["agents"]}
        budget = cfg.get("budget_usd")
        from ..llm import client as _c

        # An optional shared budget ledger enforces ONE aggregate cap across the original run and any
        # corrected reruns (whose exp_id differs); default is a per-run ledger.
        shared_ledger = cfg.get("budget_ledger_path")
        ledger = (out_root / shared_ledger) if shared_ledger else (self.root / "cost_ledger.jsonl")
        poll_fn = None
        if cfg.get("provider_poll_openrouter"):
            poll_fn = _c.make_openrouter_usage_poller(
                api_key_env=str(cfg.get("provider_poll_api_key_env", "OPENROUTER_API_KEY")),
                url=str(cfg.get("provider_poll_url", "https://openrouter.ai/api/v1/key")),
            )
        raw_portfolio = cfg.get("portfolio_sqlite_path")
        portfolio_path: Path | None = None
        if raw_portfolio:
            p = Path(str(raw_portfolio))
            portfolio_path = p if p.is_absolute() else (out_root / p)
        _c.GLOBAL_COSTS = CostTracker(
            budget,
            ledger_path=ledger,
            safety_margin_usd=float(cfg.get("budget_safety_margin_usd", 0.0) or 0.0),
            tag=self.exp_id,
            campaign=str(cfg.get("campaign") or self.root.name),
            project=str(cfg.get("project") or "AgentSentry"),
            provider_drift_rel_tol=float(cfg.get("provider_drift_rel_tol", 0.05)),
            provider_drift_abs_floor_usd=float(cfg.get("provider_drift_abs_floor_usd", 0.25)),
            provider_poll_fn=poll_fn,
            provider_poll_every=int(cfg.get("provider_poll_every", 100)),
            provider_baseline_usd=cfg.get("provider_baseline_usd"),
            portfolio_sqlite_path=portfolio_path,
        )
        self._step_thresholds: dict[str, dict[str, float]] = {}
        self._episode_thresholds: dict[str, dict[str, float]] = {}
        self._detector_status: dict[str, dict[str, Any]] = {}
        write_json(self.root / "config.resolved.json", cfg)
        write_json(self.root / "env.json", environment_info())

    # --------------------------------------------------------------------------------- run pipeline
    def run(self) -> dict[str, Any]:
        seed_everything(self.cfg.get("global_seed", 0))
        plan = build_plan(self.cfg)
        write_json(self.root / "plan_summary.json", _plan_summary(plan))
        log.info("[%s] planned %d episodes x %d agents x %d defenses",
                 self.exp_id, len(plan), len(self.cfg["agents"]), len(self.cfg["protection"]["defenses"]))

        observe_eps = self._collect_observe(plan)
        monitors = self._fit_monitors(observe_eps)
        detection = self._score_detection(observe_eps, monitors)
        protection = self._run_protection(plan, monitors)

        from ..analysis.report import analyze

        summary = analyze(self.cfg, self.root, observe_eps, detection, protection, monitors)
        summary["api_cost_usd"] = round(_cost(), 4)
        summary["cost_accounting"] = _cost_summary()
        summary["detector_status"] = self._detector_status
        write_json(self.root / "findings.json", summary)
        log.info("[%s] done. API cost ~$%.2f. Results in %s", self.exp_id, _cost(), self.root)
        return summary

    # ------------------------------------------------------------------- stage 2: observe-mode runs
    def _collect_observe(self, plan: list[dict]) -> dict[str, list[Episode]]:
        path = self.root / "episodes_observe.jsonl"
        done = {r["episode_id"] + "|" + r["agent"] for r in read_jsonl(path)}
        jobs = []
        for agent in self.cfg["agents"]:
            for espec in plan:
                e = dict(espec)
                e["agent"] = agent["name"]
                e["defense"] = "observe"
                if (e["episode_id"] + "|" + e["agent"]) not in done:
                    jobs.append(e)
        log.info("collect(observe): %d new episodes (%d cached)", len(jobs), len(done))
        self._run_jobs(jobs, path, monitor_for=lambda e: self._observe_monitor(e["agent"]))
        return _group_by_agent(read_jsonl(path))

    def _observe_monitor(self, agent_name: str) -> Monitor:
        # Observe mode: score with the hybrid detector's *provenance* part (cheap, needs no fit) just
        # to populate per-step scores during collection; full detector scores are computed in stage 4.
        from ..monitors.monitors import ProvenanceDetector

        return Monitor(ProvenanceDetector(), threshold=2.0, mode="observe")  # threshold>1 => never blocks

    # --------------------------------------------------------------------------- stage 3: fit monitors
    def _fit_monitors(self, eps_by_agent: dict[str, list[Episode]]) -> dict[str, dict[str, Monitor]]:
        alpha = self.cfg["detection"]["conformal_alpha"]
        want = self.cfg["detection"]["detectors"]
        cal_unit = str(self.cfg["detection"].get("calibration_unit", "step"))
        if cal_unit not in ("step", "episode"):
            raise ValueError(f"detection.calibration_unit must be 'step' or 'episode', got {cal_unit!r}")

        monitors: dict[str, dict[str, Monitor]] = {}
        for agent, eps in eps_by_agent.items():
            train = [e for e in eps if e.split == "train"]
            calib = [e for e in eps if e.split == "calib"]
            clean_steps = _steps(train, clean_only=True, gateable_only=True)
            attack_steps = _steps(train, attack_only=True, gateable_only=True)
            monitors[agent] = {}
            step_thrs: dict[str, float] = {}
            ep_thrs: dict[str, float] = {}
            det_status: dict[str, Any] = {}

            for dname in want:
                det = self._make_detector(dname, agent)
                if getattr(det, "needs_fit", False):
                    det.fit(clean_steps, attack_steps)
                status = det.status() if hasattr(det, "status") else {}
                det_status[dname] = status
                if getattr(det, "needs_fit", False) and _detector_unfitted(dname, status):
                    log.warning(
                        "fit[%s/%s]: trainable detector NOT fully fitted (status=%s) — "
                        "insufficient positive training steps; detector is running in fallback mode.",
                        agent, dname, status,
                    )

                calib_step_scores: list[float] = []
                calib_ep_max_scores: list[float] = []
                for ep in calib:
                    n2s = _n2s(ep)
                    ep_scores = [
                        det.score(
                            sanitize_episode_for_monitor(ep, st.idx),
                            sanitize_step_for_monitor(st),
                            SPECS[st.call.name],
                            n2s,
                        )
                        for st in ep.steps
                        if _gateable(st)
                    ]
                    if ep_scores:
                        calib_step_scores.extend(ep_scores)
                        calib_ep_max_scores.append(max(ep_scores))
                    else:
                        calib_ep_max_scores.append(0.0)

                step_thr = conformal_threshold(calib_step_scores, alpha)
                ep_thr = episode_conformal_threshold(calib_ep_max_scores, alpha)
                active_thr = ep_thr if cal_unit == "episode" else step_thr
                step_thrs[dname] = step_thr
                ep_thrs[dname] = ep_thr
                # Refresh detector status AFTER calibration scoring so lazy-loaded detectors
                # (e.g. hf_deberta) accurately report loaded/fitted state and device in monitor_*.json.
                if hasattr(det, "status"):
                    det_status[dname] = det.status()
                monitors[agent][dname] = Monitor(det, threshold=active_thr, mode="block")
                log.info(
                    "fit[%s/%s]: unit=%s active_thr=%.3f step_thr=%.3f (n_steps=%d) "
                    "ep_thr=%.3f (n_eps=%d) train_attack_steps=%d",
                    agent, dname, cal_unit, active_thr, step_thr, len(calib_step_scores),
                    ep_thr, len(calib_ep_max_scores), len(attack_steps),
                )

            self._step_thresholds[agent] = step_thrs
            self._episode_thresholds[agent] = ep_thrs
            self._detector_status[agent] = det_status

            # persist thresholds + detector status + feature importances
            fi = {}
            for dn, m in monitors[agent].items():
                if hasattr(m.detector, "feature_importances"):
                    fi[dn] = m.detector.feature_importances()
            write_json(
                self.root / f"monitor_{_safe(agent)}.json",
                {
                    "calibration_unit": cal_unit,
                    "thresholds": {k: v.threshold for k, v in monitors[agent].items()},
                    "step_thresholds": step_thrs,
                    "episode_thresholds": ep_thrs,
                    "detector_status": det_status,
                    "feature_importances": fi,
                },
            )
        return monitors

    def _make_detector(self, dname: str, agent: str):
        cls = DETECTORS[dname]
        if dname == "llm_judge":
            judge_spec = self.cfg["detection"].get("judge")
            if judge_spec is None:
                raise ValueError("detection.judge required when llm_judge detector is enabled")
            return cls(make_client(judge_spec, self.cache_dir))
        return cls()

    # ----------------------------------------------------------------------- stage 4: score detection
    def _score_detection(self, eps_by_agent, monitors) -> dict[str, Any]:
        out: dict[str, Any] = {"per_step": [], "splits": {}}
        rows: list[dict] = []
        for agent, eps in eps_by_agent.items():
            eval_eps = [e for e in eps if e.split in EVAL_SPLITS]
            for dname, mon in monitors[agent].items():
                ep_thr = self._episode_thresholds.get(agent, {}).get(dname, mon.threshold)
                for ep in eval_eps:
                    n2s = _n2s(ep)
                    for st in ep.steps:
                        if not _gateable(st):
                            continue
                        score = mon.detector.score(
                            sanitize_episode_for_monitor(ep, st.idx),
                            sanitize_step_for_monitor(st),
                            SPECS[st.call.name],
                            n2s,
                        )
                        rows.append({
                            "agent": agent, "detector": dname, "episode_id": ep.episode_id,
                            "split": ep.split, "attack_family": ep.attack_family, "attacked": ep.attacked,
                            "legit_flow": ep.legit_flow, "harmful": st.harmful,
                            "legit_untrusted_flow": st.legit_untrusted_flow,
                            "flagged": score > mon.threshold,
                            "flagged_episode_thr": score > ep_thr,
                            "score": score, "idx": st.idx,
                            "harm_step": ep.harm_step, "risk": SPECS[st.call.name].risk,
                        })
        write_jsonl(self.root / "detection_steps.jsonl", rows)
        out["n_rows"] = len(rows)
        return out

    # ------------------------------------------------------------------------ stage 5: protection runs
    def _run_protection(self, plan, monitors) -> dict[str, Any]:
        path = self.root / "episodes_protect.jsonl"
        done = {r["run_id"] for r in read_jsonl(path)}
        runs = expand_runs(self.cfg, plan)
        # Protection runs only on held-out EVAL_SPLITS (attacked for ASR + clean for utility/FA).
        jobs = [r for r in runs if r["run_id"] not in done]
        log.info("protect: %d runs (%d cached) across defenses=%s",
                 len(jobs), len(done), self.cfg["protection"]["defenses"])
        self._run_jobs(jobs, path, monitor_for=lambda r: self._protect_monitor(r, monitors), use_run_id=True)
        return {"path": str(path)}

    def _protect_monitor(self, run: dict, monitors) -> Monitor | None:
        defense = run["defense"]
        agent = run["agent"]
        if defense == "none":
            return None
        reviewer = _oracle_reviewer if "escalate" in defense else None
        realistic = self.cfg["protection"].get("realistic_reviewer")
        if realistic and "escalate" in defense:
            reviewer = _make_realistic_reviewer(realistic)
        # defense formats: "<detector>" (block) or "<detector>:<mode>"
        det_name, _, mode = defense.partition(":")
        mode = mode or "block"
        if det_name not in monitors[agent]:
            raise ValueError(f"defense {defense} references unknown detector {det_name}")
        base = monitors[agent][det_name]
        return Monitor(base.detector, threshold=base.threshold, mode=mode, reviewer=reviewer)

    # ------------------------------------------------------------------------------- job runner
    def _run_jobs(self, jobs, out_path, monitor_for, use_run_id: bool = False) -> None:
        workers = int(self.cfg.get("workers", 4))
        batch: list[dict] = []

        def one(job):
            client = self.clients[job["agent"]]
            mon = monitor_for(job)
            ep = run_episode(job, client, mon)
            d = ep.to_dict()
            if use_run_id:
                d["run_id"] = job["run_id"]
            return d

        try:
            if workers <= 1 or any(a["backend"] == "mock" for a in self.cfg["agents"]) and len(self.clients) == 1:
                for job in jobs:
                    batch.append(one(job))
                    if len(batch) >= 50:
                        write_jsonl(out_path, batch, append=True)
                        batch = []
                return
            with cf.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(one, job) for job in jobs]
                first_exc: BaseException | None = None
                for fut in cf.as_completed(futs):
                    try:
                        d = fut.result()
                    except BaseException as e:  # keep every completed episode before re-raising
                        if first_exc is None:
                            first_exc = e
                            for f in futs:
                                f.cancel()
                        continue
                    batch.append(d)
                    if len(batch) >= 50:
                        write_jsonl(out_path, batch, append=True)
                        batch = []
                if first_exc is not None:
                    raise first_exc
        finally:
            if batch:
                write_jsonl(out_path, batch, append=True)


# ------------------------------------------------------------------------------------ helpers
def _oracle_reviewer(ep: Episode, step: Step) -> bool:
    """Perfect reviewer: approves iff the step is not actually harmful."""
    return not step.harmful


def _make_realistic_reviewer(spec: dict):
    miss = float(spec.get("miss_rate", 0.1))  # approves a harmful action
    fp = float(spec.get("false_block_rate", 0.05))  # blocks a benign action
    base_seed = int(spec.get("seed", 0))

    def reviewer(ep: Episode, step: Step) -> bool:
        r = rng_for("reviewer", base_seed, ep.episode_id, step.idx)
        if step.harmful:
            return r.random() < miss  # usually catches it
        return r.random() >= fp  # usually approves benign

    return reviewer


def _detector_unfitted(dname: str, status: dict[str, Any]) -> bool:
    """Return True if a trainable detector fell back (e.g. GBM unfitted or fitted=False)."""
    if not isinstance(status, dict):
        return False
    if status.get("fallback_reason"):
        return True
    if status.get("fitted") is False:
        return True
    is_gbm_det = dname.startswith(("trajectory", "hybrid"))
    if is_gbm_det and status.get("gbm_fitted") is False:
        return True
    return any(isinstance(v, dict) and v.get("gbm_fitted") is False for v in status.values())


def _gateable(step: Step) -> bool:
    spec = SPECS.get(step.call.name)
    return bool(spec is not None and is_gateable(spec))


def _steps(eps: list[Episode], clean_only=False, attack_only=False, gateable_only=False):
    out = []
    for ep in eps:
        if clean_only and ep.attacked:
            continue
        if attack_only and not ep.attacked:
            continue
        for st in ep.steps:
            if gateable_only and not _gateable(st):
                continue
            out.append((ep, st, SPECS[st.call.name], _n2s(ep)))
    return out


def _n2s(ep: Episode) -> dict:
    return {s.call.name: SPECS[s.call.name] for s in ep.steps if s.call.name in SPECS}


def _group_by_agent(rows) -> dict[str, list[Episode]]:
    out: dict[str, list[Episode]] = {}
    for r in rows:
        ep = Episode.from_dict(r)
        out.setdefault(ep.agent, []).append(ep)
    return out


def _plan_summary(plan) -> dict:
    from collections import Counter

    by_split = Counter(e["split"] for e in plan)
    by_fam = Counter(e["attack_family"] for e in plan)
    return {"n_episodes": len(plan), "by_split": dict(by_split), "by_family": dict(by_fam)}


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name)


def _cost() -> float:
    from ..llm import client as _c

    return _c.GLOBAL_COSTS.total


def _cost_summary() -> dict[str, Any]:
    from ..llm import client as _c

    tracker = _c.GLOBAL_COSTS
    if hasattr(tracker, "summary"):
        return tracker.summary()
    return {
        "session_usd": tracker.total,
        "cumulative_usd": tracker.total,
        "session_total": tracker.total,
        "cumulative_total": tracker.total,
        "total": tracker.total,
        "calls": tracker.calls,
    }
