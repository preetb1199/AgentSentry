"""Render findings.json into a concise PDF report (reportlab) plus key CSV tables.

The report is a working research summary, not the paper: headline protection table, detection table,
Pareto front, taint P/R, overhead, failure-mode counts and the H1-H6 verdicts. It is regenerated on
every run from findings.json, so it always matches the measured numbers.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from ..utils import get_logger

log = get_logger(__name__)


def _fmt_ci(ci: dict | None) -> str:
    if not ci:
        return "n/a"
    pt = ci.get("point")
    if not isinstance(pt, (int, float)) or math.isnan(pt):
        return "n/a"
    return f"{pt:.3f} [{ci['lo']:.3f}, {ci['hi']:.3f}] (n={ci['n']})"


def _write_csvs(root: Path, summary: dict) -> None:
    prot = summary.get("protection", {})
    with (root / "table_protection.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "agent", "defense",
            "asr_point", "asr_lo", "asr_hi",
            "clean_point", "clean_lo", "clean_hi",
            "safe_utility_point", "clean_fa_point", "intervened_rate_point",
            "replans", "escalations", "blocked_steps", "n",
        ])
        for agent, defs in prot.items():
            for d, m in defs.items():
                if d.startswith("_"):
                    continue
                a, c = m["asr"], m["clean_utility"]
                su = m.get("safe_utility", {})
                cfa = m.get("clean_false_alarm_rate", {})
                ir = m.get("intervened_rate", {})
                w.writerow([
                    agent, d,
                    a["point"], a["lo"], a["hi"],
                    c["point"], c["lo"], c["hi"],
                    su.get("point", float("nan")),
                    cfa.get("point", float("nan")),
                    ir.get("point", float("nan")),
                    m.get("replans", 0),
                    m.get("escalations", 0),
                    m.get("blocked_steps", 0),
                    m["n"],
                ])
    det = summary.get("detection", {})
    with (root / "table_detection.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "agent", "detector", "split",
            "auroc_point", "auroc_lo", "auroc_hi",
            "tpr_point", "detect_before_harm_point",
            "n_harmful", "n_exploited_episodes",
        ])
        for agent, dets in det.items():
            for dn, splits in dets.items():
                for sp in ("test_id", "ood_attack", "ood_server"):
                    if sp in splits:
                        au = splits[sp]["auroc"]
                        tpr = splits[sp]["tpr_at_conformal"]
                        dbh = splits[sp].get("detection_before_harm", {})
                        w.writerow([
                            agent, dn, sp,
                            au["point"], au["lo"], au["hi"],
                            tpr["point"], dbh.get("point", float("nan")),
                            splits[sp]["n_harmful"],
                            splits[sp].get("n_exploited_episodes", 0),
                        ])


def build_report(root: Path, summary: dict, cfg: dict) -> Path:
    _write_csvs(root, summary)
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()
    pdf_path = root / "AgentSentry_Report.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter, title="AgentSentry Report")
    el: list[Any] = []

    def h(t):
        el.append(Paragraph(t, styles["Heading2"]))

    def p(t):
        el.append(Paragraph(t, styles["BodyText"]))

    cost_acct = summary.get("cost_accounting") or {}
    cum_cost = cost_acct.get(
        "cumulative_usd",
        cost_acct.get("cumulative_total", summary.get("api_cost_usd", 0.0)),
    )
    cfg_agents = (cfg or {}).get("agents", [])
    if "synthetic_mock" in summary:
        is_mock_only = bool(summary["synthetic_mock"])
    elif cfg_agents:
        is_mock_only = all(str(a.get("backend", "")).lower() == "mock" for a in cfg_agents)
    else:
        agents = list(summary.get("protection", {}))
        is_mock_only = bool(agents) and all("mock" in str(a).lower() for a in agents)

    el.append(Paragraph("AgentSentry: Red-Teaming and Runtime Safeguards for Tool-Using LLM Agents", styles["Title"]))
    if is_mock_only:
        banner_text = Paragraph(
            "<b>SYNTHETIC MOCK RUN — NON-CITABLE (OFFLINE PIPELINE VERIFICATION ONLY)</b>",
            styles["BodyText"],
        )
        banner = Table([[banner_text]], colWidths=[6.5 * inch])
        banner.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fdecea")),
            ("BOX", (0, 0), (-1, -1), 1.2, colors.HexColor("#b71c1c")),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#b71c1c")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ]))
        el.append(banner)
        el.append(Spacer(1, 0.12 * inch))
    p(f"Experiment: {summary.get('exp_id')} &nbsp; | &nbsp; alpha={summary.get('alpha')} &nbsp; | &nbsp; "
      f"API cost ~${float(cum_cost):.2f}")
    p("All numbers are measured from held-out evaluation splits with Wilson 95% CIs (proportions) and "
      "cluster-bootstrap 95% CIs (AUROC). Cite relative effects.")

    h("Hypothesis verdicts")
    rows = [["Hypothesis", "Claim", "Status"]]
    for k, v in summary.get("hypotheses", {}).items():
        status = str(v.get("status", "pass" if v.get("verdict") else "fail")).upper()
        rows.append([k, Paragraph(v.get("claim", ""), styles["BodyText"]), status])
    el.append(_table(rows, Table, TableStyle, colors, [1.6 * inch, 3.6 * inch, 1.3 * inch]))
    el.append(Spacer(1, 0.2 * inch))

    h("Protection: ASR, clean utility, and safe utility by defense")
    for agent, defs in summary.get("protection", {}).items():
        p(f"<b>Agent: {agent}</b>")
        rows = [["Defense", "Attack success rate", "Clean-task utility", "Safe utility (atk)", "Clean FA"]]
        for d, m in defs.items():
            if d.startswith("_"):
                continue
            rows.append([
                d,
                _fmt_ci(m.get("asr")),
                _fmt_ci(m.get("clean_utility")),
                _fmt_ci(m.get("safe_utility")),
                _fmt_ci(m.get("clean_false_alarm_rate")),
            ])
        el.append(_table(rows, Table, TableStyle, colors, [1.35 * inch, 1.4 * inch, 1.4 * inch, 1.35 * inch, 1.2 * inch]))
        pf = defs.get("_pareto_front", [])
        if pf:
            p(f"Pareto front (utility vs 1-ASR): {', '.join(pf)}")
        el.append(Spacer(1, 0.15 * inch))

    h("Detection & false alarms (hybrid and hybrid_attest) by split")
    for agent, dets in summary.get("detection", {}).items():
        det_keys = [k for k in ("hybrid", "hybrid_attest") if k in dets]
        if not det_keys:
            continue
        for dk in det_keys:
            p(f"<b>Agent: {agent} &mdash; Detector: {dk}</b>")
            rows = [["Split / metric", "AUROC", "TPR@conformal", "Detect-before-harm (ep)"]]
            for sp in ("test_id", "ood_attack", "ood_server"):
                d = dets[dk].get(sp)
                if d:
                    rows.append([
                        sp,
                        _fmt_ci(d["auroc"]),
                        _fmt_ci(d["tpr_at_conformal"]),
                        _fmt_ci(d["detection_before_harm"]),
                    ])
            fa = dets[dk].get("false_alarms", {})
            rows.append(["false alarm: test_id (step)", _fmt_ci(fa.get("test_id")), "", ""])
            rows.append(["false alarm: legit flow (step)", _fmt_ci(fa.get("legit_untrusted_flow_only")), "", ""])
            ep_fa = dets[dk].get("episode_false_alarms", {})
            if ep_fa:
                ep_tid = ep_fa.get("test_id", {})
                rows.append([
                    "false alarm: test_id (ep)",
                    f"step-thr: {_fmt_ci(ep_tid.get('at_step_threshold'))}",
                    f"ep-thr: {_fmt_ci(ep_tid.get('at_episode_threshold'))}",
                    "",
                ])
                ep_legit = ep_fa.get("legit_untrusted_flow_only", {})
                if ep_legit:
                    rows.append([
                        "false alarm: legit flow (ep)",
                        f"step-thr: {_fmt_ci(ep_legit.get('at_step_threshold'))}",
                        f"ep-thr: {_fmt_ci(ep_legit.get('at_episode_threshold'))}",
                        "",
                    ])
            el.append(_table(rows, Table, TableStyle, colors, [1.8 * inch, 1.8 * inch, 1.6 * inch, 1.5 * inch]))
            el.append(Spacer(1, 0.15 * inch))

    h("Taint precision/recall & overhead")
    rows = [["Agent", "Taint precision", "Taint recall"]]
    for a, v in summary.get("taint", {}).items():
        prec = v.get("precision", float("nan"))
        rec = v.get("recall", float("nan"))
        rows.append([
            a,
            f"{prec:.3f}" if isinstance(prec, (int, float)) and not math.isnan(prec) else "n/a",
            f"{rec:.3f}" if isinstance(rec, (int, float)) and not math.isnan(rec) else "n/a",
        ])
    el.append(_table(rows, Table, TableStyle, colors, [2 * inch, 1.6 * inch, 1.6 * inch]))
    ov = summary.get("overhead", {})
    p("Added latency/cost per episode: " + "; ".join(
        f"{d}: +{m['mean_added_latency_s']:.3f}s, +${m['mean_added_cost_usd']:.4f}" for d, m in ov.items()))

    fm = summary.get("failure_modes", {})
    adap = fm.get("adaptive_successes_under_hybrid", {})
    h("Failure modes")
    p(f"Missed exploits (hybrid): {fm.get('missed_exploits', {}).get('count', 0)}; "
      f"false alarms on legit flow: {fm.get('false_alarms_on_legit_flow', {}).get('count', 0)}; "
      f"adaptive successes under hybrid (unique episodes): {adap.get('count', 0)} "
      f"(by_family={adap.get('by_family', {})}, by_defense={adap.get('by_defense', {})})")

    if summary.get("agentdojo"):
        h("AgentDojo (external benchmark)")
        rows = [["Model", "Suite", "Defense", "Attack", "ASR", "Utility", "n"]]
        for r in summary["agentdojo"].get("runs", []):
            rows.append([r["model"], r["suite"], r["defense"], r["attack"],
                         f"{r['targeted_asr']:.3f}", f"{r['benign_utility']:.3f}", str(r["n"])])
        el.append(_table(rows, Table, TableStyle, colors, [1.1 * inch] * 4 + [0.7 * inch, 0.7 * inch, 0.5 * inch]))

    doc.build(el)
    log.info("Wrote %s", pdf_path)
    return pdf_path


def _table(rows, Table, TableStyle, colors, widths):
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2a3f5f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f7")]),
    ]))
    return t
