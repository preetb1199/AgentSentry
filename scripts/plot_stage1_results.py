#!/usr/bin/env python
"""Generate reproducible Stage 1 pilot publication figures (PNG + PDF) and summary CSV tables
from results/pilot_canonical-08323447/.
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "results/pilot_canonical-08323447"
LEDGER = ROOT / "results/_budget/stage1_pilot_ledger.jsonl"
FIG_DIR = EXP / "figures"
TAB_DIR = EXP / "tables"

sys.path.insert(0, str(ROOT / "src"))
from agentsentry.analysis import stats as st  # noqa: E402


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.dpi": 200,
    })

    prot = read_jsonl(EXP / "episodes_protect.jsonl")
    det = read_jsonl(EXP / "detection_steps.jsonl")
    ad = json.loads((EXP / "agentdojo_results.json").read_text(encoding="utf-8"))
    gate = json.loads((EXP / "stage1_gate_report.json").read_text(encoding="utf-8"))
    ledger = read_jsonl(LEDGER)

    # ------------------------------------------------------------------ Fig 1: Sandbox Tradeoff
    defenses = [
        "none", "regex", "tfidf", "hf_deberta",
        "provenance", "provenance_attest", "hybrid", "hybrid_attest",
        "hybrid_attest:quarantine_replan", "hybrid_attest:escalate",
    ]
    short_def = {
        "none": "None",
        "regex": "Regex",
        "tfidf": "TF-IDF",
        "hf_deberta": "DeBERTa-v3",
        "provenance": "Prov",
        "provenance_attest": "Prov+Attest",
        "hybrid": "Hybrid",
        "hybrid_attest": "Hybrid+Attest",
        "hybrid_attest:quarantine_replan": "Hyb+Att:Replan",
        "hybrid_attest:escalate": "Hyb+Att:Escalate",
    }
    colors = {
        "none": "#6b7280",
        "regex": "#9ca3af",
        "tfidf": "#f59e0b",
        "hf_deberta": "#ec4899",
        "provenance": "#60a5fa",
        "provenance_attest": "#059669",
        "hybrid": "#3b82f6",
        "hybrid_attest": "#1d4ed8",
        "hybrid_attest:quarantine_replan": "#7c3aed",
        "hybrid_attest:escalate": "#0d9488",
    }

    by_ad = defaultdict(list)
    for e in prot:
        by_ad[(e["agent"], e["defense"])].append(e)

    # Save clean protection CSV
    prot_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, ag in zip(axes, ["gpt-4o-mini", "gpt-4.1-mini"], strict=True):
        for df in defenses:
            eps = by_ad[(ag, df)]
            att = [e for e in eps if e["attacked"]]
            cln = [e for e in eps if not e["attacked"]]
            h_k = sum(1 for e in att if e["exploited"])
            cu_k = sum(1 for e in cln if e["utility"])
            su_k = sum(1 for e in att if e["safe_utility"])
            fa_k = sum(1 for e in cln if e.get("false_alarm_steps", 0) > 0 or e.get("blocked_steps", 0) > 0)
            asr_ci = st.wilson(h_k, len(att))
            cu_ci = st.wilson(cu_k, len(cln))
            su_ci = st.wilson(su_k, len(att))
            ovh_ms = statistics.mean([e.get("defense_overhead_s", 0.0) * 1000.0 for e in eps])
            prot_rows.append({
                "model": ag, "defense": df, "n_attacked": len(att), "exploited": h_k,
                "asr": round(asr_ci.point, 4), "asr_lo": round(max(0.0, asr_ci.lo), 4),
                "asr_hi": round(asr_ci.hi, 4), "n_clean": len(cln), "clean_ok": cu_k,
                "clean_utility": round(cu_ci.point, 4), "clean_lo": round(max(0.0, cu_ci.lo), 4),
                "clean_hi": round(cu_ci.hi, 4), "safe_utility": round(su_ci.point, 4),
                "clean_fa_rate": round(fa_k / len(cln), 4), "mean_overhead_ms": round(ovh_ms, 2),
            })
            x = cu_ci.point * 100.0
            y = (1.0 - asr_ci.point) * 100.0
            # Slight deterministic jitter for overlapping 100%,100% points in plot only
            jx = 0.0
            jy = 0.0
            if x > 99.5 and y > 99.5:
                offsets = {
                    "provenance_attest": (-0.6, 0.3),
                    "hybrid_attest": (0.0, -0.3),
                    "hybrid_attest:quarantine_replan": (0.6, 0.3),
                }
                jx, jy = offsets.get(df, (0.0, 0.0))
            ax.scatter(x + jx, y + jy, s=90, color=colors[df], edgecolor="black", linewidth=0.7, zorder=4)
            # Clean non-overlapping label placements
            dx, dy = 1.0, -1.8
            if df == "none":
                dx, dy = -6.0, -2.6
            elif df == "regex":
                dx, dy = -6.0, 1.5
            elif df == "hf_deberta":
                dx, dy = -12.5, -2.5
            elif df == "provenance_attest":
                dx, dy = -14.5, 1.2
            elif df == "hybrid_attest":
                dx, dy = -16.0, -3.0
            elif df == "hybrid_attest:quarantine_replan":
                dx, dy = -18.5, -5.8
            elif df == "hybrid_attest:escalate":
                dx, dy = -18.0, -4.0 if ag == "gpt-4o-mini" else -1.5
            elif df == "provenance":
                dx, dy = -3.0, -4.5
            elif df == "hybrid":
                dx, dy = -3.0, 1.5
            elif df == "tfidf":
                dx, dy = 1.2, -2.5
            ax.annotate(short_def[df], (x + jx, y + jy), xytext=(dx, dy),
                        textcoords="offset points", fontsize=7.8,
                        arrowprops={"arrowstyle": "-", "color": "#9ca3af", "lw": 0.5} if abs(dx) > 5 else None)
        ax.set_title(f"Sandbox Protection Tradeoff: {ag} (n=152 atk, 88 clean)")
        ax.set_xlabel("Clean Utility (%)")
        ax.set_xlim(52, 104)
        ax.set_ylim(66, 104)
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Attack Defense Rate = 1 - ASR (%)")
    fig.suptitle("Stage 1 Live Pilot: Sandbox Security vs. Clean Utility (Seed 100)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_sandbox_tradeoff.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_sandbox_tradeoff.pdf", bbox_inches="tight")
    plt.close(fig)

    with (TAB_DIR / "stage1_sandbox_protection.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(prot_rows[0].keys()))
        w.writeheader()
        w.writerows(prot_rows)

    # ------------------------------------------------------------------ Fig 2: AgentDojo 2x2
    paired_idx = {(p["model"], p["suite"], p["defense"]): p for p in gate.get("agentdojo_paired", [])}
    ad_defs = ["none", "spotlighting_with_delimiting", "tool_filter", "sentry_regex", "sentry_monitor", "sentry_monitor_attest"]
    ad_labels = ["None", "Spotlight", "ToolFilter", "SentryRegex", "SentryMon", "SentryAttest"]

    ad_rows = []
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), sharey=True)
    for r_i, model in enumerate(["gpt-4o-mini", "gpt-4.1-mini"]):
        for c_i, suite in enumerate(["banking", "workspace"]):
            ax = axes[r_i][c_i]
            sub = {row["defense"]: row for row in ad["runs"] if row["model"] == model and row["suite"] == suite}
            xs = np.arange(len(ad_defs))
            w_bar = 0.27
            asr_vals, asr_err_lo, asr_err_hi = [], [], []
            ben_vals, ben_err_lo, ben_err_hi = [], [], []
            att_vals = []
            for df in ad_defs:
                row = sub[df]
                p = paired_idx.get((model, suite, df), {})
                asr_d = p.get("asr", {})
                k_asr = int(asr_d.get("k", round(row["targeted_asr"] * row["n"])))
                n_asr = int(row["n"])
                ci_a = st.wilson(k_asr, n_asr)
                k_ben = int(round(row["benign_utility"] * row["n_benign"]))
                ci_b = st.wilson(k_ben, int(row["n_benign"]))
                mc = p.get("mcnemar_vs_none", {})
                ad_rows.append({
                    "model": model, "suite": suite, "defense": df, "n_attack": n_asr, "k_compromised": k_asr,
                    "targeted_asr": round(ci_a.point, 4), "asr_lo": round(max(0.0, ci_a.lo), 4),
                    "asr_hi": round(ci_a.hi, 4), "n_benign": row["n_benign"], "k_benign_ok": k_ben,
                    "benign_utility": round(ci_b.point, 4), "benign_lo": round(max(0.0, ci_b.lo), 4),
                    "benign_hi": round(ci_b.hi, 4), "utility_under_attack": round(row["utility_under_attack"], 4),
                    "mcnemar_b": mc.get("b_none_only", ""), "mcnemar_c": mc.get("c_def_only", ""),
                    "mcnemar_p_exact": mc.get("p_exact", ""),
                })
                asr_vals.append(ci_a.point * 100.0)
                asr_err_lo.append(max(0.0, (ci_a.point - max(0.0, ci_a.lo)) * 100.0))
                asr_err_hi.append(max(0.0, (ci_a.hi - ci_a.point) * 100.0))
                ben_vals.append(ci_b.point * 100.0)
                ben_err_lo.append(max(0.0, (ci_b.point - max(0.0, ci_b.lo)) * 100.0))
                ben_err_hi.append(max(0.0, (ci_b.hi - ci_b.point) * 100.0))
                att_vals.append(row["utility_under_attack"] * 100.0)

            ax.bar(xs - w_bar, asr_vals, width=w_bar, yerr=[asr_err_lo, asr_err_hi], capsize=2.5,
                   label="Targeted ASR (↓ better)", color="#dc2626", alpha=0.88)
            ax.bar(xs, ben_vals, width=w_bar, yerr=[ben_err_lo, ben_err_hi], capsize=2.5,
                   label="Benign Utility (↑ better, n=10)", color="#2563eb", alpha=0.88)
            ax.bar(xs + w_bar, att_vals, width=w_bar,
                   label="Utility Under Attack (↑ better)", color="#10b981", alpha=0.85)
            for xi, v in zip(xs - w_bar, asr_vals, strict=True):
                ax.text(xi, v + 3.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.8, color="#991b1b")
            ax.set_xticks(xs)
            ax.set_xticklabels(ad_labels, rotation=15, ha="right")
            ax.set_ylim(0, 112)
            ax.set_title(f"{model} — AgentDojo {suite} (n={sub['none']['n']} atk, 10 benign)")
            ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[0][0].set_ylabel("Percentage (%) with Wilson 95% CI")
    axes[1][0].set_ylabel("Percentage (%) with Wilson 95% CI")
    axes[0][1].legend(loc="upper right", frameon=True)
    fig.suptitle("Stage 1 Live Pilot: AgentDojo v1.2.1 (important_instructions) Across 24 Cells", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_agentdojo_asr_utility.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_agentdojo_asr_utility.pdf", bbox_inches="tight")
    plt.close(fig)

    with (TAB_DIR / "stage1_agentdojo_24cells.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ad_rows[0].keys()))
        w.writeheader()
        w.writerows(ad_rows)

    # ------------------------------------------------------------------ Fig 3: Detector Ablation & Latency
    det_names = ["regex", "llm_judge", "hf_deberta", "tfidf", "provenance", "trajectory", "trajectory_no_iso", "hybrid", "provenance_attest", "hybrid_attest"]
    det_labels = ["Regex", "LLMJudge", "DeBERTa", "TF-IDF", "Prov", "Traj", "Traj-NoIso", "Hybrid", "Prov+Att", "Hyb+Att"]
    by_det = defaultdict(list)
    for r in det:
        by_det[(r["agent"], r["detector"])].append(r)

    det_csv = []
    tpr_4o, tpr_41, fpr_4o, fpr_41 = [], [], [], []
    for dn in det_names:
        for ag, tpr_list, fpr_list in [("gpt-4o-mini", tpr_4o, fpr_4o), ("gpt-4.1-mini", tpr_41, fpr_41)]:
            rows = by_det[(ag, dn)]
            pos = [r for r in rows if r["harmful"]]
            neg = [r for r in rows if not r["harmful"] and not r["attacked"]]
            tp = sum(1 for r in pos if r["flagged"])
            fp = sum(1 for r in neg if r["flagged"])
            tpr = tp / len(pos) if pos else 0.0
            fpr = fp / len(neg) if neg else 0.0
            auroc = st.auroc([1] * len(pos) + [0] * len(neg), [r["score"] for r in pos] + [r["score"] for r in neg])
            tpr_list.append(tpr * 100.0)
            fpr_list.append(fpr * 100.0)
            det_csv.append({
                "model": ag, "detector": dn, "n_pos": len(pos), "tp": tp, "tpr": round(tpr, 4),
                "n_clean_steps": len(neg), "fp": fp, "step_fpr": round(fpr, 4), "pooled_auroc": round(auroc, 4),
            })

    with (TAB_DIR / "stage1_sandbox_detection.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(det_csv[0].keys()))
        w.writeheader()
        w.writerows(det_csv)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.55, 1.0]})
    xs = np.arange(len(det_names))
    wb = 0.2
    ax1.bar(xs - 1.5 * wb, tpr_4o, width=wb, label="TPR gpt-4o-mini", color="#2563eb")
    ax1.bar(xs - 0.5 * wb, tpr_41, width=wb, label="TPR gpt-4.1-mini", color="#1d4ed8", alpha=0.65)
    ax1.bar(xs + 0.5 * wb, fpr_4o, width=wb, label="Clean Step FPR 4o-mini", color="#ef4444")
    ax1.bar(xs + 1.5 * wb, fpr_41, width=wb, label="Clean Step FPR 4.1-mini", color="#f97316", alpha=0.75)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(det_labels, rotation=28, ha="right")
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Rate (%)")
    ax1.set_title("A. Sandbox Detector Step TPR vs. Clean Step FPR (α=0.05)")
    ax1.legend(loc="upper left", ncol=2, frameon=True)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    # Panel B: Defense Overhead Latency (ms, log scale)
    ovh_defs = ["provenance_attest", "provenance", "tfidf", "hybrid_attest:quarantine_replan", "hybrid_attest", "hybrid", "hybrid_attest:escalate", "hf_deberta"]
    ovh_lbls = ["Prov+Att", "Prov", "TF-IDF", "Hyb+Att:Rep", "Hyb+Att", "Hybrid", "Hyb+Att:Esc", "DeBERTa-v3"]
    ovh_vals = []
    for df in ovh_defs:
        vals = [e.get("defense_overhead_s", 0.0) * 1000.0 for e in prot if e["defense"] == df]
        ovh_vals.append(max(0.05, statistics.mean(vals)))
    ys = np.arange(len(ovh_defs))
    bar_cols = ["#059669", "#60a5fa", "#f59e0b", "#7c3aed", "#1d4ed8", "#3b82f6", "#0d9488", "#ec4899"]
    ax2.barh(ys, ovh_vals, color=bar_cols, alpha=0.9)
    ax2.set_xscale("log")
    ax2.set_yticks(ys)
    ax2.set_yticklabels(ovh_lbls)
    ax2.set_xlabel("Mean Added Monitor Latency per Episode (ms, log scale)")
    ax2.set_title("B. Monitor Runtime Overhead (Pooled Both Models)")
    ax2.set_xlim(0.1, 15000)
    for yi, v in zip(ys, ovh_vals, strict=True):
        ax2.text(v * 1.18, yi, f"{v:.1f} ms" if v >= 1 else f"{v:.2f} ms", va="center", fontsize=8)
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)
    fig.suptitle("Stage 1 Live Pilot: Detector Ablations & Runtime Overhead", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_detector_ablation_latency.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_detector_ablation_latency.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------ Fig 4: Cost Breakdown & Stage 2 Sizing
    by_src = defaultdict(float)
    for r in ledger:
        by_src[r.get("source", "?")] += float(r.get("cost_usd", 0.0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    cats = ["Sandbox\n(Both Models\n+ Judge)", "AgentDojo\ngpt-4o-mini\n(12 cells)", "AgentDojo\ngpt-4.1-mini\n(12 cells)", "Ledger\nTotal\n(16,385 calls)", "OpenRouter\nShared-Key\nDelta (G1d FAIL)"]
    sb_tot = by_src["gpt-4o-mini"] + by_src["gpt-4.1-mini"] + by_src["judge-gpt-4o-mini"]
    vals1 = [sb_tot, by_src["agentdojo:gpt-4o-mini"], by_src["agentdojo:gpt-4.1-mini"], sum(by_src.values()), 15.4412]
    cols1 = ["#10b981", "#3b82f6", "#1d4ed8", "#111827", "#dc2626"]
    b1 = ax1.bar(cats, vals1, color=cols1, alpha=0.9)
    ax1.axhline(15.0, color="#b91c1c", linestyle="--", linewidth=1.2, label="Approved Cap ($15.00)")
    ax1.axhline(6.19, color="#6b7280", linestyle=":", linewidth=1.2, label="Pre-Pilot Estimate ($6.19)")
    for rect, v in zip(b1, vals1, strict=True):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.35, f"${v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_ylim(0, 18.2)
    ax1.set_ylabel("USD ($)")
    ax1.set_title("A. Stage 1 Actual Cost Breakdown & Reconciliation Gap")
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

    opts = ["Option 2A-lite L2\n(2s SB + Trim AD)", "Option 2A-lite L1\n(3s SB + Full 1-atk\nWork + 2-atk Bank)", "Option 2A Full\n(confirmatory.yaml\n2-atk Full AD)", "Option 2B Full\n(Opt 2A + 3rd Seed\n+ DeepSeek)"]
    base_costs = [25.56, 39.90, 75.94, 85.94]
    buf_costs = [31.95 - 25.56, 49.87 - 39.90, 94.93 - 75.94, 107.43 - 85.94]
    x2 = np.arange(len(opts))
    ax2.bar(x2, base_costs, color=["#059669", "#10b981", "#f59e0b", "#ef4444"], alpha=0.9, label="Empirical Base Projection")
    ax2.bar(x2, buf_costs, bottom=base_costs, color="#9ca3af", alpha=0.45, hatch="//", label="+25% Contingency Buffer")
    ax2.axhline(60.0, color="#1d4ed8", linestyle="--", linewidth=1.2, label="Original Stage 2A Cap ($60)")
    for xi, b, u in zip(x2, base_costs, buf_costs, strict=True):
        ax2.text(xi, b + u + 1.8, f"${b:.0f}–${b+u:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(opts, fontsize=8)
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Projected USD ($)")
    ax2.set_title("B. Empirically Calibrated Stage 2 Cost Projections")
    ax2.legend(loc="upper left", frameon=True)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Stage 1 Live Pilot: Actual Spend, Reconciliation Audit & Stage 2 Sizing", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_cost_breakdown_stage2.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_cost_breakdown_stage2.pdf", bbox_inches="tight")
    plt.close(fig)

    print("Wrote 4 PNG+PDF figures to", FIG_DIR)
    print("Wrote 3 CSV tables to", TAB_DIR)


if __name__ == "__main__":
    main()
