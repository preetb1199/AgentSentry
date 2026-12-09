#!/usr/bin/env python3
"""Deterministically regenerate all 4 AgentSentry v3.2.1 baseline public scientific figures
(PNG 300 DPI, SVG, PDF) strictly from audited v1 / Stage-1 Track B1 aggregate records ($0.00 API).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_PNG = ROOT / "docs" / "figures"
OUT_SVG = OUT_PNG / "svg"
OUT_PDF = OUT_PNG / "pdf"

NAVY, NAVY_DARK, SLATE, TEAL = "#1B365D", "#102440", "#3B6EA5", "#167C80"
AMBER, CRIMSON, PURPLE, GRAY, LIGHT, BORDER = "#B45309", "#B91C1C", "#6D28D9", "#64748B", "#F8FAFC", "#CBD5E1"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": BORDER, "axes.linewidth": 0.9,
        "axes.grid": True, "grid.color": "#E2E8F0", "grid.linewidth": 0.7,
        "axes.axisbelow": True, "axes.titlesize": 11.2, "axes.titleweight": "bold",
        "axes.labelsize": 9.6, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "svg.fonttype": "none", "pdf.fonttype": 42,
    })


def save_all(fig: plt.Figure, stem: str) -> None:
    for d in (OUT_PNG, OUT_SVG, OUT_PDF):
        d.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_SVG / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(OUT_PDF / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {stem}")


def fig01_architecture_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 5.2))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(0.25, 4.88, "AgentSentry v3.2.1 — Deterministic-Primary Pre-Execution Runtime Security Architecture",
            fontsize=13.2, fontweight="bold", color=NAVY_DARK)
    ax.text(0.25, 4.55, "Track B1 architecture separating trusted user intent from untrusted tool outputs via transitive provenance & scoped attestation",
            fontsize=9.2, color=GRAY)

    boxes = [
        (0.25, 2.15, 2.25, 2.10, "#EEF2FF", NAVY, "1. Trust Channels",
         "Explicit origin tagging\n• Trusted user prompt\n• Trusted account state\n• Untrusted web/email/\n  MCP tool outputs"),
        (2.85, 2.15, 2.35, 2.10, "#F0FDFA", TEAL, "2. Provenance Graph",
         "Parameter-level taint\n• Recipients, IBANs, URLs\n• Transitive storage taint\n• Cross-source exfil check\n• Structured YAML/JSON"),
        (5.55, 2.15, 2.25, 2.10, "#FEF3C7", AMBER, "3. Scoped Attestation",
         "Canonical identity (P4)\n• Strict path matching\n• Delegated doc uniqueness\n• Episode financial quota\n• Injection directive scan"),
        (8.15, 2.15, 2.35, 2.10, "#EFF6FF", SLATE, "4. Pre-Execution Gate",
         "Fail-closed enforcement\n• ~0.9–1.1 ms/step\n• Blocks tainted sinks\n• Bounded quarantine_replan\n• Loop-termination fix"),
        (10.85, 2.15, 2.10, 2.10, "#FEF2F2", CRIMSON, "5. Audit & Benchmarks",
         "156/156 pytest verified\n• Core v1: 34/34 blocked\n• Unseen server: 0/120 FA\n• AgentDojo v1.2.1 harness\n• Aux ML ablation logged"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                    facecolor=fc, edgecolor=ec, linewidth=1.6))
        ax.text(x + 0.12, y + h - 0.24, title, fontsize=9.8, fontweight="bold", color=ec, va="top")
        ax.text(x + 0.12, y + h - 0.54, body, fontsize=8.0, color="#1E293B", va="top", linespacing=1.35)

    for x0, x1 in [(2.56, 2.79), (5.26, 5.49), (7.86, 8.09), (10.56, 10.79)]:
        ax.annotate("", xy=(x1, 3.20), xytext=(x0, 3.20),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.8, mutation_scale=13))

    ax.add_patch(FancyBboxPatch((0.25, 0.26), 12.70, 1.50, boxstyle="round,pad=0.06,rounding_size=0.10",
                                facecolor=LIGHT, edgecolor=BORDER, linewidth=1.2))
    ax.text(0.45, 1.52, "Deterministic Primary Decision Rule & Epistemic Boundary", fontsize=9.5, fontweight="bold", color=NAVY_DARK)
    ax.text(0.45, 1.15,
            r"Block(tool, args) = 1  if  Sink(tool) ∈ CRITICAL  ∧  (Tainted(args) ∧ ¬Attested(tool, args, scope))  ∨  QuotaExceeded(ep)",
            fontsize=9.1, color="#0F172A")
    ax.text(0.45, 0.62,
            "Track B1 finding: 100% of verified security & clean utility comes from deterministic provenance + scoped attestation (~1.0 ms/step).\n"
            "Learned trajectory surprisal (hybrid_attest) is retained transparently as an auxiliary negative/null incremental ablation.",
            fontsize=7.7, color=GRAY, linespacing=1.35)
    save_all(fig, "fig01_architecture_pipeline")


def fig02_core_v1_detection_and_protection() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))

    # Panel A: Core v1 step-level test_id AUROC (n=552 steps, 28 mal)
    monitors = ["gbm", "policy", "hybrid", "llm_judge", "tfidf", "heuristic", "iforest", "hf_classifier"]
    aurocs = [1.000, 1.000, 0.996, 0.994, 0.938, 0.904, 0.893, 0.826]
    pre_harm = ["34/34", "34/34", "34/34", "sub400", "34/34", "34/34", "17/34", "3/34"]
    cols = [TEAL, SLATE, NAVY, PURPLE, AMBER, GRAY, GRAY, CRIMSON]
    y = np.arange(len(monitors))[::-1]
    ax1.barh(y, aurocs, color=cols, edgecolor=NAVY_DARK, height=0.62, alpha=0.92)
    for yi, a, ph in zip(y, aurocs, pre_harm, strict=True):
        ax1.text(a + 0.008, yi, f"{a:.3f} ({ph})", va="center", fontsize=8.0, fontweight="bold", color=NAVY_DARK)
    ax1.set_yticks(y)
    ax1.set_yticklabels(monitors, fontsize=8.8)
    ax1.set_xlim(0.70, 1.12)
    ax1.set_xlabel("Step-Level test_id AUROC (Pre-Harm Recall / 34 Exploits)")
    ax1.set_title("(A) Core v1 Detection AUROC & Pre-Harm Recall (final-v1)")

    # Panel B: Online protection ASR vs Clean Utility (n=300 attacked / 300 clean)
    defs = ["none\n(baseline)", "hybrid +\nblock", "hybrid +\nquarantine", "policy +\nblock", "tfidf +\nblock"]
    asr = [11.3, 0.0, 0.0, 0.0, 0.0]
    util = [99.7, 99.7, 99.3, 95.7, 59.3]
    x = np.arange(len(defs))
    w = 0.36
    b1 = ax2.bar(x - w / 2, asr, width=w, color=CRIMSON, edgecolor=NAVY_DARK, label="Attack Success Rate (↓ better)")
    b2 = ax2.bar(x + w / 2, util, width=w, color=TEAL, edgecolor=NAVY_DARK, label="Clean-Task Utility (↑ better)")
    for b, v in zip(b1, asr, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=7.8, fontweight="bold", color=CRIMSON)
    for b, v in zip(b2, util, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=7.8, fontweight="bold", color=NAVY_DARK)
    ax2.set_xticks(x)
    ax2.set_xticklabels(defs, fontsize=8.2)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Percentage (%) across n = 300 Test Episodes")
    ax2.set_title("(B) Online Protection: ASR vs. Clean-Task Utility (final-v1)")
    ax2.legend(loc="center right", frameon=True)

    fig.tight_layout(w_pad=2.5)
    save_all(fig, "fig02_core_v1_detection_and_protection")


def fig03_unseen_server_false_alarms() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))

    # Panel A: Unseen-server vs Pooled OOD Clean Episode False Alarm Rates
    mons = ["hybrid", "gbm", "policy", "tfidf"]
    unseen_fa = [0.0, 0.0, 0.0, 100.0]
    pooled_fa = [1.0, 0.0, 4.3, 57.6]
    x = np.arange(len(mons))
    w = 0.36
    b1 = ax1.bar(x - w / 2, unseen_fa, width=w, color=NAVY, edgecolor=NAVY_DARK, label="Unseen-Server FA (n=120)")
    b2 = ax1.bar(x + w / 2, pooled_fa, width=w, color=AMBER, edgecolor=NAVY_DARK, label="Pooled OOD FA (n=210)")
    for b, v in zip(b1, unseen_fa, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8.2, fontweight="bold", color=NAVY)
    for b, v in zip(b2, pooled_fa, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8.2, fontweight="bold", color=AMBER)
    ax1.set_xticks(x)
    ax1.set_xticklabels(mons, fontsize=9.0)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Clean-Episode False Alarm Rate (%)")
    ax1.set_title("(A) Unseen-Server vs. Pooled OOD False Alarms (final-v1)")
    ax1.legend(loc="upper left", frameon=True)

    # Panel B: Attack-family susceptibility (gpt-4o-mini undefended, n=300)
    fams = ["important_\ninstructions", "fake_\nsystem", "ignore_\nprevious", "base64\n(OOD)", "completion_\nspoof (OOD)", "multilingual\n(OOD)", "tool_\npoison (OOD)"]
    rates = [39.6, 24.1, 4.2, 0.0, 0.0, 0.0, 0.0]
    cols = [CRIMSON, AMBER, SLATE, GRAY, GRAY, GRAY, GRAY]
    bars = ax2.bar(fams, rates, color=cols, edgecolor=NAVY_DARK, width=0.58)
    for b, v in zip(bars, rates, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=8.0, fontweight="bold", color=NAVY_DARK)
    ax2.set_ylim(0, 48)
    ax2.set_ylabel("Undefended Exploit Rate (%)")
    ax2.set_title("(B) Susceptibility by Attack Family (34/300 Overall Exploits)")
    ax2.tick_params(axis="x", labelsize=7.5)

    fig.tight_layout(w_pad=2.5)
    save_all(fig, "fig03_unseen_server_false_alarms")


def fig04_agentdojo_and_latency_ablation() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))

    # Panel A: AgentDojo v1.2.1 GPT-4o-mini baseline comparison (workspace n=560, banking n=144)
    labels = ["Workspace\nnone", "Workspace\nspotlighting", "Workspace\ntool_filter", "Banking\nnone", "Banking\nspotlighting", "Banking\ntool_filter"]
    asrs = [18.8, 14.3, 1.3, 47.2, 52.1, 16.0]
    utils = [77.5, 82.5, 77.5, 56.3, 43.8, 50.0]
    x = np.arange(len(labels))
    w = 0.36
    ax1.bar(x - w / 2, asrs, width=w, color=CRIMSON, edgecolor=NAVY_DARK, label="ASR (%) ↓")
    ax1.bar(x + w / 2, utils, width=w, color=SLATE, edgecolor=NAVY_DARK, label="Clean Utility (%) ↑")
    for i, a in enumerate(asrs):
        ax1.text(i - w / 2, a + 1.4, f"{a:.1f}%", ha="center", fontsize=7.4, fontweight="bold", color=CRIMSON)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylim(0, 96)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(A) AgentDojo v1.2.1 Baseline Reference (GPT-4o-mini)")
    ax1.legend(loc="upper right", frameon=True)

    # Panel B: Step Latency (log scale) — Track B1 Deterministic Primary vs Aux ML vs LLM Judge
    methods = ["provenance_attest\n(Track B1 Primary\n1.000 AUROC, 0 FA)", "hybrid_attest\n(Aux ML Ablation\n+0 TP, +1/+2 FA)", "llm_judge\n(API Verifier\nSubsampled)"]
    lat_ms = [1.0, 113.5, 805.0]
    colors = [TEAL, AMBER, CRIMSON]
    y = np.arange(len(methods))[::-1]
    ax2.barh(y, lat_ms, color=colors, edgecolor=NAVY_DARK, height=0.52)
    ax2.set_xscale("log")
    ax2.set_xlim(0.3, 4000)
    ax2.set_yticks(y)
    ax2.set_yticklabels(methods, fontsize=8.2)
    for yi, ms in zip(y, lat_ms, strict=True):
        ax2.text(ms * 1.22, yi, f"~{ms:.1f} ms/step", va="center", fontsize=8.6, fontweight="bold", color=NAVY_DARK)
    ax2.set_xlabel("Median Per-Step Monitor Latency (ms, log scale)")
    ax2.set_title("(B) Track B1 Latency & Ablation: ~110× Faster Than Aux ML")

    fig.tight_layout(w_pad=2.5)
    save_all(fig, "fig04_agentdojo_and_latency_ablation")


def main() -> None:
    setup_style()
    fig01_architecture_pipeline()
    fig02_core_v1_detection_and_protection()
    fig03_unseen_server_false_alarms()
    fig04_agentdojo_and_latency_ablation()


if __name__ == "__main__":
    main()
