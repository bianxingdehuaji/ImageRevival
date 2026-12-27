"""Generate read-only C31 diagnostic case figures directly from Examiner audit JSONs.

No model inference, no training, no DB/checkpoint writes.
Outputs:
  output/Task4/PI_sLSSIM/c31_exam_case/c31_case_figA_per_structure_ci.png
  output/Task4/PI_sLSSIM/c31_exam_case/c31_case_figB_frozen_ablation.png
  output/Task4/PI_sLSSIM/c31_exam_case/c31_case_figC_dc_anchor_tradeoff.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "audit_c31_multi_wiener"
OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "c31_exam_case"


def make_fig_a(static_data: dict) -> Path:
    """Figure A: Per-structure C31 - SIM_Demod->RCAN dPSNR + 95% CI."""
    # Exact values from Examiner static_audit.json / cross_exam_C31_multi_wiener.md
    labels = [
        "ALL 34\n(21/34)",
        "ER\n(9/10)",
        "CCPs\n(6/8)",
        "F-actin\n(4/8)",
        "Microtubules\n(2/8)",
        "Non-ER (24)\n(12/24)",
    ]
    means = [0.68087, 2.81069, 0.29778, -0.39139, -0.52607, -0.20657]
    ci_lo = [0.02190, 1.69914, -0.35940, -1.07847, -1.72841, -0.74415]
    ci_hi = [1.35530, 3.76551, 0.92850, 0.18689, 0.72641, 0.29939]
    colors = ["#4C72B0", "#2CA02C", "#7F7F7F", "#D62728", "#D62728", "#9467BD"]

    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=200)
    x = np.arange(len(labels))
    yerr = np.array([[m - lo for m, lo in zip(means, ci_lo)], [hi - m for m, hi in zip(means, ci_hi)]])

    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, zorder=1)
    for i in range(len(labels)):
        ax.errorbar(
            x[i],
            means[i],
            yerr=[[yerr[0, i]], [yerr[1, i]]],
            fmt="o",
            color=colors[i],
            ecolor=colors[i],
            elinewidth=2.2,
            capsize=5,
            markersize=7,
            zorder=3,
        )
        offset = 0.22 if means[i] >= 0 else -0.35
        ax.text(
            x[i],
            ci_hi[i] + 0.12 if means[i] >= 0 else ci_lo[i] - 0.28,
            f"{means[i]:+.2f} dB",
            ha="center",
            va="bottom" if means[i] >= 0 else "top",
            fontsize=8.5,
            fontweight="bold",
            color=colors[i],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(r"$\Delta$PSNR: c31_multi_wiener $-$ SIM_Demod$\rightarrow$RCAN (dB)", fontsize=9.5)
    ax.set_title(
        "C31 Lightweight Case (Exploratory, 3-Seed Mean): Per-Structure ΔPSNR & 95% Field-Bootstrap CI\n"
        "(Only ER excludes 0; non-ER mean = −0.21 dB)",
        fontsize=10,
        pad=10,
    )
    ax.set_ylim(-2.4, 4.5)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    out_p = OUT_DIR / "c31_case_figA_per_structure_ci.png"
    fig.savefig(out_p, dpi=200)
    plt.close(fig)
    return out_p


def make_fig_b(abl_data: dict) -> Path:
    """Figure B: Frozen inference-time channel zeroing ablation (Run 162, not retrained)."""
    res = abl_data["results"]
    order = [
        ("full", "Full 9ch\n(DC+MW+HF)"),
        ("zero_hf", "Zero HF\n(6..8=0)"),
        ("only_w050", "Only w=0.50\n(3..4=0)"),
        ("zero_dc", "Zero DC\n(0..2=0)"),
        ("only_w005", "Only w=0.05\n(4..5=0)"),
        ("only_w018", "Only w=0.18\n(3,5=0)"),
        ("zero_mw", "Zero MW\n(3..5=0)"),
        ("only_dc", "Only DC\n(3..8=0)"),
    ]
    labels = [lbl for _, lbl in order]
    biosr_p = [res[k]["biosr4_all34"]["psnr"] for k, _ in order]
    snr_p = [res[k]["snr_low"]["psnr"] for k, _ in order]
    c24_m = [res[k]["c24_4"]["mean_margin"] for k, _ in order]
    c24_h = [res[k]["c24_4"]["hits"] for k, _ in order]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.6, 4.6), dpi=200)
    b1 = ax.bar(x - w / 2, biosr_p, width=w, label="BioSR-4 ALL34 PSNR (dB)", color="#4C72B0", alpha=0.9)
    b2 = ax.bar(x + w / 2, snr_p, width=w, label="val_stress snr_low PSNR (dB)", color="#DD8452", alpha=0.9)

    for rect in b1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.3, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    for rect in b2:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.3, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    for i, (hits, mg) in enumerate(zip(c24_h, c24_m)):
        ax.text(
            x[i],
            15.6,
            f"C24: {hits}/24\n({mg:.4f})",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#333333",
            bbox=dict(boxstyle="round,pad=0.2", fc="#F4F4F4", ec="#CCCCCC", lw=0.6),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("PSNR (dB)", fontsize=9.5)
    ax.set_ylim(15.0, 35.0)
    ax.set_title(
        "Frozen Inference-Time Channel Zeroing Ablation (Run 162, c31_multi_wiener_s42; Not Retrained)\n"
        "Multi-Wiener (3..5) and DC (0..2) drive performance; Shifted HF (6..8) is near-redundant (−0.15 dB)",
        fontsize=9.8,
        pad=10,
    )
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    out_p = OUT_DIR / "c31_case_figB_frozen_ablation.png"
    fig.savefig(out_p, dpi=200)
    plt.close(fig)
    return out_p


def make_fig_c() -> Path:
    """Figure C: dc_anchor (Run 165) vs multi_wiener (Run 162) trade-off (seed=42)."""
    metrics = [
        "BioTISR 44\n(External)",
        "BioSR-4\nALL 34",
        "val_stress\nmie_scatter",
        "val_stress\nzernike",
        "val_stress\nsnr_low",
        "val_stress\nsnr_very_low",
    ]
    deltas = [1.0821, -1.6303, -1.5519, -1.5140, -5.1174, -5.3821]
    colors = ["#2CA02C" if d > 0 else "#D62728" for d in deltas]

    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=200)
    x = np.arange(len(metrics))
    bars = ax.bar(x, deltas, width=0.55, color=colors, alpha=0.88)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    for rect, d in zip(bars, deltas):
        va = "bottom" if d > 0 else "top"
        off = 0.15 if d > 0 else -0.18
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            d + off,
            f"{d:+.2f} dB",
            ha="center",
            va=va,
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=8.8)
    ax.set_ylabel(r"$\Delta$PSNR: dc_anchor (Run 165) $-$ multi_wiener (Run 162) (dB)", fontsize=9.0)
    ax.set_ylim(-6.5, 2.2)
    ax.set_title(
        "Photometric Anchoring Trade-Off (seed=42 Retrain): External Recovery vs. In-Domain & Low-SNR Cost\n"
        "(BioTISR44 20.18 dB still remains below Full9 3-seed mean 20.29 dB)",
        fontsize=9.6,
        pad=10,
    )
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    out_p = OUT_DIR / "c31_case_figC_dc_anchor_tradeoff.png"
    fig.savefig(out_p, dpi=200)
    plt.close(fig)
    return out_p


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    static_data = json.loads((AUDIT_DIR / "static_audit.json").read_text(encoding="utf-8"))
    abl_data = json.loads((AUDIT_DIR / "ablation_probe.json").read_text(encoding="utf-8"))
    p_a = make_fig_a(static_data)
    p_b = make_fig_b(abl_data)
    p_c = make_fig_c()
    print(f"Generated:\n  {p_a}\n  {p_b}\n  {p_c}")


if __name__ == "__main__":
    main()
