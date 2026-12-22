"""Render the independent C25 cross-examination figures from temporary JSON outputs."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OUT = PROJECT_ROOT / "output/Task4/PI_sLSSIM/cross_exam_c25"
TMP = Path(tempfile.gettempdir())


def _load(name: str) -> dict:
    return json.loads((TMP / name).read_text(encoding="utf-8"))


def causal_figure(causal: dict) -> None:
    methods = ["normal", "normal_blind_default", "hf_zero", "env_zero", "dc_only", "hf_neg", "hf_rot120"]
    labels = ["normal", "blind default", "HF 3-5 zero", "envelope 6-8 zero", "DC only", "HF sign flip", "HF +120 deg"]
    colors = ["#1f77b4", "#17becf", "#ff7f0e", "#9467bd", "#8c564b", "#d62728", "#e377c2"]
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0))
    for ax, (fam, conds) in zip(
        axes[0],
        [
            ("FamilyA", ["med_900ph", "low_220ph"]),
            ("FamilyB1", ["med_900ph", "low_220ph"]),
        ],
    ):
        x = np.arange(len(methods))
        width = 0.36
        for j, cond in enumerate(conds):
            rec = causal["families"][f"{fam}__{cond}"]
            vals = [rec[m]["margin_mean"] for m in methods]
            ax.bar(x + (j - 0.5) * width, vals, width, label=cond, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel("pairing margin")
        ax.set_title(f"{fam}: causal margin (higher is better)")
        ax.legend(fontsize=8)
    ax = axes[1, 0]
    conds = ["noiseless", "high_4000ph", "med_900ph", "low_220ph"]
    x = np.arange(len(conds))
    width = 0.12
    sub = ["normal", "normal_blind_default", "hf_zero", "env_zero", "dc_only", "hf_neg", "hf_rot120"]
    for j, m in enumerate(sub):
        vals = [int(causal["families"][f"FamilyB1__{c}"][m]["resolved_20pct"].split("/")[0]) for c in conds]
        ax.bar(x + (j - 3) * width, vals, width, label=m, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(conds, rotation=20, ha="right")
    ax.set_ylabel("resolved 20% dip / 24")
    ax.set_title("Family B1: sub-diffraction 20% dip resolution")
    ax.legend(fontsize=7, ncol=2)
    ax = axes[1, 1]
    known, blind = [], []
    for key, rec in causal["families"].items():
        known.append(rec["normal"]["margin_mean"])
        blind.append(rec["normal_blind_default"]["margin_mean"])
    ax.scatter(known, blind, s=45, color="#1f77b4")
    lo = min(known + blind) - 0.02
    hi = max(known + blind) + 0.02
    ax.plot([lo, hi], [lo, hi], "--", color="gray")
    ax.set_xlabel("Known synthetic carrier margin")
    ax.set_ylabel("Pure blind default-bank margin")
    ax.set_title("C24-4: blind carrier search matches known k")
    ax.grid(alpha=0.25)
    fig.suptitle("Independent C25 cross-exam: C24-4 signatures are carried by shifted HF, not by count alone", fontsize=14)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "c25_causal_margin_comparison.png", dpi=145)
    plt.close(fig)


def external_figure(ext: dict) -> None:
    rows = ext["rows"]
    names = [r["sample"].replace("Microtubules_Cell_", "").replace("_level_02.tif", "") for r in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8))
    ax = axes[0]
    ax.plot(x, [r["run17_full9"]["metrics"]["psnr"] for r in rows], "o-", label="Run17 Full9", color="#555555")
    ax.plot(x, [r["default_bmos"]["metrics"]["psnr"] for r in rows], "s-", label="Run125 default BioSR carriers", color="#d62728")
    ax.plot(x, [r["external_carriers"]["metrics"]["psnr"] for r in rows], "^-", label="Run125 + supplied BioTISR carriers", color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_xlabel("BioTISR cell (level_02)")
    ax.set_ylabel("PSNR (dB)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    ax.set_title("External BioTISR: carrier mismatch fails closed, no breakthrough")
    ax = axes[1]
    gd = [np.mean([m["gate"] for m in r["default_bmos"]["meta"]]) for r in rows]
    ge = [np.mean([m["gate"] for m in r["external_carriers"]["meta"]]) for r in rows]
    ax.bar(x - 0.2, gd, 0.4, label="default (BioSR prior)", color="#d62728")
    ax.bar(x + 0.2, ge, 0.4, label="supplied BioTISR carriers", color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("BioTISR cell (level_02)")
    ax.set_ylabel("mean coherence gate")
    ax.set_title("SNR/coherence gate is closed on low-dose external fields")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.suptitle("Independent C25 cross-exam: BioTISR external diagnostic (10 fields, not the full 54-field test)", fontsize=13)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "c25_external_carrier_comparison.png", dpi=145)
    plt.close(fig)


def main() -> None:
    causal_figure(_load("C25X_causal.json"))
    external_figure(_load("C25X_external.json"))
    print("WROTE", OUT / "c25_causal_margin_comparison.png")
    print("WROTE", OUT / "c25_external_carrier_comparison.png")


if __name__ == "__main__":
    main()
