"""R221 Role F (Experiment Figures) generator.

Reads ONLY frozen archive arrays under output/Task4/PI_sLSSIM/archive_records/.
Does not run models, modify databases, or overwrite historical figures/logs.
Follows report/SIM_Figure_Style_Guide.md strictly.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records"
OUT_FIG_DIR = ROOT / "output" / "Task4" / "PI_sLSSIM" / "r221_experiment_figures"
OUT_META_DIR = ARCHIVE / "r221_F"

# Palette from report/SIM_Figure_Style_Guide.md
BLUE = "#4C72B0"
ORANGE = "#DD8452"
GREEN = "#2CA02C"
RED = "#D62728"
GRAY = "#7F7F7F"
PURPLE = "#9467BD"

BOOT_N = 10000
BOOT_SEED = 42


def setup_style() -> None:
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": "black",
            "axes.linewidth": 0.9,
            "axes.axisbelow": True,
            "pdf.fonttype": 42,
            "axes.unicode_minus": True,
        }
    )


def export_fig(fig: plt.Figure, path: Path, *, microscopy: bool = False, use_tight: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if use_tight:
            fig.tight_layout(rect=(0.0, 0.025, 1.0, 0.955))
        fig.savefig(path, dpi=150 if microscopy else 200, bbox_inches="tight")
    finally:
        plt.close(fig)


def boot_ci(values: np.ndarray, *, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    assert arr.size > 0, "boot_ci received empty array"
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": float(arr.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n": int(arr.size),
        "n_pos": int(np.sum(arr > 0)),
        "n_neg": int(np.sum(arr < 0)),
        "n_boot": int(n_boot),
        "boot_seed": int(seed),
        "ci_type": "unadjusted 95% percentile bootstrap",
    }


def style_stats_ax(
    ax: plt.Axes,
    title_l1: str,
    title_l2: str,
    ylabel: str,
    *,
    delta: bool = False,
    xtick_size: float = 8.8,
    ytick_size: float = 8.8,
) -> None:
    ax.set_title(f"{title_l1}\n({title_l2})", fontsize=9.8, pad=10)
    ax.set_ylabel(ylabel, fontsize=9.3)
    ax.tick_params(axis="x", labelsize=xtick_size)
    ax.tick_params(axis="y", labelsize=ytick_size)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
    if delta:
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, zorder=1)


def ci_color(lo: float, hi: float) -> str:
    if lo > 0:
        return GREEN
    if hi < 0:
        return RED
    return GRAY


def add_badge(ax: plt.Axes, x: float, y: float, text: str, *, ha: str = "center", va: str = "center", fontsize: float = 7.6) -> None:
    ax.text(
        x,
        y,
        text,
        ha=ha,
        va=va,
        fontsize=fontsize,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F4F4F4", ec="#CCCCCC", lw=0.7),
    )


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# F1: Source switch (C20 44 fields) & B-SIM counterexample (C53 single ROI)
# ---------------------------------------------------------------------------
def build_f1() -> dict[str, Any]:
    real_dir = ARCHIVE / "c46_49_pilot" / "real"
    c20_files = []
    for p in sorted(real_dir.glob("*.json")):
        d = load_json(p)
        if d.get("split") == "C20":
            c20_files.append((p.name, d))
    assert len(c20_files) == 44, f"Expected 44 C20 fields, got {len(c20_files)}"

    sources = ["classic", "triad", "hifi"]
    src_labels = ["Classic", "Triad", "HiFi"]
    c20_two = {s: [] for s in sources}
    c20_aniso = {s: [] for s in sources}
    for _, d in c20_files:
        for s in sources:
            # Field-level 3-seed mean of HF15 (band index 0)
            two_s = np.mean([d["scores"][s]["Two"][seed][0] for seed in range(3)])
            aniso_s = np.mean([d["scores"][s]["Aniso"][seed][0] for seed in range(3)])
            c20_two[s].append(float(two_s))
            c20_aniso[s].append(float(aniso_s))

    for s in sources:
        c20_two[s] = np.asarray(c20_two[s], dtype=np.float64)
        c20_aniso[s] = np.asarray(c20_aniso[s], dtype=np.float64)

    diff_classic = c20_aniso["classic"] - c20_two["classic"]
    diff_triad = c20_aniso["triad"] - c20_two["triad"]
    diff_hifi = c20_aniso["hifi"] - c20_two["hifi"]
    interaction = diff_hifi - diff_classic

    flip_pos_to_neg = int(np.sum((diff_classic > 0) & (diff_hifi < 0)))
    flip_neg_to_pos = int(np.sum((diff_classic < 0) & (diff_hifi > 0)))

    ci_diff_classic = boot_ci(diff_classic)
    ci_diff_triad = boot_ci(diff_triad)
    ci_diff_hifi = boot_ci(diff_hifi)
    ci_interaction = boot_ci(interaction)

    # C53 B-SIM fields (8 acquisitions, single ROI)
    c53_dir = ARCHIVE / "c53_bsim" / "fields"
    c53_sup_dir = ARCHIVE / "c53_bsim" / "support"
    c53_files = sorted(c53_dir.glob("*.json"))
    c53_sup_files = sorted(c53_sup_dir.glob("*.json"))
    assert len(c53_files) == 8 and len(c53_sup_files) == 8

    # Equal-weight over 8 acquisitions x 3 seeds (single ROI, NO FOV CI)
    def c53_mean(src: str, model: str, proxy: str, band: int = 0) -> float:
        vals = []
        for p in c53_files:
            d = load_json(p)
            vals.append(np.mean([d["scores"][src][model][seed][proxy][band] for seed in range(3)]))
        return float(np.mean(vals))

    bsim_proxy_diff = {}
    for proxy in ["wiener", "fista"]:
        d_cl = c53_mean("classic", "Aniso", proxy) - c53_mean("classic", "Two", proxy)
        d_hf = c53_mean("hifi", "Aniso", proxy) - c53_mean("hifi", "Two", proxy)
        bsim_proxy_diff[proxy] = {
            "classic": d_cl,
            "hifi": d_hf,
            "interaction_hifi_minus_classic": d_hf - d_cl,
        }

    # Physical band grid-area coverage (mean across 8 files; identical geometry)
    cov_arr = np.asarray([load_json(p)["coverage"] for p in c53_sup_files], dtype=np.float64)
    # Order from c53_bsim/INDEX.md: [0.13-0.20, 0.13-0.20_reachable, HF15, HF22]
    cov_013_020 = float(cov_arr[:, 0].mean() * 100.0)
    cov_hf15 = float(cov_arr[:, 2].mean() * 100.0)
    cov_hf22 = float(cov_arr[:, 3].mean() * 100.0)

    # HiFi parameter adaptation sensitivity (Wiener proxy, HF15)
    hifi_sens = {}
    for m in ["Two", "Aniso", "C50"]:
        hifi_sens[m] = {
            "default_hifi": c53_mean("hifi", m, "wiener"),
            "adapted_hifi": c53_mean("adapted", m, "wiener"),
        }

    # Plot F1: 2 rows via GridSpec(2, 6)
    fig = plt.figure(figsize=(14.8, 9.4))
    gs = GridSpec(2, 6, figure=fig, hspace=0.42, wspace=0.55)
    ax_a = fig.add_subplot(gs[0, 0:3])
    ax_b = fig.add_subplot(gs[0, 3:6])
    ax_c = fig.add_subplot(gs[1, 0:2])
    ax_d = fig.add_subplot(gs[1, 2:4])
    ax_e = fig.add_subplot(gs[1, 4:6])

    # Panel (a): C20 absolute HF15
    style_stats_ax(
        ax_a,
        "(a) C20 MT absolute HF15 by carrier source",
        "n = 44 fields, 3-seed field mean; both rise, Two gains more",
        "HF15 band correlation",
    )
    x = np.arange(3)
    two_means = [float(c20_two[s].mean()) for s in sources]
    aniso_means = [float(c20_aniso[s].mean()) for s in sources]
    b1 = ax_a.bar(x - 0.18, two_means, width=0.36, alpha=0.90, color=BLUE, label="Two-stage")
    b2 = ax_a.bar(x + 0.18, aniso_means, width=0.36, alpha=0.90, color=ORANGE, label="Aniso")
    ax_a.bar_label(b1, fmt="%.4f", padding=3, fontsize=8.0)
    ax_a.bar_label(b2, fmt="%.4f", padding=3, fontsize=8.0)
    ax_a.set_xticks(x, src_labels)
    ax_a.set_ylim(0.0, 0.295)
    ax_a.legend(loc="upper left", ncol=2, fontsize=8.5, frameon=False)

    # Panel (b): C20 paired Aniso - Two and interaction
    style_stats_ax(
        ax_b,
        "(b) C20 MT paired contrast: Aniso − Two",
        "n = 44 fields, 10,000-boot unadjusted 95% CI",
        r"$\Delta$HF15 (Aniso − Two)",
        delta=True,
    )
    b_names = ["Classic", "Triad", "HiFi", "Interaction\n(HiFi − Classic)"]
    b_rows = [ci_diff_classic, ci_diff_triad, ci_diff_hifi, ci_interaction]
    for i, r in enumerate(b_rows):
        col = ci_color(r["ci_low"], r["ci_high"])
        val, lo, hi = r["mean"], r["ci_low"], r["ci_high"]
        ax_b.errorbar(
            i,
            val,
            yerr=[[val - lo], [hi - val]],
            fmt="o",
            color=col,
            elinewidth=2.2,
            capsize=5,
            markersize=7,
            zorder=3,
        )
        up = val >= 0
        ax_b.annotate(
            f"{val:+.4f}",
            (i, hi if up else lo),
            xytext=(0, 5 if up else -5),
            textcoords="offset points",
            ha="center",
            va="bottom" if up else "top",
            color=col,
            fontsize=8.5,
            fontweight="bold",
        )
    ax_b.set_xticks(range(len(b_names)), b_names)
    ax_b.set_xlim(-0.55, 3.55)
    ax_b.set_ylim(-0.125, 0.070)
    add_badge(
        ax_b,
        0.72,
        -0.095,
        f"Sign flip (Classic→HiFi):\n+ to −: {flip_pos_to_neg}/44  |  − to +: {flip_neg_to_pos}/44",
        fontsize=7.8,
    )

    # Panel (c): C53 B-SIM single ROI reversal across Wiener & FISTA
    style_stats_ax(
        ax_c,
        "(c) C53 B-SIM opposite interaction",
        "1 ROI (4×2 acq), no FOV CI; HF15 partial support (32.2%)",
        r"$\Delta$HF15 (Aniso − Two)",
        delta=True,
    )
    xc = np.arange(3)
    w_vals = [
        bsim_proxy_diff["wiener"]["classic"],
        bsim_proxy_diff["wiener"]["hifi"],
        bsim_proxy_diff["wiener"]["interaction_hifi_minus_classic"],
    ]
    f_vals = [
        bsim_proxy_diff["fista"]["classic"],
        bsim_proxy_diff["fista"]["hifi"],
        bsim_proxy_diff["fista"]["interaction_hifi_minus_classic"],
    ]
    bc1 = ax_c.bar(xc - 0.18, w_vals, width=0.36, alpha=0.90, color=BLUE, label="Wiener proxy")
    bc2 = ax_c.bar(xc + 0.18, f_vals, width=0.36, alpha=0.90, color=ORANGE, label="FISTA proxy")
    ax_c.bar_label(bc1, fmt="%+.4f", padding=3, fontsize=7.6)
    ax_c.bar_label(bc2, fmt="%+.4f", padding=3, fontsize=7.6)
    ax_c.set_xticks(xc, ["Classic", "Default\nHiFi", "HiFi −\nClassic"])
    ax_c.set_ylim(-0.027, 0.023)
    ax_c.legend(loc="lower right", fontsize=8.0, frameon=False)

    # Panel (d): C53 physical band grid-area coverage
    style_stats_ax(
        ax_d,
        "(d) C53 B-SIM nominal OTF grid coverage",
        "Grid-area fraction (NOT signal energy); NA 1.30, 680 nm",
        "Nominal support coverage (%)",
    )
    xd = np.arange(3)
    cov_vals = [cov_013_020, cov_hf15, cov_hf22]
    cov_cols = [BLUE, ORANGE, RED]
    bd = ax_d.bar(xd, cov_vals, width=0.55, alpha=0.88, color=cov_cols)
    ax_d.bar_label(bd, fmt="%.2f%%", padding=3, fontsize=8.3, fontweight="bold")
    ax_d.set_xticks(xd, ["0.13–0.20\ncyc/HR px", "HF15\n(0.15–0.30)", "HF22\n(0.22–0.34)"])
    ax_d.set_ylim(0.0, 118.0)

    # Panel (e): C53 HiFi parameter adaptation sensitivity
    style_stats_ax(
        ax_e,
        "(e) C53 HiFi parameter sensitivity",
        "1 ROI, Wiener proxy HF15; default vs NA 1.30/680 nm",
        "HF15 vs Wiener proxy",
        delta=True,
    )
    xe = np.arange(3)
    m_order = ["Two", "Aniso", "C50"]
    def_vals = [hifi_sens[m]["default_hifi"] for m in m_order]
    adp_vals = [hifi_sens[m]["adapted_hifi"] for m in m_order]
    be1 = ax_e.bar(xe - 0.18, def_vals, width=0.36, alpha=0.90, color=GRAY, label="Default HiFi")
    be2 = ax_e.bar(xe + 0.18, adp_vals, width=0.36, alpha=0.90, color=BLUE, label="Adapted HiFi")
    ax_e.bar_label(be1, fmt="%+.3f", padding=3, fontsize=7.6)
    ax_e.bar_label(be2, fmt="%+.3f", padding=3, fontsize=7.6)
    ax_e.set_xticks(xe, ["Two-stage", "Aniso", "C50"])
    ax_e.set_ylim(-0.042, 0.165)
    ax_e.legend(loc="upper left", fontsize=8.0, frameon=False)

    fig.suptitle(
        "F1: Carrier-Source Reversal on BioTISR C20 (44 Fields) and B-SIM Single-ROI Counterexample (C53)",
        fontsize=12.8,
        y=0.985,
    )
    fig.text(
        0.01,
        0.005,
        "Note: C20 intervals are unadjusted field-level 95% percentile bootstrap CIs (10,000 resamples, seed=42; 3 seeds averaged per field). "
        "C53 has 1 ROI (4 series × 2 timepoints); no field-of-view CI is shown.",
        fontsize=8.0,
        color="#333333",
    )

    out_path = OUT_FIG_DIR / "f1_source_switch_bsim_comparison.png"
    fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.10, hspace=0.48, wspace=0.65)
    export_fig(fig, out_path, use_tight=False)

    return {
        "figure": str(out_path.relative_to(ROOT).as_posix()),
        "sources": [
            "output/Task4/PI_sLSSIM/archive_records/c46_49_pilot/real/*.json (44 C20 fields)",
            "output/Task4/PI_sLSSIM/archive_records/c53_bsim/fields/*.json (8 acq, 1 ROI)",
            "output/Task4/PI_sLSSIM/archive_records/c53_bsim/support/*.json (8 acq, 1 ROI)",
        ],
        "panels": {
            "a_c20_abs_hf15": {
                "Two": {s: float(c20_two[s].mean()) for s in sources},
                "Aniso": {s: float(c20_aniso[s].mean()) for s in sources},
                "n_fields": 44,
            },
            "b_c20_aniso_minus_two": {
                "classic": ci_diff_classic,
                "triad": ci_diff_triad,
                "hifi": ci_diff_hifi,
                "interaction_hifi_minus_classic": ci_interaction,
                "flip_pos_to_neg": flip_pos_to_neg,
                "flip_neg_to_pos": flip_neg_to_pos,
            },
            "c_c53_bsim_proxy_reversal": {
                "unit": "single ROI (4 series x 2 timepoints, 3 seeds; no FOV CI)",
                "proxies": bsim_proxy_diff,
            },
            "d_c53_grid_coverage_pct": {
                "band_0.13_0.20": cov_013_020,
                "HF15": cov_hf15,
                "HF22": cov_hf22,
                "note": "nominal OTF grid-area fraction, not signal energy",
            },
            "e_c53_hifi_adaptation_wiener_hf15": hifi_sens,
        },
    }


# ---------------------------------------------------------------------------
# F2: Synthetic combined degradation (120 vs 45 photons, 6 arms, 16 fields)
# ---------------------------------------------------------------------------
def build_f2() -> dict[str, Any]:
    low_dir = ARCHIVE / "plan_c_R221" / "snr_low"
    vlow_dir = ARCHIVE / "plan_c_R221" / "snr_very_low"
    audit_path = ARCHIVE / "r221_revision_light" / "audit.json"
    audit = load_json(audit_path)

    low_files = sorted(low_dir.glob("*.json"))
    vlow_files = sorted(vlow_dir.glob("*.json"))
    assert len(low_files) == 16 and len(vlow_files) == 16

    arms_all = ["Two", "Full9", "Full_MW", "MW_no_hf", "Aniso", "C50"]
    arms_non_two = ["Full9", "Full_MW", "MW_no_hf", "Aniso", "C50"]
    # Metric indices: 0=PSNR, 1=SSIM, 2=Pearson, 3=HF15, 4=HF22, 5=WF-RSE
    data_120 = {m: [] for m in arms_all}
    data_45 = {m: [] for m in arms_all}
    structs = []

    for p120, p45 in zip(low_files, vlow_files):
        assert p120.name == p45.name
        d120 = load_json(p120)
        d45 = load_json(p45)
        structs.append("CCPs" if p120.name.startswith("CCPs") else "MT")
        for m in arms_all:
            data_120[m].append(d120["scores"]["original"][m])  # shape (3, 6)
            data_45[m].append(d45["scores"]["original"][m])

    structs_arr = np.asarray(structs)
    idx_ccp = structs_arr == "CCPs"
    idx_mt = structs_arr == "MT"
    assert int(idx_ccp.sum()) == 8 and int(idx_mt.sum()) == 8

    for m in arms_all:
        data_120[m] = np.asarray(data_120[m], dtype=np.float64)  # (16, 3, 6)
        data_45[m] = np.asarray(data_45[m], dtype=np.float64)

    # Two baseline change (45 - 120)
    two_120_psnr = data_120["Two"][:, :, 0].mean(axis=1)
    two_45_psnr = data_45["Two"][:, :, 0].mean(axis=1)
    ci_two_delta = boot_ci(two_45_psnr - two_120_psnr)

    # DiD D = (Model - Two)_45 - (Model - Two)_120, field-averaged over 3 paired seeds
    did_psnr = {}
    did_affine = {}
    did_hf15 = {}
    did_hf22 = {}

    def affine_score(arr: np.ndarray) -> np.ndarray:
        r = np.clip(arr[:, :, 2], -0.999999999, 0.999999999)
        return -10.0 * np.log10(1.0 - r * r)

    aff_two_120 = affine_score(data_120["Two"])
    aff_two_45 = affine_score(data_45["Two"])

    for m in arms_non_two:
        d_psnr_f = ((data_45[m][:, :, 0] - data_45["Two"][:, :, 0]) - (data_120[m][:, :, 0] - data_120["Two"][:, :, 0])).mean(axis=1)
        did_psnr[m] = {
            "pooled": boot_ci(d_psnr_f),
            "CCPs": boot_ci(d_psnr_f[idx_ccp]),
            "MT": boot_ci(d_psnr_f[idx_mt]),
        }

        aff_m_120 = affine_score(data_120[m])
        aff_m_45 = affine_score(data_45[m])
        d_aff_f = ((aff_m_45 - aff_two_45) - (aff_m_120 - aff_two_120)).mean(axis=1)
        did_affine[m] = boot_ci(d_aff_f)
        did_affine[m]["shrink_pct"] = float((1.0 - abs(did_affine[m]["mean"]) / abs(did_psnr[m]["pooled"]["mean"])) * 100.0)

        d_hf15_f = ((data_45[m][:, :, 3] - data_45["Two"][:, :, 3]) - (data_120[m][:, :, 3] - data_120["Two"][:, :, 3])).mean(axis=1)
        d_hf22_f = ((data_45[m][:, :, 4] - data_45["Two"][:, :, 4]) - (data_120[m][:, :, 4] - data_120["Two"][:, :, 4])).mean(axis=1)
        did_hf15[m] = boot_ci(d_hf15_f)
        did_hf22[m] = boot_ci(d_hf22_f)

    # Cross-check against audit.json
    max_audit_diff = 0.0
    for m in arms_all:
        a120 = audit["noise"][m]["pooled"]["absolute"][0][0]
        a45 = audit["noise"][m]["pooled"]["absolute"][1][0]
        max_audit_diff = max(
            max_audit_diff,
            abs(float(data_120[m][:, :, 0].mean()) - a120),
            abs(float(data_45[m][:, :, 0].mean()) - a45),
        )

    # Plot F2: 2x2
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.8))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # Panel (a): 6-arm absolute PSNR
    style_stats_ax(
        ax_a,
        "(a) Absolute PSNR under 120 vs 45 photons",
        "6 arms, n = 16 fields (3-seed mean); shared baseline Two Δ = −0.520 dB",
        "PSNR (dB)",
    )
    xa = np.arange(len(arms_all))
    v120 = [float(data_120[m][:, :, 0].mean()) for m in arms_all]
    v45 = [float(data_45[m][:, :, 0].mean()) for m in arms_all]
    ba1 = ax_a.bar(xa - 0.18, v120, width=0.36, alpha=0.90, color=BLUE, label="120 photons")
    ba2 = ax_a.bar(xa + 0.18, v45, width=0.36, alpha=0.90, color=ORANGE, label="45 photons")
    ax_a.bar_label(ba1, fmt="%.2f", padding=3, fontsize=7.6)
    ax_a.bar_label(ba2, fmt="%.2f", padding=3, fontsize=7.6)
    ax_a.set_xticks(xa, arms_all)
    ax_a.set_ylim(18.0, 34.2)
    ax_a.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=False)
    add_badge(
        ax_a,
        -0.35,
        32.4,
        f"Shared baseline Two: {v120[0]:.2f} → {v45[0]:.2f} dB (Δ = {ci_two_delta['mean']:+.3f} dB)",
        ha="left",
        fontsize=7.7,
    )

    # Panel (b): 5-arm DiD pooled & stratified (CCPs=8, MT=8)
    style_stats_ax(
        ax_b,
        "(b) Difference-in-differences D relative to Two",
        "D = (Model − Two)_45 − (Model − Two)_120; 10k-boot unadjusted 95% CI",
        "D in PSNR (dB)",
        delta=True,
    )
    xb = np.arange(len(arms_non_two))
    offsets = [-0.22, 0.0, 0.22]
    strata = [("pooled", "Pooled (n=16)", "o", RED), ("CCPs", "CCPs (n=8)", "s", BLUE), ("MT", "MT (n=8)", "^", ORANGE)]
    for (key, lbl, mk, col), off in zip(strata, offsets):
        vals = [did_psnr[m][key]["mean"] for m in arms_non_two]
        err_lo = [did_psnr[m][key]["mean"] - did_psnr[m][key]["ci_low"] for m in arms_non_two]
        err_hi = [did_psnr[m][key]["ci_high"] - did_psnr[m][key]["mean"] for m in arms_non_two]
        ax_b.errorbar(
            xb + off,
            vals,
            yerr=[err_lo, err_hi],
            fmt=mk,
            color=col,
            elinewidth=1.8,
            capsize=4,
            markersize=6.2,
            label=lbl,
            zorder=3,
        )
    # Annotate pooled values clearly above/below pooled error bar
    for i, m in enumerate(arms_non_two):
        r = did_psnr[m]["pooled"]
        ax_b.annotate(
            f"{r['mean']:+.2f}",
            (i - 0.22, r["ci_low"]),
            xytext=(0, -5),
            textcoords="offset points",
            ha="center",
            va="top",
            color=RED,
            fontsize=7.8,
            fontweight="bold",
        )
    ax_b.set_xticks(xb, arms_non_two)
    ax_b.set_xlim(-0.6, len(arms_non_two) - 0.4)
    ax_b.set_ylim(-5.9, 0.75)
    ax_b.legend(loc="lower left", ncol=3, fontsize=8.2, frameon=False)
    add_badge(ax_b, 2.0, 0.40, "All 5 arms: 16/16 negative fields (Full9 & Aniso retained)", fontsize=7.6)

    # Panel (c): Original scale vs GT-affine residual DiD
    style_stats_ax(
        ax_c,
        "(c) Original PSNR DiD vs GT-affine residual DiD",
        "−10 log10(1 − r²); reference-fitted scale diagnostic only (not deployable)",
        "DiD D (dB)",
        delta=True,
    )
    xc = np.arange(len(arms_non_two))
    orig_d = [did_psnr[m]["pooled"]["mean"] for m in arms_non_two]
    aff_d = [did_affine[m]["mean"] for m in arms_non_two]
    bc1 = ax_c.bar(xc - 0.18, orig_d, width=0.36, alpha=0.90, color=BLUE, label="Original PSNR D")
    bc2 = ax_c.bar(xc + 0.18, aff_d, width=0.36, alpha=0.90, color=ORANGE, label="GT-affine residual D")
    ax_c.bar_label(bc1, fmt="%+.2f", padding=3, fontsize=7.8)
    ax_c.bar_label(bc2, fmt="%+.2f", padding=3, fontsize=7.8)
    for i, m in enumerate(arms_non_two):
        sh = did_affine[m]["shrink_pct"]
        ax_c.text(i + 0.18, 0.12, f"−{sh:.0f}%", ha="center", va="bottom", fontsize=7.6, color="#333333", fontweight="bold")
    ax_c.set_xticks(xc, arms_non_two)
    ax_c.set_ylim(-4.3, 0.70)
    ax_c.legend(loc="lower left", ncol=2, fontsize=8.2, frameon=False)

    # Panel (d): High-frequency band DiD (HF15 & HF22)
    style_stats_ax(
        ax_d,
        "(d) High-frequency band DiD relative to Two",
        "D = (Model − Two)_45 − (Model − Two)_120; n = 16 fields, 10k-boot 95% CI",
        "DiD D in band correlation",
        delta=True,
    )
    xd = np.arange(len(arms_non_two))
    for off, (band_dict, lbl, mk, col) in [
        (-0.15, (did_hf15, "HF15 (0.15–0.30)", "o", BLUE)),
        (0.15, (did_hf22, "HF22 (0.22–0.34)", "s", ORANGE)),
    ]:
        vals = [band_dict[m]["mean"] for m in arms_non_two]
        err_lo = [band_dict[m]["mean"] - band_dict[m]["ci_low"] for m in arms_non_two]
        err_hi = [band_dict[m]["ci_high"] - band_dict[m]["mean"] for m in arms_non_two]
        ax_d.errorbar(
            xd + off,
            vals,
            yerr=[err_lo, err_hi],
            fmt=mk,
            color=col,
            elinewidth=1.8,
            capsize=4,
            markersize=6.2,
            label=lbl,
            zorder=3,
        )
        for i, m in enumerate(arms_non_two):
            r = band_dict[m]
            up = r["mean"] >= 0
            ax_d.annotate(
                f"{r['mean']:+.3f}",
                (i + off, r["ci_high"] if up else r["ci_low"]),
                xytext=(0, 4 if up else -4),
                textcoords="offset points",
                ha="center",
                va="bottom" if up else "top",
                color=col,
                fontsize=7.4,
                fontweight="bold",
            )
    ax_d.set_xticks(xd, arms_non_two)
    ax_d.set_xlim(-0.6, len(arms_non_two) - 0.4)
    ax_d.set_ylim(-0.088, 0.175)
    ax_d.legend(loc="upper right", ncol=2, fontsize=8.2, frameon=False)

    fig.suptitle(
        "F2: Combined Synthetic Degradation Protocol (120 vs 45 Photons, 6 Arms, 16 Fields)",
        fontsize=12.8,
        y=0.985,
    )
    fig.text(
        0.01,
        0.005,
        "Note: Combined protocol jointly varies photons (120→45), read noise (0.025→0.05), haze (0.04→0.08), and RNG stream. "
        "All 95% CIs are unadjusted field-level percentile bootstraps (10,000 resamples, seed=42).",
        fontsize=8.0,
        color="#333333",
    )

    out_path = OUT_FIG_DIR / "f2_synthetic_degradation_comparison.png"
    export_fig(fig, out_path)

    return {
        "figure": str(out_path.relative_to(ROOT).as_posix()),
        "sources": [
            "output/Task4/PI_sLSSIM/archive_records/plan_c_R221/snr_low/*.json (16 fields)",
            "output/Task4/PI_sLSSIM/archive_records/plan_c_R221/snr_very_low/*.json (16 fields)",
            "output/Task4/PI_sLSSIM/archive_records/r221_revision_light/audit.json (cross-check)",
        ],
        "audit_max_abs_diff_psnr": max_audit_diff,
        "panels": {
            "a_abs_psnr": {
                m: {"120": float(data_120[m][:, :, 0].mean()), "45": float(data_45[m][:, :, 0].mean())}
                for m in arms_all
            },
            "two_baseline_delta": ci_two_delta,
            "b_did_psnr_vs_two": did_psnr,
            "c_did_gt_affine": did_affine,
            "d_did_hf_bands": {"HF15": did_hf15, "HF22": did_hf22},
        },
    }


# ---------------------------------------------------------------------------
# F3: Training x inference interaction (C50 external 44 & C52 internal 34)
# ---------------------------------------------------------------------------
def build_f3() -> dict[str, Any]:
    # C50 external 3 seeds (44 C20 fields)
    seed_dirs = [
        ARCHIVE / "c50_classic_aniso" / "external",
        ARCHIVE / "c50_classic_aniso" / "s123" / "external",
        ARCHIVE / "c50_classic_aniso" / "s2026" / "external",
    ]
    names_ext = sorted(p.name for p in seed_dirs[0].glob("*.json"))
    assert len(names_ext) == 44

    ext_aniso_cl, ext_c50_cl = [], []
    ext_aniso_hf, ext_c50_hf = [], []
    for fname in names_ext:
        a_cl, c_cl, a_hf, c_hf = [], [], [], []
        for sdir in seed_dirs:
            d = load_json(sdir / fname)
            a_cl.append(d["classic"][0][0])
            c_cl.append(d["classic"][1][0])
            a_hf.append(d["hifi"][0][0])
            c_hf.append(d["hifi"][1][0])
        ext_aniso_cl.append(float(np.mean(a_cl)))
        ext_c50_cl.append(float(np.mean(c_cl)))
        ext_aniso_hf.append(float(np.mean(a_hf)))
        ext_c50_hf.append(float(np.mean(c_hf)))

    ext_aniso_cl = np.asarray(ext_aniso_cl)
    ext_c50_cl = np.asarray(ext_c50_cl)
    ext_aniso_hf = np.asarray(ext_aniso_hf)
    ext_c50_hf = np.asarray(ext_c50_hf)

    ext_diff_cl = ext_c50_cl - ext_aniso_cl
    ext_diff_hf = ext_c50_hf - ext_aniso_hf
    ext_inter = ext_diff_hf - ext_diff_cl

    ci_ext_cl = boot_ci(ext_diff_cl)
    ci_ext_hf = boot_ci(ext_diff_hf)
    ci_ext_inter = boot_ci(ext_inter)

    # C52 internal 34 fields (BioSR 4 structures)
    c52_dir = ARCHIVE / "c52_cross" / "fields"
    c52_files = sorted(c52_dir.glob("*.json"))
    assert len(c52_files) == 34

    int_aniso = {s: [] for s in ["classic", "triad", "hifi"]}
    int_c50 = {s: [] for s in ["classic", "triad", "hifi"]}
    int_struct = []
    for p in c52_files:
        d = load_json(p)
        prefix = p.name.split("_Cell_")[0]
        if prefix == "Microtubules":
            prefix = "MT"
        elif prefix == "Factin":
            prefix = "F-actin"
        int_struct.append(prefix)
        for s in ["classic", "triad", "hifi"]:
            # scores[s][0=Aniso, 1=C50][seed][0=PSNR]
            int_aniso[s].append(float(np.mean([d["scores"][s][0][seed][0] for seed in range(3)])))
            int_c50[s].append(float(np.mean([d["scores"][s][1][seed][0] for seed in range(3)])))

    int_struct_arr = np.asarray(int_struct)
    for s in ["classic", "triad", "hifi"]:
        int_aniso[s] = np.asarray(int_aniso[s])
        int_c50[s] = np.asarray(int_c50[s])

    int_diff = {s: boot_ci(int_c50[s] - int_aniso[s]) for s in ["classic", "triad", "hifi"]}
    int_inter_vec = (int_c50["classic"] - int_aniso["classic"]) - (int_c50["triad"] - int_aniso["triad"])
    int_inter_pooled = boot_ci(int_inter_vec)
    int_inter_by_struct = {}
    for st in ["CCPs", "ER", "F-actin", "MT"]:
        mask = int_struct_arr == st
        int_inter_by_struct[st] = boot_ci(int_inter_vec[mask])

    # Plot F3: 2x2 faceted, strictly NO shared y-axis across metrics
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.4))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # Panel (a): External C20 absolute HF15 (Classic / Triad [Not tested] / HiFi)
    style_stats_ax(
        ax_a,
        "(a) External C20 MT: absolute HF15",
        "n = 44 fields, 3-seed mean; C50 Triad not tested (no zero-fill)",
        "HF15 band correlation",
    )
    xa = np.arange(3)
    # Classic & HiFi have both; Triad only Aniso from C47 is not in C50 external, mark explicitly
    ba_aniso = ax_a.bar([0 - 0.18, 2 - 0.18], [float(ext_aniso_cl.mean()), float(ext_aniso_hf.mean())], width=0.36, alpha=0.90, color=BLUE, label="Aniso (triad-trained)")
    ba_c50 = ax_a.bar([0 + 0.18, 2 + 0.18], [float(ext_c50_cl.mean()), float(ext_c50_hf.mean())], width=0.36, alpha=0.90, color=ORANGE, label="C50 (classic-trained)")
    ax_a.bar_label(ba_aniso, fmt="%.4f", padding=3, fontsize=8.0)
    ax_a.bar_label(ba_c50, fmt="%.4f", padding=3, fontsize=8.0)
    add_badge(ax_a, 1.0, 0.10, "Triad:\nNot tested\n(no zero-fill)", fontsize=8.0)
    ax_a.set_xticks(xa, ["Classic", "Triad", "HiFi"])
    ax_a.set_xlim(-0.6, 2.6)
    ax_a.set_ylim(0.0, 0.245)
    ax_a.legend(loc="upper left", fontsize=8.3, frameon=False)

    # Panel (b): External C20 fixed-source (C50 - Aniso) & interaction
    style_stats_ax(
        ax_b,
        "(b) External C20 MT: C50 − Aniso & interaction",
        "HF15, n = 44 fields, 10k-boot unadjusted 95% CI (full minuend − subtrahend)",
        r"$\Delta$HF15",
        delta=True,
    )
    b_labels = [
        "Classic\n(C50 − Aniso)",
        "Triad\n(C50 − Aniso)",
        "HiFi\n(C50 − Aniso)",
        "Interaction:\n(C50−Aniso)_HiFi −\n(C50−Aniso)_Classic",
    ]
    for i, r in [(0, ci_ext_cl), (2, ci_ext_hf), (3, ci_ext_inter)]:
        col = ci_color(r["ci_low"], r["ci_high"])
        val, lo, hi = r["mean"], r["ci_low"], r["ci_high"]
        ax_b.errorbar(i, val, yerr=[[val - lo], [hi - val]], fmt="o", color=col, elinewidth=2.2, capsize=5, markersize=7, zorder=3)
        up = val >= 0
        ax_b.annotate(
            f"{val:+.4f}",
            (i, hi if up else lo),
            xytext=(0, 5 if up else -5),
            textcoords="offset points",
            ha="center",
            va="bottom" if up else "top",
            color=col,
            fontsize=8.4,
            fontweight="bold",
        )
    add_badge(ax_b, 1.0, 0.008, "Not tested", fontsize=8.0)
    ax_b.set_xticks(range(4), b_labels)
    ax_b.set_xlim(-0.55, 3.65)
    ax_b.set_ylim(-0.045, 0.048)

    # Panel (c): Internal BioSR 34 fields absolute PSNR by source
    style_stats_ax(
        ax_c,
        "(c) Internal BioSR: absolute PSNR by source",
        "n = 34 fields, 3-seed mean; fixed-source C50 − Aniso annotated",
        "PSNR (dB)",
    )
    xc = np.arange(3)
    src_keys = ["classic", "triad", "hifi"]
    an_vals = [float(int_aniso[s].mean()) for s in src_keys]
    c5_vals = [float(int_c50[s].mean()) for s in src_keys]
    bc1 = ax_c.bar(xc - 0.18, an_vals, width=0.36, alpha=0.90, color=BLUE, label="Aniso (triad-trained)")
    bc2 = ax_c.bar(xc + 0.18, c5_vals, width=0.36, alpha=0.90, color=ORANGE, label="C50 (classic-trained)")
    ax_c.bar_label(bc1, fmt="%.2f", padding=2, fontsize=7.9)
    ax_c.bar_label(bc2, fmt="%.2f", padding=2, fontsize=7.9)
    for i, s in enumerate(src_keys):
        d_s = int_diff[s]["mean"]
        add_badge(ax_c, i, max(an_vals[i], c5_vals[i]) + 0.25, f"C50 − Aniso:\n{d_s:+.3f} dB", fontsize=7.5)
    ax_c.set_xticks(xc, ["Classic", "Triad", "HiFi"])
    ax_c.set_ylim(31.0, 33.15)
    ax_c.legend(loc="upper left", ncol=2, fontsize=8.3, frameon=False)

    # Panel (d): Internal BioSR interaction (Classic - Triad) pooled + 4 structures
    style_stats_ax(
        ax_d,
        "(d) Internal BioSR: train × infer interaction",
        "(C50 − Aniso)_Classic − (C50 − Aniso)_Triad; 10k-boot unadjusted 95% CI",
        r"Interaction $\Delta$PSNR (dB)",
        delta=True,
    )
    d_names = ["Pooled\n(n=34)", "CCPs\n(n=8)", "ER\n(n=10)", "F-actin\n(n=8)", "MT\n(n=8)"]
    d_rows = [
        int_inter_pooled,
        int_inter_by_struct["CCPs"],
        int_inter_by_struct["ER"],
        int_inter_by_struct["F-actin"],
        int_inter_by_struct["MT"],
    ]
    for i, r in enumerate(d_rows):
        col = ci_color(r["ci_low"], r["ci_high"])
        val, lo, hi = r["mean"], r["ci_low"], r["ci_high"]
        ax_d.errorbar(i, val, yerr=[[val - lo], [hi - val]], fmt="o", color=col, elinewidth=2.2, capsize=5, markersize=7, zorder=3)
        up = val >= 0
        ax_d.annotate(
            f"{val:+.3f}",
            (i, hi if up else lo),
            xytext=(0, 5 if up else -5),
            textcoords="offset points",
            ha="center",
            va="bottom" if up else "top",
            color=col,
            fontsize=8.3,
            fontweight="bold",
        )
    ax_d.set_xticks(range(len(d_names)), d_names)
    ax_d.set_xlim(-0.55, 4.55)
    ax_d.set_ylim(-0.28, 0.80)

    fig.suptitle(
        "F3: Training × Inference Carrier-Source Interaction (External C20 HF15 vs Internal BioSR PSNR)",
        fontsize=12.8,
        y=0.985,
    )
    fig.text(
        0.01,
        0.005,
        "Note: External HF15 (top) and internal PSNR dB (bottom) are strictly faceted with separate y-axes. "
        "All 95% CIs are unadjusted field-level percentile bootstraps (10,000 resamples, seed=42; no family-wide correction).",
        fontsize=8.0,
        color="#333333",
    )

    out_path = OUT_FIG_DIR / "f3_train_infer_interaction_comparison.png"
    export_fig(fig, out_path)

    return {
        "figure": str(out_path.relative_to(ROOT).as_posix()),
        "sources": [
            "output/Task4/PI_sLSSIM/archive_records/c50_classic_aniso/{external,s123/external,s2026/external}/*.json (44 fields x 3 seeds)",
            "output/Task4/PI_sLSSIM/archive_records/c52_cross/fields/*.json (34 fields x 3 seeds)",
        ],
        "panels": {
            "a_external_c20_abs_hf15": {
                "classic": {"Aniso": float(ext_aniso_cl.mean()), "C50": float(ext_c50_cl.mean())},
                "triad": "Not tested",
                "hifi": {"Aniso": float(ext_aniso_hf.mean()), "C50": float(ext_c50_hf.mean())},
            },
            "b_external_c20_c50_minus_aniso": {
                "classic": ci_ext_cl,
                "triad": "Not tested",
                "hifi": ci_ext_hf,
                "interaction_hifi_minus_classic": ci_ext_inter,
            },
            "c_internal_biosr_abs_psnr": {
                s: {
                    "Aniso": float(int_aniso[s].mean()),
                    "C50": float(int_c50[s].mean()),
                    "C50_minus_Aniso": int_diff[s],
                }
                for s in src_keys
            },
            "d_internal_biosr_interaction_classic_minus_triad": {
                "pooled": int_inter_pooled,
                "by_structure": int_inter_by_struct,
            },
        },
    }


# ---------------------------------------------------------------------------
# F4: Local single-axis perturbation scan (18 configs, 900/0.8, 5 arms)
# ---------------------------------------------------------------------------
def build_f4() -> dict[str, Any]:
    resp_dir = ARCHIVE / "plan_c_R221" / "response"
    c54_dir = ARCHIVE / "c54_response" / "fields"
    resp_files = sorted(resp_dir.glob("*.json"))
    assert len(resp_files) == 18

    models = ["Two", "Aniso", "C50", "Full_MW", "MW_no_hf"]
    # Verify exact match with c54_response/fields/*_900_8.json for Two, Aniso, C50
    max_c54_diff = 0.0
    # Store per-config (18,) 3-seed mean cosine for each (kind, val, model)
    by_setting: dict[tuple[str, float], dict[str, list[float]]] = {}
    for p in resp_files:
        d = load_json(p)
        j = int(d["j"])
        d_c54 = load_json(c54_dir / f"{j:02d}_900_8.json")
        for r_new, r_old in zip(d["rows"], d_c54["rows"]):
            key = (str(r_new["kind"]), float(r_new["value"]))
            if key not in by_setting:
                by_setting[key] = {m: [] for m in models}
            for m in models:
                val_m = float(np.mean([r_new["scores"][m][s]["cosine"] for s in range(3)]))
                by_setting[key][m].append(val_m)
                if m in ("Two", "Aniso", "C50"):
                    val_old = float(np.mean([r_old["scores"][m][s]["cosine"] for s in range(3)]))
                    max_c54_diff = max(max_c54_diff, abs(val_m - val_old))

    # Convert to numpy arrays
    for key in by_setting:
        for m in models:
            by_setting[key][m] = np.asarray(by_setting[key][m], dtype=np.float64)

    base_key = ("base", 0.0)
    perturb_specs = [
        ("radius", "Radius perturbation (%)", [-4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0], -4.0, 4.0, "−4%", "+4%", "|±4%| avg"),
        ("angle", "Angle perturbation (deg)", [-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0], -2.0, 2.0, "−2°", "+2°", "|±2°| avg"),
        ("phase", "Initial phase perturbation (rad)", [-1.0, -0.5, -0.25, -0.125, 0.0, 0.125, 0.25, 0.5, 1.0], -1.0, 1.0, "−1 rad", "+1 rad", "|±1| avg"),
    ]

    model_styles = {
        "Two": (GRAY, "--", "s", "Two-stage"),
        "Aniso": (BLUE, "-", "o", "Aniso"),
        "C50": (ORANGE, "-", "D", "C50"),
        "Full_MW": (GREEN, "-.", "^", "Full_MW (900/0.8 only)"),
        "MW_no_hf": (PURPLE, ":", "v", "MW_no_hf (900/0.8 only)"),
    }

    fig, axes = plt.subplots(2, 3, figsize=(15.4, 9.4))

    # Top row: signed curves across all 5 arms (shared y-axis)
    curves_meta = {}
    for col_i, (kind, xlabel, xs, neg_e, pos_e, neg_lbl, pos_lbl, avg_lbl) in enumerate(perturb_specs):
        ax = axes[0, col_i]
        panel_tag = ["(a)", "(b)", "(c)"][col_i]
        style_stats_ax(
            ax,
            f"{panel_tag} Signed response: {kind}",
            "900 photons, m = 0.8; 18 configs, 3-seed mean",
            "Paired cosine score" if col_i == 0 else "",
            delta=True,
            xtick_size=9.0,
            ytick_size=9.0,
        )
        curves_meta[kind] = {}
        for m in models:
            col_c, ls, mk, lbl = model_styles[m]
            ys = []
            for xv in xs:
                k_use = base_key if xv == 0.0 else (kind, xv)
                ys.append(float(by_setting[k_use][m].mean()))
            curves_meta[kind][m] = {str(xv): yv for xv, yv in zip(xs, ys)}
            ax.plot(xs, ys, color=col_c, linestyle=ls, marker=mk, linewidth=1.8, markersize=5.2, label=lbl, zorder=3)
        ax.axvline(0.0, color="#999999", linestyle=":", linewidth=0.9, zorder=1)
        ax.set_xlabel(xlabel, fontsize=9.2)
        ax.set_ylim(-0.095, 0.295)
        ax.set_xticks([neg_e, neg_e / 2.0, 0.0, pos_e / 2.0, pos_e])

    # Shared legend above top row (avoids occluding any curve/error bar)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=5,
        fontsize=8.8,
        frameon=False,
    )

    # Bottom row: C50 - Aniso at 0, negative end, positive end, and |end| symmetric average
    contrast_meta = {}
    for col_i, (kind, _, _, neg_e, pos_e, neg_lbl, pos_lbl, avg_lbl) in enumerate(perturb_specs):
        ax = axes[1, col_i]
        panel_tag = ["(d)", "(e)", "(f)"][col_i]
        style_stats_ax(
            ax,
            f"{panel_tag} C50 − Aniso endpoints: {kind}",
            "18 configs, 10k-boot unadjusted 95% CI (signed vs |end| avg)",
            r"$\Delta$Cosine (C50 − Aniso)" if col_i == 0 else "",
            delta=True,
            xtick_size=8.8,
            ytick_size=9.0,
        )
        v_zero = by_setting[base_key]["C50"] - by_setting[base_key]["Aniso"]
        v_neg = by_setting[(kind, neg_e)]["C50"] - by_setting[(kind, neg_e)]["Aniso"]
        v_pos = by_setting[(kind, pos_e)]["C50"] - by_setting[(kind, pos_e)]["Aniso"]
        v_avg = 0.5 * (v_neg + v_pos)

        rows = [
            ("Zero", boot_ci(v_zero)),
            (neg_lbl, boot_ci(v_neg)),
            (pos_lbl, boot_ci(v_pos)),
            (avg_lbl, boot_ci(v_avg)),
        ]
        contrast_meta[kind] = {name: r for name, r in rows}

        for i, (name, r) in enumerate(rows):
            col_c = ci_color(r["ci_low"], r["ci_high"])
            val, lo, hi = r["mean"], r["ci_low"], r["ci_high"]
            ax.errorbar(
                i,
                val,
                yerr=[[val - lo], [hi - val]],
                fmt="o",
                color=col_c,
                elinewidth=2.1,
                capsize=5,
                markersize=6.8,
                zorder=3,
            )
            up = val >= 0
            ax.annotate(
                f"{val:+.4f}",
                (i, hi if up else lo),
                xytext=(0, 5 if up else -5),
                textcoords="offset points",
                ha="center",
                va="bottom" if up else "top",
                color=col_c,
                fontsize=8.2,
                fontweight="bold",
            )
        ax.set_xticks(range(4), [r[0] for r in rows])
        ax.set_xlim(-0.55, 3.55)
        ax.set_ylim(-0.130, 0.225)
        if kind == "phase":
            add_badge(ax, 1.5, -0.104, "Asymmetry: −1 rad flips negative (−0.0181) vs +1 rad (+0.1109)", fontsize=7.5)

    fig.suptitle(
        "F4: Local Single-Axis Perturbation Scan (18 Configs, 900 Photons / m = 0.8; MW Arms 900/0.8 Only)",
        fontsize=12.8,
        y=0.985,
    )
    fig.text(
        0.01,
        0.005,
        "Note: Radius/angle perturbations trigger phase & weight re-estimation; phase perturbation is added after estimation. "
        "Bottom panels show unadjusted 95% percentile bootstrap CIs (10,000 resamples, seed=42, n = 18 configs).",
        fontsize=8.0,
        color="#333333",
    )

    out_path = OUT_FIG_DIR / "f4_local_perturbation_scan_comparison.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.tight_layout(rect=(0.0, 0.025, 1.0, 0.915))
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    finally:
        plt.close(fig)

    return {
        "figure": str(out_path.relative_to(ROOT).as_posix()),
        "sources": [
            "output/Task4/PI_sLSSIM/archive_records/plan_c_R221/response/*.json (18 configs, 900/0.8, 5 arms)",
            "output/Task4/PI_sLSSIM/archive_records/c54_response/fields/*_900_8.json (cross-check for Two/Aniso/C50)",
        ],
        "c54_cross_check_max_abs_diff": max_c54_diff,
        "panels": {
            "top_signed_curves": curves_meta,
            "bottom_c50_minus_aniso_endpoints": contrast_meta,
        },
    }


def main() -> None:
    setup_style()
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_META_DIR.mkdir(parents=True, exist_ok=True)

    f1 = build_f1()
    f2 = build_f2()
    f3 = build_f3()
    f4 = build_f4()

    mapping = {
        "generated_by": "Task4/PI_sLSSIM/r221_role_f_figures.py",
        "bootstrap_config": {"n_boot": BOOT_N, "seed": BOOT_SEED, "type": "unadjusted 95% percentile"},
        "figures": {"F1": f1, "F2": f2, "F3": f3, "F4": f4},
    }
    mapping_path = OUT_META_DIR / "figure_data_mapping.json"
    mapping_path.write_text(json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved figures to: {OUT_FIG_DIR}")
    print(f"Saved mapping to: {mapping_path}")
    print(f"F2 audit max abs diff (PSNR): {f2['audit_max_abs_diff_psnr']:.3e}")
    print(f"F4 C54 cross-check max abs diff: {f4['c54_cross_check_max_abs_diff']:.3e}")


if __name__ == "__main__":
    main()
