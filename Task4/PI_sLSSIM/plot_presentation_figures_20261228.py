"""Generate 7 presentation figures (P1-P7) and 4 workflow diagrams (S1-S4)
for the frozen SIM presentation brief (report/2026-12-28_SIM_presentation_brief_v2.md).

Strict compliance with report/SIM_Figure_Style_Guide.md:
- English labels, DejaVu Sans, pure white background, black axes edges.
- Two-line panel titles, 200 dpi for schematics/statistics, 150 dpi for microscopy composites.
- Unified color scales within each microscopy group, no generative AI images, read-only inference.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
import numpy as np
import tifffile
import torch

# Dynamic PROJECT_ROOT resolution
SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPT_PATH.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_PATH.parent))

OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "presentation_figures"
ARCH_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records"
DB_PATH = PROJECT_ROOT / "db" / "sim_experiments.db"

# Style guide global defaults
plt.rcdefaults()
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": "black",
    "axes.axisbelow": True,
    "pdf.fonttype": 42,
})

BLUE, ORANGE, GREEN, RED, GRAY, PURPLE = (
    "#4C72B0", "#DD8452", "#2CA02C", "#D62728", "#7F7F7F", "#9467BD"
)


def export_fig(fig: plt.Figure, filename: str, *, microscopy: bool = False) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / filename
    try:
        fig.tight_layout()
        fig.savefig(out_path, dpi=150 if microscopy else 200, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_path


def draw_box(ax, x, y, w, h, text, *, fc="#F7F9FC", ec="#2C3E50", lw=1.4,
             fontsize=8.5, fontweight="normal", text_color="#111111"):
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight, color=text_color, zorder=4)
    return box


def draw_arrow(ax, x0, y0, x1, y1, *, color="#333333", lw=1.5, ls="-", label=None,
               label_offset=(0, 0.03), label_color="#333333", fontsize=7.8):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13,
        linewidth=lw, linestyle=ls, color=color, zorder=2
    )
    ax.add_patch(arr)
    if label:
        mx, my = (x0 + x1) / 2 + label_offset[0], (y0 + y1) / 2 + label_offset[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=fontsize,
                color=label_color, fontweight="bold", zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def normalize_p996(img: np.ndarray, vmax: float | None = None) -> tuple[np.ndarray, float]:
    if vmax is None:
        vmax = float(np.percentile(img, 99.6))
        if vmax <= 1e-8:
            vmax = float(np.max(img)) or 1.0
    return np.clip(img / vmax, 0.0, 1.0), vmax


# =============================================================================
# P1: 4-step SIM optics schematic (200 dpi)
# =============================================================================
def make_p1_sim_optics_schematic(meta: dict) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(14.0, 3.8))

    # Panel 1: Sample + 3 phase-shifted fringes
    ax = axes[0]
    y, x = np.mgrid[-1:1:200j, -1:1:200j]
    # Fringe orientation = 60 deg from x-axis => k vector = -30 deg (perpendicular)
    theta_k = np.deg2rad(30)
    kx, ky = np.cos(theta_k), np.sin(theta_k)
    fringes = 0.5 + 0.5 * np.cos(2 * np.pi * 3.0 * (kx * x + ky * y))
    # Overlay subtle sample ring
    sample = np.exp(-((np.hypot(x, y) - 0.45) / 0.08) ** 2)
    img = 0.55 * fringes + 0.45 * sample
    ax.imshow(img, extent=[-1, 1, -1, 1], cmap="magma", vmin=0, vmax=1, origin="lower")
    # Fringe orientation line (perpendicular to k)
    fx, fy = -ky, kx
    ax.plot([-0.65 * fx, 0.65 * fx], [-0.65 * fy, 0.65 * fy], color="#00E5FF", lw=2.2, ls="--")
    ax.text(-0.52, 0.72, "Fringe orientation", color="#00E5FF", fontsize=8.0, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.65))
    # Carrier vector k (perpendicular to fringe orientation)
    ax.annotate("", xy=(0.65 * kx, 0.65 * ky), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#FFEB3B", lw=2.4))
    ax.annotate("", xy=(-0.65 * kx, -0.65 * ky), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#FFEB3B", lw=2.4))
    ax.text(0.28, -0.78, "Carrier vector $\\pm\\mathbf{k}$\n(perp. to fringes)", color="#FFEB3B",
            fontsize=7.8, fontweight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.65))
    ax.text(-0.92, -0.90, "3 phases: 0, 2$\\pi$/3, 4$\\pi$/3", color="white", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.65))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("(a) Structured illumination\n(Sample $\\times$ 3 phase-shifted fringes)", fontsize=9.8, pad=10)

    # Panel 2: Passband with overlapping 0th and +/-1st orders
    ax = axes[1]
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)
    ax.set_aspect("equal")
    ax.axhline(0, color="#CCCCCC", lw=0.8, ls=":")
    ax.axvline(0, color="#CCCCCC", lw=0.8, ls=":")
    # Widefield OTF passband containing overlapping 0, +1, -1 orders
    ax.add_patch(Circle((0, 0), 1.0, fc=BLUE, ec=BLUE, alpha=0.22, lw=2.0, label="0th order"))
    ax.add_patch(Circle((0.12, 0.07), 0.92, fc="none", ec=ORANGE, lw=1.8, ls="--", label="+1st (overlapping)"))
    ax.add_patch(Circle((-0.12, -0.07), 0.92, fc="none", ec=GREEN, lw=1.8, ls="-.", label="-1st (overlapping)"))
    ax.text(0, 0, "0th + ($\\pm$1st)\noverlapping\nin OTF passband", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#222222")
    ax.text(0, -1.65, "3-phase separation disentangles\noverlapping 0, +1, -1 orders\n($\\pm$1st are NOT pure high-freq)",
            ha="center", va="center", fontsize=7.6, color="#333333")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="upper center", fontsize=7.0, frameon=False, ncol=1)
    ax.set_title("(b) Passband mixing & separation\n(0th and overlapping $\\pm$1st orders)", fontsize=9.8, pad=10)

    # Panel 3: Frequency shift along +/-k
    ax = axes[2]
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)
    ax.set_aspect("equal")
    ax.axhline(0, color="#CCCCCC", lw=0.8, ls=":")
    ax.axvline(0, color="#CCCCCC", lw=0.8, ls=":")
    k_len = 0.95
    dkx, dky = k_len * kx, k_len * ky
    ax.add_patch(Circle((0, 0), 1.0, fc=BLUE, ec=BLUE, alpha=0.18, lw=1.8))
    ax.add_patch(Circle((dkx, dky), 1.0, fc=ORANGE, ec=ORANGE, alpha=0.20, lw=1.8))
    ax.add_patch(Circle((-dkx, -dky), 1.0, fc=GREEN, ec=GREEN, alpha=0.20, lw=1.8))
    ax.annotate("", xy=(dkx, dky), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.2))
    ax.annotate("", xy=(-dkx, -dky), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.2))
    ax.text(dkx + 0.12, dky + 0.22, "+1st (+$\\mathbf{k}$)", color=ORANGE, fontsize=8.2, fontweight="bold", ha="center")
    ax.text(-dkx - 0.12, -dky - 0.25, "-1st (-$\\mathbf{k}$)", color=GREEN, fontsize=8.2, fontweight="bold", ha="center")
    ax.text(0, -1.78, "Shift along $\\pm\\mathbf{k}$ (perp. to fringes)\nrestores sidebands to true position",
            ha="center", va="center", fontsize=7.6, color="#333333")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("(c) Carrier-guided shift\n(Shift $\\pm$1st orders along $\\pm\\mathbf{k}$)", fontsize=9.8, pad=10)

    # Panel 4: 3-orientation petal synthesis
    ax = axes[3]
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)
    ax.set_aspect("equal")
    ax.axhline(0, color="#CCCCCC", lw=0.8, ls=":")
    ax.axvline(0, color="#CCCCCC", lw=0.8, ls=":")
    # Ideal 2x WF reference dashed circle
    ax.add_patch(Circle((0, 0), 1.95, fc="none", ec=GRAY, lw=1.2, ls=":"))
    colors_3 = [ORANGE, GREEN, PURPLE]
    for idx, deg in enumerate([30, 90, 150]):
        rad = np.deg2rad(deg)
        cx, cy = k_len * np.cos(rad), k_len * np.sin(rad)
        ax.add_patch(Circle((cx, cy), 1.0, fc=colors_3[idx], ec=colors_3[idx], alpha=0.14, lw=1.4))
        ax.add_patch(Circle((-cx, -cy), 1.0, fc=colors_3[idx], ec=colors_3[idx], alpha=0.14, lw=1.4))
    ax.add_patch(Circle((0, 0), 1.0, fc=BLUE, ec=BLUE, alpha=0.22, lw=1.8))
    ax.text(0, 0, "WF\nOTF", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1A3A6E")
    ax.text(0, -1.75, "Ideal linear SIM: cutoff approaches\n~2$\\times$ WF along 3 carrier axes",
            ha="center", va="center", fontsize=7.5, color="#333333")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("(d) 3-orientation synthesis\n(Petal-like extended Fourier support)", fontsize=9.8, pad=10)

    fig.suptitle("Linear 2D-SIM Optical Principle: Phase Separation & Carrier-Guided Frequency Shift",
                 fontsize=12.8, fontweight="bold", y=0.995)
    export_fig(fig, "p1_sim_optics_schematic.png", microscopy=False)
    meta["p1_sim_optics_schematic.png"] = {
        "dpi": 200,
        "source": "Analytical 2D-SIM optical schematic (ideal 3-orientation x 3-phase linear SIM)",
        "selection_rule": "N/A (schematic)",
        "color_scale": "Panel (a): magma [0, 1]; Panels (b)-(d): vector Fourier support",
        "crop": "N/A",
    }


# =============================================================================
# P2: Full9 | DC3 | GT on BioSR 16-FOV val (150 dpi)
# =============================================================================
def make_p2_full9_dc3_gt(meta: dict) -> None:
    from Task4.PI_sLSSIM.pi_slssim_model import (
        PIDLsLSSIM_RCAN,
        build_pi_slssim_input,
        infer_tiled_raised_cosine,
        load_grayscale_2d,
        load_raw_sim_stack,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sample_name = "Microtubules_Cell_052_level_04.tif"
    raw_path = PROJECT_ROOT / "datasets" / "Task4" / "val" / "raw" / sample_name
    gt_path = PROJECT_ROOT / "datasets" / "Task4" / "val" / "gt" / sample_name

    raw_stack = load_raw_sim_stack(raw_path, expected_frames=9)
    gt = load_grayscale_2d(gt_path)
    h_gt, w_gt = gt.shape[-2], gt.shape[-1]
    if raw_stack.shape[-2:] != (h_gt, w_gt):
        raw_t = torch.from_numpy(raw_stack).unsqueeze(0)
        raw_stack = torch.nn.functional.interpolate(
            raw_t, size=(h_gt, w_gt), mode="bicubic", align_corners=False
        ).squeeze(0).numpy().astype(np.float32)

    # DC3 stack: average each orientation's 3 frames, repeat 3x
    dc3_stack = raw_stack.reshape(3, 3, h_gt, w_gt).mean(axis=1, keepdims=True)
    dc3_stack = np.repeat(dc3_stack, 3, axis=1).reshape(9, h_gt, w_gt)

    def run_ckpt(ckpt_rel: str, stack_np: np.ndarray) -> np.ndarray:
        ckpt = torch.load(PROJECT_ROOT / ckpt_rel, map_location="cpu", weights_only=True)
        sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        psf_sigma = float(ckpt.get("psf_sigma", 2.0))
        model = PIDLsLSSIM_RCAN(
            in_channels=int(ckpt.get("in_channels", 10)),
            out_channels=1,
            features=int(ckpt.get("features", 64)),
            num_groups=int(ckpt.get("num_groups", 5)),
            num_rcab=int(ckpt.get("num_rcab", 6)),
            proximal_steps=int(ckpt.get("proximal_steps", 0)),
            psf_sigma_px=psf_sigma,
        ).to(device).eval()
        model.load_state_dict(sd, strict=True)
        pred = infer_tiled_raised_cosine(
            model, stack_np, device=device, psf_sigma_px=psf_sigma,
            input_mode="full9", tile_size=256, overlap=32
        )
        return np.clip(pred, 0.0, 1.0)

    pred_full9 = run_ckpt("model/Task4/PI_sLSSIM/pi_slssim_matched_l1_s42_20261219_144431.pth", raw_stack)
    pred_dc3 = run_ckpt("model/Task4/PI_sLSSIM/pi_slssim_c23_dc3_s42_20261222_094835.pth", dc3_stack)

    # Read exact logged PSNR from DB (read-only)
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    cur = conn.cursor()
    psnr_f9 = cur.execute(
        "SELECT model_psnr FROM sim_metrics WHERE run_id=17 AND eval_split='val' AND sample_name=?",
        (sample_name,)
    ).fetchone()[0]
    psnr_dc3 = cur.execute(
        "SELECT model_psnr FROM sim_metrics WHERE run_id=122 AND eval_split='val' AND sample_name=?",
        (sample_name,)
    ).fetchone()[0]
    conn.close()

    # Unified color scale: p99.6 of GT
    vmax = float(np.percentile(gt, 99.6))
    y0, x0, crop_sz = 380, 420, 180

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.6))
    panels = [
        (pred_full9, f"Full9 (9-frame RCAN, s42)\nFOV: {psnr_f9:.3f} dB | 16-FOV 3-seed: 30.930 dB"),
        (pred_dc3, f"DC3 (3-dir mean RCAN, s42)\nFOV: {psnr_dc3:.3f} dB | 16-FOV 3-seed: 30.910 dB"),
        (gt, f"GT Reference ({sample_name.replace('.tif', '')})\nShared magma scale [0, {vmax:.3f}] (GT p99.6)"),
    ]
    for col, (img, title) in enumerate(panels):
        ax_top = axes[0, col]
        ax_top.imshow(img, cmap="magma", vmin=0.0, vmax=vmax)
        ax_top.add_patch(Rectangle((x0, y0), crop_sz, crop_sz, fill=False, ec="#00E5FF", lw=1.6))
        ax_top.axis("off")
        ax_top.set_title(title, fontsize=9.8, fontweight="bold", pad=8)

        ax_bot = axes[1, col]
        ax_bot.imshow(img[y0:y0 + crop_sz, x0:x0 + crop_sz], cmap="magma", vmin=0.0, vmax=vmax)
        ax_bot.axis("off")
        zoom = h_gt / crop_sz
        ax_bot.set_title(f"Zoomed ROI ({zoom:.1f}$\\times$, y={y0}:{y0+crop_sz}, x={x0}:{x0+crop_sz})\n(Identical intensity scale)",
                         fontsize=9.2, fontweight="bold", pad=6)

    fig.suptitle("BioSR Validation (16 FOVs): Full9 vs DC3 Reconstruction (Mean $\\Delta$PSNR = +0.020 dB)",
                 fontsize=12.8, fontweight="bold", y=0.995)
    export_fig(fig, "p2_full9_dc3_gt_comparison.png", microscopy=True)
    meta["p2_full9_dc3_gt_comparison.png"] = {
        "dpi": 150,
        "source": f"BioSR val {sample_name}; Full9 Run 17 (s42) vs DC3 Run 122 (s42); 16-FOV 3-seed means 30.930 vs 30.910 dB",
        "selection_rule": "Representative FOV minimizing abs(PSNR_Full9 - mean_Full9) + abs(PSNR_DC3 - mean_DC3) across 16 BioSR val fields",
        "color_scale": f"Unified magma [0.0, {vmax:.4f}] (GT p99.6)",
        "crop": f"Full {h_gt}x{w_gt}; ROI y={y0}:{y0+crop_sz}, x={x0}:{x0+crop_sz} ({h_gt/crop_sz:.1f}x zoom)",
    }


# =============================================================================
# P3: DC matching before vs after (150 dpi)
# =============================================================================
def make_p3_dc_matching(meta: dict) -> None:
    from Task4.PI_sLSSIM.c33_oe import c

    otf = c.build_sim_otf(256)
    a_raw, b_raw, _, _ = c.make_family_a_oob_pair(0)
    phases = np.array([0.0, 2 * np.pi / 3, 4 * np.pi / 3])
    rng = np.random.default_rng(42)

    # Before matching (noiseless forward)
    (_, ca0), (_, cb0) = [c.forward_sim_stack(z, otf, phases, photons=900.0, rng=rng) for z in (a_raw, b_raw)]
    dc_a0, dc_b0 = ca0.mean(1)[0], cb0.mean(1)[0]
    diff0 = np.abs(dc_a0 - dc_b0)
    dc0 = (ca0 - cb0).mean(1)
    ac0 = ca0 - cb0 - dc0[:, None]
    ratio0 = float(np.linalg.norm(dc0) / np.linalg.norm(ac0))

    # After matching (OTF positive-support differential projection)
    delta = np.fft.ifft2(np.fft.fft2(a_raw - b_raw) * (otf > 0)).real
    a_m, b_m = a_raw - delta / 2, b_raw + delta / 2
    base = max(0.0, -a_m.min(), -b_m.min())
    a_m, b_m = a_m + base, b_m + base
    (_, ca1), (_, cb1) = [c.forward_sim_stack(z, otf, phases, photons=900.0, rng=rng) for z in (a_m, b_m)]
    dc_a1, dc_b1 = ca1.mean(1)[0], cb1.mean(1)[0]
    diff1 = np.abs(dc_a1 - dc_b1)
    dc1 = (ca1 - cb1).mean(1)
    ac1 = ca1 - cb1 - dc1[:, None]
    ratio1 = float(np.linalg.norm(dc1) / np.linalg.norm(ac1))

    vmax_dc = float(max(dc_a0.max(), dc_b0.max(), dc_a1.max(), dc_b1.max()))
    vmax_diff = float(max(diff0.max(), 1e-6))

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.2))
    rows = [
        ("Before DC Matching", dc_a0, dc_b0, diff0, f"Pair 0 DC/AC = {ratio0:.4f} (24-pair ~0.0102)"),
        ("After DC Matching", dc_a1, dc_b1, diff1, f"Pair 0 = {ratio1:.2e} (24-pair max $\\leq 3.43\\times 10^{{-15}}$)"),
    ]
    for r_idx, (label, da, db, df, ratio_txt) in enumerate(rows):
        axes[r_idx, 0].imshow(da, cmap="magma", vmin=0.0, vmax=vmax_dc)
        axes[r_idx, 0].axis("off")
        axes[r_idx, 0].set_title(f"{label}: Target A Dir-Mean\n(Orientation 0, magma [0, {vmax_dc:.2f}])",
                                 fontsize=9.6, fontweight="bold")

        axes[r_idx, 1].imshow(db, cmap="magma", vmin=0.0, vmax=vmax_dc)
        axes[r_idx, 1].axis("off")
        axes[r_idx, 1].set_title(f"{label}: Target B Dir-Mean\n(Orientation 0, magma [0, {vmax_dc:.2f}])",
                                 fontsize=9.6, fontweight="bold")

        im_d = axes[r_idx, 2].imshow(df, cmap="viridis", vmin=0.0, vmax=vmax_diff)
        axes[r_idx, 2].axis("off")
        axes[r_idx, 2].set_title(f"|A $-$ B| Noiseless Dir-Mean Diff\n({ratio_txt})",
                                 fontsize=9.6, fontweight="bold")

    fig.suptitle("Family A Grating Pair (Pair 0): Noiseless Directional-Mean Matching\n"
                 "(Simulated 900-photon exposures retain independent Poisson shot + Gaussian readout noise)",
                 fontsize=12.2, fontweight="bold", y=0.995)
    export_fig(fig, "p3_dc_matching_before_after_comparison.png", microscopy=True)
    meta["p3_dc_matching_before_after_comparison.png"] = {
        "dpi": 150,
        "source": "C33 Family A simulated grating pair 0 (Task4/PI_sLSSIM/audit_c33_gratings.py, noiseless forward)",
        "selection_rule": "Canonical pair index 0 (representative orientation)",
        "color_scale": f"Dir-means: magma [0, {vmax_dc:.4f}]; Diff: viridis [0, {vmax_diff:.4e}]",
        "crop": "Full 128x128 LR directional-mean frame",
    }


# =============================================================================
# P4: Grating reconstructions + 9-run hit-count distribution (200 dpi)
# =============================================================================
def make_p4_grating_recon_hits(meta: dict) -> None:
    from Task4.PI_sLSSIM import audit_c33_gratings as g33
    from Task4.PI_sLSSIM import audit_weekly_report_suppl as w
    from Task4.PI_sLSSIM import run_c27_biosr4 as b
    from Task4.PI_sLSSIM.c33_oe import c, source

    # Load archived 9-run hit counts & margins (3 seeds x 3 noise repeats)
    arms = [("full9", "Full9", [136, 152, 153], BLUE),
            ("fullstem", "FullStem", [139, 156, 157], GREEN),
            ("eq_fullstem", "EqFullStem", [140, 143, 144], ORANGE)]

    hits_by_arm = {a[0]: [] for a in arms}
    margins_by_arm = {a[0]: [] for a in arms}
    for rep in (0, 1, 2):
        d = json.loads((ARCH_DIR / "c33" / f"grating_match1_blind1_rep{rep}.json").read_text())
        for arm_key, _, rids, _ in arms:
            for rid in rids:
                hits_by_arm[arm_key].append(int(d["hits"][str(rid)]))
                margins_by_arm[arm_key].extend([float(r["scores"][str(rid)]["margin"]) for r in d["rows"]])

    # Single-pair read-only frozen inference (pair 0, seed 42, rep 0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    otf = c.build_sim_otf(256)
    (gt_a, _, _), raws, _, _ = g33.pair(0, otf, matched=True, repeat=0)

    preds = {}
    for arm_key, rid in [("full9", 136), ("fullstem", 139), ("eq_fullstem", 140)]:
        _, path = source(rid)
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = b.build_model(arm_key)
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.eval().to(device)
        if arm_key == "full9":
            feat = b.compute_arm_hr_feature(arm_key, raws[0])
        else:
            feat = w.build_stem_feat(raws[0], arm_key == "eq_fullstem", True, None)
        preds[arm_key] = w.infer_256(model, feat, device)

    # Crop central 128x128 of 256x256 grating to clearly show periodic stripes
    c0, c1 = 64, 192
    vmax = float(np.percentile(gt_a[c0:c1, c0:c1], 99.6))

    fig = plt.figure(figsize=(13.0, 5.2))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 0.08, 1.85], wspace=0.18, hspace=0.30)

    img_specs = [
        (0, 0, gt_a, "GT Target A (Pair 0)\n(Matched-DC, 900 photons)"),
        (0, 1, preds["full9"], "Full9 (s42)\n(Direct 9-frame RCAN, no carrier est.)"),
        (1, 0, preds["fullstem"], "FullStem (s42)\n(Explicit demod, blind carrier est.)"),
        (1, 1, preds["eq_fullstem"], "EqFullStem (s42)\n(Equalized demod, blind carrier est.)"),
    ]
    for r, col, im, title in img_specs:
        ax = fig.add_subplot(gs[r, col])
        ax.imshow(im[c0:c1, c0:c1], cmap="magma", vmin=0.0, vmax=vmax)
        ax.axis("off")
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=5)

    # Right panel: 9-run hit-count distribution
    ax_stat = fig.add_subplot(gs[:, 3])
    ax_stat.set_title("(b) Orientation Discrimination Hits Across 9 Runs\n(24 pairs $\\times$ 3 seeds $\\times$ 3 noise runs; NOT 216 indep. samples)",
                      fontsize=9.8, pad=10)
    ax_stat.set_ylabel("Correctly discriminated pairs (out of 24)", fontsize=9.3)
    ax_stat.grid(axis="x", visible=False)
    ax_stat.grid(axis="y", linestyle=":", alpha=0.5)
    ax_stat.axhline(12, color=GRAY, linestyle="--", linewidth=1.0, label="Chance (12/24)", zorder=1)

    x_pos = np.arange(len(arms))
    offsets = np.linspace(-0.18, 0.18, 9)
    for idx, (arm_key, label, _, color) in enumerate(arms):
        vals = hits_by_arm[arm_key]
        mean_m = float(np.mean(margins_by_arm[arm_key]))
        ax_stat.bar(idx, np.mean(vals), width=0.50, alpha=0.25, color=color, edgecolor=color, lw=1.2, zorder=2)
        ax_stat.scatter(idx + offsets, vals, color=color, edgecolor="black", s=46, lw=0.6, zorder=4)
        # Annotate range & mean margin
        range_txt = f"{min(vals)}–{max(vals)}/24" if min(vals) != max(vals) else "24/24 (all 9)"
        ax_stat.text(idx, max(vals) + 1.0, range_txt, ha="center", va="bottom",
                     fontsize=8.5, fontweight="bold", color=color)
        ax_stat.text(idx, -2.0, f"Mean margin:\n{mean_m:+.6f}", ha="center", va="center",
                     fontsize=7.6, color="#222222",
                     bbox=dict(boxstyle="round,pad=0.22", fc="#F4F4F4", ec="#CCCCCC", lw=0.6))

    ax_stat.set_xticks(x_pos, [a[1] for a in arms])
    ax_stat.tick_params(axis="x", labelsize=9.0)
    ax_stat.set_ylim(-4.5, 28.5)
    ax_stat.legend(loc="upper left", fontsize=8.0, frameon=False)

    fig.suptitle("Orientation Discrimination Under Matched Directional Means (900 Photons)",
                 fontsize=12.6, fontweight="bold", y=0.995)
    export_fig(fig, "p4_grating_recon_hits_comparison.png", microscopy=False)
    meta["p4_grating_recon_hits_comparison.png"] = {
        "dpi": 200,
        "source": "C33 grating_match1_blind1_rep{0,1,2}.json (24 pairs x 3 seeds x 3 noise); single-pair replay s42 (Runs 136/139/140)",
        "selection_rule": "Canonical grating pair 0, seed 42, repeat 0 for visual inset; all 9 runs plotted on right",
        "color_scale": f"Unified magma [0.0, {vmax:.4f}] (GT p99.6)",
        "crop": f"Central 128x128 of 256x256 HR grating (y={c0}:{c1}, x={c0}:{c1}, 2.0x zoom)",
    }


# =============================================================================
# P5: Phase-order swap & carrier-sign compensation schematic (200 dpi)
# =============================================================================
def make_p5_phase_swap_schematic(meta: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9))
    specs = [
        ("(a) Original Order [0, 1, 2] + (+$\\mathbf{k}$)", "Correct sideband placement",
         +1.0, ORANGE, GREEN, "+1st", "-1st", "+$\\mathbf{k}$", "-$\\mathbf{k}$", GREEN),
        ("(b) Reversed Order [0, 2, 1] + (+$\\mathbf{k}$)", "$\\pm$1st swapped $\\rightarrow$ shifted to wrong side",
         +1.0, GREEN, ORANGE, "-1st (wrong)", "+1st (wrong)", "+$\\mathbf{k}$", "-$\\mathbf{k}$", RED),
        ("(c) Reversed Order [0, 2, 1] + (-$\\mathbf{k}$)", "Carrier sign flip restores alignment",
         -1.0, GREEN, ORANGE, "-1st (restored)", "+1st (restored)", "-$\\mathbf{k}$", "+$\\mathbf{k}$", BLUE),
    ]
    for ax, (title, sub, sign, c_right, c_left, lbl_r, lbl_l, arr_r, arr_l, badge_c) in zip(axes, specs):
        ax.set_xlim(-2.3, 2.3)
        ax.set_ylim(-1.6, 1.6)
        ax.set_aspect("equal")
        ax.axhline(0, color="#CCCCCC", lw=0.8, ls=":")
        ax.axvline(0, color="#CCCCCC", lw=0.8, ls=":")
        # 0th order
        ax.add_patch(Circle((0, 0), 0.72, fc=BLUE, ec=BLUE, alpha=0.20, lw=1.6))
        ax.text(0, 0, "0th", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1A3A6E")

        # Shifted +/-1st orders
        pos_r = 1.05 * sign
        pos_l = -1.05 * sign
        ax.add_patch(Circle((pos_r, 0), 0.72, fc=c_right, ec=c_right, alpha=0.22, lw=1.8))
        ax.add_patch(Circle((pos_l, 0), 0.72, fc=c_left, ec=c_left, alpha=0.22, lw=1.8))

        ax.annotate("", xy=(pos_r, 0.25), xytext=(0, 0.25),
                    arrowprops=dict(arrowstyle="-|>", color=c_right, lw=2.2))
        ax.annotate("", xy=(pos_l, -0.25), xytext=(0, -0.25),
                    arrowprops=dict(arrowstyle="-|>", color=c_left, lw=2.2))

        ax.text(pos_r, 0.92, lbl_r, ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=c_right)
        ax.text(pos_l, 0.92, lbl_l, ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=c_left)
        ax.text(pos_r / 2, 0.42, arr_r, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=c_right)
        ax.text(pos_l / 2, -0.42, arr_l, ha="center", va="top", fontsize=8.0, fontweight="bold", color=c_left)

        ax.text(0, -1.28, sub, ha="center", va="center", fontsize=8.0, fontweight="bold", color=badge_c,
                bbox=dict(boxstyle="round,pad=0.22", fc="#F7F7F7", ec=badge_c, lw=0.9))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{title}\n(Single-orientation 3-step phase shift)", fontsize=9.6, pad=10)

    fig.suptitle("Results II Principle: Conjugate Phase-Order Swap and Carrier-Sign Compensation",
                 fontsize=12.6, fontweight="bold", y=0.995)
    export_fig(fig, "p5_phase_swap_compensation_schematic.png", microscopy=False)
    meta["p5_phase_swap_compensation_schematic.png"] = {
        "dpi": 200,
        "source": "Analytical 3-step phase-shift demodulation conjugate algebra schematic",
        "selection_rule": "N/A (schematic)",
        "color_scale": "Vector diagram (BLUE=0th, ORANGE=+1st, GREEN=-1st)",
        "crop": "N/A",
    }


# =============================================================================
# P6: BioTISR MT 44-FOV phase control visual + HF15 summary (150 dpi)
# =============================================================================
def make_p6_mt_phase_control(meta: dict) -> None:
    from Task4.PI_sLSSIM.audit_c36_hifi import c, get_model, GROUPS, ROOT, predict

    # Load all 44 Microtubules level_02 fields from C41 archive
    c41_dir = ARCH_DIR / "c41" / "fields"
    recs = [json.loads(p.read_text()) for p in sorted(c41_dir.glob("Microtubules*_level_02.tif.json"))]
    assert len(recs) == 44, f"Expected 44 MT fields, got {len(recs)}"

    # Compute 3-seed mean HF15 (index 0 in [hf15, hf25]) per field
    orig_vals = np.array([np.mean([s[0] for s in r["scores"]["original"]]) for r in recs])
    rev_vals = np.array([np.mean([s[0] for s in r["scores"]["reverse"]]) for r in recs])
    comp_vals = np.array([np.mean([s[0] for s in r["scores"]["compensate"]]) for r in recs])
    drops = orig_vals - rev_vals
    med_drop = float(np.median(drops))
    rep_idx = int(np.argmin(np.abs(drops - med_drop)))
    rep_rec = recs[rep_idx]
    fname = rep_rec["file"]

    # Read-only frozen inference on 1 representative field (Aniso s42 = GROUPS[4][0] = Run 173)
    hifi_rec = json.loads((ARCH_DIR / "c36" / "hifi_transfer" / f"{fname}.json").read_text())
    k = np.array(hifi_rec["k"])
    raw = tifffile.imread(ROOT / "raw" / fname)
    gt = c.norm_gt_01(tifffile.imread(ROOT / "gt" / fname))
    stack = raw.reshape(3, 3, *raw.shape[-2:])
    _, model = get_model(GROUPS[4][0])

    imgs = {}
    with torch.inference_mode():
        for mode, order, k_use in [
            ("original", [0, 1, 2], k),
            ("reverse", [0, 2, 1], k),
            ("compensate", [0, 2, 1], -k),
        ]:
            x = stack[:, order].reshape(raw.shape)
            ft = c.compute_aniso_diff_wiener_9ch(x, known_carriers_cyc_hr=k_use)
            imgs[mode] = predict(model, ft)

    # Pick central high-signal 180x180 ROI
    H, W = gt.shape[-2], gt.shape[-1]
    crop_sz = 180
    y0, x0 = H // 2 - crop_sz // 2, W // 2 - crop_sz // 2
    gt_vmax = float(np.percentile(gt[y0:y0 + crop_sz, x0:x0 + crop_sz], 99.6))
    pred_stack = np.stack([imgs[m][y0:y0 + crop_sz, x0:x0 + crop_sz] for m in ("original", "reverse", "compensate")])
    pred_vmin = float(np.percentile(pred_stack, 1.0))
    pred_vmax = float(np.percentile(pred_stack, 99.6))

    fig = plt.figure(figsize=(13.6, 5.4))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 0.08, 1.55], wspace=0.16, hspace=0.28)

    s42_orig = rep_rec["scores"]["original"][0][0]
    s42_rev = rep_rec["scores"]["reverse"][0][0]
    s42_comp = rep_rec["scores"]["compensate"][0][0]

    panels = [
        (0, 0, imgs["original"], pred_vmin, pred_vmax, f"Original [0,1,2] + (+$\\mathbf{{k}}$)\nHF15 = {s42_orig:.4f} (s42)"),
        (0, 1, imgs["reverse"], pred_vmin, pred_vmax, f"Reversed [0,2,1] + (+$\\mathbf{{k}}$)\nHF15 = {s42_rev:.4f} (s42)"),
        (1, 0, imgs["compensate"], pred_vmin, pred_vmax, f"Compensated [0,2,1] + (-$\\mathbf{{k}}$)\nHF15 = {s42_comp:.4f} (s42)"),
        (1, 1, gt, 0.0, gt_vmax, f"GT ({fname.replace('.tif', '')})\nROI y={y0}:{y0+crop_sz}, x={x0}:{x0+crop_sz}"),
    ]
    for r, col, im, vmin_i, vmax_i, title in panels:
        ax = fig.add_subplot(gs[r, col])
        ax.imshow(im[y0:y0 + crop_sz, x0:x0 + crop_sz], cmap="magma", vmin=vmin_i, vmax=vmax_i)
        ax.axis("off")
        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=5)

    # Right panel: 44-field HF15 summary
    ax_bar = fig.add_subplot(gs[:, 3])
    means = [float(orig_vals.mean()), float(rev_vals.mean()), float(comp_vals.mean())]
    labels = ["Original\n[0,1,2] + (+k)", "Reversed\n[0,2,1] + (+k)", "Compensated\n[0,2,1] + (-k)"]
    colors = [BLUE, RED, GREEN]
    x = np.arange(3)
    bars = ax_bar.bar(x, means, width=0.52, alpha=0.88, color=colors, edgecolor="black", lw=0.8, zorder=3)
    for bar, val in zip(bars, means):
        ax_bar.text(bar.get_x() + bar.get_width() / 2, val + 0.005, f"{val:.5f}",
                    ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax_bar.set_title("(b) BioTISR Microtubules (44 FOVs, 3-seed mean)\n(HF15: 0.15–0.30 cyc/HR px correlation, not resolution)",
                     fontsize=9.6, pad=10)
    ax_bar.set_ylabel("High-frequency spectral correlation (HF15)", fontsize=9.2)
    ax_bar.set_xticks(x, labels)
    ax_bar.tick_params(axis="x", labelsize=8.5)
    ax_bar.grid(axis="x", visible=False)
    ax_bar.grid(axis="y", linestyle=":", alpha=0.5)
    ax_bar.set_ylim(0, 0.245)
    ax_bar.text(1.0, 0.025, "Orig $-$ Rev 95% CI: [0.0536, 0.0868]\n40/44 FOVs favor Original",
                ha="center", va="center", fontsize=7.8, color="#222222",
                bbox=dict(boxstyle="round,pad=0.25", fc="#F4F4F4", ec="#CCCCCC", lw=0.6))

    fig.suptitle("Results II: Physical Phase-Order Control on External BioTISR Microtubules (Frozen Aniso, HiFi Carriers)",
                 fontsize=12.2, fontweight="bold", y=0.995)
    fig.text(0.5, 0.005,
             f"Images and single-FOV HF15 shown for seed 42 (ROI 180x180). "
             f"Prediction panels share locked magma [{pred_vmin:.4f}, {pred_vmax:.4f}]; GT shown on separate scale. "
             f"HF15 computed over full FOV.",
             ha="center", va="bottom", fontsize=8.0, color="#333333")
    export_fig(fig, "p6_mt_phase_control_comparison.png", microscopy=True)
    meta["p6_mt_phase_control_comparison.png"] = {
        "dpi": 150,
        "source": f"BioTISR external MT 44 FOVs (C41/C42 archive); visual replay {fname}, Aniso s42 (Run 173), C36 HiFi carriers",
        "selection_rule": f"FOV with HF15 drop (Orig - Rev) closest to 44-FOV median ({med_drop:.5f}): {fname}",
        "color_scale": f"Pred panels locked magma [{pred_vmin:.4f}, {pred_vmax:.4f}] (p1–p99.6); GT magma [0.0, {gt_vmax:.4f}]",
        "crop": f"ROI y={y0}:{y0+crop_sz}, x={x0}:{x0+crop_sz} ({H/crop_sz:.1f}x zoom of {H}x{W})",
    }


# =============================================================================
# P7: Shared Classic / HiFi x Two-stage / Aniso 2x2 + GT (150 dpi)
# =============================================================================
def make_p7_shared_carrier_2x2(meta: dict) -> None:
    from Task4.PI_sLSSIM.audit_c44_bridge import transferred
    from Task4.PI_sLSSIM.audit_c36_hifi import c, get_model, ROOT, predict

    # Select representative field from 32/44 pos->neg flips with DiD closest to median
    p46 = ARCH_DIR / "c46_49_pilot" / "real"
    recs = [json.loads(p.read_text()) for p in sorted(p46.glob("Microtubules*_level_02.tif.json"))]
    assert len(recs) == 44, f"Expected 44 MT fields, got {len(recs)}"

    flips = []
    for r in recs:
        cl_two = float(np.mean([s[0] for s in r["scores"]["classic"]["Two"]]))
        cl_ani = float(np.mean([s[0] for s in r["scores"]["classic"]["Aniso"]]))
        hf_two = float(np.mean([s[0] for s in r["scores"]["hifi"]["Two"]]))
        hf_ani = float(np.mean([s[0] for s in r["scores"]["hifi"]["Aniso"]]))
        d_cl = cl_ani - cl_two
        d_hf = hf_ani - hf_two
        did = d_hf - d_cl
        if d_cl > 0 and d_hf < 0:
            flips.append((did, r))

    med_did = float(np.median([x[0] for x in flips]))
    rep_did, rep_rec = min(flips, key=lambda x: abs(x[0] - med_did))
    fname = rep_rec["file"]

    # Read-only frozen inference (seed 42: Two-stage Run 138, Aniso Run 173)
    _, model_two = get_model(138)
    _, model_ani = get_model(173)
    raw = tifffile.imread(ROOT / "raw" / fname)
    gt = c.norm_gt_01(tifffile.imread(ROOT / "gt" / fname))
    k_cl = np.array(rep_rec["k"]["classic"])
    k_hf = np.array(rep_rec["k"]["hifi"])

    with torch.inference_mode():
        pred_two_cl = predict(model_two, transferred(raw, k_cl))
        pred_two_hf = predict(model_two, transferred(raw, k_hf))
        pred_ani_cl = predict(model_ani, c.compute_aniso_diff_wiener_9ch(raw, known_carriers_cyc_hr=k_cl))
        pred_ani_hf = predict(model_ani, c.compute_aniso_diff_wiener_9ch(raw, known_carriers_cyc_hr=k_hf))

    H, W = gt.shape[-2], gt.shape[-1]
    crop_sz = 180
    y0, x0 = H // 2 - crop_sz // 2, W // 2 - crop_sz // 2
    gt_vmax = float(np.percentile(gt[y0:y0 + crop_sz, x0:x0 + crop_sz], 99.6))
    pred_stack = np.stack([
        im[y0:y0 + crop_sz, x0:x0 + crop_sz]
        for im in (pred_two_cl, pred_two_hf, pred_ani_cl, pred_ani_hf)
    ])
    pred_vmin = float(np.percentile(pred_stack, 1.0))
    pred_vmax = float(np.percentile(pred_stack, 99.6))

    s_two_cl = rep_rec["scores"]["classic"]["Two"][0][0]
    s_two_hf = rep_rec["scores"]["hifi"]["Two"][0][0]
    s_ani_cl = rep_rec["scores"]["classic"]["Aniso"][0][0]
    s_ani_hf = rep_rec["scores"]["hifi"]["Aniso"][0][0]

    fig = plt.figure(figsize=(12.4, 6.8))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1], wspace=0.14, hspace=0.28, top=0.86)

    grid_items = [
        (0, 0, pred_two_cl, f"Two-stage | Shared Classic\nHF15 = {s_two_cl:.4f} (s42)"),
        (0, 1, pred_two_hf, f"Two-stage | Shared HiFi\nHF15 = {s_two_hf:.4f} (s42)"),
        (1, 0, pred_ani_cl, f"Aniso | Shared Classic\nHF15 = {s_ani_cl:.4f} (s42)"),
        (1, 1, pred_ani_hf, f"Aniso | Shared HiFi\nHF15 = {s_ani_hf:.4f} (s42)"),
    ]
    for r, col, im, title in grid_items:
        ax = fig.add_subplot(gs[r, col])
        ax.imshow(im[y0:y0 + crop_sz, x0:x0 + crop_sz], cmap="magma", vmin=pred_vmin, vmax=pred_vmax)
        ax.axis("off")
        ax.set_title(title, fontsize=9.4, fontweight="bold", pad=6)

    # GT in right column spanning vertically centered
    ax_gt = fig.add_subplot(gs[:, 2])
    ax_gt.imshow(gt[y0:y0 + crop_sz, x0:x0 + crop_sz], cmap="magma", vmin=0.0, vmax=gt_vmax)
    ax_gt.axis("off")
    ax_gt.set_title(f"GT Reference ({fname.replace('.tif', '')})\nROI y={y0}:{y0+crop_sz}, x={x0}:{x0+crop_sz} ({H/crop_sz:.1f}$\\times$)",
                    fontsize=9.4, fontweight="bold", pad=6)

    s42_did = (s_ani_hf - s_two_hf) - (s_ani_cl - s_two_cl)
    fig.suptitle("Shared Carrier Switching Reverses Model Ranking\n"
                 f"(Representative positive-to-negative flip | Cell 015 | 3-seed mean DiD = {rep_did:+.4f}; seed 42 shown, DiD = {s42_did:+.4f})",
                 fontsize=11.8, fontweight="bold", y=0.985)
    fig.text(0.5, 0.005,
             f"Images and full-FOV HF15 shown for seed 42 (ROI 180x180). "
             f"4 prediction panels share locked magma [{pred_vmin:.3f}, {pred_vmax:.3f}]; GT shown on separate scale.",
             ha="center", va="bottom", fontsize=8.0, color="#333333")
    export_fig(fig, "p7_shared_carrier_2x2_comparison.png", microscopy=True)
    meta["p7_shared_carrier_2x2_comparison.png"] = {
        "dpi": 150,
        "source": f"BioTISR external MT 44 FOVs (C46-C49 archive); visual replay {fname}, Two-stage s42 (Run 138) & Aniso s42 (Run 173)",
        "selection_rule": f"FOV among 32/44 pos->neg flips with DiD closest to median ({med_did:+.4f}): {fname} (DiD={rep_did:+.4f})",
        "color_scale": f"4 pred panels locked magma [{pred_vmin:.4f}, {pred_vmax:.4f}] (p1–p99.6); GT magma [0.0, {gt_vmax:.4f}]",
        "crop": f"ROI y={y0}:{y0+crop_sz}, x={x0}:{x0+crop_sz} ({H/crop_sz:.1f}x zoom of {H}x{W})",
    }


# =============================================================================
# S1-S4: Four workflow schematics (200 dpi)
# =============================================================================
def make_s1_research_question_flow(meta: dict) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    draw_box(ax, 0.2, 1.45, 2.2, 1.3,
             "Same 9-Frame Raw\nMT Exposures\n(Fixed FOVs)",
             fc="#EEF4FB", ec=BLUE, lw=1.6, fontweight="bold", fontsize=8.8)

    draw_box(ax, 3.1, 2.85, 2.8, 1.05,
             "Shared Carrier Source\n[ONLY Intervention]\nSource A  <-->  Source B",
             fc="#FFF0E6", ec=RED, lw=2.0, fontweight="bold", fontsize=8.6, text_color="#A81C1C")

    draw_box(ax, 3.3, 1.55, 2.4, 0.85,
             "Frozen Model A\n(Weights Frozen)",
             fc="#F4F6F8", ec="#333333", lw=1.5, fontweight="bold", fontsize=8.6)

    draw_box(ax, 3.3, 0.30, 2.4, 0.85,
             "Frozen Model B\n(Weights Frozen)",
             fc="#F4F6F8", ec="#333333", lw=1.5, fontweight="bold", fontsize=8.6)

    draw_box(ax, 6.7, 1.25, 3.0, 1.7,
             "Paired HF15 Evaluation\n(Same Reference)\n\nDoes the ranking\nremain stable?",
             fc="#F3F0FA", ec=PURPLE, lw=1.6, fontweight="bold", fontsize=8.8)

    draw_arrow(ax, 2.4, 2.45, 3.1, 3.35)
    draw_arrow(ax, 2.4, 2.10, 3.3, 1.98)
    draw_arrow(ax, 2.4, 1.75, 3.3, 0.72)

    draw_arrow(ax, 4.5, 2.85, 4.5, 2.40, color=RED, lw=1.8, label="Same k", label_offset=(0.55, 0.0), label_color=RED)
    draw_arrow(ax, 5.9, 3.10, 6.2, 3.10, color=RED, lw=1.4, ls="--")
    ax.plot([6.2, 6.2], [0.72, 3.10], color=RED, lw=1.4, ls="--", zorder=2)
    draw_arrow(ax, 6.2, 0.72, 5.7, 0.72, color=RED, lw=1.4, ls="--")

    draw_arrow(ax, 5.7, 1.98, 6.7, 2.25)
    draw_arrow(ax, 5.7, 0.72, 6.7, 1.85)

    fig.suptitle("Does Model Ranking Depend on Carrier Estimation?",
                 fontsize=12.4, fontweight="bold", y=0.98)
    export_fig(fig, "s1_research_question_flow.png", microscopy=False)
    meta["s1_research_question_flow.png"] = {
        "dpi": 200, "source": "Presentation brief v2 Section 1", "selection_rule": "N/A", "color_scale": "Vector", "crop": "N/A"
    }


def make_s2_full9_dc3_ablation_flow(meta: dict) -> None:
    fig, ax = plt.subplots(figsize=(12.4, 4.0))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    # Stage 1: Training
    draw_box(ax, 0.15, 1.35, 1.85, 1.3,
             "BioSR\nTraining Set\n(9-Frame Raw)",
             fc="#EEF4FB", ec=BLUE, lw=1.6, fontweight="bold", fontsize=8.5)

    draw_box(ax, 2.45, 2.35, 2.15, 1.05,
             "Full9 Input\n(All 9 frames)\n-> RCAN (3 seeds)",
             fc="#EBF5FB", ec=BLUE, lw=1.5, fontsize=8.2)
    draw_box(ax, 2.45, 0.55, 2.15, 1.05,
             "DC3 Input\n(3-dir means)\n-> RCAN (3 seeds)",
             fc="#FEF5E7", ec=ORANGE, lw=1.5, fontsize=8.2)

    # Stage 2: Frozen Checkpoints
    draw_box(ax, 5.05, 1.40, 1.65, 1.2,
             "Frozen\nCheckpoints\n(3 paired seeds)",
             fc="#F4F6F8", ec="#333333", lw=1.5, fontweight="bold", fontsize=8.2)

    # Stage 3: Validation
    draw_box(ax, 7.15, 1.35, 1.80, 1.3,
             "Same 16 BioSR\nValidation FOVs\n(CCPs + MT)",
             fc="#EAFAF1", ec=GREEN, lw=1.5, fontweight="bold", fontsize=8.3)

    draw_box(ax, 9.35, 1.10, 1.90, 1.8,
             "Paired Evaluation\n\nFull9: 30.930 dB\nDC3:  30.910 dB\nDelta = +0.020 dB",
             fc="#F3F0FA", ec=PURPLE, lw=1.6, fontweight="bold", fontsize=8.3)

    draw_arrow(ax, 2.00, 2.20, 2.45, 2.85)
    draw_arrow(ax, 2.00, 1.80, 2.45, 1.08)
    draw_arrow(ax, 4.60, 2.85, 5.05, 2.20)
    draw_arrow(ax, 4.60, 1.08, 5.05, 1.80)
    draw_arrow(ax, 6.70, 2.00, 7.15, 2.00)
    draw_arrow(ax, 8.95, 2.00, 9.35, 2.00)

    fig.suptitle("Motivation: Full9 vs DC3 Retraining Ablation (Separate Train, Freeze, and 16-FOV Validation)",
                 fontsize=11.8, fontweight="bold", y=0.98)
    export_fig(fig, "s2_full9_dc3_ablation_flow.png", microscopy=False)
    meta["s2_full9_dc3_ablation_flow.png"] = {
        "dpi": 200, "source": "Presentation brief v2 Section 3 (BioSR train -> frozen ckpts -> 16-FOV val)", "selection_rule": "N/A", "color_scale": "Vector", "crop": "N/A"
    }


def make_s3_grating_experiment_flow(meta: dict) -> None:
    fig, ax = plt.subplots(figsize=(11.8, 3.8))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 3.8)
    ax.axis("off")

    draw_box(ax, 0.2, 1.05, 2.9, 1.7,
             "24 Simulated Grating Pairs\n(Target A vs B, 900 photons)\nMatched noiseless dir-means\nDC/AC ratio <= 3.43e-15",
             fc="#EEF4FB", ec=BLUE, lw=1.6, fontweight="bold", fontsize=8.3)

    draw_box(ax, 3.7, 2.25, 2.6, 1.05,
             "Full9\n(Direct 9-frame RCAN,\nno explicit carrier est.)",
             fc="#F4F6F8", ec=BLUE, lw=1.5, fontweight="bold", fontsize=8.4)
    draw_box(ax, 3.7, 0.50, 2.6, 1.05,
             "FullStem / EqFullStem\n(Explicit demod front-end,\nblind carrier estimation)",
             fc="#EAFAF1", ec=GREEN, lw=1.5, fontweight="bold", fontsize=8.4)

    draw_box(ax, 6.9, 1.15, 3.0, 1.5,
             "Orientation Discrimination\n(24 pairs x 3 seeds x 3 noise)\n\nFull9: 1–16 / 24\nFullStem & EqFullStem: 24 / 24",
             fc="#F3F0FA", ec=PURPLE, lw=1.6, fontweight="bold", fontsize=8.3)

    draw_arrow(ax, 3.1, 2.2, 3.7, 2.75)
    draw_arrow(ax, 3.1, 1.6, 3.7, 1.05)
    draw_arrow(ax, 6.3, 2.78, 6.9, 2.15)
    draw_arrow(ax, 6.3, 1.02, 6.9, 1.65)

    fig.suptitle("Results I Workflow: Controlled Matched-DC Grating Orientation Test",
                 fontsize=12.0, fontweight="bold", y=0.98)
    export_fig(fig, "s3_grating_experiment_flow.png", microscopy=False)
    meta["s3_grating_experiment_flow.png"] = {
        "dpi": 200, "source": "Presentation brief v2 Section 5", "selection_rule": "N/A", "color_scale": "Vector", "crop": "N/A"
    }


def make_s4_train_infer_cross_flow(meta: dict) -> None:
    fig, ax = plt.subplots(figsize=(11.8, 4.3))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    draw_box(ax, 0.2, 1.45, 2.2, 1.4,
             "BioSR 4 Structures\n34 FOVs\n(Tiled inference,\n3 paired seeds)",
             fc="#EEF4FB", ec=BLUE, lw=1.6, fontweight="bold", fontsize=8.4)

    draw_box(ax, 3.0, 2.95, 2.9, 1.05,
             "Shared Inference Carrier\n[ONLY Intervention]\nClassic  <-->  Triad",
             fc="#FFF0E6", ec=RED, lw=2.0, fontweight="bold", fontsize=8.5, text_color="#A81C1C")

    draw_box(ax, 3.15, 1.60, 2.6, 0.85,
             "Fixed Aniso Architecture\n(Classic-trained)",
             fc="#F4F6F8", ec=BLUE, lw=1.5, fontweight="bold", fontsize=8.4)

    draw_box(ax, 3.15, 0.30, 2.6, 0.85,
             "Fixed Aniso Architecture\n(Triad-trained)",
             fc="#F4F6F8", ec=ORANGE, lw=1.5, fontweight="bold", fontsize=8.4)

    draw_box(ax, 6.6, 0.95, 3.3, 2.15,
             "Training Gain (Classic - Triad)\n\nShared Classic: +0.3023 dB\nShared Triad:   +0.1007 dB\n  [95% CI crosses 0]\nInteraction:    +0.2016 dB",
             fc="#F3F0FA", ec=PURPLE, lw=1.6, fontweight="bold", fontsize=8.4)

    draw_arrow(ax, 2.4, 2.50, 3.0, 3.45)
    draw_arrow(ax, 2.4, 2.15, 3.15, 2.02)
    draw_arrow(ax, 2.4, 1.75, 3.15, 0.72)

    draw_arrow(ax, 4.45, 2.95, 4.45, 2.45, color=RED, lw=1.8, label="Same k", label_offset=(0.55, 0.0), label_color=RED)
    draw_arrow(ax, 5.9, 3.20, 6.18, 3.20, color=RED, lw=1.4, ls="--")
    ax.plot([6.18, 6.18], [0.72, 3.20], color=RED, lw=1.4, ls="--", zorder=2)
    draw_arrow(ax, 6.18, 0.72, 5.75, 0.72, color=RED, lw=1.4, ls="--")

    draw_arrow(ax, 5.75, 2.02, 6.6, 2.25)
    draw_arrow(ax, 5.75, 0.72, 6.6, 1.65)

    fig.suptitle("Results IV Workflow: Same-Architecture (Aniso) Train-Inference Carrier Interaction",
                 fontsize=12.0, fontweight="bold", y=0.98)
    export_fig(fig, "s4_train_infer_cross_flow.png", microscopy=False)
    meta["s4_train_infer_cross_flow.png"] = {
        "dpi": 200, "source": "Presentation brief v2 Section 8", "selection_rule": "N/A", "color_scale": "Vector", "crop": "N/A"
    }


def write_index_md(meta: dict) -> None:
    from PIL import Image
    lines = [
        "# Presentation Figures Index (2026-12-28)",
        "",
        "Generated by `Task4/PI_sLSSIM/plot_presentation_figures_20261228.py`.",
        "All figures follow `report/SIM_Figure_Style_Guide.md` (English labels, DejaVu Sans, white background, 200 dpi for schematics/stats, 150 dpi for microscopy composites).",
        "",
        "| Filename | Pixels | DPI | Data Source | Field Selection Rule | Color Scale | Crop / Zoom |",
        "|---|---|---:|---|---|---|---|",
    ]
    for fname, info in meta.items():
        im = Image.open(OUT_DIR / fname)
        w_px, h_px = im.size
        dpi_val = int(round(im.info.get("dpi", (info["dpi"], info["dpi"]))[0]))
        lines.append(
            f"| `{fname}` | {w_px}x{h_px} | {dpi_val} | {info['source']} | {info['selection_rule']} | {info['color_scale']} | {info['crop']} |"
        )
    (OUT_DIR / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    meta: dict = {}
    print("Generating P1...")
    make_p1_sim_optics_schematic(meta)
    print("Generating P2...")
    make_p2_full9_dc3_gt(meta)
    print("Generating P3...")
    make_p3_dc_matching(meta)
    print("Generating P4...")
    make_p4_grating_recon_hits(meta)
    print("Generating P5...")
    make_p5_phase_swap_schematic(meta)
    print("Generating P6...")
    make_p6_mt_phase_control(meta)
    print("Generating P7...")
    make_p7_shared_carrier_2x2(meta)
    print("Generating S1-S4...")
    make_s1_research_question_flow(meta)
    make_s2_full9_dc3_ablation_flow(meta)
    make_s3_grating_experiment_flow(meta)
    make_s4_train_infer_cross_flow(meta)
    write_index_md(meta)
    print(f"All 11 figures and INDEX.md written to {OUT_DIR}")


if __name__ == "__main__":
    main()
