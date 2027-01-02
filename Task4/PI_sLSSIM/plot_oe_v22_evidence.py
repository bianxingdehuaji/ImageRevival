"""Generate v2.2 / R221 frozen statistical evidence figures (F01, F02, F03).

Scope & Constraints:
- Pure CPU read-only plotting from frozen archives A, B, and C under
  output/Task4/PI_sLSSIM/archive_records/.
- Zero model loading, zero carrier re-estimation, zero simulation, zero GPU,
  zero database writes, and zero imports of legacy scripts with side effects.
- Strict compliance with report/SIM_Figure_Style_Guide.md (English text,
  DejaVu Sans, pure white canvas, 4 black spines, 2-line panel titles,
  200 dpi PNG export, explicit zero lines, preserved minus signs & counterexamples).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import rankdata, spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_ROOT = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records"
OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "plot_oe_v22_evidence"

PATH_A = ARCHIVE_ROOT / "r221_lightweight_closure" / "c20_4model_3source_fields.csv"
PATH_B = ARCHIVE_ROOT / "v2_2_master" / "fields.csv"
PATH_C = ARCHIVE_ROOT / "v2_2_master" / "geometry.json"

SIM_DB_PATH = PROJECT_ROOT / "db" / "sim_experiments.db"
TASK2_DB_PATH = PROJECT_ROOT / "db" / "experiments.db"
EXPECTED_SIM_SHA256 = "1bbb6b3ec37c3f701e999a10ea173f4f9ad045344a004695585a268200203643"
EXPECTED_TASK2_SHA256 = "d0e7fec24ef81627486123cd343c7d21e65d31b6adc19ffd0c8db25f95b0764a"

# Formal BioTISR C20 exclusions (C19 10 dev fields + duplicate Cell_054)
C19_DEV_FIELDS = {f"Microtubules_Cell_{i:03d}_level_02.tif" for i in range(1, 56, 6)}
DUPLICATE_FIELD = "Microtubules_Cell_054_level_02.tif"
FORMAL_C20_EXPECTED = {
    f"Microtubules_Cell_{i:03d}_level_02.tif"
    for i in range(1, 56)
    if f"Microtubules_Cell_{i:03d}_level_02.tif" not in C19_DEV_FIELDS
    and f"Microtubules_Cell_{i:03d}_level_02.tif" != DUPLICATE_FIELD
}

# Palette from report/SIM_Figure_Style_Guide.md Section 3
BLUE = "#4C72B0"
ORANGE = "#DD8452"
GREEN = "#2CA02C"
RED = "#D62728"
GRAY = "#7F7F7F"
PURPLE = "#9467BD"


def configure_style() -> None:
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
            "axes.unicode_minus": True,
            "pdf.fonttype": 42,
        }
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_frozen_environment() -> dict[str, str]:
    sim_hash = sha256_file(SIM_DB_PATH)
    task2_hash = sha256_file(TASK2_DB_PATH)
    if sim_hash != EXPECTED_SIM_SHA256:
        raise RuntimeError(f"SIM DB SHA256 drift: {sim_hash} != {EXPECTED_SIM_SHA256}")
    if task2_hash != EXPECTED_TASK2_SHA256:
        raise RuntimeError(f"Task2 DB SHA256 drift: {task2_hash} != {EXPECTED_TASK2_SHA256}")
    return {
        "sim_db": sim_hash,
        "task2_db": task2_hash,
        "archive_A": sha256_file(PATH_A),
        "archive_B": sha256_file(PATH_B),
        "archive_C": sha256_file(PATH_C),
    }


def compute_d60_from_k(k_triad: list[list[float]]) -> float:
    if len(k_triad) != 3:
        raise ValueError(f"Expected 3 carrier vectors, got {len(k_triad)}")
    angles = sorted((math.degrees(math.atan2(float(ky), float(kx))) % 180.0) for ky, kx in k_triad)
    gaps = [
        angles[1] - angles[0],
        angles[2] - angles[1],
        180.0 - angles[2] + angles[0],
    ]
    return float(max(abs(g - 60.0) for g in gaps))


def load_and_join_frozen_data() -> list[dict[str, Any]]:
    # 1. Read A
    with PATH_A.open(encoding="utf-8", newline="") as f_a:
        rows_a = list(csv.DictReader(f_a))
    fields_a = [r["field"] for r in rows_a]
    if len(fields_a) != 44 or len(set(fields_a)) != 44:
        raise ValueError(f"Archive A field count/uniqueness failure: len={len(fields_a)}, unique={len(set(fields_a))}")
    if set(fields_a) != FORMAL_C20_EXPECTED:
        raise ValueError(f"Archive A does not match formal C20 44-field list: diff={set(fields_a) ^ FORMAL_C20_EXPECTED}")

    # 2. Read B (strictly ref='clipped', band='15')
    with PATH_B.open(encoding="utf-8", newline="") as f_b:
        rows_b = [r for r in csv.DictReader(f_b) if r.get("ref") == "clipped" and r.get("band") == "15"]
    fields_b = [r["field"] for r in rows_b]
    if len(fields_b) != 44 or len(set(fields_b)) != 44:
        raise ValueError(f"Archive B filtered count/uniqueness failure: len={len(fields_b)}, unique={len(set(fields_b))}")

    # 3. Read C
    geom_c = json.loads(PATH_C.read_text(encoding="utf-8"))
    fields_c = list(geom_c.keys())
    if len(fields_c) != 44 or len(set(fields_c)) != 44:
        raise ValueError(f"Archive C key count/uniqueness failure: len={len(fields_c)}, unique={len(set(fields_c))}")

    # Exact key set equality check (no silent inner join)
    set_a, set_b, set_c = set(fields_a), set(fields_b), set(fields_c)
    if (set_a ^ set_b) or (set_a ^ set_c):
        raise ValueError(f"Field key mismatch across A/B/C: A^B={set_a ^ set_b}, A^C={set_a ^ set_c}")

    map_a = {r["field"]: r for r in rows_a}
    map_b = {r["field"]: r for r in rows_b}

    req_cols_a = [
        "classic_Two_hf15",
        "classic_MW_no_hf_hf15",
        "classic_Aniso_hf15",
        "classic_Full_MW_hf15",
        "triad_Two_hf15",
        "triad_MW_no_hf_hf15",
        "triad_Aniso_hf15",
        "triad_Full_MW_hf15",
        "hifi_Two_hf15",
        "hifi_MW_no_hf_hf15",
        "hifi_Aniso_hf15",
        "hifi_Full_MW_hf15",
    ]
    req_cols_b = ["Two0", "Aniso0", "Two1", "Aniso1"]

    joined: list[dict[str, Any]] = []
    for field in sorted(set_a):
        ra = map_a[field]
        rb = map_b[field]
        rc = geom_c[field]

        rec: dict[str, Any] = {"field": field, "cell_id": field.split("_")[2]}
        for col in req_cols_a:
            val_str = ra.get(col, "")
            if val_str is None or val_str == "":
                raise ValueError(f"Missing value in A for {field}.{col}")
            val = float(val_str)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite value in A for {field}.{col}: {val}")
            rec[f"a_{col}"] = val

        for col in req_cols_b:
            val_str = rb.get(col, "")
            if val_str is None or val_str == "":
                raise ValueError(f"Missing value in B for {field}.{col}")
            val = float(val_str)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite value in B for {field}.{col}: {val}")
            rec[f"b_{col}"] = val

        for h_tag in ("H0", "H1"):
            if h_tag not in rc or "gap_error" not in rc[h_tag] or "k" not in rc[h_tag]:
                raise ValueError(f"Missing {h_tag} geometry for {field}")
            d60_stored = float(rc[h_tag]["gap_error"])
            d60_from_k = compute_d60_from_k(rc[h_tag]["k"])
            if not (math.isfinite(d60_stored) and math.isfinite(d60_from_k)):
                raise ValueError(f"Non-finite D60 in C for {field}.{h_tag}")
            if abs(d60_stored - d60_from_k) > 1e-11:
                raise ValueError(
                    f"D60 mismatch for {field}.{h_tag}: gap_error={d60_stored} vs from_k={d60_from_k}"
                )
            rec[f"d60_{h_tag}"] = d60_stored

        # Cross-check A's rounded hifi scores vs B's H0 scores (tolerance 1e-6 due to 6-decimal rounding in A)
        if abs(rec["a_hifi_Two_hf15"] - rec["b_Two0"]) > 1e-6 or abs(rec["a_hifi_Aniso_hf15"] - rec["b_Aniso0"]) > 1e-6:
            raise ValueError(f"H0 score inconsistency between A and B for {field}")

        joined.append(rec)

    return joined


def style_panel(
    ax: plt.Axes,
    title_line1: str,
    title_line2: str,
    xlabel: str,
    ylabel: str,
    *,
    zero_x: bool = False,
    zero_y: bool = False,
) -> None:
    ax.set_title(f"{title_line1}\n({title_line2})", fontsize=9.8, pad=10)
    ax.set_xlabel(xlabel, fontsize=9.3)
    ax.set_ylabel(ylabel, fontsize=9.3)
    ax.tick_params(axis="x", labelsize=8.7)
    ax.tick_params(axis="y", labelsize=8.7)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.9)
    if zero_y:
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, zorder=1)
    if zero_x:
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0, zorder=1)


def add_badge(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    *,
    ha: str = "left",
    va: str = "top",
    fontsize: float = 7.7,
    transform_axes: bool = True,
    ec: str = "#CCCCCC",
) -> None:
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes if transform_axes else ax.transData,
        ha=ha,
        va=va,
        fontsize=fontsize,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F7F7F7", ec=ec, lw=0.75, alpha=0.94),
        zorder=6,
    )


def fmt_signed(val: float, decimals: int = 4) -> str:
    return f"{val:+.{decimals}f}".replace("-", "\u2212")


def export_figure(fig: plt.Figure, out_path: Path, *, rect: tuple[float, float, float, float] = (0.0, 0.028, 1.0, 0.925)) -> None:
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing figure: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.tight_layout(rect=rect)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            for txt in ax.texts:
                bb = txt.get_window_extent(renderer)
                if not (
                    ax.bbox.x0 - 2.0 <= bb.x0
                    and bb.x1 <= ax.bbox.x1 + 2.0
                    and ax.bbox.y0 - 2.0 <= bb.y0
                    and bb.y1 <= ax.bbox.y1 + 2.0
                ):
                    raise AssertionError(f"Text '{txt.get_text()}' overflows axes in {out_path.name}")
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    finally:
        plt.close(fig)


def classify_rank_change(g_start: np.ndarray, g_target: np.ndarray) -> dict[str, Any]:
    zeros = int(np.sum((g_start == 0.0) | (g_target == 0.0)))
    pos_to_neg = (g_start > 0.0) & (g_target < 0.0)
    neg_to_pos = (g_start < 0.0) & (g_target > 0.0)
    stay_pos = (g_start > 0.0) & (g_target > 0.0)
    stay_neg = (g_start < 0.0) & (g_target < 0.0)
    return {
        "zeros": zeros,
        "pos_to_neg": pos_to_neg,
        "neg_to_pos": neg_to_pos,
        "stay_pos": stay_pos,
        "stay_neg": stay_neg,
        "n_p2n": int(np.sum(pos_to_neg)),
        "n_n2p": int(np.sum(neg_to_pos)),
        "n_stay_pos": int(np.sum(stay_pos)),
        "n_stay_neg": int(np.sum(stay_neg)),
        "n_unchanged": int(np.sum(stay_pos | stay_neg)),
    }


def plot_f01(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    cells = [r["cell_id"] for r in records]
    c_two = np.array([r["a_classic_Two_hf15"] for r in records], dtype=np.float64)
    c_ani = np.array([r["a_classic_Aniso_hf15"] for r in records], dtype=np.float64)
    h_two = np.array([r["a_hifi_Two_hf15"] for r in records], dtype=np.float64)
    h_ani = np.array([r["a_hifi_Aniso_hf15"] for r in records], dtype=np.float64)

    gain_two = h_two - c_two
    gain_ani = h_ani - c_ani
    g_start = c_ani - c_two
    g_target = h_ani - h_two
    inter = g_target - g_start

    gain_zeros = int(np.sum((gain_two == 0.0) | (gain_ani == 0.0) | (inter == 0.0)))
    rc = classify_rank_change(g_start, g_target)
    both_up_mask = (gain_two > 0.0) & (gain_ani > 0.0)
    n_both_up = int(np.sum(both_up_mask))
    n_two_more = int(np.sum(gain_ani < gain_two))
    n_both_up_and_p2n = int(np.sum(both_up_mask & rc["pos_to_neg"]))
    n_both_up_and_n2p = int(np.sum(both_up_mask & rc["neg_to_pos"]))
    n_both_up_and_stay = int(np.sum(both_up_mask & (rc["stay_pos"] | rc["stay_neg"])))

    # Cross-check against frozen numbers
    assert n == 44 and rc["zeros"] == 0 and gain_zeros == 0
    assert n_both_up == 42
    assert rc["n_p2n"] == 32 and rc["n_n2p"] == 1 and rc["n_unchanged"] == 11

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.8, 5.8))

    cat_specs = [
        ("pos_to_neg", f"Flip (+ to \u2212): {rc['n_p2n']}/{n}", RED, "o", 42, 4),
        ("neg_to_pos", f"Flip (\u2212 to +): {rc['n_n2p']}/{n}", ORANGE, "D", 54, 5),
        ("stay_pos", f"Stay G > 0: {rc['n_stay_pos']}/{n}", BLUE, "s", 40, 3),
        ("stay_neg", f"Stay G < 0: {rc['n_stay_neg']}/{n}", GRAY, "^", 48, 3),
    ]

    # Left panel: Individual model gains (Classic -> H0)
    style_panel(
        ax_l,
        "(a) Per-field HF15 gain under Classic \u2192 H0",
        f"n = {n} C20 fields, 3-seed mean; both strictly gain in {n_both_up}/{n} fields",
        "Two-stage gain: HF15(H0) \u2212 HF15(Classic)",
        "Aniso gain: HF15(H0) \u2212 HF15(Classic)",
        zero_x=True,
        zero_y=True,
    )
    lim_l_lo, lim_l_hi = -0.055, 0.305
    ax_l.plot(
        [lim_l_lo, lim_l_hi],
        [lim_l_lo, lim_l_hi],
        color=PURPLE,
        linestyle="-.",
        linewidth=1.3,
        zorder=2,
    )
    for key, _, col, mk, sz, zo in cat_specs:
        mask = rc[key]
        if np.any(mask):
            ax_l.scatter(
                gain_two[mask],
                gain_ani[mask],
                c=col,
                marker=mk,
                s=sz,
                alpha=0.88,
                edgecolors="black",
                linewidths=0.45,
                zorder=zo,
            )

    # Annotate non-Q1 and reverse-flip fields with short leader lines in open space
    for idx in range(n):
        cid = cells[idx]
        if cid == "005":
            ax_l.annotate(
                "Cell 005",
                (gain_two[idx], gain_ani[idx]),
                xytext=(30, -13),
                textcoords="offset points",
                fontsize=7.4,
                color="#333333",
                arrowprops=dict(arrowstyle="-", lw=0.65, color="#555555"),
            )
        elif cid == "052":
            ax_l.annotate(
                "Cell 052",
                (gain_two[idx], gain_ani[idx]),
                xytext=(8, -28),
                textcoords="offset points",
                fontsize=7.4,
                color="#333333",
                arrowprops=dict(arrowstyle="-", lw=0.65, color="#555555"),
            )
        elif rc["neg_to_pos"][idx]:
            ax_l.annotate(
                f"Cell {cid} (\u2212 to +)",
                (gain_two[idx], gain_ani[idx]),
                xytext=(-78, 14),
                textcoords="offset points",
                fontsize=7.5,
                fontweight="bold",
                color=ORANGE,
                arrowprops=dict(arrowstyle="-", lw=0.75, color=ORANGE),
            )

    ax_l.set_xlim(lim_l_lo, lim_l_hi)
    ax_l.set_ylim(lim_l_lo, lim_l_hi)
    ax_l.set_aspect("equal", adjustable="box")
    add_badge(
        ax_l,
        0.03,
        0.97,
        f"Q1 (x > 0, y > 0): {n_both_up}/{n} both strictly gain\n"
        f"Below y = x (I < 0): {n_two_more}/{n} Two gains more\n"
        f"Field-matched intersection with Q1:\n"
        f"  {n_both_up_and_p2n} (+ to \u2212), {n_both_up_and_n2p} (\u2212 to +), {n_both_up_and_stay} unchanged",
        fontsize=7.4,
    )
    ax_l.text(
        0.97,
        0.035,
        "Below y = x: Two gains more\n(Rank flips defined in panel b)",
        transform=ax_l.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.5,
        color=PURPLE,
        fontweight="bold",
    )

    # Right panel: Start G vs Target G (rank reversal quadrants, zero legend occlusion)
    style_panel(
        ax_r,
        "(b) Relative score G = HF15(Aniso) \u2212 HF15(Two)",
        f"Classic vs H0 (n = {n}); + to \u2212: {rc['n_p2n']}/{n}, \u2212 to +: {rc['n_n2p']}/{n}, unchanged: {rc['n_unchanged']}/{n}",
        "Start contrast G_Classic = HF15(Aniso) \u2212 HF15(Two)",
        "Target contrast G_H0 = HF15(Aniso) \u2212 HF15(Two)",
        zero_x=True,
        zero_y=True,
    )
    for key, _, col, mk, sz, zo in cat_specs:
        mask = rc[key]
        if np.any(mask):
            ax_r.scatter(
                g_start[mask],
                g_target[mask],
                c=col,
                marker=mk,
                s=sz,
                alpha=0.88,
                edgecolors="black",
                linewidths=0.45,
                zorder=zo,
            )

    # Group mean marker
    mean_g0, mean_g1 = float(g_start.mean()), float(g_target.mean())
    ax_r.scatter(
        [mean_g0],
        [mean_g1],
        c=PURPLE,
        marker="P",
        s=98,
        edgecolors="black",
        linewidths=0.85,
        zorder=6,
    )

    for idx in range(n):
        cid = cells[idx]
        if rc["neg_to_pos"][idx]:
            ax_r.annotate(
                f"Cell {cid}",
                (g_start[idx], g_target[idx]),
                xytext=(-48, 8),
                textcoords="offset points",
                fontsize=7.5,
                fontweight="bold",
                color=ORANGE,
                arrowprops=dict(arrowstyle="-", lw=0.7, color=ORANGE),
            )
        elif rc["stay_neg"][idx]:
            ax_r.annotate(
                f"Cell {cid}",
                (g_start[idx], g_target[idx]),
                xytext=(-48, 12),
                textcoords="offset points",
                fontsize=7.5,
                color="#333333",
                arrowprops=dict(arrowstyle="-", lw=0.65, color="#555555"),
            )

    ax_r.set_xlim(-0.046, 0.106)
    ax_r.set_ylim(-0.225, 0.098)

    # Explicit 4-quadrant labels with denominator 44 in unobstructed corners
    add_badge(ax_r, 0.03, 0.97, f"Top-left (\u2212 to + flip):\n{rc['n_n2p']}/{n}", ha="left", va="top", fontsize=7.5, ec=ORANGE)
    add_badge(ax_r, 0.97, 0.97, f"Top-right (stay > 0):\n{rc['n_stay_pos']}/{n}", ha="right", va="top", fontsize=7.5, ec=BLUE)
    add_badge(ax_r, 0.03, 0.035, f"Bottom-left (stay < 0):\n{rc['n_stay_neg']}/{n}", ha="left", va="bottom", fontsize=7.5, ec=GRAY)
    add_badge(
        ax_r,
        0.97,
        0.035,
        f"Bottom-right (+ to \u2212 flip):\n{rc['n_p2n']}/{n} (exact zeros: {rc['zeros']}/{n})",
        ha="right",
        va="bottom",
        fontsize=7.5,
        ec=RED,
    )

    shared_handles = [
        Line2D([0], [0], marker="o", color="w", label=f"Flip (+ to \u2212): {rc['n_p2n']}/{n}", markerfacecolor=RED, markeredgecolor="black", markersize=6.8),
        Line2D([0], [0], marker="D", color="w", label=f"Flip (\u2212 to +): {rc['n_n2p']}/{n}", markerfacecolor=ORANGE, markeredgecolor="black", markersize=6.8),
        Line2D([0], [0], marker="s", color="w", label=f"Stay G > 0: {rc['n_stay_pos']}/{n}", markerfacecolor=BLUE, markeredgecolor="black", markersize=6.5),
        Line2D([0], [0], marker="^", color="w", label=f"Stay G < 0: {rc['n_stay_neg']}/{n}", markerfacecolor=GRAY, markeredgecolor="black", markersize=7.0),
        Line2D([0], [0], marker="P", color="w", label=f"Group mean ({fmt_signed(mean_g0, 4)} \u2192 {fmt_signed(mean_g1, 4)})", markerfacecolor=PURPLE, markeredgecolor="black", markersize=8.0),
        Line2D([0], [0], color=PURPLE, linestyle="-.", lw=1.3, label="Equal gain (y = x, panel a)"),
    ]
    fig.legend(
        handles=shared_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.948),
        ncol=6,
        fontsize=7.8,
        frameon=False,
    )

    fig.suptitle(
        "BioTISR C20 Microtubules: Simultaneous HF15 Gain and Model Rank Reversal (Aniso vs Two-Stage, Classic \u2192 H0)",
        fontsize=12.5,
        y=0.988,
    )
    fig.text(
        0.01,
        0.006,
        "Each point is one formal C20 field (n = 44, 3 seeds 42/123/2026 averaged within field; clipped same-exposure proxy reference, HF15: 0.15\u20130.30 cyc/HR px). "
        "Color/marker encoding is shared across panels.",
        fontsize=7.9,
        color="#333333",
    )

    out_path = OUT_DIR / "f01_gain_rank_comparison.png"
    export_figure(fig, out_path, rect=(0.0, 0.028, 1.0, 0.910))

    return {
        "path": str(out_path.relative_to(PROJECT_ROOT).as_posix()),
        "n_fields": n,
        "both_up": n_both_up,
        "two_gains_more": n_two_more,
        "pos_to_neg": rc["n_p2n"],
        "neg_to_pos": rc["n_n2p"],
        "stay_pos": rc["n_stay_pos"],
        "stay_neg": rc["n_stay_neg"],
        "unchanged": rc["n_unchanged"],
        "intersection_both_up_and_p2n": n_both_up_and_p2n,
        "intersection_both_up_and_n2p": n_both_up_and_n2p,
        "intersection_both_up_and_stay": n_both_up_and_stay,
        "mean_g_classic": mean_g0,
        "mean_g_h0": mean_g1,
        "mean_I": float(inter.mean()),
        "exact_zeros": rc["zeros"] + gain_zeros,
    }


def plot_f02(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    t_two = np.array([r["a_triad_Two_hf15"] for r in records], dtype=np.float64)
    t_mw = np.array([r["a_triad_MW_no_hf_hf15"] for r in records], dtype=np.float64)
    h_two = np.array([r["a_hifi_Two_hf15"] for r in records], dtype=np.float64)
    h_mw = np.array([r["a_hifi_MW_no_hf_hf15"] for r in records], dtype=np.float64)

    g_triad = t_mw - t_two
    g_h0 = h_mw - h_two
    inter = g_h0 - g_triad

    rc = classify_rank_change(g_triad, g_h0)
    inter_zeros = int(np.sum(inter == 0.0))
    mean_g0 = float(g_triad.mean())
    mean_g1 = float(g_h0.mean())
    mean_i = float(inter.mean())

    # Cross-check against frozen numbers
    assert n == 44 and rc["zeros"] == 0 and inter_zeros == 0
    assert rc["n_p2n"] == 18 and rc["n_n2p"] == 0 and rc["n_unchanged"] == 26
    assert abs(mean_g0 - 0.010905) < 1e-5 and abs(mean_g1 - (-0.017958)) < 1e-5

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.8, 5.8))

    cat_specs = [
        ("pos_to_neg", f"Flip (+ to \u2212): {rc['n_p2n']}/{n}", RED, "o", 40, 4),
        ("neg_to_pos", f"Flip (\u2212 to +): {rc['n_n2p']}/{n}", ORANGE, "D", 48, 5),
        ("stay_pos", f"Stay G > 0: {rc['n_stay_pos']}/{n}", BLUE, "s", 38, 3),
        ("stay_neg", f"Stay G < 0: {rc['n_stay_neg']}/{n}", GRAY, "^", 42, 3),
    ]

    shared_ylim = (-0.112, 0.098)

    # Left panel: Paired per-field change from Shared Triad to Shared H0 + group means
    style_panel(
        ax_l,
        "(a) Paired G transition without Classic (Triad \u2192 H0)",
        f"MW_no_hf \u2212 Two, n = {n} fields; mean {fmt_signed(mean_g0, 5)} \u2192 {fmt_signed(mean_g1, 5)}",
        "Shared carrier source (model pair: MW_no_hf vs Two-stage)",
        "Contrast G = HF15(MW_no_hf) \u2212 HF15(Two)",
        zero_x=False,
        zero_y=True,
    )
    for idx in range(n):
        if rc["pos_to_neg"][idx]:
            col, alpha, lw, zo = RED, 0.55, 1.0, 3
        elif rc["stay_pos"][idx]:
            col, alpha, lw, zo = BLUE, 0.35, 0.8, 2
        else:
            col, alpha, lw, zo = GRAY, 0.35, 0.8, 2
        ax_l.plot([0.0, 1.0], [g_triad[idx], g_h0[idx]], color=col, alpha=alpha, linewidth=lw, zorder=zo)

    for key, _, col, mk, sz, zo in cat_specs:
        mask = rc[key]
        if np.any(mask):
            ax_l.scatter(np.zeros(int(np.sum(mask))), g_triad[mask], c=col, marker=mk, s=sz - 6, alpha=0.85, edgecolors="black", linewidths=0.4, zorder=zo)
            ax_l.scatter(np.ones(int(np.sum(mask))), g_h0[mask], c=col, marker=mk, s=sz - 6, alpha=0.85, edgecolors="black", linewidths=0.4, zorder=zo)

    # Group mean trajectory
    ax_l.plot([0.0, 1.0], [mean_g0, mean_g1], color=PURPLE, linewidth=2.6, zorder=6)
    ax_l.scatter([0.0, 1.0], [mean_g0, mean_g1], c=PURPLE, marker="P", s=105, edgecolors="black", linewidths=0.9, zorder=7)
    ax_l.annotate(
        f"Mean:\n{fmt_signed(mean_g0, 5)}",
        (0.0, mean_g0),
        xytext=(-14, 10),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color=PURPLE,
    )
    ax_l.annotate(
        f"Mean:\n{fmt_signed(mean_g1, 5)}",
        (1.0, mean_g1),
        xytext=(14, -10),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=8.3,
        fontweight="bold",
        color=PURPLE,
    )
    ax_l.set_xticks([0.0, 1.0], ["Shared Triad\n(blind triad search)", "Shared H0\n(HiFi-derived)"])
    ax_l.set_xlim(-0.38, 1.38)
    ax_l.set_ylim(*shared_ylim)
    add_badge(
        ax_l,
        0.03,
        0.97,
        f"Mean interaction I = {fmt_signed(mean_i, 5)}\n"
        f"Model pair changed to MW_no_hf vs Two\n"
        f"(Does NOT rule out Classic mismatch in F01)",
        fontsize=7.5,
    )

    # Right panel: Identical definition to F01 right panel
    style_panel(
        ax_r,
        "(b) Sign-flip quadrants: G_Triad vs G_H0",
        f"MW_no_hf \u2212 Two (n = {n}); + to \u2212: {rc['n_p2n']}/{n}, \u2212 to +: {rc['n_n2p']}/{n}, unchanged: {rc['n_unchanged']}/{n}",
        "Start contrast G_Triad = HF15(MW_no_hf) \u2212 HF15(Two)",
        "Target contrast G_H0 = HF15(MW_no_hf) \u2212 HF15(Two)",
        zero_x=True,
        zero_y=True,
    )
    for key, _, col, mk, sz, zo in cat_specs:
        mask = rc[key]
        if np.any(mask):
            ax_r.scatter(
                g_triad[mask],
                g_h0[mask],
                c=col,
                marker=mk,
                s=sz,
                alpha=0.88,
                edgecolors="black",
                linewidths=0.45,
                zorder=zo,
            )

    ax_r.scatter(
        [mean_g0],
        [mean_g1],
        c=PURPLE,
        marker="P",
        s=98,
        edgecolors="black",
        linewidths=0.85,
        zorder=6,
    )

    ax_r.set_xlim(-0.095, 0.088)
    ax_r.set_ylim(*shared_ylim)

    add_badge(ax_r, 0.03, 0.97, f"Top-left (\u2212 to + flip):\n{rc['n_n2p']}/{n}", ha="left", va="top", fontsize=7.5, ec=ORANGE)
    add_badge(ax_r, 0.97, 0.97, f"Top-right (stay > 0):\n{rc['n_stay_pos']}/{n}", ha="right", va="top", fontsize=7.5, ec=BLUE)
    add_badge(ax_r, 0.03, 0.035, f"Bottom-left (stay < 0):\n{rc['n_stay_neg']}/{n}", ha="left", va="bottom", fontsize=7.5, ec=GRAY)
    add_badge(
        ax_r,
        0.97,
        0.035,
        f"Bottom-right (+ to \u2212 flip):\n{rc['n_p2n']}/{n} (exact zeros: {rc['zeros']}/{n})",
        ha="right",
        va="bottom",
        fontsize=7.5,
        ec=RED,
    )

    shared_handles_f02 = [
        Line2D([0], [0], marker="o", color="w", label=f"Flip (+ to \u2212): {rc['n_p2n']}/{n}", markerfacecolor=RED, markeredgecolor="black", markersize=6.8),
        Line2D([0], [0], marker="D", color="w", label=f"Flip (\u2212 to +): {rc['n_n2p']}/{n}", markerfacecolor=ORANGE, markeredgecolor="black", markersize=6.8),
        Line2D([0], [0], marker="s", color="w", label=f"Stay G > 0: {rc['n_stay_pos']}/{n}", markerfacecolor=BLUE, markeredgecolor="black", markersize=6.5),
        Line2D([0], [0], marker="^", color="w", label=f"Stay G < 0: {rc['n_stay_neg']}/{n}", markerfacecolor=GRAY, markeredgecolor="black", markersize=7.0),
        Line2D([0], [0], marker="P", color="w", label=f"Group mean ({fmt_signed(mean_g0, 5)} \u2192 {fmt_signed(mean_g1, 5)})", markerfacecolor=PURPLE, markeredgecolor="black", markersize=8.0),
    ]
    fig.legend(
        handles=shared_handles_f02,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.948),
        ncol=5,
        fontsize=7.9,
        frameon=False,
    )

    fig.suptitle(
        "BioTISR C20 Control Without Classic Carriers: MW_no_hf vs Two-Stage Under Shared Triad \u2192 H0",
        fontsize=12.5,
        y=0.988,
    )
    fig.text(
        0.01,
        0.006,
        "Note: Model pair is MW_no_hf (Runs 167/192/196) vs Two-stage (Runs 138/141/142), n = 44 formal C20 fields (3-seed mean). "
        "Because the compared model pair differs from Aniso vs Two, this control does not exclude Classic window mismatch in F01.",
        fontsize=7.9,
        color="#333333",
    )

    out_path = OUT_DIR / "f02_triad_comparison.png"
    export_figure(fig, out_path, rect=(0.0, 0.028, 1.0, 0.910))

    return {
        "path": str(out_path.relative_to(PROJECT_ROOT).as_posix()),
        "n_fields": n,
        "mean_g_triad": mean_g0,
        "mean_g_h0": mean_g1,
        "mean_I": mean_i,
        "pos_to_neg": rc["n_p2n"],
        "neg_to_pos": rc["n_n2p"],
        "stay_pos": rc["n_stay_pos"],
        "stay_neg": rc["n_stay_neg"],
        "unchanged": rc["n_unchanged"],
        "exact_zeros": rc["zeros"] + inter_zeros,
    }


def plot_f03(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    cells = [r["cell_id"] for r in records]
    g_cl = np.array([r["a_classic_Aniso_hf15"] - r["a_classic_Two_hf15"] for r in records], dtype=np.float64)
    g_h0 = np.array([r["a_hifi_Aniso_hf15"] - r["a_hifi_Two_hf15"] for r in records], dtype=np.float64)
    g_h1 = np.array([r["b_Aniso1"] - r["b_Two1"] for r in records], dtype=np.float64)
    g_h0_b = np.array([r["b_Aniso0"] - r["b_Two0"] for r in records], dtype=np.float64)

    # Direct contrasts against shared Classic start (NO addition of two interactions)
    i_h0 = g_h0 - g_cl
    i_h1 = g_h1 - g_cl
    d60_h0 = np.array([r["d60_H0"] for r in records], dtype=np.float64)
    d60_h1 = np.array([r["d60_H1"] for r in records], dtype=np.float64)

    # Single-factor H0 -> H1 from B (computed purely for report verification, never added to i_h0)
    i_b_single = g_h1 - g_h0_b
    rc_b_single = classify_rank_change(g_h0_b, g_h1)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6))

    summary_out: dict[str, Any] = {
        "n_fields": n,
        "b_single_factor_H0_to_H1": {
            "mean_G0": float(g_h0_b.mean()),
            "mean_G1": float(g_h1.mean()),
            "mean_I": float(i_b_single.mean()),
            "pos_to_neg": rc_b_single["n_p2n"],
            "neg_to_pos": rc_b_single["n_n2p"],
            "unchanged": rc_b_single["n_unchanged"],
        },
        "conditions": {},
    }

    cond_specs = [
        (0, "H0", "Classic \u2192 H0 (65 nm setting)", d60_h0, g_h0, i_h0, 17, -0.066, -0.031),
        (1, "H1", "Classic \u2192 H1 (61.18 nm pixel-corrected)", d60_h1, g_h1, i_h1, 27, 0.053, -0.049),
    ]

    for col_idx, tag, cond_label, d60, g_end, iv, exp_n_le, exp_rho_le, exp_rho_gt in cond_specs:
        rc = classify_rank_change(g_cl, g_end)
        m_le = d60 <= 5.0
        m_gt = d60 > 5.0
        n_le = int(np.sum(m_le))
        n_gt = int(np.sum(m_gt))
        assert n_le == exp_n_le and n_le + n_gt == n
        assert int(np.sum(m_le & rc["pos_to_neg"])) == n_le
        assert int(np.sum(iv == 0.0)) == 0 and rc["zeros"] == 0

        rho_le = float(spearmanr(d60[m_le], iv[m_le]).statistic)
        rho_gt = float(spearmanr(d60[m_gt], iv[m_gt]).statistic)
        assert round(rho_le, 3) == exp_rho_le
        assert round(rho_gt, 3) == exp_rho_gt

        # Sub-categories for full counterexample visibility
        cat_le_p2n = m_le & rc["pos_to_neg"]
        cat_gt_p2n = m_gt & rc["pos_to_neg"]
        cat_ce_stay_neg_i = (~rc["pos_to_neg"]) & (~rc["neg_to_pos"]) & (iv < 0.0)
        cat_ce_stay_pos_i = (~rc["pos_to_neg"]) & (~rc["neg_to_pos"]) & (iv > 0.0)
        cat_ce_n2p = rc["neg_to_pos"]  # also has iv > 0

        assert int(np.sum(cat_le_p2n | cat_gt_p2n | cat_ce_stay_neg_i | cat_ce_stay_pos_i | cat_ce_n2p)) == n

        summary_out["conditions"][tag] = {
            "mean_I_all": float(iv.mean()),
            "n_le_5deg": n_le,
            "n_gt_5deg": n_gt,
            "le_5deg_pos_to_neg": int(np.sum(cat_le_p2n)),
            "le_5deg_I_gt_0": int(np.sum(m_le & (iv > 0.0))),
            "le_5deg_mean_I": float(iv[m_le].mean()),
            "le_5deg_spearman_rho": rho_le,
            "gt_5deg_pos_to_neg": int(np.sum(cat_gt_p2n)),
            "gt_5deg_I_gt_0": int(np.sum(m_gt & (iv > 0.0))),
            "gt_5deg_mean_I": float(iv[m_gt].mean()),
            "gt_5deg_spearman_rho": rho_gt,
            "counterexample_I_gt_0_cells": [cells[i] for i in range(n) if iv[i] > 0.0],
            "counterexample_neg_to_pos_cells": [cells[i] for i in range(n) if cat_ce_n2p[i]],
            "counterexample_unchanged_I_lt_0_cells": [cells[i] for i in range(n) if cat_ce_stay_neg_i[i]],
        }

        # ---------------- Top row: Raw D60 vs I (all 44 fields) ----------------
        ax_top = axes[0, col_idx]
        p_letter_top = "(a)" if col_idx == 0 else "(b)"
        style_panel(
            ax_top,
            f"{p_letter_top} {cond_label}: D60 vs interaction I",
            f"n = {n} fields; D60 \u2264 5\u00b0: {n_le}/{n} (all + to \u2212), D60 > 5\u00b0: {n_gt}/{n}",
            "Angular triad deviation D60 (deg, max |gap \u2212 60\u00b0|)",
            "Interaction I = G_target \u2212 G_Classic (\u0394HF15)",
            zero_x=False,
            zero_y=True,
        )
        ax_top.axvline(5.0, color=PURPLE, linestyle="-.", linewidth=1.2, zorder=2)

        plot_groups = [
            (cat_le_p2n, f"D60 \u2264 5\u00b0, + to \u2212 ({int(np.sum(cat_le_p2n))}/{n_le})", BLUE, "o", 42, 4),
            (cat_gt_p2n, f"D60 > 5\u00b0, + to \u2212 ({int(np.sum(cat_gt_p2n))}/{n_gt})", GRAY, "o", 38, 3),
            (cat_ce_stay_neg_i, f"Counterex.: stay, I < 0 ({int(np.sum(cat_ce_stay_neg_i))})", PURPLE, "^", 46, 4),
            (cat_ce_stay_pos_i, f"Counterex.: stay, I > 0 ({int(np.sum(cat_ce_stay_pos_i))})", RED, "s", 46, 5),
            (cat_ce_n2p, f"Counterex.: \u2212 to +, I > 0 ({int(np.sum(cat_ce_n2p))})", ORANGE, "D", 56, 6),
        ]
        for mask, lbl, col, mk, sz, zo in plot_groups:
            if np.any(mask):
                ax_top.scatter(
                    d60[mask],
                    iv[mask],
                    c=col,
                    marker=mk,
                    s=sz,
                    alpha=0.88,
                    edgecolors="black",
                    linewidths=0.45,
                    label=lbl,
                    zorder=zo,
                )

        # Annotate notable counterexamples with clean leader lines in open headroom
        idx_max_pos = int(np.argmax(iv))
        for idx in range(n):
            if cat_ce_n2p[idx]:
                ax_top.annotate(
                    f"Cell {cells[idx]} (\u2212 to +)",
                    (d60[idx], iv[idx]),
                    xytext=(16, 20) if col_idx == 1 else (18, -22),
                    textcoords="offset points",
                    fontsize=7.4,
                    fontweight="bold",
                    color=ORANGE,
                    arrowprops=dict(arrowstyle="-", lw=0.75, color=ORANGE),
                )
            elif idx == idx_max_pos:
                ax_top.annotate(
                    f"Cell {cells[idx]} (max I > 0)",
                    (d60[idx], iv[idx]),
                    xytext=(-52, 18),
                    textcoords="offset points",
                    fontsize=7.4,
                    fontweight="bold",
                    color=RED,
                    arrowprops=dict(arrowstyle="-", lw=0.75, color=RED),
                )

        ax_top.set_xlim(-4.0, 110.0)
        ax_top.set_ylim(-0.245, 0.145)
        ax_top.text(6.3, 0.132, "D60 = 5\u00b0\nthreshold", fontsize=7.6, color=PURPLE, fontweight="bold", va="top")
        add_badge(
            ax_top,
            0.97,
            0.97,
            f"D60 \u2264 5\u00b0: {n_le}/{n} (+ to \u2212: {n_le}/{n_le}, I > 0: 0)\n"
            f"D60 > 5\u00b0: {n_gt}/{n} (+ to \u2212: {int(np.sum(cat_gt_p2n))}/{n_gt}, I > 0: {int(np.sum(iv > 0))})\n"
            f"Stay, I < 0: {int(np.sum(cat_ce_stay_neg_i))} | Stay, I > 0: {int(np.sum(cat_ce_stay_pos_i))} | \u2212 to +: {int(np.sum(cat_ce_n2p))}\n"
            f"Retrospective stratification (no global fit line)",
            ha="right",
            va="top",
            fontsize=7.25,
        )

        # ---------------- Bottom row: Within-stratum rank scatter ----------------
        ax_bot = axes[1, col_idx]
        p_letter_bot = "(c)" if col_idx == 0 else "(d)"
        style_panel(
            ax_bot,
            f"{p_letter_bot} {tag} within-stratum rank relation (no global fit)",
            f"\u2264 5\u00b0: n = {n_le}, \u03c1 = {fmt_signed(rho_le, 3)} | > 5\u00b0: n = {n_gt}, \u03c1 = {fmt_signed(rho_gt, 3)}",
            f"Within-stratum D60 integer rank (left: 1..{n_le} for \u2264 5\u00b0; right: 1..{n_gt} for > 5\u00b0)",
            "Within-stratum normalized I rank (r_I \u2212 1)/(n_g \u2212 1)",
            zero_x=False,
            zero_y=False,
        )

        # Map left stratum (<=5 deg) to x in [1, n_le] and right stratum (>5 deg) to x in [n_le + 4, n_le + 3 + n_gt]
        gap_x = 4.0
        sep_x = n_le + 0.5 * (gap_x + 1.0)
        ax_bot.axvline(sep_x, color="black", linestyle="-", linewidth=0.85, zorder=2)
        ax_bot.axhline(0.5, color="black", linestyle="--", linewidth=0.9, alpha=0.65, zorder=1)

        # Stratum 1: D60 <= 5 deg
        rk_d60_le = rankdata(d60[m_le], method="average")
        rk_i_le = (rankdata(iv[m_le], method="average") - 1.0) / max(n_le - 1, 1)
        ax_bot.scatter(
            rk_d60_le,
            rk_i_le,
            c=BLUE,
            marker="o",
            s=42,
            alpha=0.88,
            edgecolors="black",
            linewidths=0.45,
            zorder=4,
        )

        # Stratum 2: D60 > 5 deg (keep counterexample coloring!)
        idx_gt = np.where(m_gt)[0]
        rk_d60_gt = rankdata(d60[m_gt], method="average") + n_le + gap_x
        rk_i_gt = (rankdata(iv[m_gt], method="average") - 1.0) / max(n_gt - 1, 1)
        for local_k, global_i in enumerate(idx_gt):
            if cat_ce_n2p[global_i]:
                c_pt, m_pt, s_pt, z_pt = ORANGE, "D", 54, 6
            elif cat_ce_stay_pos_i[global_i]:
                c_pt, m_pt, s_pt, z_pt = RED, "s", 44, 5
            elif cat_ce_stay_neg_i[global_i]:
                c_pt, m_pt, s_pt, z_pt = PURPLE, "^", 44, 5
            else:
                c_pt, m_pt, s_pt, z_pt = GRAY, "o", 38, 4
            ax_bot.scatter(
                [rk_d60_gt[local_k]],
                [rk_i_gt[local_k]],
                c=c_pt,
                marker=m_pt,
                s=s_pt,
                alpha=0.88,
                edgecolors="black",
                linewidths=0.45,
                zorder=z_pt,
            )

        mid_le = 0.5 * (1 + n_le)
        mid_gt = n_le + gap_x + 0.5 * (1 + n_gt)
        xticks = [1, round(mid_le), n_le, int(n_le + gap_x + 1), int(round(mid_gt)), int(n_le + gap_x + n_gt)]
        xtick_labels = [
            "1",
            f"{int(round(mid_le))}",
            f"{n_le}",
            "1",
            f"{int(round(0.5 * (1 + n_gt)))}",
            f"{n_gt}",
        ]
        ax_bot.set_xticks(xticks, xtick_labels)
        ax_bot.set_xlim(-1.0, n_le + gap_x + n_gt + 2.0)
        ax_bot.set_ylim(-0.08, 1.24)
        ax_bot.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])

        add_badge(
            ax_bot,
            mid_le,
            1.19,
            f"D60 \u2264 5\u00b0 (n = {n_le})\nSpearman \u03c1 = {fmt_signed(rho_le, 3)}",
            ha="center",
            va="top",
            fontsize=7.6,
            transform_axes=False,
            ec=BLUE,
        )
        add_badge(
            ax_bot,
            mid_gt,
            1.19,
            f"D60 > 5\u00b0 (n = {n_gt})\nSpearman \u03c1 = {fmt_signed(rho_gt, 3)}",
            ha="center",
            va="top",
            fontsize=7.6,
            transform_axes=False,
            ec=GRAY,
        )

    # Legend for counterexample symbols at figure level between/below panels
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="\u2264 5\u00b0 (+ to \u2212)", markerfacecolor=BLUE, markeredgecolor="black", markersize=6.5),
        Line2D([0], [0], marker="o", color="w", label="> 5\u00b0 (+ to \u2212)", markerfacecolor=GRAY, markeredgecolor="black", markersize=6.5),
        Line2D([0], [0], marker="^", color="w", label="Counterex.: stay, I < 0", markerfacecolor=PURPLE, markeredgecolor="black", markersize=6.8),
        Line2D([0], [0], marker="s", color="w", label="Counterex.: stay, I > 0", markerfacecolor=RED, markeredgecolor="black", markersize=6.5),
        Line2D([0], [0], marker="D", color="w", label="Counterex.: \u2212 to +, I > 0 (Cell 022)", markerfacecolor=ORANGE, markeredgecolor="black", markersize=6.8),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=5,
        fontsize=8.0,
        frameon=False,
    )

    fig.suptitle(
        "BioTISR C20 Geometric Triad Stratification (D60) and Counterexamples: Shared Classic \u2192 H0 vs H1",
        fontsize=12.6,
        y=0.988,
    )
    fig.text(
        0.01,
        0.005,
        "Note: H0 and H1 reuse the same 44 C20 fields against shared Classic start (direct G_target \u2212 G_Classic; never summed). "
        "D60 is retrospective carrier-gap deviation from 60\u00b0 (not true k, not a predictor, not independent validation).",
        fontsize=7.9,
        color="#333333",
    )

    out_path = OUT_DIR / "f03_d60_comparison.png"
    export_figure(fig, out_path, rect=(0.0, 0.025, 1.0, 0.932))
    summary_out["path"] = str(out_path.relative_to(PROJECT_ROOT).as_posix())
    return summary_out


def main() -> None:
    configure_style()
    hashes = verify_frozen_environment()
    records = load_and_join_frozen_data()

    res_f01 = plot_f01(records)
    res_f02 = plot_f02(records)
    res_f03 = plot_f03(records)

    # Re-verify DB hashes after plotting to prove zero side effects
    hashes_after = verify_frozen_environment()
    assert hashes == hashes_after

    summary = {
        "hashes": hashes,
        "f01": res_f01,
        "f02": res_f02,
        "f03": res_f03,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
