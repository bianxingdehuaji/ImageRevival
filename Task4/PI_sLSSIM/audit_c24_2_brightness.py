"""C24-2: Disentangle directional brightness/pedestal distribution shift from
directional spatial modulation and intra-direction phase differences.
Frozen inference on BioSR Task4 val (16 fields: 8 CCPs, 8 Microtubules) across
Task3 run 13 and Task4 L1 full9 runs 17, 94, 100. No weight updates.
"""
from pathlib import Path
import argparse
import json
import sqlite3
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity
import tifffile
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Task4.PI_sLSSIM.audit_external import ev, sites, profiles, detect, splits

OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "audit_c24_2_brightness"


def fit_affine_1d(src: np.ndarray, dst: np.ndarray) -> tuple[float, float]:
    """Fit least-squares gain*src + bias to match dst spatially."""
    s_mean = float(src.mean())
    d_mean = float(dst.mean())
    s_var = float(np.mean((src - s_mean) ** 2))
    if s_var < 1e-12:
        return 1.0, d_mean - s_mean
    cov = float(np.mean((src - s_mean) * (dst - d_mean)))
    gain = cov / s_var
    bias = d_mean - gain * s_mean
    return gain, bias


def fit_moment_1d(src: np.ndarray, dst: np.ndarray) -> tuple[float, float]:
    """Match mean and standard deviation of src to dst (strictly non-spatial moment transfer)."""
    s_mean, s_std = float(src.mean()), float(src.std())
    d_mean, d_std = float(dst.mean()), float(dst.std())
    gain = d_std / max(s_std, 1e-12)
    bias = d_mean - gain * s_mean
    return gain, bias


def build_c24_2_variants(x_norm: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """x_norm is [3, 3, 502, 502] already normalized by the original 9-frame min/max.
    All 3 phases within each direction share the exact same scalar transform so no
    artificial intra-direction phase differences are created.
    """
    dc = x_norm.mean(axis=1, keepdims=True)  # [3, 1, 502, 502]
    avg_2d = x_norm.mean(axis=(0, 1))        # [502, 502]

    # 1. full: original 9 frames
    v_full = x_norm

    # 2. dc3: per-direction 3-phase average repeated 3x
    v_dc3 = np.broadcast_to(dc, x_norm.shape).copy()

    # 3. avg: global 9-frame average repeated 9x (collapses both spatial content AND directional brightness)
    v_avg = np.broadcast_to(avg_2d[None, None, ...], x_norm.shape).copy()

    # 4. avg_add_match: global spatial average + per-direction additive mean offset (pedestal only)
    dir_means = x_norm.mean(axis=(1, 2, 3), keepdims=True)
    global_mean = float(x_norm.mean())
    v_avg_add = np.broadcast_to(avg_2d[None, None, ...] + (dir_means - global_mean), x_norm.shape).copy()

    # 5. avg_moment_match: global spatial average rescaled per direction to match exact (mean_d, std_d)
    # Zero directional anisotropic spatial content, purely restoring per-direction scalar moments!
    v_avg_mom = np.empty_like(x_norm)
    gains_m, biases_m = [], []
    for d in range(3):
        g_m, b_m = fit_moment_1d(avg_2d, dc[d, 0])
        gains_m.append(g_m)
        biases_m.append(b_m)
        v_avg_mom[d] = g_m * avg_2d[None, ...] + b_m

    # 6. avg_lsq_match: global spatial average linearly regressed onto each direction's DC_d
    v_avg_lsq = np.empty_like(x_norm)
    for d in range(3):
        g_l, b_l = fit_affine_1d(avg_2d, dc[d, 0])
        v_avg_lsq[d] = g_l * avg_2d[None, ...] + b_l

    # 7. dc3_eq: keep each direction's true spatial DC_d, but equalize directional (mean, std) to global avg_2d
    v_dc3_eq = np.empty_like(x_norm)
    v_full_eq = np.empty_like(x_norm)
    for d in range(3):
        g_inv, b_inv = fit_moment_1d(dc[d, 0], avg_2d)
        v_dc3_eq[d] = g_inv * dc[d] + b_inv
        # Shared transform across the 3 phases of direction d preserves exact relative phase modulation
        v_full_eq[d] = g_inv * x_norm[d] + b_inv

    # 8. dc3_swap_gain: keep true directional spatial content (equalized), then impose cyclic wrong direction brightness
    v_dc3_swap = np.empty_like(x_norm)
    for d in range(3):
        wrong_d = (d + 1) % 3
        v_dc3_swap[d] = gains_m[wrong_d] * v_dc3_eq[d] + biases_m[wrong_d]

    return [
        ("full", v_full),
        ("dc3", v_dc3),
        ("avg", v_avg),
        ("avg_add_match", v_avg_add),
        ("avg_moment_match", v_avg_mom),
        ("avg_lsq_match", v_avg_lsq),
        ("dc3_eq", v_dc3_eq),
        ("full_eq", v_full_eq),
        ("dc3_swap_gain", v_dc3_swap),
    ]


def eval_runs(run_ids: list[int]) -> list[dict]:
    db = sqlite3.connect((PROJECT_ROOT / "db/sim_experiments.db").as_uri() + "?mode=ro", uri=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    val_root = PROJECT_ROOT / "datasets" / "Task4" / "val"
    raw_files = sorted((val_root / "raw").glob("*.tif"))

    records = []
    for rid in run_ids:
        rel_ckpt = db.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=?", (rid,)).fetchone()[0]
        model, cfg = ev.load_entry_model(PROJECT_ROOT / rel_ckpt, device)
        assert cfg["input_mode"] == "full9" and not cfg["frame_equalize"]

        for f in raw_files:
            raw_u16 = tifffile.imread(f).astype(np.float64).reshape(3, 3, 502, 502)
            x_norm = (raw_u16 - raw_u16.min()) / (raw_u16.max() - raw_u16.min())
            gt = ev.load_grayscale_2d(val_root / "gt" / f.name)
            is_mt = "Microtubules" in f.name
            if is_mt:
                a_sites, b_sites, _ = sites(gt)

            win = np.outer(np.hanning(len(gt)), np.hanning(len(gt)))
            freq = np.fft.fftfreq(len(gt))
            rad = np.hypot(freq[:, None], freq[None, :])
            band = (rad >= 0.15) & (rad < 0.25)

            def spec_band(img: np.ndarray) -> np.ndarray:
                return np.fft.fft2((img - img.mean()) * win)[band]

            tgt_spec = spec_band(gt)
            variants = build_c24_2_variants(x_norm)
            res = {}
            base_pred = None
            ref_hit = None
            ref_fp = None

            for key, v in variants:
                clip_rate = float(np.mean((v < 0.0) | (v > 1.0)))
                v_clipped = np.clip(v, 0.0, 1.0).reshape(9, 502, 502).astype(np.float32)
                aligned = ev.align_raw_stack_to_size(v_clipped, 1004, 1004)
                pred = ev.infer_tiled_raised_cosine(
                    model,
                    aligned,
                    device=device,
                    psf_sigma_px=cfg["psf_sigma"],
                    input_mode="full9",
                    frame_equalize=False,
                )
                if key == "full":
                    base_pred = pred
                sp = spec_band(pred)
                psnr_val = float(-10.0 * np.log10(np.mean((pred - gt) ** 2)))
                ssim_val = float(structural_similarity(gt, pred, data_range=1.0))
                berr = float(np.linalg.norm(sp - tgt_spec) / np.linalg.norm(tgt_spec))
                bcorr = float(np.vdot(sp, tgt_spec).real / (np.linalg.norm(sp) * np.linalg.norm(tgt_spec)))
                mae_base = float(np.mean(np.abs(pred - base_pred)))
                row = [psnr_val, ssim_val, berr, bcorr, mae_base, clip_rate]

                if is_mt:
                    hit = detect(profiles(pred, a_sites), a_sites[3] - a_sites[2])["hit"]
                    fp = splits(profiles(pred, b_sites)[:, :17])
                    if key == "full":
                        ref_hit = hit
                        ref_fp = fp
                    row.extend([
                        int(hit.sum()),
                        int((hit & ~ref_hit).sum()),
                        int((ref_hit & ~hit).sum()),
                        int(fp.sum()),
                        int(len(hit)),
                        int(len(fp)),
                        int((fp & ~ref_fp).sum()),
                    ])
                res[key] = row

            rec = {"run": rid, "cell": f.stem, "kind": "Microtubules" if is_mt else "CCPs", "metrics": res}
            records.append(rec)
            print("FIELD", json.dumps(rec), flush=True)
    return records


def summarize_and_plot(records: list[dict]) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cells = sorted({r["cell"] for r in records})
    ccp_cells = [c for c in cells if c.startswith("CCPs")]
    mt_cells = [c for c in cells if c.startswith("Microtubules")]
    keys = list(records[0]["metrics"].keys())

    by_rc = {(r["run"], r["cell"]): r["metrics"] for r in records}
    rng = np.random.default_rng(2402)
    draws_all = rng.integers(len(cells), size=(10000, len(cells)))

    summary_out = {}
    for label, run_group in [("Task3_run13", [13]), ("Task4_L1_3seeds", [17, 94, 100])]:
        if not all((r, cells[0]) in by_rc for r in run_group):
            continue
        group_table = {}
        base_arr = np.array([[by_rc[(r, c)]["full"][:6] for c in cells] for r in run_group], dtype=np.float64)
        base_field = base_arr.mean(axis=0)  # [16, 6]

        print(f"=== {label} ===")
        print("full_abs_all", base_field.mean(0).round(6).tolist(),
              "CCP", base_field[:8].mean(0)[:4].round(6).tolist(),
              "MT", base_field[8:].mean(0)[:4].round(6).tolist())

        for k in keys:
            arr = np.array([[by_rc[(r, c)][k][:6] for c in cells] for r in run_group], dtype=np.float64)
            f_arr = arr.mean(axis=0)
            diff = f_arr - base_field
            ci_psnr = np.quantile(diff[draws_all, 0].mean(1), [0.025, 0.975]).round(5).tolist()
            mt_struct = np.array([[by_rc[(r, c)][k][6:] for c in mt_cells] for r in run_group], dtype=np.int64).sum((0, 1))
            entry = {
                "all_delta": diff.mean(0).round(6).tolist(),
                "ccp_delta": diff[:8].mean(0)[:4].round(6).tolist(),
                "mt_delta": diff[8:].mean(0)[:4].round(6).tolist(),
                "psnr_ci95": ci_psnr,
                "mt_hits": int(mt_struct[0]),
                "mt_gain": int(mt_struct[1]),
                "mt_lost": int(mt_struct[2]),
                "mt_new_fp": int(mt_struct[6]),
            }
            group_table[k] = entry
            print(k, json.dumps(entry), flush=True)

        # Quantify fraction of (dc3 - avg) gap explained purely by scalar directional brightness moments
        gap_all = group_table["dc3"]["all_delta"][0] - group_table["avg"]["all_delta"][0]
        rec_mom_all = group_table["avg_moment_match"]["all_delta"][0] - group_table["avg"]["all_delta"][0]
        rec_lsq_all = group_table["avg_lsq_match"]["all_delta"][0] - group_table["avg"]["all_delta"][0]
        gap_mt = group_table["dc3"]["mt_delta"][0] - group_table["avg"]["mt_delta"][0]
        rec_mom_mt = group_table["avg_moment_match"]["mt_delta"][0] - group_table["avg"]["mt_delta"][0]
        print(
            f"RECOVERY {label}: All moment={100*rec_mom_all/gap_all:.2f}%, lsq={100*rec_lsq_all/gap_all:.2f}%; "
            f"MT moment={100*rec_mom_mt/gap_mt:.2f}%",
            flush=True,
        )
        summary_out[label] = group_table

    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), sharey=True)
    plot_keys = ["dc3", "avg", "avg_add_match", "avg_moment_match", "avg_lsq_match", "dc3_eq", "full_eq", "dc3_swap_gain"]
    plot_labels = ["DC3", "Global Avg", "Avg +\nAdd Offset", "Avg +\nDir Moments", "Avg +\nDir Affine", "DC3\nEqualized", "Full9\nEqualized", "DC3\nSwapped Gain"]
    for ax, (label, title) in zip(axes, [("Task3_run13", "Task3 Baseline (Run 13)"), ("Task4_L1_3seeds", "Task4 L1 Full9 (Runs 17/94/100)")]):
        gtab = summary_out[label]
        x = np.arange(len(plot_keys))
        ccp_v = [gtab[k]["ccp_delta"][0] for k in plot_keys]
        mt_v = [gtab[k]["mt_delta"][0] for k in plot_keys]
        all_v = [gtab[k]["all_delta"][0] for k in plot_keys]
        ax.bar(x - 0.25, ccp_v, width=0.24, label="CCPs (n=8)", color="#1f77b4")
        ax.bar(x, mt_v, width=0.24, label="Microtubules (n=8)", color="#d62728")
        ax.bar(x + 0.25, all_v, width=0.24, label="All Val (n=16)", color="#2ca02c")
        ax.axhline(0.0, color="black", lw=0.8)
        ax.set_xticks(x, plot_labels, rotation=28, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("ΔPSNR vs Original Full9 (dB)")
    fig.suptitle("C24-2: Separating Directional Brightness Shift from Spatial Modulation")
    fig.tight_layout()
    fig_path = OUT_DIR / "c24_2_brightness_vs_spatial_comparison.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    return fig_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", type=int, default=[13, 17, 94, 100])
    parser.add_argument("--from-log", type=Path, default=None)
    args = parser.parse_args()

    if args.from_log and args.from_log.exists():
        recs = [
            json.loads(line[6:])
            for line in args.from_log.read_text(encoding="utf-8-sig").splitlines()
            if line.startswith("FIELD ")
        ]
    else:
        recs = eval_runs(args.runs)
    fig_path = summarize_and_plot(recs)
    print("FIGURE", fig_path.relative_to(PROJECT_ROOT).as_posix(), flush=True)


if __name__ == "__main__":
    main()
