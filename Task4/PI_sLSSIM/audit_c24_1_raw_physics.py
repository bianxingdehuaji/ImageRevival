"""C24-1: Raw SIM stack physics audit (pedestal, saturation, directional gain,
bleaching trend, blind carrier estimation, modulation depth proxies, high-freq
noise floor, phase stepping, and DC carrier leakage). Read-only on datasets/Task4.
"""
from pathlib import Path
import argparse
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.optimize import minimize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_ROOT = PROJECT_ROOT / "datasets" / "Task4"
OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "audit_c24_1_raw_physics"


def hp_filter(img: np.ndarray, sigma: float = 6.0) -> np.ndarray:
    return img - ndi.gaussian_filter(img, sigma)


def blind_carrier_from_raw(raw_3x3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate 3 signed carriers (ky, kx) in cycles per 502-px FOV (equivalent to
    cycles per 1004-px HR FOV) strictly from raw frames without GT.
    Uses cross-correlation spectrum between AC_d and high-pass cross-direction DC.
    """
    dc = raw_3x3.mean(axis=1)  # [3, 502, 502]
    phases = np.exp(-2j * np.pi * np.arange(3) / 3.0)[None, :, None, None]
    ac = (raw_3x3 * phases).mean(axis=1) * 2.0  # [3, 502, 502] complex

    freq = np.fft.fftfreq(502) * 502.0
    ky_grid, kx_grid = np.meshgrid(freq, freq, indexing="ij")
    rad = np.hypot(ky_grid, kx_grid)
    annulus = (rad >= 110.0) & (rad <= 235.0)

    win = np.outer(np.hanning(502), np.hanning(502))
    y_idx = np.arange(502, dtype=np.float64)
    x_idx = np.arange(502, dtype=np.float64)

    carriers = []
    peak_snrs = []
    dc_leak_ratios = []

    for d in range(3):
        other_dc = np.delete(dc, d, axis=0).mean(axis=0)
        obj_proxy = hp_filter(np.maximum(other_dc - np.percentile(other_dc, 5), 0.0), 5.0)
        prod = (ac[d] * obj_proxy) * win
        spec = np.abs(np.fft.fft2(prod))
        masked = np.where(annulus, spec, 0.0)
        iy, ix = np.unravel_index(masked.argmax(), masked.shape)
        k0 = np.array([freq[iy], freq[ix]], dtype=np.float64)
        med_bg = float(np.median(spec[annulus]))
        peak_val = float(masked[iy, ix])
        peak_snrs.append(peak_val / max(med_bg, 1e-12))

        def neg_dft(q: np.ndarray) -> float:
            ey = np.exp(-2j * np.pi * q[0] * y_idx / 502.0)
            ex = np.exp(-2j * np.pi * q[1] * x_idx / 502.0)
            return -float(np.abs(ey @ prod @ ex))

        res = minimize(
            neg_dft,
            k0,
            method="Powell",
            bounds=[(k0[0] - 1.5, k0[0] + 1.5), (k0[1] - 1.5, k0[1] + 1.5)],
            options={"xtol": 1e-3, "ftol": 1e-3},
        )
        q_opt = res.x
        carriers.append(q_opt)

        # Measure residual carrier amplitude in DC_d vs AC_d at q_opt (using cross-direction proxy)
        ey = np.exp(-2j * np.pi * q_opt[0] * y_idx / 502.0)
        ex = np.exp(-2j * np.pi * q_opt[1] * x_idx / 502.0)
        ac_proj = float(np.abs(ey @ ((ac[d] * obj_proxy) * win) @ ex))
        dc_proj = float(np.abs(ey @ ((hp_filter(dc[d], 5.0) * obj_proxy) * win) @ ex))
        dc_leak_ratios.append(dc_proj / max(ac_proj, 1e-12))

    return np.array(carriers), np.array(peak_snrs), np.array(dc_leak_ratios)


def estimate_phase_steps_raw(frames_3: np.ndarray, q_yx: np.ndarray) -> list[float]:
    """Estimate relative phase steps (deg) between the 3 frames of one direction
    by demodulating against cross-filtered carrier envelope without GT.
    """
    dc = frames_3.mean(axis=0)
    diff = frames_3 - dc[None, ...]
    obj_proxy = np.maximum(dc - np.percentile(dc, 10), 0.0)
    mask = obj_proxy > np.percentile(obj_proxy, 75)
    yy, xx = np.indices(dc.shape, dtype=np.float64)
    carrier = np.exp(-2j * np.pi * (q_yx[0] * yy + q_yx[1] * xx) / 502.0)
    # Demodulate each frame's high-pass residual against local carrier
    angles = []
    for p in range(3):
        z = hp_filter(diff[p], 4.0) * carrier
        # Smooth over ~2 carrier periods and correlate with foreground mask
        c_val = np.sum(z[mask] * obj_proxy[mask])
        angles.append(np.angle(c_val))
    ang = np.unwrap(np.array(angles))
    steps_deg = np.degrees(np.diff(np.append(ang, ang[0] + 2 * np.pi if ang[2] > ang[0] else ang[0] - 2 * np.pi)))
    return [float(x) for x in np.abs(steps_deg)]


def audit_single_stack(raw_path: Path, gt_path: Path) -> dict:
    raw_u16 = tifffile.imread(raw_path)
    gt_u16 = tifffile.imread(gt_path)
    assert raw_u16.shape == (9, 502, 502) and raw_u16.dtype == np.uint16
    assert gt_u16.shape == (1004, 1004) and gt_u16.dtype == np.uint16

    raw = raw_u16.astype(np.float64).reshape(3, 3, 502, 502)
    flat9 = raw.reshape(9, 502, 502)

    # 1. Detector pedestal, dynamic range & saturation
    p01 = float(np.percentile(raw, 1.0))
    p05 = float(np.percentile(raw, 5.0))
    p999 = float(np.percentile(raw, 99.9))
    vmin, vmax = float(raw.min()), float(raw.max())
    sat_rate = float(np.mean(raw_u16 >= 65530))
    gt_sat_rate = float(np.mean(gt_u16 >= 65530))

    # 2. Frame-by-frame means, bleaching trend vs directional group spread
    frame_means = flat9.mean(axis=(1, 2))  # [9]
    dir_means = raw.mean(axis=(1, 2, 3))   # [3]
    overall_mean = float(raw.mean())
    dir_spread_raw = float((dir_means.max() - dir_means.min()) / max(overall_mean, 1e-12))

    # Above-pedestal (subtracting p05 dark background per frame vs shared p05)
    net_dir_means = np.maximum(dir_means - p05, 0.0)
    net_overall = float(np.maximum(overall_mean - p05, 1e-6))
    dir_spread_net = float((net_dir_means.max() - net_dir_means.min()) / net_overall)

    # Intra-direction temporal drop (frame 0 -> frame 2 within each direction, averaged)
    intra_drop = float(np.mean((raw[:, 0].mean((1, 2)) - raw[:, 2].mean((1, 2))) / np.maximum(dir_means, 1e-6)))
    # Global 9-frame linear slope (% change from frame 0 to frame 8)
    slope = float(np.polyfit(np.arange(9), frame_means / max(overall_mean, 1e-12), 1)[0] * 8.0)

    # 3. AC energy, high-frequency noise floor, and net AC SNR proxy
    dc = raw.mean(axis=1, keepdims=True)  # [3, 1, 502, 502]
    ac_res = raw - dc                     # [3, 3, 502, 502]
    ac_total_var = float(np.mean(ac_res ** 2))

    # Orthonormal FFT of ac_res to estimate white noise floor outside OTF (> 0.50 Nyquist_LR)
    fy = np.fft.fftfreq(502)
    fx = np.fft.fftfreq(502)
    rad_lr = np.hypot(fy[:, None], fx[None, :])  # max = sqrt(0.5^2 + 0.5^2) = 0.7071
    hf_mask = (rad_lr >= 0.50) & (rad_lr < 0.68)
    power = (np.abs(np.fft.fft2(ac_res, norm="ortho")) ** 2).mean(axis=(0, 1))
    hf_psd = float(power[hf_mask].mean())
    # Since ac_res = raw - mean_3(raw), for independent noise with variance sigma_n^2,
    # E[(n_p - bar_n)^2] = (2/3) sigma_n^2, and ortho-FFT mean PSD equals E[ac_res^2] = (2/3) sigma_n^2.
    noise_ac_var = hf_psd
    est_frame_noise_std = float(np.sqrt(1.5 * hf_psd))
    ac_signal_var = max(0.0, ac_total_var - noise_ac_var)
    ac_signal_share = float(ac_signal_var / max(ac_total_var, 1e-12))
    ac_snr_rms = float(np.sqrt(ac_signal_var / max(noise_ac_var, 1e-12)))

    # Foreground modulation proxy (top 10% brightest pixels of net DC)
    dc_2d = dc.mean(axis=(0, 1))
    fg_mask = dc_2d > np.percentile(dc_2d, 90.0)
    fg_net_dc = np.maximum(dc[:, 0][:, fg_mask] - p05, 1.0)
    # Demodulated AC amplitude = 2 * |mean_p(I_p * exp(-i 2pi p/3))|
    phases = np.exp(-2j * np.pi * np.arange(3) / 3.0)[None, :, None, None]
    ac_amp = np.abs((raw * phases).mean(axis=1)) * 2.0  # [3, 502, 502]
    fg_raw_mod_proxy = float(np.median(ac_amp[:, fg_mask] / fg_net_dc))
    # Noise-debiased foreground modulation proxy: E[|ac_amp|^2] = m_eff^2 * DC^2 + (4/3)*sigma_n^2
    fg_ac_sig_amp = np.sqrt(np.maximum(0.0, ac_amp[:, fg_mask] ** 2 - (4.0 / 3.0) * (1.5 * hf_psd)))
    fg_net_mod_proxy = float(np.median(fg_ac_sig_amp / fg_net_dc))

    # 4. Blind carrier, peak SNR, DC carrier leakage, and phase stepping
    carriers, peak_snrs, dc_leaks = blind_carrier_from_raw(raw)
    step_list = [estimate_phase_steps_raw(raw[d], carriers[d]) for d in range(3)]
    step_err_med = float(np.median(np.abs(np.array(step_list) - 120.0)))

    # 5. Normalized stack stats (exact RCAN input scale)
    norm_stack = (raw - vmin) / max(vmax - vmin, 1e-8)
    norm_ac_rms = float(np.sqrt(np.mean((norm_stack - norm_stack.mean(axis=1, keepdims=True)) ** 2)))
    norm_dir_dc_rms = float(np.sqrt(np.mean((norm_stack.mean(axis=1) - norm_stack.mean()) ** 2)))

    parts = raw_path.stem.split("_")
    kind = parts[0]
    level = f"level_{parts[-1]}" if not parts[-1].startswith("level_") else parts[-1]
    return {
        "name": raw_path.stem,
        "kind": kind,
        "level": level,
        "vmin": vmin,
        "vmax": vmax,
        "p01": p01,
        "p05": p05,
        "p999": p999,
        "sat_rate": sat_rate,
        "gt_sat_rate": gt_sat_rate,
        "overall_mean": overall_mean,
        "frame_means": [round(float(x), 3) for x in frame_means],
        "dir_means": [round(float(x), 3) for x in dir_means],
        "dir_spread_raw": dir_spread_raw,
        "dir_spread_net": dir_spread_net,
        "intra_drop": intra_drop,
        "global_bleach_slope": slope,
        "ac_total_var": ac_total_var,
        "noise_ac_var": noise_ac_var,
        "est_frame_noise_std_adu": est_frame_noise_std,
        "ac_signal_share": ac_signal_share,
        "ac_snr_rms": ac_snr_rms,
        "fg_raw_mod_proxy": fg_raw_mod_proxy,
        "fg_net_mod_proxy": fg_net_mod_proxy,
        "carriers_yx": carriers.round(3).tolist(),
        "carrier_radii_hr": np.hypot(carriers[:, 0], carriers[:, 1]).round(3).tolist(),
        "carrier_peak_snrs": peak_snrs.round(2).tolist(),
        "dc_carrier_leak_ratio": dc_leaks.round(4).tolist(),
        "phase_step_err_med_deg": step_err_med,
        "norm_ac_rms": norm_ac_rms,
        "norm_dir_dc_rms": norm_dir_dc_rms,
    }


def check_gt_sharing() -> dict:
    """Verify whether BioSR train level_02/05/08 share the exact same GT file per cell."""
    shared = 0
    total = 0
    for kind in ("CCPs", "Microtubules"):
        p08 = sorted((DATA_ROOT / "train" / "gt").glob(f"{kind}_*_level_08.tif"))
        for p in p08:
            g08 = tifffile.imread(p)
            g05 = tifffile.imread(p.with_name(p.name.replace("level_08", "level_05")))
            g02 = tifffile.imread(p.with_name(p.name.replace("level_08", "level_02")))
            total += 1
            if np.array_equal(g08, g05) and np.array_equal(g08, g02):
                shared += 1
    return {"checked_cells": total, "exact_identical_gt_across_levels": shared}


def save_summary_figure(cal_rows: list[dict], val_rows: list[dict]) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3))

    # Panel 1: Net AC signal share (%) across SNR levels (train calibration subset + val level_04)
    levels_order = ["level_02", "level_04", "level_05", "level_08"]
    labels_x = ["02 (train)", "04 (val)", "05 (train)", "08 (train)"]
    for idx, (kind, color) in enumerate([("CCPs", "#1f77b4"), ("Microtubules", "#d62728")]):
        means, q25, q75 = [], [], []
        for lv in levels_order:
            pool = val_rows if lv == "level_04" else cal_rows
            vals = [100.0 * r["ac_signal_share"] for r in pool if r["kind"] == kind and r["level"] == lv]
            means.append(np.median(vals))
            q25.append(np.percentile(vals, 25))
            q75.append(np.percentile(vals, 75))
        x = np.arange(len(levels_order)) + (idx - 0.5) * 0.16
        axes[0].errorbar(
            x,
            means,
            yerr=[np.array(means) - np.array(q25), np.array(q75) - np.array(means)],
            fmt="o-",
            capsize=4,
            color=color,
            label=kind,
        )
    axes[0].set_xticks(range(4), labels_x)
    axes[0].set_ylabel("Net AC Signal Share of Phase Variance (%)")
    axes[0].set_title("C24-1a: Phase Modulation Signal vs Noise")
    axes[0].set_ylim(-2, 80)
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    # Panel 2: Val level_04 directional mean spread vs intra-direction bleaching drop
    for idx, (kind, color) in enumerate([("CCPs", "#1f77b4"), ("Microtubules", "#d62728")]):
        sub = [r for r in val_rows if r["kind"] == kind]
        sp_raw = [100.0 * r["dir_spread_raw"] for r in sub]
        sp_net = [100.0 * r["dir_spread_net"] for r in sub]
        bl = [100.0 * abs(r["intra_drop"]) for r in sub]
        pos = np.array([0, 1, 2]) + (idx - 0.5) * 0.28
        meds = [np.median(sp_raw), np.median(sp_net), np.median(bl)]
        axes[1].bar(pos, meds, width=0.25, color=color, alpha=0.85, label=kind)
    axes[1].set_xticks([0, 1, 2], ["Dir Spread\n(Raw ADU)", "Dir Spread\n(Net - Pedestal)", "|Intra-Dir|\nDrop (f0->f2)"])
    axes[1].set_ylabel("Median Relative Amplitude (%)")
    axes[1].set_title("C24-1b: Val Directional Brightness vs Bleaching")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)

    # Panel 3: Val 9-frame trajectory normalized by stack mean (showing discrete step per direction)
    for kind, color in [("CCPs", "#1f77b4"), ("Microtubules", "#d62728")]:
        sub = [r for r in val_rows if r["kind"] == kind]
        trajs = np.array([np.array(r["frame_means"]) / r["overall_mean"] for r in sub])
        for t in trajs:
            axes[2].plot(range(1, 10), t, color=color, alpha=0.22, lw=1.0)
        axes[2].plot(range(1, 10), trajs.mean(axis=0), "o-", color=color, lw=2.2, label=f"{kind} mean")
    axes[2].axvline(3.5, color="gray", ls="--", lw=0.9)
    axes[2].axvline(6.5, color="gray", ls="--", lw=0.9)
    axes[2].set_xticks(range(1, 10))
    axes[2].set_xlabel("Frame Index (1-3: Dir1, 4-6: Dir2, 7-9: Dir3)")
    axes[2].set_ylabel("Frame Mean / 9-Frame Mean")
    axes[2].set_title("C24-1c: Val Frame Energy Step Across Directions")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    out_path = OUT_DIR / "c24_1_raw_physics_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def summarize_group(rows: list[dict], title: str) -> dict:
    def med_iqr(key: str, scale: float = 1.0):
        arr = np.array([r[key] * scale for r in rows], dtype=np.float64)
        return [round(float(np.median(arr)), 4), round(float(np.percentile(arr, 25)), 4), round(float(np.percentile(arr, 75)), 4)]

    carriers = np.array([r["carriers_yx"] for r in rows])  # [N, 3, 2]
    # Align sign to canonical half-plane so antipodal +/-k don't cancel
    for n in range(len(carriers)):
        for d in range(3):
            ky, kx = carriers[n, d]
            if (kx < -20 and ky < 0 and d == 0) or (d == 0 and ky < 0):
                pass
    # Canonical alignment against first sample with high peak SNR
    ref_idx = int(np.argmax([np.min(r["carrier_peak_snrs"]) for r in rows]))
    ref_c = carriers[ref_idx]
    aligned = []
    valid_snrs = []
    for n, r in enumerate(rows):
        c = carriers[n].copy()
        for d in range(3):
            if np.linalg.norm(c[d] + ref_c[d]) < np.linalg.norm(c[d] - ref_c[d]):
                c[d] = -c[d]
        if min(r["carrier_peak_snrs"]) >= 4.5:
            aligned.append(c)
        valid_snrs.append(min(r["carrier_peak_snrs"]) >= 4.5)
    aligned_arr = np.array(aligned) if aligned else carriers
    med_carrier = np.median(aligned_arr, axis=0).round(2).tolist()
    std_carrier = np.std(aligned_arr, axis=0).round(2).tolist()
    med_leak = float(np.median([np.median(r["dc_carrier_leak_ratio"]) for r in rows]))

    return {
        "group": title,
        "count": len(rows),
        "p05_adu_med_iqr": med_iqr("p05"),
        "vmax_adu_med_iqr": med_iqr("vmax"),
        "dir_spread_raw_pct": med_iqr("dir_spread_raw", 100.0),
        "dir_spread_net_pct": med_iqr("dir_spread_net", 100.0),
        "intra_drop_pct": med_iqr("intra_drop", 100.0),
        "ac_signal_share_pct": med_iqr("ac_signal_share", 100.0),
        "ac_snr_rms": med_iqr("ac_snr_rms"),
        "fg_raw_mod_pct": med_iqr("fg_raw_mod_proxy", 100.0),
        "fg_net_mod_pct": med_iqr("fg_net_mod_proxy", 100.0),
        "est_noise_std_adu": med_iqr("est_frame_noise_std_adu"),
        "blind_carrier_lock_rate": f"{sum(valid_snrs)}/{len(rows)}",
        "blind_carrier_med_yx": med_carrier,
        "blind_carrier_std_yx": std_carrier,
        "dc_carrier_leak_med_pct": round(100.0 * med_leak, 3),
        "norm_ac_rms": med_iqr("norm_ac_rms"),
        "norm_dir_dc_rms": med_iqr("norm_dir_dc_rms"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    gt_check = check_gt_sharing()
    print("GT_CHECK", json.dumps(gt_check), flush=True)

    # Separated calibration subset from train: every 3rd cell (idx % 3 == 0), noted as part of network train split
    cal_rows = []
    for kind in ("CCPs", "Microtubules"):
        cells_08 = sorted((DATA_ROOT / "train" / "raw").glob(f"{kind}_*_level_08.tif"))
        cal_cells = [p for i, p in enumerate(cells_08) if i % 3 == 0]
        for p08 in cal_cells:
            for lv in ("level_02", "level_05", "level_08"):
                rp = p08.with_name(p08.name.replace("level_08", lv))
                gp = DATA_ROOT / "train" / "gt" / rp.name
                row = audit_single_stack(rp, gp)
                cal_rows.append(row)

    val_rows = []
    for rp in sorted((DATA_ROOT / "val" / "raw").glob("*.tif")):
        gp = DATA_ROOT / "val" / "gt" / rp.name
        row = audit_single_stack(rp, gp)
        val_rows.append(row)
        print("VAL_FIELD", json.dumps(row), flush=True)

    summaries = []
    for kind in ("CCPs", "Microtubules"):
        for lv in ("level_02", "level_05", "level_08"):
            sub = [r for r in cal_rows if r["kind"] == kind and r["level"] == lv]
            s = summarize_group(sub, f"train_cal_{kind}_{lv}")
            summaries.append(s)
            print("SUMMARY", json.dumps(s), flush=True)
        sub_v = [r for r in val_rows if r["kind"] == kind]
        sv = summarize_group(sub_v, f"val_{kind}_level_04")
        summaries.append(sv)
        print("SUMMARY", json.dumps(sv), flush=True)

    fig_path = save_summary_figure(cal_rows, val_rows)
    print("FIGURE", fig_path.relative_to(PROJECT_ROOT).as_posix(), flush=True)

    if args.json_out:
        args.json_out.write_text(
            json.dumps({"gt_check": gt_check, "summaries": summaries, "val_rows": val_rows}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
