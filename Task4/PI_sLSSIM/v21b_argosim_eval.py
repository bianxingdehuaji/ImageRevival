"""v2.1 Phase II: Minimal 18-pass frozen GPU geometric verification on ArgoSIM 465/509 nm slide.

Exact budget: 1 FOV (deterministic 502x502 center crop [224:726, 224:726])
              x 2 frozen models (Two 138/141/142, Aniso 173/195/197)
              x 3 seeds (42, 123, 2026) x 3 carrier sources (Classic, Local, Author)
              = 18 forward passes.
All doublet ROIs and bar orientation angle are locked strictly from the widefield DC
image BEFORE inspecting any model reconstruction. Zero training, zero DB writes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import gaussian_filter, rotate
from scipy.signal import find_peaks

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "Task4" / "PI_sLSSIM"))

from Task4.PI_sLSSIM import run_c32_suite as c
from Task4.PI_sLSSIM.audit_c36_carrier import transferred
from Task4.PI_sLSSIM.c38_gpu import projected
from Task4.PI_sLSSIM.eval_c34_biotisr import predict
from Task4.PI_sLSSIM.eval_c38_external import get_model
from Task4.PI_sLSSIM.eval_c33_optics import optical as wf_optical
from Task4.PI_sLSSIM.v21b_argosim_fetch_check import decode_zarr_array

ARCHIVE_ROOT = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records"
OUT_DIR = ARCHIVE_ROOT / "v2_1_phase2_builder_b" / "argosim_eval"
FIG_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "v21b_argosim_eval"
ARGO_ZARR = (
    PROJECT_ROOT
    / "datasets"
    / "Task4"
    / "external_v21b"
    / "argosim"
    / "2023_08_02_folder=002_argosim_slide"
    / "2023_10_13_11;59;53_sim_reconstruction_dset=sim_blue"
    / "465nm_sim_results.zarr"
)
SIM_DB = PROJECT_ROOT / "db" / "sim_experiments.db"
EXPECTED_SIM_DB_SHA256 = "1bbb6b3ec37c3f701e999a10ea173f4f9ad045344a004695585a268200203643"

RUN_MAP = {
    "Two": [(42, 138), (123, 141), (2026, 142)],
    "Aniso": [(42, 173), (123, 195), (2026, 197)],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def disambiguate_sign(raw_9: np.ndarray, k_unsigned: np.ndarray) -> np.ndarray:
    """Resolve +-k sign strictly from measured AC x highpass(DC) (same rule as C36/C53)."""
    dc, ac = projected(raw_9)
    n = dc.shape[-1]
    win = np.outer(np.hanning(n), np.hanning(n))
    t = np.arange(n)
    out = []
    for d in range(3):
        k = k_unsigned[d]
        ramp = np.exp(-4j * np.pi * (k[0] * t[:, None] + k[1] * t))
        prod = (dc[d] - gaussian_filter(dc[d], 4)) * ac[d] * win
        v_pos = float(abs((prod * ramp).sum()))
        v_neg = float(abs((prod * ramp.conj()).sum()))
        out.append(k if v_pos >= v_neg else -k)
    return np.asarray(out, dtype=np.float64)


def refine_local_box(raw_9: np.ndarray, center_k: np.ndarray, half_bins: float = 4.0, step: float = 0.2) -> np.ndarray:
    """Local +-4-bin search around signed instrument center_k (exact same rule as C53 local)."""
    dc, ac = projected(raw_9)
    n = dc.shape[-1]
    hr_n = 2 * n
    win = np.outer(np.hanning(n), np.hanning(n))
    t = np.arange(n)
    offs = np.arange(-half_bins, half_bins + 1e-9, step) / hr_n
    refined = []
    for d in range(3):
        prod = (dc[d] - gaussian_filter(dc[d], 4)) * ac[d] * win
        cy, cx = float(center_k[d, 0]), float(center_k[d, 1])
        ky_grid = cy + offs
        kx_grid = cx + offs
        ey = np.exp(-4j * np.pi * np.outer(ky_grid, t))  # (M, n)
        ex = np.exp(-4j * np.pi * np.outer(t, kx_grid))  # (n, M)
        resp = np.abs(ey @ prod @ ex)
        iy, ix = np.unravel_index(int(np.argmax(resp)), resp.shape)
        refined.append([float(ky_grid[iy]), float(kx_grid[ix])])
    return np.asarray(refined, dtype=np.float64)


def estimate_bar_angle_from_wf(wf_hr: np.ndarray) -> float:
    """Determine exact ArgoSIM bar orientation strictly from widefield DC FFT."""
    # Central 600x600 window of 1004x1004 widefield DC
    sub = wf_hr[202:802, 202:802]
    sub = (sub - sub.mean()) * np.outer(np.hanning(600), np.hanning(600))
    mag = np.abs(np.fft.fftshift(np.fft.fft2(sub)))
    c0 = 300
    yy, xx = np.ogrid[-c0:c0, -c0:c0]
    rr = np.hypot(yy, xx)
    mask = (rr >= 8) & (rr <= 60)
    # Find dominant spectral streak perpendicular to bars
    iy, ix = np.unravel_index(int(np.argmax(np.where(mask, mag, 0.0))), mag.shape)
    dy, dx = iy - c0, ix - c0
    # Angle of spectral peak (perpendicular to bar direction)
    perp_angle_deg = float(np.degrees(np.arctan2(dy, dx)))
    return perp_angle_deg


def analyze_doublet_ladder(
    img_hr: np.ndarray,
    rot_angle_deg: float,
    wf_bar_centers: list[int],
    hr_px_nm: float = 32.5,
    half_win_px: int = 16,
) -> list[dict[str, Any]]:
    """Measure doublet peak spacing & Michelson dip contrast at pre-locked widefield bar positions."""
    rot = rotate(img_hr, angle=rot_angle_deg, reshape=False, order=3)
    # Average along bar length in central horizontal band (avoiding edges)
    h, w = rot.shape
    prof = rot[h // 2 - 120 : h // 2 + 120, :].mean(axis=0)
    # Subtract local 10th-percentile baseline so dip contrast is physically well-defined
    bg = float(np.percentile(prof, 10))
    prof_pos = np.maximum(prof - bg, 0.0)

    results = []
    for idx, cx in enumerate(wf_bar_centers):
        lo = max(0, cx - half_win_px)
        hi = min(len(prof_pos), cx + half_win_px + 1)
        seg = prof_pos[lo:hi]
        seg_max = float(seg.max()) if seg.size else 0.0
        peaks, _ = find_peaks(seg, prominence=max(0.03 * seg_max, 1e-6), distance=2)
        if len(peaks) >= 2:
            # Pick the two tallest peaks inside the pre-locked bar window
            top2 = sorted(peaks[np.argsort(seg[peaks])[-2:]].tolist())
            p1, p2 = top2[0], top2[1]
            v1, v2 = float(seg[p1]), float(seg[p2])
            valley = float(seg[p1 : p2 + 1].min())
            p_mean = 0.5 * (v1 + v2)
            dip = float((p_mean - valley) / (p_mean + valley + 1e-12))
            spacing_px = float(p2 - p1)
            spacing_nm = spacing_px * hr_px_nm
            resolved_10 = dip >= 0.10
            resolved_20 = dip >= 0.20
        else:
            dip = 0.0
            spacing_px = 0.0
            spacing_nm = 0.0
            resolved_10 = False
            resolved_20 = False
        results.append(
            {
                "bar_idx": idx,
                "wf_center_x_px": int(cx),
                "n_peaks_detected": int(len(peaks)),
                "spacing_px": round(spacing_px, 3),
                "spacing_nm": round(spacing_nm, 2),
                "dip_contrast": round(dip, 4),
                "resolved_dip10": resolved_10,
                "resolved_dip20": resolved_20,
            }
        )
    return results


def main() -> None:
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA GPU required"
    assert sha256_file(SIM_DB) == EXPECTED_SIM_DB_SHA256, "SIM DB SHA mismatch"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load decoded ArgoSIM 465/509 nm data & convert to photon counts (raw - offset) / gain
    attrs = json.loads((ARGO_ZARR / ".zattrs").read_text(encoding="utf-8"))
    raw_full = decode_zarr_array(ARGO_ZARR / "imgs_raw").reshape(3, 3, 950, 950)
    gain = decode_zarr_array(ARGO_ZARR / "gain")
    offset = decode_zarr_array(ARGO_ZARR / "offset")
    phot_full = np.maximum((raw_full - offset) / gain, 0.0).astype(np.float32)

    # Deterministic center crop 502x502 ([224:726, 224:726]), zero resampling
    crop = phot_full[:, :, 224:726, 224:726].reshape(9, 502, 502)
    # Scale to uint16-like dynamic range [0, 65535] for pipeline compatibility
    raw_for_pipe = (crop / max(float(crop.max()), 1e-6) * 65535.0).astype(np.float32)

    dx = float(attrs["dx"])  # 0.065 um
    hr_px_nm = dx * 1000.0 / 2.0  # 32.5 nm / HR px

    # 2. Construct the 3 carrier sources strictly from raw crop & official .zattrs (NO model output!)
    # Convert official (fx, fy) cyc/um -> (ky, kx) cyc/HR px via reverse order * dx / 2
    frqs_guess_um = np.asarray(attrs["frqs_guess"], dtype=np.float64).reshape(-1, 2)[:3]
    frqs_author_um = np.asarray(attrs["frqs"], dtype=np.float64).reshape(-1, 2)[:3]
    k_guess_unsigned = frqs_guess_um[:, ::-1] * (dx / 2.0)
    k_author_unsigned = frqs_author_um[:, ::-1] * (dx / 2.0)

    k_guess_signed = disambiguate_sign(raw_for_pipe, k_guess_unsigned)
    k_local = refine_local_box(raw_for_pipe, k_guess_signed, half_bins=4.0, step=0.2)
    k_author = disambiguate_sign(raw_for_pipe, k_author_unsigned)
    # Classic uses BioSR default centers refined in +-4 bins
    k_classic_init = np.asarray(c.CARRIERS_CYC_PER_HR, dtype=np.float64)
    k_classic = refine_local_box(raw_for_pipe, k_classic_init, half_bins=4.0, step=0.2)

    carrier_sources = {
        "classic": k_classic,
        "local": k_local,
        "author": k_author,
    }

    # 3. Pre-lock bar orientation & doublet ROI centers STRICTLY from widefield DC (zero model peeking!)
    wf_lr = crop.mean(axis=0)  # (502, 502)
    wf_hr = np.kron(wf_lr, np.ones((2, 2), dtype=np.float32))  # nearest 2x just for WF geometry
    # Better: bicubic 2x WF consistent with SIM HR grid
    import cv2

    wf_hr = cv2.resize(wf_lr, (1004, 1004), interpolation=cv2.INTER_CUBIC)
    rot_angle_deg = estimate_bar_angle_from_wf(wf_hr)
    wf_rot = rotate(wf_hr, angle=rot_angle_deg, reshape=False, order=3)
    wf_prof = wf_rot[1004 // 2 - 120 : 1004 // 2 + 120, :].mean(axis=0)
    wf_bg = float(np.percentile(wf_prof, 10))
    wf_prof_pos = np.maximum(wf_prof - wf_bg, 0.0)
    # Detect macro-bar envelopes in smooth widefield (distance >= 38 px ~ 1.24 um between distinct ArgoSIM doublets)
    wf_smooth = gaussian_filter(wf_prof_pos, sigma=8.0)
    wf_bars, _ = find_peaks(wf_smooth, height=0.20 * float(wf_smooth.max()), distance=38)
    wf_bar_centers = [int(x) for x in wf_bars if 120 <= x <= 884]
    wf_ladder = analyze_doublet_ladder(wf_hr, rot_angle_deg, wf_bar_centers, hr_px_nm=hr_px_nm)

    # 4. Run exact 18 frozen GPU forward passes (2 models x 3 seeds x 3 sources)
    conn = sqlite3.connect(f"file:{SIM_DB.as_posix()}?mode=ro", uri=True)
    ckpt_shas = {}
    loaded_models = {}
    for mname, pairs in RUN_MAP.items():
        for seed, rid in pairs:
            rel_ckpt = conn.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=?", (rid,)).fetchone()[0]
            ckpt_shas[rid] = sha256_file(PROJECT_ROOT / rel_ckpt)
            loaded_models[rid] = get_model(rid)[1]
    conn.close()

    mean_preds: dict[tuple[str, str], np.ndarray] = {}
    per_run_results: list[dict[str, Any]] = []
    source_summary: dict[str, dict[str, Any]] = {}

    for src_name, k_arr in carrier_sources.items():
        ft_two = transferred(raw_for_pipe, k_arr)
        ft_aniso = c.compute_aniso_diff_wiener_9ch(raw_for_pipe, known_carriers_cyc_hr=k_arr)
        source_summary[src_name] = {}

        for mname, pairs in RUN_MAP.items():
            ft = ft_two if mname == "Two" else ft_aniso
            seed_preds = []
            seed_rse = []
            seed_res10 = []
            seed_res20 = []
            seed_dips = []
            for seed, rid in pairs:
                pred = predict(loaded_models[rid], ft)
                seed_preds.append(pred)
                op = wf_optical(pred, pred, raw_for_pipe)  # WF-RSE uses only pred & raw_for_pipe!
                rse_val = float(op["rse"])
                ladder = analyze_doublet_ladder(pred, rot_angle_deg, wf_bar_centers, hr_px_nm=hr_px_nm)
                n10 = sum(1 for r in ladder if r["resolved_dip10"])
                n20 = sum(1 for r in ladder if r["resolved_dip20"])
                mean_dip = float(np.mean([r["dip_contrast"] for r in ladder])) if ladder else 0.0
                seed_rse.append(rse_val)
                seed_res10.append(n10)
                seed_res20.append(n20)
                seed_dips.append(mean_dip)
                per_run_results.append(
                    {
                        "source": src_name,
                        "model": mname,
                        "seed": seed,
                        "run_id": rid,
                        "wf_rse_sigma2": round(rse_val, 6),
                        "resolved_dip10_count": n10,
                        "resolved_dip20_count": n20,
                        "mean_dip_contrast": round(mean_dip, 4),
                    }
                )
            avg_pred = np.mean(seed_preds, axis=0).astype(np.float32)
            mean_preds[(src_name, mname)] = avg_pred
            avg_ladder = analyze_doublet_ladder(avg_pred, rot_angle_deg, wf_bar_centers, hr_px_nm=hr_px_nm)
            source_summary[src_name][mname] = {
                "wf_rse_mean": round(float(np.mean(seed_rse)), 6),
                "resolved_dip10_mean_across_seeds": round(float(np.mean(seed_res10)), 2),
                "resolved_dip20_mean_across_seeds": round(float(np.mean(seed_res20)), 2),
                "mean_dip_contrast_across_seeds": round(float(np.mean(seed_dips)), 4),
                "mean_pred_ladder": avg_ladder,
            }

    # 5. Save 1 clean stitched comparison figure (white background, DejaVu Sans, 150 dpi)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), dpi=150, facecolor="white")
    # Zoom box on rotated central doublet ladder
    cy, cx0, cx1 = 502, max(0, min(wf_bar_centers) - 40), min(1004, max(wf_bar_centers) + 40)
    y0, y1 = cy - 120, cy + 120

    def norm_disp(im: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(im, [1, 99.5])
        return np.clip((im - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

    panels = [
        (0, 0, wf_rot[y0:y1, cx0:cx1], "Widefield DC (465/509 nm)\nPre-locked ArgoSIM ladder"),
        (0, 1, rotate(mean_preds[("classic", "Two")], rot_angle_deg, reshape=False, order=3)[y0:y1, cx0:cx1], "Two-stage | Classic (BioSR prior)\nMiscalibrated carriers"),
        (0, 2, rotate(mean_preds[("local", "Two")], rot_angle_deg, reshape=False, order=3)[y0:y1, cx0:cx1], "Two-stage | Local (frqs_guess)\nInstrument-matched carriers"),
        (0, 3, rotate(mean_preds[("author", "Two")], rot_angle_deg, reshape=False, order=3)[y0:y1, cx0:cx1], "Two-stage | Author (mcSIM frqs)\nImage-estimated carriers"),
        (1, 1, rotate(mean_preds[("classic", "Aniso")], rot_angle_deg, reshape=False, order=3)[y0:y1, cx0:cx1], "Aniso | Classic (BioSR prior)\nMiscalibrated carriers"),
        (1, 2, rotate(mean_preds[("local", "Aniso")], rot_angle_deg, reshape=False, order=3)[y0:y1, cx0:cx1], "Aniso | Local (frqs_guess)\nInstrument-matched carriers"),
        (1, 3, rotate(mean_preds[("author", "Aniso")], rot_angle_deg, reshape=False, order=3)[y0:y1, cx0:cx1], "Aniso | Author (mcSIM frqs)\nImage-estimated carriers"),
    ]
    for r_i, c_i, patch, title in panels:
        ax = axes[r_i, c_i]
        ax.imshow(norm_disp(patch), cmap="magma", aspect="auto")
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    # Bottom-left panel: 1D cross-sectional profiles across the graduated ladder
    ax_p = axes[1, 0]
    x_um = np.arange(cx0, cx1) * hr_px_nm / 1000.0
    for label, im_arr, col, ls in [
        ("WF", wf_rot, "#666666", "--"),
        ("Two (Author)", rotate(mean_preds[("author", "Two")], rot_angle_deg, reshape=False, order=3), "#1f77b4", "-"),
        ("Aniso (Author)", rotate(mean_preds[("author", "Aniso")], rot_angle_deg, reshape=False, order=3), "#d62728", "-"),
        ("Two (Classic)", rotate(mean_preds[("classic", "Two")], rot_angle_deg, reshape=False, order=3), "#aec7e8", ":"),
    ]:
        p1d = im_arr[y0:y1, cx0:cx1].mean(axis=0)
        p1d = (p1d - np.percentile(p1d, 10)) / max(np.max(p1d) - np.percentile(p1d, 10), 1e-6)
        ax_p.plot(x_um, p1d, label=label, color=col, linestyle=ls, linewidth=1.2)
    ax_p.set_title("1D Ladder Profiles\nNormalized intensity vs position", fontsize=9)
    ax_p.set_xlabel("Position along ladder (um)", fontsize=8)
    ax_p.set_ylabel("Norm. intensity", fontsize=8)
    ax_p.legend(fontsize=7, frameon=False)
    ax_p.spines["top"].set_visible(False)
    ax_p.spines["right"].set_visible(False)

    plt.tight_layout()
    fig_path = FIG_DIR / "argosim_comparison.png"
    fig.savefig(fig_path, dpi=150, facecolor="white")
    plt.close(fig)

    # 6. Export protocol, summary, profiles CSV, and INDEX.md
    protocol = {
        "task": "v2.1_PhaseII_ArgoSIM_18Pass_Geometric_Eval",
        "budget_runs": 18,
        "crop_box_lr": [224, 726, 224, 726],
        "hr_px_nm": hr_px_nm,
        "optical_params": {"dx_um": dx, "na": attrs["na"], "wavelength_um": attrs["wavelength"]},
        "wf_locked_rot_angle_deg": round(rot_angle_deg, 3),
        "wf_locked_bar_centers_px": wf_bar_centers,
        "carriers_cyc_per_hr_px": {k: v.tolist() for k, v in carrier_sources.items()},
        "ckpt_sha256": ckpt_shas,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    summary = {
        "elapsed_sec": protocol["elapsed_sec"],
        "n_wf_locked_bars": len(wf_bar_centers),
        "wf_baseline_ladder": wf_ladder,
        "wf_resolved_dip10": sum(1 for r in wf_ladder if r["resolved_dip10"]),
        "wf_resolved_dip20": sum(1 for r in wf_ladder if r["resolved_dip20"]),
        "per_source_summary": source_summary,
        "per_run_rows": per_run_results,
        "comparison_figure": str(fig_path.relative_to(PROJECT_ROOT).as_posix()),
    }
    (OUT_DIR / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (OUT_DIR / "profiles.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_run_results[0].keys()))
        w.writeheader()
        w.writerows(per_run_results)

    print(
        json.dumps(
            {
                "elapsed_sec": summary["elapsed_sec"],
                "rot_angle_deg": round(rot_angle_deg, 2),
                "n_wf_bars": len(wf_bar_centers),
                "wf_resolved_dip10_dip20": [summary["wf_resolved_dip10"], summary["wf_resolved_dip20"]],
                "per_source_compact": {
                    s: {
                        m: {
                            "wf_rse": source_summary[s][m]["wf_rse_mean"],
                            "res_dip10": source_summary[s][m]["resolved_dip10_mean_across_seeds"],
                            "res_dip20": source_summary[s][m]["resolved_dip20_mean_across_seeds"],
                            "mean_dip": source_summary[s][m]["mean_dip_contrast_across_seeds"],
                            "spacings_nm": [r["spacing_nm"] for r in source_summary[s][m]["mean_pred_ladder"] if r["resolved_dip10"]],
                        }
                        for m in ["Two", "Aniso"]
                    }
                    for s in ["classic", "local", "author"]
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
