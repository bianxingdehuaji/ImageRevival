"""C26 P1 Zero-Training Probes:
1. BioTISR 54 unique fields split explicitly into All 54 / Holdout 44 / Dev 10
   for Run 17 (Full9), Run 125 (FullStem), Run 131 (NoGate), plus 2x2 gate probe.
2. Post-hoc exploratory gate_low threshold sensitivity scan {0.02, 0.05, 0.08}
   (gate_span=0.20) on frozen Run 125 across BioSR val (16 fields).
"""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Task4.PI_sLSSIM.audit_external import detect, ev, profiles, sites, splits
from Task4.PI_sLSSIM.c25_demod_stem import compute_blind_demod_gated_9ch
from Task4.PI_sLSSIM.pi_slssim_model import (
    align_raw_stack_to_size,
    discover_task4_samples,
    infer_tiled_raised_cosine,
    load_grayscale_2d,
    load_raw_sim_stack,
    resolve_task4_split_dir,
)
from Task4.prepare_biotisr import CELLS as BIOTISR_DEV_CELLS, ROOT as BIOTISR_ROOT

RESULTS_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "_c26_p0_tmp" / "results"
BIOTISR_DEV_Q = np.array(
    [[32.08, -167.165], [160.36, -56.02], [129.575, 111.075]], dtype=np.float64
) / 1004.0


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    db = sqlite3.connect((PROJECT_ROOT / "db/sim_experiments.db").as_uri() + "?mode=ro", uri=True)

    def load_rid(rid: int):
        p = PROJECT_ROOT / db.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=?", (rid,)).fetchone()[0]
        return ev.load_entry_model(p, device)

    m17, c17 = load_rid(17)
    m125, _ = load_rid(125)
    m131, _ = load_rid(131)

    # 1. Post-hoc exploratory gate_low sensitivity on frozen Run 125 (BioSR val 16 fields)
    val_pairs = discover_task4_samples(resolve_task4_split_dir(PROJECT_ROOT, "val"))
    thresh_report = {}
    print("=== POST-HOC GATE_LOW SENSITIVITY (Run 125 frozen, gate_span=0.20, BioSR val 16) ===", flush=True)
    for g_low in (0.02, 0.05, 0.08):
        ccp_p, mt_p, all_p, all_s, gates_ccp, gates_mt = [], [], [], [], [], []
        mt_hits, mt_le6, mt_fp = 0, 0, 0
        for rp, gp in val_pairs:
            raw_norm = load_raw_sim_stack(rp, expected_frames=9)
            gt = load_grayscale_2d(gp)
            feat9, meta = compute_blind_demod_gated_9ch(raw_norm, gate_low=g_low, gate_span=0.20)
            pred = infer_tiled_raised_cosine(m125, feat9, device=device, psf_sigma_px=2.0, input_mode="full9", frame_equalize=False)
            pv = float(psnr(gt, pred, data_range=1.0))
            sv = float(ssim(gt, pred, data_range=1.0))
            all_p.append(pv); all_s.append(sv)
            mg = float(np.mean([d["gate"] for d in meta]))
            if rp.stem.startswith("CCPs"):
                ccp_p.append(pv); gates_ccp.append(mg)
            else:
                mt_p.append(pv); gates_mt.append(mg)
                a_s, b_s, _ = sites(gt)
                d_gap = a_s[3] - a_s[2]
                hit = detect(profiles(pred, a_s), d_gap)["hit"]
                fp = splits(profiles(pred, b_s)[:, :17])
                mt_hits += int(hit.sum())
                mt_le6 += int((hit & (d_gap <= 6)).sum())
                mt_fp += int(fp.sum())
        row = {
            "all_psnr": round(float(np.mean(all_p)), 5),
            "all_ssim": round(float(np.mean(all_s)), 5),
            "ccp_psnr": round(float(np.mean(ccp_p)), 5),
            "mt_psnr": round(float(np.mean(mt_p)), 5),
            "mean_gate_ccp": round(float(np.mean(gates_ccp)), 4),
            "mean_gate_mt": round(float(np.mean(gates_mt)), 4),
            "mt_hits": mt_hits,
            "mt_hits_le6": mt_le6,
            "mt_fp": mt_fp,
        }
        thresh_report[str(g_low)] = row
        print(f"  gate_low={g_low:.2f} | {json.dumps(row)}", flush=True)

    # 2. BioTISR 54 unique fields split into All 54 / Holdout 44 / Dev 10 + 2x2 gate probe
    ext_files = [f for f in sorted((BIOTISR_ROOT / "raw").glob("Microtubules_Cell_*_level_02.tif")) if "_Cell_054_" not in f.name]
    dev_set = set(BIOTISR_DEV_CELLS)
    ext_report = {}
    print("\n=== EXTERNAL BIOTISR 54 (ALL 54 / HOLDOUT 44 / DEV 10) + 2x2 GATE PROBE ===", flush=True)

    # Run 17 baseline
    ap, hp, dp = [], [], []
    for rp in ext_files:
        cnum = int(rp.stem.split("_")[2])
        raw_al = align_raw_stack_to_size(load_raw_sim_stack(rp, expected_frames=9), 1004, 1004)
        gt = load_grayscale_2d(BIOTISR_ROOT / "gt" / rp.name)
        pred = infer_tiled_raised_cosine(m17, raw_al, device=device, psf_sigma_px=c17["psf_sigma"], input_mode="full9", frame_equalize=False)
        pv = float(psnr(gt, pred, data_range=1.0))
        ap.append(pv); (dp if cnum in dev_set else hp).append(pv)
    ext_report["Run17_Full9"] = {"all_54": round(float(np.mean(ap)), 5), "holdout_44": round(float(np.mean(hp)), 5), "dev_10": round(float(np.mean(dp)), 5)}
    print("  Run17_Full9", ext_report["Run17_Full9"], flush=True)

    for m_name, m_net in [("FullStem_r125", m125), ("NoGate_r131", m131)]:
        for feat_mode, ungated in [("gated_feat", False), ("ungated_feat", True)]:
            for k_name, k_arg in [("default_prior", None), ("ext_Q_dev", BIOTISR_DEV_Q)]:
                ap, hp, dp = [], [], []
                for rp in ext_files:
                    cnum = int(rp.stem.split("_")[2])
                    raw_norm = load_raw_sim_stack(rp, expected_frames=9)
                    gt = load_grayscale_2d(BIOTISR_ROOT / "gt" / rp.name)
                    if ungated:
                        feat9, _ = compute_blind_demod_gated_9ch(raw_norm, gate_low=-1.0, gate_span=1e-6, known_carriers_cyc_hr=k_arg)
                    else:
                        feat9, _ = compute_blind_demod_gated_9ch(raw_norm, known_carriers_cyc_hr=k_arg)
                    pred = infer_tiled_raised_cosine(m_net, feat9, device=device, psf_sigma_px=2.0, input_mode="full9", frame_equalize=False)
                    pv = float(psnr(gt, pred, data_range=1.0))
                    ap.append(pv); (dp if cnum in dev_set else hp).append(pv)
                key = f"{m_name}__{feat_mode}__{k_name}"
                ext_report[key] = {"all_54": round(float(np.mean(ap)), 5), "holdout_44": round(float(np.mean(hp)), 5), "dev_10": round(float(np.mean(dp)), 5)}
                print(f"  {key:42s} {ext_report[key]}", flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "c26_p1_probes.json").write_text(json.dumps({"threshold_scan": thresh_report, "external_2x2": ext_report}, indent=2), encoding="utf-8")
    print("C26_P1_PROBES_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
