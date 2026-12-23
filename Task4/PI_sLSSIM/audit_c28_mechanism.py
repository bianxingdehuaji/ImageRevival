"""
C28 P0-2 (G2): Read-Only Mechanism Audit on 34 BioSR-4 Validation Fields.

Tests whether any single physical variable or <=2-variable linear combination
predicts the sign of dPSNR = EqFullStem(3-seed) - SIM_Demod->RCAN(3-seed):
  - 34-field sign accuracy (threshold >= 80%)
  - Spearman rank correlation
  - Leave-One-Structure-Out (LOSO) extrapolation (must not flip ER or F-actin)
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import tifffile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "Task4" / "PI_sLSSIM") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "Task4" / "PI_sLSSIM"))

from Task4.PI_sLSSIM.c25_demod_stem import (
    DEFAULT_CARRIERS_CYC_PER_HR,
    compute_blind_demod_gated_9ch,
)

BIOSR4_VAL = PROJECT_ROOT / "datasets" / "Task4" / "biosr4" / "val"
C27_RES = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "c27_results"
OUT_JSON = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "c28_p0_2_mechanism.json"


def load_3seed_psnr(arm: str) -> dict[str, float]:
    per_file: dict[str, list[float]] = {}
    for s in (42, 123, 2026):
        d = json.loads((C27_RES / f"c27_{arm}_s{s}.json").read_text(encoding="utf-8"))
        for r in d["biosr4_val_rows"]:
            per_file.setdefault(r["file"], []).append(float(r["psnr"]))
    return {k: float(np.mean(v)) for k, v in per_file.items()}


def extract_features(raw_path: Path, gt_path: Path) -> dict[str, float]:
    raw = tifffile.imread(str(raw_path)).astype(np.float64)  # (9, 502, 502)
    gt = tifffile.imread(str(gt_path)).astype(np.float64)
    if gt.max() > 1.5:
        gt = gt / 65535.0

    # Directional DC spreads
    dc_means = np.array([raw[o * 3 : (o + 1) * 3].mean() for o in range(3)], dtype=np.float64)
    dir_spread_mean = float((dc_means.max() - dc_means.min()) / (dc_means.mean() + 1e-8))
    dir_spread_max = float((dc_means.max() - dc_means.min()) / (dc_means.max() + 1e-8))

    # Raw SNR & modulation depth
    raw_3x3 = raw.reshape(3, 3, raw.shape[1], raw.shape[2])
    dc = raw_3x3.mean(axis=1)
    ph = np.exp(-2j * np.pi * np.arange(3) / 3.0)[None, :, None, None]
    ac = (raw_3x3 * ph).mean(axis=1) * 2.0
    ped = float(np.percentile(raw, 1.0))
    dc_net = np.maximum(dc - ped, 0.0)
    ac_dc_ratio = float(np.mean(np.abs(ac)) / (np.mean(dc_net) + 1e-8))
    bg_std = float(np.std(raw[raw < np.percentile(raw, 20.0)])) + 1e-8
    raw_snr = float(np.mean(dc_net) / bg_std)

    # Stem coherence / gate / carrier shift
    rn = ((raw - raw.min()) / (raw.max() - raw.min() + 1e-8)).astype(np.float32)
    _, meta = compute_blind_demod_gated_9ch(rn)
    cohs = np.array([m["coherence"] for m in meta], dtype=np.float64)
    gates = np.array([m["gate"] for m in meta], dtype=np.float64)
    dks = []
    for d_idx, m in enumerate(meta):
        k_est = np.array(m["k_cyc_hr"], dtype=np.float64)
        dks.append(float(np.linalg.norm(k_est - DEFAULT_CARRIERS_CYC_PER_HR[d_idx])))

    # GT foreground fraction & spectral band energy ratios
    fg_frac = float((gt > 0.05).mean())
    fft_p = np.abs(np.fft.fft2(gt - gt.mean())) ** 2
    fy = np.fft.fftfreq(gt.shape[0])
    fx = np.fft.fftfreq(gt.shape[1])
    rr = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    tot_p = float(fft_p.sum()) + 1e-12
    band_mid = float(fft_p[(rr >= 0.15) & (rr < 0.22)].sum() / tot_p)
    band_sr = float(fft_p[(rr >= 0.22) & (rr <= 0.34)].sum() / tot_p)

    return {
        "coh_mean": float(cohs.mean()),
        "coh_min": float(cohs.min()),
        "coh_max": float(cohs.max()),
        "coh_range": float(cohs.max() - cohs.min()),
        "coh_std": float(cohs.std()),
        "gate_mean": float(gates.mean()),
        "dk_mean": float(np.mean(dks)),
        "dir_spread_mean": dir_spread_mean,
        "dir_spread_max": dir_spread_max,
        "ac_dc_ratio": ac_dc_ratio,
        "raw_snr": raw_snr,
        "fg_frac": fg_frac,
        "gt_band_15_22": band_mid,
        "gt_band_22_34": band_sr,
    }


def eval_linear_model(X: np.ndarray, y: np.ndarray, structs: list[str]) -> dict:
    """Fit least-squares linear score on standardized X; evaluate 34-field sign acc + LOSO."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-8
    Xz = (X - mu) / sd
    Xa = np.column_stack([Xz, np.ones(len(y))])
    w, *_ = np.linalg.lstsq(Xa, y, rcond=None)
    pred = Xa @ w
    sign_acc = float(np.mean((pred > 0) == (y > 0)))
    rho, pval = spearmanr(pred, y)

    # Leave-One-Structure-Out (LOSO)
    loso = {}
    all_loso_correct = 0
    for st in ["CCPs", "ER", "Factin", "Microtubules"]:
        te = np.array([s == st for s in structs])
        tr = ~te
        mu_tr = X[tr].mean(axis=0)
        sd_tr = X[tr].std(axis=0) + 1e-8
        Xtr = np.column_stack([(X[tr] - mu_tr) / sd_tr, np.ones(tr.sum())])
        Xte = np.column_stack([(X[te] - mu_tr) / sd_tr, np.ones(te.sum())])
        w_tr, *_ = np.linalg.lstsq(Xtr, y[tr], rcond=None)
        p_te = Xte @ w_tr
        acc_te = float(np.mean((p_te > 0) == (y[te] > 0)))
        mean_sign_match = bool((p_te.mean() > 0) == (y[te].mean() > 0))
        loso[st] = {
            "sign_acc": round(acc_te, 4),
            "pred_mean": round(float(p_te.mean()), 4),
            "true_mean": round(float(y[te].mean()), 4),
            "mean_sign_match": mean_sign_match,
        }
        all_loso_correct += int(np.sum((p_te > 0) == (y[te] > 0)))

    loso_overall_acc = float(all_loso_correct / len(y))
    loso_all_structs_match = all(v["mean_sign_match"] for v in loso.values())
    return {
        "sign_acc_34": round(sign_acc, 4),
        "spearman_rho": round(float(rho), 4),
        "spearman_p": round(float(pval), 6),
        "loso_sign_acc_34": round(loso_overall_acc, 4),
        "loso_all_4_structs_sign_match": loso_all_structs_match,
        "loso_per_struct": loso,
    }


def main():
    eq_map = load_3seed_psnr("eq_fullstem")
    sd_map = load_3seed_psnr("sim_demod_rcan")

    files = sorted((BIOSR4_VAL / "raw").glob("*.tif"))
    rows = []
    for p in files:
        st = p.name.split("_")[0]
        feats = extract_features(p, BIOSR4_VAL / "gt" / p.name)
        dpsnr = eq_map[p.name] - sd_map[p.name]
        rows.append({"file": p.name, "struct": st, "dpsnr": round(dpsnr, 5), **feats})

    feat_names = [k for k in rows[0].keys() if k not in ("file", "struct", "dpsnr")]
    y = np.array([r["dpsnr"] for r in rows], dtype=np.float64)
    structs = [r["struct"] for r in rows]

    single_results = []
    for fn in feat_names:
        X = np.array([[r[fn]] for r in rows], dtype=np.float64)
        res = eval_linear_model(X, y, structs)
        single_results.append({"features": [fn], **res})
    single_results.sort(key=lambda d: (d["loso_all_4_structs_sign_match"], d["sign_acc_34"], abs(d["spearman_rho"])), reverse=True)

    pair_results = []
    for f1, f2 in itertools.combinations(feat_names, 2):
        X = np.array([[r[f1], r[f2]] for r in rows], dtype=np.float64)
        res = eval_linear_model(X, y, structs)
        pair_results.append({"features": [f1, f2], **res})
    pair_results.sort(key=lambda d: (d["loso_all_4_structs_sign_match"], d["sign_acc_34"], abs(d["spearman_rho"])), reverse=True)

    print("=== TOP 6 SINGLE-VARIABLE PREDICTORS (34 BioSR-4 val fields) ===")
    for r in single_results[:6]:
        print(f"  {r['features'][0]:16s} | acc34={r['sign_acc_34']:.3f} | rho={r['spearman_rho']:+.3f} | "
              f"LOSO_acc={r['loso_sign_acc_34']:.3f} | LOSO_4match={r['loso_all_4_structs_sign_match']}")

    print("\n=== TOP 6 TWO-VARIABLE PREDICTORS (34 BioSR-4 val fields) ===")
    for r in pair_results[:6]:
        print(f"  {str(r['features']):38s} | acc34={r['sign_acc_34']:.3f} | rho={r['spearman_rho']:+.3f} | "
              f"LOSO_acc={r['loso_sign_acc_34']:.3f} | LOSO_4match={r['loso_all_4_structs_sign_match']}")

    g2_pass = any(
        r["sign_acc_34"] >= 0.80 and r["loso_all_4_structs_sign_match"]
        for r in (single_results + pair_results)
    )
    print(f"\n>>> G2 GATE VERDICT: {'PASS' if g2_pass else 'FAIL'} <<<")

    OUT_JSON.write_text(json.dumps({
        "g2_pass": g2_pass,
        "top_single": single_results[:10],
        "top_pair": pair_results[:10],
        "fields": rows,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
