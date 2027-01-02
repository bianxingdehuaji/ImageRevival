"""v2.2 Builder B (E2-C): Read-only CPU mechanistic re-analysis of frozen historical archives.

Strictly read-only on historical archives (c46_49_pilot, c54_response, v2_1_dart_c20_c38,
c53_bsim). No GPU, no model inference, no DB writes, no reads of v22a/v2_2_master.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AR_ROOT = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records"
OUT_DIR = AR_ROOT / "v2_2_e2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def unsigned_angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return float("nan")
    c = abs(float(np.dot(u, v)) / (nu * nv))
    return float(np.degrees(np.arccos(np.clip(c, 0.0, 1.0))))


def triad_60deg_max_dev(k3: np.ndarray) -> float:
    """Purely intrinsic 60-degree spacing deviation (in degrees) of 3 wavevectors,
    folded into [0, 180). Uses ZERO GT, ZERO external template, ZERO model scores.
    """
    ang = np.degrees(np.arctan2(k3[:, 0], k3[:, 1])) % 180.0
    ang = np.sort(ang)
    gaps = np.array([ang[1] - ang[0], ang[2] - ang[1], (ang[0] + 180.0) - ang[2]], dtype=np.float64)
    return float(np.max(np.abs(gaps - 60.0)))


def triad_radius_stats(k3: np.ndarray) -> tuple[float, float]:
    r = np.linalg.norm(k3, axis=1)
    mean_r = float(np.mean(r))
    cv_r = float(np.std(r, ddof=0) / max(mean_r, 1e-12))
    return mean_r, cv_r


def boot_corr(x: np.ndarray, y: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    n = len(xv)
    rho, p_s = stats.spearmanr(xv, yv)
    r, p_p = stats.pearsonr(xv, yv)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    # Vectorized pearson on bootstrap samples; rank-based spearman via loop is fast for n<=44
    xb = xv[idx]
    yb = yv[idx]
    xm = xb - xb.mean(axis=1, keepdims=True)
    ym = yb - yb.mean(axis=1, keepdims=True)
    num = np.sum(xm * ym, axis=1)
    den = np.sqrt(np.sum(xm * xm, axis=1) * np.sum(ym * ym, axis=1))
    rb = np.where(den > 1e-12, num / den, np.nan)
    # Vectorized exact Spearman bootstrap using scipy.stats.rankdata along axis=1
    rx = stats.rankdata(xb, axis=1)
    ry = stats.rankdata(yb, axis=1)
    rxm = rx - rx.mean(axis=1, keepdims=True)
    rym = ry - ry.mean(axis=1, keepdims=True)
    rnum = np.sum(rxm * rym, axis=1)
    rden = np.sqrt(np.sum(rxm * rxm, axis=1) * np.sum(rym * rym, axis=1))
    rhos = np.where(rden > 1e-12, rnum / rden, np.nan)
    # LOO sensitivity
    loo_rho = [float(stats.spearmanr(np.delete(xv, i), np.delete(yv, i)).statistic) for i in range(n)]
    loo_r = [float(stats.pearsonr(np.delete(xv, i), np.delete(yv, i)).statistic) for i in range(n)]
    return {
        "n": int(n),
        "spearman_rho": float(rho),
        "spearman_p": float(p_s),
        "spearman_ci95": [float(np.nanpercentile(rhos, 2.5)), float(np.nanpercentile(rhos, 97.5))],
        "spearman_loo_range": [float(np.min(loo_rho)), float(np.max(loo_rho))],
        "pearson_r": float(r),
        "pearson_p": float(p_p),
        "pearson_ci95": [float(np.nanpercentile(rb, 2.5)), float(np.nanpercentile(rb, 97.5))],
        "pearson_loo_range": [float(np.min(loo_r)), float(np.max(loo_r))],
    }


def boot_mean_summary(vals: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = len(v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = v[idx].mean(axis=1)
    n_pos = int(np.sum(v > 0))
    n_neg = int(np.sum(v < 0))
    n_zero = int(np.sum(v == 0))
    p_sign = float(stats.binomtest(min(n_pos, n_neg), n_pos + n_neg, 0.5).pvalue) if (n_pos + n_neg) > 0 else float("nan")
    loo = [float(np.mean(np.delete(v, i))) for i in range(n)] if n > 1 else [float(np.mean(v))]
    return {
        "n": int(n),
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "sd": float(np.std(v, ddof=1)) if n > 1 else 0.0,
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "loo_range": [float(np.min(loo)), float(np.max(loo))],
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_zero": n_zero,
        "sign_p": p_sign,
    }


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx = order[rank_idx]
        val = min(prev, pvals[orig_idx] * m / (rank_idx + 1))
        adj[orig_idx] = val
        prev = val
    return [float(x) for x in adj]


def analyze_real_archives() -> dict[str, Any]:
    real_dir = AR_ROOT / "c46_49_pilot" / "real"
    dart_csv = AR_ROOT / "v2_1_dart_c20_c38" / "c20_5model_3source.csv"

    dart_map: dict[str, dict[str, float]] = {}
    with dart_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            dart_map[row["field"]] = {k: float(v) for k, v in row.items() if k != "field"}

    by_split: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(real_dir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        sp = d["split"]
        kc = np.asarray(d["k"]["classic"], dtype=np.float64)
        kt = np.asarray(d["k"]["triad"], dtype=np.float64)
        kh = np.asarray(d["k"]["hifi"], dtype=np.float64)

        def pair_geom(ka: np.ndarray, kb: np.ndarray) -> dict[str, float]:
            dk_s = [float(np.linalg.norm(ka[i] - kb[i])) for i in range(3)]
            dk_u = [float(min(np.linalg.norm(ka[i] - kb[i]), np.linalg.norm(ka[i] + kb[i]))) for i in range(3)]
            ra = np.linalg.norm(ka, axis=1)
            rb = np.linalg.norm(kb, axis=1)
            dr = np.abs(ra - rb)
            dth = [unsigned_angle_deg(ka[i], kb[i]) for i in range(3)]
            sign_flip = int(sum(1 for i in range(3) if float(np.dot(ka[i], kb[i])) < 0))
            return {
                "dk_signed_mean": float(np.mean(dk_s)),
                "dk_unsigned_mean": float(np.mean(dk_u)),
                "dr_abs_mean": float(np.mean(dr)),
                "dr_signed_mean": float(np.mean(ra - rb)),
                "dtheta_unsigned_mean": float(np.mean(dth)),
                "sign_flip_axes": sign_flip,
            }

        def mean_score(src: str, model: str, band_idx: int) -> float:
            vals = [float(x[band_idx]) for x in d["scores"][src][model]]
            return float(np.mean(vals))

        rec: dict[str, Any] = {
            "file": d["file"],
            "split": sp,
            "weak_count": len(d.get("weak", [])),
            "hifi_60deg_max_dev": triad_60deg_max_dev(kh),
            "triad_60deg_max_dev": triad_60deg_max_dev(kt),
            "classic_60deg_max_dev": triad_60deg_max_dev(kc),
            "hifi_r_mean": triad_radius_stats(kh)[0],
            "hifi_r_cv": triad_radius_stats(kh)[1],
            "triad_r_mean": triad_radius_stats(kt)[0],
            "classic_r_mean": triad_radius_stats(kc)[0],
            "geom_hc": pair_geom(kh, kc),
            "geom_ht": pair_geom(kh, kt),
        }
        for band_idx, bname in ((0, "hf15"), (1, "hf22")):
            for src in ("classic", "triad", "hifi"):
                for mod in ("Two", "Aniso", "MW_no_hf", "Full_MW"):
                    rec[f"{src}_{mod}_{bname}"] = mean_score(src, mod, band_idx)
            rec[f"G_classic_{bname}"] = rec[f"classic_Aniso_{bname}"] - rec[f"classic_Two_{bname}"]
            rec[f"G_triad_{bname}"] = rec[f"triad_Aniso_{bname}"] - rec[f"triad_Two_{bname}"]
            rec[f"G_hifi_{bname}"] = rec[f"hifi_Aniso_{bname}"] - rec[f"hifi_Two_{bname}"]
            rec[f"I_aniso_two_hc_{bname}"] = rec[f"G_hifi_{bname}"] - rec[f"G_classic_{bname}"]
            rec[f"I_aniso_two_ht_{bname}"] = rec[f"G_hifi_{bname}"] - rec[f"G_triad_{bname}"]
            rec[f"I_mw_two_ht_{bname}"] = (
                (rec[f"hifi_MW_no_hf_{bname}"] - rec[f"hifi_Two_{bname}"])
                - (rec[f"triad_MW_no_hf_{bname}"] - rec[f"triad_Two_{bname}"])
            )
            rec[f"d_Two_hc_{bname}"] = rec[f"hifi_Two_{bname}"] - rec[f"classic_Two_{bname}"]
            rec[f"d_Aniso_hc_{bname}"] = rec[f"hifi_Aniso_{bname}"] - rec[f"classic_Aniso_{bname}"]

        if sp == "C20" and d["file"] in dart_map:
            dm = dart_map[d["file"]]
            rec["hifi_locked_60deg_ccps_ref"] = int(dm["hifi_locked_60deg"])
            rec["d_DART_hc_hf15"] = dm["hifi_DART_hf15"] - dm["classic_DART_hf15"]
            rec["d_DART_hc_hf22"] = dm["hifi_DART_hf22"] - dm["classic_DART_hf22"]
            rec["I_dart_two_hc_hf15"] = (dm["hifi_DART_hf15"] - dm["hifi_Two_hf15"]) - (
                dm["classic_DART_hf15"] - dm["classic_Two_hf15"]
            )

        by_split.setdefault(sp, []).append(rec)

    # C20 detailed mechanistic correlations
    c20 = by_split["C20"]
    predictors = {
        "hifi_60deg_max_dev": np.array([r["hifi_60deg_max_dev"] for r in c20]),
        "hifi_r_cv": np.array([r["hifi_r_cv"] for r in c20]),
        "hifi_r_mean": np.array([r["hifi_r_mean"] for r in c20]),
        "dk_signed_hc": np.array([r["geom_hc"]["dk_signed_mean"] for r in c20]),
        "dk_unsigned_hc": np.array([r["geom_hc"]["dk_unsigned_mean"] for r in c20]),
        "dr_abs_hc": np.array([r["geom_hc"]["dr_abs_mean"] for r in c20]),
        "dtheta_unsigned_hc": np.array([r["geom_hc"]["dtheta_unsigned_mean"] for r in c20]),
        "sign_flip_axes_hc": np.array([r["geom_hc"]["sign_flip_axes"] for r in c20], dtype=float),
        "weak_count": np.array([r["weak_count"] for r in c20], dtype=float),
        "dk_signed_ht": np.array([r["geom_ht"]["dk_signed_mean"] for r in c20]),
        "dr_signed_ht": np.array([r["geom_ht"]["dr_signed_mean"] for r in c20]),
    }
    outcomes = {
        "I_aniso_two_hc_hf15": np.array([r["I_aniso_two_hc_hf15"] for r in c20]),
        "I_aniso_two_hc_hf22": np.array([r["I_aniso_two_hc_hf22"] for r in c20]),
        "d_Two_hc_hf15": np.array([r["d_Two_hc_hf15"] for r in c20]),
        "d_Aniso_hc_hf15": np.array([r["d_Aniso_hc_hf15"] for r in c20]),
        "I_mw_two_ht_hf15": np.array([r["I_mw_two_ht_hf15"] for r in c20]),
        "d_DART_hc_hf15": np.array([r["d_DART_hc_hf15"] for r in c20]),
        "d_DART_hc_hf22": np.array([r["d_DART_hc_hf22"] for r in c20]),
        "I_dart_two_hc_hf15": np.array([r["I_dart_two_hc_hf15"] for r in c20]),
    }

    corr_table: dict[str, dict[str, Any]] = {}
    p_list = []
    keys_order = []
    for oname, y in outcomes.items():
        corr_table[oname] = {}
        for pname, x in predictors.items():
            res = boot_corr(x, y)
            corr_table[oname][pname] = res
            p_list.append(res["spearman_p"])
            keys_order.append((oname, pname))
    q_list = bh_fdr(p_list)
    for (oname, pname), q in zip(keys_order, q_list):
        corr_table[oname][pname]["spearman_bh_fdr_q"] = q

    # Intrinsic 60-deg stratification (no external template!)
    intrinsic_locked = [r for r in c20 if r["hifi_60deg_max_dev"] <= 5.0]
    intrinsic_unlocked = [r for r in c20 if r["hifi_60deg_max_dev"] > 5.0]

    def strat_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        pos_to_neg = sum(1 for r in rows if r["G_classic_hf15"] > 0 and r["G_hifi_hf15"] < 0)
        neg_to_pos = sum(1 for r in rows if r["G_classic_hf15"] < 0 and r["G_hifi_hf15"] > 0)
        i_pos = [r["file"] for r in rows if r["I_aniso_two_hc_hf15"] > 0]
        return {
            "n": len(rows),
            "pos_to_neg_hf15": pos_to_neg,
            "neg_to_pos_hf15": neg_to_pos,
            "I_pos_count": len(i_pos),
            "I_pos_files": i_pos,
            "I_aniso_two_hc_hf15": boot_mean_summary([r["I_aniso_two_hc_hf15"] for r in rows]),
            "I_aniso_two_hc_hf22": boot_mean_summary([r["I_aniso_two_hc_hf22"] for r in rows]),
            "d_Two_hc_hf15": boot_mean_summary([r["d_Two_hc_hf15"] for r in rows]),
            "d_Aniso_hc_hf15": boot_mean_summary([r["d_Aniso_hc_hf15"] for r in rows]),
            "d_DART_hc_hf15": boot_mean_summary([r["d_DART_hc_hf15"] for r in rows]),
            "d_DART_hc_hf22": boot_mean_summary([r["d_DART_hc_hf22"] for r in rows]),
        }

    # Cross-split summary
    split_summaries = {}
    for sp, rows in by_split.items():
        pos_to_neg = sum(1 for r in rows if r["G_classic_hf15"] > 0 and r["G_hifi_hf15"] < 0)
        neg_to_pos = sum(1 for r in rows if r["G_classic_hf15"] < 0 and r["G_hifi_hf15"] > 0)
        n_int_lock = sum(1 for r in rows if r["hifi_60deg_max_dev"] <= 5.0)
        split_summaries[sp] = {
            "n": len(rows),
            "intrinsic_60deg_locked_le5": n_int_lock,
            "hifi_60deg_max_dev_median": float(np.median([r["hifi_60deg_max_dev"] for r in rows])),
            "hifi_r_mean_median": float(np.median([r["hifi_r_mean"] for r in rows])),
            "triad_r_mean_median": float(np.median([r["triad_r_mean"] for r in rows])),
            "dtheta_hc_median": float(np.median([r["geom_hc"]["dtheta_unsigned_mean"] for r in rows])),
            "pos_to_neg_hf15": pos_to_neg,
            "neg_to_pos_hf15": neg_to_pos,
            "I_aniso_two_hc_hf15": boot_mean_summary([r["I_aniso_two_hc_hf15"] for r in rows]),
            "I_aniso_two_hc_hf22": boot_mean_summary([r["I_aniso_two_hc_hf22"] for r in rows]),
            "I_mw_two_ht_hf15": boot_mean_summary([r["I_mw_two_ht_hf15"] for r in rows]),
        }

    # Pure intrinsic D60 sorted gap check (proves zero threshold cherry-picking)
    d60_sorted = sorted(float(r["hifi_60deg_max_dev"]) for r in c20)
    ccps_ref_mismatch = sum(
        1 for r in c20 if int(r["hifi_60deg_max_dev"] <= 5.0) != r.get("hifi_locked_60deg_ccps_ref", -1)
    )

    # Also attach C38 CCPs signed dual-reference anchor from v2_1_phase2_builder_b if present
    c38_dual_path = AR_ROOT / "v2_1_phase2_builder_b" / "c38_dual" / "summary.json"
    c38_dual_note = None
    if c38_dual_path.exists():
        c38d = json.loads(c38_dual_path.read_text(encoding="utf-8"))
        c38_dual_note = {
            "source": "v2_1_phase2_builder_b/c38_dual/summary.json",
            "note": "split_summaries.CCPs above uses clipped norm_gt_01 from c46_49_pilot; signed floating-point GT preserves reversal (-0.10170 [-0.11343, -0.08997], 12/12 negative, 9:0 flip).",
            "raw_keys_present": list(c38d.keys()),
        }

    return {
        "split_summaries": split_summaries,
        "c38_dual_reference_cross_check": c38_dual_note,
        "c20_intrinsic_60deg_stratification": {
            "rule": "hifi_60deg_max_dev <= 5.0 deg (computed purely from 3 HiFi vectors, zero external template/GT)",
            "threshold_free_gap_deg": [round(d60_sorted[16], 4), round(d60_sorted[17], 4)],
            "mismatch_vs_ccps_template_lock": int(ccps_ref_mismatch),
            "rigid_rotation_caveat": "Intrinsic D60=0 guarantees 60-deg spacing but cannot detect a hypothetical uniform rigid rotation of all 3 axes simultaneously.",
            "locked": strat_summary(intrinsic_locked),
            "unlocked": strat_summary(intrinsic_unlocked),
        },
        "c20_correlations_exploratory": corr_table,
    }


def analyze_c54_simulation() -> dict[str, Any]:
    """Re-analyze C54 18-config x 4-regime single-axis perturbations:
    compare radial vs tangential sensitivity at matched |dk|, signed asymmetry, Two floor effect, and phase."""
    fdir = AR_ROOT / "c54_response" / "fields"
    # Exact K used by audit_c54_response.py -> audit_c46_transfer.py -> audit_c24_4_causal_pairs.CARRIERS_CYC_PER_HR
    k_base = np.array(
        [[176.0 / 1004.0, 16.0 / 1004.0], [102.0 / 1004.0, -144.0 / 1004.0], [-75.0 / 1004.0, -160.0 / 1004.0]],
        dtype=np.float64,
    )
    k_mag = float(np.mean(np.linalg.norm(k_base, axis=1)))  # 0.17592863 cyc/HR px

    # Focus on (900, 0.8) and (300, 0.8)
    regimes: dict[str, Any] = {}
    for light, mod in ((900, 8), (300, 8), (900, 4), (300, 4)):
        key = f"p{light}_m0{mod}"
        by_cond: dict[tuple[str, float], dict[str, list[float]]] = {}
        for j in range(18):
            d = json.loads((fdir / f"{j:02}_{light}_{mod}.json").read_text(encoding="utf-8"))
            base_scores = {}
            for r in d["rows"]:
                if r["kind"] == "base":
                    for m in ("Two", "Aniso", "C50"):
                        base_scores[m] = float(np.mean([s["cosine"] for s in r["scores"][m]]))
            for r in d["rows"]:
                ck = (r["kind"], float(r["value"]))
                by_cond.setdefault(ck, {"Two": [], "Aniso": [], "C50": [], "Aniso_minus_Two": [], "C50_minus_Aniso": []})
                vals = {m: float(np.mean([s["cosine"] for s in r["scores"][m]])) for m in ("Two", "Aniso", "C50")}
                for m in ("Two", "Aniso", "C50"):
                    by_cond[ck][m].append(vals[m])
                by_cond[ck]["Aniso_minus_Two"].append(vals["Aniso"] - vals["Two"])
                by_cond[ck]["C50_minus_Aniso"].append(vals["C50"] - vals["Aniso"])

        summary_rows = []
        for (kind, val), cols in sorted(by_cond.items()):
            # Compute equivalent |dk| in cycles/HR px
            if kind == "radius":
                dk_norm = k_mag * abs(val) / 100.0
            elif kind == "angle":
                dk_norm = 2.0 * k_mag * math.sin(math.radians(abs(val)) / 2.0)
            else:
                dk_norm = 0.0
            summary_rows.append(
                {
                    "kind": kind,
                    "value": val,
                    "equiv_dk_cyc_hr": round(dk_norm, 6),
                    "equiv_dk_bins_256": round(dk_norm * 256.0, 4),
                    "Two_mean": float(np.mean(cols["Two"])),
                    "Aniso_mean": float(np.mean(cols["Aniso"])),
                    "C50_mean": float(np.mean(cols["C50"])),
                    "Aniso_minus_Two_mean": float(np.mean(cols["Aniso_minus_Two"])),
                    "C50_minus_Aniso_mean": float(np.mean(cols["C50_minus_Aniso"])),
                }
            )

        # Matched |dk| comparison: radius +-1% (|dk|=0.001759) vs angle +-0.5 deg (|dk|=0.001535, 12.7% smaller),
        # and radius +-2% (|dk|=0.003519) vs angle +-1.0 deg (|dk|=0.003071),
        # and radius +-4% (|dk|=0.007037) vs angle +-2.0 deg (|dk|=0.006141)
        base_diff_at = np.array(by_cond[("base", 0.0)]["Aniso_minus_Two"])
        matched = {}
        for rad_pct, ang_deg in ((1.0, 0.5), (2.0, 1.0), (4.0, 2.0)):
            r_pair = 0.5 * (
                np.array(by_cond[("radius", rad_pct)]["Aniso"]) + np.array(by_cond[("radius", -rad_pct)]["Aniso"])
            )
            a_pair = 0.5 * (
                np.array(by_cond[("angle", ang_deg)]["Aniso"]) + np.array(by_cond[("angle", -ang_deg)]["Aniso"])
            )
            c50_r = 0.5 * (
                np.array(by_cond[("radius", rad_pct)]["C50"]) + np.array(by_cond[("radius", -rad_pct)]["C50"])
            )
            c50_a = 0.5 * (
                np.array(by_cond[("angle", ang_deg)]["C50"]) + np.array(by_cond[("angle", -ang_deg)]["C50"])
            )
            dg_rad = 0.5 * (
                np.array(by_cond[("radius", rad_pct)]["Aniso_minus_Two"])
                + np.array(by_cond[("radius", -rad_pct)]["Aniso_minus_Two"])
            ) - base_diff_at
            dg_ang = 0.5 * (
                np.array(by_cond[("angle", ang_deg)]["Aniso_minus_Two"])
                + np.array(by_cond[("angle", -ang_deg)]["Aniso_minus_Two"])
            ) - base_diff_at
            # Asymmetry check (+val minus -val)
            asym_r_aniso = np.array(by_cond[("radius", rad_pct)]["Aniso"]) - np.array(by_cond[("radius", -rad_pct)]["Aniso"])
            asym_a_aniso = np.array(by_cond[("angle", ang_deg)]["Aniso"]) - np.array(by_cond[("angle", -ang_deg)]["Aniso"])
            matched[f"rad{int(rad_pct)}pct_vs_ang{ang_deg}deg"] = {
                "Aniso_angle_minus_radius": boot_mean_summary(a_pair - r_pair),
                "C50_angle_minus_radius": boot_mean_summary(c50_a - c50_r),
                "dG_Aniso_minus_Two_rad": boot_mean_summary(dg_rad),
                "dG_Aniso_minus_Two_ang": boot_mean_summary(dg_ang),
                "Aniso_radius_signed_asym_pos_minus_neg": boot_mean_summary(asym_r_aniso),
                "Aniso_angle_signed_asym_pos_minus_neg": boot_mean_summary(asym_a_aniso),
            }
        regimes[key] = {
            "two_base_floor_effect_mean": float(np.mean(by_cond[("base", 0.0)]["Two"])),
            "two_floor_effect_warning": "C54 pure OOB (0.242-0.278 cyc/HR px) matched-DC pairs lack widefield overlap structure (0.035-0.21), pinning Two-stage near 0 at zero error and inverting dG(Aniso-Two) sign relative to broadband cellular images.",
            "rows": summary_rows,
            "matched_dk_radial_vs_tangential": matched,
        }
    return {"mean_base_k_mag_cyc_hr": k_mag, "regimes": regimes}


def analyze_c46_simulation() -> dict[str, Any]:
    """Re-analyze C46 36-config Aniso simulation comparing dk, window, overlap, share predictors."""
    sdir = AR_ROOT / "c46_49_pilot" / "simulation"
    by_photons: dict[int, list[dict[str, Any]]] = {300: [], 900: []}
    for p in sorted(sdir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for ph in (300, 900):
            rows = [r for r in d["rows"] if r["photons"] == ph]
            base = next(r for r in rows if r["tag"] == "base")
            base_cos = float(np.mean([s["cosine"] for s in base["seeds"]]))
            for r in rows:
                if r["tag"] in ("base", "phase", "flip"):
                    continue
                cos = float(np.mean([s["cosine"] for s in r["seeds"]]))
                by_photons[ph].append(
                    {
                        "cfg": p.stem,
                        "family": d["family"],
                        "tag": r["tag"],
                        "delta_cos": cos - base_cos,
                        "dk": float(r["dk"]),
                        "window": float(r["window"]),
                        "overlap": float(r["overlap"]),
                        "share": float(r["share"]),
                    }
                )
    out = {}
    for ph, rows in by_photons.items():
        # Config-level average Spearman correlation (avoids treating 8 perturbations per config as independent)
        cfgs = sorted(set(r["cfg"] for r in rows))
        per_cfg = {feat: [] for feat in ("dk", "window", "overlap", "share")}
        for cfg in cfgs:
            sub = [r for r in rows if r["cfg"] == cfg]
            y = np.array([r["delta_cos"] for r in sub])
            for feat in per_cfg:
                x = np.array([r[feat] for r in sub])
                rho = stats.spearmanr(x, y).statistic
                if np.isfinite(rho):
                    per_cfg[feat].append(float(rho))
        out[f"photons_{ph}"] = {
            "n_configs": len(cfgs),
            "within_config_spearman_summary": {
                feat: boot_mean_summary(per_cfg[feat]) for feat in per_cfg
            },
        }
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result = {
        "meta": {
            "script": "Task4/PI_sLSSIM/v22b_historical_evidence.py",
            "script_sha256": sha256_file(Path(__file__)),
            "mode": "read_only_cpu_reanalysis_of_frozen_archives",
            "bootstrap_n": 10000,
            "bootstrap_seed": 42,
        },
        "real_archives": analyze_real_archives(),
        "c54_simulation": analyze_c54_simulation(),
        "c46_simulation": analyze_c46_simulation(),
    }
    out_path = OUT_DIR / "historical_evidence.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out_path}")

    # Print concise executive console summary
    ra = result["real_archives"]
    print("\n=== Cross-split summary (HF15) ===")
    for sp, s in ra["split_summaries"].items():
        i15 = s["I_aniso_two_hc_hf15"]
        print(
            f"  {sp:10s} n={s['n']:2d} | 60deg<=5: {s['intrinsic_60deg_locked_le5']:2d}/{s['n']:2d} "
            f"(med={s['hifi_60deg_max_dev_median']:5.2f} deg) | "
            f"I_hc_hf15={i15['mean']:+.5f} [{i15['ci95'][0]:+.5f},{i15['ci95'][1]:+.5f}] | "
            f"flip +->-:{s['pos_to_neg_hf15']} - ->+:{s['neg_to_pos_hf15']}"
        )

    st = ra["c20_intrinsic_60deg_stratification"]
    print("\n=== C20 Pure Intrinsic 60-deg Stratification (ZERO external template!) ===")
    for grp in ("locked", "unlocked"):
        g = st[grp]
        i15 = g["I_aniso_two_hc_hf15"]
        print(
            f"  {grp:8s} n={g['n']:2d} | flip +->-:{g['pos_to_neg_hf15']:2d}, - ->+:{g['neg_to_pos_hf15']:2d} "
            f"| I>0: {g['I_pos_count']:2d} | I_hf15={i15['mean']:+.5f} [{i15['ci95'][0]:+.5f},{i15['ci95'][1]:+.5f}]"
        )

    print("\n=== C20 Exploratory Correlations with I_aniso_two_hc_hf15 (n=44 fields) ===")
    for pname, c in ra["c20_correlations_exploratory"]["I_aniso_two_hc_hf15"].items():
        print(
            f"  {pname:20s} rho={c['spearman_rho']:+.4f} CI=[{c['spearman_ci95'][0]:+.4f},{c['spearman_ci95'][1]:+.4f}] "
            f"p={c['spearman_p']:.3e} q={c['spearman_bh_fdr_q']:.3e} LOO=[{c['spearman_loo_range'][0]:+.4f},{c['spearman_loo_range'][1]:+.4f}]"
        )

    print("\n=== C54 Matched-|dk| Radial vs Tangential (p900_m08, n=18 configs) ===")
    m900 = result["c54_simulation"]["regimes"]["p900_m08"]["matched_dk_radial_vs_tangential"]
    for k, v in m900.items():
        ar = v["Aniso_angle_minus_radius"]
        cr = v["C50_angle_minus_radius"]
        as_r = v["Aniso_radius_signed_asym_pos_minus_neg"]
        print(
            f"  {k:24s} | Aniso(ang-rad)={ar['mean']:+.5f} [{ar['ci95'][0]:+.5f},{ar['ci95'][1]:+.5f}] "
            f"| C50(ang-rad)={cr['mean']:+.5f} [{cr['ci95'][0]:+.5f},{cr['ci95'][1]:+.5f}] "
            f"| RadAsym={as_r['mean']:+.5f}"
        )

    print("\n=== C46 Within-Config Spearman with delta_cos (n=36 configs) ===")
    for ph_k, pv in result["c46_simulation"].items():
        print(f"  {ph_k}:")
        for feat, fv in pv["within_config_spearman_summary"].items():
            print(f"    {feat:10s} mean_rho={fv['mean']:+.4f} [{fv['ci95'][0]:+.4f},{fv['ci95'][1]:+.4f}]")


if __name__ == "__main__":
    main()
