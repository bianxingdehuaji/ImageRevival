"""
C31 `c31_multi_wiener` independent cross-examination: static / statistics audit.

Read-only with respect to Builder artifacts.  Does NOT train, does NOT write the
Builder JSONs, database, checkpoints or logs.  All examiner artifacts go to
`output/Task4/PI_sLSSIM/audit_c31_multi_wiener/`.

Usage:
    .venv\\Scripts\\python.exe Task4/PI_sLSSIM/audit_c31_multi_wiener.py

The frozen-weight replay and channel-ablation probes live in
`audit_c31_multi_wiener_frozen.py`.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "Task4" / "PI_sLSSIM") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "Task4" / "PI_sLSSIM"))

from Task4.PI_sLSSIM.run_c31_broadnet import (
    BIOSR4_ROOT,
    BIOTISR_ROOT,
    STRESS_ROOT,
    build_model,
    estimate_triad_carriers_2d,
)
from Task4.PI_sLSSIM.run_c27_biosr4 import state_dict_sha256

OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "audit_c31_multi_wiener"
DB_PATH = PROJECT_ROOT / "db" / "sim_experiments.db"

# run_id -> (tag, where the Builder JSON lives)
C31_RUNS = {
    159: ("c31_heterodyne_dft_s42", "archive_records/c31"),
    160: ("c31_triad_blind_s42", "archive_records/c31"),
    161: ("c31_learn_adapter_aug_s42", "archive_records/c31"),
    162: ("c31_multi_wiener_s42", "c31_results"),
    163: ("c31_multi_wiener_s123", "c31_results"),
    164: ("c31_multi_wiener_s2026", "c31_results"),
    165: ("c31_multi_wiener_dc_anchor_s42", "c31_results"),
}

BASELINE_FAMILIES = {
    "full9": ("c27_full9_s{seed}.json", (136, 152, 153)),
    "sim_demod_rcan": ("c27_sim_demod_rcan_s{seed}.json", (138, 141, 142)),
    "eq_fullstem": ("c27_eq_fullstem_s{seed}.json", (140, 143, 144)),
}
SEEDS = (42, 123, 2026)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(rel: str) -> dict:
    return json.loads((PROJECT_ROOT / rel).read_text(encoding="utf-8"))


def row_map(payload: dict) -> dict:
    return {r["file"]: r for r in payload["biosr4_val_rows"]}


def c31_json_path(run_id: int) -> Path:
    tag, where = C31_RUNS[run_id]
    return PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / where / f"{tag}.json"


def load_c31(run_id: int) -> dict:
    return json.loads(c31_json_path(run_id).read_text(encoding="utf-8"))


def load_baseline(family: str, seed: int) -> dict:
    pat, _ = BASELINE_FAMILIES[family]
    p = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records" / "c27" / pat.format(seed=seed)
    return json.loads(p.read_text(encoding="utf-8"))


def bootstrap(diff: np.ndarray, seed: int = 42, B: int = 10000) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = diff[rng.integers(0, n, size=(B, n))].mean(axis=1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def hierarchical_bootstrap(diffs_by_seed: np.ndarray, seed: int = 42, B: int = 10000) -> list[float]:
    """Resample BOTH the 3 seeds and the 34 fields (two-way paired cluster bootstrap)."""
    rng = np.random.default_rng(seed)
    n_seed, n_field = diffs_by_seed.shape
    out = np.empty(B)
    for b in range(B):
        si = rng.integers(0, n_seed, n_seed)
        fi = rng.integers(0, n_field, n_field)
        out[b] = diffs_by_seed[si][:, fi].mean()
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


# ---------------------------------------------------------------------------
# 1. DB / JSON / checkpoint metadata audit
# ---------------------------------------------------------------------------
def audit_metadata() -> dict:
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    results = {}
    for rid in sorted(C31_RUNS):
        tag, _ = C31_RUNS[rid]
        jp = c31_json_path(rid)
        payload = json.loads(jp.read_text(encoding="utf-8"))
        run = con.execute("SELECT * FROM sim_runs WHERE run_id=?", (rid,)).fetchone()
        run = dict(run)
        ckpt_rel = payload["ckpt_path"]
        ckpt_p = PROJECT_ROOT / ckpt_rel
        ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
        sd = ck["model_state_dict"]
        # parameter count from a fresh model instance (the authoritative count)
        torch.manual_seed(int(ck["seed"]))
        m = build_model(str(ck["arm"]))
        n_params = sum(p.numel() for p in m.parameters())
        recomputed_init = state_dict_sha256(m.state_dict())
        # per-field DB vs JSON
        rows = con.execute(
            "SELECT sample_name, model_psnr, model_ssim, model_nrmse, eval_split "
            "FROM sim_metrics WHERE run_id=?",
            (rid,),
        ).fetchall()
        db_rows = {r["sample_name"]: dict(r) for r in rows}
        json_rows = row_map(payload)
        max_abs = 0.0
        missing = sorted(set(json_rows) - set(db_rows))
        for k, r in json_rows.items():
            if k not in db_rows:
                continue
            for f_db, f_js in (
                ("model_psnr", "psnr"),
                ("model_ssim", "ssim"),
                ("model_nrmse", "nrmse"),
            ):
                max_abs = max(max_abs, abs(float(db_rows[k][f_db]) - float(r[f_js])))
        ckpt_file_sha = sha256_file(ckpt_p)
        sd_sha = state_dict_sha256(sd)

        # summary from JSON rows vs JSON summary
        all_psnr = float(np.mean([r["psnr"] for r in payload["biosr4_val_rows"]]))
        all_ssim = float(np.mean([r["ssim"] for r in payload["biosr4_val_rows"]]))

        results[str(rid)] = {
            "tag": tag,
            "json_path": str(jp.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "json_sha256": sha256_file(jp),
            "db_model_name": run["model_name"],
            "db_task_tag": run["task_tag"],
            "db_epochs": run["epochs"],
            "db_lr": run["lr"],
            "db_ckpt_path": run["ckpt_path"],
            "ckpt_exists": ckpt_p.exists(),
            "ckpt_file_sha256": ckpt_file_sha,
            "ckpt_state_dict_sha256": sd_sha,
            "ckpt_initial_sha256": ck.get("initial_sha256"),
            "recomputed_initial_sha256": recomputed_init,
            "initial_sha_match": recomputed_init == ck.get("initial_sha256"),
            "ckpt_n_params": ck.get("n_params"),
            "recomputed_n_params": n_params,
            "json_n_params": payload.get("n_params"),
            "n_params_delta_vs_2497977": n_params - 2497977,
            "ckpt_arm": ck.get("arm"),
            "ckpt_seed": ck.get("seed"),
            "ckpt_training_args": ck.get("training_args"),
            "ckpt_best_loss": ck.get("best_loss"),
            "json_best_loss": payload.get("best_loss"),
            "db_best_loss": run["best_loss"],
            "json_run_id": payload.get("run_id"),
            "json_arm": payload.get("arm"),
            "json_seed": payload.get("seed"),
            "db_metric_count": len(rows),
            "db_eval_splits": sorted({r["eval_split"] for r in rows}),
            "db_vs_json_max_abs_metric_diff": max_abs,
            "db_vs_json_missing_rows": missing,
            "json_rows_n": len(payload["biosr4_val_rows"]),
            "json_all_psnr_from_rows": round(all_psnr, 5),
            "json_all_psnr_summary": payload["biosr4_val_summary"]["all_34"]["psnr"],
            "json_all_ssim_from_rows": round(all_ssim, 5),
            "json_all_ssim_summary": payload["biosr4_val_summary"]["all_34"]["ssim"],
            "corrections": [
                dict(r)
                for r in con.execute(
                    "SELECT * FROM sim_run_corrections WHERE run_id=?", (rid,)
                ).fetchall()
            ],
        }
    con.close()
    return results


# ---------------------------------------------------------------------------
# 2. Dataset alignment & leakage surfaces
# ---------------------------------------------------------------------------
def _names(root: Path) -> list[str]:
    return sorted(p.name for p in root.glob("*.tif"))


def audit_data_alignment() -> dict:
    val_raw = PROJECT_ROOT / "datasets" / "Task4" / "biosr4" / "val" / "raw"
    val_gt = PROJECT_ROOT / "datasets" / "Task4" / "biosr4" / "val" / "gt"
    train_raw = PROJECT_ROOT / "datasets" / "Task4" / "biosr4" / "train" / "raw"
    train_gt = PROJECT_ROOT / "datasets" / "Task4" / "biosr4" / "train" / "gt"
    vn, vg = _names(val_raw), _names(val_gt)
    tn, tg = _names(train_raw), _names(train_gt)
    c31_42 = load_c31(162)
    c31_names = [r["file"] for r in c31_42["biosr4_val_rows"]]
    struct_counts = {}
    for r in c31_42["biosr4_val_rows"]:
        struct_counts[r["struct"]] = struct_counts.get(r["struct"], 0) + 1

    baseline_alignment = {}
    for fam, (_, run_ids) in BASELINE_FAMILIES.items():
        for s in SEEDS:
            b = load_baseline(fam, s)
            names = [r["file"] for r in b["biosr4_val_rows"]]
            baseline_alignment[f"{fam}_s{s}"] = {
                "same_names_as_c31": names == c31_names,
                "n_rows": len(names),
                "run_id_matches": b.get("run_id") in run_ids,
            }

    stress = {}
    for sp in ("snr_low", "snr_very_low", "mie_scattering", "zernike_aberration"):
        d = STRESS_ROOT / sp
        stress[sp] = {"raw_n": len(_names(d / "raw")), "gt_n": len(_names(d / "gt"))}

    bio_raw = _names(BIOTISR_ROOT / "raw")
    bio_gt = _names(BIOTISR_ROOT / "gt")
    kept = [n for n in bio_raw if "Cell_054" not in n]
    return {
        "val_raw_n": len(vn),
        "val_gt_n": len(vg),
        "val_raw_gt_same_names": vn == vg,
        "train_raw_n": len(tn),
        "train_gt_n": len(tg),
        "train_raw_gt_same_names": tn == tg,
        "train_val_overlap": sorted(set(tn) & set(vn)),
        "val_struct_counts": struct_counts,
        "c31_val_names_sha256": hashlib.sha256("\n".join(c31_names).encode()).hexdigest(),
        "val_rows_same_order_as_directory": sorted(c31_names) == vn,
        "baseline_alignment": baseline_alignment,
        "stress": stress,
        "biotisr_raw_n": len(bio_raw),
        "biotisr_gt_n": len(bio_gt),
        "biotisr_kept_after_cell054_filter": len(kept),
        "biotisr_cell054_names": [n for n in bio_raw if "Cell_054" in n],
        "biotisr_dev10": kept[:10],
        "biotisr_holdout_last": kept[-1],
    }


# ---------------------------------------------------------------------------
# 3. Statistics: 3 seeds, paired bootstrap, leave-one-out sensitivity
# ---------------------------------------------------------------------------
def _field_vec(payload: dict, names: list[str], metric: str = "psnr") -> np.ndarray:
    m = row_map(payload)
    return np.array([float(m[k][metric]) for k in names], dtype=np.float64)


def _stats_for(diffs: np.ndarray, names: list[str], structs: list[str]) -> dict:
    """diffs: (n_seed, n_field)."""
    dbar = diffs.mean(axis=0)
    out = {
        "delta_mean": round(float(dbar.mean()), 5),
        "wins": int((dbar > 0).sum()),
        "n": int(len(dbar)),
        "ci95_field_bootstrap_seedavg": [round(float(x), 5) for x in bootstrap(dbar)],
        "ci95_hierarchical_seed_field_bootstrap": [
            round(float(x), 5) for x in hierarchical_bootstrap(diffs)
        ],
        "per_seed_delta_mean": [round(float(v), 5) for v in diffs.mean(axis=1)],
        "per_seed_ci95": [
            [round(float(x), 5) for x in bootstrap(diffs[s])] for s in range(diffs.shape[0])
        ],
        "per_seed_wins": [int((diffs[s] > 0).sum()) for s in range(diffs.shape[0])],
        "by_structure": {},
    }
    for st in ("CCPs", "ER", "Factin", "Microtubules"):
        m = np.array([x == st for x in structs])
        out["by_structure"][st] = {
            "delta_mean": round(float(dbar[m].mean()), 5),
            "wins": int((dbar[m] > 0).sum()),
            "n": int(m.sum()),
            "ci95": [round(float(x), 5) for x in bootstrap(dbar[m])],
        }
    # leave-one-structure-out
    out["leave_one_structure_out"] = {}
    for st in ("CCPs", "ER", "Factin", "Microtubules"):
        m = np.array([x == st for x in structs])
        dd = dbar[~m]
        out["leave_one_structure_out"]["drop_" + st] = {
            "delta_mean": round(float(dd.mean()), 5),
            "ci95": [round(float(x), 5) for x in bootstrap(dd)],
            "ci_excludes_zero": bool(bootstrap(dd)[0] > 0.0),
        }
    # leave-one-field-out
    drop_means = np.array([np.delete(dbar, i).mean() for i in range(len(dbar))])
    include_zero = []
    for i in range(len(dbar)):
        ci = bootstrap(np.delete(dbar, i))
        if ci[0] <= 0.0:
            include_zero.append(names[i])
    out["leave_one_field_out"] = {
        "delta_mean_min": round(float(drop_means.min()), 5),
        "delta_mean_max": round(float(drop_means.max()), 5),
        "n_removals_whose_95ci_contains_zero": len(include_zero),
        "removals_whose_95ci_contains_zero": include_zero,
    }
    # ER contribution accounting
    m_er = np.array([x == "ER" for x in structs])
    out["er_share_of_total_delta_sum_pct"] = round(
        float(dbar[m_er].sum() / dbar.sum() * 100.0), 2
    )
    out["non_er_delta_mean"] = round(float(dbar[~m_er].mean()), 5)
    return out


def audit_statistics() -> dict:
    c31 = {s: load_c31(162 + i) for i, s in enumerate(SEEDS)}
    names = [r["file"] for r in c31[42]["biosr4_val_rows"]]
    structs = [r["struct"] for r in c31[42]["biosr4_val_rows"]]

    per_model = {
        "c31_multi_wiener": c31,
        "full9": {s: load_baseline("full9", s) for s in SEEDS},
        "sim_demod_rcan": {s: load_baseline("sim_demod_rcan", s) for s in SEEDS},
        "eq_fullstem": {s: load_baseline("eq_fullstem", s) for s in SEEDS},
    }
    means = {}
    for name, d in per_model.items():
        ps = [float(d[s]["biosr4_val_summary"]["all_34"]["psnr"]) for s in SEEDS]
        ss = [float(d[s]["biosr4_val_summary"]["all_34"]["ssim"]) for s in SEEDS]
        means[name] = {
            "psnr_per_seed": [round(x, 5) for x in ps],
            "psnr_mean": round(float(np.mean(ps)), 5),
            "psnr_std_pop": round(float(np.std(ps)), 5),
            "psnr_std_sample": round(float(np.std(ps, ddof=1)), 5),
            "ssim_per_seed": [round(x, 5) for x in ss],
            "ssim_mean": round(float(np.mean(ss)), 5),
            "ssim_std_pop": round(float(np.std(ss)), 5),
            "ssim_std_sample": round(float(np.std(ss, ddof=1)), 5),
        }

    comparisons = {}
    for ref in ("sim_demod_rcan", "eq_fullstem", "full9"):
        diffs = np.stack(
            [
                _field_vec(c31[s], names, "psnr")
                - _field_vec(per_model[ref][s], names, "psnr")
                for s in SEEDS
            ]
        )
        ss_diffs = np.stack(
            [
                _field_vec(c31[s], names, "ssim")
                - _field_vec(per_model[ref][s], names, "ssim")
                for s in SEEDS
            ]
        )
        comp = _stats_for(diffs, names, structs)
        comp["ssim_overall"] = {
            "delta_mean": round(float(ss_diffs.mean()), 5),
            "wins": int((ss_diffs.mean(axis=0) > 0).sum()),
            "ci95": [round(float(x), 5) for x in bootstrap(ss_diffs.mean(axis=0))],
        }
        comparisons["vs_" + ref] = comp

    # reported digest
    return {
        "seeds": list(SEEDS),
        "n_fields": len(names),
        "per_model_seed_summary": means,
        "comparisons": comparisons,
    }


# ---------------------------------------------------------------------------
# 4. Heterodyne DFT matrix / Gabor-bank static correctness check
# ---------------------------------------------------------------------------
def audit_heterodyne() -> dict:
    torch.manual_seed(42)
    m = build_model("heterodyne_dft")
    mat = m.dft_mat.detach().cpu().numpy().reshape(9, 9)
    # synthetic exact 3-phase frames: I_p = dc + 2 Re(c e^{i 2pi p/3})
    rng = np.random.default_rng(0)
    dc = rng.normal(size=(3, 5, 5))
    c = rng.normal(size=(3, 5, 5)) + 1j * rng.normal(size=(3, 5, 5))
    frames = np.zeros((9, 5, 5), dtype=np.float64)
    for d in range(3):
        for p in range(3):
            frames[d * 3 + p] = dc[d] + 2.0 * np.real(c[d] * np.exp(1j * 2 * np.pi * p / 3.0))
    got = (mat @ frames.reshape(9, -1)).reshape(9, 5, 5)
    exp = np.zeros_like(got)
    exp[0:3] = dc
    exp[3:6] = 2.0 * np.real(c)
    exp[6:9] = 2.0 * np.imag(c)
    err = float(np.max(np.abs(got - exp)))

    # Compare against the project's deterministic c25 demod convention
    r3 = frames.reshape(3, 3, 5, 5)
    ph = np.exp(-2j * np.pi * np.arange(3) / 3.0)[None, :, None, None]
    ac = (r3 * ph).mean(axis=1) * 2.0
    d25 = np.concatenate(
        [r3.mean(axis=1), ac.real, ac.imag], axis=0
    )
    err_c25 = float(np.max(np.abs(got - d25)))

    w = m.hetero_dw.weight.detach().cpu().numpy()[:, 0]  # (24,15,15)
    # Frequency peak of each 15x15 kernel (zero-padded FFT, in cycles/sample)
    peaks = []
    for k in w:
        sp = np.abs(np.fft.fftshift(np.fft.fft2(k, s=(64, 64))))
        iy, ix = np.unravel_index(int(np.argmax(sp)), sp.shape)
        fy = (iy - 32) / 64.0
        fx = (ix - 32) / 64.0
        peaks.append((fy, fx, float(np.hypot(fy, fx))))
    radii = sorted({round(p[2], 3) for p in peaks})
    return {
        "dft_matrix": [[round(float(v), 6) for v in row] for row in mat],
        "dft_synthetic_max_abs_err_vs_expected": err,
        "dft_synthetic_max_abs_err_vs_c25_convention": err_c25,
        "hetero_dw_weight_shape": list(w.shape),
        "gabor_bank_fft_peak_radii_topk": radii,
        "gabor_bank_peak_radius_min": round(min(p[2] for p in peaks), 4),
        "gabor_bank_peak_radius_max": round(max(p[2] for p in peaks), 4),
        "n_params_total": sum(p.numel() for p in m.parameters()),
        "n_params_delta_vs_backbone": sum(p.numel() for p in m.parameters()) - 2497977,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "metadata": audit_metadata(),
        "data_alignment": audit_data_alignment(),
        "statistics": audit_statistics(),
        "heterodyne_static": audit_heterodyne(),
    }
    (OUT_DIR / "static_audit.json").write_text(
        json.dumps(out, indent=2, default=str), encoding="utf-8"
    )
    meta = out["metadata"]
    print("=== metadata ===")
    for rid, r in meta.items():
        print(
            rid,
            r["tag"],
            "nparam",
            r["recomputed_n_params"],
            "d",
            r["n_params_delta_vs_2497977"],
            "init_match",
            r["initial_sha_match"],
            "db_json_maxdiff",
            r["db_vs_json_max_abs_metric_diff"],
            "rows",
            r["db_metric_count"],
            "loss_ok",
            abs(round(float(r["ckpt_best_loss"]), 6) - float(r["json_best_loss"])) < 1e-9,
        )
    print("=== statistics ===")
    st = out["statistics"]
    for k, v in st["per_model_seed_summary"].items():
        print(k, v["psnr_mean"], "±pop", v["psnr_std_pop"], "±sample", v["psnr_std_sample"], v["ssim_mean"])
    for k, v in st["comparisons"].items():
        print(
            k,
            "delta",
            v["delta_mean"],
            "CI",
            v["ci95_field_bootstrap_seedavg"],
            "hierCI",
            v["ci95_hierarchical_seed_field_bootstrap"],
            "wins",
            v["wins"],
            "nonER",
            v["non_er_delta_mean"],
            "ERshare",
            v["er_share_of_total_delta_sum_pct"],
        )
    print("=== heterodyne ===")
    print(out["heterodyne_static"])
    print("WROTE", OUT_DIR / "static_audit.json")


if __name__ == "__main__":
    main()
