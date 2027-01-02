"""B3: C38 CCPs (12 fields) dual-reference frozen GPU evaluation for Two-stage and Aniso.

Exact budget: 12 fields x 2 models (Two 138/141/142, Aniso 173/195/197)
              x 3 seeds (42, 123, 2026) x 2 sources (classic, hifi) = 144 runs.
Zero training, zero DB writes, zero new DART forward passes (reuses v2_1_dart_c20_c38).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "Task4" / "PI_sLSSIM"))

from Task4.PI_sLSSIM import run_c32_suite as c
from Task4.PI_sLSSIM.audit_c36_carrier import transferred
from Task4.PI_sLSSIM.eval_c34_biotisr import cosine, predict
from Task4.PI_sLSSIM.eval_c38_external import get_model
from Task4.PI_sLSSIM.review_c34_frozen import corr, spectrum

ARCHIVE_ROOT = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records"
OUT_DIR = ARCHIVE_ROOT / "v2_1_phase2_builder_b" / "c38_dual"
C38_ROOT = PROJECT_ROOT / "datasets" / "Task4" / "external_c38"
SIM_DB = PROJECT_ROOT / "db" / "sim_experiments.db"
EXPECTED_SIM_DB_SHA256 = "1bbb6b3ec37c3f701e999a10ea173f4f9ad045344a004695585a268200203643"

RUN_MAP = {
    "Two": [(42, 138), (123, 141), (2026, 142)],
    "Aniso": [(42, 173), (123, 195), (2026, 197)],
}
ALERT_THRESH_HF = 1e-4  # From r221_look_back_II/v1/replay_protocol.json


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def bootstrap_ci(vals: np.ndarray, n_boot: int = 10000, seed: int = 42, alpha: float = 0.05) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return [float(lo), float(hi)]


def exact_sign_p(vals: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    pos = int(np.sum(arr > 0.0))
    neg = int(np.sum(arr < 0.0))
    tie = int(np.sum(arr == 0.0))
    n_nz = pos + neg
    if n_nz == 0:
        p = 1.0
    else:
        k = min(pos, neg)
        p = min(1.0, 2.0 * sum(math.comb(n_nz, i) for i in range(k + 1)) / (2.0**n_nz))
    return {"pos": pos, "neg": neg, "tie": tie, "p_two_sided": float(p)}


def loo_range(vals: np.ndarray) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    s = float(arr.sum())
    loos = (s - arr) / (arr.size - 1)
    return [float(loos.min()), float(loos.max())]


def stats_1d(vals: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "ci95": bootstrap_ci(arr, n_boot=10000, seed=42),
        "sign": exact_sign_p(arr),
        "loo_range": loo_range(arr),
    }


def main() -> None:
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA GPU required"
    assert sha256_file(SIM_DB) == EXPECTED_SIM_DB_SHA256, "SIM DB SHA mismatch"

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = OUT_DIR / "seed_fields.csv"

    # 1. Pre-flight verification: DB checkpoints, seeds, files, and signed k consistency
    conn = sqlite3.connect(f"file:{SIM_DB.as_posix()}?mode=ro", uri=True)
    cur = conn.cursor()
    ckpt_meta: dict[int, dict[str, Any]] = {}
    for mname, pairs in RUN_MAP.items():
        for seed, rid in pairs:
            rel_ckpt, db_model = cur.execute(
                "SELECT ckpt_path, model_name FROM sim_runs WHERE run_id=?", (rid,)
            ).fetchone()
            abs_ckpt = PROJECT_ROOT / rel_ckpt
            assert abs_ckpt.exists(), f"Missing ckpt for run {rid}: {abs_ckpt}"
            ck_obj = torch.load(abs_ckpt, map_location="cpu", weights_only=True)
            assert int(ck_obj.get("seed", seed)) == seed, f"Seed mismatch run {rid}"
            ckpt_meta[rid] = {
                "model": mname,
                "seed": seed,
                "db_model_name": db_model,
                "ckpt_path": rel_ckpt,
                "ckpt_sha256": sha256_file(abs_ckpt),
            }
    conn.close()

    directions = load_json(ARCHIVE_ROOT / "r221_used_evidence" / "v1" / "directions.json")
    ccp_key = next(k for k in directions if "ccp" in k.lower())
    ccp_files = sorted(directions[ccp_key].keys())
    assert len(ccp_files) == 12, f"Expected 12 CCP fields, got {len(ccp_files)}"

    # Verify exact signed k consistency across c38/exchange, c36/hifi_transfer, and directions.json
    file_meta: dict[str, dict[str, Any]] = {}
    k_by_field_src: dict[tuple[str, str], np.ndarray] = {}
    hist_scores: dict[tuple[str, str, str, int], tuple[float, float]] = {}

    for fname in ccp_files:
        raw_p = C38_ROOT / "raw" / fname
        gt_p = C38_ROOT / "gt" / fname
        assert raw_p.exists() and gt_p.exists()
        ex_rec = load_json(ARCHIVE_ROOT / "c38" / "exchange" / f"{fname}.json")
        hf_rec = load_json(ARCHIVE_ROOT / "c36" / "hifi_transfer" / f"{fname}.json")
        dir_axes = directions[ccp_key][fname]
        dir_axes = dir_axes if isinstance(dir_axes, list) else dir_axes["axes"]

        k_classic_ex = np.asarray(ex_rec["classic_k"], dtype=np.float64)
        k_classic_dir = np.asarray([ax["classic"] for ax in dir_axes], dtype=np.float64)
        k_hifi_tr = np.asarray(hf_rec["k"], dtype=np.float64)
        k_hifi_dir = np.asarray([ax["hifi"] for ax in dir_axes], dtype=np.float64)

        assert float(np.max(np.abs(k_classic_ex - k_classic_dir))) == 0.0, f"Classic k mismatch {fname}"
        assert float(np.max(np.abs(k_hifi_tr - k_hifi_dir))) == 0.0, f"HiFi k mismatch {fname}"

        k_by_field_src[(fname, "classic")] = k_classic_ex
        k_by_field_src[(fname, "hifi")] = k_hifi_tr
        file_meta[fname] = {
            "raw_sha256": sha256_file(raw_p),
            "gt_sha256": sha256_file(gt_p),
        }

        # Historical clipped scores: classic=[two_3seeds, aniso_3seeds], hifi=two/aniso
        for s_idx, (seed, _) in enumerate(RUN_MAP["Two"]):
            hist_scores[(fname, "classic", "Two", seed)] = (
                float(ex_rec["classic"][0][s_idx][0]),
                float(ex_rec["classic"][0][s_idx][1]),
            )
            hist_scores[(fname, "hifi", "Two", seed)] = (
                float(hf_rec["two"][s_idx][0]),
                float(hf_rec["two"][s_idx][1]),
            )
        for s_idx, (seed, _) in enumerate(RUN_MAP["Aniso"]):
            hist_scores[(fname, "classic", "Aniso", seed)] = (
                float(ex_rec["classic"][1][s_idx][0]),
                float(ex_rec["classic"][1][s_idx][1]),
            )
            hist_scores[(fname, "hifi", "Aniso", seed)] = (
                float(hf_rec["aniso"][s_idx][0]),
                float(hf_rec["aniso"][s_idx][1]),
            )

    # Save protocol lock BEFORE inference
    protocol = {
        "task": "v2.1_PhaseII_B3_C38_CCPs_DualRef",
        "budget_model_field_runs": 144,
        "fields_count": 12,
        "sources": ["classic", "hifi"],
        "models_and_runs": ckpt_meta,
        "files_sha256": file_meta,
        "signed_k_zero_diff_verified": True,
        "references": {
            "A_clipped": "c.norm_gt_01(gt_raw)",
            "B_signed": "gt_raw.astype(np.float64) (no negative clipping)",
        },
        "metrics": {
            "hf15": "0.15-0.30 cycles/HR px, demeaned Hann FFT2 cosine (review_c34_frozen.spectrum + eval_c34_biotisr.cosine)",
            "hf22": "0.22-0.34 cycles/HR px, demeaned Hann FFT2 cosine",
            "pearson": "review_c34_frozen.corr",
        },
        "alert_threshold_hf": ALERT_THRESH_HF,
        "alert_threshold_source": "output/Task4/PI_sLSSIM/archive_records/r221_look_back_II/v1/replay_protocol.json",
        "bootstrap_config": {"rng": "numpy.random.default_rng(42)", "n_boot": 10000, "ci": 0.95},
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "internal_phase_notes": {
            "Two": "audit_c36_carrier.transferred(raw, k): fixes DEFAULT_CARRIERS_CYC_PER_HR=k with refine_carrier=False; re-estimates initial phase per direction internally.",
            "Aniso": "run_c32_suite.compute_aniso_diff_wiener_9ch(raw, known_carriers_cyc_hr=k): fixes k; re-estimates initial phase and coherence weights per direction internally.",
        },
    }
    (OUT_DIR / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Resume support: load any existing completed rows without overwriting
    existing_rows: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (r["field"], r["source"], r["model"], int(r["seed"]))
                existing_rows[key] = r

    # 2. Load frozen models once and execute missing runs (strictly <= 144 total)
    loaded_models: dict[int, torch.nn.Module] = {}
    for pairs in RUN_MAP.values():
        for _, rid in pairs:
            loaded_models[rid] = get_model(rid)[1]

    seed_rows: list[dict[str, Any]] = []
    executed_now = 0
    for f_idx, fname in enumerate(ccp_files):
        raw = tifffile.imread(C38_ROOT / "raw" / fname)
        gt_s = tifffile.imread(C38_ROOT / "gt" / fname).astype(np.float64)
        gt_c = c.norm_gt_01(gt_s)
        sp_c = spectrum(gt_c)
        sp_s = spectrum(gt_s)

        for src in ["classic", "hifi"]:
            k_arr = k_by_field_src[(fname, src)]
            feat_two = None
            feat_aniso = None
            for mname, pairs in RUN_MAP.items():
                for seed, rid in pairs:
                    key = (fname, src, mname, seed)
                    if key in existing_rows:
                        seed_rows.append(existing_rows[key])
                        continue
                    if mname == "Two":
                        if feat_two is None:
                            feat_two = transferred(raw, k_arr)
                        ft = feat_two
                    else:
                        if feat_aniso is None:
                            feat_aniso = c.compute_aniso_diff_wiener_9ch(raw, known_carriers_cyc_hr=k_arr)
                        ft = feat_aniso

                    pred = predict(loaded_models[rid], ft)
                    sp_p = spectrum(pred)
                    hf15_c = float(cosine(sp_p[0], sp_c[0]))
                    hf22_c = float(cosine(sp_p[1], sp_c[1]))
                    pr_c = float(corr(pred, gt_c))
                    hf15_s = float(cosine(sp_p[0], sp_s[0]))
                    hf22_s = float(cosine(sp_p[1], sp_s[1]))
                    pr_s = float(corr(pred, gt_s))

                    h15_old, h22_old = hist_scores[key]
                    row = {
                        "field": fname,
                        "source": src,
                        "model": mname,
                        "seed": seed,
                        "run_id": rid,
                        "hf15_clipped": hf15_c,
                        "hf22_clipped": hf22_c,
                        "pearson_clipped": pr_c,
                        "hf15_signed": hf15_s,
                        "hf22_signed": hf22_s,
                        "pearson_signed": pr_s,
                        "hist_hf15_clipped": h15_old,
                        "hist_hf22_clipped": h22_old,
                        "diff_hf15_clipped": hf15_c - h15_old,
                        "diff_hf22_clipped": hf22_c - h22_old,
                    }
                    seed_rows.append(row)
                    executed_now += 1
        print(f"[B3 C38 CCPs] {f_idx + 1}/12 fields done ({time.time() - t0:.1f}s)", flush=True)

    assert len(seed_rows) == 144, f"Expected 144 rows, got {len(seed_rows)}"

    # Write seed_fields.csv & replay_comparison.csv
    with cache_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(seed_rows[0].keys()))
        w.writeheader()
        w.writerows(seed_rows)

    replay_rows = []
    abs_d15, abs_d22 = [], []
    alerts_15 = 0
    alerts_22 = 0
    for r in seed_rows:
        d15 = float(r["diff_hf15_clipped"])
        d22 = float(r["diff_hf22_clipped"])
        abs_d15.append(abs(d15))
        abs_d22.append(abs(d22))
        a15 = int(abs(d15) > ALERT_THRESH_HF)
        a22 = int(abs(d22) > ALERT_THRESH_HF)
        alerts_15 += a15
        alerts_22 += a22
        replay_rows.append(
            {
                "field": r["field"],
                "source": r["source"],
                "model": r["model"],
                "seed": r["seed"],
                "run_id": r["run_id"],
                "new_hf15_clipped": r["hf15_clipped"],
                "hist_hf15_clipped": r["hist_hf15_clipped"],
                "diff_hf15": d15,
                "alert_hf15": a15,
                "new_hf22_clipped": r["hf22_clipped"],
                "hist_hf22_clipped": r["hist_hf22_clipped"],
                "diff_hf22": d22,
                "alert_hf22": a22,
            }
        )
    with (OUT_DIR / "replay_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(replay_rows[0].keys()))
        w.writeheader()
        w.writerows(replay_rows)

    # 3. Load reused DART-SIM C38 CCPs results (NO new DART inference)
    dart_csv = ARCHIVE_ROOT / "v2_1_dart_c20_c38" / "c38_ccps_dart.csv"
    dart_by_field: dict[str, dict[str, float]] = {}
    with dart_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            dart_by_field[r["field"]] = {
                "classic_hf15_clipped": float(r["classic_DART_hf15_clipped"]),
                "hifi_hf15_clipped": float(r["hifi_DART_hf15_clipped"]),
                "classic_hf15_signed": float(r["classic_DART_hf15_signed"]),
                "hifi_hf15_signed": float(r["hifi_DART_hf15_signed"]),
                "classic_hf22_clipped": float(r["classic_DART_hf22_clipped"]),
                "hifi_hf22_clipped": float(r["hifi_DART_hf22_clipped"]),
            }

    # Aggregate local 3-seed means (and no42 means) per field
    idx_seed = {(r["field"], r["source"], r["model"], int(r["seed"])): r for r in seed_rows}
    field_rows: list[dict[str, Any]] = []
    # Arrays shape (12,) for each (ref, src, model)
    mat: dict[tuple[str, str, str], np.ndarray] = {}
    mat_no42: dict[tuple[str, str, str], np.ndarray] = {}
    mat_hf22: dict[tuple[str, str, str], np.ndarray] = {}

    for ref in ["clipped", "signed"]:
        for src in ["classic", "hifi"]:
            for mod in ["Two", "Aniso", "DART"]:
                vals = []
                vals_no42 = []
                vals22 = []
                for fname in ccp_files:
                    if mod == "DART":
                        vals.append(dart_by_field[fname][f"{src}_hf15_{ref}"])
                        if ref == "clipped":
                            vals22.append(dart_by_field[fname][f"{src}_hf22_clipped"])
                    else:
                        s_all = [float(idx_seed[(fname, src, mod, s)][f"hf15_{ref}"]) for s in (42, 123, 2026)]
                        s_no42 = [float(idx_seed[(fname, src, mod, s)][f"hf15_{ref}"]) for s in (123, 2026)]
                        s22 = [float(idx_seed[(fname, src, mod, s)][f"hf22_{ref}"]) for s in (42, 123, 2026)]
                        vals.append(float(np.mean(s_all)))
                        vals_no42.append(float(np.mean(s_no42)))
                        vals22.append(float(np.mean(s22)))
                mat[(ref, src, mod)] = np.asarray(vals, dtype=np.float64)
                if mod != "DART":
                    mat_no42[(ref, src, mod)] = np.asarray(vals_no42, dtype=np.float64)
                if vals22:
                    mat_hf22[(ref, src, mod)] = np.asarray(vals22, dtype=np.float64)

    for i, fname in enumerate(ccp_files):
        fr: dict[str, Any] = {"field": fname}
        for ref in ["clipped", "signed"]:
            for src in ["classic", "hifi"]:
                for mod in ["Two", "Aniso", "DART"]:
                    fr[f"{src}_{mod}_hf15_{ref}"] = round(float(mat[(ref, src, mod)][i]), 6)
            fr[f"aniso_minus_two_classic_{ref}"] = round(
                float(mat[(ref, "classic", "Aniso")][i] - mat[(ref, "classic", "Two")][i]), 6
            )
            fr[f"aniso_minus_two_hifi_{ref}"] = round(
                float(mat[(ref, "hifi", "Aniso")][i] - mat[(ref, "hifi", "Two")][i]), 6
            )
            fr[f"I_aniso_two_{ref}"] = round(
                float(
                    (mat[(ref, "hifi", "Aniso")][i] - mat[(ref, "hifi", "Two")][i])
                    - (mat[(ref, "classic", "Aniso")][i] - mat[(ref, "classic", "Two")][i])
                ),
                6,
            )
        field_rows.append(fr)

    with (OUT_DIR / "fields.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(field_rows[0].keys()))
        w.writeheader()
        w.writerows(field_rows)

    # 4. Complete 13-item independent statistics for BOTH clipped & signed references
    def ref_stats_block(ref: str, use_no42: bool = False) -> dict[str, Any]:
        src_mat = mat_no42 if use_no42 else mat
        models_here = ["Two", "Aniso"] if use_no42 else ["Two", "Aniso", "DART"]
        means = {
            src: {m: float(src_mat[(ref, src, m)].mean()) for m in models_here}
            for src in ["classic", "hifi"]
        }
        gains = {m: stats_1d(src_mat[(ref, "hifi", m)] - src_mat[(ref, "classic", m)]) for m in models_here}

        pairs_to_test = [("Aniso", "Two")] if use_no42 else [("Aniso", "Two"), ("DART", "Two"), ("DART", "Aniso")]
        contrasts = {}
        for a, b_m in pairs_to_test:
            gc = src_mat[(ref, "classic", a)] - src_mat[(ref, "classic", b_m)]
            gh = src_mat[(ref, "hifi", a)] - src_mat[(ref, "hifi", b_m)]
            inter = gh - gc
            contrasts[f"{a}_minus_{b_m}"] = {
                "G_classic": stats_1d(gc),
                "G_hifi": stats_1d(gh),
                "I_hifi_minus_classic": stats_1d(inter),
                "pos_to_neg": int(np.sum((gc > 0.0) & (gh < 0.0))),
                "neg_to_pos": int(np.sum((gc < 0.0) & (gh > 0.0))),
            }
        return {"hf15_means": means, "hifi_minus_classic_gain": gains, "pairwise_contrasts": contrasts}

    # Check per-field ranking changes between clipped and signed references
    ref_rank_changes = {}
    for src in ["classic", "hifi"]:
        changed_3m = 0
        changed_local = 0
        for i in range(12):
            ord_c = sorted(["Two", "Aniso", "DART"], key=lambda m: mat[("clipped", src, m)][i], reverse=True)
            ord_s = sorted(["Two", "Aniso", "DART"], key=lambda m: mat[("signed", src, m)][i], reverse=True)
            if ord_c != ord_s:
                changed_3m += 1
            if (mat[("clipped", src, "Aniso")][i] > mat[("clipped", src, "Two")][i]) != (
                mat[("signed", src, "Aniso")][i] > mat[("signed", src, "Two")][i]
            ):
                changed_local += 1
        ref_rank_changes[src] = {
            "three_model_order_changed_fields": changed_3m,
            "aniso_vs_two_sign_changed_fields": changed_local,
        }

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "executed_forward_passes_now": executed_now,
        "total_model_field_rows": len(seed_rows),
        "dart_hf22_signed_status": "UNAVAILABLE (not stored in v2_1_dart_c20_c38 archive; no new DART inference run)",
        "replay_vs_historical_clipped": {
            "alert_threshold": ALERT_THRESH_HF,
            "hf15_max_abs_diff": float(np.max(abs_d15)),
            "hf15_mean_abs_diff": float(np.mean(abs_d15)),
            "hf15_median_abs_diff": float(np.median(abs_d15)),
            "hf15_alerts": alerts_15,
            "hf22_max_abs_diff": float(np.max(abs_d22)),
            "hf22_mean_abs_diff": float(np.mean(abs_d22)),
            "hf22_median_abs_diff": float(np.median(abs_d22)),
            "hf22_alerts": alerts_22,
        },
        "hf15_clipped_all_seeds": ref_stats_block("clipped", use_no42=False),
        "hf15_signed_all_seeds": ref_stats_block("signed", use_no42=False),
        "hf15_clipped_no_s42_local": ref_stats_block("clipped", use_no42=True),
        "hf15_signed_no_s42_local": ref_stats_block("signed", use_no42=True),
        "hf22_means": {
            ref: {
                src: {
                    m: float(mat_hf22[(ref, src, m)].mean())
                    for m in (["Two", "Aniso", "DART"] if ref == "clipped" else ["Two", "Aniso"])
                }
                for src in ["classic", "hifi"]
            }
            for ref in ["clipped", "signed"]
        },
        "clipped_vs_signed_per_field_rank_changes": ref_rank_changes,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Manifest of all outputs in c38_dual/
    manifest = {
        p.name: sha256_file(p)
        for p in sorted(OUT_DIR.glob("*"))
        if p.is_file() and p.name != "manifest.json"
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "elapsed_sec": summary["elapsed_sec"],
                "replay_vs_hist": summary["replay_vs_historical_clipped"],
                "clipped_means": summary["hf15_clipped_all_seeds"]["hf15_means"],
                "signed_means": summary["hf15_signed_all_seeds"]["hf15_means"],
                "clipped_aniso_two": summary["hf15_clipped_all_seeds"]["pairwise_contrasts"]["Aniso_minus_Two"],
                "signed_aniso_two": summary["hf15_signed_all_seeds"]["pairwise_contrasts"]["Aniso_minus_Two"],
                "signed_dart_two": summary["hf15_signed_all_seeds"]["pairwise_contrasts"]["DART_minus_Two"],
                "signed_dart_aniso": summary["hf15_signed_all_seeds"]["pairwise_contrasts"]["DART_minus_Aniso"],
                "rank_changes_between_refs": ref_rank_changes,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
