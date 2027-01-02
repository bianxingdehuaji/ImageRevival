"""v2.1 Frozen DART-SIM shared-carrier verification on C41, C20 (44 MT), and C38 (12 CCPs).

Zero training, zero database writes, zero edits to historical archives or `report/`.
Uses frozen local weights (`MTs-hsnr.pth`, `CCPs-hsnr.pth`) via `Task5/dart_adapter.py`,
reusing exact frozen shared carrier vectors (`classic`, `triad`, `hifi`) from
`c46_49_pilot/real/` (C20) and `r221_used_evidence/v1/directions.json` (C38 CCPs).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "Task4" / "PI_sLSSIM"))
sys.path.insert(0, str(PROJECT_ROOT / "Task5"))

import dart_adapter as dart
from Task4.PI_sLSSIM import run_c32_suite as c
from Task4.PI_sLSSIM.eval_c34_biotisr import cosine
from Task4.PI_sLSSIM.review_c34_frozen import corr, spectrum

ARCHIVE_ROOT = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records"
OUT_DIR = ARCHIVE_ROOT / "v2_1_dart_c20_c38"
EXPECTED_SIM_DB_SHA256 = "1bbb6b3ec37c3f701e999a10ea173f4f9ad045344a004695585a268200203643"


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


def build_triad_for_known_k(raw: np.ndarray, known_k: np.ndarray | None, otf0: np.ndarray) -> list[Any]:
    x_eq = c._gentle_equalize_minmax(raw).reshape(3, 3, 502, 502)
    dc = x_eq.mean(1)
    ac = (x_eq * np.exp(-2j * np.pi * np.arange(3) / 3)[None, :, None, None]).mean(1) * 2
    return c.estimate_triad_carriers_2d(dc, ac, otf0, known_carriers_cyc_hr=known_k)


def eval_pred_dual_ref(pred: np.ndarray, gt_clipped: np.ndarray, gt_signed: np.ndarray) -> dict[str, float]:
    sp_p = spectrum(pred)
    sp_c = spectrum(gt_clipped)
    sp_s = spectrum(gt_signed)
    return {
        "pearson_clipped": float(corr(pred, gt_clipped)),
        "hf15_clipped": float(cosine(sp_p[0], sp_c[0])),
        "hf22_clipped": float(cosine(sp_p[1], sp_c[1])),
        "pearson_signed": float(corr(pred, gt_signed)),
        "hf15_signed": float(cosine(sp_p[0], sp_s[0])),
        "hf22_signed": float(cosine(sp_p[1], sp_s[1])),
    }


def norm_dart_input(raw: np.ndarray) -> np.ndarray:
    x = raw.astype(np.float32)
    return (x - x.min()) / np.ptp(x)


def main() -> None:
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA GPU required"
    assert sha256_file(PROJECT_ROOT / "db" / "sim_experiments.db") == EXPECTED_SIM_DB_SHA256

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    otf0 = c.build_circular_otf(1004, 1004, cutoff_ratio=0.21).astype(float)

    # Load frozen DART-SIM MTs model
    mt_model, mt_ckpt = dart.load_dart("MTs")
    mt_sha = sha256_file(mt_ckpt)

    # ------------------------------------------------------------------
    # Step 1: C41 Sign & Phase-Chirality Control on Cell_015 (3 forwards)
    # ------------------------------------------------------------------
    c20_dir = PROJECT_ROOT / "datasets" / "Task4" / "external_biotisr"
    c41_field = "Microtubules_Cell_015_level_02.tif"
    c41_rec = load_json(ARCHIVE_ROOT / "c46_49_pilot" / "real" / f"{c41_field}.json")
    raw_15 = tifffile.imread(c20_dir / "raw" / c41_field)
    gt_15_s = tifffile.imread(c20_dir / "gt" / c41_field).astype(np.float64)
    gt_15_c = c.norm_gt_01(gt_15_s)

    raw_15_rev = raw_15.reshape(3, 3, 502, 502)[:, [0, 2, 1], :, :].reshape(9, 502, 502)
    k_hifi_15 = np.asarray(c41_rec["k"]["hifi"], dtype=np.float64)

    c41_results: dict[str, Any] = {}
    for cond_name, r_in, k_in in [
        ("original", raw_15, k_hifi_15),
        ("reverse", raw_15_rev, k_hifi_15),
        ("compensate", raw_15_rev, -k_hifi_15),
    ]:
        triad = build_triad_for_known_k(r_in, k_in, otf0)
        pred = dart.infer(mt_model, norm_dart_input(r_in), triad)
        c41_results[cond_name] = eval_pred_dual_ref(pred, gt_15_c, gt_15_s)

    c41_orig_minus_rev = c41_results["original"]["hf15_clipped"] - c41_results["reverse"]["hf15_clipped"]
    c41_orig_minus_comp = c41_results["original"]["hf15_clipped"] - c41_results["compensate"]["hf15_clipped"]
    print(
        f"[Step 1 C41] orig={c41_results['original']['hf15_clipped']:.6f}, "
        f"rev={c41_results['reverse']['hf15_clipped']:.6f}, "
        f"comp={c41_results['compensate']['hf15_clipped']:.6f}, "
        f"orig-rev={c41_orig_minus_rev:+.6f}, orig-comp={c41_orig_minus_comp:+.6f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Step 2: C20 Formal 44 Fields x 3 Shared Sources (132 forwards)
    # ------------------------------------------------------------------
    directions = load_json(ARCHIVE_ROOT / "r221_used_evidence" / "v1" / "directions.json")
    ccp_key = next(k for k in directions if "ccp" in k.lower())
    ref_angles = []
    for d in range(3):
        vals = []
        for rec in directions[ccp_key].values():
            axes = rec if isinstance(rec, list) else rec["axes"]
            ky, kx = axes[d]["hifi"]
            vals.append(math.degrees(math.atan2(ky, kx)) % 180.0)
        ref_angles.append(float(np.median(vals)))

    c20_json_paths = [
        p
        for p in sorted((ARCHIVE_ROOT / "c46_49_pilot" / "real").glob("Microtubules_Cell_*.tif.json"))
        if load_json(p).get("split") == "C20"
    ]
    assert len(c20_json_paths) == 44

    sources = ["classic", "triad", "hifi"]
    local_models = ["Two", "MW_no_hf", "Aniso", "Full_MW"]
    all_models = ["DART_SIM"] + local_models

    # Shape: (44, 3, 5) for clipped HF15, plus (44, 3) for DART signed HF15
    hf15_5m = np.zeros((44, 3, 5), dtype=np.float64)
    dart_hf15_signed = np.zeros((44, 3), dtype=np.float64)
    dart_hf22_clipped = np.zeros((44, 3), dtype=np.float64)
    locked_mask = np.zeros(44, dtype=bool)
    c20_csv_rows: list[dict[str, Any]] = []

    for idx, jpath in enumerate(c20_json_paths):
        rec = load_json(jpath)
        fname = rec["file"]
        raw = tifffile.imread(c20_dir / "raw" / fname)
        gt_s = tifffile.imread(c20_dir / "gt" / fname).astype(np.float64)
        gt_c = c.norm_gt_01(gt_s)
        x_in = norm_dart_input(raw)

        bad_axes = 0
        for d in range(3):
            ky, kx = rec["k"]["hifi"][d]
            ang = math.degrees(math.atan2(ky, kx)) % 180.0
            diff = abs(ang - ref_angles[d]) % 180.0
            if min(diff, 180.0 - diff) > 5.0:
                bad_axes += 1
        locked_mask[idx] = bad_axes == 0

        row: dict[str, Any] = {"field": fname, "hifi_locked_60deg": int(bad_axes == 0)}
        for s_idx, src in enumerate(sources):
            k_arr = np.asarray(rec["k"][src], dtype=np.float64)
            triad = build_triad_for_known_k(raw, k_arr, otf0)
            pred = dart.infer(mt_model, x_in, triad)
            ev = eval_pred_dual_ref(pred, gt_c, gt_s)
            hf15_5m[idx, s_idx, 0] = ev["hf15_clipped"]
            dart_hf15_signed[idx, s_idx] = ev["hf15_signed"]
            dart_hf22_clipped[idx, s_idx] = ev["hf22_clipped"]
            row[f"{src}_DART_hf15"] = round(ev["hf15_clipped"], 6)
            row[f"{src}_DART_hf15_signed"] = round(ev["hf15_signed"], 6)
            row[f"{src}_DART_hf22"] = round(ev["hf22_clipped"], 6)

            for m_off, mod in enumerate(local_models, start=1):
                m15 = float(np.mean([p[0] for p in rec["scores"][src][mod]]))
                hf15_5m[idx, s_idx, m_off] = m15
                row[f"{src}_{mod}_hf15"] = round(m15, 6)

        c20_csv_rows.append(row)
        if (idx + 1) % 11 == 0:
            print(f"[Step 2 C20] {idx + 1}/44 fields done ({time.time() - t0:.1f}s)", flush=True)

    # Summarize 5-model x 3-source matrix + interactions + LOO regret
    def summarize_c20(mask: np.ndarray) -> dict[str, Any]:
        sub = hf15_5m[mask]
        means = {
            src: {all_models[m]: float(sub[:, s_idx, m].mean()) for m in range(5)}
            for s_idx, src in enumerate(sources)
        }
        rankings = {
            src: sorted(all_models, key=lambda m: means[src][m], reverse=True) for src in sources
        }
        dart_vs = {}
        for rival in ["Two", "Aniso", "MW_no_hf", "Full_MW"]:
            r_idx = all_models.index(rival)
            g_c = sub[:, 0, 0] - sub[:, 0, r_idx]
            g_t = sub[:, 1, 0] - sub[:, 1, r_idx]
            g_h = sub[:, 2, 0] - sub[:, 2, r_idx]
            i_ch = g_h - g_c
            i_th = g_h - g_t
            dart_vs[f"DART_minus_{rival}"] = {
                "G_classic": float(g_c.mean()),
                "G_triad": float(g_t.mean()),
                "G_hifi": float(g_h.mean()),
                "I_hifi_minus_classic": {
                    "mean": float(i_ch.mean()),
                    "ci95": bootstrap_ci(i_ch),
                    "sign": exact_sign_p(i_ch),
                    "pos_to_neg": int(np.sum((g_c > 0.0) & (g_h < 0.0))),
                    "neg_to_pos": int(np.sum((g_c < 0.0) & (g_h > 0.0))),
                },
                "I_hifi_minus_triad": {
                    "mean": float(i_th.mean()),
                    "ci95": bootstrap_ci(i_th),
                    "sign": exact_sign_p(i_th),
                    "pos_to_neg": int(np.sum((g_t > 0.0) & (g_h < 0.0))),
                    "neg_to_pos": int(np.sum((g_t < 0.0) & (g_h > 0.0))),
                },
            }

        # LOO cross-validated deployment regret across all 5 models
        n_sub = sub.shape[0]
        regret = {}
        for s_sel_idx, s_sel in enumerate(sources):
            for s_dep_idx, s_dep in enumerate(sources):
                if s_sel_idx == s_dep_idx:
                    continue
                loo_reg = np.zeros(n_sub, dtype=np.float64)
                for i in range(n_sub):
                    tm = np.ones(n_sub, dtype=bool)
                    tm[i] = False
                    w_sel = int(np.argmax(sub[tm, s_sel_idx, :].mean(axis=0)))
                    w_dep = int(np.argmax(sub[tm, s_dep_idx, :].mean(axis=0)))
                    loo_reg[i] = sub[i, s_dep_idx, w_sel] - sub[i, s_dep_idx, w_dep]
                regret[f"select_{s_sel}__deploy_{s_dep}"] = {
                    "selected_on_full": rankings[s_sel][0],
                    "optimal_on_deploy": rankings[s_dep][0],
                    "loo_regret_hf15": float(loo_reg.mean()),
                    "loo_regret_ci95": bootstrap_ci(loo_reg) if np.any(loo_reg != 0) else [0.0, 0.0],
                    "suboptimal_fields": int(np.sum(loo_reg < 0.0)),
                }
        return {
            "n_fields": int(mask.sum()),
            "hf15_means": means,
            "ranking_order": rankings,
            "dart_signed_hf15_means": {
                src: float(dart_hf15_signed[mask, s_idx].mean()) for s_idx, src in enumerate(sources)
            },
            "dart_clipped_hf22_means": {
                src: float(dart_hf22_clipped[mask, s_idx].mean()) for s_idx, src in enumerate(sources)
            },
            "dart_vs_local_models": dart_vs,
            "p1d_5model_loo_regret": regret,
        }

    # ------------------------------------------------------------------
    # Step 3: C38 CCPs 12 Fields x 3 Shared Sources (36 forwards)
    # ------------------------------------------------------------------
    del mt_model
    torch.cuda.empty_cache()
    ccp_model, ccp_ckpt = dart.load_dart("CCPs")
    ccp_sha = sha256_file(ccp_ckpt)

    c38_dir = PROJECT_ROOT / "datasets" / "Task4" / "external_c38"
    ccp_files = sorted(directions[ccp_key].keys())
    assert len(ccp_files) == 12
    c38_rows: list[dict[str, Any]] = []
    ccp_hf15_c = np.zeros((12, 3), dtype=np.float64)
    ccp_hf15_s = np.zeros((12, 3), dtype=np.float64)

    for idx, fname in enumerate(ccp_files):
        raw = tifffile.imread(c38_dir / "raw" / fname)
        gt_s = tifffile.imread(c38_dir / "gt" / fname).astype(np.float64)
        gt_c = c.norm_gt_01(gt_s)
        x_in = norm_dart_input(raw)

        rec = directions[ccp_key][fname]
        axes = rec if isinstance(rec, list) else rec["axes"]
        k_classic = np.asarray([ax["classic"] for ax in axes], dtype=np.float64)
        k_hifi = np.asarray([ax["hifi"] for ax in axes], dtype=np.float64)

        row_c38: dict[str, Any] = {"field": fname}
        for s_idx, (src, k_arg) in enumerate([("classic", k_classic), ("triad", None), ("hifi", k_hifi)]):
            triad = build_triad_for_known_k(raw, k_arg, otf0)
            pred = dart.infer(ccp_model, x_in, triad)
            ev = eval_pred_dual_ref(pred, gt_c, gt_s)
            ccp_hf15_c[idx, s_idx] = ev["hf15_clipped"]
            ccp_hf15_s[idx, s_idx] = ev["hf15_signed"]
            row_c38[f"{src}_DART_hf15_clipped"] = round(ev["hf15_clipped"], 6)
            row_c38[f"{src}_DART_hf15_signed"] = round(ev["hf15_signed"], 6)
            row_c38[f"{src}_DART_hf22_clipped"] = round(ev["hf22_clipped"], 6)
        c38_rows.append(row_c38)

    c38_summary = {
        "n_fields": 12,
        "weights": ccp_ckpt.name,
        "weights_sha256": ccp_sha,
        "hf15_clipped_means": {src: float(ccp_hf15_c[:, i].mean()) for i, src in enumerate(sources)},
        "hf15_signed_means": {src: float(ccp_hf15_s[:, i].mean()) for i, src in enumerate(sources)},
        "hifi_minus_classic_clipped": {
            "mean": float((ccp_hf15_c[:, 2] - ccp_hf15_c[:, 0]).mean()),
            "ci95": bootstrap_ci(ccp_hf15_c[:, 2] - ccp_hf15_c[:, 0]),
            "sign": exact_sign_p(ccp_hf15_c[:, 2] - ccp_hf15_c[:, 0]),
        },
        "hifi_minus_classic_signed": {
            "mean": float((ccp_hf15_s[:, 2] - ccp_hf15_s[:, 0]).mean()),
            "ci95": bootstrap_ci(ccp_hf15_s[:, 2] - ccp_hf15_s[:, 0]),
            "sign": exact_sign_p(ccp_hf15_s[:, 2] - ccp_hf15_s[:, 0]),
        },
    }

    all_mask = np.ones(44, dtype=bool)
    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "gpu": torch.cuda.get_device_name(0),
        "db_sha256_verified": EXPECTED_SIM_DB_SHA256,
        "dart_weights": {
            "MTs": {"file": mt_ckpt.name, "sha256": mt_sha},
            "CCPs": {"file": ccp_ckpt.name, "sha256": ccp_sha},
        },
        "step1_c41_sign_chirality_control": {
            "field": c41_field,
            "conditions": c41_results,
            "orig_minus_reverse_hf15": c41_orig_minus_rev,
            "orig_minus_compensate_hf15": c41_orig_minus_comp,
            "chirality_passed": bool(c41_orig_minus_rev > 0.01 and abs(c41_orig_minus_comp) < 0.01),
        },
        "step2_c20_5model_3source": {
            "all_44": summarize_c20(all_mask),
            "locked_17": summarize_c20(locked_mask),
            "misfired_27": summarize_c20(~locked_mask),
        },
        "step3_c38_ccps_12": c38_summary,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (OUT_DIR / "c20_5model_3source.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(c20_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(c20_csv_rows)
    with (OUT_DIR / "c38_ccps_dart.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(c38_rows[0].keys()))
        w.writeheader()
        w.writerows(c38_rows)

    all44 = summary["step2_c20_5model_3source"]["all_44"]
    lock17 = summary["step2_c20_5model_3source"]["locked_17"]
    index_md = f"""# v2.1 Frozen DART-SIM Shared-Carrier Verification (`v2_1_dart_c20_c38`)

- **Script**: `Task5/eval_dart_c20_c38.py`
- **GPU**: `{summary['gpu']}` | **Elapsed**: `{summary['elapsed_sec']} s` | **Zero training / Zero DB writes**
- **Weights**: `MTs-hsnr.pth` (`{mt_sha[:16]}`), `CCPs-hsnr.pth` (`{ccp_sha[:16]}`)

## Key Results

1. **Step 1 — C41 Sign & Phase-Chirality Control (`Microtubules_Cell_015_level_02.tif`)**:
   - `Original`: `{c41_results['original']['hf15_clipped']:.6f}`
   - `Reverse`: `{c41_results['reverse']['hf15_clipped']:.6f}` (`Original - Reverse = {c41_orig_minus_rev:+.6f}`)
   - `Compensate (-k)`: `{c41_results['compensate']['hf15_clipped']:.6f}` (`Original - Compensate = {c41_orig_minus_comp:+.6f}`)
2. **Step 2 — C20 5-Model × 3-Source Matrix (`N = 44`, `HF15` Clipped)**:
   - `Classic` ranking: `{all44['ranking_order']['classic']}` (`DART_SIM = {all44['hf15_means']['classic']['DART_SIM']:.5f}`)
   - `Triad` ranking: `{all44['ranking_order']['triad']}` (`DART_SIM = {all44['hf15_means']['triad']['DART_SIM']:.5f}`)
   - `HiFi-derived` ranking: `{all44['ranking_order']['hifi']}` (`DART_SIM = {all44['hf15_means']['hifi']['DART_SIM']:.5f}`)
   - `Locked 17/44` (`60°` triad): `DART_SIM` `Classic={lock17['hf15_means']['classic']['DART_SIM']:.5f}`, `Triad={lock17['hf15_means']['triad']['DART_SIM']:.5f}`, `HiFi={lock17['hf15_means']['hifi']['DART_SIM']:.5f}`
3. **Step 3 — C38 CCPs (`N = 12`, `CCPs-hsnr.pth`)**:
   - `HF15 Clipped`: `Classic={c38_summary['hf15_clipped_means']['classic']:.5f}`, `Triad={c38_summary['hf15_clipped_means']['triad']:.5f}`, `HiFi={c38_summary['hf15_clipped_means']['hifi']:.5f}`
   - `HF15 Signed`: `Classic={c38_summary['hf15_signed_means']['classic']:.5f}`, `Triad={c38_summary['hf15_signed_means']['triad']:.5f}`, `HiFi={c38_summary['hf15_signed_means']['hifi']:.5f}`
"""
    (OUT_DIR / "INDEX.md").write_text(index_md, encoding="utf-8")

    print(
        json.dumps(
            {
                "elapsed_sec": summary["elapsed_sec"],
                "c41_chirality_passed": summary["step1_c41_sign_chirality_control"]["chirality_passed"],
                "c20_all44_means": all44["hf15_means"],
                "c20_all44_rankings": all44["ranking_order"],
                "c20_locked17_means": lock17["hf15_means"],
                "c20_dart_vs_two": all44["dart_vs_local_models"]["DART_minus_Two"],
                "c20_dart_vs_aniso": all44["dart_vs_local_models"]["DART_minus_Aniso"],
                "c38_ccps": c38_summary,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
