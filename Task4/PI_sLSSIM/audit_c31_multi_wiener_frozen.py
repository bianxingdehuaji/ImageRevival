"""
C31 `c31_multi_wiener` independent cross-examination: frozen-weight replay +
zero-training channel ablation probes.

Read-only w.r.t. Builder artifacts (no training, no checkpoint/DB/JSON rewrite).
Examiner outputs go to `output/Task4/PI_sLSSIM/audit_c31_multi_wiener/`.

Frozen replay (BioSR-4 34, C24-4, val_stress 4 x 16, BioTISR 54 -> 44 holdout /
10 dev) for c31_multi_wiener s42 (Run 162), s2026 (Run 164) and the
dc_anchor control s42 (Run 165).

Ablation probe (c31_multi_wiener s42, zero re-training): DC 0..2, Multi-Wiener
3..5, single-w leaves w=0.05/0.18/0.50, Shifted HF 6..8, plus two extra
diagnostic conditions (`only_dc`: 3..8 zero; `only_mw`: DC+HF zero).

Usage:
    .venv\\Scripts\\python.exe Task4/PI_sLSSIM/audit_c31_multi_wiener_frozen.py --mode replay
    .venv\\Scripts\\python.exe Task4/PI_sLSSIM/audit_c31_multi_wiener_frozen.py --mode ablation
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import tifffile
import torch
from skimage.metrics import structural_similarity as ssim_fn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "Task4" / "PI_sLSSIM") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "Task4" / "PI_sLSSIM"))

from Task4.PI_sLSSIM.audit_c24_4_causal_pairs import (
    CARRIERS_CYC_PER_HR,
    HR_SIZE,
    build_sim_otf,
    cross_pair_score,
    forward_sim_stack,
    make_family_a_oob_pair,
)
from Task4.PI_sLSSIM.pi_slssim_model import PIDLsLSSIM_RCAN
from Task4.PI_sLSSIM.run_c27_biosr4 import (
    make_psf_channel,
    norm_gt_01,
)
from Task4.PI_sLSSIM.run_c31_broadnet import (
    BIOSR4_ROOT,
    BIOTISR_ROOT,
    STRESS_ROOT,
    compute_arm_feature,
)

OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "audit_c31_multi_wiener"
FEAT_DIR = OUT_DIR / "_feature_cache"
CKPT_DIR = PROJECT_ROOT / "model" / "Task4" / "PI_sLSSIM"
SEEDS = (42, 123, 2026)
STRESS_SPLITS = ("snr_low", "snr_very_low", "mie_scattering", "zernike_aberration")

CKPT = {
    "c31_s42": "c31_multi_wiener_s42_20261225_181214.pth",
    "c31_s2026": "c31_multi_wiener_s2026_20261225_201356.pth",
    "c31_dc_anchor_s42": "c31_multi_wiener_dc_anchor_s42_20261225_210826.pth",
}


# ---------------------------------------------------------------------------
# Feature cache helpers (parallel CPU preprocessing, identical to Builder)
# ---------------------------------------------------------------------------
def _feat_worker(task):
    arm, raw_path, out_path, known = task
    raw = tifffile.imread(raw_path)
    feat = compute_arm_feature(
        arm, raw, known_k=CARRIERS_CYC_PER_HR if known else None
    )
    np.save(out_path, np.asarray(feat, dtype=np.float32))
    return out_path


def _safe(s: str) -> str:
    return s.replace("/", "__").replace("\\", "__").replace(":", "_")


def feature_path(arm: str, group: str, key: str) -> Path:
    return FEAT_DIR / arm / group / (_safe(key) + ".npy")


def build_features(arm: str, group: str, items: list[dict], n_workers: int | None = None) -> None:
    """items: list of dicts with `key` and `raw` (Path)."""
    if n_workers is None:
        n_workers = int(globals().get("_DEFAULT_WORKERS", 6))
    out_dir = FEAT_DIR / arm / group
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for it in items:
        op = feature_path(arm, group, it["key"])
        if not op.exists():
            todo.append((arm, str(it["raw"]), str(op), False))
    if not todo:
        return
    t0 = time.time()
    print(f"  [features:{arm}/{group}] building {len(todo)} ...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_feat_worker, t) for t in todo]
        done = 0
        for f in as_completed(futs):
            f.result()
            done += 1
            if done % 16 == 0 or done == len(todo):
                print(f"    {done}/{len(todo)} ({time.time() - t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Data item lists
# ---------------------------------------------------------------------------
def val_items() -> list[dict]:
    out = []
    for p in sorted((BIOSR4_ROOT / "val" / "raw").glob("*.tif")):
        out.append(
            {
                "key": p.name,
                "raw": p,
                "gt": BIOSR4_ROOT / "val" / "gt" / p.name,
                "struct": p.name.split("_")[0],
            }
        )
    return out


def stress_items() -> list[dict]:
    out = []
    for sp in STRESS_SPLITS:
        for p in sorted((STRESS_ROOT / sp / "raw").glob("*.tif")):
            out.append(
                {
                    "key": f"{sp}__{p.name}",
                    "raw": p,
                    "gt": STRESS_ROOT / sp / "gt" / p.name,
                    "split": sp,
                    "file": p.name,
                }
            )
    return out


def biotisr_items() -> list[dict]:
    names = sorted(
        p.name for p in (BIOTISR_ROOT / "raw").glob("*.tif") if "Cell_054" not in p.name
    )
    out = []
    for i, n in enumerate(names):
        out.append(
            {
                "key": n,
                "raw": BIOTISR_ROOT / "raw" / n,
                "gt": BIOTISR_ROOT / "gt" / n,
                "dev": i < 10,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Metrics / inference (independent loop; protocol identical to Builder)
# ---------------------------------------------------------------------------
def psnr_ssim(pred: np.ndarray, gt: np.ndarray):
    p = np.clip(pred.astype(np.float64), 0.0, 1.0)
    g = np.clip(gt.astype(np.float64), 0.0, 1.0)
    mse = float(np.mean((p - g) ** 2))
    psnr = 10.0 * np.log10(1.0 / max(mse, 1e-12))
    s = float(ssim_fn(g, p, data_range=1.0))
    nrmse = float(np.sqrt(mse) / max(float(g.max() - g.min()), 1e-8))
    return psnr, s, nrmse


@torch.no_grad()
def tiled_infer_audit(model, feat_9ch: np.ndarray, device, tile: int = 256, overlap: int = 32):
    _, h, w = feat_9ch.shape
    out = np.zeros((h, w), dtype=np.float32)
    weight = np.zeros((h, w), dtype=np.float32)
    step = tile - overlap
    psf_tile = make_psf_channel(tile, tile)
    ys = list(range(0, max(1, h - tile + 1), step))
    if ys[-1] + tile < h:
        ys.append(h - tile)
    xs = list(range(0, max(1, w - tile + 1), step))
    if xs[-1] + tile < w:
        xs.append(w - tile)
    for y in ys:
        for x in xs:
            inp = np.concatenate([feat_9ch[:, y : y + tile, x : x + tile], psf_tile], axis=0)[None]
            t_in = torch.from_numpy(inp).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(t_in)
            out[y : y + tile, x : x + tile] += pred[0, 0].float().cpu().numpy()
            weight[y : y + tile, x : x + tile] += 1.0
    return np.clip(out / np.maximum(weight, 1e-8), 0.0, 1.0)


@torch.no_grad()
def infer_full(model, feat_9ch: np.ndarray, device):
    psf = make_psf_channel(HR_SIZE, HR_SIZE)
    inp = np.concatenate([feat_9ch, psf], axis=0)[None]
    t_in = torch.from_numpy(inp).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        pred = model(t_in)
    return np.clip(pred[0, 0].float().cpu().numpy(), 0.0, 1.0)


def load_model(ckpt_name: str, device):
    m = PIDLsLSSIM_RCAN(
        in_channels=10, out_channels=1, features=64, num_groups=5, num_rcab=6, proximal_steps=0
    )
    ck = torch.load(str(CKPT_DIR / ckpt_name), map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model_state_dict"], strict=True)
    m = m.to(device).eval()
    return m


# ---------------------------------------------------------------------------
# C24-4 raw pairs (exact Builder construction) + features
# ---------------------------------------------------------------------------
def make_c24_pairs():
    otf = build_sim_otf(HR_SIZE)
    pairs = []
    for idx_p in range(24):
        sd_crc = zlib.crc32(f"famA_{idx_p}_900.0".encode("utf-8")) & 0xFFFFFFFF
        rg = np.random.default_rng(sd_crc)
        ph0 = rg.uniform(0.0, 2.0 * np.pi, size=3)
        o1, o2, mask, _ = make_family_a_oob_pair(idx_p)
        r1, _ = forward_sim_stack(o1, otf, ph0, photons=900.0, rng=rg)
        r2, _ = forward_sim_stack(o2, otf, ph0, photons=900.0, rng=rg)
        pairs.append((r1, r2, o1, o2, mask))
    return pairs


def c24_feature_cache(pairs, arm: str):
    """Return list [(fa1, fa2)] cached to disk (small 9x256x256 arrays)."""
    out = []
    cdir = FEAT_DIR / arm / "c24"
    cdir.mkdir(parents=True, exist_ok=True)
    for i, (r1, r2, *_rest) in enumerate(pairs):
        fs = []
        for tag, r in (("a", r1), ("b", r2)):
            p = cdir / f"p{i:02d}_{tag}.npy"
            if not p.exists():
                r9 = r.reshape(9, 128, 128).astype(np.float32)
                ft = compute_arm_feature(arm, r9, known_k=CARRIERS_CYC_PER_HR)
                np.save(p, np.asarray(ft, dtype=np.float32))
            fs.append(np.load(p))
        out.append(tuple(fs))
    return out


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------
def replay_one_model(name: str, ckpt_name: str, device,
                     val, val_f, stress, stress_f, bio, bio_f, c24_feats, c24_meta):
    t0 = time.time()
    model = load_model(ckpt_name, device)
    res = {
        "model": name,
        "ckpt": ckpt_name,
        "biosr4_val": {},
        "val_stress": {},
        "biotisr": {},
        "c24_4": {},
    }
    # --- BioSR-4 34 ---
    rows = []
    for i, it in enumerate(val):
        f = np.load(val_f[i])
        gt = norm_gt_01(tifffile.imread(str(it["gt"])))
        pred = tiled_infer_audit(model, f, device)
        p, s, n = psnr_ssim(pred, gt)
        rows.append({"file": it["key"], "struct": it["struct"],
                     "psnr": round(float(p), 5), "ssim": round(float(s), 5),
                     "nrmse": round(float(n), 5)})
    by = {}
    for st in ("CCPs", "ER", "Factin", "Microtubules"):
        rr = [r for r in rows if r["struct"] == st]
        by[st] = {"psnr": round(float(np.mean([r["psnr"] for r in rr])), 4),
                  "ssim": round(float(np.mean([r["ssim"] for r in rr])), 4)}
    res["biosr4_val"] = {
        "rows": rows,
        "all_34": {"psnr": round(float(np.mean([r["psnr"] for r in rows])), 4),
                   "ssim": round(float(np.mean([r["ssim"] for r in rows])), 4)},
        **by,
    }
    print(f"  [{name}] BioSR-4 ALL34={res['biosr4_val']['all_34']} ({time.time()-t0:.0f}s)", flush=True)

    # --- val_stress ---
    for sp in STRESS_SPLITS:
        ps, ss = [], []
        for i, it in enumerate(stress):
            if it["split"] != sp:
                continue
            f = np.load(stress_f[i])
            gt = norm_gt_01(tifffile.imread(str(it["gt"])))
            pred = tiled_infer_audit(model, f, device)
            p, s, _ = psnr_ssim(pred, gt)
            ps.append(p)
            ss.append(s)
        res["val_stress"][sp] = {
            "n": len(ps),
            "psnr": round(float(np.mean(ps)), 4),
            "ssim": round(float(np.mean(ss)), 4),
        }
    print(f"  [{name}] stress={ {k: v['psnr'] for k, v in res['val_stress'].items()} } ({time.time()-t0:.0f}s)", flush=True)

    # --- BioTISR 54 (44 holdout / 10 dev) ---
    all_p, all_s, hold_p, hold_s, dev_p = [], [], [], [], []
    for i, it in enumerate(bio):
        f = np.load(bio_f[i])
        gt = norm_gt_01(tifffile.imread(str(it["gt"])))
        pred = tiled_infer_audit(model, f, device)
        p, s, _ = psnr_ssim(pred, gt)
        all_p.append(p)
        all_s.append(s)
        if it["dev"]:
            dev_p.append(p)
        else:
            hold_p.append(p)
            hold_s.append(s)
    res["biotisr"] = {
        "n_all_54": len(all_p),
        "all_54_psnr": round(float(np.mean(all_p)), 4),
        "all_54_ssim": round(float(np.mean(all_s)), 4),
        "holdout_44_psnr": round(float(np.mean(hold_p)), 4),
        "holdout_44_ssim": round(float(np.mean(hold_s)), 4),
        "dev_10_psnr": round(float(np.mean(dev_p)), 4),
    }
    print(f"  [{name}] BioTISR={res['biotisr']} ({time.time()-t0:.0f}s)", flush=True)

    # --- C24-4 (Builder's 24 out-of-band causal grating pairs) ---
    hits = 0
    margins = []
    for i, (fa, fb) in enumerate(c24_feats):
        o1, o2, mask = c24_meta[i]
        p1 = infer_full(model, fa, device)
        p2 = infer_full(model, fb, device)
        sc = cross_pair_score(p1, p2, o1, o2, mask)
        mg = float(sc[1]) if isinstance(sc, (tuple, list)) else float(sc["margin"])
        margins.append(mg)
        if sc[0] > 0.5:
            hits += 1
    res["c24_4"] = {"hits": hits, "n": 24,
                    "mean_margin": round(float(np.mean(margins)), 5),
                    "margins": [round(float(x), 5) for x in margins]}
    print(f"  [{name}] C24-4={hits}/24 mean_margin={np.mean(margins):.4f} ({time.time()-t0:.0f}s)", flush=True)
    del model
    torch.cuda.empty_cache()
    gc.collect()
    return res


def compare_replay_to_json(replay: dict) -> dict:
    """Compare independent replay against Builder JSON values (rounded)."""
    out = {}
    for name, spec in replay.items():
        model_res = spec["res"]
        j = spec["json"]
        cmp = {}
        # biosr4 per-row
        jr = {r["file"]: r for r in j["biosr4_val_rows"]}
        dp = ds = dn = 0.0
        for r in model_res["biosr4_val"]["rows"]:
            q = jr[r["file"]]
            dp = max(dp, abs(r["psnr"] - q["psnr"]))
            ds = max(ds, abs(r["ssim"] - q["ssim"]))
            dn = max(dn, abs(r["nrmse"] - q["nrmse"]))
        cmp["biosr4_per_row_max_abs_diff"] = {
            "psnr": round(dp, 6), "ssim": round(ds, 6), "nrmse": round(dn, 6)
        }
        cmp["biosr4_summary"] = {}
        for k in ("all_34", "CCPs", "ER", "Factin", "Microtubules"):
            cmp["biosr4_summary"][k] = {
                "replay_psnr": model_res["biosr4_val"][k]["psnr"],
                "json_psnr": j["biosr4_val_summary"][k]["psnr"],
                "replay_ssim": model_res["biosr4_val"][k]["ssim"],
                "json_ssim": j["biosr4_val_summary"][k]["ssim"],
            }
        cmp["stress"] = {}
        for sp in STRESS_SPLITS:
            cmp["stress"][sp] = {
                "replay_psnr": model_res["val_stress"][sp]["psnr"],
                "json_psnr": j["val_stress_summary"][sp]["psnr"],
                "replay_ssim": model_res["val_stress"][sp]["ssim"],
                "json_ssim": j["val_stress_summary"][sp]["ssim"],
            }
        cmp["biotisr"] = {
            "replay": model_res["biotisr"],
            "json": j["biotisr_summary"],
        }
        cmp["c24_hits"] = {
            "replay": model_res["c24_4"]["hits"],
            "json": j["c24_4_fam_a_hits"],
        }
        out[name] = cmp
    return out


def mode_replay(device):
    val, stress, bio = val_items(), stress_items(), biotisr_items()
    print("Building feature caches (multi_wiener) ...", flush=True)
    build_features("multi_wiener", "biosr4_val", val)
    build_features("multi_wiener", "stress", stress)
    build_features("multi_wiener", "biotisr", bio)
    print("Building feature caches (multi_wiener_dc_anchor) ...", flush=True)
    build_features("multi_wiener_dc_anchor", "biosr4_val", val)
    build_features("multi_wiener_dc_anchor", "stress", stress)
    build_features("multi_wiener_dc_anchor", "biotisr", bio)

    print("Generating C24-4 pairs and features ...", flush=True)
    pairs = make_c24_pairs()
    meta = [(p[2], p[3], p[4]) for p in pairs]
    c24_mw = c24_feature_cache(pairs, "multi_wiener")
    c24_dc = c24_feature_cache(pairs, "multi_wiener_dc_anchor")
    del pairs
    gc.collect()

    specs = {
        "c31_multi_wiener_s42": {
            "ckpt": CKPT["c31_s42"],
            "arm_feat": "multi_wiener",
            "json": json.loads((PROJECT_ROOT / "output/Task4/PI_sLSSIM/c31_results/c31_multi_wiener_s42.json").read_text(encoding="utf-8")),
            "c24": c24_mw,
        },
        "c31_multi_wiener_s2026": {
            "ckpt": CKPT["c31_s2026"],
            "arm_feat": "multi_wiener",
            "json": json.loads((PROJECT_ROOT / "output/Task4/PI_sLSSIM/c31_results/c31_multi_wiener_s2026.json").read_text(encoding="utf-8")),
            "c24": c24_mw,
        },
        "c31_multi_wiener_dc_anchor_s42": {
            "ckpt": CKPT["c31_dc_anchor_s42"],
            "arm_feat": "multi_wiener_dc_anchor",
            "json": json.loads((PROJECT_ROOT / "output/Task4/PI_sLSSIM/c31_results/c31_multi_wiener_dc_anchor_s42.json").read_text(encoding="utf-8")),
            "c24": c24_dc,
        },
    }
    replay = {}
    for name, spec in specs.items():
        arm = spec["arm_feat"]
        vf = [feature_path(arm, "biosr4_val", it["key"]) for it in val]
        sf = [feature_path(arm, "stress", it["key"]) for it in stress]
        bf = [feature_path(arm, "biotisr", it["key"]) for it in bio]
        r = replay_one_model(name, spec["ckpt"], device, val, vf, stress, sf, bio, bf,
                             spec["c24"], meta)
        replay[name] = r

    cmp = compare_replay_to_json(
        {k: {"res": replay[k], "json": specs[k]["json"]} for k in specs}
    )
    payload = {
        "provenance": {
            "script": str(Path(__file__).relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "seeds": list(SEEDS),
            "note": "frozen-weight replay; no training; protocol matches Builder run_c31_broadnet.full_eval_suite",
        },
        "replay": replay,
        "comparison_to_builder_json": cmp,
    }
    (OUT_DIR / "frozen_replay.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("WROTE", OUT_DIR / "frozen_replay.json")
    return payload


# ---------------------------------------------------------------------------
# Channel ablation probe
# ---------------------------------------------------------------------------
ABLATIONS = {
    "full": [],
    "zero_dc": [0, 1, 2],
    "zero_mw": [3, 4, 5],
    "zero_hf": [6, 7, 8],
    "zero_dc_plus_hf": [0, 1, 2, 6, 7, 8],
    "only_w005": [4, 5],
    "only_w018": [3, 5],
    "only_w050": [3, 4],
    "only_dc": [3, 4, 5, 6, 7, 8],
}


def apply_ablation(feat: np.ndarray, zero_channels: list[int]) -> np.ndarray:
    if not zero_channels:
        return feat
    f = feat.copy()
    f[zero_channels] = 0.0
    return f


def mode_ablation(device):
    val, stress = val_items(), stress_items()
    # ensure multi_wiener features exist (already built by replay, but be self-contained)
    build_features("multi_wiener", "biosr4_val", val)
    build_features("multi_wiener", "stress", stress)
    snr_low = [it for it in stress if it["split"] == "snr_low"]
    snr_f = [feature_path("multi_wiener", "stress", it["key"]) for it in snr_low]
    val_f = [feature_path("multi_wiener", "biosr4_val", it["key"]) for it in val]

    model = load_model(CKPT["c31_s42"], device)
    out = {}
    for cond_name, zc in ABLATIONS.items():
        t0 = time.time()
        rows = []
        for i, it in enumerate(val):
            gtf = norm_gt_01(tifffile.imread(str(it["gt"])))
            f = apply_ablation(np.load(val_f[i]), zc)
            pred = tiled_infer_audit(model, f, device)
            p, s, n = psnr_ssim(pred, gtf)
            rows.append({"file": it["key"], "struct": it["struct"],
                         "psnr": round(float(p), 5), "ssim": round(float(s), 5),
                         "nrmse": round(float(n), 5)})
        allp = float(np.mean([r["psnr"] for r in rows]))
        alls = float(np.mean([r["ssim"] for r in rows]))
        by = {}
        for st in ("CCPs", "ER", "Factin", "Microtubules"):
            rr = [r for r in rows if r["struct"] == st]
            by[st] = {"psnr": round(float(np.mean([r["psnr"] for r in rr])), 4),
                      "ssim": round(float(np.mean([r["ssim"] for r in rr])), 4)}
        # snr_low
        slp, sls = [], []
        for i, it in enumerate(snr_low):
            gtf = norm_gt_01(tifffile.imread(str(it["gt"])))
            f = apply_ablation(np.load(snr_f[i]), zc)
            pred = tiled_infer_audit(model, f, device)
            p, s, _ = psnr_ssim(pred, gtf)
            slp.append(p)
            sls.append(s)
        out[cond_name] = {
            "zero_channels": zc,
            "biosr4_all34": {"psnr": round(allp, 4), "ssim": round(alls, 4)},
            "biosr4_by_struct": by,
            "snr_low": {"n": len(slp), "psnr": round(float(np.mean(slp)), 4),
                        "ssim": round(float(np.mean(sls)), 4)},
        }
        print(f"  [ablation:{cond_name}] BioSR4={allp:.3f}/{alls:.4f} "
              f"snr_low={np.mean(slp):.3f} ({time.time()-t0:.0f}s)", flush=True)

    # C24-4 for each condition (regenerate pairs/features)
    print("  C24-4 ablation ...", flush=True)
    pairs = make_c24_pairs()
    meta = [(p[2], p[3], p[4]) for p in pairs]
    c24_mw = c24_feature_cache(pairs, "multi_wiener")
    del pairs
    gc.collect()
    c24_out = {}
    for cond_name, zc in ABLATIONS.items():
        hits = 0
        margins = []
        for i, (fa, fb) in enumerate(c24_mw):
            o1, o2, mask = meta[i]
            p1 = infer_full(model, apply_ablation(fa, zc), device)
            p2 = infer_full(model, apply_ablation(fb, zc), device)
            sc = cross_pair_score(p1, p2, o1, o2, mask)
            mg = float(sc[1])
            margins.append(mg)
            if sc[0] > 0.5:
                hits += 1
        c24_out[cond_name] = {"hits": hits, "n": 24,
                              "mean_margin": round(float(np.mean(margins)), 5),
                              "margins": [round(float(x), 5) for x in margins]}
        print(f"    [c24:{cond_name}] {hits}/24 margin={np.mean(margins):.4f}", flush=True)

    for k in out:
        out[k]["c24_4"] = c24_out[k]
    payload = {
        "provenance": {
            "script": str(Path(__file__).relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "model": "c31_multi_wiener_s42 (Run 162) frozen",
            "note": "zero re-training; channels zeroed at the 9-channel frozen input",
            "conditions": ABLATIONS,
        },
        "results": out,
    }
    (OUT_DIR / "ablation_probe.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("WROTE", OUT_DIR / "ablation_probe.json")
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["replay", "ablation"], required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)
    if args.mode == "replay":
        # default worker count is read inside build_features; patch global default
        globals()["_DEFAULT_WORKERS"] = args.workers
        mode_replay(device)
    else:
        globals()["_DEFAULT_WORKERS"] = args.workers
        mode_ablation(device)


if __name__ == "__main__":
    main()
