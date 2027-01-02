"""R221 Look Back Phase II - LB-05 Core Frozen GPU Replay (1632 logical model-FOVs).

Covers:
  1. C23 val16 (96): Full9 17/94/100, DC3 122/123/124
  2. C20 44 (528): Two 138/141/142, Aniso 173/195/197 x Classic, HiFi
  3. C41 44 (396): Aniso 173/195/197 x 012/+k, 021/+k, 021/-k
  4. C52 34 (612): Aniso 173/195/197, C50 219/221/220 x Classic, Triad, HiFi

Strictly read-only on SQL (mode=ro), weights, datasets, and historical archives.
In-memory prediction only; never saves predicted images or stacks.
Supports per-experiment checkpointing and progress/ETA reporting.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch
from scipy import fft

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "Task4" / "PI_sLSSIM") not in sys.path:
    sys.path.insert(0, str(ROOT / "Task4" / "PI_sLSSIM"))

from skimage.metrics import peak_signal_noise_ratio as sk_psnr, structural_similarity as sk_ssim
from Task4.PI_sLSSIM import run_c32_suite as c
from Task4.PI_sLSSIM.pi_slssim_model import (
    align_raw_stack_to_size,
    infer_tiled_raised_cosine,
    load_grayscale_2d,
    load_raw_sim_stack,
)
from Task4.PI_sLSSIM.audit_c36_carrier import transferred
from Task4.PI_sLSSIM.audit_c36_hifi import (
    cosine,
    disambiguate,
    get_model,
    predict,
    spectrum,
)
from Task4.PI_sLSSIM.run_c50_classic import classic as c50_classic, private as c50_private

ARC = ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records"
OUT = ARC / "r221_look_back_II" / "v1"
SIM_DB = ROOT / "db" / "sim_experiments.db"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, data: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return sha256_file(path)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def get_run_weight(run_id: int) -> dict[str, Any]:
    conn = sqlite3.connect(f"file:{SIM_DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT run_id, task_tag, model_name, ckpt_path FROM sim_runs WHERE run_id=?",
        (run_id,),
    ).fetchone()
    conn.close()
    assert row is not None and row["ckpt_path"], f"Missing run/ckpt for run_id={run_id}"
    p = ROOT / row["ckpt_path"]
    assert p.exists(), f"Checkpoint missing: {p}"
    return {
        "run_id": int(row["run_id"]),
        "model_name": row["model_name"],
        "ckpt_path": row["ckpt_path"],
        "sha256": sha256_file(p),
    }


def load_rcan_from_run(run_id: int, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    wmeta = get_run_weight(run_id)
    ck = torch.load(ROOT / wmeta["ckpt_path"], map_location="cpu", weights_only=False)
    net = c.build_model("aniso_diff_wiener")
    net.load_state_dict(ck["model_state_dict"])
    net = net.eval().to(device)
    return net, wmeta


def norm_raw_full9_or_dc3(raw: np.ndarray, dc3: bool) -> np.ndarray:
    """Standard 9-frame normalization + upsample to 2x HR (matching Task4/PI_sLSSIM)."""
    # raw: (9, H, W)
    stack = raw.astype(np.float32)
    if dc3:
        # Repeat directional mean across 3 phases per orientation
        s3 = stack.reshape(3, 3, *stack.shape[-2:])
        stack = np.repeat(s3.mean(axis=1, keepdims=True), 3, axis=1).reshape(stack.shape)
    lo, hi = float(stack.min()), float(stack.max())
    if hi - lo > 1e-8:
        stack = (stack - lo) / (hi - lo)
    t = torch.from_numpy(stack[None])
    up = torch.nn.functional.interpolate(t, scale_factor=2, mode="bicubic", align_corners=False)[0].numpy()
    return np.clip(up, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. C23 val16 (96 model-FOVs)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def run_c23(device: torch.device, code_sha: str) -> dict[str, Any]:
    t0 = time.time()
    val_dir = ROOT / "datasets" / "Task4" / "val"
    raw_files = sorted((val_dir / "raw").glob("*.tif"))
    assert len(raw_files) == 16

    conn = sqlite3.connect(f"file:{SIM_DB}?mode=ro", uri=True)
    sql_map: dict[tuple[int, str], tuple[float, float]] = {}
    for rid in (17, 94, 100, 122, 123, 124):
        for sname, psnr, ssim in conn.execute(
            "SELECT sample_name, model_psnr, model_ssim FROM sim_metrics WHERE run_id=? AND eval_split='val'",
            (rid,),
        ).fetchall():
            sql_map[(rid, sname)] = (float(psnr), float(ssim))
    conn.close()

    arms = {
        "Full9": [(42, 17), (123, 94), (2026, 100)],
        "DC3": [(42, 122), (123, 123), (2026, 124)],
    }
    models = {}
    for arm, pairs in arms.items():
        for seed, rid in pairs:
            wmeta = get_run_weight(rid)
            ck = torch.load(ROOT / wmeta["ckpt_path"], map_location="cpu", weights_only=False)
            net = c.build_model("aniso_diff_wiener")
            net.load_state_dict(ck["model_state_dict"])
            net = net.eval().to(device)
            models[(arm, seed)] = (net, wmeta, ck)

    rows = []
    alerts = []
    max_d_psnr, max_d_ssim = 0.0, 0.0

    for idx, rp in enumerate(raw_files):
        name = rp.name
        gt = load_grayscale_2d(val_dir / "gt" / name)
        raw = load_raw_sim_stack(rp, expected_frames=9)
        raw_aligned = align_raw_stack_to_size(raw, gt.shape[0], gt.shape[1])
        raw_sha = hashlib.sha256(tifffile.imread(rp).tobytes()).hexdigest()
        gt_sha = hashlib.sha256(tifffile.imread(val_dir / "gt" / name).tobytes()).hexdigest()

        for arm in ("Full9", "DC3"):
            for seed, rid in arms[arm]:
                net, wmeta, ck = models[(arm, seed)]
                pred = infer_tiled_raised_cosine(
                    net,
                    raw_aligned,
                    device=device,
                    psf_sigma_px=float(ck.get("psf_sigma", 1.5)),
                    input_mode=str(ck.get("input_mode", "dc3" if arm == "DC3" else "full9")),
                    frame_equalize=bool(ck.get("frame_equalize", False)),
                )
                psnr = float(sk_psnr(gt, pred, data_range=1.0))
                ssim = float(sk_ssim(gt, pred, data_range=1.0))
                old_psnr, old_ssim = sql_map[(rid, name)]
                dp, ds = psnr - old_psnr, ssim - old_ssim
                max_d_psnr = max(max_d_psnr, abs(dp))
                max_d_ssim = max(max_d_ssim, abs(ds))
                if abs(dp) > 0.001 or abs(ds) > 0.0001:
                    alerts.append({"field": name, "arm": arm, "seed": seed, "run_id": rid, "d_psnr": dp, "d_ssim": ds})
                rows.append({
                    "exp": "C23_val16", "field": name, "arm": arm, "seed": seed, "run_id": rid,
                    "ckpt_sha256": wmeta["sha256"], "raw_sha256": raw_sha, "gt_sha256": gt_sha,
                    "code_sha256": code_sha, "k_used": "N/A",
                    "old": {"psnr": old_psnr, "ssim": old_ssim},
                    "replay": {"psnr": psnr, "ssim": ssim},
                    "diff": {"psnr": dp, "ssim": ds},
                    "evidence_level": "frozen_gpu_replay",
                })
        if idx == 0:
            print(f"[LB-05 C23 Smoke 1/16: {name}] max_d_psnr={max_d_psnr:.6f}, max_d_ssim={max_d_ssim:.6f}", flush=True)

    f9_mean = float(np.mean([r["replay"]["psnr"] for r in rows if r["arm"] == "Full9"]))
    dc3_mean = float(np.mean([r["replay"]["psnr"] for r in rows if r["arm"] == "DC3"]))
    res = {
        "exp": "C23_val16",
        "planned": 96,
        "completed": len(rows),
        "elapsed_sec": round(time.time() - t0, 2),
        "max_abs_diff": {"psnr": max_d_psnr, "ssim": max_d_ssim},
        "n_alerts": len(alerts),
        "summary": {"Full9_mean_psnr": f9_mean, "DC3_mean_psnr": dc3_mean, "delta_psnr": f9_mean - dc3_mean},
        "alerts": alerts[:20],
        "rows": rows,
    }
    save_json(OUT / "lb05_c23_val16.json", res)
    print(f"[LB-05 C23 DONE] 96/96 in {res['elapsed_sec']}s | delta={f9_mean - dc3_mean:+.6f} dB | alerts={len(alerts)}", flush=True)
    return {k: v for k, v in res.items() if k != "rows"}


# ---------------------------------------------------------------------------
# 2. C20 44 (528 model-FOVs): Two 138/141/142, Aniso 173/195/197 x Classic, HiFi
# ---------------------------------------------------------------------------
@torch.inference_mode()
def run_c20(device: torch.device, code_sha: str) -> dict[str, Any]:
    t0 = time.time()
    ext_dir = ROOT / "datasets" / "Task4" / "external_biotisr"
    c36_rev = ARC / "c36" / "reverse"
    c36_hifi = ARC / "c36" / "hifi_transfer"

    files = sorted(p.name.replace(".json", "") for p in c36_hifi.glob("Microtubules_Cell_*_level_02.tif.json"))
    assert len(files) == 44, f"Expected 44 C20 files, got {len(files)}"

    two_runs = [(42, 138), (123, 141), (2026, 142)]
    aniso_runs = [(42, 173), (123, 195), (2026, 197)]
    two_models = [(s, r, *get_model(r)) for s, r in two_runs]
    aniso_models = [(s, r, *get_model(r)) for s, r in aniso_runs]
    # get_model returns (meta, model); ensure eval + device
    w_shas = {r: get_run_weight(r)["sha256"] for _, r in two_runs + aniso_runs}

    rows = []
    alerts = []
    max_d_hf15, max_d_hf22 = 0.0, 0.0

    for idx, name in enumerate(files):
        raw = tifffile.imread(ext_dir / "raw" / name)
        gt = c.norm_gt_01(tifffile.imread(ext_dir / "gt" / name))
        ref = spectrum(gt)
        raw_sha = hashlib.sha256(raw.tobytes()).hexdigest()
        gt_sha = hashlib.sha256(tifffile.imread(ext_dir / "gt" / name).tobytes()).hexdigest()

        rev_rec = load_json(c36_rev / (name + ".json"))
        hifi_rec = load_json(c36_hifi / (name + ".json"))

        for cond, rec, k_key in (("classic", rev_rec, "classic_k"), ("hifi", hifi_rec, "k")):
            k_arr = np.array(rec[k_key], dtype=np.float64)
            # Two-stage feature (transferred with known k) and Aniso feature (aniso_diff_wiener with known k)
            ft_two = transferred(raw, k_arr)
            ft_aniso = c.compute_aniso_diff_wiener_9ch(raw, known_carriers_cyc_hr=k_arr)

            for m_name, m_list, ft, rec_key in (
                ("Two", two_models, ft_two, "two"),
                ("Aniso", aniso_models, ft_aniso, "aniso"),
            ):
                for si, (seed, rid, _, net) in enumerate(m_list):
                    pred = predict(net, ft)
                    hf15, hf22 = [float(cosine(u, v)) for u, v in zip(spectrum(pred), ref)]
                    old_hf15, old_hf22 = [float(v) for v in rec[rec_key][si]]
                    d15, d22 = hf15 - old_hf15, hf22 - old_hf22
                    max_d_hf15 = max(max_d_hf15, abs(d15))
                    max_d_hf22 = max(max_d_hf22, abs(d22))
                    if abs(d15) > 0.0001 or abs(d22) > 0.0001:
                        alerts.append({"field": name, "cond": cond, "model": m_name, "seed": seed, "d15": d15, "d22": d22})
                    rows.append({
                        "exp": "C20_44", "field": name, "cond": cond, "model": m_name, "seed": seed, "run_id": rid,
                        "ckpt_sha256": w_shas[rid], "raw_sha256": raw_sha, "gt_sha256": gt_sha,
                        "code_sha256": code_sha, "k_used": k_arr.tolist(),
                        "old": {"hf15": old_hf15, "hf22": old_hf22},
                        "replay": {"hf15": hf15, "hf22": hf22},
                        "diff": {"hf15": d15, "hf22": d22},
                        "evidence_level": "frozen_gpu_replay",
                    })

        if idx == 0 or (idx + 1) % 11 == 0:
            el = time.time() - t0
            eta = el / (idx + 1) * (len(files) - idx - 1)
            print(f"[LB-05 C20 {idx+1}/44] elapsed={el:.1f}s ETA={eta:.1f}s max_d15={max_d_hf15:.6f} alerts={len(alerts)}", flush=True)

    # Aggregate G = Aniso - Two, I = G_HiFi - G_Classic
    def field_mean(fn: str, cond: str, m: str) -> float:
        return float(np.mean([r["replay"]["hf15"] for r in rows if r["field"] == fn and r["cond"] == cond and r["model"] == m]))

    g_c, g_h, both_up, pn, np_flip = [], [], 0, 0, 0
    for fn in files:
        tc, ac = field_mean(fn, "classic", "Two"), field_mean(fn, "classic", "Aniso")
        th, ah = field_mean(fn, "hifi", "Two"), field_mean(fn, "hifi", "Aniso")
        gc, gh = ac - tc, ah - th
        g_c.append(gc)
        g_h.append(gh)
        if th > tc and ah > ac:
            both_up += 1
        if gc > 0 and gh < 0:
            pn += 1
        elif gc < 0 and gh > 0:
            np_flip += 1

    I_vals = np.array(g_h) - np.array(g_c)
    res = {
        "exp": "C20_44",
        "planned": 528,
        "completed": len(rows),
        "elapsed_sec": round(time.time() - t0, 2),
        "max_abs_diff": {"hf15": max_d_hf15, "hf22": max_d_hf22},
        "n_alerts": len(alerts),
        "summary": {
            "G_classic_mean": float(np.mean(g_c)),
            "G_hifi_mean": float(np.mean(g_h)),
            "I_mean": float(I_vals.mean()),
            "both_up": both_up,
            "pos_to_neg": pn,
            "neg_to_pos": np_flip,
        },
        "alerts": alerts[:20],
        "rows": rows,
    }
    save_json(OUT / "lb05_c20_44.json", res)
    print(f"[LB-05 C20 DONE] 528/528 in {res['elapsed_sec']}s | I={I_vals.mean():+.6f} | flips={pn}/{np_flip} | both_up={both_up}/44 | alerts={len(alerts)}", flush=True)
    return {k: v for k, v in res.items() if k != "rows"}


# ---------------------------------------------------------------------------
# 3. C41 44 (396 model-FOVs): Aniso 173/195/197 x 012/+k, 021/+k, 021/-k
# ---------------------------------------------------------------------------
@torch.inference_mode()
def run_c41(device: torch.device, code_sha: str) -> dict[str, Any]:
    t0 = time.time()
    ext_dir = ROOT / "datasets" / "Task4" / "external_biotisr"
    c36_hifi = ARC / "c36" / "hifi_transfer"
    c41_fields = ARC / "c41" / "fields"

    files = sorted(p.name.replace(".json", "") for p in c36_hifi.glob("Microtubules_Cell_*_level_02.tif.json"))
    assert len(files) == 44

    aniso_runs = [(42, 173), (123, 195), (2026, 197)]
    aniso_models = [(s, r, *get_model(r)) for s, r in aniso_runs]
    w_shas = {r: get_run_weight(r)["sha256"] for _, r in aniso_runs}

    rows = []
    alerts = []
    max_d_hf15, max_d_hf22 = 0.0, 0.0

    for idx, name in enumerate(files):
        raw = tifffile.imread(ext_dir / "raw" / name)
        stack = raw.reshape(3, 3, *raw.shape[-2:])
        gt = c.norm_gt_01(tifffile.imread(ext_dir / "gt" / name))
        ref = spectrum(gt)
        raw_sha = hashlib.sha256(raw.tobytes()).hexdigest()
        gt_sha = hashlib.sha256(tifffile.imread(ext_dir / "gt" / name).tobytes()).hexdigest()

        hifi_rec = load_json(c36_hifi / (name + ".json"))
        c41_rec = load_json(c41_fields / (name + ".json"))
        k_arr = np.array(hifi_rec["k"], dtype=np.float64)

        for cond, order, sign in (("original", [0, 1, 2], 1.0), ("reverse", [0, 2, 1], 1.0), ("compensate", [0, 2, 1], -1.0)):
            x = stack[:, order].reshape(raw.shape)
            ft = c.compute_aniso_diff_wiener_9ch(x, known_carriers_cyc_hr=sign * k_arr)
            for si, (seed, rid, _, net) in enumerate(aniso_models):
                pred = predict(net, ft)
                hf15, hf22 = [float(cosine(u, v)) for u, v in zip(spectrum(pred), ref)]
                old_hf15, old_hf22 = [float(v) for v in c41_rec["scores"][cond][si]]
                d15, d22 = hf15 - old_hf15, hf22 - old_hf22
                max_d_hf15 = max(max_d_hf15, abs(d15))
                max_d_hf22 = max(max_d_hf22, abs(d22))
                if abs(d15) > 0.0001 or abs(d22) > 0.0001:
                    alerts.append({"field": name, "cond": cond, "seed": seed, "d15": d15, "d22": d22})
                rows.append({
                    "exp": "C41_44", "field": name, "cond": cond, "seed": seed, "run_id": rid,
                    "ckpt_sha256": w_shas[rid], "raw_sha256": raw_sha, "gt_sha256": gt_sha,
                    "code_sha256": code_sha, "k_used": (sign * k_arr).tolist(),
                    "old": {"hf15": old_hf15, "hf22": old_hf22},
                    "replay": {"hf15": hf15, "hf22": hf22},
                    "diff": {"hf15": d15, "hf22": d22},
                    "evidence_level": "frozen_gpu_replay",
                })

        if idx == 0 or (idx + 1) % 11 == 0:
            el = time.time() - t0
            eta = el / (idx + 1) * (len(files) - idx - 1)
            print(f"[LB-05 C41 {idx+1}/44] elapsed={el:.1f}s ETA={eta:.1f}s max_d15={max_d_hf15:.6f} alerts={len(alerts)}", flush=True)

    orig_m = float(np.mean([r["replay"]["hf15"] for r in rows if r["cond"] == "original"]))
    rev_m = float(np.mean([r["replay"]["hf15"] for r in rows if r["cond"] == "reverse"]))
    comp_m = float(np.mean([r["replay"]["hf15"] for r in rows if r["cond"] == "compensate"]))
    res = {
        "exp": "C41_44",
        "planned": 396,
        "completed": len(rows),
        "elapsed_sec": round(time.time() - t0, 2),
        "max_abs_diff": {"hf15": max_d_hf15, "hf22": max_d_hf22},
        "n_alerts": len(alerts),
        "summary": {"orig": orig_m, "rev": rev_m, "comp": comp_m, "orig_minus_rev": orig_m - rev_m, "orig_minus_comp": orig_m - comp_m},
        "alerts": alerts[:20],
        "rows": rows,
    }
    save_json(OUT / "lb05_c41_44.json", res)
    print(f"[LB-05 C41 DONE] 396/396 in {res['elapsed_sec']}s | orig-rev={orig_m - rev_m:+.6f} | alerts={len(alerts)}", flush=True)
    return {k: v for k, v in res.items() if k != "rows"}


# ---------------------------------------------------------------------------
# 4. C52 34 (612 model-FOVs): Aniso 173/195/197, C50 219/221/220 x Classic, Triad, HiFi
# ---------------------------------------------------------------------------
@torch.inference_mode()
def run_c52(device: torch.device, code_sha: str) -> dict[str, Any]:
    t0 = time.time()
    val_dir = ROOT / "datasets" / "Task4" / "biosr4" / "val"
    c52_fields = ARC / "c52_cross" / "fields"
    raw_files = sorted((val_dir / "raw").glob("*.tif"))
    assert len(raw_files) == 34

    aniso_runs = [(42, 173), (123, 195), (2026, 197)]
    c50_runs = [(42, 219), (123, 221), (2026, 220)]
    aniso_models = [(s, r, *load_rcan_from_run(r, device)) for s, r in aniso_runs]
    c50_models = [(s, r, *load_rcan_from_run(r, device)) for s, r in c50_runs]

    rows = []
    alerts = []
    max_d_psnr, max_d_hf15 = 0.0, 0.0

    for idx, rp in enumerate(raw_files):
        name = rp.name
        raw = tifffile.imread(rp)
        gt = c.norm_gt_01(tifffile.imread(val_dir / "gt" / name))
        ref = spectrum(gt)
        raw_sha = hashlib.sha256(raw.tobytes()).hexdigest()
        gt_sha = hashlib.sha256(tifffile.imread(val_dir / "gt" / name).tobytes()).hexdigest()

        arch = load_json(c52_fields / (name + ".json"))
        hifi_src = load_json(ARC / "c35" / "hifi" / (name + ".json"))
        hk, _ = disambiguate(raw, hifi_src["params"])

        for cond, k_in in (("classic", c50_classic(raw)), ("triad", None), ("hifi", hk)):
            used_k = []
            def capture(*args, **kwargs):
                t = c.estimate_triad_carriers_2d(*args, **kwargs)
                used_k.append(np.array([v[0] for v in t]).tolist())
                return t
            feat = c50_private(c.compute_aniso_diff_wiener_9ch, estimate_triad_carriers_2d=capture)(
                raw, known_carriers_cyc_hr=k_in
            )
            k_actual = used_k[0] if used_k else None

            for gi, (m_name, m_list) in enumerate((("Aniso", aniso_models), ("C50", c50_models))):
                for si, (seed, rid, net, wmeta) in enumerate(m_list):
                    pred = predict(net, feat)
                    psnr, ssim = c.compute_psnr_ssim(pred, gt)
                    hf15, hf22 = [float(cosine(u, v)) for u, v in zip(spectrum(pred), ref)]
                    old_vals = arch["scores"][cond][gi][si]
                    dp = float(psnr) - float(old_vals[0])
                    d15 = hf15 - float(old_vals[2])
                    max_d_psnr = max(max_d_psnr, abs(dp))
                    max_d_hf15 = max(max_d_hf15, abs(d15))
                    if abs(dp) > 0.001 or abs(d15) > 0.0001:
                        alerts.append({"field": name, "cond": cond, "model": m_name, "seed": seed, "dp": dp, "d15": d15})
                    rows.append({
                        "exp": "C52_34", "field": name, "cond": cond, "model": m_name, "seed": seed, "run_id": rid,
                        "ckpt_sha256": wmeta["sha256"], "raw_sha256": raw_sha, "gt_sha256": gt_sha,
                        "code_sha256": code_sha, "k_used": k_actual,
                        "old": {"psnr": float(old_vals[0]), "ssim": float(old_vals[1]), "hf15": float(old_vals[2]), "hf22": float(old_vals[3])},
                        "replay": {"psnr": float(psnr), "ssim": float(ssim), "hf15": hf15, "hf22": hf22},
                        "diff": {"psnr": dp, "hf15": d15},
                        "evidence_level": "frozen_gpu_replay",
                    })

        if idx == 0 or (idx + 1) % 10 == 0:
            el = time.time() - t0
            eta = el / (idx + 1) * (len(raw_files) - idx - 1)
            print(f"[LB-05 C52 {idx+1}/34] elapsed={el:.1f}s ETA={eta:.1f}s max_dp={max_d_psnr:.6f} alerts={len(alerts)}", flush=True)

    def m_psnr(cond: str, m: str) -> float:
        return float(np.mean([r["replay"]["psnr"] for r in rows if r["cond"] == cond and r["model"] == m]))

    gap_c = m_psnr("classic", "C50") - m_psnr("classic", "Aniso")
    gap_t = m_psnr("triad", "C50") - m_psnr("triad", "Aniso")
    gap_h = m_psnr("hifi", "C50") - m_psnr("hifi", "Aniso")
    res = {
        "exp": "C52_34",
        "planned": 612,
        "completed": len(rows),
        "elapsed_sec": round(time.time() - t0, 2),
        "max_abs_diff": {"psnr": max_d_psnr, "hf15": max_d_hf15},
        "n_alerts": len(alerts),
        "summary": {
            "gap_classic_db": gap_c, "gap_triad_db": gap_t, "gap_hifi_db": gap_h,
            "I_classic_minus_triad_db": gap_c - gap_t,
        },
        "alerts": alerts[:20],
        "rows": rows,
    }
    save_json(OUT / "lb05_c52_34.json", res)
    print(f"[LB-05 C52 DONE] 612/612 in {res['elapsed_sec']}s | I={gap_c - gap_t:+.6f} dB | alerts={len(alerts)}", flush=True)
    return {k: v for k, v in res.items() if k != "rows"}


def main() -> None:
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    code_sha = sha256_file(Path(__file__))
    t0 = time.time()
    c23_path = OUT / "lb05_c23_val16.json"
    if c23_path.exists():
        d23 = load_json(c23_path)
        s23 = {k: v for k, v in d23.items() if k != "rows"}
        print(f"[LB-05 C23 RESUMED] 96/96 alerts={s23['n_alerts']}", flush=True)
    else:
        s23 = run_c23(device, code_sha)
    s20 = run_c20(device, code_sha)
    s41 = run_c41(device, code_sha)
    s52 = run_c52(device, code_sha)
    summary = {
        "task": "LB-05",
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "total_planned": 1632,
        "total_completed": s23["completed"] + s20["completed"] + s41["completed"] + s52["completed"],
        "experiments": {"C23_val16": s23, "C20_44": s20, "C41_44": s41, "C52_34": s52},
    }
    save_json(OUT / "lb05_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
