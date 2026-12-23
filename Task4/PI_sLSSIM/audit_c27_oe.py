"""C27 Optics Express read-only cross-exam audit (Examiner).

Strictly read-only: queries db/sim_experiments.db (SELECT only), reads JSON
summaries, checkpoint metadata and dataset images. No training, no DB writes,
no overwriting of any historical artifact.

Covers:
  Audit 1: dataset zero-leakage + GT normalization consistency (582/34)
  Audit 2: protocol SHA256 + DB Runs 136-144 + JSON/checkpoint consistency
  Audit 4: independent paired bootstrap 95% CI (34 fields, all + per-structure)
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DB = ROOT / "db" / "sim_experiments.db"
BIOSR4 = ROOT / "datasets" / "Task4" / "biosr4"
JSON_DIR = ROOT / "output" / "Task4" / "PI_sLSSIM" / "c27_results"
CKPT_DIR = ROOT / "model" / "Task4" / "PI_sLSSIM"
PROTOCOL = ROOT / "log" / "2026-12-23_Task4_C27_protocol.md"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def parse_fname(name: str):
    stem = name[:-4]  # strip .tif
    parts = stem.split("_")
    # e.g. CCPs_Cell_047_level_04  ->  ["CCPs","Cell","047","level","04"]
    struct = parts[0]
    cell = f"{parts[1]}_{parts[2]}" if len(parts) >= 3 and parts[1] == "Cell" else "NA"
    level = f"{parts[3]}_{parts[4]}" if len(parts) >= 5 else "NA"
    return struct, cell, level


def cell_num(cell: str) -> int:
    return int(cell.split("_")[1])


# ---------------------------------------------------------------------------
# Audit 1: dataset zero-leakage + GT normalization
# ---------------------------------------------------------------------------
def audit1():
    print("=" * 72)
    print("AUDIT 1: dataset zero-leakage + GT normalization consistency")
    print("=" * 72)

    train_cells = {}
    val_cells = {}
    for split, d in (("train", "train"), ("val", "val")):
        cells = {}
        for p in sorted((BIOSR4 / d / "raw").glob("*.tif")):
            struct, cell, level = parse_fname(p.name)
            cells.setdefault(struct, set()).add(cell)
        (train_cells if split == "train" else val_cells)[split] = cells

    # Per-structure cell overlap check
    print("\n-- per-structure train/val cell overlap --")
    all_ok = True
    for struct in ["CCPs", "ER", "Factin", "Microtubules"]:
        tr = train_cells["train"].get(struct, set())
        va = val_cells["val"].get(struct, set())
        overlap = tr & va
        n_tr = len(tr)
        n_va = len(va)
        flag = "OK" if not overlap else "LEAK!"
        if overlap:
            all_ok = False
        print(f"  {struct:13s} train_cells={n_tr:3d}  val_cells={n_va:2d}  overlap={sorted(overlap) if overlap else 'none'}  [{flag}]")

    # Cross-structure val cell-id sharing (informational: same Cell_NNN id across structures are different samples)
    print("\n-- val cell ids per structure (informational) --")
    for struct in ["CCPs", "ER", "Factin", "Microtubules"]:
        va = sorted(val_cells["val"].get(struct, set()), key=cell_num)
        print(f"  {struct:13s} val: {va}")

    # Train/val level composition
    print("\n-- train level composition (should be 02/05/08 for CCPs,MT,Factin; 02/04/06 for ER) --")
    for struct in ["CCPs", "ER", "Factin", "Microtubules"]:
        lv = {}
        for p in sorted((BIOSR4 / "train" / "raw").glob(f"{struct}_*.tif")):
            _, _, level = parse_fname(p.name)
            lv[level] = lv.get(level, 0) + 1
        print(f"  {struct:13s} train levels: {lv}")

    # GT dtype / min / max / normalization consistency
    print("\n-- GT normalization consistency (dtype, min, max) --")
    for split in ("train", "val"):
        gt_dir = BIOSR4 / split / "gt"
        stats = {}
        for struct in ["CCPs", "ER", "Factin", "Microtubules"]:
            files = sorted(gt_dir.glob(f"{struct}_*.tif"))
            if not files:
                continue
            dtypes = set()
            mx = 0.0
            mn = 1e18
            for p in files:
                arr = tifffile.imread(str(p))
                dtypes.add(str(arr.dtype))
                mx = max(mx, float(arr.max()))
                mn = min(mn, float(arr.min()))
            stats[struct] = (len(files), dtypes, round(mn, 2), round(mx, 2))
        print(f"  [{split}]")
        for struct, (n, dtypes, mn, mx) in stats.items():
            print(f"    {struct:13s} n={n:3d} dtype={dtypes} min={mn} max={mx}")

    # Raw shapes per structure (detect ER/F-actin frame-size mismatch vs CCPs/MT)
    print("\n-- raw stack shapes per structure (val) --")
    for struct in ["CCPs", "ER", "Factin", "Microtubules"]:
        p = sorted((BIOSR4 / "val" / "raw").glob(f"{struct}_*.tif"))[0]
        raw = tifffile.imread(str(p))
        gt = tifffile.imread(str((BIOSR4 / "val" / "gt") / p.name))
        print(f"  {struct:13s} raw={raw.shape} dtype={raw.dtype}  gt={gt.shape} dtype={gt.dtype}")

    print(f"\n  ZERO-LEAKAGE: {'PASS' if all_ok else 'FAIL'}")


# ---------------------------------------------------------------------------
# Audit 2: protocol SHA256 + DB + JSON + checkpoint
# ---------------------------------------------------------------------------
def audit2():
    print("\n" + "=" * 72)
    print("AUDIT 2: protocol SHA256 + DB Runs 136-144 + JSON/checkpoint consistency")
    print("=" * 72)

    # Protocol SHA256 (report claims 6DB8B06620A5D531BD4E1DC31BAF243240ADE6B54590F4D18EDF4C34FBFA9479)
    phash = sha256_file(PROTOCOL)
    claimed = "6DB8B06620A5D531BD4E1DC31BAF243240ADE6B54590F4D18EDF4C34FBFA9479"
    print(f"\n  protocol SHA256 = {phash}")
    print(f"  claimed  SHA256 = {claimed}")
    print(f"  MATCH = {phash == claimed}")

    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    runs = conn.execute(
        "SELECT * FROM sim_runs WHERE run_id BETWEEN 136 AND 144 ORDER BY run_id"
    ).fetchall()
    print(f"\n-- DB sim_runs rows 136-144 (found {len(runs)}) --")
    for r in runs:
        d = dict(r)
        print(f"  run={d['run_id']:3d} name={d['model_name']:26s} tag={d['task_tag']:18s} "
              f"scale={d['scale']} nf={d['num_frames']} ep={d['epochs']} lr={d['lr']:g} "
              f"best_loss={d['best_loss']} ckpt={d['ckpt_path']}")

    # Per-run metric counts
    print("\n-- per-run metric counts (biosr4_val) --")
    for r in runs:
        rid = r["run_id"]
        n = conn.execute(
            "SELECT COUNT(*) c FROM sim_metrics WHERE run_id=? AND eval_split='biosr4_val'", (rid,)
        ).fetchone()["c"]
        splits = conn.execute(
            "SELECT DISTINCT eval_split FROM sim_metrics WHERE run_id=?", (rid,)
        ).fetchall()
        print(f"  run={rid:3d} {r['model_name']:26s} biosr4_val_n={n}  splits={[s['eval_split'] for s in splits]}")

    # JSON vs DB per-sample consistency
    print("\n-- JSON vs DB per-sample PSNR/SSIM consistency --")
    for r in runs:
        rid = r["run_id"]
        tag = r["model_name"]
        jp = JSON_DIR / f"{tag}.json"
        if not jp.exists():
            print(f"  run={rid} {tag}: JSON MISSING")
            continue
        jd = json.loads(jp.read_text(encoding="utf-8"))
        jrows = {x["file"]: x for x in jd["biosr4_val_rows"]}
        dbrows = {}
        for m in conn.execute(
            "SELECT sample_name, model_psnr, model_ssim, model_nrmse FROM sim_metrics "
            "WHERE run_id=? AND eval_split='biosr4_val'", (rid,)
        ).fetchall():
            dbrows[m["sample_name"]] = m
        ok = True
        max_dpsnr = 0.0
        max_dssim = 0.0
        for fname, jr in jrows.items():
            dbr = dbrows.get(fname)
            if dbr is None:
                print(f"    {tag}: {fname} missing in DB")
                ok = False
                continue
            dpsnr = abs(float(jr["psnr"]) - float(dbr["model_psnr"]))
            dssim = abs(float(jr["ssim"]) - float(dbr["model_ssim"]))
            max_dpsnr = max(max_dpsnr, dpsnr)
            max_dssim = max(max_dssim, dssim)
            if dpsnr > 1e-4 or dssim > 1e-4:
                ok = False
        if len(jrows) != len(dbrows):
            print(f"    {tag}: count mismatch json={len(jrows)} db={len(dbrows)}")
            ok = False
        print(f"  run={rid:3d} {tag:26s} json_n={len(jrows)} db_n={len(dbrows)} "
              f"max_dPSNR={max_dpsnr:.2e} max_dSSIM={max_dssim:.2e} [{'OK' if ok else 'MISMATCH'}]")
    conn.close()

    # Checkpoint metadata: initial_sha256 / batches_sha256 present and match JSON
    print("\n-- checkpoint metadata vs JSON (initial_sha256 / batches_sha256) --")
    import torch
    for r in runs:
        tag = r["model_name"]
        jp = JSON_DIR / f"{tag}.json"
        jd = json.loads(jp.read_text(encoding="utf-8")) if jp.exists() else {}
        rel = r["ckpt_path"]
        ckpt = ROOT / rel
        if not ckpt.exists():
            print(f"  {tag}: checkpoint MISSING ({rel})")
            continue
        ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        init = ck.get("initial_sha256", "")
        batches = ck.get("batches_sha256", "")
        j_init = jd.get("initial_sha256", "")
        j_batch = jd.get("batches_sha256", "")
        keys_ok = "model_state_dict" in ck and "training_args" in ck
        init_ok = (init == j_init) and bool(init)
        batch_ok = (batches == j_batch) and bool(batches)
        meta = (ck.get("scale"), ck.get("lr"), ck.get("num_frames"), ck.get("epochs"))
        print(f"  {tag:26s} keys_ok={keys_ok} init_match={init_ok} batch_match={batch_ok} "
              f"meta(scale,lr,nf,ep)={meta} init={init[:12]}...")

    # Initial SHA256 grouping (same arch + seed should share identical init)
    print("\n-- initial_sha256 grouping (same RCAN arch + same seed => identical init) --")
    import torch as _t
    groups = {}
    for r in runs:
        tag = r["model_name"]
        rel = r["ckpt_path"]
        ck = _t.load(str(ROOT / rel), map_location="cpu", weights_only=False)
        init = ck.get("initial_sha256", "?")
        groups.setdefault(init, []).append(tag)
    for init, tags in sorted(groups.items()):
        print(f"  init={init[:20]}... : {tags}")


# ---------------------------------------------------------------------------
# Audit 4: independent paired bootstrap 95% CI
# ---------------------------------------------------------------------------
def audit4():
    print("\n" + "=" * 72)
    print("AUDIT 4: independent paired bootstrap 95% CI (34 fields)")
    print("=" * 72)
    rng = np.random.default_rng(0xC27)

    # Load per-field PSNR/SSIM from JSON for every arm/seed
    arms = {}
    for jp in sorted(JSON_DIR.glob("c27_*.json")):
        jd = json.loads(jp.read_text(encoding="utf-8"))
        tag = jd["tag"]  # e.g. c27_eq_fullstem_s42
        arm = jd["arm"]
        seed = jd["seed"]
        rows = {x["file"]: x for x in jd["biosr4_val_rows"]}
        arms.setdefault(arm, {})[seed] = rows

    # Field ordering (canonical, from val dir)
    val_files = sorted(p.name for p in (BIOSR4 / "val" / "raw").glob("*.tif"))
    assert len(val_files) == 34, f"expected 34 val fields, got {len(val_files)}"

    def field_mean(arm, seed=None, metric="psnr"):
        """Return np.array over 34 fields. If seed None, average across seeds."""
        if seed is not None:
            rows = arms[arm][seed]
            return np.array([rows[f][metric] for f in val_files], dtype=np.float64)
        seeds = sorted(arms[arm].keys())
        mats = np.stack([np.array([arms[arm][s][f][metric] for f in val_files], dtype=np.float64) for s in seeds])
        return mats.mean(axis=0)

    def struct_mask(struct):
        return np.array([parse_fname(f)[0] == struct for f in val_files])

    def bootstrap_delta(base_field_mean, eq_field_mean, mask=None, n_boot=20000):
        d = eq_field_mean - base_field_mean
        if mask is not None:
            d = d[mask]
        n = len(d)
        idx = rng.integers(0, n, size=(n_boot, n))
        boots = d[idx].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        wins = int((d > 0).sum())
        return float(d.mean()), float(lo), float(hi), wins, n

    eq = {m: field_mean("eq_fullstem", metric=m) for m in ("psnr", "ssim")}

    print("\n-- EqFullStem (3-seed) vs baselines --")
    print(f"{'baseline':26s} {'metric':6s} {'mean_d':>9s} {'CI_lo':>9s} {'CI_hi':>9s} {'wins':>5s}")
    structs = ["CCPs", "ER", "Factin", "Microtubules"]
    for base_arm, base_seeds, base_label in [
        ("sim_demod_rcan", [42, 123, 2026], "SIM_Demod->RCAN(3s)"),
        ("fullstem", [42], "FullStem(s42)"),
        ("full9", [42], "Full9(s42)"),
        ("dfcan_1x", [42], "DFCAN-1x(s42)"),
    ]:
        for metric in ("psnr", "ssim"):
            base_mean = field_mean(base_arm, seed=None, metric=metric) if len(base_seeds) > 1 else field_mean(base_arm, seed=base_seeds[0], metric=metric)
            mean_d, lo, hi, wins, n = bootstrap_delta(base_mean, eq[metric])
            print(f"{base_label:26s} {metric:6s} {mean_d:+9.4f} {lo:+9.4f} {hi:+9.4f} {wins:4d}/{n}")
        # per-structure (PSNR only)
        for s in structs:
            mask = struct_mask(s)
            base_mean = field_mean(base_arm, seed=None, metric="psnr") if len(base_seeds) > 1 else field_mean(base_arm, seed=base_seeds[0], metric="psnr")
            mean_d, lo, hi, wins, n = bootstrap_delta(base_mean, eq["psnr"], mask=mask)
            print(f"    {s:12s} psnr {mean_d:+9.4f} ({wins:2d}/{n})")

    # Cross-check with reported numbers
    print("\n-- cross-check against C27 report Table 3 --")
    print("  reported SIM_Demod dPSNR=+0.4983 CI[-0.2558,+1.2618] wins20/34")
    print("  reported FullStem   dPSNR=+1.5497 CI[+0.9667,+2.1582] wins29/34")
    print("  reported Full9      dPSNR=+2.8360 CI[+2.0982,+3.6356] wins30/34")
    print("  reported DFCAN-1x   dPSNR=+4.6939 CI[+3.8238,+5.6465] wins33/34")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("1", "all"):
        audit1()
    if which in ("2", "all"):
        audit2()
    if which in ("4", "all"):
        audit4()
