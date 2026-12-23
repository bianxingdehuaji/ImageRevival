"""C28 OE read-only cross-exam audit (Examiner).

Strictly read-only: queries db/sim_experiments.db (SELECT only), reads JSON
summaries, checkpoint metadata and the C28 audit JSONs. No training, no writes.

Covers:
  Audit 1: protocol SHA256 + DB Run 145-149 / checkpoint / c28_results JSON (G1)
  Audit 2: c28_p0_2_mechanism.json LOSO (G2 none pass, stop rule)
  Audit 3: c28_p0_3_ext_2x2.json BioTISR 44 eq=OFF +5.21 dB (no口径作弊)
  Audit 4: c28_p1_causal_stress.json C24-4 24/24 + val_stress negatives
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DB = ROOT / "db" / "sim_experiments.db"
OUT = ROOT / "output" / "Task4" / "PI_sLSSIM"
C28_RES = OUT / "c28_results"
PROTOCOL = ROOT / "log" / "2026-12-23_Task4_C28_oe_protocol.md"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def audit1():
    print("=" * 72)
    print("AUDIT 1: protocol SHA256 + DB Run 145-149 + checkpoint + JSON (G1)")
    print("=" * 72)
    claimed = "7F915CAAC16EFF925EAA91A1B960923B2180030A676DFF1E1085FF73E7FA1F1A"
    phash = sha256_file(PROTOCOL)
    print(f"  protocol SHA256 MATCH = {phash == claimed}")

    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    runs = conn.execute(
        "SELECT * FROM sim_runs WHERE run_id BETWEEN 145 AND 149 ORDER BY run_id"
    ).fetchall()
    print(f"\n-- DB sim_runs 145-149 (found {len(runs)}) --")
    for r in runs:
        d = dict(r)
        print(f"  run={d['run_id']:3d} name={d['model_name']:52s} tag={d['task_tag']} "
              f"scale={d['scale']} nf={d['num_frames']} ep={d['epochs']} lr={d['lr']:g}")

    print("\n-- JSON vs DB per-sample consistency + ER PSNR --")
    er_by_run = {}
    for r in runs:
        rid = r["run_id"]
        tag = r["model_name"]
        jp = C28_RES / f"{tag}.json"
        if not jp.exists():
            print(f"  run={rid} {tag}: JSON MISSING")
            continue
        jd = json.loads(jp.read_text(encoding="utf-8"))
        jrows = {x["file"]: x for x in jd["biosr4_val_rows"]}
        dbrows = {m["sample_name"]: m for m in conn.execute(
            "SELECT sample_name, model_psnr, model_ssim, model_nrmse FROM sim_metrics "
            "WHERE run_id=? AND eval_split='biosr4_val'", (rid,)
        ).fetchall()}
        ok = len(jrows) == len(dbrows) == 34
        max_dp = 0.0
        for fname, jr in jrows.items():
            dbr = dbrows.get(fname)
            if dbr is None:
                ok = False
                continue
            max_dp = max(max_dp, abs(float(jr["psnr"]) - float(dbr["model_psnr"])))
        er = [jr["psnr"] for fn, jr in jrows.items() if fn.startswith("ER_")]
        er_mean = float(np.mean(er))
        er_by_run[rid] = er_mean
        hp = (jd.get("z_mod"), jd.get("wiener_w"), jd.get("cutoff_hr"))
        print(f"  run={rid:3d} {tag:52s} n={len(jrows)} ok={ok} max_dPSNR={max_dp:.1e} "
              f"ER={er_mean:.3f} hp(z,w,c)={hp}")

    er_vals = list(er_by_run.values())
    print(f"\n  ER PSNR range across 145-149: {min(er_vals):.3f} ~ {max(er_vals):.3f} dB "
          f"(report claims 26.56-26.77, in-range={all(26.5 <= v <= 26.8 for v in er_vals)})")

    # checkpoint metadata
    print("\n-- checkpoint metadata (training_args hp + hashes) --")
    import torch
    for r in runs:
        rel = r["ckpt_path"]
        ckpt = ROOT / rel
        if not ckpt.exists():
            print(f"  {r['model_name']}: checkpoint MISSING")
            continue
        ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        ta = ck.get("training_args", {})
        init = ck.get("initial_sha256", "")
        batches = ck.get("batches_sha256", "")
        print(f"  {r['model_name'][:52]:52s} z={ta.get('z_mod')} w={ta.get('wiener_w')} "
              f"c={ta.get('cutoff_hr')} init={init[:12]} batch={batches[:12]}")
    conn.close()


def audit2():
    print("\n" + "=" * 72)
    print("AUDIT 2: c28_p0_2_mechanism.json LOSO (G2)")
    print("=" * 72)
    jd = json.loads((OUT / "c28_p0_2_mechanism.json").read_text(encoding="utf-8"))
    print(f"  g2_pass = {jd['g2_pass']}")
    n_single = len(jd["top_single"])
    n_pair = len(jd["top_pair"])
    n_fields = len(jd["fields"])
    n_feats = len([k for k in jd["fields"][0] if k not in ("file", "struct", "dpsnr")])
    print(f"  n_fields={n_fields}  n_features={n_feats}  top_single={n_single}  top_pair={n_pair}")
    print("\n  top-5 single:")
    for r in jd["top_single"][:5]:
        print(f"    {r['features'][0]:16s} acc34={r['sign_acc_34']:.3f} rho={r['spearman_rho']:+.3f} "
              f"LOSO_acc={r['loso_sign_acc_34']:.3f} LOSO_4match={r['loso_all_4_structs_sign_match']}")
    print("  top-5 pair:")
    for r in jd["top_pair"][:5]:
        print(f"    {str(r['features']):36s} acc34={r['sign_acc_34']:.3f} rho={r['spearman_rho']:+.3f} "
              f"LOSO_acc={r['loso_sign_acc_34']:.3f} LOSO_4match={r['loso_all_4_structs_sign_match']}")
    # verify none pass
    all_pass = [r for r in (jd["top_single"] + jd["top_pair"]) if r["loso_all_4_structs_sign_match"]]
    any_80 = [r for r in (jd["top_single"] + jd["top_pair"]) if r["sign_acc_34"] >= 0.80]
    print(f"\n  LOSO_4match=True count = {len(all_pass)}  (expect 0)")
    print(f"  acc34>=0.80 count = {len(any_80)}")
    # Check whether the number of single/pair features matches 14/91
    print(f"  n_feats={n_feats} (expect 14); pair combos C(14,2)=91 (top_pair listed {n_pair})")


def audit3():
    print("\n" + "=" * 72)
    print("AUDIT 3: c28_p0_3_ext_2x2.json BioTISR 44 eq=OFF")
    print("=" * 72)
    jd = json.loads((OUT / "c28_p0_3_ext_2x2.json").read_text(encoding="utf-8"))
    for k in sorted(jd.keys()):
        v = jd[k]
        print(f"  {k:46s} All54={v['all_54']:.3f} Hold44={v['holdout_44']:.3f} Dev10={v['dev_10']:.3f}")
    eq_r140 = jd.get("EqFullStem_r140__eq=ON__gate=ON", {})
    eq_r140_off = jd.get("EqFullStem_r140__eq=OFF__gate=ON", {})
    eq_r140_offoff = jd.get("EqFullStem_r140__eq=OFF__gate=OFF", {})
    d_eq = eq_r140_off.get("holdout_44", 0) - eq_r140.get("holdout_44", 0)
    print(f"\n  EqFullStem r140: eq=ON->OFF (gate=ON) Hold44 delta = {d_eq:+.2f} dB (expect +5.21)")
    print(f"  EqFullStem r140: eq=OFF gate=OFF Hold44 = {eq_r140_offoff.get('holdout_44', 0):.3f} dB (expect 27.751)")


def audit4():
    print("\n" + "=" * 72)
    print("AUDIT 4: c28_p1_causal_stress.json C24-4 + val_stress")
    print("=" * 72)
    jd = json.loads((OUT / "c28_p1_causal_stress.json").read_text(encoding="utf-8"))
    print("  C24-4:")
    for k, v in jd["c24_4"].items():
        print(f"    {k:18s} FamA={v['fam_a_hits']}/{v['fam_a_total']} (margin={v['fam_a_mean_margin']:+.5f}) "
              f"FamB1={v['fam_b1_hits']}/{v['fam_b1_total']}")
    print("  val_stress (EqFullStem 3seed vs SIM_Demod 3seed):")
    for sp, v in jd["val_stress"].items():
        print(f"    {sp:18s} Eq={v['eq_fullstem_3seed_psnr']:.3f} SD={v['sim_demod_rcan_3seed_psnr']:.3f} "
              f"delta={v['delta_eq_minus_sd']:+.3f}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("1", "all"):
        audit1()
    if which in ("2", "all"):
        audit2()
    if which in ("3", "all"):
        audit3()
    if which in ("4", "all"):
        audit4()
