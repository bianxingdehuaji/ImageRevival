"""C25-2 Confirmatory Statistics, LOFO Analysis & Stitched Comparison Figure."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "c25_2_confirmatory"


def find_results_dir() -> Path:
    for cand in (PROJECT_ROOT / "c25_2_results", Path(tempfile.gettempdir()) / "c25_2_results"):
        if cand.exists() and any(cand.glob("*.json")):
            return cand
    raise FileNotFoundError("Cannot locate c25_2_results directory")


def load_val_by_run(db: sqlite3.Connection, run_id: int) -> dict[str, tuple[float, float]]:
    rows = db.execute(
        "SELECT sample_name, model_psnr, model_ssim FROM sim_metrics WHERE run_id=? AND eval_split='val' ORDER BY sample_name",
        (run_id,),
    ).fetchall()
    assert len(rows) == 16, f"run {run_id} has {len(rows)} val rows"
    return {r[0]: (float(r[1]), float(r[2])) for r in rows}


def bootstrap_ci(diffs_16: np.ndarray, seed: int = 2502, n_boot: int = 10000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(diffs_16), size=(n_boot, len(diffs_16)))
    means = diffs_16[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def main():
    res_dir = find_results_dir()
    print("RESULTS_DIR", res_dir)
    db = sqlite3.connect((PROJECT_ROOT / "db/sim_experiments.db").as_uri() + "?mode=ro", uri=True)

    # 1. Verify SHA256 for all C25 runs (125..131)
    print("\n=== NEW RUNS SHA256 & DB METADATA ===")
    for rid in range(125, 132):
        row = db.execute(
            "SELECT model_name, scale, lr, epochs, ckpt_path FROM sim_runs WHERE run_id=?", (rid,)
        ).fetchone()
        p = PROJECT_ROOT / row[4]
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        print(f"Run {rid} | {row[0]} | scale={row[1]} lr={row[2]} ep={row[3]} | sha256={h[:16]}... | {row[4]}")

    # 2. 3-Seed Paired Statistics: C25 (125,126,127) vs Full9 (17,94,100) vs DC3 (122,123,124)
    c25_ids = [125, 126, 127]
    f9_ids = [17, 94, 100]
    dc3_ids = [122, 123, 124]
    samples = sorted(load_val_by_run(db, 125).keys())
    ccp_mask = np.array([s.startswith("CCPs") for s in samples])
    mt_mask = np.array([s.startswith("Microtubules") for s in samples])

    def mat(ids):
        arr = np.zeros((3, 16, 2), dtype=np.float64)
        for i, rid in enumerate(ids):
            d = load_val_by_run(db, rid)
            for j, s in enumerate(samples):
                arr[i, j, 0], arr[i, j, 1] = d[s]
        return arr

    m_c25, m_f9, m_dc3 = mat(c25_ids), mat(f9_ids), mat(dc3_ids)

    print("\n=== 3-SEED PAIRED STATS (BioSR val, 16 fields, 10000x field-cluster bootstrap) ===")
    for name, ref in [("C25 - Full9", m_f9), ("C25 - DC3", m_dc3)]:
        diff = m_c25 - ref  # [3, 16, 2]
        by_seed_all = diff[:, :, 0].mean(axis=1)
        by_seed_ccp = diff[:, ccp_mask, 0].mean(axis=1)
        by_seed_mt = diff[:, mt_mask, 0].mean(axis=1)
        field_mean_psnr = diff[:, :, 0].mean(axis=0)  # [16]
        field_mean_ssim = diff[:, :, 1].mean(axis=0)  # [16]
        ci_all = bootstrap_ci(field_mean_psnr)
        ci_ccp = bootstrap_ci(field_mean_psnr[ccp_mask])
        ci_mt = bootstrap_ci(field_mean_psnr[mt_mask])
        ci_ssim = bootstrap_ci(field_mean_ssim)
        print(
            f"{name}: ALL ΔPSNR={field_mean_psnr.mean():+.4f} CI=[{ci_all[0]:+.4f}, {ci_all[1]:+.4f}] "
            f"(seeds: {np.round(by_seed_all,4).tolist()}, wins={int((field_mean_psnr>0).sum())}/16)"
        )
        print(
            f"  CCP ΔPSNR={field_mean_psnr[ccp_mask].mean():+.4f} CI=[{ci_ccp[0]:+.4f}, {ci_ccp[1]:+.4f}] "
            f"(seeds: {np.round(by_seed_ccp,4).tolist()}, wins={int((field_mean_psnr[ccp_mask]>0).sum())}/8)"
        )
        print(
            f"  MT  ΔPSNR={field_mean_psnr[mt_mask].mean():+.4f} CI=[{ci_mt[0]:+.4f}, {ci_mt[1]:+.4f}] "
            f"(seeds: {np.round(by_seed_mt,4).tolist()}, wins={int((field_mean_psnr[mt_mask]>0).sum())}/8)"
        )
        print(f"  ALL ΔSSIM={field_mean_ssim.mean():+.5f} CI=[{ci_ssim[0]:+.5f}, {ci_ssim[1]:+.5f}]")

    # 3. Leave-One-Field-Out (LOFO) on Microtubules (Cell_048 & Cell_054 focus)
    s0 = json.loads((res_dir / "stage0_run125.json").read_text(encoding="utf-8"))
    s123 = json.loads((res_dir / "c25_2_demod_gated_s123.json").read_text(encoding="utf-8"))
    s2026 = json.loads((res_dir / "c25_2_demod_gated_s2026.json").read_text(encoding="utf-8"))

    print("\n=== MICROTUBULES 3-SEED PER-FIELD HITS / <=6px / FP & LOFO ===")
    mt_samples = [s for s in samples if s.startswith("Microtubules")]
    field_hits = {}
    for ms in mt_samples:
        h_list, l6_list, fp_list = [], [], []
        for obj in (s0, s123, s2026):
            row = next(r for r in obj["val"]["per_sample"] if r["sample"] == ms)
            h_list.append(row["mt_hits"])
            l6_list.append(row["mt_hits_le6"])
            fp_list.append(row["mt_fp"])
        idx = samples.index(ms)
        d_psnr = float((m_c25[:, idx, 0] - m_f9[:, idx, 0]).mean())
        field_hits[ms] = (sum(h_list), sum(l6_list), sum(fp_list), d_psnr)
        print(f"  {ms:30s} | ΔPSNR(3s)={d_psnr:+.3f} | hits(3s)={h_list} sum={sum(h_list):3d} | <=6px={l6_list} sum={sum(l6_list):2d} | FP={fp_list} sum={sum(fp_list):2d}")

    tot_l6 = sum(v[1] for v in field_hits.values())
    tot_fp = sum(v[2] for v in field_hits.values())
    excl_48_54_l6 = sum(v[1] for k, v in field_hits.items() if "048" not in k and "054" not in k)
    excl_48_54_fp = sum(v[2] for k, v in field_hits.items() if "048" not in k and "054" not in k)
    mt_d_no48 = np.mean([v[3] for k, v in field_hits.items() if "048" not in k])
    print(f"  LOFO Summary: total <=6px (3 seeds)={tot_l6}, excl Cell_048&054={excl_48_54_l6}; total FP={tot_fp}, excl Cell_048&054={excl_48_54_fp}; MT ΔPSNR excl Cell_048={mt_d_no48:+.4f} dB")

    # 4. Stage 2 Retrained Ablations (seed=42) full summary
    print("\n=== STAGE 2 RETRAINED ABLATIONS (seed=42, SAME HR PIPELINE) ===")
    ab_files = [
        ("FullStem_r125", "stage0_run125.json"),
        ("NoGate_r131", "c25_2_ablate_no_gate_s42.json"),
        ("NoEnv_r129", "c25_2_ablate_no_env_s42.json"),
        ("NoHF_r128", "c25_2_ablate_no_hf_s42.json"),
        ("DC3_HR_r130", "c25_2_ctrl_dc3_hr_s42.json"),
    ]
    ab_data = {}
    for label, fn in ab_files:
        obj = json.loads((res_dir / fn).read_text(encoding="utf-8"))
        ab_data[label] = obj
        v = obj["val"]
        ca = obj["causal"]["FamilyA_OOB__blind_default__med_900ph"]
        cb = obj["causal"]["FamilyB1_SubDiff__blind_default__med_900ph"]
        e_def = obj["external_54"]["default_biosr_prior"]
        e_q = obj["external_54"]["external_Q_dev"]
        print(
            f"  {label:14s} | val={v['all_psnr']:.4f} (CCP={v['ccp_psnr']:.4f}, MT={v['mt_psnr']:.4f}) SSIM={v['all_ssim']:.4f} "
            f"| MT_hits={v['mt_hits']}(<=6px:{v['mt_hits_le6']},FP:{v['mt_fp']}) "
            f"| FamA_900={ca['pair_count']}({ca['margin_mean']:+.4f}) FamB1_900={cb['resolved_20pct']}({cb['margin_mean']:+.4f}) "
            f"| Ext54(def/Q)={e_def['psnr_mean']:.3f}/{e_q['psnr_mean']:.3f} gate={e_def['gate_open_pct']:.0f}%/{e_q['gate_open_pct']:.0f}%"
        )

    # 5. Stitched 3-panel comparison figure
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))

    # Panel A: 3-Seed BioSR val PSNR (Full9 vs DC3 vs C25-2)
    x = np.arange(3)
    w = 0.25
    for i, (lab, arr, col) in enumerate([
        ("Full9 (17/94/100)", m_f9[:, :, 0], "#7f7f7f"),
        ("DC3 (122/123/124)", m_dc3[:, :, 0], "#ff7f0e"),
        ("C25-2 Stem (125/126/127)", m_c25[:, :, 0], "#1f77b4"),
    ]):
        vals = [arr.mean(), arr[:, ccp_mask].mean(), arr[:, mt_mask].mean()]
        stds = [arr.mean(1).std(), arr[:, ccp_mask].mean(1).std(), arr[:, mt_mask].mean(1).std()]
        axes[0].bar(x + (i - 1) * w, vals, width=w, yerr=stds, capsize=3, label=lab, color=col)
    axes[0].set_xticks(x, ["All Val (16)", "CCPs (8)", "Microtubules (8)"])
    axes[0].set_ylim(27.0, 36.5)
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].set_title("C25-2a: 3-Seed Reproducibility (Mean ± Seed SD)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7.5)

    # Panel B: Stage 2 Retrained Component Ablation (seed=42, same HR pipeline)
    ab_labels = ["Full9\n(r17)", "DC3_HR\n(r130)", "No-HF\n(r128)", "No-Env\n(r129)", "No-Gate\n(r131)", "FullStem\n(r125)"]
    ab_all = [m_f9[0, :, 0].mean()] + [ab_data[k]["val"]["all_psnr"] for k in ("DC3_HR_r130", "NoHF_r128", "NoEnv_r129", "NoGate_r131", "FullStem_r125")]
    ab_ccp = [m_f9[0, ccp_mask, 0].mean()] + [ab_data[k]["val"]["ccp_psnr"] for k in ("DC3_HR_r130", "NoHF_r128", "NoEnv_r129", "NoGate_r131", "FullStem_r125")]
    x2 = np.arange(len(ab_labels))
    axes[1].bar(x2 - 0.18, ab_all, width=0.35, label="All Val (16)", color="#1f77b4")
    axes[1].bar(x2 + 0.18, ab_ccp, width=0.35, label="CCPs (8)", color="#2ca02c")
    axes[1].set_xticks(x2, ab_labels, fontsize=8)
    axes[1].set_ylim(30.0, 36.2)
    axes[1].set_ylabel("PSNR (dB)")
    axes[1].set_title("C25-2b: Same-Pipeline Retrained Ablations (s42)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=7.5)

    # Panel C: External BioTISR 54 dedup PSNR (showing gate safety vs ungated collapse)
    e_labels = ["Full9\n(r17)", "DC3_HR\n(r130)", "No-Gate\n(r131)", "FullStem\n(r125)", "FullStem\n(r126)", "FullStem\n(r127)"]
    e_def_v = [
        s0["run17_external_54"]["psnr_mean"],
        ab_data["DC3_HR_r130"]["external_54"]["default_biosr_prior"]["psnr_mean"],
        ab_data["NoGate_r131"]["external_54"]["default_biosr_prior"]["psnr_mean"],
        s0["external_54"]["default_biosr_prior"]["psnr_mean"],
        s123["external_54"]["default_biosr_prior"]["psnr_mean"],
        s2026["external_54"]["default_biosr_prior"]["psnr_mean"],
    ]
    e_q_v = [
        s0["run17_external_54"]["psnr_mean"],
        ab_data["DC3_HR_r130"]["external_54"]["external_Q_dev"]["psnr_mean"],
        ab_data["NoGate_r131"]["external_54"]["external_Q_dev"]["psnr_mean"],
        s0["external_54"]["external_Q_dev"]["psnr_mean"],
        s123["external_54"]["external_Q_dev"]["psnr_mean"],
        s2026["external_54"]["external_Q_dev"]["psnr_mean"],
    ]
    x3 = np.arange(len(e_labels))
    axes[2].bar(x3 - 0.18, e_def_v, width=0.35, label="Default BioSR Prior", color="#9467bd")
    axes[2].bar(x3 + 0.18, e_q_v, width=0.35, label="External Dev Q", color="#d62728")
    axes[2].set_xticks(x3, e_labels, fontsize=8)
    axes[2].set_ylim(15.2, 16.5)
    axes[2].set_ylabel("BioTISR 54-Field PSNR (dB)")
    axes[2].set_title("C25-2c: External 54 Fields (Gate Prevents Collapse)")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(fontsize=7.5)

    fig.tight_layout()
    fig_path = OUT_DIR / "c25_2_confirmatory_comparison.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print("\nFIGURE", fig_path.relative_to(PROJECT_ROOT).as_posix())


if __name__ == "__main__":
    main()
