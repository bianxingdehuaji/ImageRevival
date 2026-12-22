"""C24 unified report table generator: compiles JSON outputs of C24-1..5 into
tracked Markdown field/scenario appendix (log/2026-12-22_Task4_C24_fields.md).
"""
from pathlib import Path
import argparse
import json
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--temp-dir", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--out-md", type=Path, default=PROJECT_ROOT / "log" / "2026-12-22_Task4_C24_fields.md")
    args = parser.parse_args()

    tmp = args.temp_dir
    c1 = json.loads((tmp / "C24_1_raw_physics.json").read_text(encoding="utf-8"))
    c3 = json.loads((tmp / "C24_3_demod.json").read_text(encoding="utf-8"))
    c4_hi = json.loads((tmp / "C24_4_causal.json").read_text(encoding="utf-8"))
    c4_sub = json.loads((tmp / "C24_4_causal_subdiff.json").read_text(encoding="utf-8"))

    lines = [
        "# C24 · BioSR 逐视野与因果仿真逐场景完整数据表\n",
        "2026-12-22 · 关联主报告 [2026-12-22_Task4_C24.md](2026-12-22_Task4_C24.md) · 实验协议 [2026-12-22_Task4_C24_protocol.md](2026-12-22_Task4_C24_protocol.md)\n",
        "## 1. C24-1 BioSR `val` (`level_04`, 16 视野) 原始物理量与噪声代理明细\n",
        "| 视野 | 底座 p05 (ADU) | 峰值 max (ADU) | 原始方向极差 (%) | 扣底座方向极差 (%) | 组内漂白 (%) | 相位净信号占比 (%) | AC RMS SNR | 前景净调制度代理 (%) | DC 载频泄漏中位 (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in c1["val_rows"]:
        leak_med = 100.0 * sorted(r["dc_carrier_leak_ratio"])[1]
        lines.append(
            f"| {r['name']} | {r['p05']:.1f} | {r['vmax']:.1f} | {100*r['dir_spread_raw']:.2f} "
            f"| {100*r['dir_spread_net']:.2f} | {100*r['intra_drop']:+.2f} | {100*r['ac_signal_share']:.2f} "
            f"| {r['ac_snr_rms']:.3f} | {100*r['fg_net_mod_proxy']:.2f} | {leak_med:.2f} |"
        )

    lines.extend([
        "\n## 2. C24-3 BioSR `val` (`level_04`, 16 视野) 传统盲解调 vs DC 维纳 vs RCAN 逐视野对比\n",
        "注：PSNR 为相对参考 GT 仿射尺度对齐值（dB）；`Corr_mid` 为 `0.15–0.22` 周期/HR 像素复频谱相关，`Corr_sim` 为 `0.22–0.34` 超分辨扩展带复频谱相关；微管附加 `双峰命中(≤6px命中)/单峰误拆`。\n",
        "| 视野 | WF_Wiener (PSNR / Mid / SIM) | SIM_Demod (PSNR / Mid / SIM) | WrongPhase (Mid / SIM) | RCAN_Full9_s42 (PSNR / Mid / SIM) | RCAN_DC3_s42 (PSNR / Mid / SIM) | 微管命中(≤6px)/误拆 [WF · SIM · Full9 · DC3] |",
        "|---|---|---|---|---|---|---|",
    ])
    for r in c3["val_records"]:
        s = r["scores"]
        wf, sm, wp = s["wf_wiener"], s["sim_demod"], s["sim_wrong_phase"]
        f9, dc = s["rcan_full9_s42"], s["rcan_dc3_s42"]
        mt_col = "—"
        if r["kind"] == "Microtubules":
            mt_col = (
                f"{wf['mt_hits']}({wf['mt_hits_le6']})/{wf['mt_fp']} · "
                f"{sm['mt_hits']}({sm['mt_hits_le6']})/{sm['mt_fp']} · "
                f"{f9['mt_hits']}({f9['mt_hits_le6']})/{f9['mt_fp']} · "
                f"{dc['mt_hits']}({dc['mt_hits_le6']})/{dc['mt_fp']}"
            )
        lines.append(
            f"| {r['cell']} | {wf['psnr_aligned']:.2f} / {wf['band_corr']['mid_15_22']:+.3f} / {wf['band_corr']['sim_22_34']:+.3f} "
            f"| {sm['psnr_aligned']:.2f} / {sm['band_corr']['mid_15_22']:+.3f} / {sm['band_corr']['sim_22_34']:+.3f} "
            f"| {wp['band_corr']['mid_15_22']:+.3f} / {wp['band_corr']['sim_22_34']:+.3f} "
            f"| {f9['psnr_aligned']:.2f} / {f9['band_corr']['mid_15_22']:+.3f} / {f9['band_corr']['sim_22_34']:+.3f} "
            f"| {dc['psnr_aligned']:.2f} / {dc['band_corr']['mid_15_22']:+.3f} / {dc['band_corr']['sim_22_34']:+.3f} | {mt_col} |"
        )

    lines.extend([
        "\n## 3. C24-4 因果“近同 DC、异 AC”成对仿真完整汇总表（每场景 N=24 独立底层物体对）\n",
        "- `FamilyA_OOB_Grating`：空间频率 $f_0 \\in \\{0.235, 0.250, 0.265, 0.280\\}$ 周期/HR 像素（高于宽场圆孔截止频率 $f_c = 0.210$，无噪声宽场 DC 泄漏中位数仅 `0.00199`）；",
        "- `FamilyB1_SubDiff_2.8_4.0px`：零阶总光通量与二阶横截面方差精确匹配的亚衍射单宽丝 vs 双细丝（间距 $2.8–4.0$ HR px，低于瑞利衍射极限）；附加 `20%` 谷深双峰分辨计数；",
        "- `FamilyB2_NearLim_4.5_6.0px`：近衍射极限单宽丝 vs 双细丝对照（间距 $4.5–6.0$ HR px，DC 已具部分四阶矩可分性）。\n",
        "| 场景与退化条件 | 无噪 DC/AC 差比 | 输入盲判 DC / AC | WF_Wiener 配对 (裕度 / 20%谷深) | SIM_Demod 配对 (裕度 / 20%谷深) | Task3 r13 配对 (裕度 / 20%谷深) | Full9 三种子配对 (s42·s123·s2026) | Full9 平均裕度 / 谷深命中 | DC3 三种子配对 (s42·s123·s2026) | Phys r84 配对 (裕度 / 20%谷深) |",
        "|---|---:|---|---|---|---|---|---|---|---|",
    ])

    merged = []
    for k, v in c4_sub.items():
        if k.startswith("FamilyA"):
            merged.append((k, v))
    for k, v in c4_sub.items():
        if k.startswith("FamilyB"):
            merged.append((k.replace("FamilyB_Moment_LinePair", "FamilyB1_SubDiff_2.8_4.0px"), v))
    for k, v in c4_hi.items():
        if k.startswith("FamilyB"):
            merged.append((k.replace("FamilyB_Moment_LinePair", "FamilyB2_NearLim_4.5_6.0px"), v))

    for k, v in merged:
        m = v["methods"]
        has_dip = "resolved_20pct_count" in m["sim_demod"]
        f9_m = (m["full9_s42"]["margin_mean"] + m["full9_s123"]["margin_mean"] + m["full9_s2026"]["margin_mean"]) / 3.0
        if has_dip:
            wf_str = f"{m['wf_wiener']['pair_correct_count']} ({m['wf_wiener']['margin_mean']:+.3f} / {m['wf_wiener']['resolved_20pct_count']})"
            sm_str = f"**{m['sim_demod']['pair_correct_count']} ({m['sim_demod']['margin_mean']:+.3f} / {m['sim_demod']['resolved_20pct_count']})**"
            t3_str = f"{m['task3_r13']['pair_correct_count']} ({m['task3_r13']['margin_mean']:+.3f} / {m['task3_r13']['resolved_20pct_count']})"
            f9_dip = f"{m['full9_s42']['resolved_20pct_count'].split('/')[0]}·{m['full9_s123']['resolved_20pct_count'].split('/')[0]}·{m['full9_s2026']['resolved_20pct_count'].split('/')[0]}/24"
            p84_str = f"{m['phys_r84']['pair_correct_count']} ({m['phys_r84']['margin_mean']:+.3f} / {m['phys_r84']['resolved_20pct_count']})"
        else:
            wf_str = f"{m['wf_wiener']['pair_correct_count']} ({m['wf_wiener']['margin_mean']:+.4f})"
            sm_str = f"**{m['sim_demod']['pair_correct_count']} ({m['sim_demod']['margin_mean']:+.4f})**"
            t3_str = f"{m['task3_r13']['pair_correct_count']} ({m['task3_r13']['margin_mean']:+.4f})"
            f9_dip = "—"
            p84_str = f"{m['phys_r84']['pair_correct_count']} ({m['phys_r84']['margin_mean']:+.4f})"

        lines.append(
            f"| `{k}` | {v['noiseless_dc_to_ac_diff_ratio_med']:.4f} | {v['oracle_input_dc_acc']:.3f} / {v['oracle_input_ac_acc']:.3f} "
            f"| {wf_str} | {sm_str} | {t3_str} "
            f"| {m['full9_s42']['pair_correct_count']}·{m['full9_s123']['pair_correct_count']}·{m['full9_s2026']['pair_correct_count']} "
            f"| {f9_m:+.4f} / {f9_dip} "
            f"| {m['dc3_s42']['pair_correct_count']}·{m['dc3_s123']['pair_correct_count']}·{m['dc3_s2026']['pair_correct_count']} "
            f"| {p84_str} |"
        )

    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("WROTE", args.out_md.relative_to(PROJECT_ROOT).as_posix(), "lines=", len(lines))


if __name__ == "__main__":
    main()
