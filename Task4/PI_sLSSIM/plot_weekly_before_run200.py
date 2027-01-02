"""Rebuild only inserted image blocks from the immutable weekly Markdown."""
import json
from pathlib import Path
import sqlite3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plot_weekly_1221_0103_oe import frame, grouped, points, note, zero, interval, BLUE, MW, PURPLE, GRAY

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "output/Task4/PI_sLSSIM"
A = B / "archive_records"
OUT = B / "weekly_before_run200"
OUT.mkdir(exist_ok=True)
REPORT = ROOT / "report"
BASE = REPORT / "2026-12-25_weekly_report_1221_1227"
source = BASE.with_name(BASE.name+"_before_run200.md").read_bytes()
nl = b"\r\n" if b"\r\n" in source else b"\n"
blocks = {}
db = sqlite3.connect((ROOT/"db/sim_experiments.db").as_uri()+"?mode=ro", uri=True)


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def scores(run, prefix="", metric=0):
    rows = db.execute("select sample_name,model_psnr,model_ssim from sim_metrics where run_id=? and eval_split in ('val','biosr4_val') order by sample_name",(run,)).fetchall()
    assert len(rows) in (16,34)
    return np.mean([row[1+metric] for row in rows if row[0].startswith(prefix)])


def save(fig, stem, anchor=None, indent="   "):
    path = OUT / (stem+"_comparison.png")
    try:
        fig.tight_layout()
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        for ax in fig.axes:
            for text in ax.texts:
                box=text.get_window_extent(renderer)
                assert ax.bbox.contains(*box.min) and ax.bbox.contains(*box.max),stem
                if ax.get_legend():
                    assert not box.overlaps(ax.get_legend().get_window_extent(renderer)),stem
        fig.savefig(path,dpi=200,bbox_inches="tight")
    finally:
        plt.close(fig)
    if anchor:
        alt=" / ".join(ax.get_label()[4:] for ax in fig.axes)
        md=f"{indent}![{alt}](../{path.relative_to(ROOT).as_posix()})"
        blocks.setdefault(anchor,[]).append(md.encode()+nl*2)
    print(path.name)


def group(ax,title,labels,series,leg,ylabel,fmt=".3f"):
    note(ax,title)
    grouped(ax,labels,series,leg,ylabel,fmt)


def weekly():
    supp=load(B/"weekly_report_1225/weekly_report_suppl_summary.json")
    diag=A/"diagnostics"
    f,a,b=frame("Phase averaging on BioSR","Grating orientation")
    seeds=["Seed 42","Seed 123","Seed 2026"]
    values=[[scores(i) for i in ids] for ids in [(17,94,100),(122,123,124)]]
    assert np.allclose(np.mean(values,1),[30.930,30.910],atol=.0005)
    group(a,"16 fields, database means over three seeds",["Full9","DC3"],[np.mean(values,1)],["Recomputed"],"PSNR (dB)")
    group(b,"24 pairs, original weekly table",["Full9","DFCAN-1x","FullStem","EqFullStem"],
          np.array([[12,6,4],[11,4,21],[24]*3,[24]*3]).T,seeds,"Correct assignments","d")
    save(f,"01_phase","   ![零宽场")
    f,a,b=frame("BioSR validation","BioSR validation")
    runs=[[136,152,153],[137,154,155],[138,141,142],[139,156,157],[140,143,144]]
    models=["Full9","DFCAN-1x","Two-stage","FullStem","EqFullStem"]
    for m,ax in enumerate((a,b)):
        points(ax,models,[np.mean([scores(i,metric=m) for i in ids]) for ids in runs],
               ["PSNR (dB)","SSIM"][m],"34 fields, three seeds",fmt=[".3f",".4f"][m])
    save(f,"02_biosr","   - **光学物理指标")
    optical=list(supp["part_d_optical_metrics"].values())
    names=["All (34)","CCPs (8)","MTs (8)"]
    for idx,keys,titles in [(3,["rse","rsp"],["SQUIRREL RSE","SQUIRREL RSP"]),
                            (4,["frc_sr_022_034","fwhm_px"],["Band correlation","FWHM (pixels)"])]:
        f,a,b=frame(*titles)
        for ax,k,label in zip((a,b),keys,titles):
            vals=[[v[st][k] for st in ("ALL","CCPs","Microtubules")] for v in optical]
            group(ax,"Seed 42"+(", 0.22–0.34 cycles/HR pixel" if k.startswith("frc") else ""),
                  names,vals,["Full9","Two-stage","EqFullStem"],label,".3f" if k=="fwhm_px" else ".4f")
            if k.startswith("frc"):
                ax.set_ylim(-.115,.82)
                zero(ax)
        save(f,f"{idx:02}_optics","   ![BioSR-4")
    f,a,b=frame("Two-stage parameter sensitivity","Leave-one-structure-out prediction")
    delta=[scores(140,"ER")-scores(i,"ER") for i in range(145,150)]
    points(a,["z = 0.20","z = 0.50","w = 0.05","w = 0.50","Cutoff\n0.21"],delta,
           "ΔPSNR (dB)","ER, EqFullStem − two-stage, seed 42",colors=BLUE,fmt="+.2f")
    a.set_ylim(-.3,max(delta)*1.2)
    mech=load(diag/"c28_p0_2_mechanism.json")
    assert not mech["g2_pass"]
    group(b,"Top archived candidates, 0/14 and 0/91 passed",["One variable","Two variables"],
          [[100*mech[k][0][m] for k in ("top_single","top_pair")] for m in ("sign_acc_34","loso_sign_acc_34")],
          ["In sample","Held-out structure"],"Sign agreement (%)",".1f")
    save(f,"05_scan","   - **微管与低")
    f,a,b=frame("EqFullStem under stress","EqFullStem under stress")
    f.set_size_inches(14,4.4)
    stress=list(supp["part_b_mt_lowsnr_rootcause"].values())
    for ax,metric in [(a,"psnr"),(b,"ssim")]:
        group(ax,"Seed 42, frozen weights",["Native","Gate off","Eq. off","Both off"],
              [[r[k][metric] for k in ("eq=ON_gate=ON","eq=ON_gate=OFF","eq=OFF_gate=ON","eq=OFF_gate=OFF")] for r in stress],
              ["MTs (8)","Low SNR (16)","Very low SNR (16)"],"PSNR (dB)" if metric=="psnr" else "SSIM",".2f" if metric=="psnr" else ".3f")
    save(f,"06_switch","   数据把两个场景")
    f,a,b=frame("Directional intensity spread","BioTISR structural check")
    spread=load(diag/"c28_biotisr_dirspread.json")
    points(a,["BioSR MTs","BioTISR MTs"],[spread["biosr4_ref_dir_spread_mean"]["Microtubules"],spread["dir_spread_mean"]["mean"]],
           "Mean directional spread","8 and 54 fields",colors=[BLUE,MW])
    ext=load(B/"c34_oe_blockers/c34_external_biotisr_scale_inv.json")["rows"]
    sets=[ext["EqFullStem_"+k] for k in ("Native","DualOFF")]
    assert all(len(r)==54 for r in sets)
    group(b,"54 fields, separate audit of Table 3",["Pearson r","Foreground r","HF15"],
          [[np.mean([row[k] for row in r]) for k in ("pearson_r","fg_pearson_r","hf_band_corr")] for r in sets],
          ["Native","Both off"],"Correlation",".4f")
    save(f,"07_external","   ![BioTISR")
    f,a,b=frame("Wiener inputs under stress","Conventional and learned inputs")
    arms=[[load(B/f"c31_results/c31_multi_wiener_s{i}.json") for i in (42,123,2026)],
          [load(B/"c31_results/c31_multi_wiener_dc_anchor_s42.json")]]
    group(a,"Frozen evaluation, 16 fields per condition",["Low SNR","Very low SNR","Scattering","Aberration"],
          [[np.mean([r["val_stress_summary"][k]["psnr"] for r in arm]) for k in ("snr_low","snr_very_low","mie_scattering","zernike_aberration")] for arm in arms],
          ["MW (3 seeds)","DC anchor (seed 42)"],"PSNR (dB)",".2f")
    points(b,["Full9","Two-stage","MW","DC anchor"],[scores(i) for i in [136,138,162,165]],"PSNR (dB)","BioSR, 34 fields, seed 42")
    save(f,"08_mw","![C31 四结构","")
    f,a,b=frame("Frontend retraining","Gate threshold sensitivity")
    points(a,["FullStem","No HF","No env.","No gate","WF +\nRCAN","SIM +\nRCAN","DFCAN"],[scores(i) for i in (125,128,129,131,132,133,134)],"PSNR (dB)","16 fields, seed 42",fmt=".2f")
    scan=load(diag/"c26_p1_probes.json")["threshold_scan"]
    group(b,"FullStem, lower threshold",list(scan),[[v[k] for v in scan.values()] for k in ("ccp_psnr","mt_psnr")],["CCPs","MTs"],"PSNR (dB)",".2f")
    blocks["### 附表"]=[b"![Classical SIM demodulation and widefield controls](../output/Task4/PI_sLSSIM/audit_c24_3_demod/c24_3_classical_demod_comparison.png)"+nl*2]
    save(f,"09_controls","### 附表","")
    f,a,b=frame("BioSR sample allocation","Synthetic grating controls")
    group(a,"Cell-level split",["CCPs","ER","F-actin","MTs"],[[138,174,129,141],[8,10,8,8]],["Training pairs","Validation fields"],"Sample count","d")
    hits=load(diag/"c28_p1_causal_stress.json")["c24_4"]
    group(b,"24 pairs per family",["FullStem\n42","EqFullStem\n42","EqFullStem\n123","EqFullStem\n2026"],
          [[v[k] for v in hits.values()] for k in ("fam_a_hits","fam_b1_hits")],["Orientation","Double filaments"],"Correct assignments","d")
    save(f,"10_controls","### 附表","")
    out=source
    for marker,items in blocks.items():
        token=marker.encode()
        assert out.count(token)==1,marker
        out=out.replace(token,b"".join(items)+token)
    check=out
    for items in blocks.values():
        for block in items:
            check=check.replace(block,b"")
    assert check==source
    BASE.with_suffix(".md").write_bytes(out)
    db.close()


if __name__=="__main__":
    weekly()
