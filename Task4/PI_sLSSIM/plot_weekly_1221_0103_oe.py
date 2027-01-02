"""Render paired scientific panels and a vector manuscript kit from frozen records."""
from pathlib import Path
import json
import sqlite3
import io
import zipfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "output/Task4/PI_sLSSIM"
A = BASE / "archive_records"
OUT = BASE / "weekly_1221_0103_oe"
REPORT = ROOT / "report"
KIT = REPORT / "OE_weekly_figures_1221_0103.zip"
CAP = REPORT / "2026-12-27_OE_weekly_figure_captions.md"
BLUE, MW, GREEN, RED, GRAY, PURPLE = (
    "#4C72B0", "#DD8452", "#2CA02C", "#D62728", "#7F7F7F", "#9467BD")
plt.rcdefaults()
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
    "axes.labelsize": 9.3, "axes.edgecolor": "black", "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "xtick.labelsize": 8.5, "ytick.labelsize": 9,
})
SEEDS = ["Seed 42", "Seed 123", "Seed 2026"]
SPLITS = ["Validation", "Low SNR", "Very low SNR"]
HF = "Band correlation (0.15–0.30 cycles/pixel)"
HIGH = "Band correlation (0.22–0.34 cycles/pixel)"
SECTIONS = []


def read(p):
    return json.loads((A/p).read_text(encoding="utf8"))


CONDITIONS = {
    "BioSR validation": "16 fields per seed",
    "Adaptive frontend": "Seed 42, 16 fields per condition",
    "Matched orientation": "12 pairs, 900 photons",
    "Microtubule reconstruction": "BioSR, n = 8 and BioTISR, n = 44",
    "Full-frame runtime": "1004 × 1004 pixels, 8 fields",
    "Native carriers": "Method-specific estimates",
    "Shared carriers": "HiFi-derived wave vectors",
    "Selected microtubule fields": "Five post hoc cases",
    "Carrier exchange": "Frozen weights, 16 fields",
    "External microtubules": "44 fields, bands in cycles/HR pixel",
    "Orientation weighting": "60 paired configurations",
}


def frame(left, right):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.95))
    for letter, ax, title in zip("ab", axes, (left, right)):
        ax.set_label(f"({letter}) {title}")
        ax.grid(axis="y", linestyle=":", alpha=.5)
        if title in CONDITIONS:
            note(ax, CONDITIONS[title])
    return fig, *axes


def note(ax, msg):
    ax.set_title(f"{ax.get_label()}\n({msg})", fontsize=9.8, pad=10)


def zero(ax):
    ax.axhline(0., color="black", linestyle="--", linewidth=1., zorder=1)


def ticks(ax, names, ylabel, scale=1.):
    x = np.arange(len(names))*scale
    ax.set_xticks(x, names, fontsize=8.5)
    ax.set_ylabel(ylabel, fontsize=9.3)
    if "Δ" in ylabel:
        zero(ax)
    return x


def annotate(ax, x, y, label, color="black", ci=False):
    up = y >= 0
    ax.annotate(label, (x,y), xytext=(0,(5 if ci else 3)*(1 if up else -1)),
                textcoords="offset points", ha="center", va="bottom" if up else "top",
                fontsize=8.5 if ci else 7.5, fontweight="bold" if ci else "normal",
                color=color)


def grouped(ax, names, series, labels, ylabel, fmt, limits=None):
    x = ticks(ax, names, ylabel, max(1., .46*len(series)))
    for i, (values, lab, color) in enumerate(zip(series, labels, (BLUE,MW,PURPLE))):
        centers = x + .36*(i-(len(series)-1)/2)
        ax.bar(centers, values, width=.36, alpha=.9, color=color, label=lab)
        for pos, val in zip(centers,values):
            annotate(ax,pos,val,format(val,fmt))
    ax.legend(loc="upper center", ncol=len(series), fontsize=8, frameon=False)
    if limits is None:
        low, high = min(0,np.min(series)), np.max(series)
        limits = (low*1.4, high*1.32)
    ax.set_ylim(*limits)


def pair(ax, names, first, second, labels, ylabel, limits=None):
    fmt = ".2f" if "time" in ylabel or "%" in ylabel else ".3f" if "PSNR" in ylabel else ".4f"
    grouped(ax,names,[first,second],labels,ylabel,fmt,limits)


def points(ax, names, values, ylabel, header, colors=None, fmt=".3f", limits=None):
    x = ticks(ax,names,ylabel)
    note(ax,header)
    if colors is None:
        colors = [GREEN if v>0 else RED if v<0 else GRAY for v in values] if "Δ" in ylabel else BLUE
    ax.bar(x, values, width=.55, alpha=.88, color=colors)
    for pos, val in zip(x,values):
        annotate(ax,pos,val,format(val,fmt))
    ax.set_ylim(*(limits or (min(0,min(values))*1.25, max(0,max(values))*1.25)))


def interval(ax, names, items, ylabel, header):
    x = ticks(ax,names,ylabel)
    note(ax,header)
    for i, (v, (lo, hi)) in enumerate(items):
        c = GREEN if lo>0 else RED if hi<0 else GRAY
        ax.errorbar(x[i],v,yerr=[[v-lo],[hi-v]],fmt="o",color=c,elinewidth=2.2,
                    capsize=5,markersize=7,zorder=3)
        label = f"{v:+.3f} dB" if "PSNR" in ylabel else f"{v:+.5f}"
        annotate(ax,x[i],hi if v>=0 else lo,label,c,True)
    low = min(0,min(ci[0] for _,ci in items))
    high = max(0,max(ci[1] for _,ci in items))
    span = high-low
    ax.set_ylim(low-.16*span, high+.16*span)
    ax.set_xlim(-.56,len(items)-.44)


def save(fig, stem, caption):
    name = stem + "_comparison"
    path = OUT / (name + ".png")
    pdf = io.BytesIO()
    try:
        fig.tight_layout()
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            for bar in ax.patches:
                assert ax.get_ylim()[0] <= bar.get_height() <= ax.get_ylim()[1], stem
            legend = ax.get_legend()
            for label in ax.texts:
                bounds = label.get_window_extent(renderer)
                assert ax.bbox.contains(*bounds.min) and ax.bbox.contains(*bounds.max), stem
                if legend:
                    assert not legend.get_window_extent(renderer).overlaps(bounds), stem
        fig.savefig(pdf, format="pdf", bbox_inches="tight",
                    metadata={"Title": caption.split(". ")[0], "CreationDate": None})
        fig.savefig(path, dpi=200, bbox_inches="tight")
    finally:
        plt.close(fig)
    SECTIONS.append((name, caption, pdf.getvalue(), path))
    print(stem, flush=True)


def calibration():
    values = read("c34_review/summary.json")["calibration"]
    fig, axes = plt.subplots(2,3,figsize=(11.8,6.8),sharey=True)
    fig.suptitle("Sensitivity to illumination calibration at 900 photons",fontsize=12.8,y=.99)
    suites = [("same_orient_phase_shift","Matched orientation"),
              ("off_axis_angle","Off-axis gratings"),("phase_order_corrupted","Phase-order control")]
    for col,(suite,title) in enumerate(suites):
        for row,(xs,label) in enumerate([([0,.25,.5,1,3,5],"Angular error (°)"),
                                         ([0,.5,1,2],"Radial error (%)")]):
            ax = axes[row,col]
            ax.set_label(f"({chr(97+3*row+col)}) {title}")
            note(ax,"12 pairs, 3 seeds")
            for name,style,marker in [("MW","b--","s"),("Aniso","r-","o")]:
                ys = []
                for x in xs:
                    unit = "radial_percent" if row and x else "angle_deg" if 0<x<1 else "deg"
                    ys.append(values[f"{suite}_{name}_{unit}_{x}"]["by_seed"])
                ys = np.array(ys)
                mean = ys.mean(1)
                ax.errorbar(xs,mean,yerr=[mean-ys.min(1),ys.max(1)-mean],fmt=style,
                            marker=marker,ms=4,lw=1.3,capsize=3,label=name)
            ax.set_xticks(xs if row else [0,.5,1,3,5])
            ax.set_xlabel(label,fontsize=8)
            ax.set_ylim(-.045,.36)
            zero(ax)
            ax.grid(True,alpha=.3)
            ax.legend(loc="upper right",fontsize=7.5)
            if not col:
                ax.set_ylabel("Difference-image cosine",fontsize=8)
    save(fig,"15_calibration","Illumination calibration sensitivity. Points average three seeds and both perturbation signs where applicable. Whiskers span the seed means and are not confidence intervals. Each test uses 12 matched pairs at 900 photons.")


def current():
    db=sqlite3.connect((ROOT/"db/sim_experiments.db").as_uri()+"?mode=ro",uri=True)
    def scores(i):
        r=db.execute("select sample_name,model_psnr from sim_metrics where run_id=? and eval_split='val' order by sample_name",(i,)).fetchall()
        assert len(r)==16
        return dict(r)
    refs=[scores(i) for i in [17,94,100,122,123,124]]
    db.close()
    assert all(list(r)==list(refs[0]) for r in refs)
    p=np.array([list(r.values()) for r in refs]).reshape(2,3,16).mean(2)
    assert np.allclose(p.mean(1),[30.930,30.910],atol=.0005)
    f,a,b=frame("BioSR validation", "Grating discrimination")
    x=ticks(a,SEEDS+["Mean"],"PSNR (dB)")
    for i,(vals,lab,c) in enumerate(zip(p,["Full9","DC3"],[BLUE,MW])):
        for j,v in enumerate([*vals,vals.mean()]):
            a.plot(j,v,"os"[i],ms=6,color=c,label=lab if not j else None)
            above = v>=p[1-i,j] if j<3 else v>=p[1-i].mean()
            a.annotate(f"{v:.3f}",(j,v),xytext=(0,6 if above else -6),
                       textcoords="offset points",va="bottom" if above else "top",
                       ha="center",fontsize=8,color=c)
    a.legend(loc="upper center",ncol=2,frameon=False,fontsize=8)
    a.set(xlim=(-.45,3.45),ylim=(30.79,31.11))
    hits=[read(f"c33/grating_match1_blind1_rep{i}.json")["hits"] for i in range(3)]
    assert all(h[str(r)]==24 for h in hits for r in (139,156,157,140,143,144))
    data = [[h[str(j)] for h in hits] for j in (136,152,153,139,140)]
    note(b,"24 matched pairs per noise realization")
    grouped(b,["Full9\nSeed 42","Full9\nSeed 123","Full9\nSeed 2026","FullStem\nAll seeds","EqFullStem\nAll seeds"],
            np.array(data).T,["Draw 1","Draw 2","Draw 3"],"Correct assignments","d",(0,31))
    save(f,"01_phase","Validation fidelity and grating discrimination. (a) Mean peak signal-to-noise ratio (PSNR) over 16 BioSR fields for nine frames (Full9) and three orientation-wise means (DC3). (b) Separately trained four-structure models evaluated on 24 DC-matched grating pairs with blind carrier estimation. FullStem and EqFullStem each scored 24/24 for all three seeds in each draw. Noise draws reuse the same targets.")

    s=read("c34_review/summary.json")
    base=read("c34_evidence/summary.json")["biosr"]
    w=base["common_widths"]
    f,a,b=frame("Structure sensitivity", "Profile width error")
    tmp=[base["TwoStage"]["aniso_minus"]]+[s["biosr"]["leave_out"][k] for k in ["ER","CCPs","Factin","Microtubules"]]
    interval(a,["All fields","Excl. ER","Excl. CCPs","Excl. F-actin","Excl. MTs"],
             [(t["delta"][0],np.array(t["ci95"])[:,0]) for t in tmp],"ΔPSNR (dB)","Aniso − two-stage, 95% CI")
    errors=[]
    for path in sorted((A/"c34_evidence/biosr").glob("*.json")):
        row=read(path)
        gt=np.asarray(row["gt"],float)
        widths=np.array([[row["runs"][str(k)]["widths"] for k in group]
                         for group in [(162,163,164),(173,195,197)]],float)
        mask=np.isfinite(gt) & np.isfinite(widths).all((0,1))
        if mask.any():
            errors.append(np.abs(widths[:,:,mask]-gt[mask]).mean((1,2)))
    assert len(errors)==34 and np.allclose(np.mean(errors,0),w["mean_absolute_px"])
    lim=np.max(errors)*1.06
    b.plot([0,lim],[0,lim],ls="--",lw=.8,c=GRAY)
    b.scatter(*np.array(errors).T,s=14,alpha=.75,color=BLUE,linewidth=0)
    b.set(xlim=(0,lim),ylim=(0,lim),xlabel="MW absolute error (pixels)",ylabel="Aniso absolute error (pixels)",aspect="equal")
    b.grid(axis="y",linestyle=":",alpha=.5)
    note(b,"197 profiles in 34 fields")
    save(f,"02_structure","Structure dependence and line-width agreement. (a) Aniso minus two-stage PSNR on all 34 fields and after excluding each structure from evaluation. (b) Each point averages absolute width errors over common valid profiles and three seeds within one field. The dashed line denotes equality. Aniso minus multi-Wiener (MW, C31) error was 0.046 pixels (95% CI, −0.029 to 0.141). Width agreement alone does not establish resolution.")

    d=read("c33/mw_vs_single.json")["all_seeds"]
    z=[d[k+"_psnr"] for k in ["val","snr_low","snr_very_low"]]
    f,a,b=frame("Regularization levels","Adaptive frontend")
    interval(a,SPLITS,[(x["mean"],x["ci95"]) for x in z],"ΔPSNR (dB)","Three levels − repeated 0.50, 95% CI")
    p=read("c30/c30_adapt_stem_s42_full_eval.json")["val_stress"]
    pair(b,SPLITS[1:],[p[k]["psnr"] for k in ["snr_low","snr_very_low"]],[26.5,25],
         ["Observed","Threshold"],"PSNR (dB)")
    save(f,"03_noise","Regularization and noise sensitivity. (a) Matched three-level and repeated single-level Wiener inputs, with 34 validation fields and 16 fields per synthetic noise condition. (b) Independently trained AdaptStem (seed 42) compared with its prespecified PSNR thresholds on the two stress sets.")

    def phase(k,deg,flip):
        return np.array([s["phase"][f"{k}_{i}_{deg}_{flip}"] for i in [173,195,197]])
    u=phase("same_orient_phase_shift",0,0)
    v=phase("same_orient_phase_shift",0,1)
    f,a,b=frame("Matched orientation","Off-axis gratings")
    pair(a,SEEDS,u[:,1],v[:,1],["Original","Reversed"],"Difference-image cosine",(0,.365))
    ang=[s["calibration"]["off_axis_angle_Aniso_"+k]["cosine"] for k in ["deg_0","angle_deg_0.25","angle_deg_0.5"]]
    points(b,["0°","±0.25°","±0.50°","Blind"],ang+[phase("off_axis_angle",None,0)[:,1].mean()],
           "Difference-image cosine","Angular error or blind estimation")
    save(f,"04_grating","Phase order and illumination angle in Aniso. Each condition uses 12 DC-matched pairs at 900 photons. (a) Cosine similarity between predicted and target differences without fitting. Original-order assignment counts were 12, 12 and 10 out of 12. (b) Off-axis results averaged across seeds and, for nonzero perturbations, both angular error signs.")

    rr=read("../c34_oe_blockers/c34_external_biotisr_scale_inv.json")["rows"]
    def hf(k):
        return {r["file"]:r["hf_band_corr"] for r in rr["EqFullStem_"+k]}
    orig,off=hf("Native"),hf("DualOFF")
    assert len(orig)==54 and set(orig)==set(off) and all(orig[k]>off[k] for k in orig)
    f,a,b=frame("EqFullStem ablation","Field-level contrasts")
    lim=max(orig.values())*1.08
    a.plot([0,lim],[0,lim],ls="--",c=GRAY,lw=.8)
    a.scatter(list(orig.values()),[off[k] for k in orig],s=10,alpha=.72,c=BLUE)
    low=min(0,min(off.values())-.003)
    a.set(xlim=(low,lim),ylim=(low,lim),aspect="equal",xlabel="Native correlation",ylabel="Dual-off correlation")
    a.set_xticks([0,.05,.10,.15])
    a.set_yticks([0,.05,.10,.15])
    a.grid(axis="y",linestyle=":",alpha=.5)
    note(a,"BioTISR, 54 fields")
    ids=[x["cell"] for x in read("c34_review/external.json")["manifest"] if x["c20"]]
    ext=np.array([read(f"c34_review/cell_{i:03}.json") for i in ids])[:,:,:,3].mean(2)
    diff=ext[:,4]-ext[:,3]
    order=np.argsort(-diff)
    assert np.array_equal(np.array(ids)[order[:5]], [47,35,8,15,3])
    assert len(ids)==44 and (diff>0).sum()==22 and (ext[:,4]>ext[:,1]).sum()==41
    ranks=np.arange(1,45)
    b.scatter(ranks,diff[order],color=[PURPLE]*5+[BLUE]*39,s=18)
    zero(b)
    b.set_xticks([1,10,20,30,40,44])
    b.set(xlim=(0,45),xlabel="Field rank",ylabel="Δ band correlation")
    note(b,"Aniso − MW, 44 microtubule fields")
    b.text(.96,.9,f"Top five: {diff[order[:5]].sum()/diff.sum():.1%} of net sum",ha="right",transform=b.transAxes,fontsize=8)
    save(f,"05_external","External microtubule correlations at 0.15–0.30 cycles/pixel. (a) Disabling equalization and gating reduced correlation in all 54 fields for one checkpoint. The dashed line denotes equality. (b) Field-wise differences after seed averaging in the 44-field C20 subset. The five largest differences were identified post hoc. Ranking is for display only.")

    mt=np.array(read("c34_evidence/mt.json")["means"])[[1,3,4],0]
    cost=read("c34_evidence/cost.json")["rows"]
    t=np.array([np.median([[r["frontend_ms"],r["total_ms"]] for r in cost if r["run"]==i and r["size"]=="full"],0) for i in [138,162,173]])/1000
    f,a,b=frame("Microtubule reconstruction","Full-frame runtime")
    names=["Two-stage","MW","Aniso"]
    pair(a,names,mt,ext.mean(0)[[1,3,4]],["BioSR","BioTISR"],HF)
    pair(b,names,t[:,0],t[:,1],["Frontend","End to end"],"Median time (s)")
    save(f,"06_runtime","Native-carrier reconstruction and computational cost. (a) Correlations for independent BioSR (8 fields) and BioTISR (44 fields) microtubule sets. (b) Separate timing medians for eight 1004 × 1004 pixel inputs on a shared GPU, seed 42. End-to-end time includes frontend processing.")



def following():
    d=read("c33/completion_review.json")["static_dynamic"]["all"]
    vals=[d[k+"_psnr"] for k in ("val","snr_low","snr_very_low")]
    f,a,b=frame("Static versus dynamic attention","Very low SNR")
    interval(a,SPLITS,[(t["mean"],t["ci95"]) for t in vals],"ΔPSNR (dB)","Static − dynamic, 95% CI")
    points(b,SEEDS,vals[-1]["seed_means"],"ΔPSNR (dB)","Static − dynamic by training seed",fmt="+.3f")
    b.set_ylim(-1,.4)
    a.set_ylim(b.get_ylim())
    save(f,"07_static","Channel attention across noise regimes. (a) Static minus dynamic PSNR for 34 validation fields and the same 16 fields at two noise levels. (b) The very-low-SNR contrast by training seed illustrates variability outside the field bootstrap.")

    r=read("c38/summary.json")
    c=read("c36/summary.json")["02"]["mean"]
    mt=[c[0][0],c[1][1]]
    n=np.array([mt]+[np.array(r[k]["means"])[[0,2],0].tolist() for k in ("CCPs","Lysosomes")])
    z=read("c35/shared/summary.json")
    h=np.array([np.array(z[k]["means"])[[0,2],0] for k in ("Microtubules02","CCPs02","Lysosomes02")])
    f,a,b=frame("Native carriers","Shared carriers")
    ceiling = float(max(n.max(), h.max()))*1.35
    for ax,v in ((a,n),(b,h)):
        pair(ax,["MTs (44)","CCPs (12)","Lyso. (12)"],v[:,0],v[:,1],["Two-stage","Aniso"],HF,limits=(0,ceiling))
    save(f,"08_carriers","Carrier exchange across BioTISR structures. (a) Native carrier estimates. (b) Shared carriers from the HiFi-SIM adaptation, with initial phases still estimated separately. Numbers in parentheses indicate fields. Weights were held fixed across conditions.")

    before,after=[],[]
    ids=[47,35,8,15,3]
    for i in ids:
        name=f"Microtubules_Cell_{i:03}_level_02.tif.json"
        t=np.mean(read(f"c34_review/cell_{i:03}.json"),axis=1)[:,3]
        before.append(t[4]-t[3])
        an=np.array(read("c36/hifi_transfer/"+name)["aniso"])[:,0]
        mw=np.array(read("c35/shared/"+name)["mw"])[:,0]
        after.append(np.mean(an-mw))
    assert np.all(np.array(before)>after)
    ext=read("c35/summary.json")
    f,a,b=frame("Selected microtubule fields","External reconstructions")
    pair(a,[f"Cell {i:03}" for i in ids],before,after,["Native","Shared"],"Δ band correlation (Aniso − MW)")
    points(b,["HiFi-SIM","DART-SIM","DART rank-1"],[ext[k]["Microtubules_02"]["mean"][1] for k in ["hifi","dart","dart_rank1"]],HF,"Local adaptations, 44 fields",fmt=".4f")
    save(f,"13_fields","Carrier sensitivity and external comparators at 0.15–0.30 cycles/pixel. (a) The five largest native Aniso minus MW contrasts selected post hoc in Fig. 05, re-evaluated with shared carriers. (b) Local HiFi-SIM and DART-SIM implementations, including a rank-one estimation variant. These estimates do not bound the performance of the original methods.")

    f,a,b=frame("Simulated gratings","BioTISR microtubules")
    t=read("c37/convention_summary.json")["same_orient_phase_shift_173"]
    labels=["Original","Cyclic\nshift","Reversed","Corrected","DC only"]
    colors=[BLUE,BLUE,MW,PURPLE,GRAY]
    points(a,labels,[t[k]["cosine"] for k in ["original","cycle","reverse","compensate","dc"]],
           "Difference-image cosine","12 matched pairs",colors,".4f")
    points(b,labels,np.array(read("c41/summary.json")["Microtubules02"]["means"])[:,0],
           HF,"44 fields",colors,".4f")
    save(f,"09_reversal","Aniso responses to phase-order interventions. (a) Same-orientation pairs at 900 photons, seed 42. (b) Real microtubule fields with shared carriers. Correction reverses the carrier sign along with phase order. Recovery is consistent with conjugation of the three-step Fourier coefficient and does not demonstrate learned demodulation.")

    f,a,b=frame("Single-level controls","Independent noise draws")
    g=read("c39/summary.json")["snr_very_low"]["psnr"]["effects"]
    z=[g["single_w0"+n+"_retrain"] for n in ("05","18","50")]
    interval(a,["w = 0.05","w = 0.18","w = 0.50"],[(t["delta"],t["simultaneous_ci"]) for t in z],
             "ΔPSNR (dB)","Three levels − single level, 98.33% CI")
    g=read("c43/summary.json")
    z=[g[k]["effect"] for k in ("original","extra","all")]
    interval(b,["Initial 16","Extra 18","All 34"],[(t["delta"][4],np.array(t["ci95"])[:,4]) for t in z],
             "Δ correlation (0.22–0.34 cycles/pixel)","Three levels − repeated 0.50, 95% CI")
    save(f,"10_noise","Pixel and spectral contrasts under synthetic 45-photon noise. (a) Within-pipeline PSNR differences over 16 fields with Bonferroni-adjusted intervals for three comparisons. (b) Higher-band differences under new noise draws. The additional 18 fields comprise ER and F-actin from the validation set. The pooled estimate reuses both subsets.")

    c44="c44_oe_bridge/"
    methods=read(c44+"bridge.json")["stress"]["methods"]
    vals=[methods[k]["original"]["mean"][4] for k in ("Full9","Two","Full_MW","MW_no_hf","Aniso")]
    cells=read(c44+"exchange.json")["MW_no_hf"]["cells"]
    def hf22(keys):
        return [cells[k]["mean"][1] for k in keys]
    two=hf22(["011","111"])
    multi=hf22(["000","100"])
    assert abs(two[1]-vals[1])<.0001 and abs(multi[0]-vals[3])<.0001
    f,a,b=frame("Native pipelines","Carrier exchange")
    points(a,["Full9","Two-stage","Full MW","MW−HF","Aniso"],vals,HIGH,"45 photons, 16 fields",
           [GRAY,BLUE,GRAY,MW,BLUE],".4f",(0,.13))
    pair(b,["Blind triad","Prior-guided"],two,multi,["Two-stage","MW−HF"],HIGH,(0,.13))
    save(f,"14_bridge","High-frequency correlation under synthetic 45-photon noise. (a) Five pipelines on the same 16 fields, each averaged over three training seeds. MW−HF omits the additional shifted channels. (b) Carrier estimates exchanged between two frozen pipelines while retaining each pipeline’s other settings.")

    f,a,b=frame("External microtubules","Orientation weighting")
    t=read(c44+"bridge.json")["C20"]["methods"]["MW_no_hf"]["original"]["mean"]
    v=read(c44+"single50.json")["single"]["original"]["mean"]
    pair(a,["0.15–0.30","0.22–0.34"],v,t,["Single (0.50)","MW−HF"],"Band correlation")
    x=read(c44+"orientation.json")
    shares=np.array([[x[p]["diag"][k]["mean"][0] for p in ("300","900")] for k in ["target","given"]])*100
    pair(b,["300 photons","900 photons"],*shares,["Target only","All axes"],"Target-axis weight (%)")
    save(f,"11_controls","Wiener input and orientation controls. (a) Original-order reconstructions of 44 BioTISR microtubule fields with shared carriers. Row labels give frequency bands in cycles/pixel. (b) Aniso target-axis share of the squared-coherence weights after correcting the target axis alone or all axes. Both photon settings reuse the same 60 simulated configurations.")

    f,a,b=frame("Frontend runtime","End-to-end runtime")
    t=read("c38/exchange/summary.json")["pipeline"]
    xmax=1.27*max(r["cpu_median"],t["cpu"])
    for ax,values,ratio,n in [(a,[r["cpu_median"],r["gpu_median"]],r["ratio_median"],10),
                              (b,[t["cpu"],t["gpu"]],t["paired_ratio"],8)]:
        points(ax,["Original","Accelerated"],values,"Median time (s)",f"{n} fields, paired speedup {ratio:.2f}×",[GRAY,BLUE],".2f",(0,xmax))
    save(f,"12_speed","Aniso runtime with GPU acceleration of Fourier operations. Carrier search remained on the CPU. Frontend (a) and end-to-end (b) measurements use separate sets of fields and exclude disk access. Speedups are medians of paired time ratios on a shared GPU.")


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    current()
    following()
    calibration()
    assert sorted(int(x[0][:2]) for x in SECTIONS)==list(range(1,16))
    intro = ("# SIM reconstruction diagnostics\n\n"
             "Figure identifiers follow the archive. Unless indicated, estimates average three training seeds "
             "(42, 123 and 2026). Intervals resample paired fields after seed averaging and exclude "
             "training and selection variability. Repeatedly examined fields provide exploratory evidence. "
             "MTs, microtubules. CCPs, clathrin-coated pits. ER, endoplasmic reticulum. Lyso., lysosomes.\n\n")
    SECTIONS.sort(key=lambda item: item[0])
    with zipfile.ZipFile(KIT,"w",zipfile.ZIP_DEFLATED) as kit:
        captions = intro
        for name, caption, pdf, path in SECTIONS:
            kit.writestr(name+".pdf",pdf)
            kit.write(path,path.name)
            captions += f"**Fig. {name[:2]}.** {caption}\n\n![{name}]({path.name})\n\n"
        kit.writestr("Captions.md",captions)
        CAP.write_text(captions.replace("](",f"](../{OUT.relative_to(ROOT).as_posix()}/"),encoding="utf8")
