"""Render paired scientific panels and a vector manuscript kit from frozen records."""
from pathlib import Path
import json
import sqlite3
import io
import zipfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "output/Task4/PI_sLSSIM"
A = BASE / "archive_records"
OUT = BASE / "weekly_1221_0103_oe"
REPORT = ROOT / "report"
KIT = REPORT / "OE_weekly_figures_1221_0103.zip"
CAP = REPORT / "2026-12-27_OE_weekly_figure_captions.md"
BLUE, TEAL, MW, GRAY, INK = "#275992", "#006D73", "#B34E1B", "#586875", "#172B37"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "pdf.fonttype": 42,
    "axes.labelsize": 8, "axes.edgecolor": INK, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.linewidth": .65, "axes.spines.right": False, "axes.spines.top": False,
    "axes.axisbelow": True, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "xtick.major.size": 2.6, "ytick.major.size": 2.6, "grid.color": "#DEE5E8",
    "grid.linewidth": .45, "legend.frameon": False, "legend.fontsize": 7.4,
})
SEEDS = ["Seed 42", "Seed 123", "Seed 2026"]
SPLITS = ["Validation", "Low SNR", "Very low SNR"]
HF = "Band correlation (0.15–0.30 cycles/pixel)"
HIGH = "Band correlation (0.22–0.34 cycles/pixel)"
SECTIONS = []


def read(p):
    return json.loads((A/p).read_text(encoding="utf8"))


def frame(left, right):
    f = plt.figure(figsize=(7, 2.68))
    axes = []
    for i, title in enumerate([left, right]):
        x = .146 + .5*i
        ax = f.add_axes([x, .205, .325, .545])
        f.text(.018+i*.5, .927, "(a)" if not i else "(b)", weight="bold", fontsize=10, va="center")
        f.text(.262+i*.5, .927, title, weight="bold", fontsize=9.5, ha="center", va="center")
        ax.grid(axis="x")
        ax.xaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
        ax.tick_params(axis="y", length=0)
        axes.append(ax)
    return f, *axes


def note(ax, msg):
    ax.text(.5, 1.12, msg, transform=ax.transAxes, ha="center", va="center", fontsize=7.6, color=GRAY)


def rows(ax, names, xlabel):
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names)-.45, -.55)
    ax.set_xlabel(xlabel, labelpad=4)


def zero(ax):
    ax.axvline(0, color=GRAY, lw=.8, ls=(0, (3, 2)))


def pair(ax, names, first, second, labels, xlabel, colors=(BLUE, TEAL), limits=None):
    rows(ax, names, xlabel)
    for i, (x, y) in enumerate(zip(first, second)):
        ax.plot([x, y], [i-.10, i+.10], color="#909EA8", lw=.85)
    for j, (val, color, label) in enumerate(zip((first, second), colors, labels)):
        ax.plot(val, np.arange(len(names)) + (j-.5)*.2, linestyle="none",
                marker=["o", "s"][j], ms=4.7, mec=color, mew=1,
                mfc="white" if j else color, label=label)
    ax.legend(loc="center", bbox_to_anchor=(.46, 1.12), ncol=2, columnspacing=1.2,
              handlelength=1, handletextpad=.35, borderpad=0)
    if limits:
        ax.set_xlim(*limits)
    else:
        ax.margins(x=.1)


def points(ax, names, values, xlabel, header, colors=None, fmt=".3f", limits=None):
    rows(ax, names, xlabel)
    note(ax, header)
    low, high = min(0, min(values)), max(0, max(values))
    span = high-low
    ax.set_xlim(*(limits or (low-.26*span if low<0 else -.04*span, high+.31*span)))
    if low<0:
        zero(ax)
    for i, v in enumerate(values):
        c = colors[i] if colors else TEAL
        ax.plot([0,v], [i,i], lw=1.1, color=c)
        ax.plot(v, i, "o", ms=4, color=c)
        ax.annotate(format(v, fmt), (v,i), xytext=(5 if v>=0 else -5,0),
                    textcoords="offset points", va="center", ha="left" if v>=0 else "right", fontsize=7.3)


def interval(ax, names, items, xlabel, header):
    rows(ax, names, xlabel)
    note(ax, header)
    zero(ax)
    for i, (v, (lo, hi)) in enumerate(items):
        ax.errorbar(v, i, xerr=[[v-lo],[hi-v]], fmt="o", color=BLUE,
                    ms=4.2, capsize=2.8, elinewidth=1, capthick=.8)
    ax.margins(x=.09)


def save(f, stem, caption):
    name = stem + "_comparison"
    path = OUT / (name + ".png")
    f.canvas.draw()
    renderer = f.canvas.get_renderer()
    for ax in f.axes:
        box = ax.get_tightbbox(renderer)
        assert box.xmin>=0 and box.ymin>=0 and box.xmax<=f.bbox.xmax and box.ymax<=f.bbox.ymax, stem
    pdf = io.BytesIO()
    f.savefig(pdf, format="pdf", metadata={"Title": caption.split(". ")[0], "CreationDate": None})
    f.savefig(path, dpi=600)
    plt.close(f)
    SECTIONS.append((name, caption, pdf.getvalue(), path))
    print(stem, flush=True)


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
    pair(a, SEEDS+["Mean"], *[np.r_[x,x.mean()] for x in p], ["Full9","DC3"], "PSNR (dB)", (BLUE,MW))
    a.axhline(2.5,lw=.6,color=GRAY,ls=":")
    hits=[read(f"c33/grating_match1_blind1_rep{i}.json")["hits"] for i in range(3)]
    assert all(h[str(r)]==24 for h in hits for r in (139,156,157,140,143,144))
    data = [[h[str(j)] for h in hits] for j in (136,152,153,139,140)]
    b.imshow(data, cmap=LinearSegmentedColormap.from_list("counts",["#F3F8F9",TEAL]),
             aspect="auto", vmin=0,vmax=24)
    b.set_yticks(range(5), ["Full9 · 42","Full9 · 123","Full9 · 2026","FullStem","EqFullStem"])
    b.set_xticks(range(3),["Draw 1","Draw 2","Draw 3"])
    b.set_xlabel("Noise realization")
    b.grid(False)
    note(b,"Correct assignments out of 24 pairs")
    for (i,j), x in np.ndenumerate(data):
        b.text(j,i,str(x),va="center",ha="center",color="white" if x>=14 else INK)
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
    b.scatter(*np.array(errors).T,s=14,alpha=.75,color=TEAL,linewidth=0)
    b.set(xlim=(0,lim),ylim=(0,lim),xlabel="MW absolute error (pixels)",ylabel="Aniso absolute error (pixels)",aspect="equal")
    b.grid(axis="y")
    note(b,"197 profiles in 34 fields")
    save(f,"02_structure","Structure dependence and line-width agreement. (a) Aniso minus two-stage PSNR on all 34 fields and after excluding each structure from evaluation. (b) Each point averages absolute width errors over common valid profiles and three seeds within one field. The dashed line denotes equality. Aniso minus multi-Wiener (MW, C31) error was 0.046 pixels (95% CI, −0.029 to 0.141). Width agreement alone does not establish resolution.")

    d=read("c33/mw_vs_single.json")["all_seeds"]
    z=[d[k+"_psnr"] for k in ["val","snr_low","snr_very_low"]]
    f,a,b=frame("Regularization levels","Adaptive frontend")
    interval(a,SPLITS,[(x["mean"],x["ci95"]) for x in z],"ΔPSNR (dB)","Three levels − repeated 0.50, 95% CI")
    p=read("c30/c30_adapt_stem_s42_full_eval.json")["val_stress"]
    pair(b,SPLITS[1:],[p[k]["psnr"] for k in ["snr_low","snr_very_low"]],[26.5,25],
         ["Observed","Threshold"],"PSNR (dB)",(TEAL,GRAY))
    save(f,"03_noise","Regularization and noise sensitivity. (a) Matched three-level and repeated single-level Wiener inputs, with 34 validation fields and 16 fields per synthetic noise condition. (b) Independently trained AdaptStem (seed 42) compared with its prespecified PSNR thresholds on the two stress sets.")

    def phase(k,deg,flip):
        return np.array([s["phase"][f"{k}_{i}_{deg}_{flip}"] for i in [173,195,197]])
    u=phase("same_orient_phase_shift",0,0)
    v=phase("same_orient_phase_shift",0,1)
    f,a,b=frame("Matched orientation","Off-axis gratings")
    pair(a,SEEDS,u[:,1],v[:,1],["Original","Reversed"],"Difference-image cosine",(TEAL,MW),(-.02,.31))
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
    a.scatter(list(orig.values()),[off[k] for k in orig],s=10,alpha=.72,c=TEAL)
    low=min(0,min(off.values())-.003)
    a.set(xlim=(low,lim),ylim=(low,lim),aspect="equal",xlabel="Native correlation",ylabel="Dual-off correlation")
    a.grid(axis="y")
    note(a,"BioTISR, 54 fields")
    ids=[x["cell"] for x in read("c34_review/external.json")["manifest"] if x["c20"]]
    ext=np.array([read(f"c34_review/cell_{i:03}.json") for i in ids])[:,:,:,3].mean(2)
    diff=ext[:,4]-ext[:,3]
    order=np.argsort(-diff)
    assert np.array_equal(np.array(ids)[order[:5]], [47,35,8,15,3])
    assert len(ids)==44 and (diff>0).sum()==22 and (ext[:,4]>ext[:,1]).sum()==41
    b.grid(False)
    b.grid(axis="y")
    b.bar(np.arange(1,45),diff[order],color=[MW]*5+[BLUE]*39,width=.82)
    b.axhline(0,c=GRAY,lw=.7)
    b.set_xticks([1,10,20,30,40,44])
    b.set(xlim=(0,45),xlabel="Field rank",ylabel="Δ band correlation")
    note(b,"Aniso − MW, 44 microtubule fields")
    b.text(.96,.9,f"Top five: {diff[order[:5]].sum()/diff.sum():.1%} of net sum",ha="right",transform=b.transAxes,fontsize=7.3)
    save(f,"05_external","External microtubule correlations at 0.15–0.30 cycles/pixel. (a) Disabling equalization and gating reduced correlation in all 54 fields for one checkpoint. The dashed line denotes equality. (b) Field-wise differences after seed averaging in the 44-field C20 subset. The five largest differences were identified post hoc. Ranking is for display only.")

    mt=np.array(read("c34_evidence/mt.json")["means"])[[1,3,4],0]
    cost=read("c34_evidence/cost.json")["rows"]
    t=np.array([np.median([[r["frontend_ms"],r["total_ms"]] for r in cost if r["run"]==i and r["size"]=="full"],0) for i in [138,162,173]])/1000
    f,a,b=frame("Microtubule reconstruction","Full-frame runtime")
    names=["Two-stage","MW","Aniso"]
    pair(a,names,mt,ext.mean(0)[[1,3,4]],["BioSR","BioTISR"],HF)
    pair(b,names,t[:,0],t[:,1],["Frontend","End to end"],"Median time (s)",(GRAY,TEAL))
    save(f,"06_runtime","Native-carrier reconstruction and computational cost. (a) Correlations for independent BioSR (8 fields) and BioTISR (44 fields) microtubule sets. Connectors group dataset means by method. (b) Separate timing medians for eight 1004 × 1004 pixel inputs on a shared GPU, seed 42. End-to-end time includes frontend processing.")



def following():
    d=read("c33/completion_review.json")["static_dynamic"]["all"]
    vals=[d[k+"_psnr"] for k in ("val","snr_low","snr_very_low")]
    f,a,b=frame("Static versus dynamic attention","Very low SNR")
    interval(a,SPLITS,[(t["mean"],t["ci95"]) for t in vals],"ΔPSNR (dB)","Static − dynamic, 95% CI")
    points(b,SEEDS,vals[-1]["seed_means"],"ΔPSNR (dB)","Static − dynamic by training seed",fmt="+.3f")
    b.set_xlim(-1.12,.45)
    a.set_xlim(b.get_xlim())
    save(f,"07_static","Channel attention across noise regimes. (a) Static minus dynamic PSNR for 34 validation fields and the same 16 fields at two noise levels. (b) The very-low-SNR contrast by training seed illustrates variability outside the field bootstrap.")

    r=read("c38/summary.json")
    c=read("c36/summary.json")["02"]["mean"]
    mt=[c[0][0],c[1][1]]
    n=np.array([mt]+[np.array(r[k]["means"])[[0,2],0].tolist() for k in ("CCPs","Lysosomes")])
    z=read("c35/shared/summary.json")
    h=np.array([np.array(z[k]["means"])[[0,2],0] for k in ("Microtubules02","CCPs02","Lysosomes02")])
    f,a,b=frame("Native carriers","Shared carriers")
    for ax,v in ((a,n),(b,h)):
        pair(ax,["MTs (44)","CCPs (12)","Lyso. (12)"],v[:,0],v[:,1],["Two-stage","Aniso"],HF,limits=(0,.26))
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
    pair(a,[f"Cell {i:03}" for i in ids],before,after,["Native","Shared"],"Δ band correlation (Aniso − MW)",(MW,TEAL))
    zero(a)
    points(b,["HiFi-SIM","DART-SIM","DART rank-1"],[ext[k]["Microtubules_02"]["mean"][1] for k in ["hifi","dart","dart_rank1"]],HF,"Local adaptations, 44 fields",fmt=".4f")
    save(f,"13_fields","Carrier sensitivity and external comparators at 0.15–0.30 cycles/pixel. (a) The five largest native Aniso minus MW contrasts selected post hoc in Fig. 05, re-evaluated with shared carriers. (b) Local HiFi-SIM and DART-SIM implementations, including a rank-one estimation variant. These estimates do not bound the performance of the original methods.")

    f,a,b=frame("Simulated gratings","BioTISR microtubules")
    t=read("c37/convention_summary.json")["same_orient_phase_shift_173"]
    labels=["Original","Cyclic shift","Reversed","Corrected","DC only"]
    colors=[TEAL,TEAL,MW,TEAL,GRAY]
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
           [GRAY,BLUE,GRAY,MW,TEAL],".4f",(-.005,.126))
    pair(b,["Blind triad","Prior-guided"],two,multi,["Two-stage","MW−HF"],HIGH,(BLUE,MW),(-.005,.126))
    save(f,"14_bridge","High-frequency correlation under synthetic 45-photon noise. (a) Five pipelines on the same 16 fields, each averaged over three training seeds. MW−HF omits the additional shifted channels. (b) Carrier estimates exchanged between two frozen pipelines while retaining each pipeline’s other settings.")

    f,a,b=frame("External microtubules","Orientation weighting")
    t=read(c44+"bridge.json")["C20"]["methods"]["MW_no_hf"]["original"]["mean"]
    v=read(c44+"single50.json")["single"]["original"]["mean"]
    pair(a,["0.15–0.30","0.22–0.34"],v,t,["Single (0.50)","MW−HF"],"Band correlation",(BLUE,MW))
    x=read(c44+"orientation.json")
    shares=np.array([[x[p]["diag"][k]["mean"][0] for p in ("300","900")] for k in ["target","given"]])*100
    pair(b,["300 photons","900 photons"],*shares,["Target only","All axes"],"Target-axis weight (%)",(TEAL,GRAY))
    save(f,"11_controls","Wiener input and orientation controls. (a) Original-order reconstructions of 44 BioTISR microtubule fields with shared carriers. Row labels give frequency bands in cycles/pixel. (b) Aniso target-axis share of the squared-coherence weights after correcting the target axis alone or all axes. Both photon settings reuse the same 60 simulated configurations.")

    f,a,b=frame("Frontend runtime","End-to-end runtime")
    t=read("c38/exchange/summary.json")["pipeline"]
    xmax=1.27*max(r["cpu_median"],t["cpu"])
    for ax,values,ratio,n in [(a,[r["cpu_median"],r["gpu_median"]],r["ratio_median"],10),
                              (b,[t["cpu"],t["gpu"]],t["paired_ratio"],8)]:
        points(ax,["Original","Accelerated"],values,"Median time (s)",f"{n} fields, paired speedup {ratio:.2f}×",[GRAY,TEAL],".2f",(-.04*xmax,xmax))
    save(f,"12_speed","Aniso runtime with GPU acceleration of Fourier operations. Carrier search remained on the CPU. Frontend (a) and end-to-end (b) measurements use separate sets of fields and exclude disk access. Speedups are medians of paired time ratios on a shared GPU.")


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    current()
    following()
    assert sorted(int(x[0][:2]) for x in SECTIONS)==list(range(1,15))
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
