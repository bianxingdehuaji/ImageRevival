"""Aggregate frozen pilot inputs. Archive records and local standalone review kit."""
from pathlib import Path
import json
import zipfile
import csv
import hashlib
from tempfile import TemporaryDirectory
import subprocess
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from c46_pilot_stats import METHODS,SOURCES,PRED,compute
from plot_weekly_1221_0103_oe import frame,points,interval,note,grouped,BLUE,MW,GRAY,PURPLE

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"output/Task4/PI_sLSSIM"
A=BASE/"archive_records"
OUT=A/"c46_49_pilot"
PACKAGE=ROOT/"report/C46_C49_internal_review.zip"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def csvfile(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def simulation():
    rows=[]
    for path in sorted((OUT/"simulation").glob("*.json")):
        r=read(path)
        assert r["code"]==sha(Path(__file__).with_name("audit_c46_transfer.py"))
        for obs in r["rows"]:
            scores=obs.pop("seeds")
            assert len(scores)==3
            rows.append(dict(family=r["family"],i=r["i"],**obs,
                             cos=np.mean([s["cosine"] for s in scores]),
                             **{f"cos_{seed}":s["cosine"] for seed,s in zip((42,123,2026),scores)}))
    assert len(rows)==792
    return rows


def real():
    rows=[]
    manifest=read(A/"c44_oe_bridge/manifest.json")
    assert sha(ROOT/"db/sim_experiments.db")==manifest["db"]
    c20={r["file"] for r in read(A/"c34_review/external.json")["manifest"] if r["c20"]}
    actual=set()
    for path in sorted((OUT/"real").glob("*.json")):
        r=read(path)
        assert r["code"]==sha(Path(__file__).with_name("audit_c47_frozen.py"))
        assert path.name==r["file"]+".json"
        if r["split"]=="C20":
            actual.add(r["file"])
        assert r["source"]==sha(A/"c44_oe_bridge"/r["split"]/path.name)
        for s,meth in r["scores"].items():
            assert set(meth)==set(METHODS)
            for m in METHODS:
                for j,seed in enumerate((42,123,2026)):
                    v=meth[m][j]
                    rows.append(dict(file=r["file"],split=r["split"],src=s,model=m,
                        seed=seed,run=manifest["runs"][m][j],HF15=v[0],HF22=v[1],
                        choice=r["choice"],projection=np.mean(r["projection"][s]) if s!="flip" else "",
                        weak_axis=r["weak"][0]+1 if r["weak"] else ""))
    assert actual==c20 and len(rows)==2832
    return rows


def save(f,name):
    try:
        f.tight_layout()
        f.canvas.draw()
        rend=f.canvas.get_renderer()
        for ax in f.axes:
            for t in ax.texts:
                rect=t.get_window_extent(rend)
                assert ax.bbox.contains(*rect.min) and ax.bbox.contains(*rect.max),name
                if ax.get_legend():
                    assert not rect.overlaps(ax.get_legend().get_window_extent(rend)),name
        f.savefig(BASE/(name+"_comparison.png"),bbox_inches="tight",dpi=200)
    finally:
        plt.close(f)


def plots(results):
    sim=results["sim"]
    f,a,b=frame("Held-out response prediction","Error relative to displacement magnitude")
    labels=["Magnitude","Hann","Overlap","Weighted"]
    points(a,labels,[sim["held"][k]["mae"][0] for k in PRED],"Mean absolute cosine error",
           "24 configurations, two photon levels",fmt=".5f")
    interval(b,labels[1:],[(v[0],v[1:]) for v in [sim["held"][k]["difference"] for k in PRED[1:]]],
             "Δ mean absolute error","Paired configuration bootstrap, 95% CI")
    # Error reductions are beneficial. Keep neutral blue for all error contrasts.
    for line in b.lines[1:]:
        line.set_color(BLUE)
        line.set_markeredgecolor(BLUE)
    for collection in b.collections:
        collection.set_color(BLUE)
    for t in b.texts:
        t.set_color(BLUE)
    save(f,"c46_response")
    cohorts=["C20","BioSR_MT","CCPs","Lysosomes"]
    f,axes=plt.subplots(2,2,figsize=(11.8,7.5))
    for i,(ax,k,n) in enumerate(zip(axes.flat,cohorts,[44,8,12,12])):
        ax.set_label(f"({chr(97+i)}) "+["BioTISR microtubules","BioSR microtubules","BioTISR CCPs","BioTISR lysosomes"][i])
        ax.grid(axis="y",linestyle=":",alpha=.5)
        note(ax,f"HiFi-derived minus classical carriers, {n} fields")
        vals=[results["real"][k]["HF15"][m]["interaction"] for m in METHODS[1:]]
        interval(ax,["Aniso","Full MW","MW without HF"],[(v[0],v[1:]) for v in vals],
                 "Change in HF15 relative to Two",f"HiFi-derived − classical, {n} fields, 95% CI")
    f.suptitle("Carrier-source interactions across frozen pipelines",fontsize=12.8,y=.99)
    save(f,"c47_interaction")
    d=results["real"]["C20"]["HF15"]
    f,a,b=frame("Reference-free selection","Weak-axis sign reversal")
    labels=["Two-stage","Aniso","Full MW","MW without HF"]
    note(a,"44 microtubule fields, three seeds")
    grouped(a,labels,[[d[m]["fixed"][2] for m in METHODS],[d[m]["selected"] for m in METHODS],
                      [d[m]["oracle"] for m in METHODS]],["HiFi-derived","Projection","Oracle"],"HF15 correlation",".4f")
    vals=results["real"]["C20"]["flip"]
    interval(b,labels,[(v[0],v[1:]) for v in [vals[m] for m in METHODS]],"ΔHF15","Reversed − original, 8 fields, 95% CI")
    save(f,"c49_selection")


def main():
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        csvfile(root/"simulation.csv",simulation())
        csvfile(root/"real.csv",real())
        stats=compute(root)
        plots(stats)
        script=Path(__file__).with_name("c46_pilot_stats.py")
        (root/"replay.py").write_bytes(script.read_bytes())
        isolated=subprocess.check_output([sys.executable,"-I","-B","replay.py"],cwd=root)
        assert json.loads(isolated)==stats
        (root/"README.md").write_text("""# Internal derived statistics, pending redistribution review

Run replay.py with Python and NumPy to print the statistical report. No weights or network required.
real.csv has matched field, model, carrier source and seed scores for BioSR and BioTISR.
Two uses the demodulation plus RCAN pipeline. Each arm was separately trained.
classic is Two-derived, triad is the blind estimate, hifi is sign-resolved from the batch port.
flip reverses the weak carrier on eight fields. HF15 and HF22 are correlations on
0.15–0.30 and 0.22–0.34 cycles/HR pixel. Projection is computed without the reference.
simulation.csv contains Aniso response cosines per configuration, photon budget and intervention.
Zero-intercept slopes use only grating targets. Weighted overlap uses a simulated target and
is not reference-free. Arrays of three statistics are mean, lower and upper percentile limits.
Intervals resample fields or objects after seed averaging. All analyses are exploratory.
BioTISR: Qiao and Xu, https://doi.org/10.5281/zenodo.13843670
BioSR: Qiao et al., https://doi.org/10.1038/s41592-020-01048-5
""",encoding="utf8")
        with zipfile.ZipFile(PACKAGE,"w",zipfile.ZIP_DEFLATED) as z:
            files=sorted(root.glob("*.*"))
            for p in files:
                z.write(p,p.name)
            z.writestr("SHA256SUMS","".join(f"{sha(p)}  {p.name}\n" for p in files))
        stats["inputs"]={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob("*.json") if p.name!="summary.json"}
        stats["kit"]=sha(PACKAGE)
        (OUT/"summary.json").write_text(json.dumps(stats,indent=2,allow_nan=False),encoding="utf8")
        print("Verified",len(stats["inputs"]),PACKAGE)


if __name__=="__main__":
    main()
