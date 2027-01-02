"""English frozen-result panels. No model or dataset imports."""
from pathlib import Path
import json,sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT=Path(__file__).resolve().parents[2]
ROOT=PROJECT_ROOT/"output/Task4/PI_sLSSIM"
plt.rcdefaults()
plt.rcParams.update({"font.family":"DejaVu Sans","figure.facecolor":"white","axes.facecolor":"white",
    "axes.edgecolor":"black","axes.axisbelow":True,"savefig.facecolor":"white"})
BLUE,ORANGE,GREEN,GRAY,PURPLE="#4C72B0","#DD8452","#2CA02C","#7F7F7F","#9467BD"


def read(name):
    return json.loads((ROOT/"archive_records"/name/"summary.json").read_text())


def finish(fig,name):
    path=ROOT/name/(name+"_comparison.png")
    path.parent.mkdir(exist_ok=True)
    try:
        fig.tight_layout()
        fig.savefig(path,dpi=200,bbox_inches="tight")
    finally:
        plt.close(fig)


def style(ax,title,ylabel,delta=True):
    ax.set_title(title,fontsize=9.8,pad=10)
    ax.set_ylabel(ylabel,fontsize=9.3)
    ax.tick_params(labelsize=8.5)
    ax.grid(axis="y",linestyle=":",alpha=.5)
    if delta:
        ax.axhline(0,color="black",ls="--",lw=1,zorder=1)


def internal():
    r=read("c52_cross")["contrasts"]
    fig,ax=plt.subplots(figsize=(6.4,3.4))
    style(ax,"BioSR-4 | Effect of training with classical carriers at fixed inference settings\n(34 fields, three seeds, paired field bootstrap 95% CI)",
          "PSNR difference (dB)")
    for i,(key,col) in enumerate(zip(["classic_train","triad_train","hifi_train","interaction"],[GREEN,GRAY,GREEN,PURPLE])):
        v=r[key]["mean"][0]
        lo,hi=r[key]["ci"][0]
        ax.errorbar(i,v,yerr=[[v-lo],[hi-v]],color=col,fmt="o",elinewidth=2.2,capsize=5,markersize=7,zorder=3)
        ax.text(i,hi+.022,f"{v:+.3f} dB",fontsize=8.5,fontweight="bold",ha="center",color=col)
    ax.set_xticks(range(4),["Classical","Blind search","HiFi-derived","Classical minus\nblind search"])
    ax.set(xlim=(-.5,3.5),ylim=(-.07,.59))
    finish(fig,"c52_cross")


def external():
    r=read("c53_bsim")
    fig,axes=plt.subplots(2,1,figsize=(9.0,6.9),sharey=True)
    fig.suptitle("B-SIM | Carrier exchange in live-cell mitochondria",fontsize=12.7,y=.99)
    x=np.arange(6)
    vals=np.array([r[m]["mean"] for m in ["wiener","fista"]])[:,:,:2,0]
    lo,hi=min(0,vals.min()),max(0,vals.max())
    for row,(ax,ref) in enumerate(zip(axes,["Wiener","FISTA"])):
        style(ax,f"({chr(97+row)}) Agreement with the {ref} reconstruction from the same exposures\n(One ROI, four acquisition series, two times per series, three seeds)",
              "HF15 correlation",lo<0)
        for i,(col,label) in enumerate([(BLUE,"Two-stage"),(ORANGE,"Aniso")]):
            bars=ax.bar(x+(i-.5)*.36,vals[row,:,i],width=.36,alpha=.9,color=col,label=label)
            ax.bar_label(bars,fmt="%.3f",padding=4,fontsize=7.5)
        ax.set_xticks(x,["Classical","HiFi default","Author\nre-signed","HiFi adapted","Local search","Author\nas supplied"])
        ax.set_ylim(lo-.17*(hi-lo),hi+.43*(hi-lo))
        ax.legend(loc="upper center",ncol=2,fontsize=8,frameon=False)
    finish(fig,"c53_bsim")


def response():
    data=read("c54_response")
    fig,axes=plt.subplots(2,3,figsize=(11.5,6.7),sharey=True)
    fig.suptitle("Matched-DC SIM | Sensitivity to single-axis calibration errors",fontsize=12.7,y=.99)
    for col,(key,label) in enumerate([("radius","Radial error (%)"),("angle","Angular error (deg)"),("phase","Phase offset (rad)")]):
        for row,light in enumerate([900,300]):
            ax=axes[row,col]
            series=data[f"{light}_0.8"]
            levels=[0]+[v["level"] for v in series[key]]
            vals=np.array([series["base"]["mean"]]+[v["cosine"]["mean"] for v in series[key]])
            style(ax,f"({chr(97+row*3+col)}) {label}\n({light} photons, modulation 0.8)",
                  "Difference cosine" if col==0 else "",False)
            for i,(name,fmt) in enumerate([("Two-stage","b--"),("Aniso","r-"),("Aniso, classical training","k:")]):
                ax.plot(levels,vals[:,i],fmt,marker=["o","s","^"][i],ms=3,lw=1.3,label=name)
            ax.set_xticks(levels)
            ax.tick_params(labelsize=8)
            ax.legend(loc="upper right",fontsize=7,frameon=False)
    axes[0,0].margins(y=.4)
    lo,hi=axes[0,0].get_ylim()
    axes[0,0].set_ylim(lo,hi+.23*(hi-lo))
    finish(fig,"c54_response")


if __name__=="__main__":
    for name in sys.argv[1:]:
        {"52":internal,"53":external,"54":response}[name]()
