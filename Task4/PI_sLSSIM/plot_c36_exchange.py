"""Field-paired effects before and after carrier exchange."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from report_c35_c38 import AR,load,np


def main():
    path=AR.parent/"c36_carrier_exchange_comparison.png"
    if path.exists():
        raise FileExistsError(path)
    d=load(AR/"c36/summary.json")
    c=load(AR/"c38/summary.json")
    e=load(AR/"c38/exchange/summary.json")
    fig,axes=plt.subplots(1,2,figsize=(11,5.5),gridspec_kw={"width_ratios":[1,1.15]})
    fig.subplots_adjust(left=.095,right=.976,top=.76,bottom=.19,wspace=.51)
    fig.text(.055,.91,"How much does the carrier estimate change the comparison?",fontsize=16,weight="bold")
    fig.text(.055,.846,"Aniso minus two-stage RCAN   /   Hann band correlation, 0.15–0.30 cycles per HR pixel",fontsize=11)
    labs=["BioSR MT","BioTISR MT","BioTISR CCPs","BioTISR lysosomes"]
    n=[8,44,12,12]
    groups=[]
    for key in ["04","02"]:
        v=d[key]
        groups.append([v["native_gap"],*v["matched"][:2]])
    for key in ["CCPs","Lysosomes"]:
        groups.append([c[key]["aniso_two"],*e[key]["matched"]])
    for ax,indices,title in zip(axes,[[0],[1,2,3]],["BioSR","BioTISR"]):
        ax.axvline(0,color="#495764",lw=1,ls="--")
        ax.set_title(title,loc="left",fontsize=12,weight="bold")
        for j,(color,name) in enumerate(zip(["#263d59","#c15621","#007c76"],["Native","Shared classical k","Shared triad k"])):
            for pos,i in enumerate(indices):
                r=groups[i][j]
                m=float(np.ravel(r["delta"])[0])
                lo,hi=np.array(r["ci95"]).reshape(2,-1)[:,0]
                y=-pos+.2*(1-j)
                ax.plot([lo,hi],[y,y],lw=2,color=color)
                ax.scatter(m,y,color=color,s=38,label=name if pos==0 else None,zorder=3)
        ax.set_yticks(-np.arange(len(indices)),[labs[i].split(" ",1)[1]+f"\n(n={n[i]})" for i in indices])
        ax.set_ylim(-len(indices)+.53,.47)
        ax.spines[["top","left","right"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
        ax.grid(axis="x",alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.063),frameon=False,ncol=3)
    fig.text(.055,.032,"Points are field means after averaging three seeds. Bars show paired 95% bootstrap intervals. Axes have different scales.",fontsize=9)
    fig.savefig(path,dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
