"""Paired noise effects and the real phase-order rescue."""
from report_c34_review import ARCH,load,np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

A=ARCH.parent
r=load(A/"c43/summary.json")
fig,axes=plt.subplots(1,3,figsize=(13,4.15),layout="constrained")
for ax,m,title in zip(axes[:2],[0,4],["A   PSNR difference (dB)","B   Band correlation difference"]):
    ax.axvline(0,c="#9da6af",lw=1,ls="--")
    for i,k in enumerate(["all","original","extra","CCPs","ER","Factin","Microtubules"]):
        e=r[k]["effect"]
        d=e["delta"][m]
        lo,hi=np.array(e["ci95"])[:,m]
        ax.errorbar(d,i,xerr=[[d-lo],[hi-d]],color="#155f72" if i<3 else "#bd592d",fmt="o",capsize=3)
    ax.set_yticks(range(7),["All 34","Original 16","Extra 18","CCPs","ER","F-actin","MTs"])
    ax.set_ylim(6.6,-.7)
    ax.set_title(title,loc="left",fontsize=11,fontweight="bold",pad=14)
    ax.set_xlabel("Multi minus single (w = 0.50)" if not m else "0.22–0.34 cycles/HR pixel")
    ax.axhline(2.5,c="#ddd",lw=.8)
    if m:
        ax.tick_params(axis="x",labelsize=8)
ax=axes[2]
for key,color,name in [("c42/two","#155f72","Two-stage"),("c41","#bd592d","Aniso"),("c42/mw","#7863a2","MW")]:
    v=np.array(load(A/key/"summary.json")["Microtubules02"]["means"])[:,0]
    ax.plot(range(5),v,"o-",label=name,c=color,ms=5)
ax.set_xticks(range(5),["Original","Cycle","Reverse","Corrected","DC"],rotation=22,ha="right")
ax.set_ylim(.04,.28)
ax.legend(loc="lower left",ncol=3,frameon=False,fontsize=8,columnspacing=.65,handlelength=1)
ax.set_title("C   External microtubules (44 fields)",loc="left",fontsize=11,fontweight="bold",pad=14)
ax.set_ylabel("Band correlation (0.15–0.30)")
for ax in axes:
    ax.spines[["right","top"]].set_visible(False)
    ax.tick_params(axis="both",length=0,pad=6)
fig.suptitle("A–B   Synthetic 45-photon stress, paired 95% intervals              C   Same exposures, fixed carrier estimates",fontsize=12)
dest=A.parent/"c43_closure_comparison.png"
if not dest.exists():
    fig.savefig(dest,dpi=160)
plt.close(fig)
