"""C44 draft overview, using only the frozen aggregate records."""
from report_c44_bridge import A,KEYS,read,np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R=read("bridge.json")
W=read("orientation.json")["900"]
E=read("exchange.json")["MW_no_hf"]["cells"]
names=["Full9","Two-stage","Full MW","MW w/o HF","Aniso"]
colors=["#657282","#155678","#B45815","#057C72","#85449B"]
fig,axs=plt.subplots(2,2,figsize=(12,8),layout="constrained")
for ax in axs.flat:
    ax.spines[["right","top"]].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis="x",c="#e7eaf0",lw=.7)
    ax.set_axisbelow(True)
a,b,c,d=axs.flat
for i,key in enumerate(KEYS):
    x=R["stress"]["methods"][key]["original"]["mean"]
    a.scatter(x[0],x[4],color=colors[i],s=50)
    a.annotate(names[i],(x[0],x[4]),xytext=[(6,5),(-55,-16),(7,4),(-74,-13),(-31,9)][i],
               textcoords="offset points",color=colors[i],weight="bold")
    for j,m in enumerate(["d_reverse","d_dc"]):
        t=R["C20"]["methods"][key][m]
        lo,hi=np.array(t["ci"])[:,0]
        v=t["mean"][0]
        b.errorbar(v,i+.26*j,xerr=[[v-lo],[hi-v]],fmt="os"[j],mfc=colors[i] if j==0 else "white",
                   color=colors[i],capsize=3,ms=6,label=["Original − reverse","Original − DC"][j] if i==0 else None)
a.set(xlabel="PSNR (dB)",ylabel="HF22 correlation",xlim=(21,27.9),ylim=(0,.105))
b.set_yticks(range(5),names)
b.axvline(0,c="#758397",ls="--",lw=1)
b.set_ylim(5.3,-.6)
b.legend(loc="lower right",frameon=False,fontsize=9)
b.set_xlabel("Paired HF15 difference (95% interval)")
for j,(label,source,other) in enumerate([("Two-stage","011","111"),("MW w/o HF","000","100")]):
    yy=[E[k]["mean"][1] for k in (source,other)]
    c.plot([0,1],yy,"o-",lw=2,ms=7,c=colors[1+2*j],label=label)
    for i,v in enumerate(yy):
        c.annotate(f"{v:.4f}",(i,v),xytext=(0,8 if j else -16),textcoords="offset points",ha="center",color=colors[1+2*j])
c.set_xticks([0,1],["Triad search","Refined prior"])
c.set(xlim=(-.25,1.25),ylim=(.01,.13),ylabel="HF22 correlation")
c.legend(frameon=False,loc="upper left")
for j,(label,keys) in enumerate([("Target-only weights",["target","given_target_weights"]),("All-corrected weights",["target_given_weights","given"])]):
    yy=[W["scores"][k]["mean"][0] for k in keys]
    d.plot([0,1],yy,"o-",ms=7,lw=2,c=["#85449B","#606B7F"][j],label=label)
    for i,v in enumerate(yy):
        d.annotate(f"{v:.4f}",(i,v),xytext=(0,8 if not j else -16),textcoords="offset points",ha="center")
d.set_xticks([0,1],["Target axis","All axes"])
d.set(xlim=(-.25,1.25),ylim=(.08,.2),ylabel="Difference cosine",xlabel="Axes with corrected carriers")
d.legend(loc="upper left",frameon=False,fontsize=9)
for ax,t in zip(axs.flat,["A    Synthetic stress  /  16 fields","B    External microtubules  /  44 fields",
                         "C    Carrier exchange  /  same 16 fields","D    Aniso weight exchange  /  60 pairs, 900 photons"]):
    ax.set_title(t,loc="left",fontsize=12,fontweight="bold",pad=13)
dest=A.parents[1]/"c44_bridge_comparison.png"
if not dest.exists():
    fig.savefig(dest,dpi=155)
plt.close(fig)
