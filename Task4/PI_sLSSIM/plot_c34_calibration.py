"""Plot frozen calibration sensitivity. Ribbons show ranges across seeds."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from report_c34_review import np, calibration, load, ARCH, OUT


def main():
    values = calibration(load(ARCH/"external.json"))
    dest = OUT/"c34_calibration_comparison.png"
    if dest.exists():
        raise FileExistsError(dest)
    fig, axes = plt.subplots(2,3,figsize=(11,6.4),sharey=True)
    fig.subplots_adjust(left=.085,right=.975,top=.8,bottom=.16,wspace=.15,hspace=.37)
    fig.text(.08,.93,"Sensitivity to illumination calibration",fontsize=17,weight="bold",color="#17344a")
    suites = [("same_orient_phase_shift","Matched orientation"),("off_axis_angle","Off-axis gratings"),
              ("phase_order_corrupted","Family A")]
    for col,(suite,title) in enumerate(suites):
        axes[0,col].set_title(title,fontsize=12,pad=10)
        for row,(xs,label) in enumerate([([0,.25,.5,1,3,5],"Angular error (°)"),
                                         ([0,.5,1,2],"Radial error (%)")]):
            ax = axes[row,col]
            for name,color,marker in [("MW","#b65520","s"),("Aniso","#007683","o")]:
                ys = []
                for x in xs:
                    unit = "radial_percent" if row and x else "angle_deg" if 0<x<1 else "deg"
                    ys.append(values[f"{suite}_{name}_{unit}_{x}"]["by_seed"])
                ys = np.array(ys)
                ax.fill_between(xs,ys.min(1),ys.max(1),color=color,alpha=.13,lw=0)
                ax.plot(xs,ys.mean(1),marker=marker,ms=4,lw=1.8,color=color,label=name)
            ax.set_xticks(xs if row else [0,.5,1,3,5])
            ax.set_xlabel(label)
            ax.set_ylim(-.045,.36)
            ax.axhline(0,color="#657683",lw=.8)
            ax.grid(axis="y",alpha=.2)
            ax.spines[["top","right"]].set_visible(False)
            if not col:
                ax.set_ylabel("Difference cosine")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.98,.98),
               ncol=2,frameon=False)
    fig.text(.08,.035,"12 matched pairs per test  •  Mean over 3 seeds and both error signs  •  Shading spans seed means  •  900 photons",
             color="#38556a",fontsize=10)
    fig.savefig(dest,dpi=190)
    plt.close(fig)


if __name__=="__main__":
    main()
