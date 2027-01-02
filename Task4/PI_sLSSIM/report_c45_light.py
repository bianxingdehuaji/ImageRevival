"""Prepare a local, review-only C45 supplement without inference or DB writes."""
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plot_weekly_1221_0103_oe import frame, note, zero, interval, BLUE, MW, GRAY

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/"output/Task4/PI_sLSSIM"
A = BASE/"archive_records"
REPLAY = """import csv
from pathlib import Path
import numpy as np

def summarize(rows):
    assert len(rows)==132
    for i in range(0,132,3):
        assert [int(r['seed']) for r in rows[i:i+3]]==[42,123,2026]
        assert len({r['cell'] for r in rows[i:i+3]})==1
    assert len({r['cell'] for r in rows})==44
    for band in ('HF15','HF22'):
        x=np.array([[float(row[f'{src}_Aniso_{band}'])-float(row[f'{src}_Two_{band}'])
                     for src in ('classic','hifi')] for row in rows]).reshape(44,3,2)
        a,b=x.mean(1).T
        weak=np.array([min(float(r[f'ratio{j}']) for j in (1,2,3))<1.1 for r in rows[::3]])
        z=np.column_stack((a,b,b-a))
        for label,v in [('all',z),('excluding weak fields',z[~weak])]:
            n=len(v)
            idx=np.random.default_rng(42).integers(0,n,(10000,n))
            ci=np.quantile(v[idx].mean(1),[.025,.975],axis=0)
            print(band,label,n,v.mean(0),ci)
            if band=='HF15' and label=='all':
                result=(a,b,list(zip(v.mean(0),ci.T)))
        print('Seed means',x.mean(0),'positive to negative',sum((a>0)&(b<0)))
    return result

if __name__=='__main__':
    with Path(__file__).with_name('fields.csv').open(encoding='utf8') as f:
        summarize(list(csv.DictReader(f)))
"""


def read(path):
    return json.loads((A/path).read_text(encoding="utf8"))


def main():
    rows=[]
    weak=[]
    ids=[r["cell"] for r in read("c34_review/external.json")["manifest"] if r["c20"]]
    for i in ids:
        f=f"Microtubules_Cell_{i:03}_level_02.tif"
        data={k:read(f"c36/{d}/{f}.json") for k,d in (("classic","reverse"),("hifi","hifi_transfer"))}
        assert all(r["file"]==f for r in data.values())
        peaks=np.array(data["hifi"]["sign_peaks"])
        ratios=peaks.max(1)/peaks.min(1)
        weak.extend((i,j+1,round(v,5)) for j,v in enumerate(ratios) if v<1.1)
        for s,seed in enumerate((42,123,2026)):
            row=dict(cell=f"{i:03}",seed=seed,run_Two=(138,141,142)[s],run_Aniso=(173,195,197)[s])
            row.update({f"ratio{j+1}":v for j,v in enumerate(ratios)})
            for src,r in data.items():
                for m in ("Aniso","Two"):
                    for k,band in enumerate(("HF15","HF22")):
                        row[f"{src}_{m}_{band}"]=r[m.lower()][s][k]
            rows.append(row)
    print(weak)
    assert len(weak)==8
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    ns={"__name__":"replay"}
    exec(REPLAY,ns)
    a,b,stats=ns["summarize"](list(csv.DictReader(io.StringIO(buf.getvalue()))))
    fig,left,right=frame("Shared carrier estimates","Paired band-correlation contrasts")
    note(left,"44 BioTISR microtubule fields, three seeds")
    for u,v in zip(a,b):
        left.plot([0,1],[u,v],color=GRAY,lw=.65,alpha=.48)
    left.scatter(np.zeros_like(a),a,s=15,color=BLUE,zorder=3)
    left.scatter(np.ones_like(b),b,s=15,color=MW,zorder=3)
    left.set_xticks([0,1],["Two-stage-derived","HiFi-derived"])
    left.set_xlim(-.21,1.21)
    left.set_ylabel("HF15 difference (Aniso − Two)")
    zero(left)
    interval(right,["Two-stage-derived","HiFi-derived","Paired change"],stats,
             "HF15 difference","Post hoc field bootstrap, 95% CI")
    fig.tight_layout()
    dest=BASE/"c45_shared_carrier_comparison.png"
    fig.savefig(dest,dpi=200,bbox_inches="tight")
    plt.close(fig)
    files={"fields.csv":buf.getvalue().encode(),"replay.py":REPLAY.encode(),dest.name:dest.read_bytes(),
           "README.md":("""# C45 derived statistics | internal review pending redistribution clearance

Extract together and run replay.py with Python and NumPy. No images or checkpoints required.
BioTISR MT level 02, 44 previously examined fields in manifest order, three paired seeds.
Source https://doi.org/10.5281/zenodo.13843670 (Qiao and Xu). Cell IDs are dataset identifiers.
classic = Two-derived shared k, hifi = sign-resolved HiFi-port shared k.
Each method estimates phase separately. HF15 and HF22 are band correlations over
0.15–0.30 and 0.22–0.34 cycles/HR pixel. Columns ratio1–3 give the stronger/weaker
sign projection ratio per direction. Exclusion drops a whole field if any ratio < 1.1.
The printed columns are Aniso minus Two under classic, under hifi, and hifi minus classic.
Percentile intervals resample fields after seed averaging, conditional on fitted models.
This package reproduces the statistics only. Both comparisons are exploratory.
""").encode()}
    with zipfile.ZipFile(ROOT/"report/C45_field_review.zip","w",zipfile.ZIP_DEFLATED) as z:
        for name,content in files.items():
            z.writestr(name,content)
        z.writestr("SHA256SUMS", "".join(hashlib.sha256(v).hexdigest()+"  "+k+"\n" for k,v in files.items()))


if __name__=="__main__":
    main()
