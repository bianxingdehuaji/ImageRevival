"""Post hoc family and endpoint sensitivity. CPU only."""
from pathlib import Path
import json,sys
import numpy as np
p=Path(__file__).resolve().parents[2]/'output/Task4/PI_sLSSIM/archive_records/innovation_ie/contextinternal01'
def read(n):
    return json.loads((p/n).read_text())
pr=read('protocol.json')
rows=[r for b in range(4) for i in [0,8,16] for r in read(f'b{b}_{i}.json')]
assert len(rows)==96
old=np.array([r['i']%3 for r in rows])
new=np.array([r['i']//2%4 for r in rows])
bg=np.array([r['bg'] for r in rows])
assert set(np.bincount(24*bg+8*old+2*new+np.array([r['i']%2 for r in rows])))=={1}
out={}
for name,ids in pr['ids'].items():
    def get(key):
        return np.array([[r['runs'][str(i)][key] for i in ids] for r in rows])
    al=get('layer')[:,:,:, :,2]
    probe=get('probe')
    tail=get('tail')
    def stages(a):
        return {pr['layers'][i]:float(v) for i,v in enumerate(a)}
    def compare(mask):
        az=al[mask].mean((0,1))
        change=az[1]-az[0]
        phase=az[3]-az[2]
        d=probe[mask].mean((0,1))
        return dict(offset=stages(change),head_rg5=float(change[6]-change[1]),rg5_post=float(change[12]-change[6]),
            relu_pre=float(change[11]-change[10]),phase_relu_pre=float(phase[11]-phase[10]),
            noisy=(az[5]-az[4]).tolist(),probe=(d[1]-d[0]).tolist())
    groups={f'drop_old{k}':compare(old!=k) for k in range(3)}
    groups.update({f'drop_new{k}':compare(new!=k) for k in range(4)})
    groups['all']=compare(old>=0)
    print(name,'drop',[(k,*[round(g[a],4) for a in ['head_rg5','rg5_post','relu_pre']]) for k,g in groups.items()])
    fam={}
    for k in range(7):
        idx=old==k if k<3 else new==k-3
        j=int(k>=3)
        z=al[idx,:,j]
        gap=z[:,:,11]-z[:,:,10]
        t=tail[idx,:,j]
        d=probe[idx,:,j]
        no=probe[idx,:,j+4]
        fam[str(k)]=dict(n=len(t),delta=gap.mean(0).tolist(),pos=int(sum(gap.mean(1)>0)),
            clean_split=(d[:,:,3]-d[:,:,7]).mean(0).tolist(),noisy_split=(no[:,:,3]-no[:,:,7]).mean(0).tolist(),
            changes=[int(sum(x.mean(1)>0)) for x in (d[:,:,3]-d[:,:,7],no[:,:,3]-no[:,:,7])],
            cancel=float(np.median(abs(t[:,:,2])/np.maximum(1e-12,t[:,:,6]))),
            reversal=int(sum((t[:,:,2].mean(1)<0))),native=d[:,:,6].mean(0).tolist())
        print(k,len(t),np.round(gap.mean(0),3),fam[str(k)]['pos'],fam[str(k)]['changes'])
    info={}
    for mode,j in [('clean',0),('scrambled',2),('noisy',4)]:
        t=tail[:,:,j:j+2]
        gain=t[:,:,:,2]
        def med(z):
            return np.median(z,axis=(0,2)).tolist()
        info[mode]=dict(pre=med(abs(gain)),fixed=med(abs(t[:,:,:,4])),open=med(abs(t[:,:,:,5])),
            gate=med(t[:,:,:,8]),rel_fixed=float(np.median(abs(gain-t[:,:,:,4])/(abs(gain)+1e-10))),
            pre_minus_post=float(np.mean(abs(gain-t[:,:,:,3]))),
            skip_body_opp=float(np.mean(t[:,:,:,0]*t[:,:,:,1]<0)),
            cancel=med(abs(gain)/(t[:,:,:,6]+1e-10)))
    print(info['clean'])
    out[name]=dict(drop=groups,family=fam,tail=info)
if (p/'sensitivity.json').exists():
    assert out==read('sensitivity.json')
elif '--archive' in sys.argv:
    with (p/'sensitivity.json').open('x') as f:
        json.dump(out,f,allow_nan=False)
