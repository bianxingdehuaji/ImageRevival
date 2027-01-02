"""B1 GT spectrum and B4 blank-sample transfer. Reads frozen arrays and scores."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
import tifffile
from scipy.fft import fft2
base=Path(__file__).resolve().parents[2]
root=base/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'
p=root/'phase2_cpu'
p.mkdir(exist_ok=True)
def put(file,x):
    f=p/file
    if f.exists():
        assert json.loads(f.read_text())==x
    else:
        with f.open('x') as g:
            json.dump(x,g,allow_nan=False)


def gt():
    rows={}
    train=base/'datasets/Task4/biosr4/train'
    for file in sorted((train/'gt').glob('*.tif')):
        assert (train/'raw'/file.name).exists()
        im=tifffile.imread(file).squeeze()
        assert im.ndim==2
        y=im.astype('f')
        if y.max()>1.5:
            y/=65535
        y=y.clip(0,1)
        a,b=y.shape
        win=np.outer(np.hanning(a),np.hanning(b)).astype('f')
        rad=np.hypot(np.fft.fftfreq(a)[:,None],np.fft.fftfreq(b))
        ps=abs(fft2((y-y.mean())*win))**2
        total=ps[rad>=.01].sum(dtype=float)
        def frac(l,h):
            return float(ps[(rad>=l)&(rad<h)].sum(dtype=float)/total)
        rows[file.name]=dict(cell=file.name.split('_level_')[0],shape=[a,b],
          sha=hashlib.sha256(im.tobytes()).hexdigest(),stats=[float(y.mean()),float(y.std()),
          frac(.055,.115),frac(.211,.321),frac(.289,.319)])
    assert len(rows)==582
    cells={}
    for q in rows.values():
        cells.setdefault(q['cell'],[]).append(q['stats'])
    assert len(cells)==194 and all(len(v)==3 for v in cells.values())
    for name in ['CCPs','Factin','ER','Microtubules','']:
        z=np.array([np.mean(v,0) for k,v in cells.items() if k.startswith(name)])
        print(name,len(z),np.median(z,0),flush=True)
    print('decoded hashes',len(set(x['sha'] for x in rows.values())))
    put('biosr.json',rows)


def blanks():
    res={}
    for tag in ['probesingle02','probereplica01']:
        rows=[r for path in sorted((root/tag).glob('b?_???.json')) for r in json.loads(path.read_text())]
        assert len(rows)==408
        res[tag]={}
        for name,ids in [('SIM',[]),('Two',[138,141,142]),('Aniso',[173,195,197])]:
            for stage in (['rg5','front9','out9','input3'] if ids else ['traditional']):
                key=name+'_'+stage
                a=np.array([np.mean([x['det'][str(i)+'_'+stage] for i in ids],0) if ids else x['det']['SIM'] for x in rows]).reshape(408,3,48)
                loc=np.array([x['meta']['loc'] for x in rows[192:]])
                mx=abs(a).max(2)
                idx=abs(a).argmax(2)%16
                power=(a[:96]**2).mean(2)
                res[tag][key]={}
                for n,kind in [(12,'both'),(24,'both'),(48,'both'),(96,'both'),(48,'smooth'),(48,'texture')]:
                    rng=np.random.default_rng(75181)
                    records=[]
                    for _ in range(300 if n<96 and kind=='both' else 1):
                        sel=np.r_[rng.choice(48,n//2,replace=False)*2,rng.choice(48,n//2,replace=False)*2+1] if kind=='both' else np.arange(int(kind=='texture'),96,2)
                        s=mx/np.sqrt(power[sel].mean(0))
                        v=s.max(1)
                        cut=np.sort(v[sel])[-int((n+1)*.1)]
                        ok=v>cut
                        good=idx[192:][np.arange(216),s[192:].argmax(1)]==loc
                        records.append([int(ok[96:192:2].sum()),int(ok[97:192:2].sum()),int(ok[96:192].sum()),int(sum(ok[192:]&good))])
                    res[tag][key][kind+str(n)]=np.quantile(records,[.05,.5,.95],axis=0).tolist()
                if stage=='rg5':
                    print(tag,key,{k:np.array(v)[:,2:].T.tolist() for k,v in res[tag][key].items()})
    put('blanks.json',res)


if __name__=='__main__':
    blanks()
    gt()
