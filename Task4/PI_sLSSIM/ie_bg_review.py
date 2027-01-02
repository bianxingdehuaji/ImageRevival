"""Read-only scoring unless --archive. Cluster on independent scenes."""
from pathlib import Path
import numpy as np,json,sys,hashlib
src=Path(__file__).resolve()
base=src.parents[2]
p=base/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(s):
    return json.loads((p/s).read_text())
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def interval(k,n):
    a=1.96**2
    return [(k+a/2+j*1.96*np.sqrt(k*(1-k/n)+a/4))/(n+a) for j in [-1,1]]
pr=read('protocol.json')
end=read('complete.json')
transfer=pr.get('stream')==76402
N=256 if transfer else 128
parent=p.parent/'contextbg02' if transfer else p
if transfer:
    assert pr['code']==sha(src.with_name('ie_bg_transfer.py'))
    assert pr['plan']==sha(base/'report/2026-12-31_IE_bg_transfer.md')
    assert pr['parent']==sha(parent/'protocol.json') and pr['lock']==end['lock']
    pr=json.loads((parent/'protocol.json').read_text())
lock=json.loads((parent/'lock.json').read_text())
assert end['lock']==sha(parent/'lock.json') and lock['cal']==sha(parent/'cal.json')
if 'physics' in pr:
    assert pr['physics']==sha(src.with_name('ie_bg_factor.py'))
    assert pr['code']==sha(src.with_name('ie_bg_whiten.py'))
    assert pr['plan']==sha(base/'report/2026-12-31_IE_bg_followup.md')
else:
    assert pr['code']==sha(src.with_name('ie_bg_factor.py'))
    assert pr['plan']==sha(base/'report/2026-12-31_IE_ten_day_plan.md')
names=pr['names']
cal=json.loads((parent/'cal.json').read_text())
assert len(cal)==1024
cuts=np.sort(np.array([r['neg'] for r in cal])[:,:,0],0)[-102]
assert cuts.tolist()==lock['cuts']
print(end['seconds'],end['peak'],cuts)
stats={}
allrows=[]
for b in range(4):
    path=f'test{b}.json'
    assert end['files'][b]==sha(p/path)
    rr=read(path)
    assert len(rr)==len(set((r['i'],r['p'],r['m']) for r in rr))==6*N
    assert all(r['bg']==b and r['dcmax']<1e-10 for r in rr)
    allrows+=rr
def score(rr):
    neg,pos,xy=[np.array([r[k] for r in rr]) for k in ['neg','pos','xy']]
    assert np.isfinite(neg).all() and np.isfinite(pos).all()
    close=np.linalg.norm(pos[:,:,1:]-xy[:,None],axis=2)<=10
    return neg[:,:,0],pos[:,:,0],close
for b in range(4):
    for m in [0,.4,.8]:
        for light in [450,900]:
            rr=sorted([r for r in allrows if (r['bg'],r['m'],r['p'])==(b,m,light)],key=lambda r:r['i'])
            assert [r['i'] for r in rr]==list(range(N))
            n,a,c=score(rr)
            fp=(n>cuts).sum(0)
            hit=(a>cuts)&c
            post=(a>np.sort(n,0)[-(N//10+1)])&c
            power=np.mean([r['power'] for r in rr],0)
            key=f'{b}_{m}_{light}'
            stats[key]=dict(fp=fp.tolist(),wilson_fp=[interval(float(k),N) for k in fp],
                 hit=hit.sum(0).tolist(),wilson_hit=[interval(float(k),N) for k in hit.sum(0)],
                 strong=hit[1::2].sum(0).tolist(),post=post.sum(0).tolist(),power=power.tolist())
            print(key,*['/'.join(map(str,x)) for x in [fp,hit.sum(0),post.sum(0)]],(power[:3]*1e6).round(3))
def aggregate(group):
    group=sorted(group,key=lambda r:(r['bg'],r['i'],r['p'],r['m']))
    n,a,c=score(group)
    v=np.stack([n>cuts,(a>cuts)&c],axis=2)
    k=len(group)//(2*N)
    x=v.reshape(2,N,k,len(names),2).mean(2)
    rng=np.random.default_rng(76206)
    sim=sum(t[rng.integers(N,size=(3000,N))].mean(1) for t in x)/2
    print('N',len(group),'fp/hit',v.sum(0).tolist())
    return dict(counts=v.sum(0).tolist(),n=len(group),rates=v.mean(0).tolist(),
          ci=np.quantile(sim,[.025,.975],axis=0).tolist(),
          vs_raw=np.quantile(sim-sim[:,:1],[.025,.975],axis=0).tolist())
for b in [0,2]:
    for active in [False,True]:
        stats[f'pool{b}_{active}']=aggregate([r for r in allrows if b<=r['bg']<b+2 and bool(r['m'])==active])
f=p/'summary.json'
if f.exists():
    assert json.loads(f.read_text())==stats
elif '--archive' in sys.argv:
    with f.open('x') as g:
        json.dump(stats,g,allow_nan=False)
