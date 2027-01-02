"""CPU recomputation for D5–6 localization; no imports from inference code."""
import hashlib,sys,json,sqlite3
import numpy as np
from pathlib import Path
src=Path(__file__).resolve()
base=src.parents[2]
p=base/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(f):
    return json.loads((p/f).read_text())
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def ci(k,n):
    a=1.96**2
    return [(k+a/2+j*1.96*np.sqrt(k*(1-k/n)+a/4))/(n+a) for j in [-1,1]]
pr=read('protocol.json')
assert pr['plan']==sha(base/'report/2026-12-31_IE_D56_search.md')
for k,v in pr['scripts'].items():
    assert v==sha(src.with_name(k+'.py'))
small=pr['stream']==76501
origin='origin' in pr
if 'confirmation' in pr:
    assert pr['confirmation']==sha(src.with_name('ie_search_confirm.py')) and pr['alpha']==.05
    assert pr['center']==sha(src.with_name('ie_search_origin.py'))
    assert pr['addendum']==sha(base/'report/2026-12-31_IE_D56_confirm.md')
if origin:
    assert pr['origin']==sha(src.with_name('ie_search_origin.py'))
    assert pr['correction']==sha(base/'report/2026-12-31_IE_D56_phase_origin.md')
    parent=p.parent/pr['parent']
    def check(f):
        original=json.loads((parent/f).read_text())
        now=read(f)
        assert len(now)==len(original)
        for a,b in zip(original,now):
            assert all(a[key]==b[key] for key in ['b','c','i','xy','sha'])
            for key in ['neg','pos']:
                if a[key] is not None:
                    assert np.allclose(a[key][0],b[key][0],atol=1e-8)
    for f in ['cal.json']+[f'test{b}.json' for b in range(4)]:
        check(f)
N=24 if small else 256
names=pr['names']
print('done',read('complete.json'))
seal=read('seal.json' if small and not origin else 'complete.json')
assert seal['lock']==sha(p/'lock.json')
lock=read('lock.json')
assert lock['cal']==sha(p/'cal.json') and lock['protocol']==sha(p/'protocol.json')
cal=read('cal.json')
assert len(cal)==(192 if small else 1024)
cuts=np.sort(np.array([r['neg'] for r in cal])[:,:,0],axis=0)[-int((len(cal)+1)*pr.get('alpha',.10))]
assert cuts.tolist()==lock['cuts']
fields=[]
for b in range(4):
    assert sha(p/f'test{b}.json')==seal['files'][b]
    rr=read(f'test{b}.json')
    assert [(r['b'],r['c'],r['i']) for r in rr]==[(b,c,i) for c in range(4 if small else 6) for i in range(N)]
    fields+=rr
hashes=[v for r in cal+fields for v in r['sha']]
assert len(hashes)==len(set(hashes))==len(cal)+2*len(fields)
if small and not origin:
    assert sha(p/'metrics.json')==seal['metrics']
    ids=read('complete.json')['ids']
    with sqlite3.connect((p/'eval.db').as_uri()+'?mode=ro',uri=True) as db:
        got=db.execute('select run_id,sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse from sim_metrics').fetchall()
        for i,path in db.execute('select run_id,ckpt_path from sim_runs'):
            k=next(j for j in ids if ids[j]==i)
            assert sha(base/path)==pr['weights'][k]
    expected=[(ids[str(i)],key,*vals) for i,key,*vals in read('metrics.json')]
    assert len(got)==len(set(got))==len(expected)==5760 and set(got)==set(expected)
    assert pr['probes']==sha(p.parent/'probecontrol01/probes.json')
neg,pos,xy=[np.array([r[k] for r in fields]) for k in ['neg','pos','xy']]
assert np.isfinite(neg).all() and np.isfinite(pos).all()
dist=np.linalg.norm(pos[:,:,1:]-xy[:,None,:],axis=-1)
fp=neg[:,:,0]>cuts
det=pos[:,:,0]>cuts
near=dist<=10
hit=near&det
use=np.array([r['c']<4 for r in fields])
stats={}
def total(x):
    return x.sum(0).astype(int).tolist()
for j,name in enumerate(names):
    def grid(a):
        return a[use,j].reshape(4,4,N).sum(2)
    g=grid(fp)
    vals=neg[use,j,0].reshape(16,N)
    th=np.sort(vals,axis=1)[:,-(N//10+1)]
    same=near[use,j].reshape(16,N)&(pos[use,j,0].reshape(16,N)>th[:,None])
    h=hit[use,j].reshape(-1,N)
    st=dict(fp=total(g.ravel()),hit=total(h.ravel()),near=total(near[use,j]),det=total(det[use,j]),
        gridfp=g.tolist(),gridhit=grid(hit).tolist(),post=same.sum(1).reshape(4,4).tolist(),
        family=[int(h[:,k::3].sum()) for k in range(3)],strong=int(h[:,1::2].sum()),
        fpcis=[[ci(float(v),N) for v in row] for row in g],ci=ci(float(h.sum()),N*16),
        control=[total(fp[~use,j]),total(hit[~use,j])],over=int((g>.15*N).sum()))
    stats[name]=st
    print(name,st['fp'],st['hit'],st['near'],int(same.sum()),st['family'],st['over'],g.max(),st['control'])
    if not small:
        print(g,grid(hit),st['ci'],st['strong'])
def compare(l,r):
    x=hit[use,names.index(l)].astype(int)-hit[use,names.index(r)]
    # within-cell bootstrap via trinomial counts
    rng=np.random.default_rng(76610)
    z=np.zeros(10000)
    for t in x.reshape(16,N):
        a,b,c=rng.multinomial(N,np.bincount(t+1,minlength=3)/N,10000).T
        z+=c-a
    return [int(sum(x==1)),int(sum(x==-1)),*np.quantile(z/len(x),[.00625,.99375]).tolist()]
pairs=[('physical_bank',k) for k in ('prior','physical_energy')]
if small and not origin:
    pairs+=[(n+'_rg5_bank',n+'_'+k+'_bank') for n in ['Two','Aniso'] for k in ['out9','front9']]
co={l+'-'+r:compare(l,r) for l,r in pairs}
print(co)
result=dict(stats=stats,contrasts=co)
f=p/'summary.json'
if f.exists():
    assert read(f.name)==result
elif '--archive' in sys.argv:
    with f.open('x') as h:
        json.dump(result,h,allow_nan=False)
