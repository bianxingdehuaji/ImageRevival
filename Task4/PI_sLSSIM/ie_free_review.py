"""Score localization from scalar archives only; no training or model imports."""
import numpy as np
from pathlib import Path
import json,hashlib,sys,sqlite3
base=Path(__file__).resolve().parents[2]
p=base/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(f):
    return json.loads((p/f).read_text())
def sha(q):
    return hashlib.sha256(q.read_bytes()).hexdigest()
pr=read('protocol.json')
assert pr['script']==sha(Path(__file__).with_name('ie_free.py'))
assert pr['plan']==sha(base/'report/2026-12-31_IE_phase2_plan.md')
assert read('lock.json')['sha']==sha(p/'thresholds.json')
rows=[r for q in sorted(p.glob('b?_???.json')) for r in read(q.name)]
assert [(r['meta']['split'],r['meta']['i']) for r in rows]==[(s,i) for s,n in enumerate([96,96,144]) for i in range(n)]
assert len({r['meta']['sha'] for r in rows})==336
end=read('complete.json')
with sqlite3.connect((p/'eval.db').as_uri()+'?mode=ro',uri=True) as db:
    got=db.execute('select run_id,sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse from sim_metrics').fetchall()
expected=[(end['ids'][str(i)],key,*z) for row in rows for i,key,*z in row['metrics']]
assert len(got)==len(set(got))==len(expected)==4032 and set(got)==set(expected)
print('DB exact',end)
m=[z['meta'] for z in rows[192:]]
pts=np.array([([y[:2] for y in x['points']]+[[999.,999.]])[:2] for x in m])
multi=pts[:,1,0]!=999
fam=np.array([x['f'] for x in m])
bg=np.array([x['bg'] for x in m])
amp=np.array([x['amp'] for x in m])
print('DC max',max(x['dc'] for x in m),'bh min,median',np.quantile([x['bh'] for x in m],[0,.5]),'double',sum(multi))
rng=np.random.default_rng(75114)
def resample(cells):
    return np.concatenate([rng.choice(j,(5000,len(j))) for j in cells],axis=1)
null=resample([np.arange(i+96,192,2) for i in [0,1]])
pos=resample([np.where((fam==f)&(bg==b)&(multi==d)&(amp==a))[0] for f in range(3) for b in [0,1] for d in [0,1] for a in [.08,.17]])
assert pos.shape==(5000,144)
res={}
boot={}
for name,cuts in read('thresholds.json').items():
    res[name]={}
    for idx,method in enumerate(pr['methods']):
        z=np.array([r['results'][name]['peaks'][idx] for r in rows])
        assert np.isfinite(z).all()
        v=z[:,0]
        assert cuts[idx]==np.sort(v[:96])[-9]
        dist=np.linalg.norm(pts[:,None,:,:]-z[192:].reshape(-1,2,3)[:,:,None,1:],axis=-1)
        correct=dist[:,0].min(1)<=10
        both=((dist[:,0,0]<=10)&(dist[:,1,1]<=10))|((dist[:,0,1]<=10)&(dist[:,1,0]<=10))
        def score(t):
            fp=v[96:192]>t
            hit=(v[192:]>t)&correct
            return dict(th=float(t),fp=int(sum(fp)),texture_fp=int(sum(fp[1::2])),det=int(sum(v[192:]>t)),hit=int(sum(hit)),
                family=[int(sum(hit&(fam==f))) for f in range(3)],texture=int(sum(hit&(bg==1))),
                strong=int(sum(hit&(amp==.17))),single=int(sum(hit&~multi)),double=int(sum(both&(z[192:,3]>t)&multi)),
                hits=np.where(hit)[0].tolist())
        out=dict(locked=score(cuts[idx]),c=float(np.mean([x['results'][name]['c'] for x in rows[192:]])))
        for pct,k in [(5,5),(10,10),(20,20)]:
            out[str(pct)]=score(np.sort(v[96:192])[-k])
        res[name][method]=out
        if method=='white':
            t=np.partition(v[null],-10,axis=1)[:,-10]
            boot[name]=((v[192:][pos]>t[:,None])&correct[pos]).mean(1)
    q=res[name]['white']
    a=q['10']
    print(name,*[res[name][k]['10']['hit'] for k in pr['methods']],'locked fp/hit',q['locked']['fp'],q['locked']['hit'],
          'family',a['family'],'texture/single/double',a['texture'],a['single'],a['double'],'C',round(q['c'],4))
contrasts={}
for n in ['Two','Aniso']:
    l=n+'_rg5'
    for k in ['out9','front9','input3','native']:
        r=n+'_'+k
        a,b=[set(res[x]['white']['10']['hits']) for x in [l,r]]
        ci=np.quantile(boot[l]-boot[r],[.00625,.99375])
        print(l,r,len(a-b),len(b-a),ci.round(4))
        contrasts[l+'-'+r]=[len(a-b),len(b-a),*ci.tolist()]
summary=dict(results=res,contrasts=contrasts)
if (p/'summary.json').exists():
    assert summary==read('summary.json')
elif '--archive' in sys.argv:
    with (p/'summary.json').open('x') as h:
        json.dump(summary,h,allow_nan=False)
