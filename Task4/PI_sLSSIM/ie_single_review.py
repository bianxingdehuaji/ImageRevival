"""Independent aggregation of masked detection and fixed-calibration performance."""
from pathlib import Path
import json,hashlib,sqlite3,sys,math
import numpy as np
base=Path(__file__).resolve().parents[2]
p=base/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(f):
    return json.loads((p/f).read_text(encoding='utf8'))
def sha(q):
    return hashlib.sha256(q.read_bytes()).hexdigest()
def wilson(k,n):
    z=1.959964
    h=z*np.sqrt(k*(n-k)/n+z*z/4)
    return [(k+z*z/2+a*h)/(n+z*z) for a in [-1,1]]
def order(a,n):
    return np.partition(a,-n,axis=-1)[...,-n]
pr=read('protocol.json')
assert pr['script']==sha(Path(__file__).with_name('ie_single.py'))
assert pr['plan']==sha(base/'report/2026-12-31_IE_single_protocol.md')
assert pr['probe']==sha(p.parent/'probecontrol01/probes.json')
thresholds=read('thresholds.json')
assert sha(p/'thresholds.json')==read('lock.json')['hash']
data=[]
for sp,N in enumerate(pr['counts']):
    a=[v for path in sorted(p.glob(f'b{sp}_*.json')) for v in read(path.name)]
    assert [(v['meta']['split'],v['meta']['index']) for v in a]==[(sp,i) for i in range(N)]
    data.extend(a)
assert len({r['meta']['hash'] for r in data})==408
meta=read('complete.json')
with sqlite3.connect((p/'eval.db').as_uri()+'?mode=ro',uri=True) as con:
    actual=con.execute('SELECT run_id,sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse FROM sim_metrics').fetchall()
expected=[(meta['ids'][str(i)],s,*v) for z in data for i,s,*v in z['metrics']]
assert len(actual)==len(expected)==len(set(actual))==2448 and set(actual)==set(expected)
pos=data[192:]
def label(k):
    return np.array([r['meta'][k] for r in pos])
fam,amp,bg,loc=map(label,['family','amp','bg','loc'])
print('DB exact',meta,'max DC relative',label('dc').max(),'min Bh distance',label('bh').min())
assert np.all(np.bincount(fam)==72)
sub={'all':np.ones(216,bool),'near':fam==0,'far':fam==1,'gap':fam==2,'weak':amp==.07,'strong':amp==.16,
     'smooth':bg==0,'texture':bg==1}
for i in range(3):
    for b in [0,1]:
        for a in [.07,.16]:
            name=f'{i}_{b}_{a}'
            sub[name]=(fam==i)&(bg==b)&(amp==a)
            assert sub[name].sum()==18
def methods():
    for n in ['DC','SIM']:
        yield n,[n]
    for n,ids in pr['ids'].items():
        for stage in pr['stages']:
            tags=[f'{i}_{stage}' for i in ids]
            yield f'{n}_{stage}',tags
            for k in tags:
                yield k,[k]
def operate(v,good,kind,th):
    det=v[192:]>th
    hit=det&good
    fp=int(sum(v[96:192]>th))
    return dict(th=float(th),fp=fp,ci=wilson(fp,96),detect=int(sum(det)),loc=int(sum(hit)),
                strict=int(sum(hit&kind)),sub={k:int(sum(hit&mask)) for k,mask in sub.items()})
summary={}
bank={}
for name,tags in methods():
    a=np.mean([np.array([row['det'][key] for row in data]) for key in tags],0)
    assert np.isfinite(a).all() and a.shape==(408,144)
    v=np.max(abs(a),axis=1)
    good=(abs(a[192:]).argmax(1)%16)==loc
    kind=(abs(a[192:]).argmax(1)//48)==fam
    assert abs(order(v[:96],9)-thresholds[name])<1e-10
    bank[name]=(v,good)
    rec={k:operate(v,good,kind,t) for k,t in [('locked',thresholds[name])]+[
        (str(q),order(v[96:192],int(q*.96)+1)) for q in [5,10,20]]}
    rec['target_mean']=np.mean([row['target'][key] for row in pos for key in tags],0).tolist()
    rec['argmax_loc']=int(good.sum())
    summary[name]=rec
    if not name[0].isdigit():
        print(name,'locked fp/det/loc',*[rec['locked'][k] for k in ['fp','detect','loc']],
              'ROC5/10/20',*[rec[k]['loc'] for k in ['5','10','20']],
              'joint',rec['10']['strict'],'sub',*[rec['10']['sub'][k] for k in list(sub)[1:8]],'C g',np.round(rec['target_mean'],4))
assert len(bank)==len(thresholds)
rng=np.random.default_rng(74214)
def stratify(cells):
    return np.concatenate([rng.choice(x,(5000,len(x)),replace=True) for x in cells],axis=1)
nidx=stratify([np.arange(96,192,2),np.arange(97,192,2)])
pidx=stratify([np.where(sub[k])[0] for k in list(sub)[8:]])
def boot(k):
    v,g=bank[k]
    th=order(v[nidx],10)
    return ((v[192:][pidx]>th[:,None])&g[pidx]).mean(1)
comparisons={}
for n,ids in pr['ids'].items():
    left=n+'_rg5'
    for method in ['out9','front9','native','input3','SIM']:
        right=n+'_'+method if method!='SIM' else method
        delta=(summary[left]['10']['loc']-summary[right]['10']['loc'])/216
        ci=np.quantile(boot(left)-boot(right),[.00625,.99375])
        comparisons[left+'-'+right]=[delta,*ci]
        print(left,right,round(delta,4),ci.round(4))
    for k in ['front9','rg5','native','out9']:
        print(n,k,'seed counts',[summary[f'{i}_{k}']['10']['loc'] for i in ids])
result=dict(denom={k:int(v.sum()) for k,v in sub.items()},methods=summary,contrasts=comparisons,script=sha(Path(__file__)))
if '--archive' in sys.argv:
    with (p/'summary.json').open('x',encoding='utf8') as h:
        json.dump(result,h,allow_nan=False)
elif (p/'summary.json').exists():
    assert result==read('summary.json')
    print('exact summary replay')
