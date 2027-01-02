"""Replication audit. Thresholds from calibration, ROC summaries and paired intervals."""
from pathlib import Path
import json,sys,sqlite3,hashlib
import numpy as np
base=Path(__file__).resolve().parents[2]
root=base/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'
p=root/sys.argv[1]
old=root/'probesingle02'
def load(f):
    return json.loads(f.read_text())
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
pr=load(p/'protocol.json')
assert pr['script']==sha(Path(__file__).with_name('ie_replica.py'))
assert pr['plan']==sha(base/'report/2026-12-31_IE_single_replication.md')
assert pr['parent']==sha(Path(__file__).with_name('ie_single.py'))
assert sha(p/'calibration.json')==load(p/'lock.json')['hash']
cal=load(p/'calibration.json')
past=load(root/'probephase01'/'scale.json')
data=[]
prev=set()
for f in sorted(p.glob('b?_???.json')):
    data.extend(load(f))
    prev.update(z['meta']['hash'] for z in load(old/f.name))
assert len(data)==408 and len({z['meta']['hash'] for z in data}|prev)==816
assert [(z['meta']['split'],z['meta']['index']) for z in data]==[(j,i) for j,n in enumerate([96,96,216]) for i in range(n)]
meta=load(p/'complete.json')
expected=[(meta['ids'][str(i)],s,*v) for z in data for i,s,*v in z['metrics']]
with sqlite3.connect((p/'eval.db').as_uri()+'?mode=ro',uri=True) as con:
    got=con.execute('SELECT run_id,sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse FROM sim_metrics').fetchall()
assert len(expected)==len(got)==len(set(got))==2448 and set(expected)==set(got)
print('DB exact',meta,'max DC',max(x['meta']['dc'] for x in data[192:]))
bg=np.array([r['meta']['bg'] for r in data])
def col(k):
    return np.array([r['meta'][k] for r in data[192:]])
fam,amp,loc=map(col,['family','amp','loc'])
rng=np.random.default_rng(74314)
def bootstrap(cells):
    return np.concatenate([rng.choice(a,(5000,len(a))) for a in cells],1)
null=bootstrap([np.where(bg[96:192]==b)[0]+96 for b in [0,1]])
pos=bootstrap([np.where((fam==f)&(amp==a)&(bg[192:]==b))[0] for f in range(3) for a in [.07,.16] for b in [0,1]])
assert pos.shape==(5000,216)
def rank(x):
    v=abs(x).reshape(408,144)
    return v.max(1),v[192:].argmax(1)%16==loc
def summarize(x,th):
    v,ok=rank(x)
    fp=v[96:192]>th
    hit=(v[192:]>th)&ok
    return dict(fp=int(fp.sum()),fp_texture=int(sum(fp&(bg[96:192]==1))),loc=int(hit.sum()),
          types=[int(sum(hit&(fam==j))) for j in range(3)],far_texture=int(sum(hit&(fam==1)&(bg[192:]==1))))
def report(x,th):
    v,ok=rank(x)
    assert np.isclose(np.sort(v[:96])[-9],th,atol=1e-10,rtol=0)
    roc=summarize(x,np.sort(v[96:192])[-10])
    tn=np.partition(v[null],-10,axis=1)[:,-10]
    h=(v[192:][pos]>tn[:,None])&ok[pos]
    return dict(lock=summarize(x,th),roc=roc),h.reshape(5000,3,72).mean(2)
def methods():
    for key in ['SIM','DC']:
        yield key,[key]
    for n,ids in pr['ids'].items():
        for key in ['front','front9','input3','rg5','linear','relu','native','out9']:
            yield n+'_'+key,[str(i)+'_'+key for i in ids]
res={}
for key,tags in methods():
    a=np.mean([[r['det'][tag] for r in data] for tag in tags],axis=0).reshape(408,3,3,16)
    scale=np.sqrt(np.mean(a[:96]**2,axis=(0,2,3)))
    np.testing.assert_allclose(scale,cal[key]['rms'],atol=1e-11,rtol=0)
    raw,h=report(a,cal[key]['plain'])
    adj,g=report(a/scale[None,:,None,None],cal[key]['scaled'])
    tr=summarize(a/np.array(past[key]['rms'])[None,:,None,None],past[key]['scaled']['locked']['th'])
    ci=np.quantile(g[:,1]-h[:,1],[.00625,.99375])
    res[key]=dict(raw=raw,scaled=adj,old_locked=tr,far_interval=ci.tolist())
    print(key,raw['roc']['types'],adj['roc']['types'],'far CI',ci.round(3),'loc',raw['roc']['loc'],adj['roc']['loc'],
         'lock raw/adj/old fp loc',[(v['fp'],v['loc']) for v in (raw['lock'],adj['lock'],tr)],'texture far',adj['roc']['far_texture'])
dest=p/'summary.json'
if dest.exists():
    assert load(dest)==res
elif '--archive' in sys.argv:
    with dest.open('x') as f:
        json.dump(res,f,allow_nan=False)
