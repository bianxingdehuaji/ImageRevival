"""Scene bootstrap and component checks. Summary only written on request."""
import sys, json, hashlib, sqlite3
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
PROJECT_ROOT=Path(__file__).resolve().parents[2]
p=PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(n):return json.loads((p/(n+'.json')).read_text())
pr=read('protocol')
for k,f in [('code',Path(__file__).with_name('ie_g.py')),('plan',PROJECT_ROOT/'report/2027-01-01_IE_G_plan.md'),('probe',p.parent/'probecontrol01/probes.json')]:
    assert hashlib.sha256(f.read_bytes()).hexdigest()==pr[k]
assert (p/'cuts.json').stat().st_mtime_ns<(p/'1_0.json').stat().st_mtime_ns
done=read('complete')
db=sqlite3.connect((p/'eval.db').as_uri()+'?mode=ro',uri=True)
assert dict(db.execute('select run_id,count(*) from sim_metrics group by run_id'))=={v:1280 for v in done['ids'].values()}
db.close()
def fields(t,n):
    a=[z for i in range(0,n,8) for z in read(f'{t}_{i}')]
    assert [v['i'] for v in a]==list(range(8000+t*1000,8000+t*1000+n))
    return a
c=fields(0,256);r=fields(1,192)
assert len(set(v['sha'] for v in c+r))==448
def kernel(z):
    d=z[:,None,1]-z[None,:,0]
    return (d>0)+.5*(d==0)
def auc(z):
    n=len(z)
    return (rankdata(np.concatenate([z[:,0],z[:,1]]),axis=0)[n:].mean(0)-(n+1)/2)/n
rng=np.random.default_rng(981271)
def weights(n):
    w=np.zeros((10000,n))
    for i in range(4):
        j=rng.choice(np.where(np.arange(n)//2%4==i)[0],(10000,n//4))
        np.add.at(w,(np.arange(10000)[:,None],j),1/n)
    return w
W=weights(192);V=weights(96)
def stat(k,w=W):
    return [float(k.mean()),*np.quantile(((w@k)*w).sum(1),[.025,.975]).tolist()]
out={}
for ix,rid in enumerate(['173','138']):
    def extract(rows,key):return np.array([v['runs'][rid][key] for v in rows])
    z=extract(r,'z').reshape(192,2,2,-1)
    parts=extract(r,'parts').reshape(192,2,2,-1)
    cal=extract(c,'z')
    cuts=np.sort(cal,axis=0)[-12]
    np.testing.assert_array_equal(cuts,read('cuts')[ix])
    eq=np.sort(z[:,0],axis=0)[-10]
    k=kernel(z)
    np.testing.assert_allclose(k.mean((0,1)),auc(z),atol=1e-12)
    lock=(z>cuts).sum(0)
    equal=(z>eq).sum(0)
    assert np.all(equal[0]==9)
    a=auc(z)
    gain=(z[:,1]-z[:,0]).mean(0)
    d=parts[:,1]-parts[:,0]
    cancellation=1-np.abs(d.sum(-1))/np.abs(d).sum(-1)
    result=dict(auc=a.tolist(),locked=lock.tolist(),equal=equal.tolist(),gain=gain.tolist(),
        cancelMean=cancellation.mean(0).tolist(),maxerr=float(extract(r+c,'err').max()),methods={})
    print(rid,'AUC near far | locked FP TP / equal TP near | mean gain near far')
    for m,name in enumerate(pr['names']):
        km=k[:,:,:,m]
        result['methods'][name]=dict(nearFar=stat(km[:,:,0]-km[:,:,1]),nearVsNative=stat(km[:,:,0]-k[:,:,0,1]),
            farVsNative=stat(km[:,:,1]-k[:,:,1,1]),nearVsPhys=stat(km[:,:,0]-k[:,:,0,0]))
        print(name,np.round(a[:,m],4),lock[:,0,m],equal[1,0,m],np.round(gain[:,m],4))
    print(result['methods']['probe'],result['methods']['native']['nearFar'])
    removed=z[:,:,:,2,None]-parts
    change=auc(removed[:96])-auc(z[:96,:,:,2])[:,None]
    j=int(change[0].argmax())
    delta=kernel(removed[96:,:,:,j])-k[96:,96:,:,2]
    result.update(selected=j,dev=change.tolist(),heldNear=stat(delta[:,:,0],V),heldFar=stat(delta[:,:,1],V),
        channelGain=d.mean(0).tolist(),corr=[np.corrcoef(z[:,q,l,4],z[:,q,l,5])[0,1] for q in range(2) for l in range(2)])
    print('channel',j,change[0,j],result['heldNear'],result['heldFar'],'cancel',result['cancelMean'],'err',result['maxerr'])
    out[rid]=result
if '--archive' in sys.argv:
    with (p/'summary.json').open('x') as f:json.dump(out,f,allow_nan=False,indent=1)
