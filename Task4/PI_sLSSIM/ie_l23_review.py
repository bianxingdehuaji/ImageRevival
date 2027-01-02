"""Rebuild thresholds and proposal reranking, scene-stratified bootstrap."""
import sys,hashlib,json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
PROJECT_ROOT=Path(__file__).resolve().parents[2]
p=PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(n):return json.loads((p/(n+'.json')).read_text(encoding='utf8'))
pr=read('protocol')
assert hashlib.sha256(Path(__file__).with_name('ie_l23.py').read_bytes()).hexdigest()==pr['code']
assert hashlib.sha256((PROJECT_ROOT/'report/2027-01-01_IE_L23_plan.md').read_bytes()).hexdigest()==pr['plan']
def fields(t,n):
    rows=[r for b in range(4) for i in range(0,n,8) for r in read(f'{t}_{b}_{i}')]
    a=np.array([r['peaks'] for r in rows])
    q=np.array([r['proposals'] for r in rows])
    xy=np.array([r['xy'] for r in rows])
    assert a.shape==(n*4,t+1,7,5,3) and np.isfinite(a).all() and np.isfinite(q).all()
    assert np.all(a[:,:,[0,1,4],:,1:]==np.rint(xy[:,None,None,None,:]))
    assert np.allclose(a[:,:,3,0,:],a[:,:,6,0,:])
    assert np.all(np.diff(q[:,:,:,2],axis=2)<=0)
    for k in range(1,5):
        assert (np.linalg.norm(q[:,:,k:k+1,:2]-q[:,:,:k,:2],axis=-1)>12).all()
    value=np.sqrt(q[:,:,:,2:]*q[:,:,:,2:3])
    best=value.argmax(2)
    for j in range(5):
        yx=q[np.arange(4*n)[:,None],np.arange(t+1),best[:,:,j],:2]
        assert np.all(yx==a[:,:,6,j,1:])
    assert np.allclose(value.max(2),a[:,:,6,:,0])
    return a,q,xy,[r['sha'] for r in rows]
cal,_,_,cs=fields(0,96)
test,q,xy,ts=fields(1,128)
assert len(set(cs+ts))==896
assert len(read('complete')['ids'])==2
cal=cal[:,0,:,:,0]
locked=np.sort(cal,0)[-19]
assert np.array_equal(locked,read('cuts'))
neg=test[:,0,:,:,0]
pos=test[:,1,:,:,0]
loc=np.linalg.norm(test[:,1,:,:,1:]-xy[:,None,None,:],axis=-1)<=10
equal=np.sort(neg,0)[-26]
def pair(x,y):
    u,v=int(sum(x&~y)),int(sum(y&~x))
    return [u,v,binomtest(u,u+v).pvalue if u+v else 1.]
def strata(a):
    return dict(bg=a.reshape(4,128).sum(1).tolist(),family=a.reshape(-1,4,2).sum((0,2)).tolist(),amp=a.reshape(-1,2).sum(0).tolist())
res={}
for mode,c in [('locked',locked),('equal',equal)]:
    hit=(pos>c)&loc
    fp=neg>c
    if mode=='equal':assert np.all(fp.sum(0)==25)
    res[mode]={}
    for i,l in enumerate(pr['levels']):
        sub={}
        for j,n in enumerate(pr['channels']):
            h=hit[:,i,j]
            sub[n]=dict(hit=int(h.sum()),fp=int(fp[:,i,j].sum()),loc=int(loc[:,i,j].sum()),det=int((pos[:,i,j]>c[i,j]).sum()),
                        pair=pair(h,hit[:,i,0]),vsfront=pair(h,hit[:,i,max(0,j-1)]),correct=strata(h),false=strata(fp[:,i,j]))
        res[mode][l]=sub
        print(mode,l,hit[:,i].sum(0),fp[:,i].sum(0),loc[:,i].sum(0))
    d=np.linalg.norm(q[:,1,:,:2]-xy[:,None,:],axis=-1)<=10
    recovered=loc[:,6]&~loc[:,6,:1]
    lost=~loc[:,6]&loc[:,6,:1]
    res[mode]['proposals']=dict(ceiling=np.maximum.accumulate(d,axis=1).sum(0).tolist(),
        recover=recovered.sum(0).tolist(),lose=lost.sum(0).tolist(),rerank=(test[:,1,6,:,1:]!=test[:,1,6,:1,1:]).any(2).sum(0).tolist(),
        thresholdLoss=(loc[:,6]&~hit[:,6]).sum(0).tolist())
    assert (loc[:,6]<=d.any(1)[:,None]).all()
print(res['locked']['proposals'])
rng=np.random.default_rng(77403)
def sample(k):
    return (np.arange(4)[None,:,None]*k+rng.integers(k,size=(50,4,k))).reshape(50,-1)
# resample calibration and test within each background independently
def contrasts(h):
    base=h[:,:4]
    # positive values are losses on removing priors
    return np.stack([*h.transpose(1,0,2),base[:,0]-base[:,1],base[:,0]-base[:,2],
                     base[:,1]-base[:,3],base[:,2]-base[:,3],
                     base[:,2]-base[:,1],base[:,0]-base[:,1]-base[:,2]+base[:,3]],1)
boot=[]
for i in range(100):
    cut=np.partition(cal[sample(96)],-19,axis=1)[:,[-19]]
    idx=sample(128)
    boot.append(contrasts(((pos[idx]>cut)&loc[idx]).mean(1)))
boot=np.concatenate(boot)
point=contrasts(((pos>locked)&loc).mean(0)[None])
labels=pr['levels']+['removeShapeKnownXY','removeXYKnownShape','removeXYBlindShape','removeShapeBlindXY','L3minusL2','interaction']
res['bootstrap']={}
for k,ix in [('rate',[0,1,2,3,4]),('vsPhysical',[0,0,0,0,0]),('vsFront',[0,1,1,3,3])]:
    f=lambda z:z if k=='rate' else z-z[:,:,ix]
    res['bootstrap'][k]={l:dict(mean=f(point)[0,i].tolist(),ci=np.quantile(f(boot)[:,i],[.025,.975],axis=0).tolist()) for i,l in enumerate(labels)}
    print(k,np.round(f(point)[0,[0,1,2,3,6,11]][:,[2,4]],3))
if '--archive' in sys.argv:
    with (p/'summary.json').open('x',encoding='utf8') as out:json.dump(res,out,allow_nan=False,indent=1)
