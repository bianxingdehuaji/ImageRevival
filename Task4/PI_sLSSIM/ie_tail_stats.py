"""All fixed maps, no model selection. Resample within background."""
from pathlib import Path
import numpy as np
import sys,json,hashlib,sqlite3
PROJECT_ROOT=Path(__file__).resolve().parents[2]
root=PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'
p=root/sys.argv[1]
def read(name):return json.loads((p/(name+'.json')).read_text(encoding='utf8'))
pr=read('protocol')
assert hashlib.sha256(Path(__file__).with_name('ie_tail.py').read_bytes()).hexdigest()==pr['code']
assert hashlib.sha256((PROJECT_ROOT/'report/2027-01-01_IE_tail_plan.md').read_bytes()).hexdigest()==pr['plan']
names=['physical']+[n+'_'+v for n in ['T','A'] for v in pr['stages']]
rows=[r for b in range(4) for i in range(0,256,8) for r in read(f'{b}_{i}')]
assert len(set(z['sha'] for z in rows))==1024
assert [z['i'] for z in rows]==list(range(16000,16256))*4
db=sqlite3.connect((p/'eval.db').resolve().as_uri()+'?mode=ro',uri=True)
assert len(read('complete')['ids'])==2 and db.execute('select count(*) from sim_metrics').fetchone()[0]==3072
db.close()
a=np.array([r['v'][0] for r in rows])
v=np.array([r['v'] for r in rows if len(r['v'])==5])
assert a.shape==(1024,17,8) and v.shape==(128,5,17,8) and np.isfinite(v).all() and np.isfinite(a).all()
np.testing.assert_allclose((a[:,:,0]-1)/a[:,:,3],a[:,:,4],rtol=1e-5)
rng=np.random.default_rng(77604)
out={'names':names,'q':{},'contrasts':{}}
cmp=[[4,2],[12,10],[4,0],[12,0],[7,4],[15,12]]
def delta(x):return np.stack([x[...,i]-x[...,j] for i,j in cmp],axis=-1)
def sample(n,reps):
    return (np.arange(4)[None,:,None]*n+rng.integers(n,size=(reps,4,n))).reshape(reps,-1)
for key,i in [('peak',0),('spatialStd',3),('standardPeak',4),('rms',6),('center',7)]:
    x=a[:,:,i]
    out['q'][key]=np.quantile(x,[.5,.95,.99],axis=0).tolist()
    if i not in (0,4):continue
    print(key,np.round(np.array(out['q'][key])[:,[0,2,4,7,10,12,15]],3))
    ci=[]
    for _ in range(80):
        ix=sample(256,50)
        # Only seven channels used for registered contrasts
        t=np.zeros((2,50,17))
        for j in set(sum(cmp,[])):
            t[:,:,j]=np.quantile(x[:,j][ix],[.95,.99],axis=1)
        ci.append(delta(t))
    boot=np.concatenate(ci,axis=1)
    out['contrasts'][key]=dict(pair=cmp,value=delta(np.quantile(x,[.95,.99],axis=0)).tolist(),
        ci=np.quantile(boot,[.025,.975],axis=1).tolist(),familyCI=np.quantile(boot,[.00625,.99375],axis=1).tolist())
    print(key,'CI',np.round(out['contrasts'][key]['ci'],3))
def near(x,y):return np.linalg.norm(x-y,axis=-1)<=10
peaks=v[:,:,:,1:3]
same=near(peaks[:,0],peaks[:,4])
clean=near(peaks[:,0],peaks[:,2])
perm=np.roll(peaks[:,4].reshape(4,32,17,2),1,axis=1).reshape(128,17,2)
cross=near(peaks[:,0],perm)
out['agreement']=dict(repeat=same.sum(0).tolist(),clean=clean.sum(0).tolist(),other=cross.sum(0).tolist())
out['bg95']=np.quantile(a[:,:,0].reshape(4,256,17),.95,axis=1).tolist()
out['over95']=(a[:,:,0]>np.quantile(a[:,:,0],.95,axis=0)).reshape(4,256,17).sum(1).tolist()
# normalized 13x13 support near boundary of search square
out['rim']=(np.abs(a[:,:,1:3]).max(2)>=88).sum(0).tolist()
g=v[:,:,:,5]
x,y,b,t,r=g.transpose(1,0,2)
signal=t-b
pair=y-x
repeat=(r-x)/np.sqrt(2)
rms=lambda x:np.sqrt((x*x).mean(0))
def compare(z,w):
    return dict(signed=(z>w).sum(0).tolist(),absolute=(abs(z)>abs(w)).sum(0).tolist())
out['gain']=dict(cleanMean=signal.mean(0).tolist(),repeatRMS=rms(repeat).tolist(),backgroundRMS=rms(b).tolist(),
                 residualRMS=rms(x-b).tolist(),snr=(signal.mean(0)/rms(repeat)).tolist(),
                 repeatCorr=[float(np.corrcoef(x[:,j],r[:,j])[0,1]) for j in range(17)],
                 native=compare(y,x),subtractClean=compare(y-b,x-b),subtractRepeat=compare(y-r,x-r),
                 clean=compare(t,b),pair=compare(pair,np.zeros_like(pair)))
for j in range(17):
    print(names[j],*[round(out['gain'][k][j],3) for k in ['snr','backgroundRMS','repeatRMS','repeatCorr']],int(same[:,j].sum()),int(clean[:,j].sum()),out['rim'][j])
if '--archive' in sys.argv:
    with (p/'summary.json').open('x',encoding='utf8') as f:json.dump(out,f,allow_nan=False,indent=1)
