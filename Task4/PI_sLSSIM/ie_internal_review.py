"""Numerical checks and prespecified paired comparisons. No model imports or fitting."""
import numpy as np,sys,json,sqlite3,hashlib
from pathlib import Path
src=Path(__file__).resolve()
base=src.parents[2]
root=base/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'
p=root/sys.argv[1]
def read(f):
    return json.loads((p/f).read_text())
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
pr=read('protocol.json')
assert pr['code']==sha(src.with_name('ie_internal.py'))
assert pr['plan']==sha(base/'report/2027-01-01_IE_internal_plan.md')
assert pr['probe']==sha(root/'probecontrol01/probes.json')
rows=[r for b in range(4) for i in (0,8,16) if (p/f'b{b}_{i}.json').exists() for r in read(f'b{b}_{i}.json')]
assert len(set(r['sha'] for r in rows))==len(rows)
print('rows',len(rows))
preview='--preview' in sys.argv
if not preview:
    assert [(r['bg'],r['i']) for r in rows]==[(b,i) for b in range(4) for i in range(24)]
    end=read('complete.json')
    print(end)
    with sqlite3.connect((p/'eval.db').as_uri()+'?mode=ro',uri=True) as db:
        got=db.execute('select run_id,sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse from sim_metrics').fetchall()
        for i,path in db.execute('select run_id,ckpt_path from sim_runs'):
            k=next(j for j in end['ids'] if end['ids'][j]==i)
            assert sha(base/path)==pr['weights'][k]
    expected=[(end['ids'][str(i)],key,*vals) for r in rows for i,key,*vals in r['metrics']]
    assert len(expected)==len(got)==len(set(got))==3456 and set(expected)==set(got)
bg=np.array([r['bg'] for r in rows])
old=np.array([r['i']%3 for r in rows])
new=np.array([(r['i']//2)%4 for r in rows])
rng=np.random.default_rng(77212)
idx=np.concatenate([rng.choice(np.where(bg==b)[0],(10000,sum(bg==b))) for b in np.unique(bg)],1)
def stats(x):
    # scene by seed
    m=x.mean(1)
    ci=np.quantile(m[idx].mean(1),[.00625,.99375])
    return dict(avg=float(m.mean()),ci=ci.tolist(),wins=int(sum(m>0)),seeds=x.mean(0).tolist(),
                new=[float(m[new==j].mean()) for j in range(4)],old=[float(m[old==j].mean()) for j in range(3)])
out={}
for name,keys in pr['ids'].items():
    def get(k):
        z=np.array([[r['runs'][str(i)][k] for i in keys] for r in rows])
        assert np.isfinite(z).all()
        return z
    z=get('layer')
    probe=get('probe')
    tail=get('tail')
    assert z.shape[2:]==(6,13,4) and probe.shape[2:]==(6,8)
    assert np.max(abs(probe))<1.0001 and np.max(z[...,::2])<1.0001
    assert np.max(abs(abs(probe[...,6])-z[...,12,2]))<1e-5
    assert np.max(abs(tail[...,0]+tail[...,1]-tail[...,2]))<1e-3
    assert tail[...,7].max()<1e-4 and tail[...,10].max()<1e-4
    drift=abs(z[:,:,0:2,0,0]-z[:,:,2:4,0,0]).max()
    normdrift=abs(z[:,:,0:2,0,1]/z[:,:,2:4,0,1]-1).max()
    assert max(drift,normdrift)<.001
    print(name,'input phase drift',drift,normdrift,'max errors',tail[...,7].max(),tail[...,10].max())
    parts=dict(phase_checks=[float(drift),float(normdrift)],maxerr=[float(tail[...,7].max()),float(tail[...,10].max())])
    for key,d in [('layer',z),('probe',probe),('tail',tail)]:
        parts[key]=d.mean((0,1)).tolist()
        parts[key+'_seed']=d.mean(0).tolist()
    print('layer',z.mean((0,1))[[0,1,4,5],:,2].round(4))
    print('probe',probe.mean((0,1)).round(4))
    print('tail',tail.mean((0,1))[:2].round(5))
    con={}
    for metric,col in [('roi',2),('all',0),('norm',1)]:
        a=z[...,col]
        if metric=='norm':
            a=np.log(a.clip(1e-16))
        for label,j,k in [('head_rg5',1,6),('rg5_out',6,12),('head_out',1,12),('join_linear',8,9),
                          ('linear_relu',9,10),('relu_pre',10,11),('pre_post',11,12)]:
            delta=a[:,:,:,k]-a[:,:,:,j]
            change=delta[:,:,1::2]-delta[:,:,::2]
            for h,mode in enumerate(['clean','phase','noisy']):
                con[f'{metric}_{mode}_{label}']=stats(change[:,:,h])
            con[f'{metric}_phaseDiff_{label}']=stats(change[:,:,0]-change[:,:,1])
    for j,mode in enumerate(['clean','phase','noisy']):
        for t,fam in enumerate(['old','new']):
            v=probe[:,:,j*2+t]
            for k,label in [(7,'out9'),(1,'front9'),(2,'input3'),(6,'native'),(5,'relu')]:
                con[f'{mode}_{fam}_rg5-{label}']=stats(v[:,:,3]-v[:,:,k])
        delta=probe[:,:,2*j+1]-probe[:,:,2*j]
        con[mode+'_split_change']=stats(delta[:,:,3]-delta[:,:,7])
    parts['contrasts']=con
    for key in ['roi_clean_head_rg5','roi_clean_rg5_out','all_phaseDiff_head_rg5','all_phaseDiff_rg5_out',
                'roi_noisy_head_rg5','roi_noisy_rg5_out','clean_old_rg5-out9','clean_new_rg5-out9','noisy_old_rg5-out9','noisy_new_rg5-out9']:
        print(key,con[key])
    parts['tail_ratio']=np.median(abs(tail[...,2])/np.maximum(tail[...,6],1e-15),axis=(0,1)).tolist()
    parts['family']={k:dict(layer=z[m,:,j].mean((0,1)).tolist(),probe=probe[m,:,j].mean((0,1)).tolist(),
                    tail=tail[m,:,j].mean((0,1)).tolist()) for k,m,j in
                 [('old'+str(i),old==i,0) for i in range(3)]+[('new'+str(i),new==i,1) for i in range(4)]}
    print('retained signed projection',np.round(parts['tail_ratio'],4))
    out[name]=parts
f=p/'summary.json'
if f.exists() and not preview:
    assert read(f.name)==out
elif '--archive' in sys.argv and not preview:
    with f.open('x') as g:
        json.dump(out,g,allow_nan=False)
