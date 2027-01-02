"""Read-only audit for IE03. No model or database writer imports."""
from pathlib import Path
import sys,json,sqlite3
import numpy as np
p=Path(__file__).resolve().parents[2]/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(name):
    return json.loads((p/name).read_text(encoding='utf8'))
protocol=read('protocol.json')
rows=[read(x.name) for x in sorted(p.glob('pair*.json'))]
assert [[x['j'],x['r']] for x in rows]==protocol['schedule']
assert len(rows)==36 and len({x['raw_sha'] for x in rows})==36
gate=read('gate.json')
for key,fun in [('dc_rel',max),('dc_upper',max),('full_lower',min)]:
    print(key,fun(x[key] for x in gate))
print('DC',np.mean([x['dc'] for x in rows],axis=0))
def field(key):
    return np.array([[e[key] for e in x['estimate']] for x in rows])
err=np.linalg.norm(field('k')-np.array(protocol['K']),axis=-1)*256
print('k error bins median max, boundary count',np.median(err),err.max(),(np.abs(field('offset_bins'))>=3.99999).any(-1).sum())
coh=1+field('coherence').mean(1).argmin(1)
bad=1+err.mean(1).argmax(1)
idx=np.arange(36)
wins=[]
for name,ids in protocol['runs'].items():
    scores=np.array([x[name] for x in rows])
    assert scores.shape==(36,3,5,3)
    loss,a,res=np.moveaxis(scores,-1,0)
    np.testing.assert_allclose(loss,(1-a)**2+res,atol=1e-9)
    print(name,'base/0/1/2/all; mean L,a,res',scores.mean((0,1)).round(6))
    for s in [1,.5,2]:
        L=((s*a-1)**2+s*s*res).mean(1)
        choice=L[:,:4].argmin(1)
        gain=L[:,0]-L[idx,choice]
        group=gain.reshape(18,2).mean(1)
        if s==1:
            wins.append(choice)
            print('positive gains by seed',np.mean(loss[:,:,0]-loss[idx,:,choice],0))
            print('family means',group.reshape(3,6).mean(1),'gain median max',np.median(gain),gain.max())
            print('chosen counts',np.bincount(choice,minlength=4),'full better',sum(L[:,4]<L[:,0]))
            print('above zero-response loss after repair',sum(L[idx,choice]>=1))
        print('scale, base, gains oracle/fixed/weak/worstK/all',s,L[:,0].mean(),
              gain.mean(),(L[:,0,None]-L[:,1:4]).mean(0).max(),
              (L[:,0]-L[idx,coh]).mean(),(L[:,0]-L[idx,bad]).mean(),(L[:,0]-L[:,4]).mean())
print('different choices',sum(wins[0]!=wins[1]))
m=read('metrics.json')
assert len(set((x[0],x[1]) for x in m))==len(m)==2160
for name,ids in protocol['runs'].items():
    for action in ['base','truth']:
        print(name,action,'PSNR SSIM relL2 WF',np.mean([x[2:] for x in m if x[0] in ids and x[1].endswith(action)],0))
if (p/'complete.json').exists():
    ids=read('complete.json')['ids']
    with sqlite3.connect((p/'ie.db').as_uri()+'?mode=ro',uri=True) as conn:
        got=conn.execute('SELECT run_id,sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse FROM sim_metrics').fetchall()
    assert len(got)==2160 and set(got)=={(ids[str(i)],key,*x) for i,key,*x in m}
    print('DB exact',read('complete.json'))
