"""Read-only post hoc checks: regenerate only the hash-bound objects, no exposures."""
from pathlib import Path
import ast, json, hashlib, sqlite3
import numpy as np
from scipy.ndimage import gaussian_filter

ROOT=Path(__file__).resolve().parents[2]
p=ROOT/'output/Task4/PI_sLSSIM/archive_records/r2_pilot01'
def read(name):
    return json.loads((p/(name+'.json')).read_text())

protocol=read('protocol')
script=Path(__file__).with_name('r2_pilot.py')
assert hashlib.sha256(script.read_bytes()).hexdigest()==protocol['hashes'][script.name]
K=np.array(protocol['K'])
Y,X=np.indices((256,256))-128
tree=ast.parse(script.read_text())
tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='object_hr']
exec(compile(tree,script.name,'exec'))
blocks=read('test_gate')['blocks']
est=np.array([b['est'] for b in blocks])
print('distinct triples',len(np.unique(est.reshape(-1,6),axis=0)))
print('axis norm bins',np.percentile(np.linalg.norm((est-K)*256,axis=-1),[0,50,95,100]))
print('AC bins',np.percentile(np.linalg.norm((est-est[:,::-1])*256,axis=(-1,-2)),[0,50,95,100]))
with sqlite3.connect((p/'eval.db').as_uri()+'?mode=ro',uri=True) as db:
    scores={(i,n):v for i,n,v in db.execute('select run_id,sample_name,model_psnr from sim_metrics')}
gaps=[]; baselines=[];delta=[]
for b,row in enumerate(blocks):
    for j in range(2):
        rng=np.random.default_rng([27010102,row['f'],row['i'],1,j])
        gt=object_hr(rng,row['f'],row['axis'])
        assert hashlib.sha256(gt.tobytes()).hexdigest()==row['object_sha'][j]
        base=-10*np.log10(np.mean((gt-.5)**2))
        baselines.append(base)
        delta.extend(scores[i,f'{b:02}_{r}_{a}']-base for i in range(1,7) for r in [2*j,2*j+1] for a in 'ABCT')
    gaps.append([np.mean([scores[i+3,f'{b:02}_{r}_{a}']-scores[i,f'{b:02}_{r}_{a}'] for i in [1,2,3] for r in range(4)]) for a in 'ABCT'])
g=np.array(gaps)
print('database gaps',g.mean(0),'interaction',np.mean(g[:,0]-g[:,2]))
print('constant mean, min, max',np.mean(baselines),min(baselines),max(baselines))
print('network excess min, max, wins',min(delta),max(delta),sum(np.array(delta)>0))
