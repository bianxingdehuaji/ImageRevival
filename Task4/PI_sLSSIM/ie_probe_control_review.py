"""Audit matched null scales, test-fold power, and mechanism controls."""
from pathlib import Path
import sqlite3,json,hashlib
import numpy as np
p=Path(__file__).resolve().parents[2]/'output/Task4/PI_sLSSIM/archive_records/innovation_ie/probecontrol01'
def read(fn):
    return json.loads((p/fn).read_text(encoding='utf8'))
meta=read('complete.json')
pr=read('protocol.json')
assert hashlib.sha256(Path(__file__).with_name('ie_probe_control.py').read_bytes()).hexdigest()==pr['script']
metrics=[(meta['ids'][str(i)],s,*v) for x in sorted(p.glob('pair??_?.json')) for i,s,*v in read(x.name)['metrics']]
with sqlite3.connect((p/'eval.db').as_uri()+'?mode=ro',uri=True) as con:
    actual=con.execute('SELECT run_id,sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse FROM sim_metrics').fetchall()
assert len(actual)==len(metrics)==len(set(actual))==1296 and set(actual)==set(metrics)
data={(z['run'],z['stage'],z['index']):z for z in read('probes.json')}
assert len(data)==6*9*36
print('DB exact',meta)
np.set_printoptions(precision=5,suppress=True)
for n,ids in pr['ids'].items():
    def vals(k,s):
        return np.array([[data[i,k,j][s] for j in range(36)] for i in ids])
    print(n,'stage G C P L null; calibrated G L null')
    y=vals('rg5','native')
    print('native', y[:, :, 1].mean((0,1)),y[:,:,2,2].mean())
    for k in pr['stages']:
        z=vals(k,'scores')
        m=vals(k,'matched')
        s=vals(k,'scale')
        np.testing.assert_allclose(m[:,:,:,2],z[:,:,:,2]*s[:,:,None]**2,atol=1e-9)
        np.testing.assert_allclose(m[:,:,:,3],1+m[:,:,:,2]-2*m[:,:,:,0],atol=1e-9)
        print(k,np.r_[z[:,:,1].mean((0,1)),z[:,:,2,2].mean(),m[:,:,1,0].mean(),m[:,:,1,3].mean(),m[:,:,2,2].mean()])
    for k,l in [('rg5','input3'),('rg5','front9'),('rg5','linear'),('linear','relu'),('relu','out9'),('rg5','out9')]:
        d=(vals(k,'scores')[:,:,1,1]-vals(l,'scores')[:,:,1,1]).reshape(3,18,2).mean(2)
        print(k,l,'cos diff, positive objects, seeds, families',d.mean().round(5),(d.mean(0)>0).sum(),d.mean(1),d.reshape(3,3,6).mean((0,2)))
old=json.loads((p.parent/'probe01/probes.json').read_text())
print('max rg5 score diff',max(abs(data[z['run'],'rg5',z['index']]['scores'][1][1]-z['scores'][1][1]) for z in old if z['fit']=='obs' and z['stage']=='rg5'))
