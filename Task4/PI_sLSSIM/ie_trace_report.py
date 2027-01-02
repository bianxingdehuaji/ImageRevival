"""Read-only trace audit. Rows aggregated by Run then orientation and object."""
import sys,json,sqlite3
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parents[2]/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(q):
    return json.loads(q.read_text(encoding='utf8'))
rows=[read(q) for q in sorted(p.glob('p??_?.json'))]
protocol=read(p/'protocol.json')
groups=protocol['groups']
assert [(x['j'],x['r']) for x in rows]==[(i//2,i%2) for i in range(len(rows))]
print('pairs',len(rows))
a=np.abs(np.array([x['phase_errors'][:2] for x in rows]))
print('phase mean/max degrees',np.rad2deg(a.mean((0,1,3))),np.rad2deg(a.max((0,1,3))))
print('abs replay delta max',max(abs(t.get('replay_delta',0)) for x in rows for t in x['net'].values()))
def matrix(row,name):
    if name in row['stages']:
        return [row['stages'][name]]
    return [row['net'][str(i)]['before' if name.endswith('_pre') else 'after'] for i in groups[name.split('_')[0]]]
def get(name,mode):
    return np.array([np.mean([v[mode] for v in matrix(x,name)],axis=0) for x in rows])
names=list(rows[0]['stages'])+list(groups)+[n+'_pre' for n in groups]
print('stage: G cos Power L shiftedG shiftedCos cleanG cleanCos nullPower repeatCross phaseG phaseCos')
for n in names:
    obs=get(n,'observed').mean(0)
    ph=get(n,'phase').mean(0)[:2] if 'phase' in matrix(rows[0],n)[0] else []
    vals=np.r_[obs[:6],get(n,'clean').mean(0)[:2],get(n,'null').mean(0)[2],get(n,'repeat_cross').mean(),ph]
    print(n,' '.join('%.5f'%v for v in vals))
for n,ids in groups.items():
    print(n,'neg,sat',np.mean([[x['net'][str(i)][k] for k in ['neg','sat']] for x in rows for i in ids],0))
    if n=='Full9':
        continue
    front=n[0]+'_in'
    for mode in ['observed','clean','repeat','phase']:
        u=get(front,mode)
        v=get(n,mode)
        print(n,mode,'front gain > net',sum(u[:,0]>v[:,0]),'cos > net',sum(u[:,1]>v[:,1]),'net avg',v.mean(0)[:2])
    print('seed gains',[np.mean([x['net'][str(i)]['after']['observed'][0] for x in rows]) for i in ids])
    if len(rows)==36:
        print('family gains front/net',np.array([get(k,'observed')[:,0].reshape(3,-1).mean(1) for k in (front,n)]))
if (p/'complete.json').exists():
    meta=read(p/'complete.json')
    with sqlite3.connect((p/'trace.db').as_uri()+'?mode=ro',uri=True) as con:
        got=con.execute('SELECT run_id,sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse FROM sim_metrics').fetchall()
    assert len(rows)==36 and len(got)==len(set(got))==3024
    assert set(got)=={(meta['ids'][str(i)],key,*z) for x in rows for i,key,*z in x['metrics']}
    print('exact DB match',meta)
