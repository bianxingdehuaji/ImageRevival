"""Read-only joint checks. Fixed run identifiers, no imports of training code."""
from pathlib import Path
import sqlite3,json
import numpy as np

root=Path(__file__).resolve().parents[2]/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'
def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def data(tag,db,n):
    p=root/tag
    meta=read(p/'complete.json')
    rows=[read(q) for q in sorted(p.glob('p??_?.json'))]
    assert [[x['j'],x['r']] for x in rows]==[[i//2,i%2] for i in range(36)]
    with sqlite3.connect((p/db).as_uri()+'?mode=ro',uri=True) as con:
        got=con.execute('SELECT run_id,sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse FROM sim_metrics').fetchall()
    assert len(got)==len(set(got))==n
    assert set(got)=={(meta['ids'][str(i)],key,*z) for x in rows for i,key,*z in x['metrics']}
    print(tag,'exact',meta)
    return rows


trace=data('trace01','trace.db',3024)
layers=data('layer01','layers.db',864)
low=data('low02','low.db',432)
np.set_printoptions(precision=5,suppress=True)
print('max pixel identity error',max(v['err'] for z in layers for v in z['net'].values()))
for n,ids in [('Two',['138','141','142']),('Aniso',['173','195','197'])]:
    print(n)
    g=np.array([[z['net'][i]['gains'] for i in ids] for z in layers])
    np.testing.assert_allclose(g[:,:,:,:7].sum(-1),g[:,:,:,7],atol=1e-5)
    al=np.array([[z['net'][i]['alignment'] for i in ids] for z in layers])
    l=np.array([[z['net'][i] for i in ids] for z in low])
    front=np.array([z[n] for z in low])[:,0]
    print('low input gain, output stats',front.mean(),l.mean((0,1)))
    hi=np.array([z['stages'][n[0]+'_in']['clean'][0] for z in trace])
    for m,k in enumerate(['observed','clean']):
        v=g[:,:,m,:]
        amp=np.array([[z['net'][i]['after'][k][0] for i in ids] for z in trace])
        print(k,'FP32-BF16 mean and max abs',np.abs(v[:,:,8]-amp).mean(),np.abs(v[:,:,8]-amp).max())
        print('gains',v.mean((0,1)),'seed skip/pre',v.mean(0)[:,[0,7]])
        print('alignment',al[:,:,m,:].mean((0,1)))
        print('lower pre than skip pairs',sum(v[:,:,7].mean(1)<v[:,:,0].mean(1)))
    clean=g[:,:,1,8].mean(1)
    print('clean low>high',sum(l[:,:,0].mean(1)>clean),'gain ratios pooled low/high',
          l[:,:,0].mean()/front.mean(),clean.mean()/hi.mean())
    for cond in ('observed','clean','repeat'):
        a=np.array([z['stages'][n[0]+'_in'][cond] for z in trace])
        y=np.array([[z['net'][i]['after'][cond] for i in ids] for z in trace]).mean(1)
        print(cond,'front higher cosine using half shift',sum(a[:,5]>y[:,5]),
              'mean L before/after',a[:,3].mean(),y[:,3].mean())
    print('noisy front to net cosine delta min over object',
          min(np.mean([z['stages'][n[0]+'_in']['observed'][1]-np.mean([z['net'][i]['after']['observed'][1] for i in ids]) for z in trace[j:j+2]]) for j in range(0,36,2)))
