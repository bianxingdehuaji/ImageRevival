"""Offline R2 validation. Recompute without loading any model."""
from pathlib import Path
import json,sqlite3,sys,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'output/Task4/PI_sLSSIM/archive_records/r2_pilot01'
def read(s):return json.loads((P/(s+'.json')).read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def stats():
    protocol=read('protocol'); lock=read('lock')
    for name,h in protocol['hashes'].items():
        assert sha((ROOT/'report' if name.endswith('.md') else Path(__file__).parent)/name)==h
    assert lock['code']==sha(Path(__file__).with_name('r2_frozen.py'))
    assert lock['dev']==sha(P/'dev.json')
    assert lock['order']==[173,195,197,219,221,220]
    test=read('test_gate');assert test['gate']['passed']
    raw=set();objs=set();scores=[];es=[];equal=[];fans=[]
    db=sqlite3.connect((P/'eval.db').as_uri()+'?mode=ro',uri=True)
    rows={(i,k):v for i,k,*v in db.execute('select run_id,sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse from sim_metrics')}
    assert len(rows)==db.execute('select count(*) from sim_metrics').fetchone()[0]==4608
    db.close()
    for h,r in enumerate(test['blocks']):
        assert (r['f'],r['i'])==divmod(h,16)
        x=read(f'block{h:02}')
        assert x['block']==h and r['raw']==x['raw']
        raw.update(x['raw']);objs.update(r['object_sha'])
        est=np.array(r['est']);k=np.array(x['injected'])
        np.testing.assert_array_equal(k[:,:3],est[[[0,1,3],[1,0,2],[2,3,1],[3,2,0]]])
        np.testing.assert_array_equal(k[:,3],np.broadcast_to(protocol['K'],(4,3,2)))
        es.append((est-protocol['K'])*256)
        a=np.array(x['scores'])
        assert a.shape==(6,4,4,6) and np.isfinite(a).all()
        assert np.isfinite(x['phase_coh']).all()
        for j in range(4):
            for arm,label in enumerate('ABCT'):
                for l,rid in enumerate(read_ids):
                    np.testing.assert_allclose(rows[rid,f'{h:02}_{j}_{label}'],a[l,j,arm,[0,1,4,5]],rtol=0,atol=1e-10)
            eq=[np.array_equal(k[j,u],k[j,v]) for u,v in [(0,1),(1,2),(0,2)]]
            equal.append(eq)
            if eq[2]:
                assert x['features'][4*j]==x['features'][4*j+2]
                fans.append(float(abs(a[:,j,0]-a[:,j,2]).max()))
        scores.append(a)
    assert len(objs)==96 and len(raw)==192
    assert not raw.intersection(z for b in read('dev')['blocks'] for z in b['raw'])
    e=np.array(es).reshape(192,3,2)
    count=(~np.array(equal)).sum(0).tolist()
    assert count==test['gate']['AB_BC_AC']
    v=np.array(scores).reshape(48,2,3,4,4,6)
    rng=np.random.default_rng(207031)
    idx=(rng.integers(16,size=(10000,3,16))+16*np.arange(3)[None,:,None]).reshape(-1,48)
    def stat(t):
        return [float(t.mean()),*np.percentile(t[idx].mean(1),[2.5,97.5]).tolist()]
    result=dict(gate=test['gate'],bias=e.mean(0).tolist(),std=e.std(0).tolist(),
        maxEqualAC=max(fans,default=None),absolute=v.mean((0,2,3)).tolist(),metrics=lock['metrics'],contrasts={})
    diff=v[:,1]-v[:,0]
    for u,z in [(0,2),(0,1),(1,2),(0,3),(2,3)]:
        d=diff[:,:,:,u]-diff[:,:,:,z]
        b=d[:,:,:,0].mean((1,2))
        result['contrasts']['ABCT'[u]+'ABCT'[z]]=dict(interaction=stat(b),positive=int((b>0).sum()),
            seed=d[:,:,:,0].mean((0,2)).tolist(),family=b.reshape(3,16).mean(1).tolist(),
            leaveFamily=[float(b[np.arange(48)//16!=f].mean()) for f in range(3)],
            models=[stat((v[:,m,:,:,u,0]-v[:,m,:,:,z,0]).mean((1,2))) for m in [0,1]],
            secondary=[stat(d[:,:,:,j].mean((1,2))) for j in range(1,4)])
    a=result['contrasts']
    direct=(v[:,:,:,:,0,0]-v[:,:,:,:,2,0]).mean((2,3))
    np.testing.assert_allclose(direct[:,1]-direct[:,0],(diff[:,:,:,0,0]-diff[:,:,:,1,0]+diff[:,:,:,1,0]-diff[:,:,:,2,0]).mean((1,2)),atol=1e-12)
    t,lo,hi=a['AC']['interaction']
    result['decision']='GO' if (lo>.10 or hi<-.10) and sum(s*t>0 for s in a['AC']['seed'])>=2 and all(s*t>0 for s in a['AC']['leaveFamily']) else ('SMALL' if lo>-.10 and hi<.10 else 'UNRESOLVED')
    print(result['decision'],result['maxEqualAC'],result['std'])
    print('Aniso and C50 rows ABCT, PSNR SSIM HF15 HF22')
    print(np.round(np.array(result['absolute'])[:,:,:4],6))
    for k,d in a.items():
        print(k,np.round(d['interaction'],6),np.round(d['seed'],6),np.round(d['family'],6))
    print(a['AC'])
    if '--save' in sys.argv:
        with (P/'summary.json').open('x') as f:json.dump(result,f,allow_nan=False,indent=1)
if __name__=='__main__':
    read_ids=read('complete')['ids']
    stats()
