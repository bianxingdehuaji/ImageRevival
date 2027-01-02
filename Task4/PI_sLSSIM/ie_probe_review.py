"""Read-only audit of cross-family probes and feature intervention scores."""
from pathlib import Path
import json,sys,sqlite3,hashlib
import numpy as np

root=Path(__file__).resolve().parents[2]/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'
def load(p):
    return json.loads(p.read_text(encoding='utf8'))


def audit(tag):
    path=root/tag
    meta=load(path/'protocol.json')
    end=load(path/'complete.json')
    script=Path(__file__).with_name('ie_'+tag[:-2]+'.py')
    assert hashlib.sha256(script.read_bytes()).hexdigest()==meta['script']
    data=[load(path/f'pair{j:02}_{r}.json') for j in range(18) for r in range(2)]
    expected=[(end['ids'][str(i)],key,*v) for row in data for i,key,*v in row['metrics']]
    with sqlite3.connect((path/'eval.db').as_uri()+'?mode=ro',uri=True) as db:
        got=db.execute('SELECT run_id,sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse FROM sim_metrics').fetchall()
    assert len(expected)==len(got)==len(set(got))==meta['count'] and set(got)==set(expected)
    print(tag,meta['count'],'exact',end)
    return path,meta,data


def mean_gap(x):
    a=x.reshape(18,2).mean(1)
    return (round(a.mean(),5),int((a>0).sum()),np.round(a.reshape(3,6).mean(1),4).tolist())


def probes(tag):
    p,meta,data=audit(tag)
    stats=load(p/'probes.json')
    scores={(v['run'],v['stage'],v['fit'],v['index']):v['scores'] for v in stats}
    assert len(scores)==len(stats)==36*6*8*2
    for n,ids in meta['ids'].items():
        native=np.array([[x['native'][str(i)] for x in data] for i in ids])
        print(n,'native G,C,P,L',native.mean((0,1)))
        for fit,k in [('obs',1),('clean',2)]:
            print(fit,'stage G,C,P,L,null power')
            bank={}
            for stage in meta['stages']:
                z=np.array([[scores[i,stage,fit,j] for j in range(36)] for i in ids])
                assert np.isfinite(z).all()
                np.testing.assert_allclose(z[:,:,:,3],1+z[:,:,:,2]-2*z[:,:,:,0],atol=1e-8)
                bank[stage]=z
                print(stage,np.round(np.r_[z[:,:,k].mean((0,1)),z[:,:,3,2].mean()],5))
            for name in ['input','head','rg3','rg5','joined','relu']:
                z=bank[name]
                print(name,'C minus out3',mean_gap((z[:,:,k,1]-bank['out3'][:,:,k,1]).mean(0)),
                    'L saved',mean_gap((bank['out3'][:,:,k,3]-z[:,:,k,3]).mean(0)),
                    'seed C',z[:,:,k,1].mean(1))
            if k==1:
                # Ideal retrospective rescaling for the same null power, no tuning or selection.
                for name in ['input','rg5','relu','out3']:
                    z=bank[name]
                    s=np.sqrt(native[:,:,3,2].mean()/z[:,:,3,2].mean())
                    v=z[:,:,1].mean((0,1))
                    print(name,'matched null G,L',s*v[0],1+s*s*v[2]-2*s*v[0])
                print('relu minus out3 cosine gap per seed',(bank['relu'][:,:,1,1]-bank['out3'][:,:,1,1]).mean(1))


def context(tag):
    p,meta,rows=audit(tag)
    for n,ids in meta['ids'].items():
        a=np.array([x[n] for x in rows])
        y=np.array([[x['net'][str(i)]['physical'] for x in rows] for i in ids])
        print(n,'physical base half weakbg; front and net')
        print(a.mean(0),y.mean((0,1)))
        print('weak background gain change',mean_gap((y[:,:,2,0]-y[:,:,0,0]).mean(0)))
        print('half contrast gain change',mean_gap((y[:,:,1,0]-y[:,:,0,0]).mean(0)))
        for idx,case in enumerate(meta['cases'][n]):
            z=np.array([[x['net'][str(i)]['parts'][idx] for x in rows] for i in ids])
            assert np.isfinite(z).all()
            if idx==0:
                np.testing.assert_allclose(z[:,:,1,0],y[:,:,0],atol=2e-5)
            print(case,'pre G and cos',z[:,:,0,:,:2].mean((0,1)).flatten(),'post G',z[:,:,1,:,0].mean((0,1)))
            if idx>=3:
                print('low minus high abs pre gain',mean_gap((np.abs(z[:,:,0,1,0])-np.abs(z[:,:,0,0,0])).mean(0)),
                      'rms response',np.sqrt(z[:,:,0,:,2].mean((0,1))))


np.set_printoptions(precision=5,suppress=True)
for tag in sys.argv[1:]:
    (probes if tag.startswith('probe') else context)(tag)
