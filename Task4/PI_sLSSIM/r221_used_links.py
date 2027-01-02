"""CPU-only cross-archive checks. No historical pipeline imports."""
from r221_used_check import A,D,T,P,sha,j,db
import numpy as np
import json
from pathlib import Path
from collections import Counter

V=D.parent/'v2'
paths={}
def read(rel):
    p=A/rel
    paths[str(rel)]=sha(p)
    return j(p)
def diff(x,y):
    x,y=map(np.asarray,(x,y))
    assert x.shape==y.shape
    return float(abs(x-y).max())
def code(r,name):
    return r['code']==sha(Path(__file__).with_name(name+'.py'))
def main():
    out={}
    weights={r[2]:r[4] for r in read('r221_used_evidence/v1/weights18.json')}
    m=read('c44_oe_bridge/manifest.json')
    for i,r in m['models'].items():assert weights[int(i)]==r['sha']
    for pair in read('c50_classic_aniso/three_seed_summary.json')['pairs']:
        for w in pair['weights']:assert weights[w['run']]==w['sha256']
    identities=read('plan_c_R221/identities.json')
    clean=lambda r:str(r['cell']).replace('-','')
    out['overlap']={t+' vs '+v:sorted({clean(r) for r in identities[t].values()} & {clean(r) for r in identities[v].values()}) for t in ['train','biosr4/train'] for v in ['val','biosr4/val']}
    checks={}
    flips=[]
    for f in sorted((A/'c46_49_pilot/real').glob('*.json')):
        r=read(f.relative_to(A));s=r['split'];n=r['file'];key=f.name
        b=read('c44_oe_bridge/'+s+'/'+key)
        h=read('c36/hifi_transfer/'+key)
        assert r['source']==paths['c44_oe_bridge/'+s+'/'+key] and b['source']==paths['c36/hifi_transfer/'+key]
        folder={'C20':'external_biotisr','BioSR_MT':'biosr4/val'}.get(s,'external_c38')
        assert all(sha(T/folder/t/n)==b[t] for t in ['raw','gt'])
        if s in ['C20','BioSR_MT']:
            c=read('c36/reverse/'+key);tr=read('c36/'+key)['half']
            old=[[u[a] for a in ('two','aniso')] for u in (c,tr)]
        else:
            c=read('c38/exchange/'+key)
            old=[c[a] for a in ('classic','triad')]
        old.append([b['scores']['original'][a] for a in ('Two','Aniso')])
        new=[[r['scores'][z][a] for a in ('Two','Aniso')] for z in ('classic','triad','hifi')]
        q=checks[n]=dict(split=s,copy_max=diff(old,new),C47_code=code(r,'audit_c47_frozen'))
        if s=='C20':
            ph=read('c41/fields/'+key)
            q['C41_code']=code(ph,'audit_c41_conventions')
            q['C41_vs_C44']=diff(ph['scores']['original'],new[2][1])
            q['C41_vs_C36']=diff(ph['scores']['original'],h['aniso'])
            q['C41_diff_error']=abs(q['C41_vs_C36']-ph['diff'])
            q['C50_base']={}
            for ix,folder in enumerate(['','s123/','s2026/']):
                z=read('c50_classic_aniso/'+folder+'external/'+key)
                q['C50_base'][str(ix)]=max(diff(z[k][0],new[t][1][ix]) for t,k in [(0,'classic'),(2,'hifi')])
            alt=r['scores'].get('flip',r['scores']['hifi'])
            if r['weak']:
                k=np.array(r['k']['hifi']);k[r['weak']]*=-1
                assert diff(k,r['k']['flip'])==0
            gap=lambda z:np.mean(np.asarray(z['Aniso'])[:,0]-np.asarray(z['Two'])[:,0])
            flips.append(gap(alt)-gap(r['scores']['classic']))
    assert len(checks)==76 and len(flips)==44
    out.update(links=checks,flip_I=float(np.mean(flips)))
    train={}
    for f in sorted((A/'c52_cross/fields').glob('*.json')):
        r=read(f.relative_to(A));n=r['file']
        assert r['params']==sha(A/'c35/hifi'/f.name)
        assert all(sha(T/'biosr4/val'/t/n)==r[t] for t in ['raw','gt'])
        k=r['k'];assert all(np.asarray(k[t]).shape==(3,2) for t in ('classic','triad','hifi'))
        z=train[n]=dict(code=code(r,'audit_c52_cross'))
        if n in checks:
            src=read('c46_49_pilot/real/'+f.name)
            z['k_max']={t:diff(v,src['k'][t]) for t,v in k.items()}
    assert len(train)==34
    out['C52']=train
    runs=read('c39/summary.json')['runs']
    hashes={i:sha(P/db.execute('select ckpt_path from sim_runs where run_id=?',(i,)).fetchone()[0]) for i in runs.values()}
    expected={k:hashes[i] for k,i in runs.items()}
    for f in (A/'c39/fields/snr_very_low').glob('*.json'):
        assert read(f.relative_to(A))['models']==expected
    data=[]
    for f in sorted((A/'c43/fields').glob('*.json')):
        r=j(f)
        if r['group']!='original':continue
        r=read(f.relative_to(A))
        assert len(r['models'])==6 and all(hashes[int(i)]==v for i,v in r['models'].items())
        data.append(r)
    x=np.asarray([r['scores'] for r in data])
    assert x.shape==(16,2,2,3,5)
    y=(x[:,:,0]-x[:,:,1]).mean(1).mean(1)
    samples=np.random.default_rng(42).integers(16,size=(10000,16))
    ci=np.quantile(y[samples].mean(1),[.025,.975],axis=0)
    ref=read('c43/summary.json')['original']['effect']
    out['C43']=dict(names=[r['name'] for r in data],code=sum(code(r,'audit_c43_noise') for r in data),means=x.mean((0,1,3)).tolist(),ci=ci.tolist(),wins=(y>0).sum(0).tolist(),ties=(y==0).sum(0).tolist(),max_error=max(diff(ci,ref['ci95']),diff(y.mean(0),ref['delta'])))
    out['C39_weights']=hashes
    out['inputs']=paths
    out['script']=sha(Path(__file__))
    out['db']={p.name:sha(p) for p in (P/'db').glob('*.db')}
    print('copy',max(z['copy_max'] for z in checks.values()),'flip',out['flip_I'])
    for k in ['C47_code','C41_code','C41_vs_C44','C41_vs_C36','C41_diff_error']:
        a=[z[k] for z in checks.values() if k in z];print(k,len(a),max(a),sum(bool(x) for x in a))
    print('C50',max(max(z['C50_base'].values()) for z in checks.values() if 'C50_base' in z))
    print('C52',sum(r['code'] for r in train.values()),[r['k_max'] for r in train.values() if 'k_max' in r][:2])
    print('C43',out['C43']['code'],out['C43']['max_error'])
    V.mkdir(exist_ok=True)
    dest=V/'links.json'
    if dest.exists():assert j(dest)==json.loads(json.dumps(out))
    else:
        with dest.open('x',encoding='utf8') as fp:json.dump(out,fp,indent=1,allow_nan=False)
if __name__=='__main__':main()
