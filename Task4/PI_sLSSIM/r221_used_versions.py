"""Isolate archived score-version differences without recalculating predictions."""
from r221_used_links import V,read,code,paths
from r221_used_check import A,T,D,P,j,sha
import numpy as np
import json
from pathlib import Path

def main():
    versions={}
    gaps=[]
    for name in sorted(j(D/'source_fields.json')['C20']):
        key=name+'.json'
        h=read('c36/hifi_transfer/'+key)
        c=read('c36/reverse/'+key)
        ph=read('c41/fields/'+key)['scores']['original']
        b=read('c44_oe_bridge/C20/'+key)['scores']['original']
        for i,prefix in enumerate(['','s123/','s2026/']):
            r=read('c50_classic_aniso/'+prefix+'external/'+key)
            assert r['classic'][0]==c['aniso'][i] and r['hifi'][0]==h['aniso'][i]
        mean=lambda x:float(np.mean(np.asarray(x)[:,0]))
        base=mean(c['aniso'])-mean(c['two'])
        variants=[base,mean(b['Aniso'])-mean(b['Two']),mean(ph)-mean(b['Two']),mean(h['aniso'])-mean(h['two'])]
        versions[name]=variants
        gaps.append(variants)
    g=np.array(gaps)
    summary=[]
    for v in g.T[1:]:
        summary.append(dict(I=float(np.mean(v-g[:,0])),sign_changes_vs_C44=int(sum(np.sign(v)!=np.sign(g[:,1]))),
                            max_gap_shift=float(max(abs(v-g[:,1]))),min_abs_gap=float(min(abs(v)))))
    meta=read('c53_bsim/inputs.json')
    assert len(meta)==8 and len({tuple(r['roi']) for r in meta.values()})==1
    for k,r in meta.items():
        path='c53_bsim/fields/'+k+'.json'
        z=read(path);support=read('c53_bsim/support/'+k+'.json')
        assert z['sha']==r['sha256']==sha(T/'external_c53/raw'/(k+'.tif'))
        assert code(z,'audit_c53_bsim') and code(support,'audit_c53_support')
        assert support['source']==paths[path]
        assert z['runs']['Two']==[138,141,142] and z['runs']['Aniso']==[173,195,197]
    out=dict(versions=versions,summary=summary,inputs=paths,script=sha(Path(__file__)),
             prior_changes=[k for k,h in j(D/'end.json')['hashes'].items() if sha(P/k)!=h])
    print(summary,out['prior_changes'])
    dest=V/'versions.json'
    if dest.exists():assert j(dest)==out
    else:
        with dest.open('x',encoding='utf8') as f:json.dump(out,f,indent=1,allow_nan=False)
if __name__=='__main__':main()
