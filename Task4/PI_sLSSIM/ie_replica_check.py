"""Independent CPU verification of every noise draw; actual photon distances."""
from ie_single import np,root,sys,load,save,hashlib,sample,opt,OTF
from ie_axis_dev import private


class Random:
    @staticmethod
    def default_rng(seed):
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence([74311+seed[0]-74211,seed[1]])))


class NP:
    random=Random
    def __getattr__(self,k):
        return getattr(np,k)


class Check:
    @staticmethod
    def forward_sim_stack(x,h,ph,**kw):
        _,y=opt.forward_sim_stack(x,h,ph)
        if 'rng' not in kw:
            return y,y
        g=kw['rng']
        shot=g.poisson(450*(y-.04))
        # Avoid double rounding relative to float64 generator.
        return .04+shot/450.,y


gen=private(sample,np=NP(),opt=Check)
p=root/sys.argv[1]
rows=[r for f in sorted(p.glob('b?_???.json')) for r in load(f)]
assert len(rows)==408
result=[]
for row in rows:
    m=row['meta']
    u,x,t,raw=gen(m['split'],m['index'])
    assert u['hash']==m['hash']==hashlib.sha256(raw.tobytes()).hexdigest()
    if m['split']==2:
        ph=np.array(m['ph'])
        signal=opt.forward_sim_stack(x,OTF,ph)[1]-.04
        ref=opt.forward_sim_stack(x-t,OTF,ph)[1]-.04
        value=float(np.sum((np.sqrt(signal*450)-np.sqrt(ref*450))**2)/2)
        np.testing.assert_allclose(value,m['bh']/2,rtol=1e-10)
        result.append(dict(index=m['index'],bh450=value))
print('408 raw hashes exact; 216 distances checked',min(z['bh450'] for z in result))
q=p/'bh450.json'
if q.exists():
    assert load(q)==result
elif '--archive' in sys.argv:
    save(q,result)
