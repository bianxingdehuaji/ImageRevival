"""Locked R2 measurement generator and Classic identifiability gate."""
import ast,sys,types,json,hashlib,itertools
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from Task4.PI_sLSSIM import run_c32_suite as c, run_c27_biosr4 as b, audit_c24_4_causal_pairs as opt
P=ROOT/'output/Task4/PI_sLSSIM/archive_records/r2_pilot01'
K=opt.CARRIERS_CYC_PER_HR
prior=b.DEFAULT_CARRIERS_CYC_PER_HR
OTF=opt.build_sim_otf(256)
Y,X=np.indices((256,256))-128
maps=[[j^mask for j in range(4)] for mask in [0,1,3]]
def save(p,x):
    with p.open('x',encoding='utf8') as f:json.dump(x,f,allow_nan=False,indent=1)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fingerprint(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def private(fn,**env):
    return types.FunctionType(fn.__code__,dict(fn.__globals__,**env),fn.__name__,fn.__defaults__)
def extract(f,names,scope):
    tree=ast.parse((HERE/f).read_text(encoding='utf-8-sig'))
    tree.body=[z for z in tree.body if isinstance(z,ast.FunctionDef) and z.name in names]
    assert len(tree.body)==len(names)
    exec(compile(tree,f,'exec'),scope)
# Only the audited pure functions. Avoid creating historical output directories.
scope=dict(b=b,c=c,np=np,private=private,ARM='aniso_diff_wiener')
extract('run_c50_classic.py',('classic','feature'),scope)
def object_hr(rng,f,d):
    theta=np.arctan2(*K[d])+np.deg2rad(rng.uniform(-10,10))
    u=Y*np.sin(theta)+X*np.cos(theta)
    v=Y*np.cos(theta)-X*np.sin(theta)
    phase=2*np.pi*rng.uniform(.242,.278)*u+rng.uniform(0,2*np.pi)
    if f==1:
        n=gaussian_filter(rng.normal(size=u.shape),4.)
        phase+=1.6*n/n.std()
    if f==2:phase+=rng.choice([-1,1])*rng.uniform(.0008,.0018)*v*v
    wave=np.exp(-(Y*Y+X*X)/(2*rng.uniform(38,56)**2))*np.cos(phase)
    bg=gaussian_filter(rng.normal(size=u.shape),2.5,mode='wrap')
    bg-=bg.mean()
    return .5+.26*bg/np.abs(bg).max()+.20*wave
def check(m):
    assert all(sorted(v)==list(range(4)) for v in m)
    assert all([m[a][j] for a in range(3)]==[j,j^1,j^3] for j in range(4))
def block(dev,f,i):
    def rng(p,j):return np.random.default_rng([27010101 if dev else 27010102,f,i,p,j])
    ph=rng(0,0).uniform(0,2*np.pi,3)
    gt=[object_hr(rng(1,j),f,(f+i)%3) for j in range(2)]
    raw=[];clean=[]
    for j in range(4):
        a,z=opt.forward_sim_stack(gt[j//2],OTF,ph,modulation=.8,photons=900,rng=rng(2,j))
        raw.append(a.reshape(9,128,128).astype('f'));clean.append(fingerprint(z))
    assert clean[0]==clean[1]!=clean[2]==clean[3] and len(set(map(fingerprint,raw)))==4
    est=np.stack([scope['classic'](a) for a in raw])
    grid=(est-prior)*256
    assert np.abs(grid).max()<4.0000001 and np.max(np.abs(grid*5-np.rint(grid*5)))<1e-6
    arms=np.stack([est[m] for m in maps]+[np.broadcast_to(K,est.shape)],1)
    for h in range(3):
        assert sorted(map(fingerprint,arms[:,h]))==sorted(map(fingerprint,est))
        np.testing.assert_allclose(K+(est[maps[h]]-K),arms[:,h],rtol=0,atol=1e-12)
    rec=dict(f=f,i=i,axis=(f+i)%3,phase=ph.tolist(),object_sha=list(map(fingerprint,gt)),clean=clean,
             raw=list(map(fingerprint,raw)),est=est.tolist(),errors=(est-K).tolist(),boundary=int((abs(grid)>=4-1e-7).any(2).sum()),
             differences=[int((np.abs(arms[:,u]-arms[:,v]).max((1,2))*256>=.2-1e-7).sum()) for u,v in [(0,1),(1,2),(0,2)]])
    return raw,gt,arms,rec
def feature(raw,k):
    seen=[]
    def cap(*args,**kwargs):
        tri=c.estimate_triad_carriers_2d(*args,**kwargs)
        np.testing.assert_allclose(np.array([v[0] for v in tri]),k,atol=1e-10,rtol=0)
        seen.extend([[float(v[1]),float(v[2])] for v in tri])
        return tri
    ft=private(c.compute_aniso_diff_wiener_9ch,estimate_triad_carriers_2d=cap)(raw,known_carriers_cyc_hr=k)
    assert len(seen)==3 and np.isfinite(ft).all() and np.isfinite(seen).all()
    return ft,seen
def gate(rows):
    n=len(rows)*4
    counts=np.sum([a['differences'] for a in rows],0).tolist()
    edge=sum(a['boundary'] for a in rows)
    return dict(n=n,AB_BC_AC=counts,boundary=edge,axes=3*n,passed=min(counts)>=n/2 and edge<3*n/4)
def hashes():
    files=[HERE/x for x in ['r2_pilot.py','audit_c24_4_causal_pairs.py','run_c50_classic.py','run_c27_biosr4.py','run_c32_suite.py','run_c31_broadnet.py','c25_demod_stem.py']]
    files+=[ROOT/'report'/('2027-01-01_R2_'+x+'.md') for x in ['minimal_plan','pilot_lock']]
    return {a.name:sha(a) for a in files}
if __name__=='__main__':
    check(maps)
    for bad in [[0,0,2,3],[4,5,6,7],[1,0,3,2]]:
        try:check([maps[0],maps[1],bad])
        except AssertionError:continue
        raise RuntimeError('negative control')
    P.mkdir(exist_ok=False)
    save(P/'protocol.json',dict(hashes=hashes(),K=K.tolist(),prior=prior.tolist(),maps=maps))
    rows=[]
    for f,i in itertools.product(range(3),range(2)):
        raw,gt,arms,r=block(True,f,i)
        diff=[]
        for j,a in enumerate(raw):
            ft,_=feature(a,arms[j,0])
            diff.append(float(np.abs(ft-scope['feature'](a,arms[j,0])).max()))
        r['maxerr']=max(diff)
        assert max(diff)<=1e-5
        rows.append(r)
        print(f,i,r['differences'],r['boundary'],flush=True)
    result=gate(rows)
    save(P/'dev.json',dict(gate=result,blocks=rows))
    print(result)

