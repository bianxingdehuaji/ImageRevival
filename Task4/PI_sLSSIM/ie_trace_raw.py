"""Measurement-space diagnostics on identical IE03 pairs. CPU only."""
from ie_axis_dev import (root,Path,np,save,digest,sys,inputs,OTF,opt,c,b,load,hashlib)


def prep(z):
    r=z.astype(float).reshape(3,3,128,128)
    sub=np.maximum(r-np.percentile(r,1,axis=(1,2,3),keepdims=True),0.)
    m=sub.mean(axis=(1,2,3),keepdims=True)
    eq=sub*np.clip(m.mean()/(m+1e-8),.5,2)
    return [r,sub,eq,c._gentle_equalize_minmax(z).reshape(r.shape),b.norm_raw_01(z).reshape(r.shape)]


def ac(x):
    return (x*np.exp(-2j*np.pi*np.arange(3)/3)[None,:,None,None]).mean(1)


def measure(x,t):
    v=ac(x[0]-x[1])
    dot=np.sum((v*t.conj()).real)
    return [float(dot/np.sum(np.abs(t)**2)),float(dot/np.sqrt(np.sum(np.abs(t)**2)*np.sum(np.abs(v)**2)))]


def main(tag):
    assert tag.isalnum() and tag.startswith('raw')
    path=root/tag
    path.mkdir(exist_ok=False)
    names=['raw','subtract','two_eq','aniso_eq','full9_norm']
    results=[]
    for j in range(18):
        for r in range(2):
            xs,raw,q=inputs(j,r)
            assert hashlib.sha256(raw.tobytes()).hexdigest()==load(root/'dev01'/f'pair{j:02}_{r}.json')['raw_sha']
            clean=np.array([opt.forward_sim_stack(x,OTF,np.array(q['ph']))[1] for x in xs]).reshape(raw.shape).astype('f')
            t=ac((clean[0].astype(float)-clean[1]).reshape(3,3,128,128))
            results.append([[measure(x,t) for x in zip(*map(prep,stack))] for stack in (raw,clean)])
    save(path/'scores.json',dict(script=digest(Path(__file__)),stages=names,rows=results))
    print(names,'mean observed then clean gain/cosine',np.array(results).mean(0))


if __name__=='__main__':
    main(sys.argv[1])
