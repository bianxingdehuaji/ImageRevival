"""I1 independent feasibility gate. No network or noise generation."""
from pathlib import Path
from ie_e_noise import build, point, e, np, h, torch, X, Y, root, save, digest
import hashlib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
D = (3,10,40)


def scene(i):
    backgrounds,t,ph,xy,ang = build(i)
    unit = t/.08
    base = backgrounds[0]
    g = np.stack([base+.22*point(xy,ang,d) for d in D])
    def render(x):
        return e.forward(e.gpu(x),e.gpu(np.tile(ph,(3,1))),.8)
    a = render(g)
    slope = (render(g+t)-a)/.08
    def distance(x):
        z = a+x[:,None,None,None,None]*slope
        return 450*(z.sqrt()-a.sqrt()).square().sum((1,2,3,4))
    lo = e.gpu(np.full(3,.02))
    hi = e.gpu(np.full(3,.24))
    bounds = torch.stack([distance(lo),distance(hi)])
    for _ in range(42):
        mid = (lo+hi)/2
        less = distance(mid)<1.5
        lo,hi = torch.where(less,mid,lo),torch.where(less,hi,mid)
    amp = mid.cpu().numpy()
    targets = amp[:,None,None]*unit
    gt = np.concatenate([g,g+targets])
    b = render(gt[3:])
    contrib = 450*(b.sqrt()-a.sqrt()).square()
    directions = contrib.sum((2,3,4)).cpu().numpy()
    bh = directions.sum(1)
    region = (Y-xy[0])**2+(X-xy[1])**2<=100
    local = g[:,region]
    bright = []
    for j,d in enumerate(D):
        radius2 = ((Y[::2,::2]+.5-xy[0]-d*np.sin(ang))**2+
                   (X[::2,::2]+.5-xy[1]-d*np.cos(ang))**2)
        bright.append(float(contrib[j].sum((0,1))[e.gpu(radius2<=16).bool()].sum()))
    row = dict(i=i,family=i//2%4,xy=xy,angle=float(ang),amp=amp.tolist(),bounds=bounds.tolist(),
               limits=[float(gt.min()),float(gt.max())],bh=bh.tolist(),dir= directions.tolist(),
               bright=bright,local_mean=local.mean(1).tolist(),local_sd=local.std(1).tolist(),
               norm=np.linalg.norm(targets,axis=(1,2)).tolist(),
               clean_sha=hashlib.sha256(torch.cat([a,b]).cpu().numpy().tobytes()).hexdigest())
    row['ok'] = bool(gt.min()>0 and gt.max()<1 and np.max(abs(bh/1.5-1))<1e-8
                     and (bounds[0]<=1.5).all() and (bounds[1]>=1.5).all())
    return row,gt,targets,a,b


if __name__=='__main__':
    p = root/'contexti1dev01'
    p.mkdir(exist_ok=False)
    save(p/'protocol.json',dict(code=digest(Path(__file__)),draft=digest(PROJECT_ROOT/'report/2027-01-01_IE_I1_draft.md'),
                                start=14000,n=32,target=1.5,required=7))
    h.init()
    rows = [scene(i)[0] for i in range(14000,14032)]
    save(p/'fields.json',rows)
    counts = [sum(v['ok'] for v in rows if v['family']==j) for j in range(4)]
    print(counts, [v['i'] for v in rows if not v['ok']])
    save(p/'gate.json',dict(counts=counts,passed=min(counts)>=7))
