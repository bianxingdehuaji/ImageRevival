"""K1 angle selection from expected exposures only."""
from ie_i1_physics import build, point, e, np, h, torch, X, Y, root, save, digest
from pathlib import Path
import hashlib

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def choose(v):
    # Maximum contrast under fixed nuisance calipers. No response scores.
    x = np.array(v)
    cost = np.abs(x[:,None,1:]-x[None,:,1:]) / [.005,.005,.02,.02]
    gap = x[:,None,0]-x[None,:,0]
    allowed = (cost.max(2)<=1)&(gap>0)
    if not allowed.any():
        return []
    return list(map(int,np.unravel_index(np.where(allowed,gap,-1).argmax(),gap.shape)))


def scene(i,selected=None):
    backgrounds,t,ph,xy,ang = build(i)
    unit = t/.08
    base = backgrounds[0]
    ids = list(range(48)) if selected is None else selected
    n = len(ids)
    angles = ang+np.array(ids)*np.pi/24
    spots = np.stack([point(xy,a,3) for a in angles])
    g = base+.22*spots
    def render(x):
        return e.forward(e.gpu(x),e.gpu(np.tile(ph,(n,1))),.8)
    a = render(g)
    slope = (render(g+t)-a)/.08
    lo,hi = e.gpu(np.full(n,.02)),e.gpu(np.full(n,.24))
    for _ in range(39):
        mid = (lo+hi)/2
        less = 450*((a+mid[:,None,None,None,None]*slope).sqrt()-a.sqrt()).square().sum((1,2,3,4))<1.5
        lo,hi = torch.where(less,mid,lo),torch.where(less,hi,mid)
    amp = mid.cpu().numpy()
    targets = amp[:,None,None]*unit
    gt = np.concatenate([g,g+targets])
    b = render(gt[n:])
    contribution = 450*(b.sqrt()-a.sqrt()).square()
    directions = contribution.sum((2,3,4)).cpu().numpy()
    bh = directions.sum(1)
    weights = np.exp(-((Y[None,::2,::2]+.5-xy[0]-3*np.sin(angles[:,None,None]))**2+
                       (X[None,::2,::2]+.5-xy[1]-3*np.cos(angles[:,None,None]))**2)/8)
    overlap = (weights*contribution.sum((1,2)).cpu().numpy()).sum((1,2))/bh
    brightness = (weights*a.mean((1,2)).cpu().numpy()).sum((1,2))/weights.sum((1,2))
    spot = spots-spots.min((1,2),keepdims=True)
    avg = lambda img: (spot*img).sum((1,2))/spot.sum((1,2))
    features = np.column_stack([overlap,avg(base),brightness,avg(unit),avg(unit**2)]).tolist()
    row = dict(i=i,family=i//2%4,xy=xy,angle=float(ang),amp=amp.tolist(),
               limits=[float(gt.min()),float(gt.max())],bh=bh.tolist(),dir=directions.tolist(),
               features=features,norm=np.linalg.norm(targets,axis=(1,2)).tolist(),
               clean_sha=hashlib.sha256(torch.cat([a,b]).cpu().numpy().tobytes()).hexdigest())
    row['ok'] = bool(gt.min()>0 and gt.max()<1 and np.max(abs(bh/1.5-1))<1e-8)
    return row,gt,targets,a,b


def screen(p,start,n):
    rows = []
    for i in range(start,start+n):
        v = scene(i)[0]
        v['pair'] = choose(v['features'])
        rows.append(v)
        if len(rows)%8==0:
            save(p/f'c{len(rows)-8}.json',rows[-8:])
    counts = [sum(bool(v['pair']) and v['ok'] for v in rows if v['family']==j) for j in range(4)]
    save(p/'gate.json',dict(counts=counts,passed=sum(counts)==n))
    print(counts,flush=True)
    return rows


if __name__=='__main__':
    p = root/'contextk1dev02'
    p.mkdir(exist_ok=False)
    save(p/'protocol.json',dict(code=digest(Path(__file__)),start=17000,n=32))
    h.init()
    screen(p,17000,32)
