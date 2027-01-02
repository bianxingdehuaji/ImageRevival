"""Independent blind spatial triage. Only scalar diagnostics leave GPU."""
from pathlib import Path
import sys
import time
import hashlib
from concurrent.futures import ThreadPoolExecutor
from ie_h1 import root, setup, load, cv2, h, save, digest, s, psf, torch, F, np, metrics_for, record, feature
from ie_cancel import energy, e

PROJECT_ROOT = Path(__file__).resolve().parents[2]
plan = PROJECT_ROOT/'report/2027-01-01_IE_J1_plan.md'
names = ['risk','physical','native','bright','dark','texture','smooth',
         'mod','lowMod','poissonMCNR','lowMCNR']


def blind(raw, y):
    dc = s.intensity(raw)
    physical = energy(s.physical(raw),dc)[:,32:160,32:160]
    native = energy(y,dc)[:,32:160,32:160]
    risk = physical/native.clamp_min(.1).sqrt()
    def full(x):
        return F.interpolate(x[:,None].float(),scale_factor=2,mode='bilinear',align_corners=False)[:,0,64:192,64:192]
    mean = raw.mean((1,2))
    light = e.avg(mean,7)
    texture = (e.avg(mean.square(),7)-light.square()).clamp_min(0).sqrt()
    power = 4*(raw*e.coeff).sum(2).abs().square().mean(1)
    amp = e.avg(power,7).clamp_min(0).sqrt()
    light,texture,mod,mcnr = map(full,(light,texture,amp/light.clamp_min(.01),
                                      amp/(4*light.clamp_min(.01)/(3*900)).sqrt()))
    maps = torch.stack([risk,physical,native,light,-light,texture,-texture,mod,-mod,mcnr,-mcnr],1)
    assert torch.isfinite(maps).all() and (maps.flatten(2).std(2)>0).all()
    order = maps.flatten(2).argsort(dim=2,descending=True,stable=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(2,order,torch.arange(16384,device=y.device).expand_as(order))
    assert ((ranks<1638).sum(2)==1638).all()
    return ranks


@torch.inference_mode()
def run(formal):
    start = time.time()
    if formal:
        dev = root/'contextj1dev01'
        gate = load(dev/'gate.json')
        assert gate['passed'] and gate['script']==digest(Path(__file__)) and gate['plan']==digest(plan)
    p,nets,hashes = setup('contextj2test01' if formal else 'contextj1dev01')
    net = nets[173].eval()
    assert hashes['173']==load(root/'contexti101/protocol.json')['weight']
    cv2.setNumThreads(1)
    h.init()
    sizes = [64,128] if formal else [32,16]
    offsets = [52000,54000] if formal else [50000,51000]
    save(p/'protocol.json',dict(plan=digest(plan),script=digest(Path(__file__)),weight=hashes['173'],
         code={q.name:digest(q) for q in Path(__file__).parent.glob('*.py')},
         names=names,sizes=sizes,offsets=offsets,gate=digest(dev/'gate.json') if formal else None))
    seen,metrics,cal,tests = set(),[],[],[]
    with ThreadPoolExecutor(6) as pool:
        for test,count in enumerate(sizes):
            for bg in range(4):
                for j in range(0,count,8):
                    rows,stacks,targets,truth = [],[],[],[]
                    for i in range(offsets[test]+j,offsets[test]+j+8):
                        base,_,u,ph,xy = h.newscene(bg,3,i)
                        gt = np.stack([base,base+u])[:test+1]
                        assert gt.min()>0 and gt.max()<1 and max(abs(np.array(xy)))<64
                        clean = e.forward(e.gpu(gt),e.gpu(np.tile(ph,(len(gt),1))),.8)
                        gen = torch.Generator(device='cuda').manual_seed(781000000+100000*bg+i)
                        stacks.append(torch.poisson(clean*900,generator=gen)/900)
                        truth.extend(gt)
                        targets.extend([u]*len(gt))
                        rows.append(dict(i=i,bg=bg,xy=xy))
                    raw = torch.cat(stacks)
                    data = (raw.cpu().numpy()+.04).astype('f').reshape(-1,9,128,128)
                    wf,ft = zip(*pool.map(feature,data))
                    x = torch.as_tensor(np.stack([np.concatenate([w,psf]) for w in ft]),
                                        device='cuda',dtype=torch.float32).contiguous(memory_format=torch.channels_last)
                    y = net(x)[:,0].clip(0,1)
                    ranks = blind(raw,y)
                    # Only the offline evaluator has access to xy, sign and target.
                    u = e.gpu(np.stack(targets))
                    score = (u*y).sum((1,2))/u.square().sum((1,2))
                    assert torch.isfinite(score).all()
                    jobs = []
                    for q,row in enumerate(rows):
                        sl = slice(q*(1+test),(q+1)*(1+test))
                        iy,ix = np.floor(np.array(row['xy'])+64).astype(int)
                        sha = hashlib.sha256(data[sl].tobytes()).hexdigest()
                        assert sha not in seen
                        seen.add(sha)
                        row.update(sha=sha,rank=ranks[sl,:,iy*128+ix].tolist(),score=score[sl].tolist())
                        if test:
                            tests.append(row['score'])
                        else:
                            cal.append(row['score'][0])
                        jobs.append(pool.submit(metrics_for,173,bg,row['i'],y[sl].cpu().numpy(),truth[sl],wf[sl]))
                    for job in jobs:
                        metrics.extend(job.result())
                    save(p/f'{test}_{bg}_{j}.json',rows)
                print(test,bg,len(metrics),round(time.time()-start),flush=True)
            if not test:
                cut = sorted(cal,reverse=True)[int(.05*(len(cal)+1))-1]
                save(p/'cut.json',dict(cut=cut))
    assert len(metrics)==4*(sizes[0]+2*sizes[1])
    record(p,metrics,{173:net},start)
    if not formal:
        fp,tp = (np.array(tests)>cut).sum(0).tolist()
        gate = dict(fp=fp,tp=tp,passed=7<=tp<=57 and fp<=12,script=digest(Path(__file__)),plan=digest(plan))
        save(p/'gate.json',gate)
        print(gate)


if __name__=='__main__' and __debug__ and sys.argv[1:] in (['dev'],['test']):
    run(sys.argv[1]=='test')
