"""Single pass frozen observer control. Explicit execution only."""
from ie_e_noise import (root, setup, kernels, load, cv2, h, save, digest, sample, s,
                        b, c, K, psf, torch, F, np, metrics_for, record)
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import time
from ie_k1_grid import scene

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def feature(z):
    return b.compute_arm_hr_feature('full9', z).mean(0), c.compute_aniso_diff_wiener_9ch(z, known_carriers_cyc_hr=K)


@torch.inference_mode()
def main():
    start = time.time()
    probe = root/'probecontrol01/probes.json'
    ref = load(root/'contextf01/protocol.json')
    assert digest(probe)==ref['probe']
    source = root/'contextk1lock01'
    lock = load(source/'lock.json')
    assert lock['passed']
    for f,value in lock['inputs'].items():
        assert digest(source/f)==value
    refplan = load(source/'protocol.json')
    assert refplan['grid']==digest(Path(__file__).with_name('ie_k1_grid.py'))
    assert refplan['plan']==digest(PROJECT_ROOT/'report/2027-01-01_IE_K1_plan.md')
    p, nets, hashes = setup('contextk1run01')
    assert hashes['173']==ref['weights']['173']
    net = nets[173].eval()
    k = kernels(load(probe))[173]
    cv2.setNumThreads(1)
    h.init()
    names = ['physical','native','out9','front9','rg5','relu','front','llr']
    code = {q.name:digest(q) for q in Path(__file__).parent.glob('*.py')}
    save(p/'protocol.json',dict(plan=digest(PROJECT_ROOT/'report/2027-01-01_IE_K1_plan.md'),
         lock=digest(source/'lock.json'),code=code,probe=digest(probe),weight=hashes['173'],names=names))
    cache = {}
    def capture(key):
        def store(module, inputs, output):
            cache[key] = output.clone()
        return store
    for key,layer in [('rg5',net.body[4]),('relu',net.tail[1]),('last',net.tail[2])]:
        layer.register_forward_hook(capture(key))
    seen, metrics = set(), []
    with ThreadPoolExecutor(6) as pool:
        for j in range(0,256,8):
            rows, jobs = [], []
            for original in load(source/f'c{j}.json'):
                i = original['i']
                if i in lock['excluded']:
                    continue
                pair = original['pair']
                row,gt,t,neg,pos = scene(i,pair)
                row['pair'] = pair
                for field in ('features','amp','dir'):
                    np.testing.assert_allclose(row[field],np.array(original[field])[pair],rtol=0,atol=1e-9)
                if not row['ok']:
                    save(p/'failure.json',row)
                    raise ValueError(i)
                gen = torch.Generator(device='cuda').manual_seed(778100000+i)
                z = torch.poisson(torch.cat([neg,pos])*900,generator=gen)/900
                row['llr'] = torch.cat([(900*(r*(pos/neg).log()-(pos-neg))).sum((1,2,3,4))
                                        for r in z.chunk(2)]).tolist()
                data = (z.cpu().numpy()+.04).astype('f').reshape(4,9,128,128)
                sha = hashlib.sha256(data.tobytes()).hexdigest()
                assert sha not in seen
                seen.add(sha)
                wf,ft = zip(*pool.map(feature,data))
                x = torch.as_tensor(np.stack([np.concatenate([a,psf]) for a in ft]),
                                    device='cuda',dtype=torch.float32).contiguous(memory_format=torch.channels_last)
                cache.clear()
                y = net(x).clip(0,1)
                torch.testing.assert_close(y,cache['last'].clip(0,1))
                front = x[:,3:6].sum(1,keepdim=True)
                maps = [s.physical(z),y[:,0],F.conv2d(y,k['out9'],padding=4)[:,0],
                        F.conv2d(front,k['front9'],padding=4)[:,0],
                        *[F.conv2d(cache[q],k[q])[:,0] for q in ('rg5','relu')],front[:,0]]
                u = torch.as_tensor(t,device='cuda',dtype=torch.float64).repeat(2,1,1)
                scores = torch.stack([(q*u).sum((1,2))/u.square().sum((1,2)) for q in maps],1).cpu().numpy()
                scores = np.column_stack([scores,np.ravel(row.pop('llr'))])
                assert np.isfinite(scores).all()
                rows.append(dict(row,sha=sha,z=scores.tolist()))
                jobs.append(pool.submit(metrics_for,173,1,i,y[:,0].cpu().numpy(),gt,wf))
            for job in jobs:
                metrics.extend(job.result())
            save(p/f'b{j}.json',rows)
            print(j+8,round(time.time()-start),flush=True)
    assert len(metrics)==4*sum(lock['counts'])
    record(p,metrics,{173:net},start)


if __name__=='__main__' and __debug__:
    main()
