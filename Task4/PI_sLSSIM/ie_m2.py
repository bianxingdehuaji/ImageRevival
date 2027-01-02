"""M2 common native observer, one forward per exposure and parent."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time
import hashlib
from ie_i1_physics import scene
from ie_e_noise import (root, kernels, load, cv2, h, save, digest, s, b, c, K, psf,
                        torch, F, np, metrics_for, record)
from ie_probe import two
from audit_c44_bridge import source, model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
parents = {136:'full9',137:'dfcan_1x',138:'sim_demod_rcan',199:'multi_wiener',173:'aniso_diff_wiener'}
names = ['physical','Full9','DFCAN','Two','MW','Aniso','LLR','Demod','W05','W04','Two9','Aniso9']


def features(z):
    full = b.compute_arm_hr_feature('full9',z)
    return {136:full,138:two(z,K,0,0.),199:c.compute_multi_wiener_9ch(z,known_carriers_cyc_hr=K),
            173:c.compute_aniso_diff_wiener_9ch(z,known_carriers_cyc_hr=K)}


@torch.inference_mode()
def main():
    start = time.time()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    h.init()
    probe = root/'probecontrol01/probes.json'
    assert digest(probe)==load(root/'contexti101/protocol.json')['probe']
    ks = kernels(load(probe))
    manifest = load(root.parent/'c44_oe_bridge/manifest.json')['models']
    hashes,nets = {},{}
    for rid,arm in parents.items():
        path = source(rid)[1]
        hashes[rid] = digest(path)
        ref = manifest[str(rid)]['sha'] if rid!=137 else 'b997139c5448f4fc4dd29ce1de166c2f7fb45bb8d4cfb8111b93640a5cd5d526'
        assert hashes[rid]==ref
        state = torch.load(path,map_location='cpu',weights_only=True)
        assert state['arm']==arm and state['seed']==42
        nets[rid] = model(rid).eval()
    p = root/'contextm201'
    p.mkdir(exist_ok=False)
    save(p/'protocol.json',dict(plan=digest(PROJECT_ROOT/'report/2027-01-01_IE_M2_plan.md'),
        code={q.name:digest(q) for q in Path(__file__).parent.glob('*.py')},
        probe=digest(probe),weights=hashes,parents=parents,names=names))
    metrics,seen = [],set()
    with ThreadPoolExecutor(6) as pool:
        for offset in range(0,256,8):
            rows,jobs = [],[]
            for i in range(22000+offset,22008+offset):
                row,gt,t,neg,pos = scene(i)
                rows.append(row)
                if not row['ok']:
                    continue
                neg,pos = neg[::2],pos[::2]
                gen = torch.Generator(device='cuda').manual_seed(778100000+i)
                raw = torch.poisson(torch.cat([neg,pos])*900,generator=gen)/900
                llr = torch.cat([(900*(r*(pos/neg).log()-(pos-neg))).sum((1,2,3,4)) for r in raw.chunk(2)])
                data = (raw.cpu().numpy()+.04).astype('f').reshape(4,9,128,128)
                sha = hashlib.sha256(data.tobytes()).hexdigest()
                assert sha not in seen
                seen.add(sha)
                ft = list(pool.map(features,data))
                wf = [q[136].mean(0) for q in ft]
                inputs,images = {},{}
                for rid,net in nets.items():
                    if rid!=137:
                        inputs[rid] = torch.as_tensor(np.stack([np.concatenate([v[rid],psf]) for v in ft]),
                            device='cuda',dtype=torch.float32).contiguous(memory_format=torch.channels_last)
                    x = inputs[136 if rid==137 else rid]
                    out = net(x)[:,0].clip(0,1)
                    assert out.shape==(4,256,256)
                    images[rid] = out
                    jobs.append(pool.submit(metrics_for,rid,1,i,out.cpu().numpy(),gt[[0,2,3,5]],wf))
                maps = [s.physical(raw),*images.values(),inputs[138][:,0],inputs[199][:,3],
                        inputs[173][:,3:6].sum(1)]
                for rid in (138,173):
                    maps.append(F.conv2d(images[rid][:,None],ks[rid]['out9'],padding=4)[:,0])
                u = torch.as_tensor(t[::2],device='cuda',dtype=torch.float64).repeat(2,1,1)
                scores = [(v*u).sum((1,2))/u.square().sum((1,2)) for v in maps]
                scores.insert(6,llr)
                z = torch.stack(scores,1)
                assert torch.isfinite(z).all()
                row.update(sha=sha,z=z.tolist())
            for job in jobs:
                metrics.extend(job.result())
            save(p/f'b{offset}.json',rows)
            print(offset+8,len(metrics),round(time.time()-start),flush=True)
    assert len(metrics)==20*len(seen)
    record(p,metrics,nets,start)


if __name__=='__main__' and __debug__:
    main()
