"""One-shot far-only development for the approved observer match."""
from pathlib import Path
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from ie_i1 import (root, feature, h, s, psf, torch, F, np, metrics_for, record,
                   digest, load, scene, cv2)
from audit_c44_bridge import model, source

PROJECT_ROOT = Path(__file__).resolve().parents[2]
p = root/'contextmatch173dev01'
levels = [90,180,360,540]
plan = PROJECT_ROOT/'log/2027-01-01_Task4_IE_NI_builder_response.md'
probe = root/'probecontrol01/probes.json'
protocol = root/'contexti101/protocol.json'


def write(name,obj):
    data = json.dumps(obj,allow_nan=False)
    with (p/name).open('x',encoding='utf8') as f:
        f.write(data)


def check():
    assert digest(plan)=='4a4b91369e6a17d9de027edf45072f915239d704854036dafe691f65a0700e1b'
    assert digest(protocol)=='ca6c966725ebf3494df3a80dc7a1a6f37e11c6193cc2ef9b0c6bd9321a077cf6'
    ref = load(protocol)
    assert digest(PROJECT_ROOT/'report/2027-01-01_IE_I1_plan.md')==ref['plan']
    assert digest(probe)==ref['probe'] and digest(source(173)[1])==ref['weight']
    for name,val in ref['code'].items():
        assert digest(Path(__file__).with_name(name))==val,name
    ids = set(range(60000,60512))|set(range(62000,63024))
    seeds = {901000000+10*i+j for i in ids for j in range(4)}
    reserved = ids|{i+offset for i in ids for offset in (24000,33000)}
    prev,seen = set(),set()
    for path in root.glob('context*/*.json'):
        if path.parent==p:
            continue
        data = path.read_bytes()
        prev.update(map(int,re.findall(rb'"(?:i|build|seed)"\s*:\s*(\d+)',data)))
        seen.update(v.decode() for v in re.findall(rb'"(?:clean_sha|sha)"\s*:\s*"([0-9a-f]{64})"',data))
    assert not prev.intersection(reserved|seeds)
    assert len(seeds)==6144
    return dict(plan=digest(plan),i1=digest(protocol),probe=digest(probe),weight=ref['weight'],
                prior_keys=len(prev),prior_hashes=len(seen),levels=levels,rows=['negative40','positive40'],
                columns=['physical','out9'],code={f.name:digest(f) for f in Path(__file__).parent.glob('ie_match173*.py')}),seen


@torch.inference_mode()
def main():
    start = time.time()
    meta,seen = check()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    h.init()
    net = model(173).eval()
    weights = [v['weights'] for v in load(probe) if v['run']==173 and v['stage']=='out9' and v['weights'] is not None]
    assert len(weights)==3
    k = torch.tensor(np.mean(weights,axis=0),dtype=torch.float32,device='cuda').reshape(1,1,9,9)
    assert torch.isfinite(k).all()
    p.mkdir(exist_ok=False)
    write('protocol.json',meta)
    metrics = []
    def unique(val):
        assert val not in seen,val
        seen.add(val)
        return val
    try:
        with ThreadPoolExecutor(6) as pool:
            for off in range(0,512,8):
                batch = []
                for i in range(60000+off,60008+off):
                    row,gt,t,neg,pos = scene(i)
                    assert row['ok'] and .02<=min(row['amp'])<=max(row['amp'])<=.24,row
                    assert row['i']==i and row['family']==i//2%4
                    unique(row['clean_sha'])
                    expected = torch.cat([neg[2:3],pos[2:3]])
                    u = torch.as_tensor(t[2],device='cuda',dtype=torch.float64)
                    assert torch.isfinite(expected).all() and torch.isfinite(u).all() and u.square().sum()>0
                    draws = []
                    row['seeds'] = []
                    for j,n in enumerate(levels):
                        seed = 901000000+10*i+j
                        row['seeds'].append(seed)
                        gen = torch.Generator(device='cuda').manual_seed(seed)
                        draws.append(torch.poisson(expected*n,generator=gen)/n)
                    z = torch.cat(draws)
                    data = (z.cpu().numpy()+.04).astype('f').reshape(8,9,128,128)
                    row['stacks'] = [unique(hashlib.sha256(x.tobytes()).hexdigest()) for x in data]
                    wf,ft = zip(*pool.map(feature,data))
                    x = torch.as_tensor(np.stack([np.concatenate([a,psf]) for a in ft]),
                         device='cuda',dtype=torch.float32).contiguous(memory_format=torch.channels_last)
                    assert torch.isfinite(x).all()
                    y = net(x)
                    assert y.shape==(8,1,256,256) and torch.isfinite(y).all()
                    y = y.clip(0,1)
                    maps = (s.physical(z),F.conv2d(y,k,padding=4)[:,0])
                    scores = torch.stack([(v*u).sum((1,2))/u.square().sum() for v in maps],1)
                    assert torch.isfinite(scores).all()
                    row['z'] = scores.reshape(4,2,2).tolist()
                    batch.append(row)
                    jobs = [pool.submit(metrics_for,173,n,i,part,gt[[2,5]],wf[j*2:j*2+2])
                            for j,(n,part) in enumerate(zip(levels,np.split(y[:,0].cpu().numpy(),4)))]
                    for job in jobs:
                        vals=job.result()
                        assert np.isfinite([r[2:] for r in vals]).all()
                        metrics.extend(vals)
                write(f'b{off}.json',batch)
                if off%32==0 or off==504:
                    print(off+8,len(metrics),round(time.time()-start),flush=True)
        assert len(metrics)==4096 and {r[1] for r in metrics}=={f'{n}_{i}_{d}' for n in levels for i in range(60000,60512) for d in range(2)}
        assert check()[0]==meta
        record(p,metrics,{173:net},start)
    except Exception as exc:
        write('STOP.json',dict(reason=repr(exc),completed=len(metrics),scene=locals().get('i')))
        raise


if __name__=='__main__' and __debug__:
    main()
