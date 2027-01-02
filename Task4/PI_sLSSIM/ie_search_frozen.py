"""Same-input frozen comparison. Each calibration and test field scored independently."""
import ie_search as s
from ie_search import torch,np,sys,root,Path,digest,save,time
from ie_single import (ids,stages,psf,kernels,load,setup,outputs,metrics_for,record,b,
                       classical_reconstruct_256,K,OTF)
from ie_probe import two,c
from concurrent.futures import ThreadPoolExecutor
import cv2

def inputs(raw,ph):
    wf=b.compute_arm_hr_feature('full9',raw).mean(0)
    sim=classical_reconstruct_256(raw.reshape(3,3,128,128),OTF,ph)
    ft=two(raw,K,0,0.)
    an=c.compute_aniso_diff_wiener_9ch(raw,known_carriers_cyc_hr=K)
    return wf,sim,ft,an

def tensor(x):
    return torch.as_tensor(np.asarray(x),device='cuda',dtype=torch.float32)

@torch.inference_mode()
def main(tag):
    t=time.time()
    cv2.setNumThreads(1)
    p,nets,hashes=setup(tag)
    s.prep()
    path=root/'probecontrol01/probes.json'
    ks=kernels(load(path))
    pr=s.protocol()
    keep=[0,1,2,3,6,7]
    names=['DC','SIM']+[name+'_'+stages[k] for name in ids for k in keep]
    pr['names']+=[n+'_'+kind for n in names for kind in ['energy','bank']]
    pr['scripts'][Path(__file__).stem]=digest(Path(__file__))
    save(p/'protocol.json',dict(**pr,stream=76501,weights=hashes,probes=digest(path),ids=ids))
    metrics=[]
    pool=ThreadPoolExecutor(6)
    def start(b0,c0,i,cal):
        z,gt,ph,xy=s.batch(76501 if cal else 76502+b0,b0,c0,i,6,cal)
        raw=(z.cpu().numpy()+.04).reshape(-1,9,128,128).astype('f')
        jobs=[pool.submit(inputs,r,q) for r,q in zip(raw,ph)]
        return z,gt,xy,jobs
    def finish(key,data):
        b0,c0,i,cal=key
        z,gt,xy,jobs=data
        wf,sim,ft,an=zip(*(j.result() for j in jobs))
        y0=tensor(sim)
        images=[y0[:,0],y0[:,1]]
        for name,stack in [('Two',ft),('Aniso',an)]:
            x=tensor([np.concatenate([r,psf]) for r in stack]).contiguous(memory_format=torch.channels_last)
            total=0
            for rid in ids[name]:
                u=outputs(name,x,rid,nets[rid],ks[rid])
                total+=u
                metrics.extend(metrics_for(rid,int(cal),f'{b0}_{c0}_{i}',u[:,6],gt,wf))
            images.extend(tensor(total[:,k]/3) for k in keep)
        dc=s.intensity(z)
        val=np.concatenate([s.measure(z)]+[s.observer(img,dc).cpu().numpy() for img in images],1)
        return s.rows(z,xy,val,b0,c0,i,cal)
    def run(b0,cal):
        keys=[(b0,c0,i,cal) for c0 in range(4) for i in range(0,24,6)]
        pending={}
        out=[]
        for j,k in enumerate(keys):
            for key in keys[j:j+2]:
                if key not in pending:
                    pending[key]=start(*key)
            out+=finish(k,pending.pop(k))
            if j%4==3:
                print(cal,b0,j+1,round(time.time()-t,2),flush=True)
        return out
    sha=s.lock(p,run(0,True)+run(1,True))
    for b0 in range(4):
        assert digest(p/'lock.json')==sha
        save(p/f'test{b0}.json',run(b0,False))
    pool.shutdown()
    assert len(metrics)==5760
    save(p/'metrics.json',metrics)
    save(p/'seal.json',dict(lock=sha,files=[digest(p/f'test{b0}.json') for b0 in range(4)],metrics=digest(p/'metrics.json')))
    record(p,metrics,nets,t)
if __name__=='__main__':
    main(sys.argv[1])
