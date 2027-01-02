"""Bidirectional phase substitution, frozen single-object experiment."""
from ie_single import (torch,root,save,load,Path,digest,K,OTF,psf,np,time,sys,setup,ids,
                       record,metrics_for,b,hashlib,PROJECT_ROOT,templates,kernels,sample,
                       classical_reconstruct_256,outputs,stages,counts,reduce_rows)
from ie_trace import frontend
from scipy.fft import fft2,ifft2
from ie_single import band
old=root/'probesingle02'


def detect(y,bank):
    z=ifft2(fft2(y)*band).real[...,32:224,32:224].reshape(len(y),-1)
    return z@bank.T


def batch(split,start,nets,ks,bank):
    prev=load(old/f'b{split}_{start:03}.json')
    rows=[]
    inputs={n:[] for n in ids}
    truth=[]
    wf=[]
    for h,row in enumerate(prev):
        m,x,_,raw=sample(split,start+h)
        assert m['hash']==row['meta']['hash']
        ph=np.array(m['ph'])
        _,ft,err=frontend(raw,ph,True)
        sim=[]
        for n,e in zip(ids,err):
            inputs[n].append(np.concatenate((ft[n],psf)).astype('f'))
            sim.append(classical_reconstruct_256(raw.reshape(3,3,128,128),OTF,ph+e)[1])
        det=dict(zip(['simTwo','simAniso'],detect(np.array(sim),bank).tolist()))
        rows.append(dict(meta=m,err=err.tolist(),det=det,metrics=[]))
        wf.append(b.compute_arm_hr_feature('full9',raw).mean(0))
        truth.append(x)
    for n,keys in ids.items():
        inp=torch.from_numpy(np.stack(inputs[n])).to('cuda',memory_format=torch.channels_last)
        for i in keys:
            y=outputs(n,inp,i,nets[i],ks[i])
            for l,key in enumerate(stages):
                for row,d in zip(rows,detect(y[:,l],bank)):
                    row['det'][f'{i}_{key}']=d.tolist()
            for row,v in zip(rows,metrics_for(i,split,start,y[:,6],truth,wf)):
                row['metrics'].append(v)
    return rows


@torch.inference_mode()
def main(tag):
    t=time.time()
    p,nets,hashes=setup(tag)
    path=root/'probecontrol01'/'probes.json'
    ks=kernels(load(path))
    bank=templates()
    base=load(old/'protocol.json')
    assert hashes==base['hashes'] and base['probe']==digest(path)
    assert base['bank']==hashlib.sha256(bank.tobytes()).hexdigest()
    assert base['script']==digest(Path(__file__).with_name('ie_single.py'))
    save(p/'protocol.json',dict(script=digest(Path(__file__)),hashes=hashes,probe=digest(path),
         old=digest(old/'protocol.json'),ids=ids,plan=digest(PROJECT_ROOT/'report/2026-12-31_IE_single_followup.md')))
    metrics=[]
    for split,num in enumerate(counts):
        for start in range(0,num,6):
            rows=batch(split,start,nets,ks,bank)
            for row in rows:
                metrics.extend(row['metrics'])
            save(p/f'b{split}_{start:03}.json',rows)
            print(split,start+6,round(time.time()-t,1),flush=True)
    assert len(metrics)==2448
    record(p,metrics,nets,t)


if __name__=='__main__':
    main(sys.argv[1])
