"""Independent photon replication by isolated function bindings."""
import ie_single as s
from ie_single import torch,np,Path,root,save,sys,digest,load,PROJECT_ROOT,time
from ie_axis_dev import private


class Streams:
    @staticmethod
    def default_rng(seed):
        assert seed[0] in (74211,74212,74213)
        return np.random.default_rng([seed[0]+100,seed[1]])


class Array:
    random=Streams
    def __getattr__(self,k):
        return getattr(np,k)


class Camera:
    @staticmethod
    def forward_sim_stack(*args,**kw):
        if 'photons' in kw:
            assert kw['photons']==900
            kw['photons']=450
        return s.opt.forward_sim_stack(*args,**kw)


def calibration(rows):
    table={}
    for k,v in s.reduce_rows(rows).items():
        a=v.reshape(len(v),3,3,16)
        rms=np.sqrt((a*a).mean((0,2,3)))
        scaled=a/rms[None,:,None,None]
        table[k]=dict(rms=rms.tolist(),plain=float(np.sort(abs(v).max(1))[-9]),
                      scaled=float(np.sort(abs(scaled).max((1,2,3)))[-9]))
    return table


@torch.inference_mode()
def main(tag):
    t=time.time()
    p,nets,hashes=s.setup(tag)
    path=root/'probecontrol01'/'probes.json'
    ks=s.kernels(load(path))
    bank=s.templates()
    orig=load(root/'probesingle02'/'protocol.json')
    assert hashes==orig['hashes'] and orig['probe']==digest(path)
    assert digest(Path(s.__file__))==orig['script']
    gen=private(s.sample,np=Array(),opt=Camera)
    batch=private(s.batch,sample=gen)
    save(p/'protocol.json',dict(script=digest(Path(__file__)),hashes=hashes,probe=digest(path),ids=s.ids,
        parent=orig['script'],photons=450,streams=[74311,74312,74313],
        plan=digest(PROJECT_ROOT/'report/2026-12-31_IE_single_replication.md')))
    metrics=[]
    for split,num in enumerate(s.counts):
        current=[]
        if split:
            assert digest(p/'calibration.json')==locked
        for start in range(0,num,6):
            rows=batch(split,start,nets,ks,bank)
            current.extend(rows)
            for row in rows:
                metrics.extend(row['metrics'])
            save(p/f'b{split}_{start:03}.json',rows)
            print(split,start+6,round(time.time()-t,1),flush=True)
        if not split:
            save(p/'calibration.json',calibration(current))
            locked=digest(p/'calibration.json')
            save(p/'lock.json',dict(hash=locked,seconds=time.time()-t))
    assert len(metrics)==2448 and digest(p/'calibration.json')==locked
    s.record(p,metrics,nets,t)


if __name__=='__main__':
    main(sys.argv[1])
