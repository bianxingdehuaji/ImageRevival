"""One additional conservative operating point on fresh scenes."""
import ie_search as s
from ie_search_origin import prepare
from ie_search import torch,sys,np,Path,root,digest,save,time,PROJECT_ROOT

@torch.inference_mode()
def main(tag):
    assert tag.isalnum() and tag.startswith('context')
    p=root/tag
    p.mkdir(exist_ok=False)
    t=time.time()
    prepare()
    save(p/'protocol.json',dict(**s.protocol(),stream=76801,alpha=.05,confirmation=digest(Path(__file__)),
        center=digest(Path(__file__).with_name('ie_search_origin.py')),
        addendum=digest(PROJECT_ROOT/'report/2026-12-31_IE_D56_confirm.md')))
    def run(b,c,cal):
        out=[]
        for i in range(0,128 if cal else 256,16):
            z,gt,ph,xy=s.batch(76801 if cal else 76802+b,b,c,i,16,cal)
            out+=s.rows(z,xy,s.measure(z),b,c,i,cal)
        return out
    cal=[r for b in range(2) for c in range(4) for r in run(b,c,True)]
    save(p/'cal.json',cal)
    cuts=np.sort(np.array([r['neg'] for r in cal])[:,:,0],axis=0)[-51]
    save(p/'lock.json',dict(cuts=cuts.tolist(),cal=digest(p/'cal.json'),protocol=digest(p/'protocol.json')))
    sha=digest(p/'lock.json')
    print('locked',sha,flush=True)
    for b in range(4):
        assert digest(p/'lock.json')==sha
        save(p/f'test{b}.json',[r for c in range(6) for r in run(b,c,False)])
        print(b,round(time.time()-t,1),flush=True)
    save(p/'complete.json',dict(seconds=time.time()-t,peak=torch.cuda.max_memory_allocated(),lock=sha,
        files=[digest(p/f'test{b}.json') for b in range(4)]))
if __name__=='__main__':
    main(sys.argv[1])
