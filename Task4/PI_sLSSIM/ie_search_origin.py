"""Physical branch only. Correct coordinate origin, preserve all other settings."""
import ie_search as s
from ie_search import e,torch,sys,np,Path,root,digest,save,time,PROJECT_ROOT,json

def prepare():
    s.prep()
    s.lr_car=s.lr_car*torch.exp(-1j*np.pi*e.gpu(e.K.sum(1)))[:,None,None]

@torch.inference_mode()
def main(tag,small):
    assert tag.isalnum() and tag.startswith('context')
    t=time.time()
    p=root/tag
    p.mkdir(exist_ok=False)
    parent=root/('contextfrozen01' if small else 'contextsearch01')
    pr=json.loads((parent/'protocol.json').read_text())
    seed=pr['stream']
    prepare()
    save(p/'protocol.json',dict(**s.protocol(),stream=seed,origin=digest(Path(__file__)),
        correction=digest(PROJECT_ROOT/'report/2026-12-31_IE_D56_phase_origin.md'),parent=parent.name))
    n=6 if small else 8
    def run(b,c,cal):
        out=[]
        for i in range(0,24 if small else (128 if cal else 256),n):
            z,gt,ph,xy=s.batch(seed if cal else seed+1+b,b,c,i,n,cal)
            out+=s.rows(z,xy,s.measure(z),b,c,i,cal)
        return out
    cal=[r for b in range(2) for c in range(4) for r in run(b,c,True)]
    sha=s.lock(p,cal)
    print(tag,'locked',sha,flush=True)
    for b in range(4):
        assert digest(p/'lock.json')==sha
        save(p/f'test{b}.json',[r for c in range(4 if small else 6) for r in run(b,c,False)])
        print(b,round(time.time()-t,1),flush=True)
    save(p/'complete.json',dict(seconds=time.time()-t,peak=torch.cuda.max_memory_allocated(),lock=sha,
        files=[digest(p/f'test{b}.json') for b in range(4)]))

if __name__=='__main__':
    main(sys.argv[1],sys.argv[2]=='small')
