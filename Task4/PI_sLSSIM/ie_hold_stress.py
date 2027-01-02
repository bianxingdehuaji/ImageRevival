"""Finish failed stress branch only. Keep original 768 carrier triplets untouched."""
import ie_hold as h
from ie_hold import e,torch,np,root,digest,Path,time,save,sys,json
@torch.inference_mode()
def main():
    p=root/'contextk01'
    assert not (p/'complete.json').exists()
    assert json.loads((p/'protocol.json').read_text())['code']==digest(Path(__file__).with_name('ie_hold_k.py'))
    h.init()
    t=time.time()
    rows=[]
    for b in range(4):
        for i in range(0,192,8):
            base,old,u,ph,xy=map(np.array,zip(*(h.newscene(b,3,j) for j in range(i,i+8))))
            base=base*(.925+.075*h.X/128)
            gt=np.concatenate([base,base+old,base+u])
            assert gt.min()>0 and gt.max()<1
            clean=e.forward(e.gpu(gt),e.gpu(np.tile(ph,(3,1))),.8)
            gen=torch.Generator(device='cuda').manual_seed(77023*100000+b*10000+3000+i)
            z=torch.poisson(clean*900,generator=gen)/900
            z=(z+torch.randn(z.shape,dtype=z.dtype,device=z.device,generator=gen)*5/900).clamp_min(0)
            val=torch.stack([h.score(x) for x in z.chunk(3)],1).tolist()
            for j in range(8):
                rows.append([b,3,i+j,xy[j].tolist(),None,h.fingerprint(z[j::8]),val[j]])
    save(p/'stress.json',rows)
    save(p/'complete.json',dict(stress_seconds=time.time()-t,repair=digest(Path(__file__)),files=[digest(p/f'k{b}.json') for b in range(4)],stress=digest(p/'stress.json')))
if __name__=='__main__':
    main()
