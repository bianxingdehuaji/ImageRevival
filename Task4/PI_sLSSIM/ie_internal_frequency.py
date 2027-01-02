"""Nonphysical feature injection only. Symmetric fixed-direction packet response."""
import ie_internal as m
from ie_internal import torch,root,save,Path,digest,np,time,sys,setup,ids,PROJECT_ROOT,psf,h,e
def inspect(net,x,t):
    def d(y):
        return y[::2]-y[1::2]
    den=t.square().sum((2,3))
    def proj(v):
        return (v*t).sum((2,3))/den
    st=[]
    def add(v):
        z=d(v)
        a=proj(z)
        st.append(torch.stack([a.norm(dim=1),z.flatten(1).norm(dim=1)/den[:,0].sqrt()],1))
    add(x[:,:9])
    v=head=net.head(x)
    add(v)
    for g in net.body:
        v=g(v)
        add(v)
    joined=v+head
    add(joined)
    z=net.tail[0](joined)
    add(z)
    act=z.relu()
    add(act)
    y=net.tail[2](act)
    add(y)
    add(y.clip(0,1))
    assert len(st)==len(m.layers)
    def conv(layer,u):
        return m.F.conv2d(u,layer.weight,padding=layer.padding)
    dz=d(z)
    gate=torch.where(dz!=0,d(act)/dz,(z[::2]>0).float())
    def thru(r):
        return conv(net.tail[2],gate*conv(net.tail[0],d(r)))
    a,b=thru(head),thru(v)
    assert (a+b-d(y)).abs().max()<1e-4
    adj=m.F.conv_transpose2d(t,net.tail[2].weight,padding=net.tail[2].padding)
    parts=(adj*d(act)).sum((2,3))/den
    signed=torch.cat([proj(r) for r in [a,b,d(y),d(y.clip(0,1)),conv(net.tail[2],dz)]]
        +[parts.abs().sum(1,keepdim=True),((z[::2]>0)!=(z[1::2]>0)).float().mean((1,2,3))[:,None]],1)
    return dict(layers=torch.stack(st,1).tolist(),signed=signed.tolist())

@torch.inference_mode()
def main(tag):
    start=time.time()
    p,nets,hashes=setup(tag)
    save(p/'protocol.json',dict(code=digest(Path(__file__)),plan=digest(PROJECT_ROOT/'report/2027-01-01_IE_internal_frequency.md'),
        weights=hashes,ids=ids,layers=m.layers,columns=['projection','response'],signed=['skip','body','pre','post','open','absolute','flips']))
    for bg in range(4):
        rows=[]
        for i in range(3):
            base,old,new,ph,xy=h.newscene(bg,3,i)
            raw=e.opt.forward_sim_stack(base,e.OTF,ph,modulation=.8)[1].reshape(9,128,128).astype('f')
            _,ft,an=m.prepare(raw)
            y,x=np.indices((256,256))-128
            u=x*np.cos(i*np.pi/3)+y*np.sin(i*np.pi/3)
            packet=np.stack([np.exp(-(x*x+y*y)/(2*20**2))*np.cos(2*np.pi*f*u) for f in [.08,.26]])
            packet*=np.linalg.norm(packet[0])/np.linalg.norm(packet,axis=(1,2),keepdims=True)
            t=torch.as_tensor(packet[:,None]*.01,device='cuda',dtype=torch.float32)
            for n,arr,col in [('Two',ft,-1)]+[('Aniso',an,k) for k in [3,4,5]]:
                z=torch.as_tensor(np.concatenate((arr,psf)),device='cuda',dtype=torch.float32)
                q=z[None].repeat(4,1,1,1)
                c=slice(0,9) if col<0 else slice(col,col+1)
                q[::2,c]+=t/2
                q[1::2,c]-=t/2
                q=q.contiguous(memory_format=torch.channels_last)
                rows.append(dict(bg=bg,i=i,name=n,col=col,runs={rid:inspect(nets[rid],q,t) for rid in ids[n]}))
        save(p/f'b{bg}.json',rows)
        print(bg,round(time.time()-start,1),flush=True)
    save(p/'complete.json',dict(seconds=time.time()-start,peak=torch.cuda.max_memory_allocated()))
if __name__=='__main__':
    main(sys.argv[1])
