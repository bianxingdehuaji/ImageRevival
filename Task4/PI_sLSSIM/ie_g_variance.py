"""Retrospective equal-replication random-effects variance by F scene."""
from ie_g_check_f import z,np
rng=np.random.default_rng(73191)
idx=np.stack([rng.choice(np.arange(256)[np.arange(256)//2%4==j],(10000,64)) for j in range(4)],1).reshape(10000,256)
for m in [1,5,7]:
    for q in [0,1]:
        x=z[:,:,q,:,m]
        a=x.mean(1);w=x.var(1,ddof=1)
        def split(a,w):
            within=w.mean(-2)
            between=a.var(-2,ddof=1)-within/3
            return np.stack([within,between],-2)
        v=split(a,w)
        b=split(a[idx],w[idx])
        print(m,q,'within between near far',v,'delta CI',np.quantile(b[:,:,0]-b[:,:,1],[.025,.975],axis=0))
