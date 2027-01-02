"""Independent physical and statistical checks for continuous-search screen."""
from ie_free import root,np,sys,load,save,make,fft2,band,grid
from pathlib import Path
p=root/sys.argv[1]
rows=[r for path in sorted(p.glob('b?_???.json')) for r in load(path)]
assert len(rows)==336
out={}
spectra=[]
for row in rows[192:]:
    m=row['meta']
    rep,z,gt,h,ph,_=make(2,m['i'])
    assert rep['sha']==m['sha']
    win=np.outer(np.hanning(256),np.hanning(256))
    f=np.fft.fftfreq(256)
    radius=np.hypot(f[:,None],f)
    ps=abs(fft2(win*(gt-gt.mean())))**2
    total=ps[radius>=.01].sum()
    spectra.append([m['i'],m['bg'],float(gt.mean()),float(gt.std()),
                    float(ps[band].sum()/total),float(ps[(radius>=.289)&(radius<.319)].sum()/total)])
for b in range(2):
    print('objects',b,np.median([x[2:] for x in spectra if x[1]==b],axis=0))
for f in range(3):
    z=[r['meta']['bh'] for r in rows[192:] if r['meta']['f']==f]
    print('Bhattacharyya',f,np.quantile(z,[0,.5,1]),'below .916',sum(v<.9163 for v in z))
summary=load(p/'summary.json')['results']
for name in summary:
    neg=[r['results'][name]['peaks'][2][0] for r in rows[96:192]]
    info=[]
    for r in rows[192:]:
        v,y,x,*_=r['results'][name]['peaks'][2]
        d=min(np.hypot(yy-y,xx-x) for yy,xx,_ in r['meta']['points'])
        info.append([float(d),sum(t>=v for t in neg),r['meta']['i']])
    hits=[i for d,k,i in info if d<=10 and k<10]
    assert hits==summary[name]['white']['10']['hits']
    out[name]=[sum(d<=limit and k<10 for d,k,i in info) for limit in (5,10,15)]
    print(name,out[name])
q=p/'checks.json'
result=dict(radii=out,spectra=spectra)
if q.exists():
    assert load(q)==result
elif '--archive' in sys.argv:
    save(q,result)
