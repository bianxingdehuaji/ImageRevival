"""CPU audit of locked ArgoSIM windows. No model imports."""
import numpy as np
from pathlib import Path
import sys,json,sqlite3,hashlib
from scipy.signal import find_peaks
p=Path(__file__).resolve().parents[2]/'output/Task4/PI_sLSSIM/archive_records/innovation_ie'/sys.argv[1]
def read(f):
    return json.loads((p/f).read_text())
q=read('protocol.json')
assert q['script']==hashlib.sha256(Path(__file__).with_name('ie_argo_bridge.py').read_bytes()).hexdigest()
assert min(np.diff(q['centers']))>32
print('centers',q['centers'])
end=read('complete.json')
print(end)
with sqlite3.connect((p/'eval.db').as_uri()+'?mode=ro',uri=True) as db:
    rows=db.execute('select run_id,sample_name,model_psnr,model_ssim,model_nrmse,squirrel_rse from sim_metrics').fetchall()
assert len(rows)==6 and sorted(rows)==sorted((end['ids'][str(i)],key,*v) for i,key,*v in read('metrics_wf_only.json'))
result={}
for name,orders in read('profiles.json').items():
    result[name]={}
    for order,data in orders.items():
        hits=[]
        for j,(a,(num,width,dip,ok)) in enumerate(zip(data['profiles'],data['peaks'])):
            assert len(a)==33
            peaks=find_peaks(a,prominence=max(1e-10,.05*np.ptp(a)),distance=2)[0]
            assert len(peaks)==num
            if num<2:
                assert not ok
                continue
            i,k=sorted(sorted(peaks,key=lambda t:a[t])[-2:])
            d=(min(a[i],a[k])-min(a[i:k+1]))/max(1e-10,np.ptp(a))
            assert width==k-i and abs(d-dip)<1e-5 and ok==bool(i<16<k and d>=.1)
            if ok:
                hits.append(j)
        assert len(data['profiles'])==len(data['peaks'])==len(data['corr'])==19
        result[name][order]=dict(bars=[i for i in hits if i<10],gaps=[i-10 for i in hits if i>=10],
            r=float(np.median(data['corr'][:10])))
    if not name[0].isdigit() or name.endswith(('_rg5','_native')):
        print(name,*[(x['bars'],x['gaps'],round(x['r'],3)) for x in result[name].values()])
f=p/'review.json'
if f.exists():
    assert read(f.name)==result
elif '--archive' in sys.argv:
    with f.open('x') as h:
        json.dump(result,h,allow_nan=False)
