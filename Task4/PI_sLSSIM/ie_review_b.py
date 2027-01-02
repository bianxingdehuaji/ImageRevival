"""Independent verification of Builder C54 two selection rules."""
from pathlib import Path
import json,csv
import numpy as np
p=Path(__file__).resolve().parents[2]/'output/Task4/PI_sLSSIM/archive_records'
names=['Two','Aniso','C50']
with (p/'ie00b_c54/b3_loo_folds.csv').open(encoding='utf-8-sig') as f:
    folded=list(csv.DictReader(f))
def key(x):
    return (int(x['photons']),round(10*float(x['mod'])),x['metric'],x['kind'],float(x['abs_value']),int(x['heldout_j']))
check={key(r):r for r in folded}
assert len(check)==len(folded)==1728
for metric in ['cosine','raw_margin']:
    out=[]
    for ph in (300,900):
        for m in (4,8):
            a=[]
            for j in range(18):
                q=json.loads((p/f'c54_response/fields/{j:02}_{ph}_{m}.json').read_text())
                assert (q['j'],q['photons'],q['mod'])==(j,ph,m/10)
                a.append({(r['kind'],r['value']):np.array([[s[metric] for s in r['scores'][n]] for n in names]) for r in q['rows']})
            for kind,v in a[0]:
                if v<=0:
                    continue
                diff=[]
                end=[]
                for x in a:
                    z=np.stack([x[kind,v],x[kind,-v]])
                    diff.append(np.abs(z-x['base',0]).mean((0,2)))
                    end.append(z.mean((0,2)))
                for j in range(18):
                    u=np.delete(diff,j,axis=0).sum(0).argmin()
                    w=np.delete(end,j,axis=0).sum(0).argmax()
                    delta=end[j][u]-end[j][w]
                    row=check.pop((ph,m,metric,kind,v,j))
                    assert names[u]==row['S_min_change_model'] and names[w]==row['E_max_endpoint_model']
                    assert abs(float(row['S_minus_E_endpoint'])-delta)<1e-12
                    out.append([diff[j].argmin()==end[j].argmin(),delta])
    b,d=np.array(out).T
    print(metric,b.sum(),d.mean(),(d>0).sum(),(d<0).sum(),(d==0).sum(),d.min(),d.max())
assert not check
