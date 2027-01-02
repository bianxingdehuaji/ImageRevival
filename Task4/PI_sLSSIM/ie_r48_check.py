"""Read-only score and registration checks for the fixed 48 stacks."""
from pathlib import Path
from hashlib import sha256
import statistics
import sqlite3
import json
import math

PROJECT_ROOT = Path(__file__).resolve().parents[2]
arc = PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records'
p = arc/'innovation_ie/signalr4801'
read = lambda f: json.loads(f.read_bytes())


def main():
    meta = read(p/'protocol.json')
    for f,h in meta['sha256'].items():
        assert sha256((PROJECT_ROOT/f).read_bytes()).hexdigest()==h,f
    ids = read(p/'complete.json')['ids']
    groups = {'Aniso':[173,195,197],'Two':[138,141,142]}
    assert meta['groups']==groups and set(ids)=={str(i) for v in groups.values() for i in v}
    con = sqlite3.connect((p/'eval.db').as_uri()+'?mode=ro',uri=True)
    assert con.execute('pragma integrity_check').fetchall()==[('ok',)]
    assert con.execute('select count(*) from sim_metrics').fetchone()==(96,)
    cells,changes,checks = [],[],{}
    for i in range(44,52):
        f = p/f'cell{i}.json'
        rows = read(f)
        checks[f.name] = sha256(f.read_bytes()).hexdigest()
        old = read(arc/f'c44_oe_bridge/val/Factin_Cell_{i:03d}_level_04.tif.json')['scores']['original']['Two']
        assert len(rows)==6 and {str(r['run']) for r in rows}==set(ids)
        for r in rows:
            rid = r['run']
            assert r['i']==i and rid in groups[r['method']] and r['level']==(3 if rid>=170 else 4)
            assert set(r['scores'])=={'a','b'}
            for k,v in r['scores'].items():
                name = 'Factin_Cell_%03d_level_%02d.tif'%(i,r['level'])
                values = con.execute('''select model_psnr,model_ssim,model_nrmse,squirrel_rse,
                    model_fwhm_px,gt_fwhm_px from sim_metrics where run_id=? and sample_name=? and eval_split=?''',
                    (ids[str(rid)],name,p.name+'_'+k)).fetchall()
                assert values==[tuple(v[x] for x in ['psnr','ssim','nrmse','rse','fw','gw'])]
                assert all(math.isfinite(v[x]) for x in ('psnr','ssim','hf22','nrmse','rse'))
                if r['method']=='Two' and k=='a':
                    ref = old[groups['Two'].index(rid)]
                    changes.append([abs(v['psnr']-ref[0]),abs(v['hf22']-ref[4])])
        means = {m:[statistics.mean(r['scores'][k][s] for r in rows if r['method']==m)
                    for k in 'ab' for s in ('psnr','hf22')] for m in groups}
        gaps = [x-y for x,y in zip(means['Aniso'],means['Two'])]
        cells.append(dict(i=i,means=means,gaps=gaps,passed=min(gaps)>=0))
    con.close()
    print(json.dumps(dict(order=['a_psnr','a_hf22','b_psnr','b_hf22'],cells=cells,
        n_pass=sum(x['passed'] for x in cells),two_a_replay_max=list(map(max,zip(*changes))),sha256=checks),
        indent=2,allow_nan=False))


if __name__=='__main__' and __debug__:
    main()
