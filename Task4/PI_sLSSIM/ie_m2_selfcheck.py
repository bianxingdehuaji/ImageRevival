"""Post hoc scale sensitivity. Read only, no neural or simulation imports."""
import json
import math
import sqlite3
from hashlib import sha256
from pathlib import Path
from statistics import NormalDist

PROJECT_ROOT = Path(__file__).resolve().parents[2]
p = PROJECT_ROOT/'output/Task4/PI_sLSSIM/archive_records/innovation_ie/contextm201'


def read(path):
    return json.loads(path.read_bytes())


def main():
    ref = read(p/'summary.json')
    assert sha256((p/'summary.json').read_bytes()).hexdigest() == 'e9fd71354b8d1b5df7f70ded1ca61af5cdf034add42806bf705813eb4e5f91c7'
    rows = [r for j in range(0,256,8) for r in read(p/f'b{j}.json')]
    assert all(r['ok'] for r in rows) and [r['i'] for r in rows]==list(range(22000,22256))
    prior = [r for j in range(0,256,8) for r in read(p.parent/'contexti101'/f'b{j}.json')]
    assert len({r['clean_sha'] for r in prior+rows})==512
    names = read(p/'protocol.json')['names']
    groups = [[r['z'] for r in rows if r['family']==i] for i in range(4)]
    assert [len(g) for g in groups]==[64]*4
    def score(x,y):
        return (int(x>y)+int(x>=y))/2
    auc = {}
    for j,name in enumerate(names):
        auc[name] = [sum(score(x[d+2][j],y[d][j]) for g in groups for x in g for y in g)/(4*64**2)
                     for d in range(2)]
        assert auc[name]==ref['gain']['methods'][name]['auc']
    for scale,fn in [('AUC',float),('probit',NormalDist().inv_cdf),('logit',lambda x:math.log(x/(1-x)))]:
        delta = {k:fn(a)-fn(b) for k,(a,b) in auc.items()}
        print(scale,{k:round(v-delta['physical'],6) for k,v in delta.items() if k in names[1:6]})
    ids = [136,137,138,199,173]
    local = sqlite3.connect((p/'eval.db').as_uri()+'?mode=ro',uri=True)
    central = sqlite3.connect((PROJECT_ROOT/'db/sim_experiments.db').as_uri()+'?mode=ro',uri=True)
    for i,parent in enumerate(ids,1):
        sql = 'select ckpt_path from sim_runs where run_id=?'
        left = PROJECT_ROOT/local.execute(sql,(i,)).fetchone()[0]
        right = PROJECT_ROOT/central.execute(sql,(parent,)).fetchone()[0]
        assert left.samefile(right)
        samples = local.execute('select sample_name,eval_split from sim_metrics where run_id=?',(i,)).fetchall()
        assert len(samples)==1024 and set(samples)=={(f'1_{j}_{k}',p.name) for j in range(22000,22256) for k in range(4)}
    local.close()
    central.close()
    print('Verified I1/M2 clean hashes, all M2 gain AUCs, parent paths and sample splits.')


if __name__=='__main__' and __debug__:
    main()
