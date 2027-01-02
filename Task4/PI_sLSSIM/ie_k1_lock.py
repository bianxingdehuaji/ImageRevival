"""Lock all angle pairs before model access."""
from ie_k1_grid import root, h, digest, screen, save, Path, PROJECT_ROOT, np
import time

if __name__=='__main__':
    p = root/'contextk1lock01'
    p.mkdir(exist_ok=False)
    plan = PROJECT_ROOT/'report/2027-01-01_IE_K1_plan.md'
    save(p/'protocol.json',dict(plan=digest(plan),code=digest(Path(__file__)),
         grid=digest(Path(__file__).with_name('ie_k1_grid.py')),start=18000,n=256))
    h.init()
    rows = screen(p,18000,256)
    admitted = [v for v in rows if v['ok'] and v['pair']]
    counts, gaps = [], []
    for j in range(4):
        values = [np.subtract(*np.array(v['features'])[v['pair']])[0] for v in admitted if v['family']==j]
        counts.append(len(values))
        gaps.append(float(np.median(values)) if values else 0.)
    lock = dict(counts=counts,gaps=gaps,passed=min(counts)>=60 and sum(g>=.005 for g in gaps)>=3,
                excluded=[v['i'] for v in rows if not v['ok'] or not v['pair']],
                inputs={q.name:digest(q) for q in p.glob('*.json')})
    save(p/'lock.json',lock)
    print(counts,gaps,lock['passed'],lock['excluded'])
