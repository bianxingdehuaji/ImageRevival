"""Read-only P0 H0/I0 replay. No project imports or model execution."""
import hashlib
import json
import sqlite3
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
ARC = PROJECT_ROOT / "output/Task4/PI_sLSSIM/archive_records/innovation_ie"
manifest = {}
seen = set()


def fingerprint(p):
    value = hashlib.sha256(p.read_bytes()).hexdigest()
    manifest[p.relative_to(PROJECT_ROOT).as_posix()] = value
    return value


def read(p):
    fingerprint(p)
    return json.loads(p.read_bytes())


def query(p, sql):
    fingerprint(p)
    db = sqlite3.connect(p.as_uri()+"?mode=ro", uri=True)
    try:
        return dict(db.execute(sql))
    finally:
        db.close()


def check(x, y):
    np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)


def resample(rng, n):
    ids = np.arange(n)
    return np.hstack([rng.choice(ids[ids//2 % 4 == j], (10000,n//4)) for j in range(4)])


def summary(point, samples):
    return [float(point), *np.percentile(samples, [2.5,97.5]).tolist()]


def auc(z):
    # All repeat pairs within each ordered scene pair, separately by distance
    n, r = z.shape[:2]
    pos, neg = z[:,:,1], z[:,:,0]
    diff = pos[:,None,:,None] - neg[None,:,None,:]
    k = ((diff>0)+0.5*(diff==0)).mean((2,3))
    m = n*r
    ranks = rankdata(np.vstack([neg.reshape(m,2),pos.reshape(m,2)]),axis=0)
    check(k.mean((0,1)), (ranks[m:].mean(0)-(m+1)/2)/m)
    return k


def run(batch, paths):
    f = batch == "F"
    folder = ARC / ("contextf01" if f else "contextg01")
    pr, done, cuts, old = [read(folder/(s+".json")) for s in ("protocol","complete","cuts","summary")]
    assert fingerprint(folder/"summary.json") == (
        "1f51dd27fbb62d0d66a97171dd2fa16d7f8c9469fe994cd9fbb0ee29441acb18" if f else
        "c4c558b50bb55fed61663d19f276fb55e9d89b99fe285cc6960e096e42f02934")
    assert fingerprint(HERE/f"ie_{batch.lower()}.py") == pr["code"]
    assert fingerprint(PROJECT_ROOT/f"report/2027-01-01_IE_{batch}_plan.md") == pr["plan"]
    assert fingerprint(ARC/"probecontrol01/probes.json") == pr["probe"]
    assert pr["names"] == ("LLR physical front RG5 linear relu pre out" if f else
        "physical native pre probe center surround dc residual halfSurround halfCenter").split()
    ids = {"173":1,"195":2,"197":3} if f else {"173":1,"138":2}
    assert done["ids"] == ids
    assert {i:fingerprint(PROJECT_ROOT/paths[int(i)]) for i in ids} == pr["weights"]
    assert query(folder/"eval.db","select run_id,count(*) from sim_metrics group by run_id") == (
        {1:4096,2:512,3:512} if f else {1:1280,2:1280})
    nc,n,r,h,e,base,seed = (512,256,3,25,39,6000,77986) if f else (256,192,1,12,10,8000,981271)
    def rows(t,size):
        rows = []
        for j in range(0,size,8):
            p = folder/f"{t}_{j}.json"
            if t:
                assert p.stat().st_mtime_ns > (folder/"cuts.json").stat().st_mtime_ns
            block = read(p)
            assert len(block)==8
            for row in block:
                i = len(rows)
                assert row["i"] == base+1000*t+i and row["err"]<1e-8
                assert row["sha"] not in seen
                seen.add(row["sha"])
                assert set(row["runs"]) == (set(ids) if not f or (t and i<128) else {"173"})
                if not f:
                    assert row["runs"]["138"]["err"]<1e-4 and row["runs"]["173"]["err"]<1e-4
                    check(np.array(row["runs"]["173"]["z"])[:,0],np.array(row["runs"]["138"]["z"])[:,0])
                rows.append(row)
        return rows
    c,x = rows(0,nc),rows(1,n)
    rng = np.random.default_rng(seed)
    idx,cal = resample(rng,n),resample(rng,nc)
    w = np.zeros((10000,n))
    np.add.at(w,(np.arange(10000)[:,None],idx),1)
    den = n*n-(w*w).sum(1)
    def estimate(k):
        b = ((w@k)*w).sum(1)
        return dict(all=summary(k.mean(),b/n**2),
                    distinct=summary((k.sum()-k.trace())/(n*(n-1)),
                                     (b-(w*w)@k.diagonal())/den),
                    family=[float(k[j//2%4==i][:,j//2%4==i].mean()) for i in range(4)])
    j = np.arange(n)
    result = dict(seed=seed,max_err=max(v["err"] for v in c+x),models={})
    for a,rid in enumerate(["173"] if f else ["173","138"]):
        def get(data):
            return np.array([v["runs"][rid] if f else v["runs"][rid]["z"] for v in data])
        z = get(x).reshape(n,r,2,2,len(pr["names"]))
        y = get(c)
        assert np.isfinite(z).all() and np.isfinite(y).all()
        cut = np.sort(y,axis=0)[-h]
        check(cut,cuts if f else cuts[a])
        eq = np.sort(z[:,:,0].reshape(n*r,2,-1),axis=0)[-e]
        lock,post = [(z>t).sum((0,1)) for t in (cut,eq)]
        kernels = [auc(z[...,i]) for i in range(z.shape[-1])]
        check(np.stack([k.mean((0,1)) for k in kernels],axis=-1),(old if f else old[rid])["auc"])
        if f:
            check(lock[...,7]/(n*r),old["threshold"]["locked"])
            check(post[...,7]/(n*r),old["threshold"]["equal"])
            primary = estimate(kernels[7][...,0]-kernels[7][...,1])
            check(primary["all"],[old["stages"]["out"]["diff"],*old["stages"]["out"]["ci"]])
        else:
            check(lock,old[rid]["locked"])
            check(post,old[rid]["equal"])
            primary = estimate(kernels[3][...,0]-kernels[1][...,0])
            check(primary["all"],old[rid]["methods"]["probe"]["nearVsNative"])
        if a==0:
            result["original_primary"] = primary
        cols = dict(native=7,physical=1,probe=5,ideal=0,front=2,RG5=3,linear=4,pre=6) if f else dict(native=1,physical=0,probe=3,pre=2)
        methods, delta, rates = {},{},{}
        for name,m in cols.items():
            k = kernels[m]
            delta[name] = k[...,0]-k[...,1]
            # Relearn only the historical order statistic in each calibration resample.
            chunks = []
            for s in range(0,10000,200):
                t = np.partition(y[cal[s:s+200],:,m],-h,axis=1)[:,-h]
                chunks.append((z[idx[s:s+200],...,m]>t[:,None,None,None,:]).mean((1,2)))
            rates[name] = np.concatenate(chunks)
            methods[name] = dict(auc=k.mean((0,1)).tolist(),near_far=estimate(delta[name]),
                locked=lock[...,m].tolist(),post=post[...,m].tolist(),cuts=cut[:,m].tolist(),
                post_cuts=eq[:,m].tolist(),score_gap=(z[:,:,1,:,m]-z[:,:,0,:,m]).mean((0,1)).tolist(),
                locked_delta=[summary((lock[q,0,m]-lock[q,1,m])/(n*r),
                                     rates[name][:,q,0]-rates[name][:,q,1]) for q in range(2)])
        pairs = [("native","physical"),("probe","physical"),("probe","native"),("native","pre")]
        if f:
            pairs += [("native","ideal"),("probe","ideal"),("front","physical"),("RG5","physical")]
        contrasts = {}
        for u,v in pairs:
            item = estimate(delta[u]-delta[v])
            d = rates[u]-rates[v]
            diff = (lock[...,cols[u]]-lock[...,cols[v]])/(n*r)
            item["locked_D"] = [summary(diff[q,0]-diff[q,1],d[:,q,0]-d[:,q,1]) for q in range(2)]
            item["near"] = estimate(kernels[cols[u]][...,0]-kernels[cols[v]][...,0])
            contrasts[u+"-"+v] = item
        result["models"][rid] = dict(methods=methods,contrasts=contrasts)
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require normal Python mode")
    paths = query(PROJECT_ROOT/"db/sim_experiments.db","select run_id,ckpt_path from sim_runs")
    fingerprint(PROJECT_ROOT/"db/experiments.db")
    fingerprint(Path(__file__).resolve())
    out = {b:run(b,paths) for b in "FG"}
    assert len(seen)==1216
    print(json.dumps(dict(results=out,sha256=manifest),indent=2,allow_nan=False))
