"""Index historic sources and test alerts without fitting or selecting models."""
from report_plan_history import *
from collections import defaultdict
import re


def assets():
    records=json.loads((D/"runs.json").read_text(encoding="utf8"))
    idx=defaultdict(list)
    def link(path,i):
        idx[i].append(path.relative_to(PROJECT_ROOT).as_posix())
    log={}
    for p in sorted((PROJECT_ROOT/"log").glob("2026-12-*.md")):
        if p.name[:10]>"2026-12-27":continue
        text=p.read_text(encoding="utf-8-sig")
        log[p.name]=dict(hash=sha(p),title=text.splitlines()[0] if text else "")
        for m in re.finditer(r"(?i)\brun(?:s|_id)?[\s#:=]*(\d{1,3})(?!\d)",text):
            link(p,int(m[1]))
    for p in AR.parent.rglob("*.json"):
        if D in p.parents or p.stat().st_size>12_000_000:continue
        try:
            obj=json.loads(p.read_text(encoding="utf-8-sig"))
        except (ValueError,UnicodeError):
            continue
        if isinstance(obj,dict) and isinstance(obj.get("run_id"),int):
            link(p,obj["run_id"])
    out=["# SIM Run 逐项索引","", "路径与元数据见 [runs.json](runs.json)。文档候选按显式 Run 编号匹配，不含范围展开。候选不代替人工归属确认。空白处不推定缺失实验。","",
         "|Run|模型|轮数|记录数|权重|更正数|显式 ID 索引（节选）|","|---:|---|---:|---:|---|---:|---|"]
    for r in records["SIM"]["runs"]:
        i=r["run_id"]
        label="候选" if "candidate_only" in r else "直接" if r.get("direct") else "—"
        paths=sorted(set(idx[i]),key=lambda v:(v.startswith("log/"),len(v)))
        refs=" ".join(f"[{j+1}](../../../../../{v})" for j,v in enumerate(paths[:4]))
        out.append(f'|{i}|{r["model_name"]}|{r["epochs"]}|{sum(x["n"] for x in r["metrics"])}|{label}|{len(r["corrections"])}|{refs}|')
    t2={}
    for p in (PROJECT_ROOT/"model/Task2").rglob("*.pth"):
        t2[p.relative_to(PROJECT_ROOT).as_posix()]=sha(p)
    save("evidence",dict(logs=log,links={str(i):sorted(set(v)) for i,v in idx.items()},task2_candidates=t2))
    (D/"RUNS.md").write_text("\n".join(out)+"\n",encoding="utf8")
    print(len(log),len(out)-6,len(t2))


def alert():
    proxies=json.loads((D/"uncertainty.json").read_text())["raw_proxies"]
    x=np.array([[json.loads((AR/"c52_cross/fields"/(name+".json")).read_text())["scores"][s]
                 for s in ("classic","triad","hifi")] for name in NAMES])
    scores=x.mean(3)[:,:,:,0]
    risk=np.ptp(scores,axis=1)
    db=sqlite3.connect(DB.as_uri()+"?mode=ro",uri=True)
    tests={}
    for i in [8,9,10,11,14,15]:
        values=rows(db,i,"val","fg_aleau,fg_episu")
        for label,v in zip(["Alea","Epis","dim","weak_mod"],np.column_stack((values,proxies)).T):
            for k,arm in enumerate(("C32","C50")):
                y=risk[:,k]
                within=rankdata(np.stack([v,y]).reshape(2,2,8),axis=2).reshape(2,16)
                tests[f"{i}_{label}_{arm}"]=dict(rho=float(np.corrcoef(rankdata(v),rankdata(y))[0,1]),
                      within=float(np.corrcoef(within)[0,1]),top4=len(set(y.argsort()[-4:])&set(v.argsort()[-4:])))
    save("alerts",dict(names=NAMES,range_psnr=risk.tolist(),tests=tests))


if __name__=="__main__":
    alert()
    assets()
