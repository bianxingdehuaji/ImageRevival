"""Finish the frozen pilot and compute missing BioSR-4 optics on an isolated DB copy."""
from pathlib import Path
from contextlib import closing
import subprocess,sys,time,json,sqlite3,hashlib,traceback,tempfile
ROOT=Path(__file__).resolve().parents[2]
S=Path(__file__).resolve().parent
A=ROOT/"output/Task4/PI_sLSSIM/archive_records"
P=A/"c46_49_pilot"
D=A/"c50_optics_review"
D.mkdir(exist_ok=True)
DB=ROOT/"db/sim_experiments.db"
PY=[sys.executable,"-B","-X","utf8"]
IDS=[*range(136,150),*range(152,158)]


def save(name,data):
    p=D/(name+".json")
    t=p.with_suffix(".partial")
    t.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")
    t.replace(p)


def state(stage,**kw):
    save("status",dict(stage=stage,updated=time.strftime("%Y-%m-%d %H:%M:%S"),**kw))
    print(stage,kw,flush=True)


def count():
    return len(list((P/"real").glob("*.json")))


def pilot():
    while count()<76:
        state("pilot",fields=count())
        cmd="Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object {$_.CommandLine -match 'audit_c47_frozen.py'} | Measure-Object | Select-Object -ExpandProperty Count"
        if int(subprocess.check_output(["powershell.exe","-NoProfile","-Command",cmd]).strip())==0:
            subprocess.run(PY+[str(S/"audit_c47_frozen.py"),"0","1"],check=True)
        time.sleep(45)
    if not (P/"summary.json").exists():
        state("aggregate")
        subprocess.run(PY+[str(S/"report_c46_pilot.py")],check=True)
    r=json.loads((P/"summary.json").read_text())
    lines=["# C46、C47、C49 自动汇总（待人工复核）","",
           "同一视野先平均三种子。区间按视野或模拟构型配对重抽 10000 次。所有结果均为探索性。","",
           "[协议](2026-12-27_Task4_C46_C49_protocol.md) · [记录](../output/Task4/PI_sLSSIM/archive_records/c46_49_pilot/INDEX.md)","",
           "## C46 留出集绝对误差",""]
    for k,v in r["sim"]["held"].items():
        lines.append(f"- {k} {v}")
    lines+=["","## C47 和 C49 高频相关（HF15）","","|样本|方法|经典|盲搜|HiFi|相对 Two 的来源交互及区间|投影选择|相对最强固定来源|","|---|---|---:|---:|---:|---|---:|---:|"]
    for key,v in r["real"].items():
        for m,w in v["HF15"].items():
            a,b,c=w["fixed"]
            d,l,h=w["interaction"]
            lines.append(f'|{key}|{m}|{a:.5f}|{b:.5f}|{c:.5f}|{d:.5f} [{l:.5f},{h:.5f}]|{w["selected"]:.5f}|{w["vs_best"][0]:+.5f}|')
    lines+=["",f'八个弱轴实际翻转后 C20 全场 HF15 差 {r["real"]["C20"]["flip_all_gap"]:.5f}。',"",
            "复算入口为 Task4/PI_sLSSIM/report_c46_pilot.py。内部包只复算统计。",""]
    for tag in ("c46_response","c47_interaction","c49_selection"):
        lines.append(f"![{tag}](../output/Task4/PI_sLSSIM/{tag}_comparison.png)")
    p=ROOT/"log/2026-12-27_Task4_C46_C49_results.md"
    if not p.exists():
        p.write_text("\n".join(lines),encoding="utf8")
        with (p.parent/"README.md").open("a",encoding="utf8") as f:
            f.write(f"\n- [C46、C47、C49 自动汇总]({p.name})\n")


def optics():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"optics.db"
        ro=sqlite3.connect(DB.as_uri()+"?mode=ro",uri=True)
        copy=sqlite3.connect(path)
        ro.backup(copy)
        ro.close()
        copy.close()
        for rid in IDS:
            if (D/f"run_{rid}.json").exists():
                continue
            state("optics_on_copy",run=rid)
            subprocess.run(PY+[str(S/"backfill_optical_metrics.py"),"--db",str(path),"--run-ids",str(rid)],check=True)
            with closing(sqlite3.connect(path)) as con:
                con.row_factory=sqlite3.Row
                rows=[dict(r) for r in con.execute("select run_id,sample_name,metric_id,squirrel_rse,model_fwhm_px,gt_fwhm_px from sim_metrics where run_id=? and eval_split='biosr4_val' order by sample_name",(rid,))]
            assert len(rows)==34 and all(r["squirrel_rse"] is not None for r in rows)
            save(f"run_{rid}",dict(run_id=rid,rows=rows))
            with (D/"INDEX.md").open("a",encoding="utf8") as f:
                f.write(f"\n- [Run {rid}](run_{rid}.json) · 34 fields\n")
        state("complete",runs=IDS)


if __name__=="__main__":
    try:
        pilot()
        optics()
    except Exception:
        state("failed",detail=traceback.format_exc())
        raise
