"""Refresh the C8/C9 stage report after each completed run."""
from run_c89 import PROJECT_ROOT, DB, TERMS
from pathlib import Path
import sqlite3
import sys
import torch

report = PROJECT_ROOT / "log/2026-12-20_Task4_C89.md"
db = sqlite3.connect(DB)
lines = ["# C8/C9 物理约束对照", "",
         "研究问题：局部逆方差加权能否优于等初始梯度的均匀或打乱权重？鲁棒损失能否改善成像？",
         "沿用[前期光学标定与数据来源](2026-12-19_Task4_physics.md)，BioSR 279 组训练，16 个验证细胞，四种压力条件复用相同细胞。RCAN、种子 42、60 轮、每轮 512 块、128 px、批量 8。单种子探索，不能据此声称分辨率提高。",
         "C8 按块归一化逆方差，shuffle 在方向内打乱，half/double 改变强度。C9 保留 Run 84 标准化，使用 [Huber 1964](https://doi.org/10.1214/aoms/1177703732) 或 Cauchy。尺度取 Run 84 训练前 128 块的绝对标准化残差 P90。各项仅匹配首批参数梯度范数，后续梯度可变。",
         "", "## 成像结果", "", "仅列完整的 16 样本组。Δ 为相对 Run 84 的 PSNR 差。", "",
         "|Run|方法|条件|PSNR|Δ dB|SSIM|NRMSE|FWHM px|RSE|","|---|---|---|---|---|---|---|---|---|"]
extra = []
n = 0
for term in ("l1","c7noise",*TERMS):
    row = db.execute("SELECT run_id,ckpt_path FROM sim_runs WHERE model_name=? AND epochs=60 ORDER BY run_id DESC LIMIT 1",
                     (f"PI-sLSSIM-RCAN (matched_{term}_s42)",)).fetchone()
    if not row:
        continue
    rid,path = row
    ck = torch.load(PROJECT_ROOT/path,map_location="cpu",weights_only=True)
    if term in TERMS:
        d = ck["phase_diagnostics"]
        if not extra:
            extra.extend(["## 训练集残差诊断", "", "每行是项数、P50、P90、P95、P99。DC 分组按亮度三分位。", *[f"- {k} {v}" for k,v in d["stats"].items()], "", "## 物理项系数与梯度比（首批及每五轮首批）", ""])
        ratios = [round(a[-1],5) for a in d["grad"]]
        extra.append(f"- [{term}](../{Path(path).as_posix()}) λ={ck['phase_weight']:.6g}，梯度比 {ratios}")
    for split,p,s,e,f,r in db.execute("""SELECT eval_split,avg(model_psnr),avg(model_ssim),avg(model_nrmse),avg(model_fwhm_px),avg(squirrel_rse)
            FROM sim_metrics WHERE run_id=? GROUP BY eval_split HAVING count(distinct sample_name)=16 AND count(*)=16""",(rid,)):
        ref = db.execute("SELECT avg(model_psnr) FROM sim_metrics WHERE run_id=84 AND eval_split=?",(split,)).fetchone()[0]
        vals = "|".join("—" if v is None else f"{v:.5f}" for v in (p,p-ref,s,e,f,r))
        lines.append(f"|{rid}|{term}|{split}|{vals}|")
        n += 1
done = "--final" in sys.argv and n==45
lines.insert(2,"已完成 45 组评测。" if done else f"阶段记录，已汇总 {n}/45 组，含两个基线。完整配对检查在压力评测时执行。")
lines.extend(["",*extra,"","## 复现","", "从仓库根目录运行，已有完整常规评测的训练会跳过。详见[数据库](../db/sim_experiments.db)。","",r"```powershell",r".\.venv\Scripts\python.exe Task4\PI_sLSSIM\run_c89.py","```",""])
report.write_text("\n".join(lines),encoding="utf8")
if "--final" in sys.argv and not done:
    raise RuntimeError("Missing evaluation rows")

