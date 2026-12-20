"""C10-3/4: frozen Run 84 diagnostic on the three training levels."""
from pathlib import Path
import importlib
import random
import sqlite3
import sys
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
train = importlib.import_module("Task4.PI_sLSSIM.1_PI_sLSSIM_Training")
from Task4.pupil_fit import training_calibration, RawPhaseLoss
from Task4.PI_sLSSIM.phase_controls import C10


def gradient_pair(physics, supervised, net):
    params = tuple(p for p in net.parameters() if p.requires_grad)
    def vector(loss, retain):
        grads = torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
        return torch.cat([(g if g is not None else torch.zeros_like(p)).float().reshape(-1)
                          for g,p in zip(grads, params)])
    a, b = vector(physics, True), vector(supervised, False)
    gp, gs = a.norm(), b.norm()
    if min(gp.item(), gs.item()) <= 0:
        raise ValueError("Undefined cosine for zero gradient")
    return gp.item(), gs.item(), (torch.dot(a,b)/(gp*gs)).item()


def audit(db):
    torch.backends.cudnn.benchmark = True
    path = db.execute("SELECT ckpt_path FROM sim_runs WHERE run_id=84").fetchone()[0]
    ck = torch.load(PROJECT_ROOT / path, map_location="cpu", weights_only=True)
    ids, config = training_calibration()
    assert ids == ck["phase_calibration_runs"]
    args = ck["training_args"]
    net = train.PIDLsLSSIM_RCAN(in_channels=10, out_channels=1, features=args["features"],
        num_groups=args["num_groups"], num_rcab=args["num_rcab"], proximal_steps=0,
        psf_sigma_px=args["psf_sigma"]).cuda().eval()
    net.load_state_dict(ck["model_state_dict"])
    phase = RawPhaseLoss(config, True, 128).cuda()
    pairs = train.discover_task4_samples(PROJECT_ROOT / "datasets/Task4/train")
    data = train.PIsLSSIMPatchDataset(samples=pairs, patch_size=128, samples_per_epoch=512,
        psf_sigma_px=args["psf_sigma"], input_mode="full9", frame_equalize=False,
        online_stress_prob=0., zernike_aug_prob=0., zernike_max_rms=.1)
    data.phase_config = config
    rows, angles = [], []
    for level in ("02","05","08"):
        group = sorted(p for p in pairs if p[0].stem.endswith("_level_" + level))
        assert len(group) == 93
        values, sims = [], {}
        for i,pair in enumerate(group):
            random.seed(42+i)
            np.random.seed(42+i)
            data.samples = [pair]
            x,y,*meta = [t.unsqueeze(0).cuda() for t in data[0]]
            with torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                pred = net(x)
            r,v = phase(pred, *meta, components=True)
            physics = .001 * (r.square()/v).mean()
            gp, gs, cos = gradient_pair(physics, (pred.float()-y).abs().mean(), net)
            sims.setdefault(pair[0].stem.split("_Cell_")[0], []).append(cos)
            values.append([v.reciprocal().mean().item(),physics.item(),gp,gs,gp/gs])
        assert np.isfinite(values).all()
        row = f"|{level}|93|" + "|".join(f"{v:.6g}" for v in np.mean(values,0)) + "|"
        print(row,flush=True)
        rows.append(row)
        assert len(sims) == 2
        for key, group_cos in [("All", sum(sims.values(), [])), *sims.items()]:
            a = np.asarray(group_cos)
            assert np.isfinite(a).all() and np.max(abs(a)) <= 1.00001
            q1, median, q3 = np.quantile(a, [.25,.5,.75])
            line = (f"|{level}|{key}|{len(a)}|{a.mean():.4f}|{median:.4f}|"
                    f"{q1:.4f} to {q3:.4f}|{sum(a<0)}|{np.mean(a<0):.1%}|")
            angles.append(line)
            print(line, flush=True)
    return rows, angles


if __name__ == "__main__":
    db = sqlite3.connect(PROJECT_ROOT / "db/sim_experiments.db")
    rows, angles = audit(db)
    lines = ["# C10 逆方差权重分解", "",
        "检验 Run 84 的收益是否依赖块内权重位置。沿用[光学标定与方法来源](2026-12-19_Task4_physics.md)，参考[C8/C9](2026-12-20_Task4_C89.md)。",
        "C10-1 使用每块有效区域的平均逆方差，C10-2 在各方向内随机置换位置，三相共用置换。均保留块均值和 λ=0.001。RCAN，种子 42，60 轮，每轮 512 块，批量 8，128 px。",
        "", "## C10-3 训练集诊断", "",
        "冻结 Run 84，每档每细胞按训练裁剪规则取一块。下表为逐块算术均值，物理损失及参数梯度范数已乘 λ。末列先逐块求比再平均。该快照无法还原训练过程或批内梯度抵消。",
        "", "|档位|块数|平均逆方差|物理损失|物理梯度|L1 梯度|梯度比|","|---|---|---|---|---|---|---|",*rows,
        "", "## C10-4 Gradient alignment", "",
        "Run 84, same training patches as C10-3. Cosine of full parameter gradients of the raw phase loss and supervised L1, before Adam. Negative means local conflict. A single frozen snapshot cannot establish effects on validation performance.",
        "", "|Level|Structure|N|Mean|Median|IQR|Negative|Fraction|","|---|---|---|---|---|---|---|---|",*angles,
        "", "## 重建评测", "", "只列完整 16 细胞组。压力集复用验证细胞，单种子结果仅供探索。",
        "", "|Run|方法|条件|PSNR|SSIM|NRMSE|FWHM px|RSE|","|---|---|---|---|---|---|---|---|"]
    for term in ("l1","c7noise",*C10):
        entry = db.execute("SELECT run_id,ckpt_path FROM sim_runs WHERE model_name=? AND epochs=60 ORDER BY run_id DESC LIMIT 1",
                           (f"PI-sLSSIM-RCAN (matched_{term}_s42)",)).fetchone()
        if not entry:
            continue
        rid,path = entry
        for split,*metrics in db.execute("""SELECT eval_split,avg(model_psnr),avg(model_ssim),avg(model_nrmse),
            avg(model_fwhm_px),avg(squirrel_rse) FROM sim_metrics WHERE run_id=? GROUP BY eval_split
            HAVING count(*)=16 AND count(distinct sample_name)=16""",(rid,)):
            vals = "|".join(f"{x:.5f}" if x is not None else "—" for x in metrics)
            lines.append(f"|{rid}|[{term}](../{Path(path).as_posix()})|{split}|{vals}|")
    lines.extend(["","[逐样本数据库](../db/sim_experiments.db)。从项目根目录复现，跳过已有完整常规评测的训练。","",
        r"```powershell",r".\.venv\Scripts\python.exe Task4\PI_sLSSIM\run_c10.py","```",""])
    (PROJECT_ROOT/"log/2026-12-20_Task4_C10.md").write_text("\n".join(lines), encoding="utf8")
