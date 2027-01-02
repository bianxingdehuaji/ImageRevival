"""Build the final editable SIM presentation PPTX, v2 (Master Reviewer Minor Revision, 2026-12-28).

v2 errata (P0-1/P0-2, P1-1..P1-7, Conclusion rework) override the production spec where they differ;
notes for revised slides come from NOTES_OVERRIDE, the rest are parsed from the spec.

Blueprint: report/2026-12-28_SIM_presentation_slides_spec_production.md
Output:    report/2026-12-28_SIM_presentation_final.pptx
Original PNGs are only read; crops are made in memory (PIL.Image.crop) and embedded losslessly.
Usage: .venv\\Scripts\\python.exe Task4/PI_sLSSIM/build_sim_presentation_20261228.py [--verify-only]
"""
from __future__ import annotations

import argparse
import io
import re
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from lxml import etree

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPEC = PROJECT_ROOT / "report" / "2026-12-28_SIM_presentation_slides_spec_production.md"
OUT = PROJECT_ROOT / "report" / "2026-12-28_SIM_presentation_final_v2.pptx"
FIG = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "presentation_figures"
R221 = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "r221_experiment_figures"
C47 = PROJECT_ROOT / "output" / "Task4" / "PI_sLSSIM" / "c47_interaction_comparison.png"
F1 = R221 / "f1_source_switch_bsim_comparison.png"
F3 = R221 / "f3_train_infer_interaction_comparison.png"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
STEEL = RGBColor(0x2B, 0x6C, 0xB0)
RED = RGBColor(0xC5, 0x30, 0x30)
DARK = RGBColor(0x1A, 0x20, 0x2C)
GREY = RGBColor(0x4A, 0x55, 0x68)
LINE = RGBColor(0xCB, 0xD5, 0xE0)
PALE = RGBColor(0xF8, 0xFA, 0xFC)
LATIN = "Arial"
EA = "Microsoft YaHei"

# (file, crop box or None) -- expected embedded images
IMAGES = {
    "s1": (FIG / "s1_research_question_flow.png", None),
    "p1": (FIG / "p1_sim_optics_schematic.png", None),
    "p2": (FIG / "p2_full9_dc3_gt_comparison.png", None),
    "s2": (FIG / "s2_full9_dc3_ablation_flow.png", None),
    "p3": (FIG / "p3_dc_matching_before_after_comparison.png", None),
    "s3": (FIG / "s3_grating_experiment_flow.png", None),
    "p4": (FIG / "p4_grating_recon_hits_comparison.png", None),
    "p5": (FIG / "p5_phase_swap_compensation_schematic.png", None),
    "p6": (FIG / "p6_mt_phase_control_comparison.png", None),
    "f1ab": (F1, (0, 80, 2926, 910)),
    "p7": (FIG / "p7_shared_carrier_2x2_comparison.png", None),
    "s4": (FIG / "s4_train_infer_cross_flow.png", None),
    "f3cd": (F3, (0, 995, 2782, 1810)),
    "c47": (C47, None),
    "f1cde": (F1, (0, 940, 2926, 1785)),
}


# ---------------------------------------------------------------- helpers
def set_font(run, size, color=DARK, bold=False):
    f = run.font
    f.size = Pt(size)
    f.bold = bold
    f.color.rgb = color
    f.name = LATIN
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rpr, qn(tag))
        el.set("typeface", EA)


TOKEN = re.compile(r"(\*\*.+?\*\*|!!.+?!!)")


def add_runs(par, text, size, color, bold):
    """Markup: **bold**, !!red bold!!."""
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith("**"):
            r = par.add_run(); r.text = part[2:-2]; set_font(r, size, color, True)
        elif part.startswith("!!"):
            r = par.add_run(); r.text = part[2:-2]; set_font(r, size, RED, True)
        else:
            r = par.add_run(); r.text = part; set_font(r, size, color, bold)


def tb(slide, x, y, w, h, lines, size=15, color=DARK, bold=False, align=PP_ALIGN.LEFT,
       spacing=1.22, anchor=MSO_ANCHOR.TOP, space_after=4, fill=None, bar=None):
    if fill is not None or bar is not None:
        if fill is not None:
            bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
            bg.fill.solid(); bg.fill.fore_color.rgb = fill; bg.line.fill.background(); bg.shadow.inherit = False
        if bar is not None:
            b = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(0.06), Inches(h))
            b.fill.solid(); b.fill.fore_color.rgb = bar; b.line.fill.background(); b.shadow.inherit = False
        x, w = x + 0.15, w - 0.2
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    if isinstance(lines, (str, tuple)):
        lines = [lines]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(space_after)
        sz, col, bd, txt = size, color, bold, ln
        if isinstance(ln, tuple):  # (text, size, color, bold)
            txt, sz = ln[0], ln[1]
            col = ln[2] if len(ln) > 2 else color
            bd = ln[3] if len(ln) > 3 else bold
        add_runs(p, txt, sz, col, bd)
    return box


def img_bytes(key):
    path, crop = IMAGES[key]
    with Image.open(path) as im:
        im.load()
        if crop is not None:
            im = im.crop(crop)
        buf = io.BytesIO()
        im.save(buf, format="PNG")  # lossless
        return buf, im.size


def pic(slide, key, x, y, w, h, halign="center", valign="top"):
    buf, (pw, ph) = img_bytes(key)
    ar = pw / ph
    if w / h > ar:
        nh, nw = h, h * ar
    else:
        nw, nh = w, w / ar
    ox = x + {"left": 0, "center": (w - nw) / 2, "right": w - nw}[halign]
    oy = y + {"top": 0, "center": (h - nh) / 2, "bottom": h - nh}[valign]
    shp = slide.shapes.add_picture(buf, Inches(ox), Inches(oy), Inches(nw), Inches(nh))
    shp.name = f"FIG_{key}"
    return shp


_LN_ORDER = ["a:lnL", "a:lnR", "a:lnT", "a:lnB"]


def _border(cell, side, width_pt, color):
    """Insert a:ln* in schema order (lnL, lnR, lnT, lnB) before any fill element."""
    tcPr = cell._tc.get_or_add_tcPr()
    tag = {"T": "a:lnT", "B": "a:lnB", "L": "a:lnL", "R": "a:lnR"}[side]
    old = tcPr.find(qn(tag))
    if old is not None:
        tcPr.remove(old)
    ln = etree.Element(qn(tag), w=str(int(width_pt * 12700)), cap="flat", cmpd="sng", algn="ctr")
    rank = _LN_ORDER.index(tag)
    idx = sum(1 for ch in tcPr if ch.tag in {qn(t) for t in _LN_ORDER[:rank]})
    tcPr.insert(idx, ln)
    if width_pt <= 0:
        etree.SubElement(ln, qn("a:noFill"))
    else:
        sf = etree.SubElement(ln, qn("a:solidFill"))
        etree.SubElement(sf, qn("a:srgbClr"), val=str(color))
        etree.SubElement(ln, qn("a:prstDash"), val="solid")


def table(slide, x, y, w, rows, colw, size=14, aligns=None, row_h=0.42, header_color=NAVY):
    nr, nc = len(rows), len(rows[0])
    gf = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tbl = gf.table
    tblPr = tbl._tbl.tblPr
    for attr in ("firstRow", "bandRow"):
        tblPr.set(attr, "0")
    style = tblPr.find(qn("a:tableStyleId"))
    if style is not None:
        tblPr.remove(style)
    tot = sum(colw)
    for j, cw in enumerate(colw):
        tbl.columns[j].width = Inches(w * cw / tot)
    for i in range(nr):
        tbl.rows[i].height = Inches(row_h)
        for j in range(nc):
            c = tbl.cell(i, j)
            c.fill.background()
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.04)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            al = PP_ALIGN.LEFT
            if aligns:
                al = {"l": PP_ALIGN.LEFT, "r": PP_ALIGN.RIGHT, "c": PP_ALIGN.CENTER}[aligns[j]]
            for k, seg in enumerate(str(rows[i][j]).split("\n")):
                p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
                p.alignment = al
                p.line_spacing = 1.1
                if i == 0:
                    add_runs(p, seg, size, header_color, True)
                else:
                    add_runs(p, seg, size if k == 0 else size - 2, DARK if k == 0 else GREY, False)
            for side in "LR":
                _border(c, side, 0, LINE)
            _border(c, "T", 1.75 if i == 0 else (0.75 if i == 1 else 0.5), NAVY if i <= 1 else LINE)
            _border(c, "B", 1.75 if i == nr - 1 else (0.75 if i == 0 else 0.5), NAVY if (i == nr - 1 or i == 0) else LINE)
    return gf


def header(slide, eyebrow, title, tsize=24):
    tb(slide, 0.55, 0.16, 12.2, 0.32, (eyebrow, 11, STEEL, True))
    tb(slide, 0.55, 0.42, 12.3, 0.62, (title, tsize, NAVY, True), spacing=1.0)
    ln = slide.shapes.add_connector(1, Inches(0.55), Inches(1.0), Inches(12.78), Inches(1.0))
    ln.line.color.rgb = LINE
    ln.line.width = Pt(0.75)


def footer(slide, note, page):
    size = 10.5 if len(note) <= 72 else 10
    tb(slide, 0.45, 6.98, 11.0, 0.45, (note, size, GREY), spacing=1.05, anchor=MSO_ANCHOR.BOTTOM)
    tb(slide, 11.3, 7.02, 1.5, 0.35, (page, 11, GREY, True), align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.BOTTOM)


# ---------------------------------------------------------------- notes
def load_notes():
    md = SPEC.read_text(encoding="utf-8")
    sections = re.split(r"\n### Slide (\d\d)", md)
    notes = {}
    for i in range(1, len(sections), 2):
        num, body = int(sections[i]), sections[i + 1]
        m = re.search(r"\*\*Speaker Notes\*\*：\s*\n(.*?)(?:\n---|\Z)", body, re.S)
        if not m:
            raise RuntimeError(f"Notes missing for slide {num}")
        txt = " ".join(s.strip() for s in m.group(1).strip().splitlines() if s.strip())
        txt = txt.replace("`", "").replace("**", "")
        notes[num] = txt
    if sorted(notes) != list(range(1, 20)):
        raise RuntimeError(f"Notes parsed for {sorted(notes)}")
    notes.update(NOTES_OVERRIDE)
    return notes


NOTES_OVERRIDE = {
    2: "假设我们要在两种学习型结构光显微重建算法之间做选择。两种方法看的是完全相同的微管原始曝光，模型权重都已训练完成并保持冻结，评价参考和打分指标也完全一致。第一次比较，一种方法领先。随后我们不动任何原始图像，也不改动两组网络权重，只把双方共同依赖的一组照明载频换成另一种估计结果。结果出现了一个反直觉的现象：两种方法与参考图的平均高频相关都提高了，但原先落后的那一方提升幅度更大，最终实现反超。需要说明的是，我们观察到排名可以随载频来源改变，但本工作并没有建立完整的载频误差传播理论，也不试图解释两种管线响应幅度不同的全部物理原因；我们关注的是评价层面的问题：当双方共享相同载频时，模型排名是否仍然依赖载频来源。围绕这一现象，我们提出两个相连的问题：第一，模型输出能否正确跟随条纹照明所编码的结构变化；第二，更换共享载频来源时，模型间的相对排名与训练收益是否稳健。为了理解载频为何如此关键，我们先回到一次标准结构光采集的光学原理。",
    7: "这一页集中定义后文会反复出现的简称。左边是六类模型：直接接收 9 帧的 Full9 和去相位均值的 DC3；两种显式解调前端 FullStem 和 EqFullStem；以及真实细胞主实验里对比的 Two-stage 两阶段模型和 Aniso 方向差分模型。EqFullStem 的做法是：先对每个方向的三帧原始曝光减去暗背景，计算各方向的净平均强度，再用每个方向独立的一个标量做强度均衡，缩放系数限制在 0.5 到 2.0 之间；归一化之后才执行盲载频估计、显式频谱搬移和门控，得到的物理特征再输入 RCAN。这一均衡是显式物理前端里的确定性预处理，没有可学习参数，并不是神经网络内部的特征归一化模块。右边是三类载频估计来源：Classic 是项目采用的经典载频估计；Triad 是带共享半径约束的三方向盲载频估计——它在限定频率范围内先对三方向粗搜索，再由最强方向估计共享载频半径来辅助弱方向搜索与细化，并非完全无先验；HiFi 则是经方向符号消歧后的 HiFi-SIM 派生载频参数，仅提供载频向量，不等同于运行完整的 HiFi-SIM 重建算法。最后请区分两个容易混淆的概念：模拟实验里的“方向均值配平”发生在模拟样品构造阶段，匹配两个目标的无噪方向均值；EqFullStem 的“方向强度均衡”发生在真实或模拟曝光进入显式解调之前的预处理阶段，校正的是各照明方向原始曝光的强度。二者分属不同环节，不能混为一谈。下面进入第一项受控实验。",
    12: "现在正面回答开场的问题。图内标题中的 C20 即指这批外部 BioTISR 微管 44 个视野。当两套管线各自使用原生载频估计时，Aniso 平均领先 +0.0880，但这一原生差距混杂了各自估参算法的影响。为此我们保持各模型内部权重固定，让双方每次共享完全相同的载频向量，再整体从 Classic 切换为 HiFi。看图 (a)(b) 与左下表：共享 Classic 时，Aniso 为 0.11552，Two-stage 为 0.08276，Aniso 领先 +0.03276；切换为共享 HiFi 后，两模型的平均 HF15 均提高——Two-stage 平均提高约 0.154 至 0.23635，Aniso 平均提高约 0.075 至 0.19015。逐视野看，44 个视野中有 42 个视野两模型的 HF15 同时提高。由于 Two-stage 平均改善幅度更大，平均排名反转，Aniso − Two 变为 −0.04620，差中差交互 I = −0.07896（95% 区间 [−0.09836, −0.05975]）。这里请区分三个统计量：42/44 是两模型同时改善的视野数；33/44（75.0%）是排名发生翻转的视野数；其中 32/44 由 Aniso 领先转为 Two-stage 领先，另有 1 个呈相反变化，11 个保持原排名。这组 44 场比较属于事后探索性分析，而且更高的 HF15 也不能证明 HiFi 更接近真实载频。它说明即便双方共享完全相同的载频向量，估计来源的选择仍足以改变模型比较结论。下面我们看一个具体微管视野的 2×2 视觉对照。",
    14: "为了检验载频来源效应是否仅局限于跨架构比较，我们回到 BioSR 四种结构共 34 个视野，固定同一个 Aniso 网络架构，比较两组分别训练的权重：采用 Classic 载频训练的一组（图中标记为 C50）和采用 Triad 盲搜载频训练的一组。推理时，同一模型切换推理载频来源时始终保持自身权重冻结。看下方 F3(c)(d) 与右上数值：共享 Classic 推理载频时，经典训练组平均高出 +0.3023 dB；共享推理载频切换为 Triad 后，这一训练优势降至 +0.1007 dB，且 95% 区间跨零；在共享 HiFi 派生载频下，训练差为 +0.3366 dB。Classic 与 Triad 两个推理条件之间的差中差交互 I = ΔPSNR_Classic − ΔPSNR_Triad = +0.2016 dB，95% 区间 [0.1067, 0.2991]，34 个视野中有 30 个交互为正。内质网 ER 组的交互点估计为负（−0.0266 dB），但置信区间跨零，不能视为已确认的稳定反向效应。需要明确，这里比较的是训练收益幅度如何随推理载频来源变化；HiFi 条件下收益并未降低，因此不能概括为切换任意载频来源都会降低收益；它也不是再次证明跨架构排名反转。它与 Results III 使用不同数据集和指标，效应量不能直接合并，但共同指向模型比较结论对推理载频来源的条件依赖。下面我们检验跨生物结构与异仪器案例中的边界。",
    15: "为了判断这一现象能否扩展到其他生物结构，我们进一步检查了 BioTISR 中的 CCPs 和溶酶体。在微管上，共享载频由 Classic 切换至 HiFi 后，平均领先者由 Aniso 变为 Two-stage，44 个视野中有 33 个发生排名反转。CCPs 也出现了相同方向的平均排名反转，Aniso 减 Two-stage 的平均差值由 +0.02100 变为 −0.09997，12 个视野中有 10 个发生翻转。溶酶体则有所不同：平均差值由 +0.02075 变为 +0.02793，虽然其中仍有 2 个视野发生个体排名变化，但 Aniso 在两种共享条件下均保持平均领先。这里需要区分两个统计层级：结构组的平均排名是否改变，以及组内有多少个视野发生排名翻转。同时，左侧交互图反映的是模型相对差距发生了多少变化，仅凭负交互不能断言排名发生反转，还需要检查切换前后的差值符号。这些结果说明，目前观察到的排名反转存在条件依赖性。不同结构之间还可能伴随样品频谱、信噪比、标记密度、曝光强度、调制深度以及载频估计难度等因素的变化，当前实验尚未独立控制这些变量，因此不能将差异完全归因于生物结构本身。如果再跨出 BioTISR 数据集，换到另一套显微仪器采集的 B-SIM 线粒体数据上，又会看到什么现象？我们看下一页。",
    17: "最后回到开场提出的两个问题：学习型 SIM 重建是否能够利用条纹调制所携带的结构信息，以及我们观察到的模型优势在多大程度上依赖载频估计来源。这项研究主要得到三个结果。第一，全图重建指标不足以单独判断模型对调制信息的利用。在输入消融对照中，Full9 与 DC3 的平均 PSNR 仅相差 0.020 dB；而在另一组方向均值配平的光栅判别对照中，Full9 每轮命中 1 到 16 对，两种显式解调前端每轮都达到 24/24。这两组实验比较的模型不同，不能混为一谈，也不能据此认为 Full9 完全忽略相位，或把模拟光栅判别率当作真实细胞的细节恢复率。第二，即使两种模型共享相同的载频向量，模型的相对排名仍然可能依赖载频估计来源。在外部微管数据上，从共享 Classic 切换到共享 HiFi 派生载频后，两模型的平均 HF15 都有所提高，但由于改善幅度不同，Aniso 减 Two-stage 的差值由 +0.03276 变为 −0.04620，44 个视野中有 33 个发生排名反转。这是事后探索性分析，不说明 HiFi 更接近真实载频，也不意味着所有结构都会反转。第三，这种条件依赖性也体现在同一架构的训练收益上。在 BioSR 34 个视野上固定 Aniso 架构后，经典训练相对 Triad 训练的 PSNR 收益，在共享 Classic 和共享 Triad 推理条件下分别为 +0.3023 和 +0.1007 dB，交互为 +0.2016 dB；这是训练收益幅度的变化，不是又一次跨架构排名反转。基于这些发现，我们建议在评价学习型 SIM 时增加两类互补检验。一类从调制信息出发，在匹配无噪方向均值的条件下改变调制所编码的目标结构，观察重建能否正确响应。另一类从载频标定出发，同时报告原生管线与多套共享载频来源下的模型差距，并明确训练和推理时各自采用的载频来源。目前的结果说明，这两个问题都值得独立检验；它们之间是否存在可以定量预测的普遍联系，还需要进一步研究。谢谢大家。",
    18: "如果评委问“除了调制响应和载频，全图 PSNR 还会受到哪些因素影响”，可以用这组合成极端低光主对照来回答。实验使用 16 个视野，采用指定的合成极低信噪比联合退化，45 光子，固定 min–max 归一化和 Triad 载频估计，比较去掉额外高频通道的多档 Wiener 方案与重复 0.50 单档。多档方案的全图 PSNR 提高 0.984 dB，经 Bonferroni 校正的 98.33% 区间为 [0.612, 1.320] dB；HF15，也就是 0.15 到 0.30 cyc/HR px 频带的相关，提高 0.0598；而更高频带 HF22，即 0.22 到 0.34 cyc/HR px 频带的相关，平均变化为 −0.0085。两个相关指标都是无量纲的；HF22 的负值只是平均变化的点估计，我们没有做对应的推断统计，因此不宣称 HF22 显著下降。注意这里的 +0.984 dB 对应 16 场主对照，不是 34 场扩展实验的结果，也不能直接外推到真实弱光显微成像条件。结论是：全图抗噪收益与不同频带的结构恢复表现需要分别评价。",
    19: "如果评委问“既然载频来源影响这么大，能不能自动帮每个视野挑出合适的载频”，我们进一步尝试过使用一个预先固定的无参考投影评分规则，在 Classic、Triad 和 HiFi 三种来源之间逐视野选择载频。检查实际选择记录发现，在这 44 个微管视野中，当前规则全部选择了 Triad，Classic 和 HiFi 都是 0 次。因此，两条模型管线的最终结果恰好与固定使用 Triad 完全一致。这也解释了为什么 Two-stage 的 HF15 为 0.17531，Aniso 为 0.17075，两者均未达到当前测试集中事后表现最好的固定 HiFi 来源，分别为 0.23635 和 0.19015。这一结果说明，当前评分规则在本批数据上未产生有效的逐视野选择差异，但它不能用于否定其他自适应选择策略的潜力，也不说明 HiFi 是载频真值或 Triad 在所有条件下都最差。同时，事后最佳固定来源仅用作固定策略比较基准，不能视作逐视野自适应选择的理论上界。因此现阶段我们优先建议将多来源共享载频纳入常规敏感性报告。",
}


# ---------------------------------------------------------------- slides
def build():
    notes = load_notes()
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    S = []

    def new():
        s = prs.slides.add_slide(blank)
        S.append(s)
        return s

    # 01 Cover
    s = new()
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.35), Inches(7.5))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background(); bar.shadow.inherit = False
    tb(s, 1.05, 1.55, 11.4, 0.95, ("学习型结构光显微重建中的调制响应与载频依赖", 34, NAVY, True), spacing=1.0)
    tb(s, 1.05, 2.6, 11.4, 0.85, ("Modulation Sensitivity and Carrier-Source Dependence in Learned Structured Illumination Microscopy", 17, STEEL), spacing=1.1)
    tb(s, 1.05, 3.65, 11.4, 0.95, ("核心研究问题：学习型 SIM 重建如何利用照明编码信息，以及这种利用在多大程度上依赖照明参数的标定？", 16, GREY), bar=STEEL)
    tb(s, 1.05, 5.45, 11.4, 0.45, ("深圳大学（SZU）  ｜  2026-12-28", 14, GREY))
    footer(s, "", "1 / 17")

    # 02 Research question
    s = new()
    header(s, "01 · RESEARCH QUESTION", "当双方共享相同载频时，模型排名是否仍然依赖载频来源？")
    pic(s, "s1", 1.15, 1.1, 11.0, 4.0)
    tb(s, 0.65, 5.22, 5.8, 1.7, [
        "• 同一批真实微管 9 帧曝光、两组**权重冻结**的已训练模型、同一评价参考；",
        "• 仅更换双方**共享的照明载频来源**，两模型的**平均高频相关均提高**，原先落后的模型却实现**反超**。"], 15.5)
    tb(s, 6.85, 5.22, 5.9, 1.7, [
        "• **问题 1（调制响应）**：模型输出能否正确跟随条纹照明所编码的结构变化？",
        "• **问题 2（载频依赖）**：更换共享载频来源时，模型间的相对排名与训练收益是否稳健？"], 15.5)
    footer(s, "具体数值与统计分析见 Results III；开场现象不预设哪套载频估计更接近真实值。", "2 / 17")

    # 03 Background
    s = new()
    header(s, "02 · BACKGROUND", "相移分离调制分量，载频决定频谱搬移的位置", 25)
    pic(s, "p1", 0.55, 1.08, 12.23, 3.44)
    tb(s, 0.55, 4.62, 6.6, 2.3, [
        "• **9 帧采集**：3 个照明方向 × 每方向 3 次等间隔相移。",
        "• **相移分离（→ 问题 1）**：分离 **0 级分量**与携带移频信息的 **±1 级分量**（不同级次频谱存在重叠，±1 级并非仅含高频）。",
        "• **载频搬移（→ 问题 2）**：沿照明载频向量 **±k 方向（垂直于照明条纹延伸方向）**搬移 ±1 级；理想线性 SIM 下，部分方向可达截止频率接近宽场两倍。"], 14.5, spacing=1.15, space_after=2)
    tb(s, 7.3, 4.62, 5.48, 2.3, [
        ("**严格区分四个方向：**", 14.5, NAVY),
        "1. 照明条纹延伸方向（实空间明暗条纹走向）",
        "2. 照明载频向量方向 ±k（垂直于条纹延伸方向）",
        "3. 频谱搬移方向（与 ±k 一致，垂直于条纹延伸方向）",
        "4. 模拟样品光栅方向（后续受控样品自身周期方向）"], 13.5, spacing=1.12, space_after=1, fill=PALE, bar=STEEL)
    footer(s, "基于理想线性 2D-SIM 与等间隔三步相移；理论截止频率扩展不等同于实测光学分辨率提升。", "3 / 17")

    # 04 Motivation I
    s = new()
    header(s, "03 · MOTIVATION", "去除方向内的显式相位差，全图 PSNR 仅相差 0.020 dB")
    pic(s, "p2", 0.5, 1.12, 6.5, 5.7)
    pic(s, "s2", 7.2, 1.12, 5.63, 1.82)
    tb(s, 7.2, 3.08, 5.63, 0.92, [("ΔPSNR = +0.020 dB", 26, RED, True),
                                   ("Full9: 30.930 dB  ｜  DC3: 30.910 dB", 13, GREY)], spacing=1.0, space_after=0,
       align=PP_ALIGN.CENTER, fill=PALE)
    tb(s, 7.2, 4.12, 5.63, 2.8, [
        "• **严格划分训练与验证**：Full9 与 DC3 在 **BioSR 训练集**分别从头训练（3 种子）→ 冻结权重 → 在相同 **16 个 BioSR 验证集视野**配对评价。",
        "• **全图指标局限**：0.020 dB 的均值差既不能证明统计等效，也不能断言 Full9 完全未使用相位信息；少量精细结构的变化容易在全图平均中被稀释。"], 14.5, spacing=1.15)
    footer(s, "评价样本为 BioSR 验证集 16 视野（CCPs 与微管，非训练样本），3 种子均值；P2 展示代表视野 Cell 052 (s42)，统一色阶 magma [0, 0.418]。", "4 / 17")

    # 05 Motivation II
    s = new()
    header(s, "03 · MOTIVATION · LITERATURE CONTEXT", "从照明参数敏感性研究到共享载频下的模型比较")
    table(s, 0.6, 1.2, 12.13, [
        ["代表工作", "已有探索", "本研究的进一步聚焦"],
        ["**PCA-SIM**\nQian et al., eLight, 3, 4 (2023).", "固定无噪原始图像，更换不同噪声数据所估参数做重建对比",
         "考察**两条冻结学习管线共用同一由真实曝光估计的载频来源**时的相对排名交互"],
        ["**DART-SIM**\nJiang et al., Biomed. Opt. Express (2026).", "联合扰动频率、方向、相位，并在固定其余参数时对载频模长进行 −2% 至 +2% 的单因素扫描",
         "聚焦**由真实曝光估计的载频来源切换 × 冻结模型**的排序反转，并结合匹配方向均值的受控光栅检验"],
        ["**信息恢复视角综述**\nAtibi & Preza, Entropy, 29(1), 18 (2027).", "从信息恢复视角建议交代基线、照明标定与跨仪器验证",
         "将评估倡议落实为**可重复的同视野共享载频交换实验**与受控调制诊断"],
    ], [3.0, 4.4, 4.7], size=14, row_h=0.95)
    tb(s, 0.6, 5.4, 12.13, 1.15, ("已有研究考察了 SIM 参数估计误差及其对重建质量的影响；本研究进一步关注，在相同观测与共享载频条件下，不同学习型重建方法的相对表现如何随估计来源变化。", 16, NAVY, True),
       anchor=MSO_ANCHOR.MIDDLE, fill=PALE, bar=NAVY)
    footer(s, "注：文中“估计来源”指由真实曝光估计的载频参数（非真实载频真值）；本工作不宣称首次固定曝光换参或普适 SOTA 架构。", "5 / 17")

    # 06 Methodology I
    s = new()
    header(s, "04 · METHODOLOGY", "两项配对实验 + 一项物理控制，拆解调制响应与载频依赖")
    table(s, 0.55, 1.2, 12.23, [
        ["实验环节", "核心问题", "固定条件", "主动改变", "观察量"],
        ["**实验 1**（Results I）", "输出能否跟随调制变化？", "模拟光栅对各方向无噪均值尽量匹配", "调制编码的**模拟样品光栅方向**", "方向判别命中数（/ 24）"],
        ["**物理控制**（Results II）", "相位顺序与载频符号是否一致？", "真实微管曝光、Aniso 权重固定", "交换第 2/3 帧 → 同步反转载频符号", "HF15 先下降再恢复至接近原始水平"],
        ["**实验 2**（Results III–IV）", "模型排名与训练收益是否稳健？", "真实细胞曝光、各模型内部权重固定", "双方共用的**载频估计来源**", "模型间 HF15 / PSNR 差中差"],
    ], [2.4, 2.5, 2.6, 2.5, 2.2], size=14, row_h=0.78)
    tb(s, 0.6, 4.62, 12.1, 2.3, [
        "• **主要多视野配对分析**：先在视野内平均 **3 个训练种子**，再按视野进行 **10,000 次配对 bootstrap**，报告**未校正的 95% 百分位区间**（不包含训练随机性与模型选择不确定性）。",
        "• **单 ROI 与特殊校正单独注明**：B-SIM 为单 ROI 案例，**不提供独立视野级置信区间**；备用抗噪主对照使用 Bonferroni 校正 **98.33% CI**；44 场外部微管比较属于**事后探索性分析**。"], 15, spacing=1.2)
    footer(s, "载频切换实验在各模型内部保持原始曝光与权重固定，各条件采用相同视野进行配对评价。", "6 / 17")

    # 07 Methodology II
    s = new()
    header(s, "04 · METHODOLOGY · DEFINITIONS", "统一界定对比模型架构与三类照明载频估计来源")
    tb(s, 0.55, 1.15, 6.2, 4.5, [
        ("对比模型架构", 15.5, NAVY, True),
        "• **Full9**：直接输入完整 9 帧曝光的端到端 RCAN（无显式载频估计）",
        "• **DC3**：同方向 3 帧取平均后从头训练的 RCAN",
        "• **FullStem**：显式相移解调、载频搬移及门控特征融合前端",
        "• **EqFullStem**：在 FullStem 基础上，于显式解调前加入各照明方向的**曝光强度均衡**（无可学习参数）",
        "• **Two-stage**：经典显式解调重建 + RCAN 后处理的两阶段管线",
        "• **Aniso**：基于方向差分与显式解调前端的学习型重建模型"], 14.5, spacing=1.15)
    tb(s, 7.05, 1.15, 5.73, 4.5, [
        ("三类照明载频来源", 15.5, NAVY, True),
        "• **Classic**：项目采用的经典载频估计流程",
        "• **Triad**：带共享半径约束的三方向盲载频估计——限定搜索范围、三方向粗搜索后，由最强方向估计**共享载频半径**辅助弱方向搜索与细化（非完全无先验）",
        "• **HiFi**：经过方向符号消歧的 **HiFi-SIM 派生载频估计**（仅提取共享载频向量，不等同于完整 HiFi-SIM 重建算法）"], 14.5, spacing=1.15)
    tb(s, 0.55, 5.78, 12.23, 0.95, "**关键区分**：模拟实验的**“方向均值配平”**在样品构造阶段匹配两个目标的无噪方向均值；EqFullStem 的**“方向强度均衡”**在显式解调前对各照明方向的原始曝光进行强度校正。",
       14.5, anchor=MSO_ANCHOR.MIDDLE, fill=PALE, bar=RED)
    footer(s, "全篇严格区分“HiFi 派生载频参数”与“完整 HiFi-SIM 重建算法”；Triad 实现含共享半径约束。", "7 / 17")

    # 08 Results I (1/2)
    s = new()
    header(s, "05 · RESULTS I · MODULATION SENSITIVITY", "方向均值配平将无噪 DC/AC 差范数比降至 3.43 × 10⁻¹⁵ 以下", 23.5)
    pic(s, "p3", 0.5, 1.12, 6.55, 5.75)
    pic(s, "s3", 7.25, 1.12, 5.58, 1.8)
    tb(s, 7.25, 3.1, 5.58, 3.85, [
        "• **任务构造**：**24 对**不同方向的模拟光栅（**900 光子**），通过 OTF 支撑内差分投影尽量消除无噪方向均值差异，使判别主要依赖调制信息。",
        "• **定量验证（无量纲 DC/AC 差范数比）**：",
        "   – 未配平原始总体：约 **0.0102**（Pair 0 示例：0.0017）；",
        "   – 配平后全体 24 对最大值：!!≤ 3.43 × 10⁻¹⁵!!（Pair 0 示例：2.08 × 10⁻¹⁵）。",
        "• **真实噪声保留**：配平针对无噪方向均值，实际模拟曝光仍包含**独立泊松散粒噪声与高斯读出噪声**。"], 14.5, spacing=1.15, space_after=3)
    footer(s, "严格区分 24 对全体统计（最大值 ≤ 3.43 × 10⁻¹⁵）与左图 Pair 0 单样本数值。", "8 / 17")

    # 09 Results I (2/2)
    s = new()
    header(s, "05 · RESULTS I · MODULATION SENSITIVITY", "方向均值配平后，显式解调前端每轮均 24/24 命中")
    pic(s, "p4", 0.45, 1.15, 8.65, 5.6)
    tb(s, 9.3, 1.15, 3.55, 3.2, [
        "**Full9**（无显式载频估计）",
        ("**1–16 / 24**（平均 margin −0.000348）", 14, GREY),
        "**FullStem**（盲估载频）",
        ("!!24 / 24!!（全部 9 轮，+0.095337）", 14, GREY),
        "**EqFullStem**（盲估载频）",
        ("!!24 / 24!!（全部 9 轮，+0.052970）", 14, GREY)], 14.5, spacing=1.12, space_after=2, fill=PALE, bar=NAVY)
    tb(s, 9.3, 4.5, 3.55, 2.4, "**Margin**：衡量正确配对相对交叉错配的归一化误差优势。正值表示正确配对误差更小，即重建变化与目标差异呈正相关。", 13.5, spacing=1.18)
    footer(s, "左图示 Pair 0 Target A (s42)；重复使用 24 对目标（3 种子 × 3 噪声），216 次判别不能视为 216 个独立样本；margin 不等同于物理分辨率或真实细胞细节恢复比例。", "9 / 17")

    # 10 Results II (1/2)
    s = new()
    header(s, "06 · RESULTS II · PHASE–CARRIER CONSISTENCY (MECHANISM)", "物理控制机制：相位逆序为什么导致频谱搬移错侧？", 25)
    pic(s, "p5", 0.5, 1.15, 12.33, 3.63)
    cols = [
        "**1. 原始约定**：相位序 [0, 1, 2] + +k → ±1 级分量搬向正确一侧。",
        "**2. 相位逆序**：仅交换第 2、3 帧为 [0, 2, 1]，沿用 +k → 三步相移代数使 ±1 级互换，频谱被!!搬向错误一侧!!。",
        "**3. 符号补偿**：保持逆序 [0, 2, 1]，载频取反 −k → 修正符号约定，将 ±1 级**重新搬回原位**。"]
    for i, c in enumerate(cols):
        tb(s, 0.55 + i * 4.12, 4.98, 3.95, 1.85, c, 15, spacing=1.18, fill=PALE, bar=[NAVY, RED, STEEL][i])
    footer(s, "物理控制用于核验解调管线对相位帧序与载频符号的代数一致性，不单独证明网络自身学会物理解调。", "10 / 17")

    # 11 Results II (2/2)
    s = new()
    header(s, "06 · RESULTS II · PHASE–CARRIER CONSISTENCY (REAL DATA)", "同步反转载频将真实微管的高频相关恢复至接近原始水平")
    pic(s, "p6", 0.45, 1.15, 8.6, 5.6)
    tb(s, 9.25, 1.12, 3.6, 1.15, [("44 场总体 HF15（3 种子场内平均）", 12.5, GREY),
                                   ("0.19015 → !!0.12013!! → 0.19014", 16, NAVY, True)],
       spacing=1.05, space_after=2, fill=PALE, bar=NAVY)
    tb(s, 9.25, 2.38, 3.6, 4.55, [
        "• **总体统计**：40 / 44 视野原序优于逆序；Original − Reversed 95% CI **[0.0536, 0.0868]**。",
        "• **代表单视野**（Cell 011, s42）：0.1968 → 0.1294 → 0.1966（区别于 44 场总体统计）",
        "• **核心边界**：BioTISR 外部微管 44 场、冻结 Aniso、HiFi 派生载频（各条件按原流程重估初相）；检验相移帧序与载频符号的**代数一致性**，不证明网络自主学会解调。"], 13, spacing=1.12, space_after=3)
    footer(s, "三个预测面板共享同一显示色阶，GT 参考图采用独立显示尺度，所有面板使用相同位置裁切。HF15 基于完整视野计算（0.15–0.30 cyc/HR px，不等同于光学分辨率）。", "11 / 17")

    # 12 Results III (1/2)
    s = new()
    header(s, "07 · RESULTS III · MAIN RESULT", "共享载频由 Classic 换为 HiFi：两模型平均 HF15 均提高，33/44 视野排名反转", 23)
    pic(s, "f1ab", 0.55, 1.08, 12.2, 3.46)
    table(s, 0.55, 4.7, 5.65, [
        ["HF15（44 场，3 种子均值）", "共享 Classic", "共享 HiFi"],
        ["Two-stage", "0.08276", "**0.23635**"],
        ["Aniso", "**0.11552**", "0.19015"],
        ["**Aniso − Two**", "**+0.03276**", "!!−0.04620!!"],
    ], [2.6, 1.5, 1.5], size=14, aligns="lrr", row_h=0.5)
    tb(s, 6.5, 4.62, 6.28, 2.3, [
        "• **交互**：I = (Aniso − Two)_HiFi − (Aniso − Two)_Classic = !!−0.07896!!",
        "• **95% 百分位区间**：!![−0.09836, −0.05975]!!",
        "• **逐视野排名翻转**：总计 !!33 / 44（75.0%）!! 发生反转——其中 **32 / 44（72.7%）** 由 Aniso 领先转为 Two-stage 领先，**1 / 44** 呈相反变化，**11/44** 保持原排名。",
        ("• **补充**：44 个视野中，有 **42 / 44** 个视野的两模型 HF15 同时提高（区别于 33/44 排名翻转）。", 13.5)], 13.8, spacing=1.1, space_after=2)
    footer(s, "BioTISR 外部微管 44 场（反复查看样本，事后探索性分析）；10,000 次未校正配对 bootstrap 区间；图含 Triad 中间条件，交互严格基于 Classic 与 HiFi 共享条件。", "12 / 17")

    # 13 Results III (2/2)
    s = new()
    header(s, "07 · RESULTS III · VISUAL EVIDENCE", "同一视野中，两种模型均改善，但领先者发生互换")
    pic(s, "p7", 0.45, 1.12, 8.15, 5.75)
    tb(s, 8.85, 1.15, 3.98, 0.4, ("BioTISR Microtubules · Cell 015 · Seed 42", 13.5, STEEL, True))
    tb(s, 8.85, 1.6, 3.98, 1.65, [
        "**Two-stage**：0.1049 → 0.2850",
        ("（!!ΔHF15 = +0.1801!!）", 15),
        "**Aniso**：0.1126 → 0.1755",
        ("（**ΔHF15 = +0.0629**）", 15)], 16, spacing=1.05, space_after=1, fill=PALE, bar=NAVY)
    tb(s, 8.85, 3.38, 3.98, 1.85, "切换至共享 HiFi 派生载频后，两种模型的 HF15 均提高；Two-stage 获得更大改善，领先者由 Aniso 转为 Two-stage（单视野 s42 DiD = −0.1172）。", 14.5, spacing=1.15)
    tb(s, 8.85, 5.15, 3.98, 1.75, ("选场说明：自 32/44 正转负视野中，按 3 种子平均 DiD 最接近子集中位数（−0.1054）选出 Cell 015（3 种子平均 DiD = −0.1085；44 场总体 DiD = −0.0790）。", 11.5, GREY), spacing=1.12)
    footer(s, "四个预测面板共享同一显示色阶，GT 参考图采用独立显示尺度，所有面板使用相同位置裁切。HF15 基于完整视野计算，局部放大图用于结构对照。", "13 / 17")

    # 14 Results IV
    s = new()
    header(s, "08 · RESULTS IV · TRAINING–INFERENCE INTERACTION", "共享推理载频由 Classic 切换至 Triad，经典训练的相对收益减少 0.2016 dB")
    pic(s, "s4", 0.5, 1.08, 6.5, 2.37)
    tb(s, 7.25, 1.08, 5.58, 2.45, [
        ("Classic-trained − Triad-trained（共享推理来源）：", 13, GREY),
        ("Classic **+0.3023 dB** ｜ Triad **+0.1007 dB**（CI 跨零）｜ HiFi **+0.3366 dB**", 14),
        ("I = ΔPSNR_Classic − ΔPSNR_Triad = !!+0.2016 dB!!，95% CI **[0.1067, 0.2991]**", 15),
        ("BioSR 34 场，**30 / 34** 场交互为正；**ER** 的交互点估计为负（−0.0266 dB），置信区间跨零。检验同一 Aniso 架构下**训练收益幅度**随推理来源的变化（非再次证明跨架构排名反转）。", 13)],
       14.5, spacing=1.1, space_after=3)
    pic(s, "f3cd", 0.85, 3.58, 11.2, 3.28)
    footer(s, "BioSR 34 场，3 配对种子，256 分块推理（共享 HiFi 派生载频下训练差为 +0.3366 dB）；与 Results III 数据和指标不同，效应量不可横向合并。", "14 / 17")

    # 15 Discussion I
    s = new()
    header(s, "09 · DISCUSSION I · CROSS-STRUCTURE BOUNDARY", "跨结构检验：微管与 CCPs 的平均排名反转，溶酶体保持原有平均排名")
    pic(s, "c47", 0.45, 1.15, 7.45, 5.7)
    table(s, 8.1, 1.2, 4.78, [
        ["BioTISR 生物结构", "平均排名变化（Classic → HiFi）", "逐视野翻转"],
        ["微管（44场）", "Aniso 领先 → Two-stage 领先", "33/44"],
        ["CCPs（12场）", "Aniso 领先 → Two-stage 领先", "10/12"],
        ["溶酶体（12场）", "两种条件下均为 Aniso 平均领先", "2/12"],
    ], [1.48, 2.22, 1.08], size=11.5, aligns="llr", row_h=0.62)
    tb(s, 8.1, 4.25, 4.78, 2.65, [
        "• 在所测试的不同生物结构数据上，载频来源效应表现出明显差异，**平均排名反转并未在所有结构中复现**。",
        "• **统计判读提醒**：**负交互本身不足以证明排名反转**，须结合各条件下的绝对值与差值符号共同判断；平均排名与逐视野翻转属于不同统计层级。"], 13.5, spacing=1.14)
    footer(s, "差值方向为 Aniso − Two-stage（三种子场内平均）；结构间还伴随频谱、信噪比、标记密度等差异，不作生物结构因果归因。", "15 / 17")

    # 16 Discussion II
    s = new()
    header(s, "09 · DISCUSSION II · INSTRUMENT & CONDITION DEPENDENCE", "异仪器 B-SIM 案例呈现不同响应，凸显评价条件依赖")
    pic(s, "f1cde", 0.55, 1.1, 12.2, 3.52)
    tb(s, 0.65, 4.72, 12.0, 2.2, [
        "1. **B-SIM 单 ROI 限制**：HeLa 线粒体数据（Saurabh et al.，4×2 次采集）来自**单一 ROI**，未复现微管上的同向反转；因结构、光学参数与参考同时变化，不提供独立视野级 CI，亦无法单独归因于仪器差异。",
        "2. **频带覆盖与代理参考边界**：图 (d) 中 HF15 的 **32.15%** 是标称 OTF 理论支撑内的**频带格点覆盖率（几何比例）**，**不能解释为真实信号能量或信息恢复比例**；同曝光 Wiener / FISTA 属于代理参考，非独立高分辨率真值。",
        "3. **限定为条件依赖**：真实数据缺少独立载频真值，高 HF15 不能证明载频更准确；模拟光栅判别与真实载频切换是**两项互补诊断**，当前数据不支持“调制响应越强必然对标定误差越敏感”的普遍关系。"], 13.5, spacing=1.12, space_after=3)
    footer(s, "基于真实数据缺少独立载频真值的事实，本工作将结论严谨限定为重建性能与比较结果对载频来源的条件依赖。", "16 / 17")

    # 17 Conclusion
    s = new()
    header(s, "10 · CONCLUSION", "学习型 SIM 的调制响应与模型比较稳定性需要分别检验", 26)
    finds = [
        [("发现一｜全图指标不足以判断调制利用", 13, NAVY, True),
         ("输入消融：Full9 与 DC3 平均 PSNR 仅差 0.020 dB；方向均值配平光栅判别：Full9 每轮 1–16/24，两种显式解调前端均为 24/24。", 12.5)],
        [("发现二｜共享载频仍可能改变模型排名", 13, NAVY, True),
         ("外部微管：共享 Classic → HiFi 后两模型平均 HF15 均提高，Aniso − Two 由 +0.03276 变为 −0.04620（DiD −0.07896），!!33/44 (75.0%)!! 视野排名反转。", 12.5)],
        [("发现三｜同架构训练收益依赖推理标定", 13, NAVY, True),
         ("固定 Aniso（BioSR 34 场）：经典训练相对 Triad 训练的收益在共享 Classic / Triad 推理下为 +0.3023 / +0.1007 dB，交互 !!+0.2016 dB!!。", 12.5)],
    ]
    for i, f in enumerate(finds):
        tb(s, 0.6 + i * 4.1, 1.18, 3.93, 2.45, f, 12.5, spacing=1.15, space_after=4, fill=PALE, bar=[NAVY, RED, STEEL][i])
    table(s, 0.6, 3.88, 12.13, [
        ["评价建议", "建议纳入学习型 SIM 常规评价的证据"],
        ["**受控调制检验**（回答问题 1）", "匹配无噪方向均值，改变调制所编码的目标结构，检验重建输出能否正确跟随。"],
        ["**共享载频检验**（回答问题 2）", "同时报告原生管线与多套共享载频条件下的模型差距，并明确训练和推理各自采用的载频来源。"],
    ], [3.3, 8.83], size=14, row_h=0.62)
    tb(s, 0.6, 5.95, 12.13, 0.85, ("两类检验相互独立、均值得开展；二者之间是否存在可定量预测的普遍联系仍需进一步研究。两组发现一的实验比较对象不同；HF15 为频带相关，不等同于光学分辨率。", 13, GREY), spacing=1.15)
    footer(s, "Thank You & Q&A ｜ 44 场微管分析为事后探索性分析，不说明 HiFi 更接近真实载频；建议面向评价与报告规范，不构成自动载频选择器的部署承诺。", "17 / 17")

    # 18 Backup A1
    s = new()
    header(s, "BACKUP A1 · Q&A", "辅助证据：极端低信噪比下抗噪 PSNR 收益与高频表现分离")
    tb(s, 0.8, 1.45, 11.73, 4.8, [
        "• **实验设定**：指定合成极低信噪比联合退化（45 光子），固定 min–max 与 Triad 载频。",
        "• **核心结果**：在 **16 个**指定合成极低信噪比视野中，去掉额外高频通道的多档 Wiener 方案相对重复 0.50 单档，全图 PSNR 提高 !!+0.984 dB!!（Bonferroni 校正 **98.33% CI [0.612, 1.320] dB**），HF15 提高 **+0.0598**，但更高频带 HF22 的平均变化为 **−0.0085**。",
        "• **结论**：全图抗噪收益与不同频带的结构恢复表现需要分别评价。"], 16.5, spacing=1.3, space_after=10)
    table(s, 0.8, 4.55, 7.0, [
        ["指标（多档 − 重复 0.50 单档，16 场）", "数值"],
        ["ΔPSNR", "+0.984 dB"],
        ["Bonferroni 98.33% CI", "[0.612, 1.320] dB"],
        ["ΔHF15（0.15–0.30 cyc/HR px）", "+0.0598"],
        ["ΔHF22（0.22–0.34 cyc/HR px）", "−0.0085"],
    ], [4.6, 2.4], size=13.5, aligns="lr", row_h=0.42)
    footer(s, "仅作辅助证据；HF22 负值为平均变化点估计，未作对应推断统计；合成退化结果不直接外推至真实弱光成像。", "Backup A1")

    # 19 Backup A2
    s = new()
    header(s, "BACKUP A2 · Q&A", "辅助证据：现有无参考投影选择规则尚未超过固定策略基准")
    table(s, 0.8, 1.35, 11.73, [
        ["方法（外部微管 44 场 HF15）", "当前投影选择规则", "事后最佳固定来源 HiFi"],
        ["Two-stage", "0.17531", "**0.23635**"],
        ["Aniso", "0.17075", "**0.19015**"],
    ], [4.5, 3.6, 3.6], size=15, aligns="lrr", row_h=0.58)
    tb(s, 0.8, 3.35, 11.73, 3.55, [
        "• **预设无参考规则**：基于 AC 与高通 DC 的 Hann 频谱在有符号 k 处的归一化投影强度，逐场在 Classic / Triad / HiFi 中自动择一供各模型共用。",
        "• **实际选择分布**：当前投影评分规则在全部 44 个微管视野中均选择 Triad（!!Triad 44/44!!，Classic 0/44，HiFi 0/44），因此实际表现与固定使用 Triad 完全一致。",
        "• **结论**：该规则在本批数据中未产生逐视野的来源差异，也未超过固定 HiFi 基准。其他自适应选择策略的潜力仍需独立验证。",
        "• **概念区分**：HiFi 为事后最佳固定来源，仅作固定策略比较基准，不代表逐视野自适应选择的理论性能上限，也不是载频真值。"], 15, spacing=1.16, space_after=5)
    footer(s, "现阶段更适合将多来源共享载频作为敏感性报告协议，逐视野自适应选择仍有待独立验证。", "Backup A2")

    for i, sl in enumerate(S, 1):
        sl.notes_slide.notes_text_frame.text = notes[i]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"[build] saved {OUT.relative_to(PROJECT_ROOT)} ({len(S)} slides)")


# ---------------------------------------------------------------- verify
EXPECT = {2: ["s1"], 3: ["p1"], 4: ["p2", "s2"], 8: ["p3", "s3"], 9: ["p4"], 10: ["p5"], 11: ["p6"],
          12: ["f1ab"], 13: ["p7"], 14: ["s4", "f3cd"], 15: ["c47"], 16: ["f1cde"]}
KEY_FACTS = {11: ["0.19015 → ", "0.12013", "0.19014", "共享同一显示色阶", "GT 参考图采用独立显示尺度", "完整视野"],
             12: ["33 / 44（75.0%）", "32 / 44", "1 / 44", "11/44", "42 / 44", "−0.07896", "[−0.09836, −0.05975]"],
             13: ["0.1049 → 0.2850", "+0.1801", "0.1126 → 0.1755", "+0.0629", "−0.1172", "−0.1085", "−0.0790",
                  "GT 参考图采用独立显示尺度"],
             14: ["+0.3023 dB", "+0.1007 dB", "+0.2016 dB", "[0.1067, 0.2991]", "30 / 34", "ER"],
             16: ["32.15%", "单一 ROI"], 18: ["+0.984 dB", "[0.612, 1.320]", "+0.0598", "−0.0085", "16 个"],
             19: ["0.17531", "0.23635", "0.17075", "0.19015", "Triad 44/44", "Classic 0/44", "HiFi 0/44"],
             4: ["ΔPSNR = +0.020 dB"],
             2: ["当双方共享相同载频时", "平均高频相关均提高"],
             7: ["显式解调前", "原始曝光进行强度校正"],
             15: ["33/44", "10/12", "2/12", "平均排名反转并未在所有结构中复现", "负交互本身不足以证明排名反转"],
             17: ["0.020 dB", "1–16/24", "24/24", "+0.03276", "−0.04620", "33/44", "+0.3023", "+0.1007", "+0.2016",
                  "受控调制检验", "共享载频检验"]}
FORBIDDEN = {1: ["[姓名]", "汇报人"], 7: ["网络内部"], 15: ["未反转", "均保持领先"], 14: ["负向例外", "随推理载频降低"]}
NOTE_FACTS = {12: ["42", "33/44", "32/44"], 15: ["10 个发生翻转", "2 个视野"], 18: ["HF22", "16 个视野"],
              19: ["全部选择了 Triad"], 7: ["没有可学习参数"], 14: ["+0.3366", "置信区间跨零"]}


def verify():
    import hashlib
    errs = []
    prs = Presentation(OUT)
    slides = list(prs.slides)
    if len(slides) != 19:
        errs.append(f"slide count {len(slides)} != 19")
    ref = {}
    for k in IMAGES:
        buf, size = img_bytes(k)
        ref[k] = (hashlib.sha256(buf.getvalue()).hexdigest(), size)
    bad_pat = re.compile(r"(\$|\\[a-zA-Z]|\*\*|!!|<br|</?[a-z]+>|`|#{1,3} |\^\{|_\{)")
    for i, sl in enumerate(slides, 1):
        texts, pics = [], {}
        for sh in sl.shapes:
            if sh.shape_type == 13:
                pics[sh.name.replace("FIG_", "")] = sh
            if sh.has_text_frame:
                texts.append(sh.text_frame.text)
            if sh.has_table:
                texts += [c.text for r in sh.table.rows for c in r.cells]
        alltxt = "\n".join(texts)
        page = f"{i} / 17" if i <= 17 else ("Backup A1" if i == 18 else "Backup A2")
        if page not in alltxt:
            errs.append(f"slide {i}: page label '{page}' missing")
        if bad_pat.search(alltxt):
            errs.append(f"slide {i}: raw markup leak: {bad_pat.search(alltxt).group(0)!r}")
        if re.search(r"(?<![\w\-])-\d", alltxt):
            errs.append(f"slide {i}: ASCII hyphen used as minus")
        for f in KEY_FACTS.get(i, []):
            if f not in alltxt:
                errs.append(f"slide {i}: key fact missing '{f}'")
        for f in FORBIDDEN.get(i, []):
            if f in alltxt:
                errs.append(f"slide {i}: forbidden phrase '{f}'")
        ntxt = sl.notes_slide.notes_text_frame.text
        for f in NOTE_FACTS.get(i, []):
            if f not in ntxt:
                errs.append(f"slide {i}: notes missing '{f}'")
        exp = EXPECT.get(i, [])
        if sorted(pics) != sorted(exp):
            errs.append(f"slide {i}: pictures {sorted(pics)} != {sorted(exp)}")
        for k, sh in pics.items():
            digest, (pw, ph) = ref[k]
            if hashlib.sha256(sh.image.blob).hexdigest() != digest:
                errs.append(f"slide {i}: {k} bytes differ from source/crop")
            if sh.image.size != (pw, ph):
                errs.append(f"slide {i}: {k} pixel size {sh.image.size} != {(pw, ph)}")
            dev = abs((sh.width / sh.height) / (pw / ph) - 1)
            if dev > 0.005:
                errs.append(f"slide {i}: {k} aspect distorted ({dev:.4f})")
            if sh.left < 0 or sh.top < 0 or sh.left + sh.width > prs.slide_width or sh.top + sh.height > prs.slide_height:
                errs.append(f"slide {i}: {k} out of canvas")
        n = sl.notes_slide.notes_text_frame.text.strip() if sl.has_notes_slide else ""
        if len(n) < 80:
            errs.append(f"slide {i}: notes empty/short")
        if re.search(r"(布局|TODO|待办|占位|\bpt\b|`|\*\*|x = )", n):
            errs.append(f"slide {i}: notes contain layout/placeholder text")
    expected_crops = {"f1ab": (2926, 830), "f1cde": (2926, 845), "f3cd": (2782, 815)}
    for k, sz in expected_crops.items():
        if ref[k][1] != sz:
            errs.append(f"crop {k} size {ref[k][1]} != {sz}")
    print(f"[verify] slides={len(slides)}  embedded figures checked={sum(len(v) for v in EXPECT.values())}")
    if errs:
        print("[verify] FAIL"); [print("  -", e) for e in errs]
        return 1
    print("[verify] PASS: 19 slides, 15 picture placements (11 new + 3 reused sources incl. exact crops), notes, labels, facts, no markup leaks")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    if not a.verify_only:
        build()
    sys.exit(verify())
