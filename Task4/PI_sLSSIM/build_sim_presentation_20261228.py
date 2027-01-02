"""Build the final editable SIM presentation PPTX (17 main + 2 backup slides).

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
OUT = PROJECT_ROOT / "report" / "2026-12-28_SIM_presentation_final.pptx"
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
    return notes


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
    tb(s, 1.05, 5.45, 11.4, 0.45, ("汇报人：[姓名]  ｜  深圳大学（SZU）  ｜  2026-12-28", 14, GREY))
    footer(s, "", "1 / 17")

    # 02 Research question
    s = new()
    header(s, "01 · RESEARCH QUESTION", "同一批原始曝光，为什么更换共享照明载频就改变了模型排名？")
    pic(s, "s1", 1.15, 1.1, 11.0, 4.0)
    tb(s, 0.65, 5.22, 5.8, 1.7, [
        "• 同一批真实微管 9 帧曝光、两组**权重冻结**的已训练模型、同一评价参考；",
        "• 仅更换双方**共享的照明载频来源** → 两模型高频相关**同时提高**，原先落后的模型却**反超**。"], 15.5)
    tb(s, 6.85, 5.22, 5.9, 1.7, [
        "• **问题 1（调制响应）**：模型输出能否真正跟随条纹照明编码的调制变化？",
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
        "• **EqFullStem**：在 FullStem 基础上加入**照明方向强度均衡**（降低方向间亮度差异对重建的影响）",
        "• **Two-stage**：经典显式解调重建 + RCAN 后处理的两阶段管线",
        "• **Aniso**：基于方向差分与显式解调前端的学习型重建模型"], 14.5, spacing=1.15)
    tb(s, 7.05, 1.15, 5.73, 4.5, [
        ("三类照明载频来源", 15.5, NAVY, True),
        "• **Classic**：项目采用的经典载频估计流程",
        "• **Triad**：带共享半径约束的三方向盲载频估计——限定搜索范围、三方向粗搜索后，由最强方向估计**共享载频半径**辅助弱方向搜索与细化（非完全无先验）",
        "• **HiFi**：经过方向符号消歧的 **HiFi-SIM 派生载频估计**（仅提取共享载频向量，不等同于完整 HiFi-SIM 重建算法）"], 14.5, spacing=1.15)
    tb(s, 0.55, 5.78, 12.23, 0.95, "**关键区分**：模拟实验的**“方向均值配平”**在样品构造阶段匹配两目标无噪方向均值；EqFullStem 的**“方向强度均衡”**在网络内部均衡三方向特征强度。",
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
    header(s, "07 · RESULTS III · MAIN RESULT", "共享载频由 Classic 换为 HiFi：两模型同时改善，33/44 视野排名反转")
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
        "• **逐视野排名翻转**：总计 !!33 / 44（75.0%）!! 发生反转——其中 **32 / 44（72.7%）** 由 Aniso 领先转为 Two-stage 领先，**1 / 44** 呈相反变化，**11 / 44** 保持原排名。"], 14.5, spacing=1.15, space_after=3)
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
    header(s, "08 · RESULTS IV · TRAINING–INFERENCE INTERACTION", "固定 Aniso 架构，经典相对盲搜训练收益随推理载频降低 0.2016 dB")
    pic(s, "s4", 0.5, 1.08, 6.5, 2.37)
    tb(s, 7.25, 1.08, 5.58, 2.45, [
        ("Shared Classic：**+0.3023 dB**", 14),
        ("Shared Triad：**+0.1007 dB**（95% CI 跨零）", 14),
        ("I = ΔPSNR_Classic − ΔPSNR_Triad = !!+0.2016 dB!!，95% CI **[0.1067, 0.2991]**", 15),
        ("BioSR 4 结构共 34 场，**30 / 34** 场交互为正，**ER（10 场）**为负向例外（−0.0266 dB）；检验同一 Aniso 架构下**训练收益幅度**的条件依赖（非再次证明跨架构排名反转）。", 13)],
       14.5, spacing=1.1, space_after=3)
    pic(s, "f3cd", 0.85, 3.58, 11.2, 3.28)
    footer(s, "BioSR 34 场，3 配对种子，256 分块推理（共享 HiFi 派生载频下训练差为 +0.3366 dB）；与 Results III 数据和指标不同，效应量不可横向合并。", "14 / 17")

    # 15 Discussion I
    s = new()
    header(s, "09 · DISCUSSION I · CROSS-STRUCTURE BOUNDARY", "跨生物结构对照：微管与 CCPs 发生同向反转，溶酶体未反转")
    pic(s, "c47", 0.45, 1.15, 7.45, 5.7)
    table(s, 8.15, 1.2, 4.68, [
        ["BioTISR 生物结构", "Classic → HiFi 后 Aniso 相对 Two-stage"],
        ["微管（44 场）", "由领先转为落后（33/44 翻转：32 正转负，1 负转正）"],
        ["CCPs（12 场）", "同样由领先转为落后"],
        ["溶酶体（12 场）", "两个条件下**均保持领先**（未反转）"],
    ], [1.45, 3.23], size=12.5, row_h=0.62)
    tb(s, 8.15, 4.25, 4.68, 2.65, [
        "• **结构依赖性**：载频来源效应随生物结构特征变化，并非在所有结构上都会触发排名反转。",
        "• **统计判读提醒**：左图展示模型间交互效应，**负交互本身不足以证明排名反转**，须结合各条件下的绝对值与符号共同判断。"], 14.5, spacing=1.15)
    footer(s, "不宣称特定样本上的排名反转具有跨所有生物结构的普适性。", "15 / 17")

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
    header(s, "10 · CONCLUSION", "用受控调制检验信息利用，用共享载频检验比较稳定性", 26)
    table(s, 0.6, 1.25, 12.13, [
        ["希望回答的科学问题", "建议纳入学习型 SIM 常规评价的证据"],
        ["**问题 1**：模型能否利用条纹调制携带的结构信息？",
         "**受控调制检验**：在模拟目标对上匹配无噪方向均值，改变调制所编码的目标方向，检验输出能否正确跟随。"],
        ["**问题 2**：一种方法的领先优势在什么条件下成立？",
         "**共享载频检验**：同时报告各自原生管线与共享多套合理载频来源下的模型差距，明确说明训练与推理各自的载频来源。"],
    ], [4.3, 7.83], size=15, row_h=0.9)
    tb(s, 0.6, 4.3, 12.13, 2.4, [
        "• **回扣开场**：同一批微管曝光、同组冻结权重，更换共享载频后两模型同时改善，44 场中 !!33 场（75.0%）!! 发生排名反转（32 场 Aniso → Two-stage，1 场反向）。",
        "• **两个常规检验问题**：1）改变调制所编码的目标，重建能否正确跟随？ 2）更换解调所用的共享载频，原来的比较结论是否依然成立？"],
       16, spacing=1.22, anchor=MSO_ANCHOR.MIDDLE, fill=PALE, bar=NAVY)
    footer(s, "Thank You & Q&A ｜ 两条建议面向评价与报告规范，不构成自动最优载频选择器的部署承诺。", "17 / 17")

    # 18 Backup A1
    s = new()
    header(s, "BACKUP A1 · Q&A", "辅助证据：极端低信噪比下抗噪 PSNR 收益与高频表现分离")
    tb(s, 0.8, 1.45, 11.73, 4.8, [
        "• **实验设定**：指定合成极低信噪比联合退化（45 光子），固定 min–max 与 Triad 载频。",
        "• **核心结果**：去掉额外高频通道的多档 Wiener 方案相对重复 0.50 单档，全图 PSNR 提高 !!+0.984 dB!!（Bonferroni 校正 **98.33% CI [0.612, 1.320]**），但高频相关未稳定同步提高。",
        "• **启示**：抗噪带来的全图 PSNR 提升与高频结构恢复需要分开测量。"], 16.5, spacing=1.3, space_after=10)
    footer(s, "仅作辅助证据，不另起研究主线；统计区间采用 Bonferroni 校正 98.33% CI。", "Backup A1")

    # 19 Backup A2
    s = new()
    header(s, "BACKUP A2 · Q&A", "辅助证据：现有无参考投影选择规则尚未超过固定策略基准")
    table(s, 0.8, 1.35, 11.73, [
        ["方法（外部微管 44 场 HF15）", "当前投影选择规则", "事后最佳固定来源 HiFi"],
        ["Two-stage", "0.17531", "**0.23635**"],
        ["Aniso", "0.17075", "**0.19015**"],
    ], [4.5, 3.6, 3.6], size=15, aligns="lrr", row_h=0.58)
    tb(s, 0.8, 3.5, 11.73, 3.3, [
        "• **预设无参考规则**：基于 AC 与高通 DC 的 Hann 频谱在有符号 k 处的归一化投影强度，逐场在 Classic / Triad / HiFi 中自动择一供各模型共用。",
        "• **固定策略比较基准**：HiFi 是当前测试集中事后表现最好的固定来源。现有投影选择规则尚未超过这一固定策略基准，逐视野自适应选择的潜力仍需独立验证。",
        "• **概念区分**：本实验仅比较“最佳固定来源”与“逐视野自适应选择”，并未构建依赖参考答案的理论 Oracle；最佳固定来源不代表逐视野自适应选择的理论性能上限。"], 15.5, spacing=1.2, space_after=6)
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
             12: ["33 / 44（75.0%）", "32 / 44", "1 / 44", "11 / 44", "−0.07896", "[−0.09836, −0.05975]"],
             13: ["0.1049 → 0.2850", "+0.1801", "0.1126 → 0.1755", "+0.0629", "−0.1172", "−0.1085", "−0.0790",
                  "GT 参考图采用独立显示尺度"],
             14: ["+0.3023 dB", "+0.1007 dB", "+0.2016 dB", "[0.1067, 0.2991]", "30 / 34", "ER"],
             16: ["32.15%", "单一 ROI"], 18: ["+0.984 dB", "[0.612, 1.320]"],
             19: ["0.17531", "0.23635", "0.17075", "0.19015", "固定策略基准"], 4: ["ΔPSNR = +0.020 dB"]}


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
