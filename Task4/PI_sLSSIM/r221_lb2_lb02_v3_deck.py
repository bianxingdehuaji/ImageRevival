"""R221 Look Back Phase II - LB-02 Formal Presentation v3 Revision Builder.

Master template: report/2026-12-28_SIM_presentation_final_v2.pptx (read-only, untouched).
Output: report/2026-12-28_SIM_presentation_final_v3.pptx (+ PDF if PowerPoint COM / soffice available).
Records slide-by-slide diff in output/Task4/PI_sLSSIM/archive_records/r221_look_back_II/v1/lb02_v3_diff.json.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from pptx import Presentation

ROOT = Path(__file__).resolve().parents[2]
ARC = ROOT / "output" / "Task4" / "PI_sLSSIM" / "archive_records"
OUT = ARC / "r221_look_back_II" / "v1"
V2_PPTX = ROOT / "report" / "2026-12-28_SIM_presentation_final_v2.pptx"
V3_PPTX = ROOT / "report" / "2026-12-28_SIM_presentation_final_v3.pptx"
V3_PDF = ROOT / "report" / "2026-12-28_SIM_presentation_final_v3.pdf"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def replace_in_slide(slide: Any, replacements: list[tuple[str, str]]) -> list[dict[str, str]]:
    changes = []
    # Body shapes & tables
    for shape in slide.shapes:
        if shape.has_text_frame:
            for p in shape.text_frame.paragraphs:
                full = p.text
                new = full
                for old, rep in replacements:
                    if old in new:
                        new = new.replace(old, rep)
                if new != full:
                    # Preserve first run formatting
                    if p.runs:
                        p.runs[0].text = new
                        for r in p.runs[1:]:
                            r.text = ""
                    else:
                        p.text = new
                    changes.append({"loc": "body", "old": full, "new": new})
        if shape.has_table:
            for row in shape.table.rows:
                for cell in row.cells:
                    for p in cell.text_frame.paragraphs:
                        full = p.text
                        new = full
                        for old, rep in replacements:
                            if old in new:
                                new = new.replace(old, rep)
                        if new != full:
                            if p.runs:
                                p.runs[0].text = new
                                for r in p.runs[1:]:
                                    r.text = ""
                            else:
                                p.text = new
                            changes.append({"loc": "table", "old": full, "new": new})
    # Notes
    if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
        ntf = slide.notes_slide.notes_text_frame
        for p in ntf.paragraphs:
            full = p.text
            new = full
            for old, rep in replacements:
                if old in new:
                    new = new.replace(old, rep)
            if new != full:
                if p.runs:
                    p.runs[0].text = new
                    for r in p.runs[1:]:
                        r.text = ""
                else:
                    p.text = new
                changes.append({"loc": "notes", "old": full, "new": new})
    return changes


def append_note(slide: Any, suffix: str) -> None:
    if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
        ntf = slide.notes_slide.notes_text_frame
        if suffix not in ntf.text:
            p = ntf.add_paragraph()
            p.text = suffix


def try_export_pdf(pptx_path: Path, pdf_path: Path) -> dict[str, Any]:
    # Try LibreOffice first
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        try:
            subprocess.run(
                [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(pdf_path.parent), str(pptx_path)],
                check=True, capture_output=True, text=True, timeout=120,
            )
            if pdf_path.exists():
                return {"exported": True, "method": "libreoffice", "sha256": sha256_file(pdf_path)}
        except Exception as e:
            return {"exported": False, "method": "libreoffice_failed", "error": str(e)}
    # Try PowerPoint COM on Windows
    try:
        import win32com.client  # type: ignore
        ppt = win32com.client.Dispatch("PowerPoint.Application")
        pres = ppt.Presentations.Open(str(pptx_path.resolve()), WithWindow=False)
        pres.SaveAs(str(pdf_path.resolve()), 32)  # 32 = ppSaveAsPDF
        pres.Close()
        ppt.Quit()
        if pdf_path.exists():
            return {"exported": True, "method": "powerpoint_com", "sha256": sha256_file(pdf_path)}
    except Exception as e:
        return {"exported": False, "method": "unavailable_marked_unverified", "error": str(e)}
    return {"exported": False, "method": "unavailable_marked_unverified"}


def main() -> None:
    assert V2_PPTX.exists(), f"Missing master template: {V2_PPTX}"
    v2_sha = sha256_file(V2_PPTX)
    prs = Presentation(str(V2_PPTX))
    assert len(prs.slides) == 19, f"Expected 19 slides, got {len(prs.slides)}"

    slide_edits: dict[int, list[tuple[str, str]]] = {
        4: [
            ("严格划分训练与验证：", "当前磁盘训练与验证无同图（历史逐批日志不全）："),
        ],
        7: [
            ("直接输入完整 9 帧曝光的端到端 RCAN（无显式载频估计）",
             "输入完整 9 帧曝光与 PSF 辅助通道的端到端 RCAN（无显式载频估计）"),
            ("项目采用的经典载频估计流程",
             "项目采用的经典载频估计流程（限于 BioSR 先验中心 ±4 bin 框内搜索）"),
        ],
        8: [
            ("0.0102", "最大 0.0102（均值 0.00321）"),
        ],
        9: [
            ("Margin：衡量正确配对相对交叉错配的归一化误差优势。",
             "Margin：先向两目标中点做 ROI 仿射拟合，再衡量正确配对相对交叉错配的归一化误差优势（依赖参考，非无参考判别）。"),
        ],
        12: [
            ("33/44 视野排名反转", "33/44 视野排名反转（32 正转负、1 负转正）"),
        ],
        13: [
            ("切换至共享 HiFi 派生载频后",
             "按 32 个正转负场中位附近选例（Cell 008 近乎等距，仅示 s42）：切换至共享 HiFi 派生载频后"),
        ],
        17: [
            ("学习型 SIM 的调制响应与模型比较稳定性需要分别检验",
             "学习型 SIM 的调制响应与模型比较稳定性回答不同问题，须分别检验"),
        ],
        18: [
            ("HF15 +0.0598", "SSIM +0.0598（原表误标为 HF15；Phase II 同退化重放新增 HF15 +0.0108）"),
            ("+0.0598（HF15）", "+0.0598（SSIM，98.33% CI [0.0184, 0.1040]）"),
            ("HF15：+0.0598", "SSIM：+0.0598（98.33% CI [0.0184, 0.1040]）；重放新增 HF15：+0.0108（95% CI [0.0065, 0.0150]）"),
            ("仅作辅助证据；HF22 负值为平均变化点估计，未作对应推断统计；合成退化结果不直接外推至真实弱光成像。",
             "仅作辅助证据；原 C39 含 PSNR/SSIM/HF22 三项 98.33% Bonferroni 区间（ΔSSIM +0.0598、ΔHF22 −0.0085 [−0.0139, −0.0033]），原表 HF15 +0.0598 属列名错置已撤回；Phase II 同输入冻结重放新增 ΔHF15 +0.0108 [0.0065, 0.0150]（95% 描述区间）。"),
        ],
    }

    diff_log = {}
    for s_idx, reps in slide_edits.items():
        slide = prs.slides[s_idx - 1]
        changes = replace_in_slide(slide, reps)
        diff_log[f"slide_{s_idx}"] = changes

    # Append explicit speaker notes on key boundary slides (12, 18)
    append_note(
        prs.slides[11],
        "[v3 勘误同步] 外部微管 132/132 条 HiFi 波矢落于 Classic ±4 bin 先验框外（41/132 触边），内部 BioSR MT 仅 3/24 框外；无独立物理标定时仅称估计器/先验分歧，不归因为真实仪器标定误差。",
    )
    append_note(
        prs.slides[17],
        "[v3 勘误同步] 已撤回原 v2 第 18 页将 ΔSSIM +0.0598 误标为 HF15 的表述。Phase II LB-04 在原 snr_very_low 16 场完成 96 模型场次冻结重放（0 报警），确证 ΔPSNR +0.9838 dB、ΔSSIM +0.0598、ΔHF22 -0.0085（98.33% Bonferroni 区间），并补充同输入重放指标 ΔHF15 +0.0108（95% CI [0.0065, 0.0150]）。",
    )

    prs.save(str(V3_PPTX))
    v3_sha = sha256_file(V3_PPTX)
    pdf_info = try_export_pdf(V3_PPTX, V3_PDF)

    report = {
        "task": "LB-02",
        "status": "已核验" if pdf_info.get("exported") else "限定保留",
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "v2_pptx_sha256": v2_sha,
        "v3_pptx_path": str(V3_PPTX.relative_to(ROOT)),
        "v3_pptx_sha256": v3_sha,
        "n_slides": len(prs.slides),
        "pdf_export": pdf_info,
        "slide_diffs": diff_log,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lb02_v3_diff.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "task": "LB-02",
        "status": report["status"],
        "v3_pptx_sha256": v3_sha,
        "pdf_export": pdf_info,
        "n_slides_edited": sum(1 for v in diff_log.values() if v),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
