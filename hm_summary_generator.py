"""
Hiring Manager Summary Report Generator
========================================

Generates a professional Word (.docx) summary for the Hiring Manager
after a candidate analysis run.  Uses python-docx (already in
requirements.txt) — no Node.js, no npm, no external scripts required.

Root-cause of the original error
----------------------------------
The previous implementation wrote a temporary JavaScript file to
AppData\\Local\\Temp and executed it with Node.js, which required the
`docx` npm package to be installed globally.  Because that npm package
was never installed the script crashed with:

    Error: Cannot find module 'docx'

This module replaces that entire approach with python-docx, which is a
pure-Python library already listed as a dependency.

Usage (standalone)
------------------
    from hm_summary_generator import generate_hm_summary_docx
    docx_bytes = generate_hm_summary_docx(report, candidate_name, priority_skills)

Usage (Streamlit download button)
-----------------------------------
    docx_bytes = generate_hm_summary_docx(report, candidate_name, priority_skills)
    st.download_button("📄 Download HM Summary", data=docx_bytes,
                       file_name=f"HM_Summary_{candidate_name}.docx",
                       mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
"""

from __future__ import annotations

import io
from datetime import datetime
from typing import List, Optional

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Pt, RGBColor, Inches, Cm
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL

# ── Colour palette ──────────────────────────────────────────────────────────
BLUE_DARK  = RGBColor(0x1F, 0x49, 0x7D)   # TEKsystems navy
BLUE_MID   = RGBColor(0x2E, 0x75, 0xB6)   # section headers
BLUE_LIGHT = RGBColor(0xD5, 0xE8, 0xF0)   # table header fill (hex string below)
GREEN      = RGBColor(0x37, 0x86, 0x44)
AMBER      = RGBColor(0xBF, 0x83, 0x00)
RED        = RGBColor(0xC0, 0x00, 0x00)
GREY_TEXT  = RGBColor(0x40, 0x40, 0x40)

# ── Hex fill strings for table shading (no leading #) ───────────────────────
FILL_HEADER = "2E75B6"   # blue header row
FILL_PRIO   = "EBF3FB"   # light blue — priority skill rows
FILL_WHITE  = "FFFFFF"


# ────────────────────────────────────────────────────────────────────────────
# Low-level XML helpers
# ────────────────────────────────────────────────────────────────────────────

def _set_cell_shading(cell, fill_hex: str) -> None:
    """Set background colour of a table cell."""
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def _set_cell_borders(cell, color_hex: str = "CCCCCC") -> None:
    """Add thin borders to all four sides of a cell."""
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for side in ("top", "left", "bottom", "right"):
        border = OxmlElement(f"w:{side}")
        border.set(qn("w:val"), "single")
        border.set(qn("w:sz"), "4")
        border.set(qn("w:space"), "0")
        border.set(qn("w:color"), color_hex)
        tcBorders.append(border)
    tcPr.append(tcBorders)


def _add_run(para, text: str, bold=False, italic=False,
             color: Optional[RGBColor] = None, size_pt: int = 11) -> None:
    run = para.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size_pt)
    if color:
        run.font.color.rgb = color


def _para_spacing(para, before_pt: int = 0, after_pt: int = 6) -> None:
    pPr = para._p.get_or_add_pPr()
    spacing = OxmlElement("w:spacing")
    spacing.set(qn("w:before"), str(before_pt * 20))
    spacing.set(qn("w:after"),  str(after_pt  * 20))
    pPr.append(spacing)


# ────────────────────────────────────────────────────────────────────────────
# Section builder helpers
# ────────────────────────────────────────────────────────────────────────────

def _section_heading(doc: Document, title: str) -> None:
    """Styled blue section heading with a bottom rule."""
    h = doc.add_paragraph()
    _para_spacing(h, before_pt=14, after_pt=4)
    run = h.add_run(title.upper())
    run.bold = True
    run.font.size = Pt(11)
    run.font.color.rgb = BLUE_MID
    run.font.name = "Arial"
    # bottom border (acts as a rule under the heading)
    pPr = h._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bot = OxmlElement("w:bottom")
    bot.set(qn("w:val"), "single")
    bot.set(qn("w:sz"), "6")
    bot.set(qn("w:space"), "1")
    bot.set(qn("w:color"), "2E75B6")
    pBdr.append(bot)
    pPr.append(pBdr)


def _bullet(doc: Document, text: str, color: Optional[RGBColor] = None) -> None:
    p = doc.add_paragraph(style="List Bullet")
    _para_spacing(p, before_pt=0, after_pt=2)
    _add_run(p, text, color=color or GREY_TEXT)


def _score_badge(score: float) -> tuple[str, RGBColor]:
    """Return (label, colour) for a fit score."""
    if score >= 0.85:
        return "STRONG MATCH", GREEN
    if score >= 0.70:
        return "GOOD MATCH", RGBColor(0x00, 0x70, 0xC0)
    if score >= 0.60:
        return "MODERATE MATCH", AMBER
    return "WEAK MATCH", RED


def _decision_text(score: float, missing_priority: int) -> str:
    if score >= 0.85 and missing_priority == 0:
        return "Fast-track to technical interview. Strong hands-on evidence across all priority skills."
    if score >= 0.70:
        if missing_priority:
            return (f"Recommend phone screen. Candidate covers most requirements but is missing "
                    f"{missing_priority} priority skill(s) — verify depth in call.")
        return "Recommend phone screen, then technical interview."
    if score >= 0.60:
        return ("Moderate match. Consider a take-home technical assessment or Skills Gap Analysis "
                "before committing to interview time.")
    return "Below hiring threshold. Continue candidate search unless market is extremely constrained."


# ────────────────────────────────────────────────────────────────────────────
# Skill table builder
# ────────────────────────────────────────────────────────────────────────────

_DEPTH_STARS = {
    "EXPERT":        "⭐⭐⭐ Expert",
    "PROFICIENT":    "⭐⭐ Proficient",
    "COMPETENT":     "⭐ Competent",
    "BASIC":         "◐ Basic",
    "MENTIONED_ONLY":"○ Mentioned Only",
    "NOT_FOUND":     "— Not Found",
}


def _skill_table(doc: Document, skills, priority_set: set) -> None:
    """Build the validated-skills evidence table."""
    # Column widths in inches (total ≈ 6.5" body width)
    col_widths = [1.5, 0.85, 1.2, 1.1, 0.95, 0.9]
    headers    = ["Skill", "Score", "Experience", "Context", "Metrics", "Priority"]

    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.style = "Table Grid"

    # Set column widths
    for i, w in enumerate(col_widths):
        for cell in table.columns[i].cells:
            cell.width = Inches(w)

    # Header row
    hdr_row = table.rows[0]
    for i, (cell, hdr) in enumerate(zip(hdr_row.cells, headers)):
        _set_cell_shading(cell, FILL_HEADER)
        _set_cell_borders(cell, "2E75B6")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(hdr)
        run.bold = True
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        run.font.name = "Arial"

    # Data rows
    for skill in skills:
        is_prio = skill.skill_name.lower() in priority_set
        row = table.add_row()
        fill = FILL_PRIO if is_prio else FILL_WHITE

        score = getattr(skill, "hands_on_score", skill.relevance_score)
        depth = getattr(skill, "experience_depth", None)
        depth_label = _DEPTH_STARS.get(depth.value if depth else "", "—")

        has_metrics = False
        context_type = "—"
        if hasattr(skill, "enhanced_evidence") and skill.enhanced_evidence:
            ev = skill.enhanced_evidence[0]
            has_metrics = getattr(ev, "has_metrics", False)
            ctx = getattr(ev, "context_type", None)
            if ctx:
                context_type = ctx.value.replace("_", " ").title()

        values = [
            skill.skill_name,
            f"{score:.0%}",
            depth_label,
            context_type,
            "✅ Yes" if has_metrics else "❌ No",
            "🎯 Yes" if is_prio else "No",
        ]
        alignments = [
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ]

        for cell, val, align in zip(row.cells, values, alignments):
            _set_cell_shading(cell, fill)
            _set_cell_borders(cell)
            p = cell.paragraphs[0]
            p.alignment = align
            run = p.add_run(val)
            run.font.size = Pt(9)
            run.font.name = "Arial"
            if val == skill.skill_name:
                run.bold = is_prio


# ────────────────────────────────────────────────────────────────────────────
# Main public function
# ────────────────────────────────────────────────────────────────────────────

def generate_hm_summary_docx(
    report,
    candidate_name: str = "Candidate",
    priority_skills: Optional[List[str]] = None,
    role_title: str = "",
    recruiter_name: str = "",
) -> bytes:
    """
    Build a Hiring Manager summary Word document from a SkillMatchingReport.

    Parameters
    ----------
    report            : SkillMatchingReport returned by EnhancedSemanticSkillMatcher
    candidate_name    : Full name for the report header
    priority_skills   : List of must-have skill names (strings)
    role_title        : Optional job title for the report header
    recruiter_name    : Optional recruiter name shown in footer

    Returns
    -------
    bytes — raw .docx binary ready for st.download_button or file.write()
    """
    priority_skills = priority_skills or []
    priority_set = {s.lower().strip() for s in priority_skills}

    doc = Document()

    # ── Page margins (1" all round, US Letter) ──────────────────────────────
    for section in doc.sections:
        section.page_width   = Inches(8.5)
        section.page_height  = Inches(11)
        section.left_margin  = Inches(1)
        section.right_margin = Inches(1)
        section.top_margin   = Inches(1)
        section.bottom_margin= Inches(1)

    # ── Default style ────────────────────────────────────────────────────────
    style = doc.styles["Normal"]
    style.font.name = "Arial"
    style.font.size = Pt(11)

    # ════════════════════════════════════════════════════════════════════════
    # HEADER BLOCK
    # ════════════════════════════════════════════════════════════════════════
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _para_spacing(title_p, before_pt=0, after_pt=2)
    tr = title_p.add_run("HIRING MANAGER — CANDIDATE SUMMARY")
    tr.bold = True
    tr.font.size = Pt(16)
    tr.font.color.rgb = BLUE_DARK
    tr.font.name = "Arial"

    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _para_spacing(sub_p, before_pt=0, after_pt=0)
    sr = sub_p.add_run(
        f"{candidate_name}"
        + (f"  ·  {role_title}" if role_title else "")
        + f"  ·  {datetime.now().strftime('%B %d, %Y')}"
    )
    sr.font.size = Pt(11)
    sr.font.color.rgb = GREY_TEXT
    sr.italic = True

    doc.add_paragraph()  # spacer

    # ════════════════════════════════════════════════════════════════════════
    # DECISION SUMMARY BOX  (2-column table)
    # ════════════════════════════════════════════════════════════════════════
    fit_score = report.overall_relevance_score
    label, label_color = _score_badge(fit_score)
    missing_priority_count = sum(
        1 for s in report.missing_skills if s.skill_name.lower() in priority_set
    )
    decision_text = _decision_text(fit_score, missing_priority_count)

    box = doc.add_table(rows=1, cols=2)
    box.alignment = WD_TABLE_ALIGNMENT.LEFT
    left_cell  = box.cell(0, 0)
    right_cell = box.cell(0, 1)
    left_cell.width  = Inches(2.0)
    right_cell.width = Inches(4.5)

    _set_cell_shading(left_cell,  "1F497D")
    _set_cell_shading(right_cell, "EBF3FB")
    _set_cell_borders(left_cell,  "1F497D")
    _set_cell_borders(right_cell, "2E75B6")

    # Left: score + badge
    lp1 = left_cell.paragraphs[0]
    lp1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _para_spacing(lp1, before_pt=8, after_pt=2)
    r1 = lp1.add_run(f"{fit_score:.0%}")
    r1.bold = True
    r1.font.size = Pt(28)
    r1.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    lp2 = left_cell.add_paragraph()
    lp2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _para_spacing(lp2, before_pt=0, after_pt=8)
    r2 = lp2.add_run(label)
    r2.bold = True
    r2.font.size = Pt(9)
    r2.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Right: key stats + recommendation
    rp1 = right_cell.paragraphs[0]
    _para_spacing(rp1, before_pt=6, after_pt=2)
    rp1.add_run("Recommendation: ").bold = True
    _add_run(rp1, decision_text, color=GREY_TEXT)

    rp2 = right_cell.add_paragraph()
    _para_spacing(rp2, before_pt=4, after_pt=6)
    stats = [
        f"Validated Skills: {len(report.validated_skills)}",
        f"Weak Evidence: {len(report.weak_skills)}",
        f"Missing Skills: {len(report.missing_skills)}",
        f"Priority Matched: "
        f"{sum(1 for s in report.validated_skills if s.skill_name.lower() in priority_set)}"
        f"/{len(priority_set)}" if priority_set else "No priorities set",
    ]
    _add_run(rp2, "  ·  ".join(stats), color=GREY_TEXT, size_pt=9)

    doc.add_paragraph()  # spacer

    # ════════════════════════════════════════════════════════════════════════
    # PRIORITY SKILLS STATUS
    # ════════════════════════════════════════════════════════════════════════
    if priority_skills:
        _section_heading(doc, "Priority Skills Status")

        validated_names = {s.skill_name.lower() for s in report.validated_skills}
        weak_names      = {s.skill_name.lower() for s in report.weak_skills}
        ignored_names   = {s.skill_name.lower() for s in report.ignored_skills}

        for ps in priority_skills:
            ps_lower = ps.lower()
            if ps_lower in validated_names:
                skill_obj = next(s for s in report.validated_skills
                                 if s.skill_name.lower() == ps_lower)
                score = getattr(skill_obj, "hands_on_score", skill_obj.relevance_score)
                depth = getattr(skill_obj, "experience_depth", None)
                line  = (f"✅  {ps}  —  {score:.0%} hands-on"
                         + (f"  ({depth.value.title()})" if depth else ""))
                _bullet(doc, line, GREEN)
            elif ps_lower in weak_names:
                _bullet(doc, f"⚠️  {ps}  —  Weak evidence. Probe depth in interview.", AMBER)
            elif ps_lower in ignored_names:
                _bullet(doc, f"🗂️  {ps}  —  Listed in Skills section only. No project evidence.", AMBER)
            else:
                _bullet(doc, f"❌  {ps}  —  NOT FOUND in resume.", RED)

        doc.add_paragraph()

    # ════════════════════════════════════════════════════════════════════════
    # VALIDATED SKILLS TABLE
    # ════════════════════════════════════════════════════════════════════════
    if report.validated_skills:
        _section_heading(doc, "Validated Skills — Evidence Summary")
        doc.add_paragraph()
        _skill_table(doc, report.validated_skills, priority_set)
        doc.add_paragraph()

    # ════════════════════════════════════════════════════════════════════════
    # WEAK / IGNORED / MISSING SKILLS
    # ════════════════════════════════════════════════════════════════════════
    if report.weak_skills or report.ignored_skills or report.missing_skills:
        _section_heading(doc, "Skill Gaps & Concerns")

        if report.weak_skills:
            p = doc.add_paragraph()
            _add_run(p, "Weak Evidence (probe in interview): ", bold=True, color=AMBER)
            _add_run(p, ", ".join(s.skill_name for s in report.weak_skills))

        if report.ignored_skills:
            p = doc.add_paragraph()
            _add_run(p, "Listed Only — No Project Context: ", bold=True, color=AMBER)
            _add_run(p, ", ".join(s.skill_name for s in report.ignored_skills))

        if report.missing_skills:
            missing_prio  = [s for s in report.missing_skills if s.skill_name.lower() in priority_set]
            missing_other = [s for s in report.missing_skills if s.skill_name.lower() not in priority_set]

            if missing_prio:
                p = doc.add_paragraph()
                _add_run(p, "🚨 Missing Priority Skills: ", bold=True, color=RED)
                _add_run(p, ", ".join(s.skill_name for s in missing_prio), color=RED)

            if missing_other:
                p = doc.add_paragraph()
                _add_run(p, "Missing Nice-to-Have: ", bold=True, color=GREY_TEXT)
                _add_run(p, ", ".join(s.skill_name for s in missing_other))

        doc.add_paragraph()

    # ════════════════════════════════════════════════════════════════════════
    # RECOMMENDATIONS
    # ════════════════════════════════════════════════════════════════════════
    if report.recommendations:
        _section_heading(doc, "Recommendations")
        for rec in report.recommendations:
            _bullet(doc, rec)
        doc.add_paragraph()

    # ════════════════════════════════════════════════════════════════════════
    # INTERVIEW FOCUS AREAS
    # ════════════════════════════════════════════════════════════════════════
    _section_heading(doc, "Suggested Interview Focus Areas")

    focus_items = []
    for skill in report.weak_skills[:3]:
        focus_items.append(
            f"Verify depth of {skill.skill_name} — resume evidence is thin. "
            "Ask for a specific project example with measurable outcomes."
        )
    for skill in report.ignored_skills[:2]:
        focus_items.append(
            f"Probe {skill.skill_name} — listed in Skills section only. "
            "Ask for hands-on project details."
        )
    if missing_priority_count:
        focus_items.append(
            "Clarify whether missing priority skills are currently being learned "
            "or exist under different terminology."
        )
    # Positive — high expert skills worth highlighting
    expert_skills = [
        s for s in report.validated_skills
        if hasattr(s, "experience_depth") and s.experience_depth.value == "EXPERT"
    ]
    if expert_skills:
        names = ", ".join(s.skill_name for s in expert_skills[:4])
        focus_items.append(
            f"Strong evidence for {names}. Ask candidate to walk through a key project "
            "to validate leadership and architecture decision-making."
        )

    if not focus_items:
        focus_items.append("No significant concerns identified. Proceed with standard technical interview.")

    for item in focus_items:
        _bullet(doc, item)

    # ════════════════════════════════════════════════════════════════════════
    # FOOTER
    # ════════════════════════════════════════════════════════════════════════
    doc.add_paragraph()
    footer_p = doc.add_paragraph()
    _para_spacing(footer_p, before_pt=12, after_pt=0)
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr = footer_p.add_run(
        f"Generated by JobFit Analyzer  ·  {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        + (f"  ·  Recruiter: {recruiter_name}" if recruiter_name else "")
    )
    fr.font.size = Pt(8)
    fr.font.color.rgb = RGBColor(0xAA, 0xAA, 0xAA)
    fr.italic = True

    # ── Serialise to bytes ───────────────────────────────────────────────────
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.read()
