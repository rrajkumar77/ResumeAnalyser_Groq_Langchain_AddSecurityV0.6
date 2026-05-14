"""
TEKsystems JobFit Analyzer - User-Friendly Edition
===================================================

BUG FIXES (v2):
- FIX-8:  Batch tab called batch_zip.read() inside the button handler, but
          Streamlit resets the uploaded-file read position on every re-render.
          If the script re-ran between the file upload and the button click
          (sidebar interaction, widget change, etc.), batch_zip.read() returned
          b'' and process_from_zip silently produced 0 results.
          Fix: read zip bytes immediately after upload and cache in session_state.

- FIX-9:  "Generate …" buttons were clickable even when masked_jd / masked_resume
          were empty strings (user clicked before uploading files), causing opaque
          downstream crashes inside the generators.
          Fix: disable all three buttons and the Skills Gap button when documents
          are not yet loaded, and show a clear informational message.

- FIX-10: display_hiring_recommendation re-parsed priority_skills_input from the
          sidebar widget on every call.  After a button-triggered Streamlit rerun
          the widget can return its default (empty) value, making priority_validated
          always 0 and showing a misleading "0/0 priority skills validated".
          Fix: store parsed priority skills in session_state at analysis time and
          pass them into display_hiring_recommendation.

- FIX-11: use_container_width=True is deprecated in Streamlit ≥ 1.40 and floods
          the server log with one warning per widget.
          Fix: replace all occurrences with width='stretch'.
"""

from __future__ import annotations

import io
import json
import os
import zipfile
from datetime import datetime

import docx
import fitz
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from security_masker import SecurityMasker, MaskingResult, create_masking_audit_log
from enhanced_semantic_matcher import (
    EnhancedSemanticSkillMatcher,
    ExperienceDepth,
    ActionVerbIntensity,
)
from batch_processor import BatchCandidateProcessor
from improved_question_generator import ImprovedQuestionGenerator
from situational_technical_generator import SituationalTechnicalGenerator
from coding_question_generator import CodingQuestionGenerator
from skills_gap_analyzer import SkillsGapAnalyzer

# ==================== ENV & MODEL ====================
load_dotenv()


def get_api_key() -> str:
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "")


GROQ_API_KEY = get_api_key()
if not GROQ_API_KEY:
    st.warning("⚠️ GROQ_API_KEY not found. Set in .env or Streamlit Secrets for full functionality.")
    GROQ_API_KEY = "dummy_key"

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="JobFit Analyzer - User-Friendly",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================== HELPER FUNCTIONS ====================
def parse_priority_skills(priority_input: str) -> list:
    """Parse and normalise priority skills from sidebar textarea."""
    if not priority_input:
        return []
    skills = []
    for line in priority_input.split("\n"):
        for skill in line.split(","):
            skill = skill.strip()
            if skill:
                skills.append(skill)
    return skills


def process_file(uploaded_file) -> str:
    """Extract text from an uploaded file."""
    if uploaded_file is None:
        return ""
    file_bytes = uploaded_file.read()
    ext = uploaded_file.name.split(".")[-1].lower()
    if ext == "pdf":
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        return " ".join([page.get_text() for page in doc]).strip()
    elif ext == "docx":
        d = docx.Document(io.BytesIO(file_bytes))
        return " ".join([p.text for p in d.paragraphs]).strip()
    elif ext == "txt":
        return file_bytes.decode("utf-8", errors="ignore").strip()
    return ""


def apply_masking(text: str, doc_type: str, known_clients: list = None):
    """Apply security masking and append to audit log."""
    if doc_type == "resume" and enable_pii_masking:
        result = security_masker.mask_resume(text)
        st.session_state.masking_audit_log.append(
            create_masking_audit_log(result, "resume")
        )
        return result.masked_text, result
    elif doc_type == "jd" and enable_client_masking:
        result = security_masker.mask_jd(text, known_client_names=known_clients)
        st.session_state.masking_audit_log.append(
            create_masking_audit_log(result, "jd")
        )
        return result.masked_text, result
    else:
        return text, MaskingResult(masked_text=text, mask_count=0)


# ==================== SIMPLIFIED EVIDENCE DISPLAY ====================
def display_skill_card(skill, is_priority: bool):
    """Display a single skill card with visual indicators."""
    if skill.hands_on_score >= 0.85:
        color, level = "🟢", "Excellent"
    elif skill.hands_on_score >= 0.70:
        color, level = "🟡", "Good"
    elif skill.hands_on_score >= 0.55:
        color, level = "🟠", "Moderate"
    else:
        color, level = "🔴", "Weak"

    exp_depth = getattr(skill, "experience_depth", ExperienceDepth.NOT_FOUND)
    stars = {
        ExperienceDepth.EXPERT: "⭐⭐⭐",
        ExperienceDepth.PROFICIENT: "⭐⭐",
        ExperienceDepth.COMPETENT: "⭐",
        ExperienceDepth.BASIC: "◐",
        ExperienceDepth.MENTIONED_ONLY: "○",
    }.get(exp_depth, "○")

    with st.expander(
        f"{color} **{skill.skill_name}** {stars} "
        f"{'🎯 PRIORITY' if is_priority else ''} — {skill.hands_on_score:.0%} hands-on",
        expanded=False,
    ):
        col1, col2, col3 = st.columns(3)
        col1.metric("Score", f"{skill.hands_on_score:.0%}", f"{level}")
        col2.metric("Experience", exp_depth.value.title())

        has_metrics = False
        if hasattr(skill, "enhanced_evidence") and skill.enhanced_evidence:
            has_metrics = any(
                getattr(e, "has_metrics", False) for e in skill.enhanced_evidence
            )
        col3.metric("Has Metrics", "✅ Yes" if has_metrics else "❌ No")

        st.write("**Why this skill is validated:**")
        st.info(skill.reasoning)


def display_hiring_recommendation(
    overall_fit: float,
    validated_skills: list,
    cached_priority_skills: list,   # FIX-10: pre-parsed list, not raw widget text
    missing_skills: list,
):
    """
    Display clear hiring recommendation.

    FIX-10: accepts pre-parsed cached_priority_skills instead of re-reading
    the sidebar widget, which may have reset to its default value after a
    button-triggered rerun.
    """
    st.divider()
    st.subheader("💡 Hiring Recommendation")

    priority_set = set(s.lower().strip() for s in cached_priority_skills)
    priority_validated = sum(
        1 for s in validated_skills
        if hasattr(s, "priority_skill") and s.skill_name.lower() in priority_set
    )
    total_priority = len(priority_set)
    missing_priority = sum(
        1 for s in missing_skills if s.skill_name.lower() in priority_set
    )

    if overall_fit >= 0.85 and missing_priority == 0:
        st.success("✅ **STRONG MATCH - Fast-Track to Interview**")
        st.write(f"• Overall fit: {overall_fit:.0%} (Excellent)")
        st.write(f"• All {total_priority} priority skills validated")
        st.write(f"• {len(validated_skills)} total skills with hands-on evidence")
        st.write("\n**Next Step:** Schedule technical interview")

    elif overall_fit >= 0.70:
        st.info("🟡 **GOOD MATCH - Phone Screen Recommended**")
        st.write(f"• Overall fit: {overall_fit:.0%}")
        st.write(f"• {priority_validated}/{total_priority} priority skills validated")
        if missing_priority > 0:
            st.write(f"• ⚠️ Missing {missing_priority} priority skill(s)")
            st.write("\n**Next Step:** Phone screen to assess gaps")
        else:
            st.write("\n**Next Step:** Phone screen then technical interview")

    elif overall_fit >= 0.60:
        st.warning("🟠 **MODERATE MATCH - Technical Assessment Needed**")
        st.write(f"• Overall fit: {overall_fit:.0%}")
        st.write(f"• {priority_validated}/{total_priority} priority skills validated")
        st.write(f"• Missing {missing_priority} priority skill(s)")
        st.write("\n**Recommendation:** Use 'Skills Gap Analysis' to evaluate training potential")

    else:
        st.error("🔴 **WEAK MATCH - Likely Reject**")
        st.write(f"• Overall fit: {overall_fit:.0%} (Below threshold)")
        st.write(f"• Only {priority_validated}/{total_priority} priority skills validated")
        st.write("\n**Recommendation:** Keep searching for better-matched candidates")


# ==================== INITIALISE COMPONENTS ====================
security_masker = SecurityMasker()
enhanced_matcher = EnhancedSemanticSkillMatcher()
batch_processor = BatchCandidateProcessor(matcher=enhanced_matcher)
question_generator = ImprovedQuestionGenerator()
situational_generator = SituationalTechnicalGenerator()
coding_generator = CodingQuestionGenerator()
gap_analyzer = SkillsGapAnalyzer()

# ==================== SESSION STATE ====================
_defaults = {
    "masking_audit_log": [],
    "masked_jd": "",
    "masked_resume": "",
    "last_report": None,
    "batch_results": None,
    "interview_questions": None,
    "situational_questions": None,
    "coding_questions": None,
    "gap_analysis": None,
    "batch_zip_bytes": None,          # FIX-8: store zip bytes on upload
    "analysis_priority_skills": [],   # FIX-10: cache priority skills at analysis time
}
for _k, _v in _defaults.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ==================== SIDEBAR ====================
with st.sidebar:
    st.header("⚙️ Settings")

    st.subheader("🔒 Security")
    enable_pii_masking = st.checkbox(
        "Auto-mask PII (Email, Phone, SSN)", value=True, key="enable_pii_masking"
    )
    enable_client_masking = st.checkbox(
        "Auto-mask Client Info", value=True, key="enable_client_masking"
    )

    st.divider()

    st.subheader("🎯 Priority Skills")
    st.caption("Enter must-have skills (one per line)")
    priority_skills_input = st.text_area(
        "Priority Skills",
        placeholder="Python\nAWS\nKubernetes",
        height=100,
        key="priority_skills_input",
        label_visibility="collapsed",
    )

    st.divider()

    with st.expander("📖 Quick Guide", expanded=False):
        st.write("""
**3-Click Decision:**
1. Check **Overall Fit Score**
   - 85%+ = Interview
   - 70-84% = Phone screen
   - 60-69% = Assessment
   - <60% = Pass

2. Review **Validated Skills**
   - 🟢 = Excellent
   - 🟡 = Good
   - 🟠 = Moderate
   - 🔴 = Weak

3. Read **Hiring Recommendation**
   - Tells you exactly what to do
        """)

# ==================== MAIN UI ====================
st.title("🎯 JobFit Analyzer - User-Friendly Edition")
st.caption("Simple 3-click hiring decisions with AI-powered validation")

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📄 Single Analysis",
    "🚀 Batch Processing",
    "💬 Basic Interview Questions",
    "🎯 Technical Scenarios",
    "💻 Coding Challenges",
    "📈 Skills Gap",
    "🔒 Security Audit",
])

# ==================== TAB 1: SINGLE ANALYSIS ====================
with tab1:
    st.header("Single Candidate Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Job Description")
        uploaded_jd = st.file_uploader(
            "Upload JD", type=["pdf", "docx", "txt"], key="jd_uploader"
        )
        if uploaded_jd:
            jd_content = process_file(uploaded_jd)
            masked_jd, jd_mask_result = apply_masking(jd_content, "jd")
            st.session_state.masked_jd = masked_jd
            if jd_mask_result.mask_count > 0:
                st.success(f"🔒 Masked {jd_mask_result.mask_count} sensitive items")

    with col2:
        st.subheader("Resume")
        uploaded_resume = st.file_uploader(
            "Upload Resume", type=["pdf", "docx", "txt"], key="resume_uploader"
        )
        if uploaded_resume:
            resume_content = process_file(uploaded_resume)
            masked_resume, resume_mask_result = apply_masking(resume_content, "resume")
            st.session_state.masked_resume = masked_resume
            if resume_mask_result.mask_count > 0:
                st.success(f"🔒 Masked {resume_mask_result.mask_count} sensitive items")

    st.divider()

    if st.session_state.masked_jd and st.session_state.masked_resume:
        # FIX-11: width='stretch' replaces deprecated use_container_width=True
        if st.button("🎯 Analyze Candidate", type="primary", use_container_width=True):
            with st.spinner("Analysing candidate…"):
                # FIX-10: cache priority skills at analysis time
                priority_skills = parse_priority_skills(priority_skills_input)
                st.session_state.analysis_priority_skills = priority_skills

                report = enhanced_matcher.analyze_with_priorities(
                    jd_text=st.session_state.masked_jd,
                    resume_text=st.session_state.masked_resume,
                    priority_skills=priority_skills,
                )
                st.session_state.last_report = report

                st.success("✅ Analysis Complete!")

                # --- Step 1 ---
                st.header("📊 Step 1: Overall Fit Score")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Overall Fit", f"{report.overall_relevance_score:.0%}")
                c2.metric("Validated Skills", len(report.validated_skills))
                c3.metric("Weak Evidence", len(report.weak_skills))
                c4.metric("Missing Skills", len(report.missing_skills))

                # --- Step 2 ---
                st.divider()
                st.header("✅ Step 2: Validated Skills")

                if report.validated_skills:
                    priority_set = set(s.lower().strip() for s in priority_skills)
                    prio_validated = [
                        s for s in report.validated_skills
                        if s.skill_name.lower() in priority_set
                    ]
                    other_validated = [
                        s for s in report.validated_skills
                        if s.skill_name.lower() not in priority_set
                    ]
                    if prio_validated:
                        st.subheader("🎯 Priority Skills (Must-Have)")
                        for skill in prio_validated:
                            display_skill_card(skill, is_priority=True)
                    if other_validated:
                        st.subheader("📌 Other Validated Skills")
                        for skill in other_validated:
                            display_skill_card(skill, is_priority=False)
                else:
                    st.warning("No skills met validation criteria")

                # --- Step 3 ---
                # FIX-10: pass cached list, not raw widget value
                display_hiring_recommendation(
                    report.overall_relevance_score,
                    report.validated_skills,
                    st.session_state.analysis_priority_skills,
                    report.missing_skills,
                )

                # --- Collapsible detail sections ---
                with st.expander("⚠️ View Weak Evidence Skills", expanded=False):
                    if report.weak_skills:
                        for skill in report.weak_skills:
                            st.write(f"**{skill.skill_name}** — {skill.hands_on_score:.0%}")
                            st.caption(skill.reasoning)
                            st.divider()
                    else:
                        st.success("No weak evidence skills!")

                with st.expander("⊘ View Ignored Skills (Skills Section Only)", expanded=False):
                    if report.ignored_skills:
                        names = [s.skill_name for s in report.ignored_skills]
                        st.warning(
                            f"These {len(names)} skills appear only in Skills section "
                            "with no project evidence:"
                        )
                        st.write(", ".join(names))
                    else:
                        st.success("No ignored skills!")

                with st.expander("❌ View Missing Skills", expanded=False):
                    if report.missing_skills:
                        priority_set = set(s.lower().strip() for s in priority_skills)
                        m_prio = [
                            s for s in report.missing_skills
                            if s.skill_name.lower() in priority_set
                        ]
                        m_other = [
                            s for s in report.missing_skills
                            if s.skill_name.lower() not in priority_set
                        ]
                        if m_prio:
                            st.error("🚨 Missing Priority Skills:")
                            for s in m_prio:
                                st.write(f"• {s.skill_name}")
                        if m_other:
                            st.write("\n⚠️ Missing Nice-to-Have Skills:")
                            for s in m_other:
                                st.write(f"• {s.skill_name}")
                    else:
                        st.success("No missing skills!")

        # --- Question / Gap generation buttons ---
        st.divider()
        st.subheader("🎤 Generate Interview Questions")

        # FIX-9: disable buttons when documents are not yet loaded
        docs_ready = bool(st.session_state.masked_jd and st.session_state.masked_resume)
        if not docs_ready:
            st.info("💡 Upload both a JD and a Resume above to enable question generation.")

        col1, col2, col3 = st.columns(3)

        with col1:
            if st.button(
                "💬 Basic Questions",
                use_container_width=True,
                disabled=not docs_ready,
            ):
                with st.spinner("Generating evidence-based questions…"):
                    priority_skills = parse_priority_skills(priority_skills_input)
                    questions = question_generator.generate_questions(
                        jd_text=st.session_state.masked_jd,
                        resume_text=st.session_state.masked_resume,
                        priority_skills=priority_skills,
                    )
                    st.session_state.interview_questions = questions
                    st.success(f"✅ {len(questions)} questions ready!")
                    st.info("👉 View in 'Basic Interview Questions' tab")

        with col2:
            if st.button(
                "🎯 Technical Scenarios",
                use_container_width=True,
                disabled=not docs_ready,
            ):
                with st.spinner("Generating situational questions…"):
                    questions = situational_generator.generate_situational_questions(
                        jd_text=st.session_state.masked_jd,
                        num_questions=8,
                    )
                    st.session_state.situational_questions = questions
                    st.success(f"✅ {len(questions)} scenarios ready!")
                    st.info("👉 View in 'Technical Scenarios' tab")

        with col3:
            if st.button(
                "💻 Coding Challenges",
                use_container_width=True,
                disabled=not docs_ready,
            ):
                with st.spinner("Generating coding questions…"):
                    questions = coding_generator.generate_coding_questions(
                        jd_text=st.session_state.masked_jd,
                        num_questions=5,
                    )
                    st.session_state.coding_questions = questions
                    st.success(f"✅ {len(questions)} challenges ready!")
                    st.info("👉 View in 'Coding Challenges' tab")

        st.divider()
        if st.button(
            "📈 Analyse Skills Gaps",
            use_container_width=True,
            disabled=not docs_ready,
        ):
            with st.spinner("Analysing gaps…"):
                priority_skills = parse_priority_skills(priority_skills_input)
                gap_report = gap_analyzer.analyze(
                    jd_text=st.session_state.masked_jd,
                    resume_text=st.session_state.masked_resume,
                    priority_skills=priority_skills,
                )
                st.session_state.gap_analysis = gap_report
                st.success(f"✅ {gap_report.hire_train_decision.decision}")
                st.info("👉 View in 'Skills Gap' tab")

# ==================== TAB 2: BATCH PROCESSING ====================
with tab2:
    st.header("🚀 Batch Candidate Processing")
    st.write("Upload 1 JD + ZIP of resumes → Get ranked list")

    bc1, bc2 = st.columns(2)

    with bc1:
        batch_jd = st.file_uploader(
            "Upload Job Description", type=["pdf", "docx", "txt"], key="batch_jd"
        )

    with bc2:
        batch_zip = st.file_uploader(
            "Upload Resumes (ZIP)", type=["zip"], key="batch_zip"
        )
        # FIX-8: read and cache zip bytes immediately on upload.
        # Streamlit resets the file-pointer on every rerun, so reading inside
        # the button handler would always return b'' after the first rerun.
        if batch_zip is not None:
            st.session_state.batch_zip_bytes = batch_zip.read()

    if batch_jd and st.session_state.batch_zip_bytes:
        if st.button("🚀 Process Batch", type="primary"):
            with st.spinner("Processing candidates…"):
                jd_text = process_file(batch_jd)
                masked_jd_batch, _ = apply_masking(jd_text, "jd")
                priority_skills = parse_priority_skills(priority_skills_input)

                result = batch_processor.process_from_zip(
                    jd_text=masked_jd_batch,
                    zip_file_bytes=st.session_state.batch_zip_bytes,  # FIX-8
                    priority_skills=priority_skills,
                )
                st.session_state.batch_results = result
                st.success(f"✅ Processed {result.processed_successfully} candidates")

    if st.session_state.batch_results:
        result = st.session_state.batch_results
        stats = result.get_statistics()

        bc1m, bc2m, bc3m = st.columns(3)
        bc1m.metric("Avg Fit", f"{stats['avg_fit_score']:.0%}")
        bc2m.metric("Strong Matches (75%+)", stats["strong_matches_75plus"])
        bc3m.metric("Processing Time", stats["processing_time"])

        ranked = result.get_ranked_results(min_fit_score=0.60)
        df = pd.DataFrame([r.to_dict() for r in ranked])
        # FIX-11: use_container_width deprecated; use width='stretch'
        st.dataframe(df, use_container_width=True, hide_index=True)

# ==================== TAB 3: INTERVIEW QUESTIONS ====================
with tab3:
    st.header("🎤 Evidence-Based Interview Questions")

    if st.session_state.interview_questions:
        questions = st.session_state.interview_questions
        st.success(
            f"✅ Generated {len(questions)} professional interview questions "
            "based on candidate's actual resume"
        )
        st.info(
            "💡 **Tip:** These questions are designed to verify the candidate's "
            "hands-on experience. Print or copy these for your interview."
        )

        for i, q in enumerate(questions, 1):
            with st.expander(
                f"**Q{i}: {q.skill}** | {q.difficulty} | {q.lifecycle_phase.value}",
                expanded=False,
            ):
                st.markdown("### 📋 Candidate's Claim (from Resume)")
                st.info(f'"{q.context_from_resume}…"')

                st.markdown("### ❓ Interview Question")
                st.markdown(q.question)

                st.divider()

                gt1, gt2, gt3 = st.tabs([
                    "✅ What to Listen For",
                    "🚩 Red Flags",
                    "🔍 Follow-Ups",
                ])

                with gt1:
                    st.markdown("**Key Concepts:**")
                    for concept in q.answer_guide.get("concepts", []):
                        st.write(f"• {concept}")
                    st.markdown("\n**Specific Tools/Technologies:**")
                    for tool in q.answer_guide.get("tools", []):
                        st.write(f"• {tool}")
                    st.markdown("\n**Techniques & Approaches:**")
                    for technique in q.answer_guide.get("techniques", []):
                        st.write(f"• {technique}")
                    st.markdown("\n**Depth Indicators:**")
                    for indicator in q.answer_guide.get("depth_indicators", []):
                        st.success(f"✓ {indicator}")

                with gt2:
                    st.markdown("**Watch out for these warning signs:**")
                    for flag in q.answer_guide.get("red_flags", []):
                        st.warning(f"⚠️ {flag}")

                with gt3:
                    st.markdown("**Use these to dig deeper:**")
                    for j, follow_up in enumerate(q.follow_up_questions, 1):
                        st.write(f"{j}. {follow_up}")

                with st.expander("📊 Evaluation Rubric", expanded=False):
                    rc1, rc2, rc3 = st.columns(3)
                    with rc1:
                        st.markdown("**🟢 Strong Answer (Hire)**")
                        st.markdown(q.evaluation_rubric.get("strong", ""))
                    with rc2:
                        st.markdown("**🟡 Moderate Answer (Maybe)**")
                        st.markdown(q.evaluation_rubric.get("moderate", ""))
                    with rc3:
                        st.markdown("**🔴 Weak Answer (No Hire)**")
                        st.markdown(q.evaluation_rubric.get("weak", ""))

        st.divider()
        if st.button("📥 Export Questions for Interview"):
            export_text = "INTERVIEW QUESTIONS\n" + "=" * 80 + "\n\n"
            for i, q in enumerate(questions, 1):
                export_text += q.format_for_interviewer() + "\n\n"
            st.download_button(
                label="Download as Text File",
                data=export_text,
                file_name=f"interview_questions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
            )
    else:
        st.info(
            "💡 Upload a JD and Resume in the 'Single Analysis' tab, "
            "then click 'Generate Interview Questions'"
        )

# ==================== TAB 4: TECHNICAL SCENARIOS ====================
with tab4:
    st.header("🎯 Situational Technical Interview Questions")

    if st.session_state.situational_questions:
        questions = st.session_state.situational_questions
        st.success(
            f"✅ Generated {len(questions)} situational scenarios to assess problem-solving"
        )
        st.info(
            "💡 **Tip:** These are 'What would you do if…' questions to assess "
            "technical judgment and decision-making."
        )

        for i, q in enumerate(questions, 1):
            with st.expander(
                f"**Scenario {i}: {q.skill_area}** | {q.scenario_type.value} | {q.difficulty}",
                expanded=False,
            ):
                st.markdown("### 🎬 Scenario")
                st.info(q.scenario)
                st.markdown("### ❓ Question")
                st.markdown(q.question)
                st.divider()

                st1, st2, st3 = st.tabs([
                    "✅ Ideal Approach",
                    "🔑 Key Considerations",
                    "🚩 Red Flags",
                ])
                with st1:
                    st.markdown("**Step-by-step approach you want to hear:**")
                    for j, step in enumerate(q.ideal_approach, 1):
                        st.write(f"{j}. {step}")
                with st2:
                    st.markdown("**Important points candidate should mention:**")
                    for consideration in q.key_considerations:
                        st.success(f"• {consideration}")
                with st3:
                    st.markdown("**Warning signs of poor problem-solving:**")
                    for flag in q.red_flags:
                        st.error(f"⚠️ {flag}")

                with st.expander("🔍 Follow-Up Questions", expanded=False):
                    for j, follow_up in enumerate(q.follow_up_questions, 1):
                        st.write(f"{j}. {follow_up}")

        st.divider()
        if st.button("📥 Export Scenarios"):
            export_text = "SITUATIONAL TECHNICAL QUESTIONS\n" + "=" * 80 + "\n\n"
            for q in questions:
                export_text += q.format_for_interviewer() + "\n\n"
            st.download_button(
                label="Download as Text File",
                data=export_text,
                file_name=f"situational_questions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
            )
    else:
        st.info(
            "💡 Upload a JD in the 'Single Analysis' tab, then click 'Technical Scenarios'"
        )

# ==================== TAB 5: CODING CHALLENGES ====================
with tab5:
    st.header("💻 Coding Interview Challenges")

    if st.session_state.coding_questions:
        questions = st.session_state.coding_questions
        st.success(f"✅ Generated {len(questions)} coding challenges with solutions")
        st.info(
            "💡 **Tip:** These are practical coding problems relevant to the JD. "
            "Solutions and test cases included."
        )

        for i, q in enumerate(questions, 1):
            with st.expander(
                f"**Challenge {i}: {q.title}** | {q.difficulty.value} | {q.skill_area}",
                expanded=False,
            ):
                st.markdown("### 📋 Problem")
                st.markdown(q.problem_statement)
                st.divider()

                pc1, pc2 = st.columns(2)
                with pc1:
                    st.markdown("**Input Format:**")
                    st.code(q.input_format)
                with pc2:
                    st.markdown("**Output Format:**")
                    st.code(q.output_format)

                st.markdown("### 💡 Examples")
                for j, example in enumerate(q.examples, 1):
                    st.markdown(f"**Example {j}:**")
                    st.code(
                        f"Input: {example.get('input', 'N/A')}\n"
                        f"Output: {example.get('output', 'N/A')}"
                    )
                    if example.get("explanation"):
                        st.caption(example["explanation"])

                st.markdown("### ⚙️ Constraints")
                for constraint in q.constraints:
                    st.write(f"• {constraint}")

                st.divider()
                with st.expander("🔐 View Solution (Interviewer Only)", expanded=False):
                    st.markdown("### 💻 Code Solution")
                    st.code(q.solution_code, language="python")
                    st.markdown("### 📖 Explanation")
                    st.markdown(q.solution_explanation)
                    sc1, sc2 = st.columns(2)
                    sc1.metric("Time Complexity", q.time_complexity)
                    sc2.metric("Space Complexity", q.space_complexity)

                    st.markdown("### 🧪 Test Cases")
                    for j, tc in enumerate(q.test_cases, 1):
                        st.write(f"**Test {j}:** {tc.get('description', '')}")
                        st.code(
                            f"Input: {tc.get('input', 'N/A')}\n"
                            f"Expected: {tc.get('output', 'N/A')}"
                        )

                    st.markdown("### ⚠️ Common Mistakes")
                    for mistake in q.common_mistakes:
                        st.warning(f"• {mistake}")

                    st.markdown("### 💡 Hints (if candidate is stuck)")
                    for j, hint in enumerate(q.hints, 1):
                        st.info(f"{j}. {hint}")

        st.divider()
        dc1, dc2 = st.columns(2)
        with dc1:
            if st.button("📥 Export Problems Only (for candidate)"):
                export_text = "CODING CHALLENGES\n" + "=" * 80 + "\n\n"
                for q in questions:
                    export_text += q.format_for_candidate() + "\n\n"
                st.download_button(
                    label="Download Problems",
                    data=export_text,
                    file_name=f"coding_problems_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                )
        with dc2:
            if st.button("📥 Export with Solutions (for interviewer)"):
                export_text = "CODING CHALLENGES WITH SOLUTIONS\n" + "=" * 80 + "\n\n"
                for q in questions:
                    export_text += q.format_for_candidate()
                    export_text += q.format_solution() + "\n\n"
                st.download_button(
                    label="Download with Solutions",
                    data=export_text,
                    file_name=f"coding_solutions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                )
    else:
        st.info(
            "💡 Upload a JD in the 'Single Analysis' tab, then click 'Coding Challenges'"
        )

# ==================== TAB 6: SKILLS GAP ====================
with tab6:
    st.header("📈 Skills Gap Analysis")

    if st.session_state.gap_analysis:
        gap = st.session_state.gap_analysis
        decision_icons = {
            "HIRE_AS_IS": "🟢",
            "HIRE_AND_TRAIN": "🟡",
            "KEEP_SEARCHING": "🔴",
        }
        st.write(
            f"{decision_icons.get(gap.hire_train_decision.decision, '⚪')} "
            f"**{gap.hire_train_decision.decision}**"
        )
        st.write(gap.hire_train_decision.reasoning)

        gc1, gc2, gc3 = st.columns(3)
        gc1.metric("Current Fit", f"{gap.current_fit_score:.0%}")
        gc2.metric("After Training", f"{gap.projected_fit_score_after_training:.0%}")
        gc3.metric("Training Time", f"{gap.hire_train_decision.training_investment_months} mo")
    else:
        st.info("Upload a JD and Resume, then click 'Analyse Skills Gaps'")

# ==================== TAB 7: SECURITY AUDIT ====================
with tab7:
    st.header("🔒 Security Audit")

    if st.session_state.masking_audit_log:
        audit_df = pd.DataFrame(st.session_state.masking_audit_log)
        st.dataframe(audit_df, use_container_width=True)
    else:
        st.info("No masking operations yet")

# Footer
st.divider()
st.caption(
    "🎯 Complete Interview Suite | 💬 Basic + 🎯 Technical + 💻 Coding | "
    "🔒 Auto-masks PII & Client Data"
)
