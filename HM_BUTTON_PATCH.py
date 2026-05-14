# ══════════════════════════════════════════════════════════════════════════════
# HOW TO WIRE THE "Generate HM Summary" BUTTON INTO YOUR STREAMLIT APP
# ══════════════════════════════════════════════════════════════════════════════
#
# Step 1 ─ Copy hm_summary_generator.py into your project folder
#           (same directory as JD_Resume_Final_User_Friendly.py)
#
# Step 2 ─ Add this import near the top of JD_Resume_Final_User_Friendly.py,
#           alongside the other module imports:
#
#       from hm_summary_generator import generate_hm_summary_docx
#
# Step 3 ─ Add the "candidate_name" text input somewhere in Tab 1
#           (e.g. just above the "🎯 Analyze Candidate" button):
#
#       candidate_name = st.text_input(
#           "Candidate Name (for report header)",
#           value="Candidate",
#           key="candidate_name_input",
#       )
#       role_title = st.text_input(
#           "Role / Job Title (optional)",
#           value="",
#           key="role_title_input",
#       )
#
# Step 4 ─ Add the download button block AFTER the analysis results are shown
#           (e.g. right after the last st.expander for missing skills).
#           Replace the placeholder section below with the real code:
#
# ─── PASTE THIS BLOCK into Tab 1, after the Missing Skills expander ──────────

if st.session_state.last_report is not None:
    st.divider()
    st.subheader("📄 Hiring Manager Summary")

    col_hm1, col_hm2 = st.columns([2, 1])
    with col_hm1:
        hm_candidate = st.text_input(
            "Candidate Name",
            value="Candidate",
            key="hm_candidate_name",
        )
        hm_role = st.text_input(
            "Role Title (optional)",
            value="",
            key="hm_role_title",
        )
    with col_hm2:
        hm_recruiter = st.text_input(
            "Your Name (optional)",
            value="",
            key="hm_recruiter_name",
        )

    if st.button("📄 Generate HM Summary (.docx)", type="secondary", use_container_width=True):
        with st.spinner("Building Word document…"):
            try:
                docx_bytes = generate_hm_summary_docx(
                    report=st.session_state.last_report,
                    candidate_name=hm_candidate or "Candidate",
                    priority_skills=st.session_state.get("analysis_priority_skills", []),
                    role_title=hm_role,
                    recruiter_name=hm_recruiter,
                )
                safe_name = (hm_candidate or "Candidate").replace(" ", "_").upper()
                st.download_button(
                    label="⬇️  Download HM Summary",
                    data=docx_bytes,
                    file_name=f"HM_Summary_{safe_name}.docx",
                    mime=(
                        "application/vnd.openxmlformats-officedocument"
                        ".wordprocessingml.document"
                    ),
                )
                st.success("✅ Report ready — click Download above.")
            except Exception as e:
                st.error(f"❌ Report generation failed: {e}")
                st.exception(e)   # shows traceback for debugging

# ─────────────────────────────────────────────────────────────────────────────
#
# WHY THE OLD CODE FAILED
# ───────────────────────
# The previous implementation wrote a temporary JavaScript file to
# C:\Users\<user>\AppData\Local\Temp\hm_report_<NAME>.js and executed it
# with Node.js.  That script called  require('docx')  — the npm package —
# which was never installed, so Node.js threw:
#
#   Error: Cannot find module 'docx'
#
# The new hm_summary_generator.py uses python-docx (already in
# requirements.txt) — no Node.js, no npm, no temp files.
#
# TO FIX IMMEDIATELY ON WINDOWS (without replacing the file):
# ────────────────────────────────────────────────────────────
#   npm install -g docx
#
# Run that in PowerShell/cmd with admin rights.  This installs the npm
# package globally so the old temp-file script can find it.
# But we recommend migrating to the new Python generator above because:
#   • No Node.js dependency
#   • No temp-file security risk
#   • Better error messages
#   • Works on every platform without extra setup
