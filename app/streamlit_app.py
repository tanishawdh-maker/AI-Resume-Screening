"""Streamlit recruiter dashboard for the AI Resume Screening system."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.environment import python_compatibility_warning, should_warn_about_python
from src.analytics import candidate_pool_metrics, save_score_distribution, save_shortlist_funnel
from src.config import CONFIG, JOB_UPLOAD_DIR, RESUME_UPLOAD_DIR, ensure_directories
from src.database import init_db, insert_candidate, insert_job_description, insert_rankings
from src.explain import candidate_explanation, recruiter_summary
from src.interview_questions import generate_interview_questions
from src.jd_parser import parse_job_description
from src.parsers import extract_text_from_file, parse_resume_file
from src.persistence import (
    save_candidate_profiles,
    save_ranked_results,
    save_recruiter_summary,
    save_shortlist_report,
)
from src.ranking import rank_candidates
from src.scoring import score_candidate
from src.utils import save_uploaded_file


st.set_page_config(
    page_title="AI Resume Screening + Hiring Intelligence",
    page_icon="",
    layout="wide",
)


def init_state() -> None:
    defaults = {
        "profiles": [],
        "jd": None,
        "ranking_df": pd.DataFrame(),
        "ranking_records": [],
        "errors": [],
        "job_id": None,
        "weights": CONFIG.scoring_weights.copy(),
        "shortlist_threshold": CONFIG.shortlist_threshold,
        "maybe_threshold": CONFIG.maybe_threshold,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def process_inputs(resume_uploads, pasted_jd: str, jd_upload, use_sample_jd: bool = False) -> None:
    """Persist uploaded files, parse candidates/JD, score, store, and export artifacts."""

    ensure_directories()
    init_db()
    st.session_state.errors = []
    profiles = []

    for upload in resume_uploads or []:
        try:
            saved_path = save_uploaded_file(upload, RESUME_UPLOAD_DIR, upload.name)
            profile = parse_resume_file(saved_path)
            insert_candidate(profile)
            profiles.append(profile)
        except Exception as exc:
            st.session_state.errors.append(f"{getattr(upload, 'name', 'resume')}: {exc}")

    jd_text = pasted_jd.strip()
    if jd_upload is not None:
        try:
            saved_jd = save_uploaded_file(jd_upload, JOB_UPLOAD_DIR, jd_upload.name)
            jd_text = extract_text_from_file(saved_jd)
        except Exception as exc:
            st.session_state.errors.append(f"{jd_upload.name}: {exc}")

    if not jd_text:
        st.error("Please paste or upload a job description before processing.")
        return
    if not profiles:
        st.error("Please upload at least one supported resume file.")
        return

    jd = parse_job_description(jd_text)
    job_id = insert_job_description(jd)
    records, ranking_df = rank_candidates(
        profiles,
        jd,
        weights=st.session_state.weights,
        shortlist_threshold=st.session_state.shortlist_threshold,
        maybe_threshold=st.session_state.maybe_threshold,
    )
    insert_rankings(job_id, records)
    save_candidate_profiles(profiles)
    ranked_path = save_ranked_results(ranking_df)
    save_shortlist_report(ranking_df)
    save_recruiter_summary(recruiter_summary(records))
    save_score_distribution(ranking_df)
    save_shortlist_funnel(ranking_df)

    st.session_state.profiles = profiles
    st.session_state.jd = jd
    st.session_state.ranking_records = records
    st.session_state.ranking_df = ranking_df
    st.session_state.job_id = job_id
    st.success(f"Screened {len(profiles)} candidates and generated a recruiter-ready ranking file: {ranked_path.name}.")


def render_overview() -> None:
    st.title("AI Resume Screening + Hiring Intelligence System")
    st.caption("Hiring intelligence workspace for evidence-based screening, shortlist decisions, and recruiter-ready candidate insights.")
    left, mid, right = st.columns(3)
    left.metric("Intake", "Resume Pool")
    mid.metric("Decisioning", "Evidence Scorecards")
    right.metric("Outputs", "Shortlist Reports")
    st.info(
        "Upload a candidate pool and job description to generate ranked scorecards, critical gap analysis, shortlist recommendations, and tailored interview questions."
    )


def render_upload() -> None:
    st.subheader("Candidate Intake")
    resumes = st.file_uploader(
        "Candidate resumes",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
    )
    jd_text = st.text_area("Paste job description", height=220)
    jd_upload = st.file_uploader("Or upload job description", type=["txt", "pdf", "docx", "md"])
    if st.button("Generate Hiring Intelligence", type="primary", use_container_width=True):
        with st.spinner("Parsing evidence, applying role-aware scoring, and preparing recruiter outputs..."):
            process_inputs(resumes, jd_text, jd_upload)
    for error in st.session_state.errors:
        st.warning(error)


def render_dashboard() -> None:
    df = st.session_state.ranking_df
    profiles = st.session_state.profiles
    if df.empty:
        st.info("Process a candidate pool first to view the hiring intelligence dashboard.")
        return
    metrics = candidate_pool_metrics(profiles, df)
    a, b, c, d = st.columns(4)
    a.metric("Candidates Screened", metrics["num_resumes"])
    b.metric("Shortlist-Ready", metrics["num_shortlisted"])
    c.metric("Average Fit Score", metrics["average_score"])
    d.metric("Score Spread", metrics["score_spread"])

    filter_status = st.multiselect(
        "Filter by recommendation",
        sorted(df["shortlist_status"].unique()),
        default=list(sorted(df["shortlist_status"].unique())),
    )
    sort_by = st.selectbox(
        "Prioritize candidates by",
        ["score", "required_match_score", "experience_relevance", "project_relevance", "missing_critical_count"],
    )
    view_df = df[df["shortlist_status"].isin(filter_status)].sort_values(
        sort_by,
        ascending=(sort_by == "missing_critical_count"),
    )

    left, right = st.columns([2, 1])
    with left:
        st.dataframe(
            view_df[
                [
                    "rank",
                    "candidate_name",
                    "score",
                    "shortlist_status",
                    "required_match_score",
                    "preferred_match_score",
                    "project_relevance",
                    "experience_relevance",
                    "missing_critical_count",
                    "top_matches",
                    "missing_critical_requirements",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
    with right:
        st.bar_chart(df.set_index("candidate_name")["score"])
        st.write("Recommendation Funnel")
        st.bar_chart(pd.Series(metrics["shortlist_counts"]))

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download Hiring Intelligence CSV", csv, "ranked_candidates.csv", "text/csv")


def render_candidate_detail() -> None:
    profiles = st.session_state.profiles
    jd = st.session_state.jd
    if not profiles or jd is None:
        st.info("Process a candidate pool first to review individual scorecards.")
        return
    names = [profile.candidate_name for profile in profiles]
    selected = st.selectbox("Select candidate", names)
    candidate = next(profile for profile in profiles if profile.candidate_name == selected)
    score = score_candidate(
        candidate,
        jd,
        st.session_state.weights,
        st.session_state.shortlist_threshold,
        st.session_state.maybe_threshold,
    )

    left, right = st.columns([1, 1])
    with left:
        st.metric("Overall Fit Score", score.final_score)
        st.metric("Recommendation", {"Yes": "Shortlist", "Maybe": "Secondary Review", "No": "Do Not Shortlist"}.get(score.shortlist_status, score.shortlist_status))
        st.metric("Role Profile", score.role_family.replace("_", " ").title())
        st.write("Contact")
        st.write({"email": candidate.email, "phone": candidate.phone, "linkedin": candidate.linkedin_url, "github": candidate.github_url})
        st.write("Detected Skills")
        st.write(", ".join(candidate.skills) or "No skills detected from taxonomy.")
    with right:
        st.write("Verified Match Signals")
        st.success(", ".join(score.top_matching_skills) or "No direct matches.")
        st.write("Critical Gap Review")
        st.warning(", ".join(score.missing_critical_requirements) or "No critical required gaps.")
        st.write("Highest-Confidence Evidence")
        for item in score.strongest_evidence or ["No high-strength implementation evidence detected."]:
            st.write(f"- {item}")
        st.write("Recruiter Summary")
        st.markdown(candidate_explanation(candidate, score, jd))

    st.write("Scorecard Breakdown")
    breakdown = pd.DataFrame(
        [{"component": key.replace("_", " ").title(), "points": value} for key, value in score.component_scores.items()]
    )
    st.dataframe(breakdown, hide_index=True, use_container_width=True)

    with st.expander("Parsed Profile Details", expanded=False):
        st.write("Education", candidate.education)
        st.write("Projects", candidate.projects)
        st.write("Certifications", candidate.certifications)
        st.text_area("Work Experience Extract", candidate.work_experience, height=180)

    use_llm = st.toggle("Use LLM for interview planning if API key is configured", value=False)
    questions = generate_interview_questions(candidate, jd, score.missing_skills, use_llm=use_llm)
    st.write("Structured Interview Plan")
    tabs = st.tabs(["Technical", "Behavioral", "Role-Specific", "Skill Gaps"])
    for tab, key in zip(tabs, ["technical", "behavioral", "role_specific", "skill_gap_probing"]):
        with tab:
            for question in questions.get(key, []):
                st.write(f"- {question}")


def render_insights() -> None:
    df = st.session_state.ranking_df
    profiles = st.session_state.profiles
    if df.empty:
        st.info("Process a candidate pool first to view recruiter insights.")
        return
    metrics = candidate_pool_metrics(profiles, df)
    st.subheader("Hiring Intelligence Brief")
    st.write(recruiter_summary(st.session_state.ranking_records))
    left, right = st.columns(2)
    with left:
        st.write("Most Common Candidate Signals")
        st.dataframe(pd.DataFrame(metrics["top_skills"], columns=["skill", "count"]), hide_index=True)
    with right:
        st.write("Most Common Critical Gaps")
        st.dataframe(pd.DataFrame(metrics["missing_skills"], columns=["skill", "count"]), hide_index=True)
    st.write("Recommended Recruiting Action")
    if metrics["num_shortlisted"]:
        st.success("Prioritize shortlist-ready candidates first, then use gap-focused screens for secondary-review candidates.")
    else:
        st.warning("No candidate cleared the shortlist bar. Revisit must-have criteria, expand sourcing channels, or review whether the JD is too narrow.")


def render_settings() -> None:
    st.subheader("Scoring Settings")
    st.session_state.shortlist_threshold = st.slider("Shortlist threshold", 50, 95, int(st.session_state.shortlist_threshold))
    st.session_state.maybe_threshold = st.slider("Maybe threshold", 30, 80, int(st.session_state.maybe_threshold))
    st.write("Component Weights")
    updated = {}
    for key, value in st.session_state.weights.items():
        max_value = 20.0 if key != "max_penalty" else 25.0
        updated[key] = st.slider(key.replace("_", " ").title(), 0.0, max_value, float(value), 0.5)
    st.session_state.weights = updated
    st.caption(f"Sentence model: {CONFIG.semantic_model_name}. If unavailable, scoring falls back to TF-IDF similarity.")


def main() -> None:
    ensure_directories()
    init_state()
    if should_warn_about_python():
        st.warning(python_compatibility_warning())
    render_overview()
    tabs = st.tabs(["Upload", "Ranking Dashboard", "Candidate Detail", "Recruiter Insights", "Settings"])
    with tabs[0]:
        render_upload()
    with tabs[1]:
        render_dashboard()
    with tabs[2]:
        render_candidate_detail()
    with tabs[3]:
        render_insights()
    with tabs[4]:
        render_settings()


if __name__ == "__main__":
    main()
