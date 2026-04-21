"""Human-readable recruiter explanations."""

from __future__ import annotations

from .schemas import CandidateProfile, CandidateScore, JobDescription


def candidate_explanation(candidate: CandidateProfile, score: CandidateScore, jd: JobDescription) -> str:
    """Create a polished recruiter-facing scorecard narrative."""

    recommendation = {
        "Yes": "Recommended for shortlist",
        "Maybe": "Recommended for secondary review",
        "No": "Not recommended for shortlist",
    }.get(score.shortlist_status, score.shortlist_status)
    risk_text = ", ".join(score.missing_critical_requirements[:4]) or "No critical required gaps detected"
    evidence_text = "; ".join(score.strongest_evidence[:2]) or "No high-confidence implementation evidence detected"
    lines = [
        f"Decision: {recommendation} for {jd.job_title} with a fit score of {score.final_score}/100.",
        f"Fit signal: required-match contribution is {score.required_match_score:.1f} points; preferred-match contribution is {score.preferred_match_score:.1f} points.",
        f"Evidence quality: project relevance {score.project_relevance:.2f}, experience relevance {score.experience_relevance:.2f}, and implementation depth {score.evidence_depth:.2f}.",
        f"Standout evidence: {evidence_text}.",
        f"Risk areas: {risk_text}.",
        f"Recruiter follow-up: validate {', '.join((score.missing_critical_requirements or score.missing_preferred_skills or jd.domain_keywords)[:3])}.",
    ]
    return "\n".join(f"- {line}" for line in lines)


def recruiter_summary(ranked_records: list[dict]) -> str:
    """Summarize the candidate pool for a hiring stakeholder."""

    if not ranked_records:
        return "No candidates were processed."
    top = ranked_records[:3]
    yes_count = sum(1 for row in ranked_records if row["shortlist_status"] == "Yes")
    maybe_count = sum(1 for row in ranked_records if row["shortlist_status"] == "Maybe")
    names = ", ".join(row["candidate_name"] for row in top)
    spread = max(row["score"] for row in ranked_records) - min(row["score"] for row in ranked_records)
    return (
        f"Talent pool review complete: {len(ranked_records)} candidates screened against the role. "
        f"{yes_count} candidates meet the shortlist bar and {maybe_count} merit secondary review. "
        f"Current front-runners: {names}. Score spread is {spread:.1f} points, indicating "
        "how clearly the engine separated stronger evidence from weaker or incomplete profiles."
    )
