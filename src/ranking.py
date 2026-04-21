"""Ranking helpers for candidate pools."""

from __future__ import annotations

import pandas as pd

from .schemas import CandidateProfile, JobDescription
from .scoring import score_candidate


def rank_candidates(
    candidates: list[CandidateProfile],
    jd: JobDescription,
    weights: dict[str, float] | None = None,
    shortlist_threshold: float | None = None,
    maybe_threshold: float | None = None,
) -> tuple[list[dict], pd.DataFrame]:
    """Score, sort, and return ranking records plus a DataFrame."""

    records = []
    for candidate in candidates:
        score = score_candidate(candidate, jd, weights, shortlist_threshold, maybe_threshold)
        records.append(
            {
                "candidate_name": candidate.candidate_name,
                "email": candidate.email,
                "filename": candidate.filename,
                "score": score.final_score,
                "shortlist_status": score.shortlist_status,
                "role_family": score.role_family,
                "required_match_score": score.required_match_score,
                "preferred_match_score": score.preferred_match_score,
                "project_relevance": score.project_relevance,
                "experience_relevance": score.experience_relevance,
                "evidence_depth": score.evidence_depth,
                "impact_strength": score.impact_strength,
                "penalty_points": score.penalty_points,
                "missing_critical_count": len(score.missing_critical_requirements),
                "top_matches": ", ".join(score.top_matching_skills),
                "missing_skills": ", ".join(score.missing_skills),
                "missing_critical_requirements": ", ".join(score.missing_critical_requirements),
                "missing_preferred_skills": ", ".join(score.missing_preferred_skills),
                "strongest_evidence": " | ".join(score.strongest_evidence),
                "semantic_similarity": score.semantic_similarity,
                "exact_skill_match_percentage": score.exact_skill_match_percentage,
                "explanation": " ".join(score.explanation),
            }
        )
    records = sorted(
        records,
        key=lambda item: (
            -item["score"],
            -item["required_match_score"],
            -item["experience_relevance"],
            -item["project_relevance"],
            -item["semantic_similarity"],
            item["missing_critical_count"],
            item["candidate_name"],
        ),
    )
    for index, record in enumerate(records, start=1):
        record["rank"] = index
    columns = [
        "rank",
        "candidate_name",
        "email",
        "score",
        "shortlist_status",
        "role_family",
        "required_match_score",
        "preferred_match_score",
        "project_relevance",
        "experience_relevance",
        "evidence_depth",
        "impact_strength",
        "penalty_points",
        "missing_critical_count",
        "top_matches",
        "missing_skills",
        "missing_critical_requirements",
        "missing_preferred_skills",
        "strongest_evidence",
        "semantic_similarity",
        "exact_skill_match_percentage",
        "filename",
        "explanation",
    ]
    return records, pd.DataFrame(records, columns=columns)
