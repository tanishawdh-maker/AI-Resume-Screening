"""Recruiter analytics and chart generation."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .config import PLOTS_DIR
from .schemas import CandidateProfile


def candidate_pool_metrics(profiles: list[CandidateProfile], ranking_df: pd.DataFrame) -> dict:
    """Calculate dashboard metrics for the candidate pool."""

    scores = ranking_df["score"] if not ranking_df.empty else pd.Series(dtype=float)
    skill_counter = Counter(skill for profile in profiles for skill in profile.skills)
    missing_counter = Counter()
    missing_col = "missing_critical_requirements" if "missing_critical_requirements" in ranking_df else "missing_skills"
    if not ranking_df.empty and missing_col in ranking_df:
        for value in ranking_df[missing_col].fillna(""):
            missing_counter.update([item.strip() for item in value.split(",") if item.strip()])
    education_counter = Counter(
        (profile.degree or "Not detected").split(",")[0][:40] for profile in profiles
    )
    return {
        "num_resumes": len(profiles),
        "num_shortlisted": int((ranking_df["shortlist_status"] == "Yes").sum()) if not ranking_df.empty else 0,
        "average_score": round(float(scores.mean()), 2) if len(scores) else 0.0,
        "top_skills": skill_counter.most_common(12),
        "missing_skills": missing_counter.most_common(12),
        "education_distribution": education_counter.most_common(10),
        "shortlist_counts": ranking_df["shortlist_status"].value_counts().to_dict()
        if not ranking_df.empty
        else {},
        "score_spread": round(float(scores.max() - scores.min()), 2) if len(scores) else 0.0,
        "avg_required_match": round(float(ranking_df["required_match_score"].mean()), 2)
        if not ranking_df.empty and "required_match_score" in ranking_df
        else 0.0,
    }


def save_score_distribution(ranking_df: pd.DataFrame, output_dir: Path = PLOTS_DIR) -> Path | None:
    """Save a histogram of candidate scores."""

    if ranking_df.empty:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "score_distribution.png"
    plt.figure(figsize=(8, 4))
    plt.hist(ranking_df["score"], bins=8, color="#2454A6", edgecolor="white")
    plt.title("Candidate Score Distribution")
    plt.xlabel("Score")
    plt.ylabel("Candidates")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def save_shortlist_funnel(ranking_df: pd.DataFrame, output_dir: Path = PLOTS_DIR) -> Path | None:
    """Save a bar chart of shortlist status counts."""

    if ranking_df.empty:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "shortlist_funnel.png"
    counts = ranking_df["shortlist_status"].value_counts().reindex(["Yes", "Maybe", "No"]).fillna(0)
    plt.figure(figsize=(6, 4))
    counts.plot(kind="bar", color=["#1F7A4D", "#C4891F", "#B23A48"])
    plt.title("Shortlist Funnel")
    plt.xlabel("Status")
    plt.ylabel("Candidates")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path
