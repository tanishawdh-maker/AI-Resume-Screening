"""Output artifact writers for processed profiles, rankings, and reports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import PROCESSED_DIR, RANKED_RESULTS_DIR, REPORTS_DIR
from .utils import now_id, write_json


def save_candidate_profiles(profiles: list, filename: str | None = None) -> Path:
    """Save parsed candidate profiles as JSON."""

    filename = filename or f"{now_id('parsed_candidate_profiles')}.json"
    path = PROCESSED_DIR / filename
    write_json(path, [profile.model_dump() for profile in profiles])
    return path


def save_ranked_results(df: pd.DataFrame, filename: str | None = None) -> Path:
    """Save ranked candidate table as CSV."""

    filename = filename or f"{now_id('ranked_candidates')}.csv"
    path = RANKED_RESULTS_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def save_shortlist_report(df: pd.DataFrame, filename: str | None = None) -> Path:
    """Save shortlist-only report as CSV."""

    filename = filename or f"{now_id('shortlist_report')}.csv"
    path = REPORTS_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    df[df["shortlist_status"].isin(["Yes", "Maybe"])].to_csv(path, index=False)
    return path


def save_recruiter_summary(summary: str, filename: str | None = None) -> Path:
    """Save a text recruiter summary report."""

    filename = filename or f"{now_id('recruiter_summary')}.txt"
    path = REPORTS_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(summary, encoding="utf-8")
    return path

