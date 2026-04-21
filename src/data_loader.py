"""Convenience loaders for demo data and uploaded files."""

from __future__ import annotations

from pathlib import Path

from .jd_parser import parse_job_description
from .parsers import parse_resume_file
from .schemas import CandidateProfile, JobDescription


def load_resumes_from_folder(folder: Path) -> tuple[list[CandidateProfile], list[str]]:
    """Parse all supported resumes in a folder and return errors separately."""

    profiles: list[CandidateProfile] = []
    errors: list[str] = []
    for path in sorted(folder.glob("*")):
        if path.suffix.lower() not in {".pdf", ".txt", ".docx"}:
            continue
        try:
            profiles.append(parse_resume_file(path))
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
    return profiles, errors


def load_job_description(path: Path) -> JobDescription:
    """Load a text-like job description file."""

    if path.suffix.lower() in {".txt", ".md"}:
        return parse_job_description(path.read_text(encoding="utf-8", errors="ignore"))
    from .parsers import extract_text_from_file

    return parse_job_description(extract_text_from_file(path))

