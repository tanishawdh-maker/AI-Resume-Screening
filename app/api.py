"""Minimal FastAPI layer for production-style access to parsing and scoring."""

from __future__ import annotations

import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from src.config import ensure_directories
from src.database import init_db
from src.environment import python_compatibility_warning, should_warn_about_python
from src.jd_parser import parse_job_description
from src.parsers import parse_resume_file
from src.ranking import rank_candidates
from src.schemas import CandidateProfile, JobDescription


app = FastAPI(title="AI Resume Screening + Hiring Intelligence API")


class JDRequest(BaseModel):
    text: str


class ScoreRequest(BaseModel):
    candidates: list[CandidateProfile]
    job_description: JobDescription


@app.on_event("startup")
def startup() -> None:
    ensure_directories()
    init_db()


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "resume-screening-api",
        "python_warning": python_compatibility_warning() if should_warn_about_python() else None,
    }


@app.post("/parse_resume")
async def parse_resume(file: UploadFile = File(...)) -> dict:
    suffix = Path(file.filename or "").suffix
    if suffix.lower() not in {".pdf", ".txt", ".docx"}:
        raise HTTPException(status_code=400, detail="Supported resume formats: PDF, TXT, DOCX.")
    try:
        with NamedTemporaryFile(delete=False, suffix=suffix) as temp:
            temp.write(await file.read())
            temp_path = Path(temp.name)
        profile = parse_resume_file(temp_path)
        profile.filename = file.filename or profile.filename
        return profile.model_dump()
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        if "temp_path" in locals() and temp_path.exists():
            temp_path.unlink(missing_ok=True)


@app.post("/parse_jd")
def parse_jd(request: JDRequest) -> dict:
    if len(request.text.strip()) < 30:
        raise HTTPException(status_code=400, detail="Job description text is too short.")
    return parse_job_description(request.text).model_dump()


@app.post("/score_candidates")
def score_candidates(request: ScoreRequest) -> dict:
    records, _ = rank_candidates(request.candidates, request.job_description)
    return {"rankings": records}
