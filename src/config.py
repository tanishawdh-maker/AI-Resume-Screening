"""Central configuration for paths, scoring weights, and optional LLM settings."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT_DIR / ".env")
except Exception:
    pass
DATA_DIR = ROOT_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
RESUME_UPLOAD_DIR = UPLOAD_DIR / "resumes"
JOB_UPLOAD_DIR = UPLOAD_DIR / "jobs"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample_data"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
RANKED_RESULTS_DIR = OUTPUTS_DIR / "ranked_results"
PLOTS_DIR = OUTPUTS_DIR / "plots"
DATABASE_PATH = DATA_DIR / "hiring_intelligence.db"
SKILL_TAXONOMY_PATH = MODELS_DIR / "skill_taxonomy.json"


BASE_SCORING_WEIGHTS = {
    "required_match": 20,
    "preferred_match": 10,
    "project_relevance": 15,
    "experience_relevance": 15,
    "education_alignment": 10,
    "evidence_depth": 10,
    "impact_strength": 5,
    "semantic_alignment": 10,
    "bonus": 10,
    "max_penalty": 15,
}


ROLE_PROFILES = {
    "software_engineering": {
        "keywords": ["software", "backend", "frontend", "full stack", "developer", "engineer"],
        "core_terms": ["api", "debug", "deploy", "architecture", "system design", "database", "testing"],
        "weights": {**BASE_SCORING_WEIGHTS, "project_relevance": 18, "experience_relevance": 17, "evidence_depth": 12, "education_alignment": 6},
    },
    "data_science": {
        "keywords": ["data scientist", "machine learning", "modeling", "experiment", "predictive"],
        "core_terms": ["feature engineering", "model", "evaluation", "classification", "regression", "experiment"],
        "weights": {**BASE_SCORING_WEIGHTS, "project_relevance": 17, "semantic_alignment": 12, "evidence_depth": 12, "education_alignment": 9},
    },
    "data_analyst": {
        "keywords": ["data analyst", "analytics", "reporting", "dashboard", "bi analyst"],
        "core_terms": ["sql", "dashboard", "excel", "tableau", "power bi", "kpi", "reporting"],
        "weights": {**BASE_SCORING_WEIGHTS, "required_match": 22, "preferred_match": 9, "experience_relevance": 16, "education_alignment": 7},
    },
    "business_analyst": {
        "keywords": ["business analyst", "requirements", "process", "stakeholder", "systems analyst"],
        "core_terms": ["requirements", "stakeholder", "process improvement", "documentation", "kpi", "workflow"],
        "weights": {**BASE_SCORING_WEIGHTS, "experience_relevance": 18, "project_relevance": 11, "semantic_alignment": 12, "education_alignment": 7},
    },
    "ai_engineer": {
        "keywords": ["ai engineer", "applied ai", "llm", "rag", "ml engineer", "machine learning engineer"],
        "core_terms": ["llm", "rag", "vector", "inference", "model serving", "fastapi", "deployment", "pipeline"],
        "weights": {**BASE_SCORING_WEIGHTS, "required_match": 22, "project_relevance": 18, "experience_relevance": 16, "evidence_depth": 13, "education_alignment": 6},
    },
    "generic_fallback": {
        "keywords": [],
        "core_terms": [],
        "weights": BASE_SCORING_WEIGHTS,
    },
}


@dataclass
class AppConfig:
    """Runtime settings shared by the Streamlit app, API, and scripts."""

    shortlist_threshold: float = float(os.getenv("SHORTLIST_THRESHOLD", "72"))
    maybe_threshold: float = float(os.getenv("MAYBE_THRESHOLD", "55"))
    semantic_model_name: str = os.getenv(
        "SENTENCE_TRANSFORMER_MODEL", "all-MiniLM-L6-v2"
    )
    use_sentence_transformers: bool = os.getenv("USE_SENTENCE_TRANSFORMERS", "false").lower() == "true"
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    scoring_weights: dict[str, float] = field(
        default_factory=lambda: BASE_SCORING_WEIGHTS.copy()
    )
    role_profiles: dict[str, dict] = field(default_factory=lambda: ROLE_PROFILES.copy())


def ensure_directories() -> None:
    """Create all folders required for local operation."""

    for path in [
        DATA_DIR,
        RESUME_UPLOAD_DIR,
        JOB_UPLOAD_DIR,
        PROCESSED_DIR,
        SAMPLE_DATA_DIR,
        MODELS_DIR,
        MODELS_DIR / "artifacts",
        REPORTS_DIR,
        RANKED_RESULTS_DIR,
        PLOTS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


CONFIG = AppConfig()
