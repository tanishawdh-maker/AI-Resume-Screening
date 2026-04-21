"""Skill taxonomy loading and skill extraction."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from .config import SKILL_TAXONOMY_PATH
from .text_cleaning import simple_tokens
from .utils import read_json


DEFAULT_SKILLS = [
    "python",
    "sql",
    "excel",
    "tableau",
    "power bi",
    "machine learning",
    "deep learning",
    "nlp",
    "natural language processing",
    "pandas",
    "numpy",
    "scikit-learn",
    "tensorflow",
    "pytorch",
    "fastapi",
    "streamlit",
    "statistics",
    "a/b testing",
    "product analytics",
    "business analysis",
    "data visualization",
    "etl",
    "aws",
    "azure",
    "git",
    "github",
    "spark",
    "airflow",
    "llm",
    "prompt engineering",
    "resume screening",
    "api",
    "rest api",
    "flask",
    "docker",
    "kubernetes",
    "rag",
    "vector database",
    "model serving",
    "feature engineering",
    "evaluation metrics",
    "requirements gathering",
    "stakeholder management",
    "process improvement",
    "jira",
]


SKILL_ALIASES = {
    "js": "javascript",
    "py": "python",
    "postgres": "postgresql",
    "postgresql": "sql",
    "ms excel": "excel",
    "powerbi": "power bi",
    "bi": "business intelligence",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "natural language processing": "nlp",
    "large language model": "llm",
    "large language models": "llm",
    "retrieval augmented generation": "rag",
    "vector db": "vector database",
    "vector databases": "vector database",
    "rest apis": "rest api",
    "apis": "api",
    "a/b tests": "a/b testing",
    "ab testing": "a/b testing",
    "stakeholders": "stakeholder management",
    "requirements": "requirements gathering",
}


ROLE_TOOL_TERMS = [
    "python",
    "sql",
    "excel",
    "tableau",
    "power bi",
    "pandas",
    "numpy",
    "scikit-learn",
    "tensorflow",
    "pytorch",
    "fastapi",
    "streamlit",
    "flask",
    "docker",
    "kubernetes",
    "aws",
    "azure",
    "gcp",
    "spark",
    "airflow",
    "jira",
    "github",
    "git",
    "rag",
    "llm",
    "vector database",
    "api",
    "rest api",
]


def normalize_skill(skill: str) -> str:
    """Normalize skill aliases so repeated wording does not inflate scores."""

    cleaned = re.sub(r"\s+", " ", skill.lower().strip())
    cleaned = cleaned.strip(".,;:()[]")
    return SKILL_ALIASES.get(cleaned, cleaned)


def load_skill_taxonomy(path: Path = SKILL_TAXONOMY_PATH) -> list[str]:
    """Load a normalized list of skills from JSON, falling back to defaults."""

    payload = read_json(path, default={})
    skills: list[str] = []
    if isinstance(payload, dict):
        for values in payload.values():
            if isinstance(values, list):
                skills.extend(values)
    elif isinstance(payload, list):
        skills = payload
    normalized = {normalize_skill(skill) for skill in (skills or [])}
    normalized.update(normalize_skill(skill) for skill in DEFAULT_SKILLS)
    normalized.update(SKILL_ALIASES.values())
    normalized.update(ROLE_TOOL_TERMS)
    return sorted(normalized)


def extract_skills(text: str, taxonomy: list[str] | None = None) -> list[str]:
    """Extract known skills from text using phrase-aware matching."""

    taxonomy = taxonomy or load_skill_taxonomy()
    lower_text = f" {text.lower()} "
    found: set[str] = set()
    for skill in taxonomy:
        canonical = normalize_skill(skill)
        pattern = r"(?<![a-z0-9+#.-])" + re.escape(skill.lower()) + r"(?![a-z0-9+#.-])"
        if re.search(pattern, lower_text):
            found.add(canonical)
    return sorted(found)


def extract_tools_platforms(text: str) -> list[str]:
    """Extract concrete tools, platforms, and languages from text."""

    return extract_skills(text, ROLE_TOOL_TERMS)


def extract_keywords(text: str, top_n: int = 20) -> list[str]:
    """Extract frequent non-trivial keywords for explainability and analytics."""

    stopwords = {
        "and",
        "the",
        "with",
        "for",
        "from",
        "that",
        "this",
        "will",
        "you",
        "are",
        "our",
        "your",
        "using",
        "data",
        "role",
        "team",
    }
    tokens = [token for token in simple_tokens(text) if len(token) > 2 and token not in stopwords]
    return [word for word, _ in Counter(tokens).most_common(top_n)]
