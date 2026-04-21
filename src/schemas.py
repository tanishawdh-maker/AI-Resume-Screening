"""Pydantic models for parsed documents and scoring results."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CandidateProfile(BaseModel):
    filename: str
    candidate_name: str = "Unknown Candidate"
    email: str | None = None
    phone: str | None = None
    linkedin_url: str | None = None
    github_url: str | None = None
    education: list[str] = Field(default_factory=list)
    degree: str | None = None
    universities: list[str] = Field(default_factory=list)
    graduation_year: str | None = None
    skills: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    project_bullets: list[str] = Field(default_factory=list)
    experience_bullets: list[str] = Field(default_factory=list)
    work_experience: str = ""
    years_experience: float = 0.0
    tools_platforms: list[str] = Field(default_factory=list)
    quantified_achievements: list[str] = Field(default_factory=list)
    action_verbs: list[str] = Field(default_factory=list)
    publications: list[str] = Field(default_factory=list)
    strongest_evidence: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    raw_text: str = ""


class JobDescription(BaseModel):
    job_title: str = "Target Role"
    raw_text: str
    role_family: str = "generic_fallback"
    seniority_level: str = "unspecified"
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    bonus_skills: list[str] = Field(default_factory=list)
    tools_platforms: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    qualifications: list[str] = Field(default_factory=list)
    education_requirements: list[str] = Field(default_factory=list)
    years_experience: float = 0.0
    action_expectations: list[str] = Field(default_factory=list)
    critical_requirements: list[str] = Field(default_factory=list)
    domain_keywords: list[str] = Field(default_factory=list)


class CandidateScore(BaseModel):
    candidate_name: str
    email: str | None = None
    final_score: float
    shortlist_status: str
    top_matching_skills: list[str]
    missing_skills: list[str]
    missing_critical_requirements: list[str] = Field(default_factory=list)
    missing_preferred_skills: list[str] = Field(default_factory=list)
    strongest_evidence: list[str] = Field(default_factory=list)
    semantic_similarity: float
    exact_skill_match_percentage: float
    required_match_score: float = 0.0
    preferred_match_score: float = 0.0
    education_alignment: float
    experience_alignment: float
    experience_relevance: float = 0.0
    project_relevance: float
    evidence_depth: float = 0.0
    impact_strength: float = 0.0
    penalty_points: float = 0.0
    bonus_signals: float
    component_scores: dict[str, float] = Field(default_factory=dict)
    role_family: str = "generic_fallback"
    explanation: list[str]
