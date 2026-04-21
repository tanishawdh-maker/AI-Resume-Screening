"""Interview question generation with optional LLM and deterministic fallback."""

from __future__ import annotations

import os

from .schemas import CandidateProfile, JobDescription


def fallback_questions(candidate: CandidateProfile, jd: JobDescription, missing_skills: list[str]) -> dict[str, list[str]]:
    """Generate deterministic questions based on extracted skills and gaps."""

    matched = [skill for skill in candidate.skills if skill in jd.required_skills][:4]
    focus_skills = matched or jd.required_skills[:4] or candidate.skills[:4] or ["the role's core tools"]
    gaps = missing_skills[:4] or jd.preferred_skills[:4] or ["production readiness"]
    project = candidate.projects[0] if candidate.projects else "one of your analytics or AI projects"
    return {
        "technical": [
            f"Walk me through how you used {skill} in a real project and how you validated the result."
            for skill in focus_skills[:4]
        ],
        "behavioral": [
            "Tell me about a time you had to explain a technical result to a non-technical stakeholder.",
            "Describe a project where requirements changed. How did you adjust your analysis or model?",
            "How do you prioritize accuracy, speed, and explainability when building analytics solutions?",
        ],
        "role_specific": [
            f"How would you approach the first 30 days in this {jd.job_title} role?",
            f"Using {project}, explain how you would translate insights into a business recommendation.",
            "What metrics would you track to evaluate whether this hiring or analytics solution is working?",
        ],
        "skill_gap_probing": [
            f"The resume does not clearly show {gap}. How would you ramp up or demonstrate this skill?"
            for gap in gaps[:4]
        ],
    }


def llm_questions(candidate: CandidateProfile, jd: JobDescription, missing_skills: list[str]) -> dict[str, list[str]] | None:
    """Use an OpenAI-compatible API if configured; otherwise return None."""

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        prompt = (
            "Create concise interview questions as JSON with keys technical, behavioral, "
            "role_specific, skill_gap_probing. "
            f"Candidate skills: {candidate.skills}. Missing skills: {missing_skills}. "
            f"Job description: {jd.raw_text[:2500]}. Resume: {candidate.raw_text[:2500]}"
        )
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        import json

        return json.loads(response.choices[0].message.content or "{}")
    except Exception:
        return None


def generate_interview_questions(
    candidate: CandidateProfile,
    jd: JobDescription,
    missing_skills: list[str],
    use_llm: bool = False,
) -> dict[str, list[str]]:
    """Generate interview questions with a reliable local fallback."""

    if use_llm:
        generated = llm_questions(candidate, jd, missing_skills)
        if generated:
            return generated
    return fallback_questions(candidate, jd, missing_skills)

