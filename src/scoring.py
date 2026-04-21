"""Role-aware candidate scoring with evidence strength and penalties."""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import CONFIG, ROLE_PROFILES
from .jd_parser import ACTION_VERBS
from .schemas import CandidateProfile, CandidateScore, JobDescription
from .skills import normalize_skill


TECHNICAL_CONTEXT_TERMS = [
    "pipeline",
    "dashboard",
    "model",
    "api",
    "system",
    "automation",
    "database",
    "deployment",
    "production",
    "architecture",
    "feature",
    "experiment",
    "stakeholder",
    "requirements",
    "kpi",
    "reporting",
    "analysis",
]


EVIDENCE_LABELS = {
    1: "listed skill",
    2: "resume evidence",
    3: "hands-on implementation evidence",
    4: "quantified implementation evidence",
}

DISPLAY_NAMES = {
    "api": "API",
    "rest api": "REST API",
    "fastapi": "FastAPI",
    "llm": "LLM",
    "rag": "RAG",
    "sql": "SQL",
    "aws": "AWS",
    "gcp": "GCP",
    "kpi": "KPI",
    "nlp": "NLP",
    "etl": "ETL",
    "a/b testing": "A/B testing",
    "power bi": "Power BI",
    "scikit-learn": "scikit-learn",
    "github": "GitHub",
    "streamlit": "Streamlit",
    "python": "Python",
    "docker": "Docker",
    "tableau": "Tableau",
    "excel": "Excel",
}


@lru_cache(maxsize=1)
def _load_sentence_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(model_name)
    except Exception:
        return None


def semantic_similarity(text_a: str, text_b: str) -> float:
    """Return semantic similarity using sentence-transformers with TF-IDF fallback."""

    if not text_a.strip() or not text_b.strip():
        return 0.0
    if CONFIG.use_sentence_transformers:
        model = _load_sentence_model(CONFIG.semantic_model_name)
        if model is not None:
            vectors = model.encode([text_a, text_b], normalize_embeddings=True)
            return max(0.0, float(np.dot(vectors[0], vectors[1])))
    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform([text_a, text_b])
        return float(cosine_similarity(matrix[0], matrix[1])[0][0])
    except ValueError:
        return 0.0


def _norm_set(values: list[str]) -> set[str]:
    return {normalize_skill(value) for value in values if value}


def skill_match(candidate_skills: list[str], required_skills: list[str]) -> tuple[float, list[str], list[str]]:
    """Calculate exact normalized overlap against required skills."""

    required = _norm_set(required_skills)
    candidate = _norm_set(candidate_skills)
    if not required:
        return 1.0, sorted(candidate), []
    matched = sorted(required & candidate)
    missing = sorted(required - candidate)
    return len(matched) / len(required), matched, missing


def _candidate_evidence_text(candidate: CandidateProfile) -> str:
    return "\n".join(
        candidate.experience_bullets
        + candidate.project_bullets
        + candidate.projects
        + [candidate.work_experience, candidate.raw_text]
    )


def _skill_evidence_tier(skill: str, candidate: CandidateProfile) -> tuple[int, str | None]:
    """Return evidence tier 0-4 and the strongest supporting bullet."""

    skill = normalize_skill(skill)
    skills_list_text = " ".join(candidate.skills).lower()
    bullets = candidate.experience_bullets + candidate.project_bullets
    all_evidence = bullets or [candidate.raw_text]
    best_tier = 1 if skill in skills_list_text else 0
    best_text = None
    for bullet in all_evidence:
        lower = bullet.lower()
        if skill not in lower:
            continue
        tier = 2
        has_action = any(re.search(rf"\b{re.escape(verb)}\w*\b", lower) for verb in ACTION_VERBS)
        has_context = any(term in lower for term in TECHNICAL_CONTEXT_TERMS)
        has_metric = bool(re.search(r"\b\d+(?:\.\d+)?\s*(?:%|percent|k\+?|m\+?|records?|users?|hours?|days?|revenue|cost|time)\b|\$\s?\d+", lower))
        if has_action and has_context:
            tier = 3
        if has_action and has_context and has_metric:
            tier = 4
        if tier > best_tier:
            best_tier = tier
            best_text = bullet
    return best_tier, best_text


def _coverage_with_evidence(candidate: CandidateProfile, skills: list[str]) -> tuple[float, list[str], list[str], dict[str, int], list[str]]:
    required = sorted(_norm_set(skills))
    if not required:
        return 1.0, [], [], {}, []
    matched: list[str] = []
    missing: list[str] = []
    tiers: dict[str, int] = {}
    evidence: list[str] = []
    score_sum = 0.0
    tier_credit = {0: 0.0, 1: 0.45, 2: 0.65, 3: 0.85, 4: 1.0}
    for skill in required:
        tier, support = _skill_evidence_tier(skill, candidate)
        tiers[skill] = tier
        score_sum += tier_credit[tier]
        if tier > 0:
            matched.append(skill)
            if support:
                evidence.append(f"{skill}: {support}")
        else:
            missing.append(skill)
    return score_sum / len(required), matched, missing, tiers, evidence[:8]


def _unique_ordered(values: list[str]) -> list[str]:
    """Deduplicate while preserving original priority order."""

    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _format_match_summary(skill: str, tier: int, evidence_items: list[str]) -> str:
    """Create recruiter-facing match text that emphasizes proof quality."""

    label = EVIDENCE_LABELS.get(tier, "detected evidence")
    display_skill = DISPLAY_NAMES.get(skill, skill.title())
    support = next((item.split(": ", 1)[1] for item in evidence_items if item.startswith(f"{skill}: ")), "")
    if support:
        return f"{display_skill} - {label}; evidence: {support[:140]}"
    return f"{display_skill} - {label}; appears in candidate profile"


def _format_gap_summary(skill: str, critical: bool = True) -> str:
    """Create recruiter-facing missing requirement text."""

    prefix = "Critical requirement" if critical else "Preferred signal"
    return f"{prefix}: {DISPLAY_NAMES.get(skill, skill.title())} not clearly evidenced"


def _shortlist_reason(score: float, req_cov: float, depth: float, penalty: float, missing: list[str]) -> str:
    """Explain the recommendation in hiring-team language."""

    if score >= CONFIG.shortlist_threshold:
        return "Shortlist because required coverage and role-relevant evidence are strong enough for recruiter review."
    if score >= CONFIG.maybe_threshold:
        if missing:
            return "Hold for secondary review because the profile has relevant evidence but unresolved critical gaps remain."
        return "Hold for secondary review because the profile is directionally aligned but evidence depth is not yet top-tier."
    if req_cov < 0.4:
        return "Do not shortlist because core required coverage is too limited for this role."
    if depth < 0.35:
        return "Do not shortlist because the resume lists relevant terms but lacks convincing hands-on evidence."
    if penalty > 0:
        return "Do not shortlist because penalty-adjusted gaps outweigh the candidate's relevant signals."
    return "Do not shortlist because the overall role fit is materially weaker than stronger candidates in the pool."


def _role_profile(jd: JobDescription) -> dict:
    return ROLE_PROFILES.get(jd.role_family, ROLE_PROFILES["generic_fallback"])


def _weighted_term_relevance(text: str, jd: JobDescription) -> float:
    terms = set(jd.required_skills + jd.preferred_skills + jd.domain_keywords + _role_profile(jd).get("core_terms", []))
    if not terms or not text.strip():
        return 0.0
    lower = text.lower()
    hits = sum(1 for term in terms if normalize_skill(term) in lower or term.lower() in lower)
    return min(1.0, hits / max(4, min(len(terms), 14)))


def project_relevance(candidate: CandidateProfile, jd: JobDescription) -> float:
    """Score role-relevant candidate project evidence."""

    project_text = "\n".join(candidate.project_bullets + candidate.projects)
    if not project_text.strip():
        return 0.0
    semantic = semantic_similarity(project_text, "\n".join(jd.responsibilities) or jd.raw_text)
    term = _weighted_term_relevance(project_text, jd)
    action = min(1.0, sum(1 for verb in candidate.action_verbs if verb in ACTION_VERBS) / 6)
    return round(0.45 * semantic + 0.40 * term + 0.15 * action, 4)


def experience_relevance(candidate: CandidateProfile, jd: JobDescription) -> float:
    """Score role-relevant work experience evidence."""

    experience_text = "\n".join(candidate.experience_bullets) or candidate.work_experience
    if not experience_text.strip():
        return 0.0
    semantic = semantic_similarity(experience_text, "\n".join(jd.responsibilities + jd.qualifications) or jd.raw_text)
    term = _weighted_term_relevance(experience_text, jd)
    years = experience_alignment(candidate, jd)
    return round(0.40 * semantic + 0.40 * term + 0.20 * years, 4)


def education_alignment(candidate: CandidateProfile, jd: JobDescription) -> float:
    """Score education alignment using explicit JD degree language."""

    candidate_text = " ".join(candidate.education + ([candidate.degree] if candidate.degree else [])).lower()
    jd_text = " ".join(jd.education_requirements).lower()
    if not jd_text:
        return 0.75 if candidate_text else 0.45
    candidate_has_grad = any(term in candidate_text for term in ["master", "m.s", "ms", "mba", "ph.d", "phd"])
    candidate_has_degree = candidate_has_grad or any(term in candidate_text for term in ["bachelor", "b.s", "bs", "degree"])
    jd_requires_grad = any(term in jd_text for term in ["master", "mba", "ph.d", "phd"])
    if jd_requires_grad:
        return 1.0 if candidate_has_grad else 0.45 if candidate_has_degree else 0.15
    return 0.9 if candidate_has_degree else 0.3


def experience_alignment(candidate: CandidateProfile, jd: JobDescription) -> float:
    """Score years of experience against explicit requirement without crushing entry-level roles."""

    if jd.years_experience <= 0:
        return min(1.0, 0.55 + candidate.years_experience / 5)
    if candidate.years_experience <= 0:
        return 0.25
    return min(1.0, candidate.years_experience / jd.years_experience)


def evidence_depth_score(candidate: CandidateProfile, jd: JobDescription, tiers: dict[str, int]) -> float:
    """Score implementation depth beyond mere keyword listing."""

    if not tiers:
        base = 0.0
    else:
        base = sum(tiers.values()) / (4 * len(tiers))
    role_terms = _role_profile(jd).get("core_terms", [])
    evidence_text = _candidate_evidence_text(candidate).lower()
    role_depth = sum(1 for term in role_terms if term in evidence_text) / max(1, min(len(role_terms), 8))
    return min(1.0, 0.70 * base + 0.30 * role_depth)


def impact_strength_score(candidate: CandidateProfile) -> float:
    """Score quantified impact and action-oriented achievements."""

    metric_score = min(1.0, len(candidate.quantified_achievements) / 4)
    action_score = min(1.0, len(candidate.action_verbs) / 8)
    return 0.65 * metric_score + 0.35 * action_score


def bonus_signals(candidate: CandidateProfile) -> float:
    """Reward differentiators while avoiding runaway score inflation."""

    points = 0.0
    points += 0.20 if candidate.github_url else 0.0
    points += 0.12 if candidate.linkedin_url else 0.0
    points += 0.15 if candidate.certifications else 0.0
    points += 0.15 if candidate.publications else 0.0
    points += 0.20 if any("deploy" in item.lower() or "production" in item.lower() for item in candidate.strongest_evidence) else 0.0
    points += 0.18 if len(candidate.project_bullets) >= 3 else 0.0
    return min(1.0, points)


def _penalties(
    jd: JobDescription,
    required_missing: list[str],
    candidate: CandidateProfile,
    required_coverage: float,
    education: float,
    experience: float,
    evidence_depth: float,
) -> tuple[float, list[str]]:
    """Apply proportional penalties for critical gaps."""

    reasons: list[str] = []
    penalty = 0.0
    if required_missing:
        penalty += min(9.0, 2.5 * len(required_missing))
        reasons.append("Missing required skills/tools: " + ", ".join(required_missing[:6]))
    if required_coverage < 0.45 and jd.required_skills:
        penalty += 3.0
        reasons.append("Low required requirement coverage.")
    if jd.years_experience > 0 and experience < 0.55:
        penalty += 2.5
        reasons.append(f"Experience appears below the {jd.years_experience:g}+ year requirement.")
    if jd.education_requirements and education < 0.4:
        penalty += 2.0
        reasons.append("Education requirement is unclear or weakly aligned.")
    if jd.role_family in {"software_engineering", "ai_engineer"} and evidence_depth < 0.35:
        penalty += 3.0
        reasons.append("Limited hands-on implementation evidence for an engineering-oriented role.")
    if jd.role_family in {"data_analyst", "business_analyst"} and not (_norm_set(candidate.skills) & {"sql", "excel", "tableau", "power bi"}):
        penalty += 3.0
        reasons.append("Analytics tooling evidence is missing or unclear.")
    return min(15.0, penalty), reasons


def _status(score: float, shortlist_threshold: float, maybe_threshold: float) -> str:
    if score >= shortlist_threshold:
        return "Yes"
    if score >= maybe_threshold:
        return "Maybe"
    return "No"


def score_candidate(
    candidate: CandidateProfile,
    jd: JobDescription,
    weights: dict[str, float] | None = None,
    shortlist_threshold: float | None = None,
    maybe_threshold: float | None = None,
) -> CandidateScore:
    """Score one candidate from 0 to 100 using role-aware evidence components."""

    profile = _role_profile(jd)
    weights = weights or profile.get("weights") or CONFIG.scoring_weights
    shortlist_threshold = CONFIG.shortlist_threshold if shortlist_threshold is None else shortlist_threshold
    maybe_threshold = CONFIG.maybe_threshold if maybe_threshold is None else maybe_threshold

    req_cov, req_matched, req_missing, req_tiers, req_evidence = _coverage_with_evidence(candidate, jd.required_skills)
    pref_cov, pref_matched, pref_missing, pref_tiers, pref_evidence = _coverage_with_evidence(candidate, jd.preferred_skills)
    semantic = semantic_similarity(candidate.raw_text, jd.raw_text)
    edu = education_alignment(candidate, jd)
    exp_align = experience_alignment(candidate, jd)
    exp_rel = experience_relevance(candidate, jd)
    proj_rel = project_relevance(candidate, jd)
    tier_map = {**pref_tiers, **req_tiers}
    depth = evidence_depth_score(candidate, jd, tier_map)
    impact = impact_strength_score(candidate)
    bonus = bonus_signals(candidate)
    penalty, penalty_reasons = _penalties(jd, req_missing, candidate, req_cov, edu, exp_align, depth)

    component_scores = {
        "required_match": req_cov * weights["required_match"],
        "preferred_match": pref_cov * weights["preferred_match"],
        "project_relevance": proj_rel * weights["project_relevance"],
        "experience_relevance": exp_rel * weights["experience_relevance"],
        "education_alignment": edu * weights["education_alignment"],
        "evidence_depth": depth * weights["evidence_depth"],
        "impact_strength": impact * weights["impact_strength"],
        "semantic_alignment": semantic * weights["semantic_alignment"],
        "bonus": bonus * weights["bonus"],
    }
    raw_score = sum(component_scores.values()) - penalty
    if req_cov < 0.3 and jd.required_skills:
        raw_score *= 0.78
    elif req_cov > 0.8 and depth > 0.65:
        raw_score *= 1.04
    if req_cov > 0.85 and depth > 0.65 and max(proj_rel, exp_rel) > 0.45:
        raw_score += 8.0
    elif req_cov > 0.7 and depth > 0.55 and max(proj_rel, exp_rel) > 0.35:
        raw_score += 4.0
    final_score = max(0.0, min(100.0, raw_score))

    strongest = _unique_ordered(req_evidence + pref_evidence + candidate.strongest_evidence)[:6]
    top_matches = [
        _format_match_summary(skill, tier_map.get(skill, 1), strongest)
        for skill in _unique_ordered(req_matched + pref_matched)
    ][:6]
    missing_critical = [_format_gap_summary(skill, critical=True) for skill in req_missing]
    missing_preferred = [_format_gap_summary(skill, critical=False) for skill in pref_missing if skill not in req_missing]
    shortlist_reason = _shortlist_reason(final_score, req_cov, depth, penalty, req_missing)

    explanation = [
        f"Screening profile: {jd.role_family.replace('_', ' ').title()} role with {jd.seniority_level} seniority cues.",
        shortlist_reason,
        f"Requirement coverage: {req_cov:.0%} required and {pref_cov:.0%} preferred, adjusted for evidence strength.",
        f"Evidence quality: project relevance {proj_rel:.2f}, experience relevance {exp_rel:.2f}, implementation depth {depth:.2f}.",
    ]
    if strongest:
        explanation.append("Standout evidence: " + strongest[0])
    if penalty_reasons:
        explanation.append("Risk flags: " + "; ".join(penalty_reasons[:3]))
    elif final_score >= 70:
        explanation.append("The profile shows role-aligned execution evidence, not only keyword presence.")
    if req_missing:
        explanation.append("Critical gaps for recruiter validation: " + ", ".join(req_missing[:6]) + ".")

    return CandidateScore(
        candidate_name=candidate.candidate_name,
        email=candidate.email,
        final_score=round(final_score, 2),
        shortlist_status=_status(final_score, shortlist_threshold, maybe_threshold),
        top_matching_skills=top_matches,
        missing_skills=_unique_ordered(missing_critical + missing_preferred),
        missing_critical_requirements=missing_critical,
        missing_preferred_skills=missing_preferred,
        strongest_evidence=strongest,
        semantic_similarity=round(semantic, 3),
        exact_skill_match_percentage=round(req_cov * 100, 2),
        required_match_score=round(component_scores["required_match"], 2),
        preferred_match_score=round(component_scores["preferred_match"], 2),
        education_alignment=round(edu, 3),
        experience_alignment=round(exp_align, 3),
        experience_relevance=round(exp_rel, 3),
        project_relevance=round(proj_rel, 3),
        evidence_depth=round(depth, 3),
        impact_strength=round(impact, 3),
        penalty_points=round(penalty, 2),
        bonus_signals=round(bonus, 3),
        component_scores={key: round(value, 2) for key, value in component_scores.items()},
        role_family=jd.role_family,
        explanation=explanation,
    )


def compare_candidates(candidate_a: CandidateProfile, candidate_b: CandidateProfile, jd: JobDescription) -> dict:
    """Compare any two candidates under the same JD using the scoring components."""

    score_a = score_candidate(candidate_a, jd)
    score_b = score_candidate(candidate_b, jd)
    winner_score = score_a if score_a.final_score >= score_b.final_score else score_b
    runner_up = score_b if winner_score is score_a else score_a
    winner = winner_score.candidate_name
    score_delta = abs(score_a.final_score - score_b.final_score)
    return {
        "winner": winner,
        "candidate_a": score_a.model_dump(),
        "candidate_b": score_b.model_dump(),
        "comparison_summary": [
            f"{winner} is the stronger fit by {score_delta:.1f} points after required coverage, evidence depth, and penalties are applied.",
            f"{score_a.candidate_name}: required match {score_a.required_match_score:.1f} pts, project relevance {score_a.project_relevance:.2f}, experience relevance {score_a.experience_relevance:.2f}, evidence depth {score_a.evidence_depth:.2f}, penalties {score_a.penalty_points:.1f}.",
            f"{score_b.candidate_name}: required match {score_b.required_match_score:.1f} pts, project relevance {score_b.project_relevance:.2f}, experience relevance {score_b.experience_relevance:.2f}, evidence depth {score_b.evidence_depth:.2f}, penalties {score_b.penalty_points:.1f}.",
            f"Ranking rationale: {winner_score.candidate_name} outranks {runner_up.candidate_name} because the profile shows stronger recruiter-verifiable evidence against the JD's required outcomes.",
        ],
    }
