"""Role-aware job description parsing heuristics."""

from __future__ import annotations

import re

from .config import ROLE_PROFILES
from .schemas import JobDescription
from .skills import extract_keywords, extract_skills, extract_tools_platforms
from .text_cleaning import clean_text


ACTION_VERBS = [
    "build",
    "built",
    "design",
    "designed",
    "develop",
    "developed",
    "deploy",
    "deployed",
    "troubleshoot",
    "analyze",
    "analyzed",
    "collaborate",
    "automate",
    "optimize",
    "document",
    "lead",
    "evaluate",
    "implement",
    "implemented",
    "monitor",
    "present",
]

REQUIRED_HEADINGS = [
    "required skills",
    "requirements",
    "minimum qualifications",
    "must have",
    "must-have",
    "you will need",
    "qualifications",
]

PREFERRED_HEADINGS = [
    "preferred skills",
    "preferred qualifications",
    "nice to have",
    "nice-to-have",
    "plus",
    "bonus",
]

RESPONSIBILITY_HEADINGS = ["responsibilities", "what you will do", "duties", "role responsibilities"]


def _split_items(block: str, max_items: int = 20) -> list[str]:
    items: list[str] = []
    for line in block.splitlines():
        cleaned = line.strip(" -\t*•")
        if len(cleaned) > 4:
            items.append(cleaned)
    if not items and block:
        items = [part.strip() for part in re.split(r"[.;]\s+", block) if len(part.strip()) > 8]
    return items[:max_items]


def _section_block(text: str, headings: list[str]) -> str:
    all_headings = REQUIRED_HEADINGS + PREFERRED_HEADINGS + RESPONSIBILITY_HEADINGS + [
        "education",
        "degree requirements",
        "about the role",
    ]
    target = {heading.lower() for heading in headings}
    boundaries = {heading.lower() for heading in all_headings}
    lines = text.splitlines()
    collecting = False
    collected: list[str] = []
    for line in lines:
        normalized = re.sub(r"[:\-]\s*$", "", line.strip().lower())
        if normalized in target:
            collecting = True
            continue
        if collecting and normalized in boundaries:
            break
        if collecting:
            collected.append(line)
    if collected:
        return clean_text("\n".join(collected))

    pattern = "|".join(re.escape(h) for h in headings)
    match = re.search(rf"(?is)(?:^|\n)\s*(?:{pattern})\s*[:\-]\s*(.*?)(?=\n\s*[A-Z][A-Za-z /&-]{{2,}}\s*[:\-]|\Z)", text)
    return clean_text(match.group(1)) if match else ""


def _lines_after_heading(text: str, headings: list[str], max_lines: int = 10) -> list[str]:
    return _split_items(_section_block(text, headings), max_lines)


def infer_role_family(title: str, text: str) -> str:
    """Infer a reusable scoring profile from title and JD language."""

    haystack = f"{title} {text}".lower()
    scores: dict[str, int] = {}
    for family, profile in ROLE_PROFILES.items():
        if family == "generic_fallback":
            continue
        score = 0
        for keyword in profile.get("keywords", []):
            if keyword in haystack:
                score += 3
        for term in profile.get("core_terms", []):
            if term in haystack:
                score += 1
        scores[family] = score
    best_family, best_score = max(scores.items(), key=lambda item: item[1], default=("generic_fallback", 0))
    return best_family if best_score > 0 else "generic_fallback"


def infer_seniority(text: str) -> str:
    """Infer seniority from common hiring language."""

    lower = text.lower()
    if re.search(r"\b(senior|sr\.?|lead|principal|staff)\b", lower):
        return "senior"
    if re.search(r"\b(mid|intermediate|2\+|3\+|4\+)\b", lower):
        return "mid"
    if re.search(r"\b(entry|junior|new grad|graduate|internship|0-?2 years|0 to 2 years)\b", lower):
        return "entry"
    return "unspecified"


def _extract_title(text: str) -> str:
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "Target Role")
    title_match = re.search(r"(?:job title|role)\s*[:\-]\s*(.+)", text, re.I)
    return (title_match.group(1).strip() if title_match else first_line)[:100]


def _extract_education(text: str) -> list[str]:
    patterns = [
        r"(?:bachelor|master|mba|ph\.?d|degree)[^\n.;]{0,120}",
        r"(?:computer science|data science|analytics|engineering|statistics|business)[^\n.;]{0,80}",
    ]
    found: list[str] = []
    for pattern in patterns:
        found.extend(match.group(0).strip() for match in re.finditer(pattern, text, re.I))
    return sorted(set(found))[:8]


def _extract_action_expectations(text: str) -> list[str]:
    found = []
    for verb in ACTION_VERBS:
        if re.search(rf"\b{re.escape(verb)}\w*\b", text, re.I):
            found.append(verb)
    return sorted(set(found))


def _critical_requirements(required_items: list[str], required_skills: list[str], years: float) -> list[str]:
    critical = list(required_skills[:10])
    for item in required_items:
        lower = item.lower()
        if any(marker in lower for marker in ["must", "required", "minimum", "need", "proficient"]):
            critical.append(item)
    if years > 0:
        critical.append(f"{years:g}+ years experience")
    return sorted(set(critical))[:15]


def parse_job_description(text: str) -> JobDescription:
    """Parse a job description into structured, role-aware scoring signals."""

    text = clean_text(text)
    title = _extract_title(text)
    required_block = _section_block(text, REQUIRED_HEADINGS)
    preferred_block = _section_block(text, PREFERRED_HEADINGS)
    responsibility_items = _lines_after_heading(text, RESPONSIBILITY_HEADINGS, 14)
    qualification_items = _lines_after_heading(text, REQUIRED_HEADINGS, 14)

    all_skills = extract_skills(text)
    preferred_skills = extract_skills(preferred_block) if preferred_block else []
    required_skills = extract_skills(required_block) if required_block else []
    if not required_skills:
        required_skills = [skill for skill in all_skills if skill not in preferred_skills]

    bonus_skills = extract_skills(_section_block(text, ["bonus", "nice to have", "plus"]))
    years = [float(value) for value in re.findall(r"(\d+(?:\.\d+)?)\+?\s*(?:years|yrs)", text, re.I)]
    years_experience = max(years, default=0.0)
    role_family = infer_role_family(title, text)

    return JobDescription(
        job_title=title,
        raw_text=text,
        role_family=role_family,
        seniority_level=infer_seniority(text),
        required_skills=sorted(set(required_skills)),
        preferred_skills=sorted(set(preferred_skills)),
        bonus_skills=sorted(set(bonus_skills)),
        tools_platforms=extract_tools_platforms(text),
        responsibilities=responsibility_items,
        qualifications=qualification_items,
        education_requirements=_extract_education(text),
        years_experience=years_experience,
        action_expectations=_extract_action_expectations(text),
        critical_requirements=_critical_requirements(qualification_items, required_skills, years_experience),
        domain_keywords=extract_keywords(text, 30),
    )
