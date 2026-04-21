"""Resume file loading and heuristic resume parsing."""

from __future__ import annotations

import re
from pathlib import Path

from .environment import optional_spacy_model
from .schemas import CandidateProfile
from .jd_parser import ACTION_VERBS
from .skills import extract_keywords, extract_skills, extract_tools_platforms
from .text_cleaning import clean_text


SECTION_HEADERS = [
    "education",
    "experience",
    "work experience",
    "professional experience",
    "projects",
    "certifications",
    "skills",
    "technical skills",
    "publications",
]


QUANTIFIED_PATTERN = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*(?:%|percent|k\+?|m\+?|hours?|days?|weeks?|months?|users?|records?|rows?|revenue|cost|time)\b|\$\s?\d+)",
    re.I,
)


def extract_text_from_file(path: Path) -> str:
    """Extract text from PDF, DOCX, or TXT files with graceful errors."""

    suffix = path.suffix.lower()
    try:
        if suffix == ".txt":
            return path.read_text(encoding="utf-8", errors="ignore")
        if suffix == ".pdf":
            try:
                import pdfplumber

                with pdfplumber.open(path) as pdf:
                    return "\n".join(page.extract_text() or "" for page in pdf.pages)
            except Exception:
                from PyPDF2 import PdfReader

                reader = PdfReader(str(path))
                return "\n".join(page.extract_text() or "" for page in reader.pages)
        if suffix == ".docx":
            import docx

            document = docx.Document(path)
            return "\n".join(paragraph.text for paragraph in document.paragraphs)
    except Exception as exc:
        raise ValueError(f"Could not extract text from {path.name}: {exc}") from exc
    raise ValueError(f"Unsupported file type: {suffix}. Use PDF, DOCX, or TXT.")


def _first_match(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
    return match.group(0).strip() if match else None


def extract_candidate_name(text: str, filename: str) -> str:
    """Infer candidate name with optional spaCy NER and heuristic fallback."""

    nlp = optional_spacy_model()
    if nlp is not None and "ner" in nlp.pipe_names:
        try:
            doc = nlp(text[:1000])
            for entity in doc.ents:
                if entity.label_ == "PERSON" and 2 <= len(entity.text.split()) <= 4:
                    return entity.text.strip()
        except Exception:
            pass

    for line in text.splitlines()[:8]:
        line = line.strip(" -|")
        if 2 <= len(line.split()) <= 4 and not re.search(r"@|resume|curriculum|phone|email", line, re.I):
            return line
    return Path(filename).stem.replace("_", " ").title()


def extract_section(text: str, header: str) -> str:
    """Return text under a likely section heading."""

    pattern = rf"(?is)\b{re.escape(header)}\b\s*[:\-]?\s*(.*?)(?=\n\s*(?:{'|'.join(map(re.escape, SECTION_HEADERS))})\s*[:\-]|\Z)"
    match = re.search(pattern, text)
    return clean_text(match.group(1)) if match else ""


def extract_any_section(text: str, headers: list[str]) -> str:
    """Return the first non-empty section among several likely headings."""

    for header in headers:
        section = extract_section(text, header)
        if section:
            return section
    return ""


def extract_list_from_section(section_text: str, max_items: int = 8) -> list[str]:
    """Convert a section block into concise bullet-like items."""

    items: list[str] = []
    for line in section_text.splitlines():
        cleaned = line.strip(" -\t")
        if len(cleaned) > 4:
            items.append(cleaned)
    if not items and section_text:
        items = [part.strip() for part in re.split(r"[.;]\s+", section_text) if len(part.strip()) > 12]
    return items[:max_items]


def extract_bullets(section_text: str, max_items: int = 14) -> list[str]:
    """Extract resume bullets from a section while tolerating messy formatting."""

    bullets = extract_list_from_section(section_text, max_items * 2)
    expanded: list[str] = []
    for item in bullets:
        parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+(?=[A-Z])", item) if len(part.strip()) > 8]
        expanded.extend(parts or [item])
    return expanded[:max_items]


def extract_action_verbs(text: str) -> list[str]:
    """Detect implementation and business action verbs."""

    found = []
    for verb in ACTION_VERBS:
        if re.search(rf"\b{re.escape(verb)}\w*\b", text, re.I):
            found.append(verb)
    return sorted(set(found))


def extract_quantified_achievements(text: str) -> list[str]:
    """Return bullets or sentences containing measurable impact."""

    candidates = extract_bullets(text, 40)
    if not candidates:
        candidates = [part.strip() for part in re.split(r"[.;]\s+", text) if len(part.strip()) > 12]
    return [item for item in candidates if QUANTIFIED_PATTERN.search(item)][:10]


def extract_publications(text: str) -> list[str]:
    """Extract lightweight publication cues when present."""

    section = extract_any_section(text, ["publications", "research", "papers"])
    return extract_list_from_section(section, 6)


def strongest_resume_evidence(text: str, skills: list[str], max_items: int = 8) -> list[str]:
    """Find bullets that combine action, relevant skill/tool, and context."""

    bullets = extract_bullets(text, 60)
    evidence = []
    for bullet in bullets:
        lower = bullet.lower()
        has_action = any(re.search(rf"\b{re.escape(verb)}\w*\b", lower) for verb in ACTION_VERBS)
        has_skill = any(skill in lower for skill in skills)
        has_context = any(term in lower for term in ["project", "pipeline", "dashboard", "model", "api", "system", "stakeholder", "analysis", "deployed"])
        if has_action and has_skill and has_context:
            evidence.append(bullet)
    return evidence[:max_items]


def estimate_years_experience(text: str) -> float:
    """Estimate years of experience from explicit cues and date spans."""

    explicit = re.findall(r"(\d+(?:\.\d+)?)\+?\s*(?:years|yrs)\s+(?:of\s+)?experience", text, re.I)
    if explicit:
        return max(float(value) for value in explicit)
    years = sorted({int(y) for y in re.findall(r"\b(20[0-2]\d|19[8-9]\d)\b", text)})
    if len(years) >= 2:
        return float(max(0, min(15, years[-1] - years[0])))
    return 0.0


def parse_resume_text(text: str, filename: str = "resume.txt") -> CandidateProfile:
    """Parse a resume into a practical candidate profile."""

    text = clean_text(text)
    email = _first_match(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    phone = _first_match(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}", text)
    linkedin = _first_match(r"https?://(?:www\.)?linkedin\.com/[^\s)]+", text)
    github = _first_match(r"https?://(?:www\.)?github\.com/[^\s)]+", text)
    education_section = extract_any_section(text, ["education", "academic background"])
    certifications_section = extract_any_section(text, ["certifications", "licenses"])
    projects_section = extract_any_section(text, ["projects", "academic projects", "selected projects", "portfolio"])
    experience_section = extract_any_section(
        text,
        ["professional experience", "work experience", "experience", "employment", "internship experience"],
    )
    skills = extract_skills(text)
    project_bullets = extract_bullets(projects_section, 12)
    experience_bullets = extract_bullets(experience_section, 16)
    degree = _first_match(r"\b(?:M\.?S\.?|Master(?:'s)?|MBA|B\.?S\.?|Bachelor(?:'s)?|Ph\.?D\.?|Associate)\b[^\n,;]*", education_section or text)
    universities = re.findall(r"(?im)^.*(?:university|college|institute|school).*$", education_section or text)
    graduation_year = _first_match(r"\b(20[0-3]\d|19[8-9]\d)\b", education_section or text)

    return CandidateProfile(
        filename=filename,
        candidate_name=extract_candidate_name(text, filename),
        email=email,
        phone=phone,
        linkedin_url=linkedin,
        github_url=github,
        education=extract_list_from_section(education_section, 6),
        degree=degree,
        universities=[u.strip() for u in universities[:4]],
        graduation_year=graduation_year,
        skills=skills,
        certifications=extract_list_from_section(certifications_section, 5),
        projects=extract_list_from_section(projects_section, 8),
        project_bullets=project_bullets,
        experience_bullets=experience_bullets,
        work_experience=experience_section[:2500],
        years_experience=estimate_years_experience(text),
        tools_platforms=extract_tools_platforms(text),
        quantified_achievements=extract_quantified_achievements(text),
        action_verbs=extract_action_verbs(text),
        publications=extract_publications(text),
        strongest_evidence=strongest_resume_evidence(text, skills, 8),
        keywords=extract_keywords(text, 24),
        raw_text=text,
    )


def parse_resume_file(path: Path) -> CandidateProfile:
    """Load and parse a resume file."""

    return parse_resume_text(extract_text_from_file(path), filename=path.name)
