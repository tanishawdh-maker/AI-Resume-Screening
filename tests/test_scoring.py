from src.jd_parser import parse_job_description
from src.parsers import parse_resume_text
from src.scoring import score_candidate, skill_match


def test_skill_match_finds_overlap_and_gaps():
    ratio, matched, missing = skill_match(["python", "sql"], ["python", "tableau"])
    assert ratio == 0.5
    assert matched == ["python"]
    assert missing == ["tableau"]


def test_score_candidate_returns_0_to_100():
    resume = parse_resume_text("Alex Kim\nSkills\nPython, SQL, pandas, scikit-learn\nProjects\nBuilt NLP classifier.", "alex.txt")
    jd = parse_job_description("Job Title: AI Analyst\nRequired Skills\nPython, SQL, pandas, scikit-learn, NLP")
    score = score_candidate(resume, jd)
    assert 0 <= score.final_score <= 100
    assert score.shortlist_status in {"Yes", "Maybe", "No"}

