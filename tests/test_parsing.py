from src.jd_parser import parse_job_description
from src.parsers import parse_resume_text


def test_parse_resume_extracts_contact_and_skills():
    text = """
    Jane Doe
    jane@example.com
    https://github.com/janedoe
    Education
    Master of Science in Data Science, Example University, 2025
    Skills
    Python, SQL, pandas, machine learning
    Projects
    Built a machine learning dashboard.
    """
    profile = parse_resume_text(text, "jane.txt")
    assert profile.candidate_name == "Jane Doe"
    assert profile.email == "jane@example.com"
    assert "python" in profile.skills


def test_parse_jd_extracts_required_skills():
    jd = parse_job_description("Job Title: Data Analyst\nRequired Skills\nPython, SQL, Tableau, statistics")
    assert jd.job_title == "Data Analyst"
    assert "sql" in jd.required_skills

