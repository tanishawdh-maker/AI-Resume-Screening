from pathlib import Path

from src.data_loader import load_resumes_from_folder
from src.jd_parser import parse_job_description
from src.parsers import parse_resume_file, parse_resume_text
from src.ranking import rank_candidates
from src.scoring import compare_candidates, score_candidate


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "data" / "benchmark"


def _jd(name: str):
    return parse_job_description((BENCHMARK / "job_descriptions" / name).read_text(encoding="utf-8"))


def test_benchmark_dataset_has_large_pool_seed_data():
    resumes = list((BENCHMARK / "resumes").glob("*.txt"))
    jobs = list((BENCHMARK / "job_descriptions").glob("*.txt"))
    assert 15 <= len(resumes) <= 30
    assert len(jobs) >= 3


def test_score_spread_is_reasonable_for_benchmark_pool():
    profiles, errors = load_resumes_from_folder(BENCHMARK / "resumes")
    assert not errors
    _, df = rank_candidates(profiles, _jd("ai_engineer_jd.txt"))
    assert df["score"].max() - df["score"].min() >= 25
    assert df.iloc[0]["score"] > df.iloc[-1]["score"]


def test_required_skill_penalty_beats_generic_semantic_similarity():
    jd = _jd("ai_engineer_jd.txt")
    strong = parse_resume_file(BENCHMARK / "resumes" / "ai_strong_01_maya_shah.txt")
    keyword_only = parse_resume_file(BENCHMARK / "resumes" / "ai_keyword_only_06_omar_ali.txt")
    weak = parse_resume_file(BENCHMARK / "resumes" / "ai_weak_05_priya_menon.txt")

    strong_score = score_candidate(strong, jd)
    keyword_score = score_candidate(keyword_only, jd)
    weak_score = score_candidate(weak, jd)

    assert strong_score.final_score > keyword_score.final_score + 8
    assert keyword_score.evidence_depth < strong_score.evidence_depth
    assert weak_score.final_score < keyword_score.final_score
    assert weak_score.missing_critical_requirements


def test_implementation_evidence_ranks_above_keyword_only_candidate():
    jd = parse_job_description(
        """
        Job Title: Software Engineer
        Required Skills
        Python, FastAPI, API, Docker
        Responsibilities
        Build APIs, debug services, deploy backend systems.
        """
    )
    implementation = parse_resume_text(
        """
        Alex Builder
        Skills
        Python, FastAPI, API, Docker
        Projects
        - Built Python FastAPI REST API service and deployed Docker containers, reducing manual processing time by 30%.
        Experience
        - Debugged backend systems and implemented API monitoring.
        """,
        "implementation.txt",
    )
    keyword_only = parse_resume_text(
        """
        Casey Keywords
        Skills
        Python, FastAPI, API, Docker
        Projects
        - Completed coursework in software topics.
        """,
        "keyword.txt",
    )
    assert score_candidate(implementation, jd).final_score > score_candidate(keyword_only, jd).final_score + 8


def test_role_aware_profiles_change_scoring():
    ai_jd = _jd("ai_engineer_jd.txt")
    analyst_jd = _jd("data_analyst_jd.txt")
    ai_candidate = parse_resume_file(BENCHMARK / "resumes" / "ai_strong_02_noah_kim.txt")
    analyst_candidate = parse_resume_file(BENCHMARK / "resumes" / "da_strong_07_emma_roberts.txt")

    assert ai_jd.role_family == "ai_engineer"
    assert analyst_jd.role_family == "data_analyst"
    assert score_candidate(ai_candidate, ai_jd).final_score > score_candidate(ai_candidate, analyst_jd).final_score
    assert score_candidate(analyst_candidate, analyst_jd).final_score > score_candidate(analyst_candidate, ai_jd).final_score


def test_ranking_is_stable_and_top_matches_are_populated():
    profiles, _ = load_resumes_from_folder(BENCHMARK / "resumes")
    jd = _jd("business_analyst_jd.txt")
    records_a, df_a = rank_candidates(profiles, jd)
    records_b, df_b = rank_candidates(list(reversed(profiles)), jd)

    assert list(df_a["candidate_name"]) == list(df_b["candidate_name"])
    assert records_a[0]["top_matches"]
    assert "missing_critical_requirements" in records_a[-1]


def test_comparison_mode_explains_order():
    jd = _jd("data_analyst_jd.txt")
    strong = parse_resume_file(BENCHMARK / "resumes" / "da_strong_07_emma_roberts.txt")
    weak = parse_resume_file(BENCHMARK / "resumes" / "da_weak_11_zoe_parker.txt")
    comparison = compare_candidates(strong, weak, jd)
    assert comparison["winner"] == strong.candidate_name
    assert comparison["comparison_summary"]

