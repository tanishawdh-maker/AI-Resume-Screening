"""Bootstrap and sanity-check the local project setup."""

from __future__ import annotations

from src.environment import python_compatibility_warning, should_warn_about_python


def main() -> None:
    if should_warn_about_python():
        print(python_compatibility_warning())
        print("Continuing with the base app because spaCy is optional.\n")

    try:
        from src.config import SAMPLE_DATA_DIR, ensure_directories
        from src.database import init_db
        from src.data_loader import load_resumes_from_folder
        from src.jd_parser import parse_job_description
        from src.persistence import save_ranked_results
        from src.ranking import rank_candidates
    except ModuleNotFoundError as exc:
        missing = exc.name or "a required package"
        print(f"Missing dependency: {missing}")
        print("Install the base requirements in your virtual environment:")
        print("python -m pip install --upgrade pip setuptools wheel")
        print("pip install -r requirements.txt")
        return

    ensure_directories()
    init_db()
    print("Created folders and initialized SQLite database.")

    sample_jd = SAMPLE_DATA_DIR / "job_description_ai_data_analyst.txt"
    if sample_jd.exists():
        profiles, errors = load_resumes_from_folder(SAMPLE_DATA_DIR)
        jd = parse_job_description(sample_jd.read_text(encoding="utf-8"))
        records, df = rank_candidates(profiles, jd)
        output = save_ranked_results(df, "sample_ranked_candidates.csv")
        print(f"Sample ranking generated: {output}")
        if records:
            print(f"Top sample candidate: {records[0]['candidate_name']} ({records[0]['score']})")
        if errors:
            print("Sample parsing warnings:")
            for error in errors:
                print(f"- {error}")

    print("\nNext commands:")
    print("streamlit run app/streamlit_app.py")
    print("uvicorn app.api:app --reload")


if __name__ == "__main__":
    main()
