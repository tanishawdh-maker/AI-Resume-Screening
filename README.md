# AI Resume Screening + Hiring Intelligence System

A recruiter-impressive, end-to-end HR tech portfolio project that parses resumes, compares candidates against a job description, ranks the candidate pool, explains fit, generates interview questions, and exports hiring reports.

This project is designed for a fresher graduating with a Master's degree and targeting AI Engineer, Data Scientist, Data Analyst, Business Analyst, Product Analyst, Applied AI, and HR Tech roles.

## Business Problem

Recruiters often review many resumes manually, compare skills inconsistently, and struggle to explain why a candidate should be shortlisted. This system acts as an internal hiring intelligence assistant: it extracts structured candidate signals, scores fit against a role, highlights gaps, and produces recruiter-ready outputs.

## Features

- Upload multiple PDF, TXT, or DOCX resumes.
- Paste or upload a job description.
- Extract contact details, links, education, skills, projects, certifications, experience cues, and keywords.
- Parse job requirements, preferred skills, responsibilities, qualifications, education, and years of experience.
- Combine exact skill matching with semantic similarity using sentence-transformers, with TF-IDF fallback.
- Rank candidates with configurable scoring weights.
- Explain why candidates ranked high or low.
- Generate tailored technical, behavioral, role-specific, and skill-gap interview questions.
- View dashboard metrics, score distribution, shortlist funnel, common skills, and missing skills.
- Store results in SQLite and export CSV reports.
- Use a polished Streamlit app plus a minimal FastAPI backend.

## Architecture

```text
Streamlit UI / FastAPI API
        |
JD understanding + resume evidence extraction
        |
Role-aware scoring profiles + evidence tiers + penalties
        |
Ranking, explainability, interview questions
        |
SQLite database + CSV/JSON/report outputs
```

## Scoring Architecture

The ranking engine is designed for realistic 50-500 applicant screening. It does not rely on one global similarity score. It parses the JD, infers a role profile, extracts structured resume evidence, then scores candidates across multiple components:

- Required skill/tool coverage
- Preferred skill/tool coverage
- Role-specific project relevance
- Role-specific work experience relevance
- Degree and education alignment
- Evidence depth and implementation strength
- Quantified achievement and action strength
- Semantic alignment with responsibilities
- Bonus differentiators such as GitHub, certifications, publications, deployed apps, and strong project depth
- Explicit penalties for missing critical requirements

Role profiles currently include `software_engineering`, `data_science`, `data_analyst`, `business_analyst`, `ai_engineer`, and `generic_fallback`.

Evidence tiers prevent keyword-only resumes from ranking like hands-on candidates:

- Tier 1: skill appears only in a skills list
- Tier 2: skill appears in project or experience text
- Tier 3: action verb + skill/tool + meaningful implementation context
- Tier 4: action verb + skill/tool + implementation context + quantified result

Score interpretation:

- 85-100: excellent match
- 70-84: strong match
- 55-69: moderate match
- 40-54: weak match
- Below 40: poor match

## Tech Stack

Python 3.11 or 3.12, FastAPI, Streamlit, pandas, NumPy, scikit-learn, sentence-transformers, pdfplumber, PyPDF2, python-docx, Pydantic, SQLite, matplotlib, pytest.

Python 3.11 or 3.12 is recommended for the most reliable Windows setup. Python 3.13 can run the base app if dependencies install successfully, but optional spaCy support is skipped because spaCy wheels may be unavailable. The application does not require spaCy to run; parsing falls back to regex and heuristic extraction.

## Folder Structure

```text
ai_resume_screening_system/
├── app/                 # Streamlit app and FastAPI service
├── data/                # uploads, processed artifacts, sample demo data
├── models/              # skill taxonomy and future model artifacts
├── notebooks/           # portfolio notebooks explaining parsing/scoring/insights
├── outputs/             # generated reports, ranked CSVs, plots
├── src/                 # reusable business logic modules
├── tests/               # small parsing, scoring, and utility tests
├── run_local.py         # bootstrap and sample workflow script
└── requirements.txt
```

## Local Setup

Recommended Python: 3.11 or 3.12.

Python 3.13 is allowed for the base app, but 3.11/3.12 are still recommended because optional spaCy compatibility is limited to Python versions below 3.13. If you run Python 3.13, the app shows a warning and continues with regex/heuristic parsing.

Windows PowerShell setup:

```powershell
cd "C:\path\to\ai_resume_screening_system"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
python run_local.py
```

If Python 3.12 is not installed, install Python 3.12 from python.org, then reopen PowerShell and run the commands again. Python 3.11 also works:

```powershell
py -3.11 -m venv .venv
```

On macOS/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
python run_local.py
```

Optional NLP and notebook extras:

```powershell
pip install -r requirements-optional.txt
```

The base app works without optional dependencies. If spaCy is not installed, resume parsing uses regex and heuristic extraction.

Optional LLM interview generation:

```powershell
copy .env.example .env
# Add OPENAI_API_KEY in .env if desired
```

The app works without an API key by using deterministic interview question templates. If you want OpenAI-compatible LLM generation, install optional dependencies first:

```powershell
pip install -r requirements-optional.txt
```

## Run Commands

Start the Streamlit app:

```bash
streamlit run app/streamlit_app.py
```

Start the FastAPI backend:

```bash
uvicorn app.api:app --reload
```

Open API docs:

```text
http://127.0.0.1:8000/docs
```

Run tests:

```bash
pytest
```

## Sample Workflow

1. Run `python run_local.py` to initialize folders, SQLite, and sample output.
2. Start Streamlit with `streamlit run app/streamlit_app.py`.
3. Upload the sample resumes from `data/sample_data/`.
4. Paste or upload `job_description_ai_data_analyst.txt`.
5. Click `Process and Rank Candidates`.
6. Review rankings, candidate details, explanations, interview questions, and recruiter insights.
7. Download the ranked candidate CSV.

## Synthetic Benchmark Dataset

The project includes a regression benchmark for large-pool behavior:

- `data/benchmark/resumes/`: 18 synthetic resumes across strong, moderate, weak, and keyword-only fit levels
- `data/benchmark/job_descriptions/`: AI engineer, data analyst, and business analyst job descriptions
- `tests/test_large_pool_scoring.py`: validates score spread, ranking stability, required-skill penalties, role-aware behavior, implementation evidence, and comparison mode

Run the benchmark tests with:

```powershell
pytest tests/test_large_pool_scoring.py
```

## Output Artifacts

- `data/processed/parsed_candidate_profiles_*.json`
- `outputs/ranked_results/ranked_candidates_*.csv`
- `outputs/ranked_results/sample_ranked_candidates.csv`
- `outputs/reports/shortlist_report_*.csv`
- `outputs/reports/recruiter_summary_*.txt`
- `outputs/plots/score_distribution.png`
- `outputs/plots/shortlist_funnel.png`

## Screenshots

Add screenshots here after running locally:

- Upload workflow
- Ranking dashboard
- Candidate detail view
- Recruiter insights

## Limitations

- Resume parsing is heuristic and imperfect, especially for heavily designed PDFs.
- Skill extraction depends on the taxonomy in `models/skill_taxonomy.json`.
- Semantic scoring is approximate and should support, not replace, human judgment.
- LLM-generated questions are optional; fallback questions are deterministic and local.

## Future Improvements

- Add OCR for scanned resumes.
- Add vector database support for larger candidate pools.
- Add role-specific scoring presets.
- Add authentication and audit logs.
- Add bias and fairness monitoring reports.
- Add feedback loops from recruiter decisions.

## Recruiter-Friendly Impact Framing

This project demonstrates practical NLP, semantic search, ranking logic, analytics, API design, and product thinking in one realistic workflow. It is intentionally built as a runnable internal SaaS-style assistant rather than a static notebook demo.

## Resume Bullet Points

- Built an end-to-end AI resume screening platform using Python, Streamlit, FastAPI, SQLite, and scikit-learn to parse, rank, explain, and export candidate-job fit results.
- Implemented hybrid candidate matching with exact skill overlap, sentence-transformer semantic similarity, education alignment, experience cues, project relevance, and configurable scoring weights.
- Designed recruiter-facing explainability features that summarize matched skills, missing requirements, shortlist recommendations, and candidate-specific follow-up areas.
- Developed a hiring analytics dashboard showing shortlist funnel, score distribution, top candidate skills, missing skill trends, and downloadable ranked reports.
- Created optional LLM-based interview question generation with a deterministic fallback so the application remains fully runnable without paid APIs.

## Likely Interview Questions and Sample Answers

1. What problem does this project solve?
   It reduces manual resume review effort by extracting candidate signals, ranking fit against a job description, and giving recruiters clear explanations and interview questions.

2. Why did you combine exact skill matching and semantic similarity?
   Exact matching catches must-have tools, while semantic similarity captures broader contextual fit from projects and experience that may not use identical wording.

3. How is the final score calculated?
   The system combines weighted components: skill match, semantic similarity, education alignment, experience alignment, project relevance, and bonus signals, then applies a small penalty for missing must-have skills.

4. What happens if sentence-transformers is unavailable?
   The system falls back to TF-IDF cosine similarity so the app still runs locally.

5. How do you parse resumes?
   I use PDF/DOCX/TXT extraction plus practical regex and section heuristics for contact info, links, education, skills, projects, certifications, and experience.

6. How do you make the model explainable?
   Each score includes matched skills, missing skills, semantic score, experience alignment, and plain-language recruiter explanations.

7. How would you improve parsing accuracy?
   I would add OCR, layout-aware parsing, named entity recognition fine-tuning, and human feedback loops for corrected candidate profiles.

8. How is this useful for a business analyst or product analyst role?
   It turns messy hiring data into metrics, dashboards, funnel insights, and decision-ready recommendations.

9. How did you handle API costs?
   LLM usage is optional and environment-based. Without an API key, deterministic question templates keep the system fully functional.

10. What would you monitor in production?
    I would track parsing failures, recruiter overrides, score distributions, shortlist conversion, interview outcomes, missing skill trends, and fairness metrics.
