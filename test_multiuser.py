"""
test_multiuser.py — exercises the full multi-user flow locally, without
needing functions-framework running two separate HTTP routes:

    1. Take raw resume text -> parse into structured JSON (resume_parser)
    2. Save structured resume to Firestore -> get back a resume_id (resume_store)
    3. Fetch it back by resume_id (proves persistence works)
    4. Run the full agent graph using that resume_id + a job description

Run:
    python test_multiuser.py
"""

import json

from agents.resume_parser import parse_resume
from agents.resume_store import save_resume, get_resume
from graph import build_graph, AgentState

# --- Step 1: raw resume text, as if a new user pasted it in ---------------
RAW_RESUME_TEXT = """
Jane Doe
Data Engineer with 3 years of experience.

Experience:
Data Engineer, Acme Corp (2023-Present)
- Built ETL pipelines on BigQuery processing 2TB/day
- Deployed ML models to Vertex AI endpoints

Skills: Python, SQL, GCP, LangChain, Vertex AI, Terraform

Education: B.S. Computer Science, State University
"""

# --- Step 2: a job description to score against ----------------------------
JOB_DESCRIPTION = """We're looking for a Senior ML Platform Engineer with 5+ years \
building agentic systems on GCP, deep experience with Vertex AI and LangGraph, \
and a track record shipping production LLM applications. Kubernetes experience a plus."""


def main():
    print("=== Step 1: Parsing raw resume text ===")
    structured_resume = parse_resume(RAW_RESUME_TEXT)
    print(json.dumps(structured_resume, indent=2))

    print("\n=== Step 2: Saving structured resume to Firestore ===")
    resume_id = save_resume(structured_resume)
    print(f"Saved. resume_id = {resume_id}")

    print("\n=== Step 3: Fetching it back by resume_id (proves persistence) ===")
    fetched_resume = get_resume(resume_id)
    print(json.dumps(fetched_resume, indent=2))

    print("\n=== Step 4: Running the full agent graph using that resume_id ===")
    app = build_graph()

    initial_state: AgentState = {
        "job_description": JOB_DESCRIPTION,
        "company": "Example Inc",
        "role_title": "Senior ML Platform Engineer",
        "resume": fetched_resume,
        "fit_score": None,
        "verdict": None,
        "matched_skills": None,
        "gaps": None,
        "rationale": None,
        "tailored_bullets": None,
        "cover_letter_paragraph": None,
        "status": "new",
    }

    final_state = app.invoke(initial_state)
    print(json.dumps(final_state, indent=2))


if __name__ == "__main__":
    main()
