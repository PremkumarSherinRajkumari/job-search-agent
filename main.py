"""
main.py — Cloud Run entrypoint. Exposes endpoints to (a) parse+save a
resume, and (b) run the job-search agent graph for a given resume.

Local run:
    functions-framework --target=run_agent --debug

--- Multi-user flow ---
1. New user: POST /resume with { "resume_text": "...pasted raw resume..." }
   -> returns { "resume_id": "abc123..." }. Parsing happens once via
   resume_parser.py and the structured result is saved to Firestore.
2. Any request after that: POST / with
   { "job_description": "...", "resume_id": "abc123..." }
   -> looks up the saved structured resume by resume_id and runs the graph.

For local testing without Firestore, you can still pass a fully structured
resume directly: { "job_description": "...", "resume": {...} }.
"""

import json
import os

import functions_framework
from flask import jsonify

from graph import build_graph, AgentState
from agents.resume_parser import parse_resume
from agents.resume_store import save_resume, get_resume

RESUME_PATH = os.environ.get("RESUME_PATH", "resume_data.json")

_app = build_graph()


def _load_default_resume() -> dict:
    """Fallback for local single-user testing when no resume_id/resume_text is given."""
    with open(RESUME_PATH, "r") as f:
        return json.load(f)


@functions_framework.http
def save_resume_endpoint(request):
    """
    POST /resume
    Body: { "resume_text": "raw pasted resume text" }
    Returns: { "resume_id": "..." }
    """
    body = request.get_json(silent=True) or {}
    resume_text = body.get("resume_text")
    if not resume_text:
        return jsonify({"error": "resume_text is required"}), 400

    structured = parse_resume(resume_text)
    resume_id = save_resume(structured)
    return jsonify({"resume_id": resume_id, "resume": structured})


@functions_framework.http
def run_agent(request):
    """
    POST /
    Body: { "job_description": "...", "company": "...", "role_title": "...",
            "resume_id": "..." }         # preferred: reuse a saved resume
        OR { ..., "resume": {...} }       # pass a structured resume directly
        OR { ... }                        # falls back to resume_data.json (single-user/local)
    """
    body = request.get_json(silent=True) or {}

    job_description = body.get("job_description")
    if not job_description:
        return jsonify({"error": "job_description is required"}), 400

    if body.get("resume_id"):
        resume = get_resume(body["resume_id"])
    elif body.get("resume"):
        resume = body["resume"]
    else:
        resume = _load_default_resume()

    initial_state: AgentState = {
        "job_description": job_description,
        "company": body.get("company", "unknown"),
        "role_title": body.get("role_title", "unknown"),
        "resume": resume,
        "fit_score": None,
        "verdict": None,
        "matched_skills": None,
        "gaps": None,
        "rationale": None,
        "tailored_bullets": None,
        "cover_letter_paragraph": None,
        "status": "new",
    }

    final_state = _app.invoke(initial_state)
    return jsonify(final_state)


if __name__ == "__main__":
    # Quick local smoke test without functions-framework
    print("Run with: functions-framework --target=run_agent --debug")
