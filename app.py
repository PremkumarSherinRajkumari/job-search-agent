"""
app.py — single Flask app for local development/demo. Serves the UI at "/"
and exposes the two endpoints the UI calls:

    POST /api/resume  { resume_text }              -> { resume_id, resume }
    POST /api/score    { job_description, resume_id, company, role_title }
                                                     -> full agent state (JSON)

This is the easiest way to run + demo the whole thing locally with one
command. main.py (functions_framework style) stays as the Cloud Run
deployment target — same underlying agents/graph, different entrypoint.

Run:
    python app.py
Then open http://localhost:8080
"""

import os

from flask import Flask, request, jsonify, render_template

from graph import build_graph, AgentState
from agents.resume_parser import parse_resume
from agents.resume_store import save_resume, get_resume

app = Flask(__name__)
_agent = build_graph()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/resume", methods=["POST"])
def api_save_resume():
    body = request.get_json(silent=True) or {}
    resume_text = body.get("resume_text")
    if not resume_text:
        return jsonify({"error": "resume_text is required"}), 400

    try:
        structured = parse_resume(resume_text)
        resume_id = save_resume(structured)
        return jsonify({"resume_id": resume_id, "resume": structured})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/score", methods=["POST"])
def api_score():
    body = request.get_json(silent=True) or {}

    job_description = body.get("job_description")
    resume_id = body.get("resume_id")
    if not job_description:
        return jsonify({"error": "job_description is required"}), 400
    if not resume_id:
        return jsonify({"error": "resume_id is required"}), 400

    try:
        resume = get_resume(resume_id)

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
        final_state = _agent.invoke(initial_state)
        return jsonify(final_state)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=True)
