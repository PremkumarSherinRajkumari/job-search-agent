"""
scorer.py — compares a job description against structured resume data
and returns a fit score, gaps, and rationale using Gemini function calling.

Usage (standalone test):
    python agents/scorer.py
"""

import json
import os
from typing import TypedDict, List

import vertexai
from vertexai.generative_models import (
    GenerativeModel,
    Tool,
    FunctionDeclaration,
    GenerationConfig,
)

PROJECT_ID = os.environ.get("GCP_PROJECT_ID", "your-gcp-project-id")
LOCATION = os.environ.get("GCP_LOCATION", "us-central1")
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


class ScoreResult(TypedDict):
    fit_score: int          # 0-100
    verdict: str             # "strong" | "moderate" | "weak"
    matched_skills: List[str]
    gaps: List[str]
    rationale: str


# Function-calling schema — forces Gemini to return structured output
# instead of free-text we'd have to regex out.
_SCORE_FUNCTION = FunctionDeclaration(
    name="submit_fit_score",
    description="Submit the structured fit assessment of a candidate against a job description.",
    parameters={
        "type": "object",
        "properties": {
            "fit_score": {
                "type": "integer",
                "description": "Overall fit from 0 (no fit) to 100 (ideal fit).",
            },
            "verdict": {
                "type": "string",
                "enum": ["strong", "moderate", "weak"],
            },
            "matched_skills": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Skills/experience from the resume that directly match JD requirements.",
            },
            "gaps": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Requirements in the JD not clearly evidenced in the resume.",
            },
            "rationale": {
                "type": "string",
                "description": "2-3 sentence explanation of the score.",
            },
        },
        "required": ["fit_score", "verdict", "matched_skills", "gaps", "rationale"],
    },
)

_SCORE_TOOL = Tool(function_declarations=[_SCORE_FUNCTION])

_SYSTEM_PROMPT = """You are a meticulous technical recruiter. You compare a candidate's \
resume against a job description and produce an honest, evidence-based fit assessment. \
Do not inflate the score to be encouraging — the candidate is using this to prioritize \
where to apply. Call submit_fit_score exactly once with your assessment."""


def _init_vertex():
    vertexai.init(project=PROJECT_ID, location=LOCATION)


def score_job(job_description: str, resume: dict) -> ScoreResult:
    """
    Compares a job description against structured resume data and returns
    a fit score, gaps, and rationale.

    Args:
        job_description: raw JD text
        resume: structured resume dict (see resume_data.json)

    Returns:
        ScoreResult dict
    """
    _init_vertex()

    model = GenerativeModel(
        MODEL_NAME,
        system_instruction=_SYSTEM_PROMPT,
        tools=[_SCORE_TOOL],
    )

    prompt = f"""JOB DESCRIPTION:
{job_description}

CANDIDATE RESUME (structured):
{json.dumps(resume, indent=2)}

Assess fit and call submit_fit_score."""

    response = model.generate_content(
        prompt,
        generation_config=GenerationConfig(temperature=0.2),
    )

    # Pull the function call args out of the response
    candidate = response.candidates[0]
    for part in candidate.content.parts:
        fc = getattr(part, "function_call", None)
        if fc and fc.name == "submit_fit_score":
            args = dict(fc.args)
            # args.matched_skills / gaps come back as repeated proto fields;
            # normalize to plain lists
            args["matched_skills"] = list(args.get("matched_skills", []))
            args["gaps"] = list(args.get("gaps", []))
            return ScoreResult(**args)

    raise RuntimeError(
        "Model did not return a submit_fit_score function call. "
        f"Raw response: {response.text if response.text else response}"
    )


if __name__ == "__main__":
    # Standalone smoke test — replace with a real JD and point at your
    # actual resume_data.json before running.
    sample_resume = {
        "name": "Jane Doe",
        "skills": ["Python", "SQL", "GCP", "LangChain", "Vertex AI", "Terraform"],
        "experience": [
            {
                "title": "Data Engineer",
                "company": "Acme Corp",
                "years": 3,
                "highlights": [
                    "Built ETL pipelines on BigQuery processing 2TB/day",
                    "Deployed ML models to Vertex AI endpoints",
                ],
            }
        ],
    }
    sample_jd = """We're looking for a Senior ML Platform Engineer with 5+ years \
building agentic systems on GCP, deep experience with Vertex AI and LangGraph, \
and a track record shipping production LLM applications. Kubernetes experience a plus."""

    result = score_job(sample_jd, sample_resume)
    print(json.dumps(result, indent=2))
