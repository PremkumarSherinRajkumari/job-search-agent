"""
resume_parser.py — converts raw resume text (pasted or extracted from an
uploaded file) into the structured JSON schema that scorer.py / tailor.py
expect. This is what makes multi-user support possible: instead of every
request reading a single hardcoded resume_data.json, a new user can paste
their resume text once and get a structured resume back.

Usage (standalone test):
    python agents/resume_parser.py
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


class ParsedExperience(TypedDict):
    title: str
    company: str
    years: float
    highlights: List[str]


class ParsedResume(TypedDict):
    name: str
    skills: List[str]
    experience: List[ParsedExperience]
    education: List[str]


_PARSE_FUNCTION = FunctionDeclaration(
    name="submit_structured_resume",
    description="Submit the candidate's resume broken into structured fields.",
    parameters={
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "skills": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Flat list of technical and professional skills mentioned anywhere in the resume.",
            },
            "experience": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "company": {"type": "string"},
                        "years": {
                            "type": "number",
                            "description": "Approximate years in this role, estimated from dates if given.",
                        },
                        "highlights": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Bullet points / accomplishments for this role, kept close to original wording.",
                        },
                    },
                    "required": ["title", "company", "years", "highlights"],
                },
            },
            "education": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Degrees/certifications, one string each, e.g. 'B.S. Computer Science, XYZ University'.",
            },
        },
        "required": ["name", "skills", "experience", "education"],
    },
)

_PARSE_TOOL = Tool(function_declarations=[_PARSE_FUNCTION])

_SYSTEM_PROMPT = """You extract structured data from resumes. Preserve the \
candidate's actual wording for highlights and skills — do not invent, embellish, \
or infer experience that isn't stated. If a field is unclear or missing, leave \
it as an empty list/string rather than guessing. Call submit_structured_resume \
exactly once."""


def _init_vertex():
    vertexai.init(project=PROJECT_ID, location=LOCATION)


def parse_resume(resume_text: str) -> ParsedResume:
    """
    Converts raw resume text into the structured schema used by scorer.py
    and tailor.py.
    """
    _init_vertex()

    model = GenerativeModel(
        MODEL_NAME,
        system_instruction=_SYSTEM_PROMPT,
        tools=[_PARSE_TOOL],
    )

    prompt = f"""RAW RESUME TEXT:
{resume_text}

Extract this into structured fields and call submit_structured_resume."""

    response = model.generate_content(
        prompt,
        generation_config=GenerationConfig(temperature=0.1),
    )

    candidate = response.candidates[0]
    for part in candidate.content.parts:
        fc = getattr(part, "function_call", None)
        if fc and fc.name == "submit_structured_resume":
            args = dict(fc.args)
            args["skills"] = list(args.get("skills", []))
            args["education"] = list(args.get("education", []))
            args["experience"] = [
                {
                    "title": e.get("title", ""),
                    "company": e.get("company", ""),
                    "years": e.get("years", 0),
                    "highlights": list(e.get("highlights", [])),
                }
                for e in args.get("experience", [])
            ]
            return ParsedResume(**args)

    raise RuntimeError("Model did not return a submit_structured_resume function call.")


if __name__ == "__main__":
    sample_text = """
    Jane Doe
    Data Engineer with 3 years of experience.

    Experience:
    Data Engineer, Acme Corp (2023-Present)
    - Built ETL pipelines on BigQuery processing 2TB/day
    - Deployed ML models to Vertex AI endpoints

    Skills: Python, SQL, GCP, LangChain, Vertex AI, Terraform

    Education: B.S. Computer Science, State University
    """
    result = parse_resume(sample_text)
    print(json.dumps(result, indent=2))
