"""
tailor.py — drafts tailored resume bullets + a cover letter paragraph
for a specific job description, given the scorer's gaps/matched_skills.

STATUS: stub. Build order says this is step 2 — wire it up the same way
as scorer.py (Gemini + function calling) once scorer.py is working end
to end against real JDs.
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


class TailorResult(TypedDict):
    tailored_bullets: List[str]
    cover_letter_paragraph: str


_TAILOR_FUNCTION = FunctionDeclaration(
    name="submit_tailored_content",
    description="Submit tailored resume bullets and a cover letter paragraph for this role.",
    parameters={
        "type": "object",
        "properties": {
            "tailored_bullets": {
                "type": "array",
                "items": {"type": "string"},
                "description": "3-5 resume bullets rewritten/reordered to emphasize fit for this JD. "
                                "Must stay truthful to the candidate's actual experience.",
            },
            "cover_letter_paragraph": {
                "type": "string",
                "description": "One paragraph (4-6 sentences) for a cover letter, specific to this role/company.",
            },
        },
        "required": ["tailored_bullets", "cover_letter_paragraph"],
    },
)

_TAILOR_TOOL = Tool(function_declarations=[_TAILOR_FUNCTION])

_SYSTEM_PROMPT = """You are a career coach helping a candidate tailor their application \
materials to a specific job. Never fabricate experience the candidate doesn't have — \
only rephrase, reorder, or reframe what's already in their resume to better match the JD. \
Call submit_tailored_content exactly once."""


def _init_vertex():
    vertexai.init(project=PROJECT_ID, location=LOCATION)


def tailor_application(
    job_description: str,
    resume: dict,
    gaps: List[str],
    matched_skills: List[str],
) -> TailorResult:
    _init_vertex()

    model = GenerativeModel(
        MODEL_NAME,
        system_instruction=_SYSTEM_PROMPT,
        tools=[_TAILOR_TOOL],
    )

    prompt = f"""JOB DESCRIPTION:
{job_description}

CANDIDATE RESUME (structured):
{json.dumps(resume, indent=2)}

Known matched skills: {matched_skills}
Known gaps: {gaps}

Draft tailored bullets and a cover letter paragraph, then call submit_tailored_content."""

    response = model.generate_content(
        prompt,
        generation_config=GenerationConfig(temperature=0.4),
    )

    candidate = response.candidates[0]
    for part in candidate.content.parts:
        fc = getattr(part, "function_call", None)
        if fc and fc.name == "submit_tailored_content":
            args = dict(fc.args)
            args["tailored_bullets"] = list(args.get("tailored_bullets", []))
            return TailorResult(**args)

    raise RuntimeError("Model did not return a submit_tailored_content function call.")
