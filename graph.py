"""
graph.py — LangGraph orchestration for the job search agent.

Flow:
    fetch -> score -> decide --(good fit)--> tailor -> track -> END
                         \\--(weak/skip)----------------------> track -> END

The branching in `decide` is the "agentic" part: the graph doesn't just run
every step linearly, it routes based on the score node's output.
"""

from typing import TypedDict, List, Optional, Literal

from langgraph.graph import StateGraph, END

from agents.scorer import score_job
from agents.tailor import tailor_application
from agents.tracker import log_application


class AgentState(TypedDict):
    job_description: str
    company: str
    role_title: str
    resume: dict

    fit_score: Optional[int]
    verdict: Optional[str]
    matched_skills: Optional[List[str]]
    gaps: Optional[List[str]]
    rationale: Optional[str]

    tailored_bullets: Optional[List[str]]
    cover_letter_paragraph: Optional[str]

    status: str  # "scored" | "tailored" | "skipped" | "tracked"


# --- Nodes ---------------------------------------------------------------

def score_node(state: AgentState) -> AgentState:
    result = score_job(state["job_description"], state["resume"])
    return {
        **state,
        "fit_score": result["fit_score"],
        "verdict": result["verdict"],
        "matched_skills": result["matched_skills"],
        "gaps": result["gaps"],
        "rationale": result["rationale"],
        "status": "scored",
    }


def tailor_node(state: AgentState) -> AgentState:
    result = tailor_application(
        job_description=state["job_description"],
        resume=state["resume"],
        gaps=state["gaps"],
        matched_skills=state["matched_skills"],
    )
    return {
        **state,
        "tailored_bullets": result["tailored_bullets"],
        "cover_letter_paragraph": result["cover_letter_paragraph"],
        "status": "tailored",
    }


def skip_node(state: AgentState) -> AgentState:
    return {**state, "status": "skipped"}


def track_node(state: AgentState) -> AgentState:
    log_application(state)
    return {**state, "status": "tracked"}


# --- Conditional edge (this is the "decide" step) -------------------------

FIT_THRESHOLD_GOOD = 70
FIT_THRESHOLD_WEAK = 40


def decide(state: AgentState) -> Literal["tailor", "skip"]:
    score = state["fit_score"] or 0
    if score >= FIT_THRESHOLD_GOOD:
        return "tailor"
    if score < FIT_THRESHOLD_WEAK:
        return "skip"
    # moderate fit: still worth applying, tailoring just helps more here
    return "tailor"


# --- Build the graph -------------------------------------------------------

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("score", score_node)
    graph.add_node("tailor", tailor_node)
    graph.add_node("skip", skip_node)
    graph.add_node("track", track_node)

    graph.set_entry_point("score")

    graph.add_conditional_edges(
        "score",
        decide,
        {
            "tailor": "tailor",
            "skip": "skip",
        },
    )

    graph.add_edge("tailor", "track")
    graph.add_edge("skip", "track")
    graph.add_edge("track", END)

    return graph.compile()


if __name__ == "__main__":
    import json

    app = build_graph()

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

    initial_state: AgentState = {
        "job_description": "Senior ML Platform Engineer, GCP, Vertex AI, LangGraph, 5+ years...",
        "company": "Example Inc",
        "role_title": "Senior ML Platform Engineer",
        "resume": sample_resume,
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
