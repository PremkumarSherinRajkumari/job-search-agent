"""
tracker.py — logs a completed (or skipped) application run to Firestore.

STATUS: stub. Build order step 4. One document per application, keyed by
company + role_title + a timestamp so re-runs don't clobber history.

Firestore doc shape:
    {
        "company": str,
        "role_title": str,
        "fit_score": int,
        "verdict": str,
        "status": "tailored" | "skipped",
        "gaps": [str],
        "matched_skills": [str],
        "tailored_bullets": [str] | None,
        "cover_letter_paragraph": str | None,
        "logged_at": timestamp,
    }
"""

import datetime
import os

from google.cloud import firestore

PROJECT_ID = os.environ.get("GCP_PROJECT_ID", "your-gcp-project-id")
COLLECTION_NAME = os.environ.get("FIRESTORE_COLLECTION", "job_applications")

_client = None


def _get_client() -> firestore.Client:
    global _client
    if _client is None:
        _client = firestore.Client(project=PROJECT_ID)
    return _client


def log_application(state: dict) -> str:
    """
    Writes the final agent state to Firestore. Returns the document ID.
    """
    db = _get_client()

    doc = {
        "company": state.get("company"),
        "role_title": state.get("role_title"),
        "fit_score": state.get("fit_score"),
        "verdict": state.get("verdict"),
        "status": state.get("status"),
        "gaps": state.get("gaps"),
        "matched_skills": state.get("matched_skills"),
        "tailored_bullets": state.get("tailored_bullets"),
        "cover_letter_paragraph": state.get("cover_letter_paragraph"),
        "logged_at": datetime.datetime.utcnow().isoformat(),
    }

    doc_id = f"{state.get('company', 'unknown')}_{state.get('role_title', 'unknown')}_" \
             f"{int(datetime.datetime.utcnow().timestamp())}"
    doc_id = doc_id.replace(" ", "_")

    db.collection(COLLECTION_NAME).document(doc_id).set(doc)
    return doc_id
