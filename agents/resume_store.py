"""
resume_store.py — stores and retrieves parsed resumes in Firestore, keyed
by a resume_id. This lets a user paste their resume once (via
resume_parser.py) and reuse it on later requests instead of re-parsing
or re-pasting every time.

Firestore doc shape (collection: "resumes"):
    {
        "resume": {...structured resume...},
        "created_at": timestamp,
    }
"""

import datetime
import os
import uuid

from google.cloud import firestore

PROJECT_ID = os.environ.get("GCP_PROJECT_ID", "your-gcp-project-id")
COLLECTION_NAME = os.environ.get("FIRESTORE_RESUME_COLLECTION", "resumes")

_client = None


def _get_client() -> firestore.Client:
    global _client
    if _client is None:
        _client = firestore.Client(project=PROJECT_ID)
    return _client


def save_resume(resume: dict) -> str:
    """
    Saves a structured resume to Firestore and returns a resume_id the
    caller can use to fetch it again later.
    """
    db = _get_client()
    resume_id = uuid.uuid4().hex[:12]

    db.collection(COLLECTION_NAME).document(resume_id).set(
        {
            "resume": resume,
            "created_at": datetime.datetime.utcnow().isoformat(),
        }
    )
    return resume_id


def get_resume(resume_id: str) -> dict:
    """
    Fetches a previously saved structured resume by ID. Raises if not found.
    """
    db = _get_client()
    doc = db.collection(COLLECTION_NAME).document(resume_id).get()

    if not doc.exists:
        raise ValueError(f"No resume found for resume_id={resume_id}")

    return doc.to_dict()["resume"]
