# Job Search Agent

An agentic workflow that scores job descriptions against a resume, tailors
application materials for good-fit roles, and logs the result — replacing
a manual process (reading a JD, comparing it to a resume, deciding whether
to apply, drafting bullets) with an orchestrated agent.

### Live Demo: https://drive.google.com/file/d/1pZ_P2-2P_7s-1RzwagLTjjVPdlcuiZSR/view?usp=sharing

## Why this is agentic, not just a pipeline

The graph doesn't run every step on every input. After `score`, a `decide`
node reasons over the fit score and **branches**: strong/moderate fits go
to `tailor`, weak fits skip straight to `track`. That conditional routing —
not a fixed sequence — is what makes this an agent.

```
fetch → score → decide ──(good/moderate fit)──→ tailor → track
                   └──────(weak fit)───────────────────→ track
```

## Stack

- **Vertex AI (Gemini)** — reasoning core, used via function calling so
  every node returns structured JSON instead of free text to parse
- **LangGraph** — orchestration; chosen over Vertex AI Agent Builder for
  portability and to show the graph/state-machine explicitly
- **Firestore** — one document per application (company, role, score,
  gaps, tailored content, timestamp)
- **Cloud Run** — hosts the agent behind an HTTP endpoint
- **Cloud Scheduler** *(not yet wired up)* — would trigger `fetch` on a
  schedule once live job-board polling replaces pasted JDs

## Status

| Component  | Status |
|---|---|
| `scorer.py` | working — Gemini function-calling fit assessment |
| `graph.py`  | working — full branching graph, tested with stub resume |
| `tailor.py` | stub — same function-calling pattern as scorer, not yet tuned |
| `tracker.py`| stub — Firestore write, not yet tested against a live project |
| `fetcher.py`| not started — v1 accepts pasted JDs; live scraping is a v2 idea |
| Cloud Run deploy | not yet deployed |
| Cloud Scheduler | not yet configured |

## Setup

```bash
pip install -r requirements.txt
export GCP_PROJECT_ID=your-project-id
export GCP_LOCATION=us-central1
gcloud auth application-default login
```

Replace `resume_data.json` with your real structured resume, then:

```bash
python graph.py          # runs one end-to-end pass with the sample JD
```

## Deploy (Cloud Run)

```bash
gcloud run deploy job-search-agent \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars GCP_PROJECT_ID=your-project-id,GCP_LOCATION=us-central1
```

## Next steps

1. Get `tailor.py` producing bullets you'd actually use
2. Test `tracker.py` against a real Firestore project
3. Deploy to Cloud Run, capture a demo run (screen recording or terminal
   log) for the writeup
4. Optional: swap pasted-JD input for a scheduled fetch from a job board
