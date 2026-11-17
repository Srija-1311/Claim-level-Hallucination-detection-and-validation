# LLM-Based Hallucination Detection and Validation for iPhone Product Information

This system checks an LLM's answer about the iPhone 17 against a knowledge base. The knowledge base
holds product specifications, internal-department records and external-body documents.

The answer is split into small **atomic claims**. Each claim gets one of four labels:

| Verdict | Meaning |
|---|---|
| **Supported** | the evidence agrees |
| **Contradicted** | the evidence gives a different value, or the claim follows an outdated rule |
| **Misattributed** | the content is right, but it is credited to the wrong department, body or document |
| **Unverifiable** | nothing in the knowledge base confirms or refutes it (made up, or about another model) |

Each claim comes with its evidence, an explanation, a suggested correction and a trust score. The
results appear live in a React dashboard and can be exported as JSON or PDF.

> The dataset is **synthetic** research data. It is not real Foxconn or Apple data.

## Documentation

| File | What it covers |
|---|---|
| [`APPLICATION_SETUP.md`](APPLICATION_SETUP.md) | Step-by-step installation and running, with a sample input |
| [`PROJECT_SUMMARY.md`](PROJECT_SUMMARY.md) | One-page overview: what was built, algorithms, metrics |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Components, data flow, algorithms and design decisions |
| [`docs/EVALUATION.md`](docs/EVALUATION.md) | Datasets, all results, baselines, ablations, limitations |
| [`docs/MONGODB.md`](docs/MONGODB.md) | MongoDB Atlas collections, indexes and setup |
| [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) | What is done, what is partial, and open items |
| [`experiments/retrieval/OBSERVATIONS.md`](experiments/retrieval/OBSERVATIONS.md) | Retrieval experiments from the first version |

## Quick start

These steps are for Windows PowerShell. The full instructions, including macOS and Linux and the
optional MongoDB setup, are in [`APPLICATION_SETUP.md`](APPLICATION_SETUP.md).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
cd frontend; npm install; npm run build; cd ..
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Then open http://127.0.0.1:8000. MongoDB is optional: without it, the app runs fully in memory and
gives the same verdicts.

## Technology

| Layer | Technology |
|---|---|
| Backend | Python 3.12, FastAPI, Uvicorn, WebSocket |
| Models | `all-MiniLM-L6-v2` sentence embeddings; `cross-encoder/nli-deberta-v3-small` NLI (Hugging Face) |
| Search | BM25 (`rank-bm25`) or Atlas Search; vector search (NumPy) or Atlas Vector Search; Reciprocal Rank Fusion |
| Database | MongoDB Atlas (optional); in-memory store as fallback |
| Frontend | React 19 + Vite 6 |
| Other | scikit-learn (domain-router baselines, calibration), pypdf / openpyxl / pandas (data loading), reportlab (PDF export), pytest |

## Results at a glance

| Measurement | Result |
|---|---|
| Claim verification on the eval_claims test split (301 claims): macro-F1, full system vs vector + NLI baseline | **0.935** vs 0.503 |
| Hallucination detection precision / recall (same split) | **0.994 / 0.952** |
| Same split, first blind run (before any fixes) | macro-F1 0.837, P / R 0.855 / 0.958 |
| Blind hand-written answers (42 answers, 112 claims, run once): claim extraction P / R | 0.961 / 0.875 |
| Blind hand-written answers: verdict accuracy / response-level detection P / R | 0.804 / 0.889 / 0.960 |
| Retrieval Recall@5 (hybrid) | **1.000** |
| Domain classification macro-F1 (retrieval router) | **0.887** |

The eval_claims test split was used more than once, so it is **not blind**. The blind hand-written
set is the most realistic test. See [`docs/EVALUATION.md`](docs/EVALUATION.md) for details.

## Project layout

```
app/
  main.py            FastAPI app: validate, jobs, WebSocket stream, export, search explorer, dashboard
  jobs.py            job queue (one in-process worker), storage (MongoDB or JSON), WebSocket fan-out
  report.py          PDF export
  config.py          settings from .env
  kb/                knowledge-base loader (documents, facts, passages), source names, number/unit parsing
  retrieval/         LocalStore (in memory) and MongoStore (Atlas): lookup, BM25, vector, hybrid; embedder
  verify/            claim extraction, concepts, domain router, NLI, verifier engine, trust, metrics, pipeline
  services/, models/ first-version ingestion and vector-search endpoints (kept, not used by the verifier)
frontend/            React dashboard (src/App.jsx)
scripts/             MongoDB setup, evaluation, smoke test, parity check, first-version experiment scripts
experiments/
  verification/      evaluation datasets, frozen verifier_config.json, result reports
  retrieval/         first-version retrieval benchmark and observations
tests/               pytest unit and regression tests (51)
data/raw/            the synthetic dataset (included in the project archive; not in Git)
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests          # 51 tests, about 10 s
.\.venv\Scripts\python.exe scripts\smoke_api.py     # end-to-end checks; the server must be running
```

## Main limitations

- The data is synthetic and covers only the base iPhone 17.
- Claim extraction is rule-based. Its recall on unseen answers is 0.875.
- All evaluation sets were written by the project author. No independent test set exists yet.
- Jobs run on a single in-process worker, not on Celery + Redis.

The full list is in [`docs/EVALUATION.md`](docs/EVALUATION.md#known-limitations) and
[`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md).

## Not included in the archive or Git

`.env` (credentials), `.venv/`, `.cache/` (embedding cache, rebuilt automatically), `.data/` (local
job history), `frontend/node_modules/` and `frontend/dist/` (recreated by `npm install` and
`npm run build`).
