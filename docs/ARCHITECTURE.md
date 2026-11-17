# Architecture

## 1. Overview

```
                    ┌──────────────── React dashboard (frontend/) ─────────────────┐
                    │ Validate a response · Lookup patterns · History · JSON/PDF   │
                    └───────────────┬───────────────────────────▲──────────────────┘
                     POST /api/v1/jobs                           │ WebSocket /ws/jobs/{id}
                                    ▼                            │ (one message per finding)
┌─────────────────────────── FastAPI (app/main.py) ─────────────────────────────────┐
│ JobManager (app/jobs.py): queue → single worker thread → persist → push           │
│        │                                                                          │
│        ▼                                                                          │
│ Pipeline (app/verify/pipeline.py)                                                 │
│   1 extract claims ─► 2 route domain ─► 3 verify each claim ─► 4 trust + summary  │
│                                │                                                  │
│            Evidence store: LocalStore (memory)  or  MongoStore (Atlas)            │
│            lookup · BM25 keyword · vector · hybrid (RRF)                          │
└───────────────────────────────────────────────────────────────────────────────────┘
        ▲ built at startup from the dataset (app/kb/loader.py)
```

## 2. Data flow

**At startup** (`Pipeline.build`, about 30–60 s):
1. `app/kb/loader.py` reads the synthetic dataset from `DATASET_ROOT`. It produces:
   - **188 documents** (PDF and TXT), each with a bucket, source entity, type and revision;
   - **472 facts**: Parameter / Value / Unit rows from PDF tables, xlsx mirrors (used as aliases),
     structured CSVs and revision statements;
   - **1,564 passages**: one sentence per fact plus prose chunks of policies and procedures.
2. The embedder (`all-MiniLM-L6-v2`, 384 dimensions) encodes the passages. The result is cached in
   `.cache/embeddings/`.
3. The store is chosen. With `STORE_BACKEND=auto`, it is **MongoStore** when `MONGODB_URI` is set,
   reachable and loaded. Otherwise it is **LocalStore**.
4. The domain router, the NLI model and the frozen thresholds in
   `experiments/verification/verifier_config.json` are loaded.

**Per request:**
1. The dashboard posts the answer to `/api/v1/jobs` and opens a WebSocket.
2. The worker thread runs `Pipeline.validate`. Each finding is pushed to the WebSocket as soon as
   it is ready.
3. The finished job is saved: as a JSON file in `.data/jobs/` always, and also in the Atlas `jobs`
   and `findings` collections when MongoStore is used.
4. `GET /api/v1/jobs/{id}/export?format=json|pdf` produces a report (PDF via reportlab).

`POST /api/v1/validate` does the same thing synchronously and returns the whole job.

## 3. Algorithms

### 3.1 Claim extraction (`app/verify/claims.py`, rule-based)
1. Split the answer into sentences, and keep only the factual ones.
2. Split each sentence into clauses. A clause that starts with a determiner keeps its own subject.
3. Split at **value boundaries**: "6.3-inch … with 120 Hz" becomes two claims. A unit is carried
   over to the next value ("12 and 48 MP"), and "of which" phrases are handled.
4. Split at **concept boundaries**, using the knowledge base's own attribute names, and split
   descriptors ("6.3-inch OLED display" becomes size + panel type). A condition guard keeps
   "if/when" clauses whole.
5. An attribution ("according to X") applies to every claim in its sentence.

### 3.2 The three lookup patterns (`app/retrieval/`)

| Pattern | LocalStore | MongoStore (Atlas) | Good at | Fails at |
|---|---|---|---|---|
| 1 Exact lookup | dict on normalised attribute key | `find` on the `attribute_keys` index | exact, explainable | needs the claim mapped to a key first |
| 2 Inverted index (BM25) | `rank-bm25` | Atlas Search `$search` (`evidence_text`) | exact terms, IDs, numbers | paraphrases ("weighs" vs *Target mass*) |
| 3 Vector search | NumPy cosine | `$vectorSearch` (`evidence_vector`) | paraphrases, meaning | **similar ≠ true**: "3600 mAh" and "4000 mAh" embed almost identically |

**Hybrid** combines the results of patterns 2 and 3 with Reciprocal Rank Fusion (k = 60).

### 3.3 Concept-anchored verification (`app/verify/engine.py`, the main contribution)

Vector similarity cannot tell a right value from a wrong one, so verification has two paths:

**Fact path.** Used when the claim names a known attribute.
- *Concept resolution*: the claim is matched to fact candidates by attribute name, xlsx aliases
  and a synonym lexicon (`app/verify/concepts.py`). A unit can also identify the attribute
  ("6.1-inch" → screen size).
- *Subject consistency*: attributes shared by several reports must agree on the subject
  (battery vs camera "pass rate"). "Units passed" alone appears in 9 reports.
- *Value comparison*. Values are compared directly, never through embeddings. This handles:
  - unit conversion (g/kg, GHz/MHz);
  - rounding to the claim's precision (98% = 97.8%, but 97% ≠ 97.8%);
  - yes/no values with negation;
  - ranges and dimensions;
  - step order and frequencies.

  Each value in a compound claim is judged separately.
- The result is *supported* or *contradicted*, with the correct value as the suggested correction.

**Text path.** Used for rules and procedures.
- Hybrid retrieval of the top 6 passages. Retrieval is boosted towards the bucket the domain
  router predicts, and towards documents the claim names.
- The **NLI** cross-encoder `nli-deberta-v3-small` scores the claim against each sentence and
  sentence pair. Each premise is prefixed with the document type.
- Guards stop similar-but-irrelevant evidence from deciding the verdict:
  - **key-term guard**: the evidence must contain at least 40% of the claim's key terms;
  - **subject guard**;
  - **same-document precedence**.
- **Revision check**: a claim that matches a superseded revision but not the current one is
  *contradicted (outdated)*.

**Attribution check** (`app/kb/sources.py`). For a supported claim, the source the claim names
("according to X", "X reported", a document ID) is compared with the source of the supporting
evidence. A mismatch gives *misattributed*, and the correct source is suggested. Source words are
recognised only inside these attribution phrases, so topic words such as "logistics on-time rate"
are not mistaken for a source.

**Scope check.** Claims about other models (iPhone 17 Pro and similar) are *unverifiable
(out_of_scope)*.

### 3.4 Domain router (`app/verify/domain.py`)
Routes each claim to one of three buckets: `product_specs`, `internal_departments` or
`external_bodies`. The router in use runs a hybrid search and takes a majority vote over the
buckets of the top 3 passages; test macro-F1 is 0.887. TF-IDF and embedding classifiers with
logistic regression are kept as baselines (0.65–0.69). The router **boosts** retrieval rather than
filtering it, because a wrong hard filter would lose the evidence entirely.

### 3.5 Trust score (`app/verify/trust.py`)
- **Claim trust** = confidence for a *supported* claim, and 1 − confidence for any other verdict.
- **Response trust** = the mean of the claim trust scores.
- **Risk**: *low* when trust ≥ 0.8 and nothing is flagged, *medium* when trust ≥ 0.6, otherwise
  *high*.

An isotonic calibration map is fitted on dev and stored in the config, but it is **disabled**
because it made calibration worse on test (see EVALUATION.md). The confidence is therefore the
verifier's raw confidence.

## 4. Storage (MongoDB Atlas, database `foxconn_iphone_kb`)

| Collection | Contents | Used for |
|---|---|---|
| `products`, `documents` | product record; 188 document records | metadata |
| `facts` | 472 facts + `attribute_keys` (B-tree index `lookup`) | pattern 1 |
| `evidence` | 1,564 passages with a 384-d `embedding` field | patterns 2 and 3 (two search indexes) |
| `jobs`, `findings` | validation runs and per-claim results | history, audit |
| `eval_claims`, `audit_log` | evaluation set; setup runs | evaluation, traceability |

There is one `evidence` collection with a `bucket` field, not three per-bucket collections. An M0
cluster allows only 3 search indexes in total, and the bucket filter inside `$vectorSearch` has the
same effect. Even in Atlas mode, the fact table is also kept in memory for concept matching; exact
lookup and both searches go to Atlas. Atlas and in-memory verdicts agree on 245/245 dev claims.

## 5. Module map

| Module | Role |
|---|---|
| `app/main.py` | REST + WebSocket API; serves `frontend/dist` at `/` |
| `app/jobs.py` | job queue (one worker thread), JSON / MongoDB persistence, WebSocket fan-out |
| `app/kb/loader.py`, `sources.py`, `text_utils.py` | knowledge-base build; source entities and attribution; numbers and units |
| `app/retrieval/store.py`, `mongo_store.py`, `embedder.py` | the two stores (same interface); embedding with disk cache |
| `app/verify/claims.py`, `concepts.py`, `domain.py`, `nli.py`, `engine.py`, `trust.py`, `pipeline.py`, `metrics.py` | the verification pipeline and evaluation metrics |
| `app/report.py` | PDF report |
| `app/services/`, `app/models/` | first-version chunking, ingestion and `/api/v1/vector/*` endpoints (kept, not used by the verifier) |
| `frontend/src/App.jsx` | dashboard |

## 6. Design choices and alternatives

| Alternative | Implemented | Reason |
|---|---|---|
| Celery + Redis job queue | in-process single worker + WebSocket | no Redis needed; the submit → stream → store interface is the same, so Celery can replace the executor |
| spaCy / LLM-based claim splitting | deterministic rules | reproducible, no API key or extra model; quality is measured (extraction P/R) |
| three vector collections | one collection + bucket filter | Atlas M0 search-index limit |
| WeasyPrint PDF | reportlab | WeasyPrint needs GTK libraries on Windows |
| router as a hard filter | soft boost | a wrong hard filter loses the evidence; earlier retrieval experiments showed no gain from hard routing |
| NLI `deberta-v3-base` | `deberta-v3-small` | no gain on dev and twice as slow |
