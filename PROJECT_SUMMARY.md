# Project Summary: Hallucination Detection for iPhone Product Information

## What the system does

An LLM writes an answer about the iPhone 17. The system:

1. **Breaks the answer into small claims.** For example, "6.3-inch OLED display with 120 Hz" becomes 3 separate claims.
2. **Finds evidence** for each claim in the knowledge base: product specs, internal departments and external bodies.
3. **Labels each claim** as:
   - **Supported**: the evidence agrees.
   - **Contradicted**: the evidence gives a different value, or the rule is outdated.
   - **Misattributed**: the fact is right, but it is credited to the wrong department or source.
   - **Unverifiable**: there is no evidence (made up, or about another model such as the iPhone 17 Pro).
4. **Shows the result** on a web dashboard with a trust score, the evidence, a suggested correction and JSON/PDF export.

## What was built

| Part | Details |
|---|---|
| Knowledge base | 188 documents, 472 facts and 1,564 text passages, read from the PDFs, Excel sheets, CSVs and text files |
| Database | MongoDB Atlas, with keyword and vector search indexes |
| Backend | Python FastAPI, with live results over WebSocket |
| Frontend | React dashboard: validate a response, compare search methods, view history |
| Evaluation | 546 labelled test claims, plus 82 hand-written LLM-style answers |
| Tests | 51 automated tests and an end-to-end API smoke test (`scripts/smoke_api.py`) |

## Algorithms used

**1. Three search methods, used together**
- **Lookup (exact match):** finds the fact by its attribute name, e.g. "battery capacity", in the database.
- **Inverted index (BM25 keyword search):** finds documents that contain the same words.
- **Vector search (sentence embeddings, all-MiniLM-L6-v2):** finds documents with similar meaning.
- Keyword and vector results are combined with **Reciprocal Rank Fusion (RRF)**.

**2. Our own algorithm: concept matching with value comparison**

Vector search alone fails here. "Battery is 3600 mAh" and "battery is 4000 mAh" look almost the same to it. So the system:
- matches the claim to the right fact by **attribute and subject** (battery report vs camera report);
- then **compares the values directly**, handling units (g/kg), rounding (98% ≈ 97.8%), yes/no and ranges.

**3. Natural Language Inference (NLI)**

For rule and policy sentences, a **DeBERTa-v3 cross-encoder** checks whether the evidence *supports* or *contradicts* the claim.

**4. Extra checks**
- **Source check:** compares "according to X" with the real source of the evidence.
- **Revision check:** catches claims that follow an old, replaced rule.
- **Domain router:** decides whether a claim is about product specs, an internal department or an external body. It does this by a vote over the retrieved documents.

## Metrics achieved

| Metric | Result | Target |
|---|---|---|
| Hallucination detection precision | **0.994** | ≥ 0.90 ✅ |
| Hallucination detection recall | **0.952** | ≥ 0.85 ✅ |
| Verification macro-F1 (4 labels) | **0.935** | – |
| Retrieval Recall@5 | **1.000** | ≥ 0.90 ✅ |
| Domain classification macro-F1 | **0.887** | ≥ 0.85 ✅ |

The detection and verification numbers come from a 301-claim test set that had already been run before these final numbers, so it was no longer unseen.

**Our method compared with simpler approaches** (same 301 test claims):

| Approach | Macro-F1 |
|---|---|
| Vector search only | 0.309 |
| Vector search + NLI | 0.503 |
| **Our full system** | **0.935** |

**On new, unseen hand-written answers** (42 answers, 112 claims; the most realistic test):
- Claim extraction: precision 0.961, recall 0.875
- Correct verdict for 80% of claims
- Responses containing a hallucination were flagged with precision 0.889 and recall 0.960

## Limitations

- All data is synthetic and covers only the iPhone 17.
- The test sets were written by the project author, so a test set written by someone else would be fairer.
- Some made-up features get "contradicted" instead of "unverifiable". They are still flagged, just with the wrong label.

- Claims are extracted with rules, not an LLM. Some claims that are fused together in the text are missed.
- Jobs run on one in-process worker thread, not on a distributed queue such as Celery + Redis.

Full details: `README.md`, `APPLICATION_SETUP.md`, `docs/ARCHITECTURE.md` and `docs/EVALUATION.md`.
