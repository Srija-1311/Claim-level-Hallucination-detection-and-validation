# Retrieval experiments: observations

Record of what was tested, what was found, and what was not verified. It replaces the
older `evaluate_retrieval_*` scripts, their result files and the connectivity test
scripts, which were removed from the repository.

Metrics are document-level (a query is a hit if any gold document is in the top k);
MRR is over the top 5.

## 1. Corpus audit (182 text documents; structured data excluded)

| Bucket | Documents | Typical length |
|---|---|---|
| unstructured | 116 | ~440 words |
| internal_departments | 27 | ~94 words |
| product_specs | 21 | ~92 words |
| external_bodies | 18 | ~92 words |

* 71% of long sentences occur in more than one document (templated text).
* 98 of 182 documents have a near-twin with TF-IDF cosine > 0.8 (median nearest-neighbour 0.82;
  23 above 0.9). Twin documents such as `CMP-IP17-TRC-001/002` differ only in the document type and a
  "centered on …" phrase.
* 20 unstructured documents have < 20% unique sentences; internal documents ~39% unique,
  external ~50%, product specs ~100%.
* Internal and external documents are short parameter tables; only metadata and parameter
  names distinguish them. Several internal "procedure" documents are generic
  (`Step 1 Input/document verification pass/fail`).
* No two documents have identical bodies once ID/type/topic lines are removed.
* `document_registry_final.csv` has 106 rows: 66 match text documents, 40 point at spreadsheet/CSV
  files; the 116 unstructured documents are not in the registry.
* Every gold document in the original 35-query set exists in the corpus.

## 2. Chunker bug (fixed in `app/services/chunking.py`)

`parse_parameter_table` handled only the first Parameter/Value/Unit table. In the 22 documents
with two tables (e.g. `PSP-IP17-PRC-002`) the second table's rows were misaligned, producing
facts such as "Unit is Boot sequence failure 4". The parser now reads every table, records the
table title and ends a table at prose. After the fix: 432 rows from all documents, none
suspicious. `tests/test_chunking.py` guards this.

## 3. Original 35-query benchmark (v1): history

All with all-MiniLM-L6-v2, `table_section`, top-5:

| Experiment | R@1 | R@3 | R@5 | MRR | nDCG@5 |
|---|---|---|---|---|---|
| Baseline | 0.629 | 0.771 | 0.771 | 0.686 | 0.707 |
| Special-heading chunking | 0.629 | 0.771 | 0.771 | 0.686 | 0.707 |
| Query expansion (manual synonyms) | 0.657 | 0.743 | 0.771 | 0.701 | 0.719 |
| Cross-encoder rerank of top 30 | 0.600 | 0.771 | 0.829 | 0.704 | 0.726 |
| Oracle bucket filter (**not** an inference-time result) | 0.857 | 0.943 | 0.971 | 0.896 | 0.915 |

* Candidate Recall@30 was 0.971, so ranking, not recall of candidates, was the limit.
* The reranker raised Recall@5 but lowered Recall@1 and MRR. Its stored `failure_count`
  was wrong: 0.829 × 35 = 29 hits, i.e. six misses.
* Prose chunking and query expansion did not change which queries failed.

## 4. Grid runs on the 35-query benchmark (22 Oct)

Files: `results/grid_20261022_123342_minilm_only.md`, `results/grid_20261022_123652_all_models.md`.

* Best end-to-end Recall@5 = **0.943 (33/35)**, 95% CI 0.86–1.00:
  e5-small dense with `words:400:50+ctx`; gte-small hybrid with `words:400:50+ctx`;
  e5-small hybrid with `words:200:30`.
* Everything from 0.914 to 0.943 is a difference of one query. **No configuration can be declared the
  winner on 35 queries.**
* No router (centroid or leave-one-out logistic regression) beat "no router" end to end.
  Oracle routing reached 1.00, but that is an upper bound only.
* BM25 rows are identical across models (BM25 does not use the embedding), so they are
  duplicates in the leaderboard.
* The `+ctx` prefix (document type | department | topic) gave higher MRR for e5 and MiniLM
  (e.g. e5 hybrid `words:200:30`: 0.839 → 0.871 MRR) but not a consistent Recall@5 gain
  (0.943 → 0.914, one query).
* 400-word windows were truncated for 21–24% of chunks by the 512-token (e5/gte) or
  256-token (MiniLM) limit and still ranked at the top; with one query of difference this is not
  evidence either way.
* Best-config failures were Q018 and Q024, both label problems (next section).

## 5. Label problems in the 35 human queries

* **Q024** "How is a supplier qualified?" had gold `INT-IP17-PRC-001`, which contains no
  qualification content. Correct answer: `PROC-IP17-SUP-001` (Supplier Qualification Procedure).
* **Q018** "What is checked during incoming quality inspection?": `QIP-IP17-IQC-001` (Incoming
  Component Inspection Procedure) is also valid.
* **Q022** "What procedure governs manufacturing operations?": about a dozen manufacturing
  procedures qualify; the query is diffuse, not a single-gold query.
* **Q030** failed under BM25 because "qualified" does not match "qualification". Dense models
  are expected to handle it.

## 6. Negative result: stemming

Porter stemming in BM25 lowered Recall@5 (0.914 → 0.857 for `words:200:30+ctx`,
0.914 → 0.886 for `table_section+ctx`) and did not fix Q030 (Porter maps "qualified" and
"qualification" to different stems). Not adopted.

## 7. Benchmark v2 (`datasets/retrieval_benchmark_v2.json`)

476 queries (457 answerable, 19 with no answer in the corpus), built by
`scripts/build_retrieval_benchmark.py` with labels computed from the corpus:

| Slice | Queries |
|---|---|
| human (v1, corrected) | 35 |
| param_scoped | 107 |
| param_unscoped | 56 |
| value_lookup | 40 |
| focus_phrase | 219 |
| unanswerable | 19 |

Ambiguity: 413 unambiguous, 43 multi-gold, 1 diffuse, 19 none. Splits are by document family:
dev 246 / val 87 / test 143 (126 unambiguous answerable test queries); no family appears in two
splits; no duplicate query text.

**Finding:** BM25 alone scores Recall@5 ≈ 0.99 on v2 (`table_section+ctx` 0.989,
`words:200:30+ctx` 0.991 on 457 answerable queries; per slice 0.98–1.00). Generated queries reuse
the documents' vocabulary, so v2 is useful for leak-free splits and regression checks but
**cannot rank embedding models**. Only the human slice discriminates (BM25: 0.91–0.94).
Hard, paraphrased queries (M1) are required.

## 8. How the harness was checked

* `scripts/retrieval_experiments.py` reproduced the user's own grid result offline for BM25
  (`words:200:30+ctx`: Recall@5 0.914, MRR 0.870).
* Checked by hand-computed cases: Recall/MRR/nDCG, BM25 weights, RRF fusion, hard and soft
  router, centroid router, chunking-spec parsing, embedding cache hit on a second run,
  E5/BGE prefixes, truncation percentage, reranker rows.
* Smoke-tested on a small synthetic corpus and on the real corpus with the v2 benchmark using a
  stand-in embedder (plumbing only; those dense numbers are meaningless).

## 9. Not verified

* Dense/hybrid results on the v2 benchmark (no model weights in the analysis environment).
* MongoDB Atlas ingestion and `$vectorSearch` after the chunker fix.
* The structured-data loaders and `_ingest_structured_sentences`.
* Anything in the user's local copy that differs from the 14 Oct ZIP.

## 10. Removed from the repository (superseded or dead)

`scripts/evaluate_retrieval.py`, `evaluate_retrieval_bucket_compare.py`,
`evaluate_retrieval_chunking_compare.py`, `evaluate_retrieval_debug.py`,
`evaluate_retrieval_query_expansion.py`, `evaluate_retrieval_reranker.py`,
`diagnose_failed_chunks.py`, `retrieval_tune.py` (all replaced by `retrieval_experiments.py`);
`ingest_documents.py`, `ingest_documents_fixed.py` (standalone copies; the API uses
`app/services/ingestion_service.py`); `ingest_structured.py` (old PostgreSQL loader);
`test_embedding.py`, `test_vector_insert.py`, `test_vector_search.py` (manual smoke checks);
`app/database/mongodb.py` (unused duplicate of `app/services/mongo.py`);
`chunking.py.bak`, committed `__pycache__`, the old result JSON/CSV files (they embedded a
local absolute path).
