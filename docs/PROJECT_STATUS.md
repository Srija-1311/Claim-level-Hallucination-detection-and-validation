# Project Status

✅ done · 🟡 partly done · ⬜ not started. All numbers come from [`EVALUATION.md`](EVALUATION.md).

| # | Milestone | Status | Evidence |
|---|---|---|---|
| 1 | Knowledge-base ingestion | ✅ | 188 documents, 472 facts and 1,564 passages, loaded into Atlas (`scripts/setup_mongo.py`). Both search indexes READY. Atlas and in-memory verdicts agree on 245/245 dev claims. |
| 2 | Evaluation sets | ✅ | 546 labelled claims (dev 245 / test 301), 40 natural dev answers, and a 42-answer blind set (`natural_blind_v2.json`, hash recorded). |
| 3a | Domain classifier (target macro-F1 ≥ 0.85) | ✅ | The retrieval router reaches **0.887** on test, up from 0.645. |
| 3b | Claim extraction | 🟡 | Recall 0.954 on dev and **0.875 on the blind set** (precision 0.961). It is rule-based and still misses claims that are fused together in the text. |
| 4 | Retrieval (target Recall@5 ≥ 0.90) | ✅ | Hybrid Recall@5 is 1.000 on test claims. |
| 5 | Detection (target precision ≥ 0.90, recall ≥ 0.85) | ✅ eval_claims · 🟡 blind | eval_claims test: P 0.994 / R 0.952, but the split is no longer blind (its first blind run gave 0.855 / 0.958). Blind natural set: response-level P 0.889 / R 0.960; claim-level P 0.628 / R 0.964. |
| 6 | Pipeline and API | ✅ | FastAPI + WebSocket streaming; jobs and findings stored in Atlas; `scripts/smoke_api.py` passes all its checks. |
| 7 | Dashboard and export | ✅ | React dashboard: claims, verdict badges, trust, evidence, corrections, lookup-pattern explorer, history; JSON and PDF export. |
| 8 | Evaluation, ablations and docs | ✅ | Baselines B1–B6, ablations, NLI model comparison, calibration analysis. |

## Not implemented or partial

- **Job queue**: one in-process worker thread instead of Celery + Redis.
- **Claim extraction** is rule-based. There is no spaCy or LLM splitter.
- **Calibration**: an isotonic map is fitted but disabled, because it made test calibration worse.
- **Scope**: only the base iPhone 17 is covered. Other models are always *unverifiable*.
- **No authentication** on the API or the dashboard. It is meant to run locally.
- **No independent test set.** All evaluation sets were written by the project author.

## Open items, in priority order

1. An **independent blind test**: 20–40 real LLM answers with gold labels, written by someone other
   than the author, in the `natural_blind_v2.json` format. Then run
   `scripts/evaluate.py --stage test`.
2. Split "X of Y units passed" into two claims. Today a correct X can hide a wrong Y.
3. Keep fabricated claims that share a frequency or unit word with a real attribute ("quarterly
   sustainability audit", "256 GB storage") *unverifiable* instead of *contradicted*.
4. An optional LLM-based claim splitter behind `extract_claims`, and Celery + Redis for deployment.
