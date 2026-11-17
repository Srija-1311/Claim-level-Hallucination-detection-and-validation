# Evaluation

All numbers come from `scripts/evaluate.py` runs. Their full reports, including every error, are
in `experiments/verification/results/`. Nothing below is estimated.

**Metrics used.**
- *Detection precision / recall*: "hallucinated" (any verdict other than supported) is the
  positive class.
- *Macro-F1*: the mean of the per-verdict F1 scores over the 4 verdicts.
- *Recall@k / MRR*: whether the gold document is among the top k retrieved, and the mean
  reciprocal rank of the first gold document.
- *ECE / Brier*: calibration of the confidence values.

**Reproduce.**
- `scripts/build_eval_claims.py` builds the claim set (deterministic, seed 17).
- `scripts/evaluate.py --stage dev` tunes the thresholds and freezes them. A full tuning run takes
  hours on a CPU; `--no-tune` re-freezes with the existing thresholds. Without `--no-freeze` it
  **overwrites** `verifier_config.json`.
- `scripts/evaluate.py --stage test` reports with the frozen config. It takes about 20 minutes
  on a CPU.
- `scripts/eval_extraction.py` measures claim extraction only.

## Data

| Set | File | Size | Role |
|---|---|---|---|
| eval_claims dev | `datasets/eval_claims.json` (`split=dev`) | 245 claims | tuning |
| eval_claims test | same (`split=test`) | 301 claims | reported; **no longer blind** (run 3 times, see history) |
| natural dev | `datasets/natural_responses.json` | 40 responses, 131 gold claims | extraction/end-to-end development (was the test set in round 1) |
| **natural blind v2** | `datasets/natural_blind_v2.json` | 42 responses, 112 gold claims | **blind**: written before any round-2 run on it, run once. SHA-256 `80df6bdba567fb3053eda0aa6dbe55ee1af7501637c99ca2ad7c9cec31daff95`, unchanged before and after the run |

eval_claims contains 546 claims (correct 234, wrong value 177, misattributed 83, fabricated 36,
outdated 4, other model 12). They are split by document family, and dev and test use different
phrasing templates. The natural sets are hand-written LLM-style answers with gold atomic claims.

**Independence caveat.** The author of the system also wrote every evaluation set. The blind set
was written *before* it was evaluated, but not by an independent person, and the corpus is small
and synthetic. A set written by someone else, or real LLM outputs, would be a stronger test.

## Final results (round 2, frozen config `verifier_config.json`)

Report: `results/test_20261026_143421.md`. Dev freeze: `results/dev_20261026_141709.md`.

### Claim verification: eval_claims test split (301 claims, not blind)

| configuration | accuracy | macro-F1 | detection P | detection R |
|---|---|---|---|---|
| B1 vector similarity only | 0.488 | 0.309 | 0.867 | 0.157 |
| B2 vector + NLI (standard RAG-style baseline) | 0.664 | 0.503 | 0.795 | 0.771 |
| B5 hybrid + NLI + misattribution | 0.757 | 0.702 | 0.847 | 0.904 |
| B6 hybrid + NLI + guards (no lookup) | 0.787 | 0.736 | 0.846 | 0.928 |
| **Full system** | **0.950** | **0.935** | **0.994** | **0.952** |

Per verdict (full system):

| verdict | precision | recall | F1 | n |
|---|---|---|---|---|
| supported | 0.944 | 0.993 | 0.968 | 135 |
| contradicted | 0.958 | 0.911 | 0.934 | 101 |
| misattributed | 1.000 | 0.976 | 0.988 | 41 |
| unverifiable | 0.870 | 0.833 | 0.851 | 24 |

By type (accuracy): correct 0.993, wrong value 0.909, misattributed 0.976, fabricated 0.778,
outdated 1.00 (2/2), other model 1.00.

Ablations (macro-F1): full 0.935; − subject consistency 0.917; − key-term guard 0.867;
− misattribution check 0.658; − revision check 0.933; − router 0.935; keyword-only
retrieval 0.925; vector-only 0.927. The project targets (detection precision ≥ 0.90, recall
≥ 0.85) are met on this split (0.994 / 0.952), but it is no longer blind.

### Blind natural responses (natural_blind_v2, end to end, run once)

| metric | value |
|---|---|
| claim extraction precision / recall / F1 | 0.961 / 0.875 / 0.916 |
| verdict accuracy (missed gold claims count as errors) | 0.804 |
| verdict macro-F1 | 0.829 |
| claim-level hallucination detection P / R | 0.628 / 0.964 |
| response-level hallucination detection P / R | 0.889 / 0.960 |

This is the most realistic number in the project. Of the 22 errors on 112 claims, 14 are
extraction misses: a gold claim fused into a neighbouring predicted claim, so it is not matched
one-to-one. The scoring also counts a missed claim as a false flag, which is why claim-level
precision is low while response-level precision is 0.889. The other 8 are verification errors,
listed in the report. Examples: "minor defect threshold is 1.5%" accepted (1.5% is the *major*
threshold), "Rework is capped at 2%" and "Stress tests last 8 hours" contradicted though true,
"Face ID" labelled contradicted instead of unverifiable.

### Retrieval (eval_claims test, document level)

| method | R@1 | R@5 | MRR@5 |
|---|---|---|---|
| 1 lookup (concepts only) | 0.736 | 0.762 | 0.748 |
| 2 keyword / BM25 | 0.953 | 1.000 | 0.975 |
| 3 vector (all-MiniLM-L6-v2) | 0.791 | 0.928 | 0.845 |
| hybrid (RRF) | 0.917 | **1.000** | 0.953 |

Target Recall@5 ≥ 0.90: met. Lookup answers fact claims only (R@5 = 1.00 on them) by design.

### Domain classification (3 buckets, eval_claims test)

| router (claim text only) | accuracy | macro-F1 |
|---|---|---|
| TF-IDF + LR (round 1 baseline) | 0.841 | 0.694 |
| embedding + LR (round 1 selected) | 0.764 | 0.645 |
| TF-IDF / embedding + LR trained with document context | 0.821 / 0.714 | 0.665 / 0.594 |
| **retrieval router** (bucket vote of top-3 hybrid passages; selected on dev: 0.911) | **0.904** | **0.887** |
| ensemble (TF-IDF ctx + retrieval) | 0.904 | 0.855 |
| full system: bucket of the evidence found (dashboard badge) | 0.973 | 0.964 |

Target macro-F1 ≥ 0.85: met by the retrieval router (0.887), which is now used.

Why the old router failed: the *external bodies* class collapsed (F1 0.07–0.33). External-body
facts read like internal ones ("Records compliant is 441 records"); what identifies them
(regulatory, logistics partners, certification labs) is metadata, not passage text. Adding that
context to the training text did not help (0.665). Voting over the KB passages that the claim
retrieves did (external-body F1 0.87 on dev).

### NLI model comparison (dev only; the test split was not used for this choice)

| | eval_claims dev macro-F1 (frozen thresholds) | default thresholds | natural dev accuracy | resp-level P | time |
|---|---|---|---|---|---|
| **nli-deberta-v3-small** (kept) | 0.983 | 0.951 | 0.901 | 0.923 | 1× |
| nli-deberta-v3-base | 0.983 | 0.964 | 0.893 | 0.889 | ~2× |

The base model shows no measured benefit on the tuned system, is slightly worse end to end on
natural dev, and is twice as slow, so the small model stays.

### Calibration

Raw confidence ECE 0.017 (Brier 0.052) on test. Isotonic regression fitted on dev made it worse
(0.031), so calibration stays disabled (`apply_calibration: false`).

## What changed in round 2, and its measured effect

| change | measured on | before → after |
|---|---|---|
| retrieval-based domain router | test router macro-F1 | 0.645 → 0.887 |
| claim extraction: clause splits, unit carry-over, "of which", descriptor split ("6.3-inch OLED"), condition guard | natural dev recall (P) | 0.840 (0.991) → 0.954 (1.000) |
| bug: `normalize_value_text` glued "LPDDR5X RAM" into "lpddr5xram" | natural dev | fixed (regression test) |
| bug: numbers inside text values compared across units ("22 °C" vs "6.3-inch OLED") | natural dev | fixed (regression test) |
| unit-based attribute choice when one attribute matches clearly best; frequency comparison; specific-attribute tie-break | natural dev accuracy | 0.786 → 0.901 (with the extraction changes) |
| all of the above | eval_claims test macro-F1 | 0.940 → 0.935 (one claim each way) |

The eval_claims verification score did not improve. On each split one fabricated claim with a
frequency word ("a **quarterly** sustainability audit") is now matched to an audit-frequency fact
and labelled *contradicted* instead of *unverifiable*. It is still flagged, but with the wrong type.

## History of the test split (why it is no longer blind)

| run | macro-F1 | detection P / R | note |
|---|---|---|---|
| round 1 blind (`test_20261026_110412`) | 0.837 | 0.855 / 0.958 | first and only blind run |
| round 1 post-hoc (`test_20261026_114803`) | 0.940 | 0.994 / 0.946 | after fixing general bugs found in the blind run |
| round 2 (`test_20261026_143421`) | 0.935 | 0.994 / 0.952 | round-2 changes were developed on dev data only |

## MongoDB integration

* `scripts/setup_mongo.py`: 188 documents, 472 facts, 1,564 evidence passages, 546 eval claims;
  both search indexes READY; the `$vectorSearch` check ("iPhone 17 processor" → `PSP-IP17-PRC-001` in the top 5) passed; vector top-5 parity with the
  offline store 1.0 on 5 queries.
* `scripts/check_store_parity.py --split dev`: verdicts on Atlas vs in-memory **agree on 245/245**
  dev claims (accuracy 0.988 both).
* `scripts/smoke_api.py`: 32/32 end-to-end checks against the API running on Atlas. Jobs and
  findings were persisted in `jobs` / `findings`.

## Known limitations

* "487 **of 500** units passed" stays one claim; a correct 487 can mask a wrong total.
* Fabricated claims that share a unit or a frequency word with a real attribute ("256 GB of
  storage" vs 8 GB RAM; "quarterly sustainability audit") are labelled *contradicted*, not
  *unverifiable*.
* NLI (DeBERTa-v3-small) can entail negated rules ("release decisions can be inferred from an
  incomplete inspection record" came out *unverifiable* instead of *contradicted*).
* Extraction is rule-based; fused descriptors in free text still cost recall (0.875 blind).
* The KB covers only the base iPhone 17; other models are always *unverifiable*.
* One author wrote the system and all evaluation sets.
