"""Claim-extraction precision/recall against hand-written gold atomic claims (no verification).

  python scripts/eval_extraction.py [--set natural_responses] [--show]

Matching is one-to-one on content-token overlap (scripts/evaluate.py:match_claims).  Use the
dev set (natural_responses) while changing the extractor; the blind set only at the end.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import DATASET_ROOT  # noqa: E402
from app.kb.loader import build_knowledge_base  # noqa: E402
from app.verify.claims import KBVocabulary, extract_claims  # noqa: E402
from scripts.evaluate import DATA, match_claims  # noqa: E402


def score(responses, extractor) -> dict:
    n_pred = n_gold = n_match = 0
    misses, extra = [], []
    for r in responses:
        pred = [c.text for c in extractor(r["response"])]
        gold = [g["text"] for g in r["claims"]]
        pairs = match_claims(pred, gold)
        n_pred, n_gold, n_match = n_pred + len(pred), n_gold + len(gold), n_match + len(pairs)
        mg, mp = {j for _, j in pairs}, {i for i, _ in pairs}
        misses += [(r["response_id"], g) for j, g in enumerate(gold) if j not in mg]
        extra += [(r["response_id"], p) for i, p in enumerate(pred) if i not in mp]
    p, rc = n_match / max(1, n_pred), n_match / max(1, n_gold)
    return {"precision": p, "recall": rc, "f1": 2 * p * rc / (p + rc) if p + rc else 0, "predicted": n_pred,
            "gold": n_gold, "matched": n_match, "misses": misses, "extra": extra}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="natural_responses")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    responses = json.loads((DATA / f"{args.set}.json").read_text("utf-8"))
    vocab = KBVocabulary(build_knowledge_base(DATASET_ROOT).facts)
    variants = {
        "sentences + values only": lambda t: extract_claims(t),
        "+ concept split": lambda t: extract_claims(t, vocab.has_concept),
        "+ concept split + descriptor split": lambda t: extract_claims(t, vocab=vocab),
    }
    for name, fn in variants.items():
        r = score(responses, fn)
        print(f"{name:38} P {r['precision']:.3f}  R {r['recall']:.3f}  F1 {r['f1']:.3f}  "
              f"({r['matched']}/{r['gold']} gold, {r['predicted']} predicted)")
    if args.show:
        print("\nmisses:", *r["misses"], sep="\n  ")
        print("\nunmatched predictions:", *r["extra"], sep="\n  ")


if __name__ == "__main__":
    main()
