"""Do MongoDB Atlas and the in-memory store give the same verdicts?

  python scripts/check_store_parity.py [--split dev] [--limit N]

Runs the frozen verifier over the evaluation claims twice, once on LocalStore and once on
MongoStore (same KB, embeddings, NLI model and config), and reports verdict agreement, the
accuracy of each, and every claim on which they differ.  Read-only on MongoDB.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import DATASET_ROOT, VERIFIER_CONFIG  # noqa: E402
from app.kb.loader import build_knowledge_base  # noqa: E402
from app.retrieval.embedder import get_embedder  # noqa: E402
from app.retrieval.mongo_store import MongoStore  # noqa: E402
from app.retrieval.store import LocalStore  # noqa: E402
from app.verify.domain import build_classifier  # noqa: E402
from app.verify.engine import Verifier, VerifierConfig  # noqa: E402
from app.verify.nli import get_nli  # noqa: E402
from scripts.evaluate import DATA, run_verifier  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    saved = json.loads(VERIFIER_CONFIG.read_text("utf-8"))
    claims = [c for c in json.loads((DATA / "eval_claims.json").read_text("utf-8")) if c["split"] == args.split]
    if args.limit:
        claims = claims[: args.limit]
    kb = build_knowledge_base(DATASET_ROOT)
    emb = get_embedder(saved["embedding_model"])
    clf = build_classifier(kb, saved.get("domain_classifier", "tfidf"), emb, LocalStore(kb, emb))
    nli = get_nli()
    out = {}
    for name, store in (("local", LocalStore(kb, emb)), ("mongo", MongoStore(kb, emb))):
        t = time.time()
        res = run_verifier(Verifier(store, nli, clf, VerifierConfig.load()), claims)
        out[name] = res
        acc = sum(r["verdict"] == c["label"] for r, c in zip(res, claims)) / len(claims)
        print(f"{name}: accuracy {acc:.3f} on {len(claims)} {args.split} claims, {time.time() - t:.0f}s")
    diff = [(c, a, b) for c, a, b in zip(claims, out["local"], out["mongo"]) if a["verdict"] != b["verdict"]]
    print(f"verdict agreement: {1 - len(diff) / len(claims):.3f} ({len(diff)} differ)")
    for c, a, b in diff:
        print(f"  - {c['claim']}\n      gold={c['label']} local={a['verdict']} mongo={b['verdict']}")


if __name__ == "__main__":
    main()
