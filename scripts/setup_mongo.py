"""Load the knowledge base into MongoDB Atlas and create the indexes the verifier needs.

Non-destructive: every write is an upsert keyed on an id, nothing is dropped, and existing
collections that this project does not use (e.g. an older `document_chunks`) are left alone.
Search indexes are created only when missing.

  python scripts/setup_mongo.py --inspect     list databases/collections/indexes, change nothing
  python scripts/setup_mongo.py               load + create indexes + verify
  python scripts/setup_mongo.py --verify      only run the verification queries

Needs MONGODB_URI in .env (never paste the URI into chat or commit it).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pymongo import ASCENDING, UpdateOne  # noqa: E402
from pymongo.operations import SearchIndexModel  # noqa: E402

from app.config import (  # noqa: E402
    DATASET_ROOT, EVIDENCE_COLLECTION, FACTS_COLLECTION, MONGO_DB_NAME, SEARCH_INDEX_NAME, VERIFIER_CONFIG,
)
from app.kb.loader import build_knowledge_base  # noqa: E402
from app.retrieval.embedder import get_embedder  # noqa: E402
from app.retrieval.mongo_store import VECTOR_INDEX, MongoStore  # noqa: E402
from app.retrieval.store import LocalStore, attribute_key  # noqa: E402
from app.services.mongo import get_client  # noqa: E402

PROJECT_COLLECTIONS = ["products", "documents", FACTS_COLLECTION, EVIDENCE_COLLECTION, "jobs", "findings",
                       "eval_claims", "audit_log"]


def inspect(db) -> None:
    client = db.client
    print("databases:", client.list_database_names())
    for name in sorted(db.list_collection_names()):
        coll = db[name]
        info = {"documents": coll.estimated_document_count(),
                "indexes": [i["name"] for i in coll.list_indexes()]}
        try:
            info["search_indexes"] = [(i["name"], i.get("type"), i.get("status")) for i in coll.list_search_indexes()]
        except Exception as exc:  # search indexes need Atlas
            info["search_indexes"] = f"unavailable: {exc.__class__.__name__}"
        print(f"  {MONGO_DB_NAME}.{name}: {info}")


def upsert(coll, key: str, rows: list[dict]) -> int:
    if not rows:
        return 0
    res = coll.bulk_write([UpdateOne({key: r[key]}, {"$set": r}, upsert=True) for r in rows], ordered=False)
    return res.upserted_count + res.modified_count


def load(db, kb, embedder) -> dict:
    counts = {}
    counts["products"] = upsert(db["products"], "product_id", [{
        "product_id": "IP17", "product_name": "iPhone 17", "product_family": "iPhone", "model_year": 2026,
        "synthetic_dataset_flag": True, "source_type": "synthetic"}])
    counts["documents"] = upsert(db["documents"], "document_id", list(kb.documents.values()))
    facts = []
    for f in kb.facts:
        row = dict(f)
        row["attribute_keys"] = sorted({attribute_key(n) for n in [f["attribute"]] + f["attribute_aliases"]})
        facts.append(row)
    counts["facts"] = upsert(db[FACTS_COLLECTION], "fact_id", facts)
    emb = embedder.encode_passages([p["search_text"] for p in kb.passages])
    evidence = []
    for p, e in zip(kb.passages, emb):
        row = dict(p)
        row["embedding"] = e.tolist()
        row["embedding_model"] = embedder.name
        evidence.append(row)
    counts["evidence"] = upsert(db[EVIDENCE_COLLECTION], "passage_id", evidence)
    claims_path = ROOT / "experiments" / "verification" / "datasets" / "eval_claims.json"
    if claims_path.exists():
        counts["eval_claims"] = upsert(db["eval_claims"], "claim_id", json.loads(claims_path.read_text("utf-8")))

    # referential checks MongoDB does not enforce
    doc_ids = set(kb.documents)
    orphans = [f["fact_id"] for f in kb.facts if f["document_id"] not in doc_ids]
    counts["orphan_facts"] = len(orphans)

    db[FACTS_COLLECTION].create_index([("product_id", ASCENDING), ("attribute_keys", ASCENDING)], name="lookup")
    db[FACTS_COLLECTION].create_index("fact_id", unique=True, name="unique_fact_id")
    db[EVIDENCE_COLLECTION].create_index("passage_id", unique=True, name="unique_passage_id")
    db["documents"].create_index("document_id", unique=True, name="unique_document_id")
    db["jobs"].create_index("job_id", unique=True, name="unique_job_id")
    db["findings"].create_index([("job_id", ASCENDING), ("claim_id", ASCENDING)], name="job_claim")
    return counts


def ensure_search_indexes(db, dims: int) -> dict:
    coll = db[EVIDENCE_COLLECTION]
    existing = {i["name"]: i for i in coll.list_search_indexes()}
    created = []
    if VECTOR_INDEX not in existing:
        coll.create_search_index(SearchIndexModel(
            name=VECTOR_INDEX, type="vectorSearch",
            definition={"fields": [
                {"type": "vector", "path": "embedding", "numDimensions": dims, "similarity": "cosine"},
                {"type": "filter", "path": "bucket"}, {"type": "filter", "path": "kind"},
                {"type": "filter", "path": "document_id"}, {"type": "filter", "path": "status"},
                {"type": "filter", "path": "is_current"},
            ]}))
        created.append(VECTOR_INDEX)
    if SEARCH_INDEX_NAME not in existing:
        coll.create_search_index(SearchIndexModel(
            name=SEARCH_INDEX_NAME, type="search",
            definition={"mappings": {"dynamic": False, "fields": {
                "search_text": {"type": "string", "analyzer": "lucene.english"},
                "bucket": {"type": "token"}, "kind": {"type": "token"}, "document_id": {"type": "token"},
            }}}))
        created.append(SEARCH_INDEX_NAME)
    return {"created": created, "existing": sorted(existing)}


def wait_ready(db, names: list[str], timeout: int = 300) -> None:
    coll = db[EVIDENCE_COLLECTION]
    start = time.time()
    while time.time() - start < timeout:
        status = {i["name"]: i.get("queryable", False) for i in coll.list_search_indexes()}
        if all(status.get(n) for n in names):
            return
        print("  waiting for search indexes to become queryable:", status)
        time.sleep(10)
    raise TimeoutError("search indexes did not become queryable in time")


def verify(kb, embedder) -> dict:
    mongo = MongoStore(kb, embedder)
    local = LocalStore(kb, embedder)
    out = {}
    q = "iPhone 17 processor"
    top = [p["document_id"] for p, _ in mongo.vector_search(q, 5)]
    out["phase1_vector_query"] = {"query": q, "top5": top, "pass": "PSP-IP17-PRC-001" in top}
    queries = ["battery nominal capacity", "QA/QC overall pass rate", "a retest result does not erase the original failure",
               "supplier qualification evidence", "final release revision requirements"]
    parity = []
    for q in queries:
        m = [p["passage_id"] for p, _ in mongo.vector_search(q, 5)]
        loc = [p["passage_id"] for p, _ in local.vector_search(q, 5)]
        kw = [p["document_id"] for p, _ in mongo.keyword_search(q, 5)]
        parity.append({"query": q, "vector_top5_overlap_with_offline": len(set(m) & set(loc)) / 5, "keyword_top5": kw})
    out["parity"] = parity
    out["lookup"] = [f["fact_id"] for f in mongo.lookup(["Nominal capacity"])]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    client = get_client()
    client.admin.command("ping")
    db = client[MONGO_DB_NAME]
    print(f"connected; database '{MONGO_DB_NAME}'")
    if args.inspect:
        inspect(db)
        return

    saved = json.loads(VERIFIER_CONFIG.read_text("utf-8")) if VERIFIER_CONFIG.exists() else {}
    model = saved.get("embedding_model", "all-MiniLM-L6-v2")
    kb = build_knowledge_base(DATASET_ROOT)
    embedder = get_embedder(model)
    report = {"run_id": f"setup-{uuid4().hex[:10]}", "embedding_model": model,
              "started_at": datetime.now(timezone.utc)}
    if not args.verify:
        report["counts"] = load(db, kb, embedder)
        print("loaded:", report["counts"])
        report["search_indexes"] = ensure_search_indexes(db, embedder.dimension)
        print("search indexes:", report["search_indexes"])
        wait_ready(db, [VECTOR_INDEX, SEARCH_INDEX_NAME])
    report["verification"] = verify(kb, embedder)
    print(json.dumps(report["verification"], indent=1))
    report["finished_at"] = datetime.now(timezone.utc)
    report["job_type"] = "setup_mongo"
    report["status"] = "success" if report["verification"]["phase1_vector_query"]["pass"] else "check_failed"
    db["audit_log"].insert_one(dict(report))
    print("status:", report["status"])


if __name__ == "__main__":
    main()
