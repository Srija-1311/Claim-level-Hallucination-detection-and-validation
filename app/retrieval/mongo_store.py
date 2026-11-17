"""MongoDB Atlas implementation of the evidence store (same interface as ``LocalStore``).

Collections (database MONGO_DB_NAME)
  products     one document per product (IP17)
  documents    one per source file: bucket, source entity, type, revision, path
  facts        Parameter/Value/Unit facts                 -> pattern 1, B-tree index on attribute_keys
  evidence     fact sentences + prose passages, embedded  -> pattern 2 (Atlas Search "evidence_text")
                                                             pattern 3 (Vector Search "evidence_vector")
  jobs, findings, eval_claims, audit_log                     operational records

Why one ``evidence`` collection with a ``bucket`` field instead of spec/internal/external chunk
collections: Atlas M0 allows three search indexes in total; three vector indexes would leave
none for the BM25 (Atlas Search) index the hybrid retriever needs.  A bucket pre-filter inside
$vectorSearch gives the router the same effect.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Optional

from app.config import EVIDENCE_COLLECTION, FACTS_COLLECTION, MONGO_DB_NAME, SEARCH_INDEX_NAME
from app.retrieval.store import RRF_K, attribute_key

VECTOR_INDEX = "evidence_vector"


class MongoStore:
    backend = "mongo"

    def __init__(self, kb, embedder):
        from app.services.mongo import get_client

        self.client = get_client()
        self.db = self.client[MONGO_DB_NAME]
        self.kb = kb
        self.embedder = embedder
        # the fact table is small (hundreds of rows); concept matching runs over an in-memory copy,
        # while the exact-key lookup and both searches go to Atlas
        self.documents = kb.documents
        self.facts = kb.facts
        self.fact_by_id = {f["fact_id"]: f for f in kb.facts}
        self.passages = kb.passages
        self._by_id = {p["passage_id"]: p for p in kb.passages}

    def ping(self) -> None:
        self.client.admin.command("ping")
        if self.db[EVIDENCE_COLLECTION].estimated_document_count() == 0:
            raise RuntimeError(f"'{EVIDENCE_COLLECTION}' is empty; run scripts/setup_mongo.py first.")

    # ---- pattern 1 -----------------------------------------------------------------
    def lookup(self, attribute_names: list[str], product_id: str = "IP17") -> list[dict]:
        keys = sorted({attribute_key(n) for n in attribute_names})
        cursor = self.db[FACTS_COLLECTION].find({"product_id": product_id, "attribute_keys": {"$in": keys}},
                                                {"_id": 0, "fact_id": 1})
        return [self.fact_by_id[d["fact_id"]] for d in cursor if d["fact_id"] in self.fact_by_id]

    # ---- pattern 2 -----------------------------------------------------------------
    def keyword_search(self, query: str, k: int = 10, bucket: Optional[str] = None, kind: Optional[str] = None,
                       doc_ids: Optional[set] = None) -> list[tuple[dict, float]]:
        filters = []
        if bucket:
            filters.append({"equals": {"path": "bucket", "value": bucket}})
        if kind:
            filters.append({"equals": {"path": "kind", "value": kind}})
        if doc_ids:
            filters.append({"in": {"path": "document_id", "value": sorted(doc_ids)}})
        search = {"index": SEARCH_INDEX_NAME,
                  "compound": {"must": [{"text": {"query": query, "path": "search_text"}}], "filter": filters}}
        pipeline = [{"$search": search}, {"$limit": k},
                    {"$project": {"_id": 0, "passage_id": 1, "score": {"$meta": "searchScore"}}}]
        return self._resolve(self.db[EVIDENCE_COLLECTION].aggregate(pipeline))

    # ---- pattern 3 -----------------------------------------------------------------
    def vector_search(self, query: str, k: int = 10, bucket: Optional[str] = None, kind: Optional[str] = None,
                      doc_ids: Optional[set] = None) -> list[tuple[dict, float]]:
        vec = self.embedder.encode_queries([query])[0].tolist()
        flt = {}
        if bucket:
            flt["bucket"] = {"$eq": bucket}
        if kind:
            flt["kind"] = {"$eq": kind}
        if doc_ids:
            flt["document_id"] = {"$in": sorted(doc_ids)}
        stage = {"index": VECTOR_INDEX, "path": "embedding", "queryVector": vec,
                 "numCandidates": max(100, k * 20), "limit": k}
        if flt:
            stage["filter"] = flt
        pipeline = [{"$vectorSearch": stage},
                    {"$project": {"_id": 0, "passage_id": 1, "score": {"$meta": "vectorSearchScore"}}}]
        return self._resolve(self.db[EVIDENCE_COLLECTION].aggregate(pipeline))

    def hybrid_search(self, query: str, k: int = 10, bucket: Optional[str] = None, kind: Optional[str] = None,
                      depth: int = 50, bucket_boost: Optional[dict[str, float]] = None,
                      doc_ids: Optional[set] = None) -> list[tuple[dict, float]]:
        fused: dict[str, float] = defaultdict(float)
        by_id = {}
        for results in (self.keyword_search(query, depth, bucket, kind, doc_ids),
                        self.vector_search(query, depth, bucket, kind, doc_ids)):
            for rank, (p, _) in enumerate(results):
                fused[p["passage_id"]] += 1.0 / (RRF_K + rank + 1)
                by_id[p["passage_id"]] = p
        if bucket_boost:
            for pid in fused:
                fused[pid] *= 1.0 + bucket_boost.get(by_id[pid]["bucket"], 0.0)
        ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [(by_id[pid], s) for pid, s in ranked]

    def _resolve(self, cursor) -> list[tuple[dict, float]]:
        out = []
        for d in cursor:
            p = self._by_id.get(d["passage_id"])
            if p is not None:
                out.append((p, float(d["score"])))
        return out
