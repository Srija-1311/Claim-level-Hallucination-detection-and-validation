"""Evidence store implementing the three lookup patterns over one knowledge base.

  1. lookup   exact match on normalised fact fields (product_id, attribute key) - the
              "WHERE name = 'srija'" pattern; MongoDB: find() on a B-tree index
  2. keyword  BM25 inverted index over passage text - the Lucene/Elasticsearch pattern;
              MongoDB: Atlas Search ($search)
  3. vector   cosine similarity of sentence embeddings - MongoDB: $vectorSearch

``LocalStore`` keeps everything in memory (used for offline evaluation and when MongoDB is
not configured).  ``app.retrieval.mongo_store.MongoStore`` implements the same methods
against Atlas.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Optional

import numpy as np

from app.kb.loader import KnowledgeBase
from app.kb.text_utils import tokens

RRF_K = 60


def attribute_key(name: str) -> str:
    return " ".join(sorted(set(t for t in tokens(name) if not re.match(r"^[\d.]+$", t))))


class LocalStore:
    backend = "local"

    def __init__(self, kb: KnowledgeBase, embedder=None):
        from rank_bm25 import BM25Okapi

        self.kb = kb
        self.documents = kb.documents
        self.facts = kb.facts
        self.fact_by_id = {f["fact_id"]: f for f in kb.facts}
        self.passages = kb.passages
        self.embedder = embedder
        # pattern 1: exact-key index
        self.by_attribute_key: dict[str, list[dict]] = defaultdict(list)
        for f in self.facts:
            for name in [f["attribute"]] + f.get("attribute_aliases", []):
                self.by_attribute_key[attribute_key(name)].append(f)
        # pattern 2: inverted index
        self._bm25 = BM25Okapi([tokens(p["search_text"]) or ["_"] for p in self.passages])
        # pattern 3: dense index
        self._emb = None
        if embedder is not None:
            self._emb = embedder.encode_passages([p["search_text"] for p in self.passages])
        self._bucket = np.array([p["bucket"] for p in self.passages])
        self._kind = np.array([p["kind"] for p in self.passages])
        self._doc = np.array([p["document_id"] for p in self.passages])

    # ---- pattern 1 -----------------------------------------------------------------
    def lookup(self, attribute_names: list[str], product_id: str = "IP17") -> list[dict]:
        out, seen = [], set()
        for name in attribute_names:
            for f in self.by_attribute_key.get(attribute_key(name), []):
                if f["product_id"] == product_id and f["fact_id"] not in seen:
                    seen.add(f["fact_id"])
                    out.append(f)
        return out

    # ---- pattern 2 -----------------------------------------------------------------
    def keyword_search(self, query: str, k: int = 10, bucket: Optional[str] = None,
                       kind: Optional[str] = None, doc_ids: Optional[set] = None) -> list[tuple[dict, float]]:
        scores = self._bm25.get_scores(tokens(query) or ["_"])
        return self._top(scores, k, bucket, kind, doc_ids)

    # ---- pattern 3 -----------------------------------------------------------------
    def vector_search(self, query: str, k: int = 10, bucket: Optional[str] = None,
                      kind: Optional[str] = None, doc_ids: Optional[set] = None) -> list[tuple[dict, float]]:
        if self._emb is None:
            raise RuntimeError("No embedding model configured for vector search.")
        q = self.embedder.encode_queries([query])[0]
        return self._top(self._emb @ q, k, bucket, kind, doc_ids)

    def query_embedding(self, query: str) -> np.ndarray:
        return self.embedder.encode_queries([query])[0]

    def passage_similarity(self, query_vec: np.ndarray, passage_ids: list[str]) -> dict[str, float]:
        idx = {p["passage_id"]: i for i, p in enumerate(self.passages)}
        return {pid: float(self._emb[idx[pid]] @ query_vec) for pid in passage_ids if pid in idx}

    # ---- hybrid ----------------------------------------------------------------------
    def hybrid_search(self, query: str, k: int = 10, bucket: Optional[str] = None,
                      kind: Optional[str] = None, depth: int = 50,
                      bucket_boost: Optional[dict[str, float]] = None,
                      doc_ids: Optional[set] = None) -> list[tuple[dict, float]]:
        """Reciprocal-rank fusion of keyword and vector results (no tuned weights)."""
        fused: dict[str, float] = defaultdict(float)
        by_id = {}
        lists = [self.keyword_search(query, depth, bucket, kind, doc_ids)]
        if self._emb is not None:
            lists.append(self.vector_search(query, depth, bucket, kind, doc_ids))
        for results in lists:
            for rank, (p, _) in enumerate(results):
                fused[p["passage_id"]] += 1.0 / (RRF_K + rank + 1)
                by_id[p["passage_id"]] = p
        if bucket_boost:
            for pid in fused:
                fused[pid] *= 1.0 + bucket_boost.get(by_id[pid]["bucket"], 0.0)
        ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [(by_id[pid], score) for pid, score in ranked]

    def _top(self, scores: np.ndarray, k: int, bucket: Optional[str], kind: Optional[str],
             doc_ids: Optional[set] = None):
        scores = np.asarray(scores, dtype=np.float64).copy()
        if doc_ids:
            scores[~np.isin(self._doc, list(doc_ids))] = -np.inf
        if bucket:
            scores[self._bucket != bucket] = -np.inf
        if kind:
            scores[self._kind != kind] = -np.inf
        order = np.argsort(-scores)[:k]
        return [(self.passages[i], float(scores[i])) for i in order if np.isfinite(scores[i])]
