"""Domain router: which of the three buckets (product_specs, internal_departments, external_bodies)
a claim belongs to.

Trained only on knowledge-base passages (labelled by the bucket of their document), never on
evaluation claims, so the claim test set stays unseen.  Two variants:

  tfidf      TF-IDF word 1-2 grams + logistic regression (baseline)
  embedding  sentence embedding + logistic regression

Used as a soft boost on retrieval (never a hard filter) and as the domain badge when no
evidence is found.
"""

from __future__ import annotations

import re

import numpy as np

from app.kb.loader import BUCKETS

_SOURCE_SUFFIX = re.compile(r"\s*\(source:[^)]*\)\.?$")


_DOC_ID = re.compile(r"\b(?:PSP|INT|EXT|POL|PROC|QIP|TST|MFG|LOG|ENG|CMP|APR|DOC|SD)-IP17-[A-Z0-9_-]+\b")


def training_data(kb, context: bool = False) -> tuple[list[str], list[str]]:
    """Passages labelled with their document's bucket.

    context=True keeps what identifies the domain but is not in the passage body: the document's
    topic, source entity and type ("regulatory requirements | Regulatory Bodies | External Review
    Report").  Without it, an external-body fact reads "Records compliant is 441 records" and is
    indistinguishable from an internal one.  Document IDs are removed either way.
    """
    texts, labels = [], []
    for p in kb.passages:
        text = _SOURCE_SUFFIX.sub("", p["text"])
        if context:
            topic = (p.get("topic") or "").replace("_", " ")
            text = f"{topic} | {p['source_entity']} | {p.get('document_type', '')} | {p.get('heading', '')}: {text}"
        texts.append(_DOC_ID.sub(" ", text))
        labels.append(p["bucket"])
    # document titles/types carry most of the domain signal for short claims
    for d in kb.documents.values():
        texts.append(f"{d['title']} {d['document_type']} {d['topic'].replace('_', ' ')} {d['source_entity']}")
        labels.append(d["bucket"])
    return texts, labels


class DomainClassifier:
    def __init__(self, kind: str = "tfidf", embedder=None, C: float = 4.0):
        self.kind = kind
        self.embedder = embedder
        self.C = C
        self.classes_ = list(BUCKETS)

    def fit(self, texts: list[str], labels: list[str]) -> "DomainClassifier":
        from sklearn.linear_model import LogisticRegression

        self.clf = LogisticRegression(C=self.C, max_iter=2000, class_weight="balanced")
        if self.kind == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer

            self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
            X = self.vec.fit_transform(texts)
        else:
            X = self.embedder.encode_passages(texts)
        self.clf.fit(X, labels)
        self.classes_ = list(self.clf.classes_)
        return self

    def _features(self, texts: list[str]):
        if self.kind == "tfidf":
            return self.vec.transform(texts)
        return self.embedder.encode_queries(texts)

    def predict_proba(self, texts: list[str]) -> list[dict[str, float]]:
        probs = self.clf.predict_proba(self._features(texts))
        return [{c: float(p) for c, p in zip(self.classes_, row)} for row in probs]

    def predict(self, texts: list[str]) -> list[str]:
        probs = self.clf.predict_proba(self._features(texts))
        return [self.classes_[i] for i in np.argmax(probs, axis=1)]


class RetrievalRouter:
    """kNN-style router: the bucket vote of the top hybrid-search passages, weighted by fused rank."""

    def __init__(self, store, k: int = 3, smoothing: float = 0.02):   # k chosen on dev (3: 0.911, 5: 0.886, 20: 0.829)
        self.store = store
        self.k = k
        self.smoothing = smoothing
        self.classes_ = list(BUCKETS)

    def predict_proba(self, texts: list[str]) -> list[dict[str, float]]:
        out = []
        for t in texts:
            votes = {b: self.smoothing for b in self.classes_}
            for p, score in self.store.hybrid_search(t, self.k):
                votes[p["bucket"]] += score
            total = sum(votes.values())
            out.append({b: v / total for b, v in votes.items()})
        return out

    def predict(self, texts: list[str]) -> list[str]:
        return [max(p, key=p.get) for p in self.predict_proba(texts)]


class EnsembleRouter:
    """Average of the members' probabilities."""

    def __init__(self, members: list):
        self.members = members
        self.classes_ = list(BUCKETS)

    def predict_proba(self, texts: list[str]) -> list[dict[str, float]]:
        per = [m.predict_proba(texts) for m in self.members]
        return [{b: float(np.mean([p[i].get(b, 0.0) for p in per])) for b in self.classes_} for i in range(len(texts))]

    def predict(self, texts: list[str]) -> list[str]:
        return [max(p, key=p.get) for p in self.predict_proba(texts)]


ROUTER_KINDS = ("tfidf", "embedding", "tfidf_ctx", "embedding_ctx", "retrieval", "ensemble")


def build_classifier(kb, kind: str = "tfidf", embedder=None, store=None):
    """kind: tfidf | embedding (passage text only), tfidf_ctx | embedding_ctx (with document
    context), retrieval (needs ``store``), ensemble (tfidf_ctx + retrieval)."""
    if kind == "retrieval":
        return RetrievalRouter(store)
    if kind == "ensemble":
        return EnsembleRouter([build_classifier(kb, "tfidf_ctx", embedder), RetrievalRouter(store)])
    base, _, ctx = kind.partition("_")
    texts, labels = training_data(kb, context=bool(ctx))
    return DomainClassifier(base, embedder).fit(texts, labels)
