"""End-to-end validation: LLM response -> atomic claims -> findings with evidence and trust scores."""

from __future__ import annotations

import json
import logging
import time
from typing import Callable, Optional

from app.config import (
    DATASET_ROOT, EMBEDDING_MODEL_NAME, MONGO_URI, NLI_MODEL_NAME, STORE_BACKEND, VERIFIER_CONFIG,
)
from app.kb.loader import build_knowledge_base
from app.verify.claims import KBVocabulary, extract_claims
from app.kb.text_utils import tokens
from app.verify.domain import build_classifier
from app.verify.engine import Verifier, VerifierConfig
from app.verify.trust import Calibrator, claim_trust, response_summary

log = logging.getLogger(__name__)


def make_store(kb, embedder, backend: str = STORE_BACKEND):
    """'local', 'mongo', or 'auto' (MongoDB when configured and reachable, else local)."""
    from app.retrieval.store import LocalStore

    if backend in {"mongo", "auto"} and MONGO_URI:
        try:
            from app.retrieval.mongo_store import MongoStore

            store = MongoStore(kb, embedder)
            store.ping()
            return store
        except Exception as exc:  # pragma: no cover - depends on the network
            if backend == "mongo":
                raise
            log.warning("MongoDB unavailable (%s); using the in-memory store.", exc)
    return LocalStore(kb, embedder)


class Pipeline:
    def __init__(self, verifier: Verifier, calibrator: Calibrator, embedding_model: str, backend: str):
        self.verifier = verifier
        self.store = verifier.store
        self.calibrator = calibrator
        self.embedding_model = embedding_model
        self.backend = backend
        self._concept_vocab = None

    @classmethod
    def build(cls, backend: str = STORE_BACKEND, config: Optional[VerifierConfig] = None) -> "Pipeline":
        from app.retrieval.embedder import get_embedder
        from app.verify.nli import get_nli

        saved = json.loads(VERIFIER_CONFIG.read_text(encoding="utf-8")) if VERIFIER_CONFIG.exists() else {}
        model = saved.get("embedding_model", EMBEDDING_MODEL_NAME)
        kb = build_knowledge_base(DATASET_ROOT)
        embedder = get_embedder(model)
        store = make_store(kb, embedder, backend)
        classifier = build_classifier(kb, saved.get("domain_classifier", "tfidf"), embedder, store)
        cfg = config or VerifierConfig.load()
        nli_model = saved.get("nli_model", NLI_MODEL_NAME)
        verifier = Verifier(store, get_nli(nli_model), classifier, cfg)
        # isotonic calibration is stored but applied only when enabled: fitted on a dev split where the
        # verifier is almost always right, it made test-split calibration worse (ECE 0.082 -> 0.128)
        use_cal = saved.get("apply_calibration", False) and saved.get("calibration")
        cal = Calibrator(**saved["calibration"]) if use_cal else Calibrator()
        pipe = cls(verifier, cal, model, store.backend)
        pipe.nli_model = nli_model
        return pipe

    # concepts and categorical values of the KB, used to cut claims at concept boundaries
    def has_concept(self, text: str) -> bool:
        return self.vocab.has_concept(text)

    @property
    def vocab(self):
        if self._concept_vocab is None:
            self._concept_vocab = KBVocabulary(self.store.facts)
        return self._concept_vocab

    def finalize(self, finding: dict) -> dict:
        finding["raw_confidence"] = finding["confidence"]
        finding["confidence"] = round(self.calibrator(finding["confidence"]), 3)
        finding["trust_score"] = round(claim_trust(finding["verdict"], finding["confidence"]), 3)
        return finding

    def validate(self, response: str, prompt: Optional[str] = None,
                 on_finding: Optional[Callable[[dict], None]] = None) -> dict:
        started = time.time()
        claims = extract_claims(response, vocab=self.vocab)
        findings = []
        for claim in claims:
            finding = self.finalize(self.verifier.verify(claim))
            findings.append(finding)
            if on_finding:
                on_finding(finding)
        return {
            "prompt": prompt,
            "response": response,
            "claims": [c.to_dict() for c in claims],
            "findings": findings,
            "summary": response_summary(findings),
            "model_versions": {"embedding": self.embedding_model, "nli": getattr(self, "nli_model", NLI_MODEL_NAME),
                               "store": self.backend, "verifier_config": self.verifier.cfg.__dict__},
            "elapsed_seconds": round(time.time() - started, 3),
        }
