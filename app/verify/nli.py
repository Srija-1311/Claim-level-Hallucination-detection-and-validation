"""Natural-language inference: does the evidence entail, contradict, or say nothing about a claim?"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from app.config import NLI_MODEL_NAME


class NLIModel:
    def __init__(self, name: str = NLI_MODEL_NAME):
        from sentence_transformers import CrossEncoder

        self.name = name
        self.model = CrossEncoder(name)
        id2label = {int(k): v.lower() for k, v in self.model.model.config.id2label.items()}
        self.idx = {label: i for i, label in id2label.items()}
        self._cache: dict[tuple[str, str], dict] = {}

    def predict(self, pairs: list[tuple[str, str]]) -> list[dict]:
        """pairs = [(premise/evidence, hypothesis/claim)] -> [{entailment, contradiction, neutral}]"""
        todo = [p for p in dict.fromkeys(pairs) if p not in self._cache]
        if todo:
            logits = self.model.predict(todo, batch_size=32, show_progress_bar=False)
            logits = np.atleast_2d(logits)
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            for pair, p in zip(todo, probs):
                self._cache[pair] = {label: float(p[i]) for label, i in self.idx.items()}
        return [self._cache[p] for p in pairs]


@lru_cache(maxsize=2)
def get_nli(name: str = NLI_MODEL_NAME) -> NLIModel:
    return NLIModel(name)
