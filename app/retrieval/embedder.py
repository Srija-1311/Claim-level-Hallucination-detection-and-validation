"""Sentence-transformer wrapper with the query/passage prefixes each model family expects,
and an on-disk cache for passage embeddings (the KB is re-embedded only when it changes)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from app.config import REPO_ROOT

CACHE_DIR = REPO_ROOT / ".cache" / "embeddings"
BGE_INSTRUCTION = "Represent this sentence for searching relevant passages: "

_models: dict[str, "Embedder"] = {}


class Embedder:
    def __init__(self, name: str):
        from sentence_transformers import SentenceTransformer

        self.name = name
        low = name.lower()
        self.q_prefix = self.p_prefix = ""
        if "e5-" in low:
            self.q_prefix, self.p_prefix = "query: ", "passage: "
        elif "bge" in low:
            self.q_prefix = BGE_INSTRUCTION
        self.model = SentenceTransformer(name)
        self.dimension = self.model.get_sentence_embedding_dimension()

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, batch_size=64,
                                 show_progress_bar=False).astype(np.float32)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        key = hashlib.sha1((self.name + "\0" + "\0".join(texts)).encode("utf-8")).hexdigest()
        path = CACHE_DIR / f"{key}.npy"
        if path.exists():
            return np.load(path)
        emb = self._encode([self.p_prefix + t for t in texts])
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(path, emb)
        return emb

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.q_prefix + t for t in texts])


def get_embedder(name: str) -> Embedder:
    if name not in _models:
        _models[name] = Embedder(name)
    return _models[name]


def cache_path_hint() -> Path:
    return CACHE_DIR
