from __future__ import annotations

import hashlib
from typing import Sequence

from .interfaces import Embedder


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load_model()
        embeddings = model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=False)
        return [[float(value) for value in row] for row in embeddings]


class FakeDeterministicEmbedder(Embedder):
    def __init__(self, dimension: int = 12) -> None:
        self.dimension = dimension
        if self.dimension <= 0:
            raise ValueError("dimension must be positive")

    @property
    def model_name(self) -> str:
        return f"fake-deterministic-{self.dimension}d"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            values = []
            for index in range(self.dimension):
                byte = digest[index % len(digest)]
                values.append((byte / 255.0) * 2.0 - 1.0)
            vectors.append(values)
        return vectors
