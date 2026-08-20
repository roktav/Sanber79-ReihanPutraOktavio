"""
Embedding provider abstraction.

Dua implementasi:
1. SentenceTransformerEmbedder (PRODUCTION, default) — menggunakan model multilingual
   'paraphrase-multilingual-MiniLM-L12-v2' via sentence-transformers. Dipilih karena:
     - Mendukung Bahasa Indonesia (dokumen sumber 100% berbahasa Indonesia).
     - Ukuran model kecil (~470MB) dan cepat di CPU, cocok untuk deployment tanpa GPU
       seperti FastAPI Cloud free/standard tier.
     - Kualitas semantic similarity cross-lingual terbukti baik untuk kasus retrieval
       dokumen kebijakan/SOP seperti ini.
   Alternatif yang dipertimbangkan: OpenAI text-embedding-3 / Voyage AI embeddings
   (kualitas lebih tinggi, tapi menambah 1 API key + biaya + dependency provider lain,
   sementara stack ini sudah cukup dengan model open-source lokal).

2. FakeEmbedder (DEV/TEST ONLY) — hashing-based deterministic embedding, tidak butuh
   koneksi internet ataupun model ML. HANYA dipakai untuk smoke-testing pipeline logic
   (retrieval, filtering, agent routing) di lingkungan tanpa akses ke huggingface.co.
   TIDAK BOLEH dipakai di production karena kualitas semantiknya sangat rendah
   (tidak benar-benar memahami makna kalimat).
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod

import numpy as np


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n_texts, dim) array of embeddings."""
        raise NotImplementedError


class SentenceTransformerEmbedder(EmbeddingProvider):
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # lazy import
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True))


class FakeEmbedder(EmbeddingProvider):
    """
    Deterministic bag-of-words hashing embedder for OFFLINE TESTING ONLY.
    Produces a sparse-ish fixed-size vector based on token hashing + simple TF weighting,
    normalized to unit length so cosine similarity behaves sanely for smoke tests.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _tokenize(self, text: str) -> list[str]:
        text = text.lower()
        return re.findall(r"[a-zà-ÿ0-9]+", text)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in self._tokenize(text):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                idx = h % self.dim
                sign = 1.0 if (h // self.dim) % 2 == 0 else -1.0
                vectors[i, idx] += sign
            norm = np.linalg.norm(vectors[i])
            if norm > 0:
                vectors[i] = vectors[i] / norm
        return vectors


def get_embedder(provider: str, model_name: str) -> EmbeddingProvider:
    if provider == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name)
    if provider == "fake":
        return FakeEmbedder()
    raise ValueError(f"Unknown embedding provider: {provider}")
