"""
Embedding provider abstraction.

Tiga implementasi:
1. FastEmbedEmbedder (PRODUCTION, default) — menggunakan model multilingual
   'intfloat/multilingual-e5-small' via library `fastembed` (ONNX Runtime, BUKAN PyTorch).
   Dipilih setelah percobaan awal dengan `sentence-transformers` (PyTorch) menyebabkan
   proses OOM (out-of-memory) saat deploy ke FastAPI Cloud — PyTorch sendirian butuh
   >700MB RAM sebelum model apa pun di-load, melebihi limit memori instance production.
   `fastembed` jauh lebih ringan (~ratusan MB total termasuk runtime) karena inference-only
   via ONNX, tanpa membawa seluruh framework training PyTorch.
   Model 'multilingual-e5-small' dipilih karena:
     - Mendukung Bahasa Indonesia.
     - Ukurannya kecil & cepat di CPU.
   Catatan: model keluarga E5 butuh prefix "query: " / "passage: " pada teks sebelum
   di-embed agar kualitas retrieval optimal (bagian dari desain model E5 itu sendiri).

2. SentenceTransformerEmbedder (ALTERNATIF, lebih berat) — dipertahankan di kode untuk
   referensi/opsional dijalankan di lingkungan dengan RAM lebih longgar (mis. lokal),
   TIDAK dipakai sebagai default lagi karena masalah memori di atas.

3. FakeEmbedder (DEV/TEST ONLY) — hashing-based deterministic embedding, tidak butuh
   koneksi internet ataupun model ML. HANYA dipakai untuk smoke-testing pipeline logic
   (retrieval, filtering, agent routing) di lingkungan tanpa akses ke huggingface.co.
   TIDAK BOLEH dipakai di production karena kualitas semantiknya sangat rendah.
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod

import numpy as np


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        """Return an (n_texts, dim) array of embeddings.

        is_query=True saat meng-embed pertanyaan user (bukan chunk dokumen saat indexing) —
        beberapa model (mis. keluarga E5) butuh perlakuan/prefix berbeda antara query & passage.
        """
        raise NotImplementedError


class FastEmbedEmbedder(EmbeddingProvider):
    def __init__(self, model_name: str):
        from fastembed import TextEmbedding  # lazy import
        self.model = TextEmbedding(model_name=model_name)
        self._is_e5 = "e5" in model_name.lower()

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if self._is_e5:
            prefix = "query: " if is_query else "passage: "
            texts = [prefix + t for t in texts]
        return np.asarray(list(self.model.embed(texts)))


class SentenceTransformerEmbedder(EmbeddingProvider):
    """Alternatif yang lebih berat (PyTorch) — lihat catatan memori di atas.
    Cocok dipakai lokal, kurang cocok untuk instance cloud dengan RAM terbatas."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # lazy import
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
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

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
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
    if provider == "fastembed":
        return FastEmbedEmbedder(model_name)
    if provider == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name)
    if provider == "fake":
        return FakeEmbedder()
    raise ValueError(f"Unknown embedding provider: {provider}")
