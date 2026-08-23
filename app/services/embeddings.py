"""
Embedding provider abstraction.

Empat implementasi:

1. VoyageEmbedder (PRODUCTION, default) — memanggil Voyage AI Embeddings API
   (model 'voyage-multilingual-2') lewat HTTP, BUKAN meng-load model ke memori proses
   kita sendiri. Ini pivot final setelah dua percobaan sebelumnya (sentence-transformers/
   PyTorch, lalu fastembed/ONNX) tetap menyebabkan OOM saat deploy ke FastAPI Cloud —
   platform ini membatasi HARD LIMIT 512MB RAM di semua tier (termasuk Pro yang berbayar,
   per beta Agustus 2026), sehingga model embedding apa pun yang di-load in-process
   (walau sudah ringan seperti ONNX) tetap berisiko melebihi batas saat digabung dengan
   overhead FastAPI + ChromaDB + Python runtime itu sendiri.
   Dengan memanggil API eksternal, memori yang dipakai proses kita untuk urusan embedding
   praktis nol — hanya butuh library HTTP client (httpx, sudah jadi dependency `anthropic`).
   Voyage dipilih (bukan OpenAI/Cohere) karena merupakan partner embedding yang
   direkomendasikan Anthropic, mendukung Bahasa Indonesia (voyage-multilingual-2), dan
   free tier-nya (50 juta token) jauh lebih dari cukup untuk skala final project ini.
   Trade-off yang disadari: menambah 1 API key baru (VOYAGE_API_KEY) dan membuat setiap
   query bergantung pada latensi + ketersediaan API eksternal — trade-off yang diterima
   demi kestabilan deployment di bawah batas memori platform.

2. FastEmbedEmbedder (ALTERNATIF, lokal, ringan) — ONNX Runtime, tanpa PyTorch. Cocok
   dijalankan lokal atau di platform dengan RAM lebih longgar dari batas FastAPI Cloud.

3. SentenceTransformerEmbedder (ALTERNATIF, lokal, paling berat) — PyTorch-based.
   Dipertahankan untuk referensi, tidak disarankan untuk deployment dengan RAM terbatas.

4. FakeEmbedder (DEV/TEST ONLY) — hashing-based deterministic embedding, offline,
   tanpa internet maupun API key. HANYA untuk smoke-testing pipeline logic.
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
        beberapa model butuh perlakuan/parameter berbeda antara query & passage/document.
        """
        raise NotImplementedError


class VoyageEmbedder(EmbeddingProvider):
    API_URL = "https://api.voyageai.com/v1/embeddings"

    def __init__(self, model_name: str, api_key: str):
        if not api_key:
            raise ValueError(
                "VOYAGE_API_KEY belum diisi. Daftar gratis di https://www.voyageai.com "
                "(free tier 50 juta token untuk model multilingual) dan isi di .env / "
                "secret environment variable di FastAPI Cloud."
            )
        self.model_name = model_name
        self.api_key = api_key

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        import time

        import httpx  # lazy import; sudah jadi dependency `anthropic`

        max_retries = 5
        for attempt in range(max_retries):
            response = httpx.post(
                self.API_URL,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "input": texts,
                    "model": self.model_name,
                    "input_type": "query" if is_query else "document",
                },
                timeout=30.0,
            )
            if response.status_code == 429 and attempt < max_retries - 1:
                # Rate limited (umum terjadi di akun baru/free tier) — tunggu lalu retry.
                retry_after = response.headers.get("retry-after")
                wait_seconds = float(retry_after) if retry_after else (2 ** attempt) * 2
                time.sleep(wait_seconds)
                continue
            response.raise_for_status()
            data = response.json()
            return np.asarray([item["embedding"] for item in data["data"]])

        raise RuntimeError("Voyage API rate limit tidak kunjung pulih setelah beberapa kali retry.")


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
    """Alternatif paling berat (PyTorch). Tidak disarankan untuk deployment dengan
    RAM terbatas — lihat catatan memori di docstring modul ini."""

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


def get_embedder(provider: str, model_name: str, voyage_api_key: str = "") -> EmbeddingProvider:
    if provider == "voyage":
        return VoyageEmbedder(model_name, voyage_api_key)
    if provider == "fastembed":
        return FastEmbedEmbedder(model_name)
    if provider == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name)
    if provider == "fake":
        return FakeEmbedder()
    raise ValueError(f"Unknown embedding provider: {provider}")
