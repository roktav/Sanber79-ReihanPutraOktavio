"""
Vector store layer di atas ChromaDB (persistent client, local disk).

Kenapa ChromaDB:
- Berjalan embedded (tanpa server terpisah) -> cocok untuk deployment sederhana
  di FastAPI Cloud tanpa perlu provision database eksternal.
- Native metadata filtering (where=...) -> dipakai untuk memfilter is_active=True
  saat retrieval normal, dan sengaja dimatikan saat kita ingin membandingkan v1.4 vs v2.0.
- Cukup untuk skala dokumen ini (puluhan-ratusan chunk); untuk skala jauh lebih besar
  bisa migrasi ke pgvector/Qdrant tanpa mengubah banyak logic RAG di atasnya.

Kita generate embedding sendiri lewat EmbeddingProvider (bukan lewat embedding_function
bawaan Chroma) supaya kontrol penuh atas model yang dipakai (multilingual) dan konsisten
antara proses indexing dan query.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import chromadb

from app.services.embeddings import EmbeddingProvider


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    score: float  # cosine similarity, 0..1 (lebih tinggi = lebih mirip)
    metadata: dict


class VectorStore:
    def __init__(self, persist_dir: str, collection_name: str, embedder: EmbeddingProvider):
        self.embedder = embedder
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def is_empty(self) -> bool:
        return self.collection.count() == 0

    def index_chunks_jsonl(self, chunks_path: Path, batch_size: int = 10) -> int:
        import time

        with chunks_path.open(encoding="utf-8") as f:
            records = [json.loads(line) for line in f]

        total = 0
        for i in range(0, len(records), batch_size):
            batch = records[i:i + batch_size]
            texts = [r["text"] for r in batch]
            embeddings = self.embedder.embed(texts, is_query=False)
            self.collection.upsert(
                ids=[r["chunk_id"] for r in batch],
                embeddings=embeddings.tolist(),
                documents=texts,
                metadatas=[_clean_metadata(r) for r in batch],
            )
            total += len(batch)
            if i + batch_size < len(records):
                time.sleep(1.0)  # jeda kecil antar-batch, hindari rate limit di free tier
        return total

    def query(
        self,
        query_text: str,
        top_k: int,
        only_active: bool = True,
    ) -> list[RetrievedChunk]:
        query_embedding = self.embedder.embed([query_text], is_query=True)[0].tolist()

        where = {"is_active": True} if only_active else None
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
        )

        chunks: list[RetrievedChunk] = []
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        for cid, doc, meta, dist in zip(ids, docs, metas, distances):
            # Chroma cosine "distance" = 1 - cosine_similarity for hnsw:space=cosine
            similarity = 1.0 - dist
            chunks.append(RetrievedChunk(chunk_id=cid, text=doc, score=similarity, metadata=meta))
        return chunks


def _clean_metadata(record: dict) -> dict:
    """Chroma metadata values must be str/int/float/bool (no None)."""
    meta = {k: v for k, v in record.items() if k != "text"}
    for k, v in list(meta.items()):
        if v is None:
            meta[k] = ""
    return meta
