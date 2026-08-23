"""
Entry point untuk membangun ulang index vector store dari nol:
  1. Parse & chunk dokumen sumber (app.services.ingest)
  2. Generate embedding untuk setiap chunk
  3. Simpan ke ChromaDB persistent store

Jalankan: python -m app.services.build_index
"""

from pathlib import Path

from app.config import settings
from app.services.embeddings import get_embedder
from app.services.ingest import build_chunks, main as run_ingest
from app.services.vectorstore import VectorStore


def build_index():
    run_ingest()  # regenerate data/chunks.jsonl from source doc

    root = Path(__file__).resolve().parents[2]
    chunks_path = root / "data" / "chunks.jsonl"

    embedder = get_embedder(settings.embedding_provider, settings.embedding_model_name, settings.voyage_api_key)
    store = VectorStore(
        persist_dir=str(root / settings.chroma_persist_dir),
        collection_name=settings.chroma_collection_name,
        embedder=embedder,
    )
    n = store.index_chunks_jsonl(chunks_path)
    print(f"Indexed {n} chunks into ChromaDB collection '{settings.chroma_collection_name}'")
    print(f"Persist dir: {root / settings.chroma_persist_dir}")


if __name__ == "__main__":
    build_index()
