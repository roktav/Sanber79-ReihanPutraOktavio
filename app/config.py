from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- LLM (Anthropic Claude) ---
    anthropic_api_key: str = ""
    claude_model: str = "claude-sonnet-4-6"

    # --- Embedding ---
    # "fastembed" (default, production, ringan/ONNX) / "sentence-transformers" (lebih berat,
    # PyTorch, opsional untuk lokal) / "fake" (khusus dev/test offline tanpa internet — lihat
    # app/services/embeddings.py). JANGAN pakai "fake" di production.
    embedding_provider: str = "fastembed"
    embedding_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    # --- Vector store ---
    chroma_persist_dir: str = "data/chroma_db"
    chroma_collection_name: str = "nusantaracare_kb"

    # --- Retrieval ---
    top_k: int = 4
    # Skor kemiripan minimum (cosine similarity, 0..1) agar chunk dianggap relevan.
    # Di bawah ini -> sistem menganggap pertanyaan out-of-scope / tidak ada di dokumen.
    similarity_threshold: float = 0.35

    # --- App ---
    app_env: str = "development"


settings = Settings()
