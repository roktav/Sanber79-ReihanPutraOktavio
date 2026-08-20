from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- LLM (Anthropic Claude) ---
    anthropic_api_key: str = ""
    claude_model: str = "claude-sonnet-5"

    # --- Embedding ---
    # "sentence-transformers" (default, production) atau "fake" (khusus dev/test offline tanpa
    # akses internet ke HuggingFace — JANGAN dipakai di production, lihat app/services/embeddings.py)
    embedding_provider: str = "sentence-transformers"
    embedding_model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"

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
