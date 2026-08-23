from contextlib import asynccontextmanager

from anthropic import Anthropic
from fastapi import FastAPI

from app.config import settings
from app.schemas import AskRequest, AskResponse, HealthResponse
from app.services import agent, rag
from app.services.build_index import build_index
from app.services.embeddings import get_embedder
from app.services.vectorstore import VectorStore

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    embedder = get_embedder(settings.embedding_provider, settings.embedding_model_name, settings.voyage_api_key)
    store = VectorStore(
        persist_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
        embedder=embedder,
    )
    if store.is_empty():
        # Auto-build saat pertama kali start (mis. deploy pertama ke FastAPI Cloud,
        # di mana data/chroma_db/ belum ada karena tidak di-commit ke repo).
        build_index()
        store = VectorStore(
            persist_dir=settings.chroma_persist_dir,
            collection_name=settings.chroma_collection_name,
            embedder=embedder,
        )
    _state["store"] = store
    _state["anthropic_client"] = Anthropic(api_key=settings.anthropic_api_key)
    yield
    _state.clear()


app = FastAPI(
    title="NusantaraCare RAG Assistant",
    description="Asisten GenAI berbasis RAG untuk Panduan Operasional Internal NusantaraCare.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    store: VectorStore = _state["store"]
    return HealthResponse(status="ok", kb_chunks_indexed=store.collection.count())


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    decision = agent.route(request.question)

    if decision.blocked:
        return AskResponse(
            answer=(
                "Maaf, saya tidak dapat memproses permintaan ini karena terindikasi "
                "berisi instruksi yang tidak sesuai. Silakan ajukan pertanyaan seputar "
                "Panduan Operasional Internal NusantaraCare."
            ),
            confidence_label="low",
            reason_code=decision.block_reason_code or "prompt_injection_detected",
            sources=[],
        )

    if not decision.likely_in_scope:
        return AskResponse(
            answer="tidak ditemukan dalam dokumen",
            confidence_label="low",
            reason_code="out_of_scope_topic",
            sources=[],
        )

    return rag.answer_question(
        question=request.question,
        decision=decision,
        store=_state["store"],
        anthropic_client=_state["anthropic_client"],
    )
