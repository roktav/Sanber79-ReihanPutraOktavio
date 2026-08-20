from typing import Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="Pertanyaan dari user")


class SourceRef(BaseModel):
    chunk_id: str
    section_title: str
    subsection_title: str | None = None
    doc_version: str
    is_active: bool


class AskResponse(BaseModel):
    answer: str
    confidence_label: Literal["high", "medium", "low"]
    reason_code: str
    sources: list[SourceRef] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    kb_chunks_indexed: int
