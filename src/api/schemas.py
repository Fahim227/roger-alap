from pydantic import BaseModel, Field

from src.types.disease_types import DiseaseType


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500,
                          examples=["Which painkiller should be avoided in dengue?"])
    disease: DiseaseType
    top_k: int | None = Field(None, ge=1, le=10)


class Source(BaseModel):
    id: int
    source: str
    page: int | None = None
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


class IngestResponse(BaseModel):
    status: str
    files: list[str] = []
    message: str


class HealthResponse(BaseModel):
    status: str
    chunks_in_db: int
    llm_provider: str
    embedding_model: str

class IngestJobResponse(BaseModel):
    job_id: str
    status: str
    files: list[str]
    chunks: int = 0
    error: str | None = None