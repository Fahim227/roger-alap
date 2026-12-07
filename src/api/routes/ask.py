from fastapi import APIRouter, Depends
from pydantic import BaseModel

from src.api.dependecies import get_query_service
from src.api.schemas import AskResponse, AskRequest
from src.pipeline.query_service import QueryService


router = APIRouter()


@router.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, service: QueryService = Depends(get_query_service)):
    return service.ask(req.question,req.disease_type, top_k=req.top_k)