from fastapi import Request
from src.pipeline.ingest_service import IngestionService
from src.pipeline.query_service import QueryService
from src.container import Container


def get_container(request: Request) -> Container:
    return request.app.state.container


def get_query_service(request: Request) -> QueryService:
    return request.app.state.container.query_service

def get_ingestion_service(request: Request) -> IngestionService:
    return request.app.state.container.ingestion_service
