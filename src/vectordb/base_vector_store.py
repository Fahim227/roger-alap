from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from langchain_core.documents import Document


@dataclass
class SearchResult:
    text: str
    score: float
    distance: float
    metadata: dict = field(default_factory=dict)


class BaseVectorStore(ABC):

    def __init__(self, collection_names: list[str], dim: int):
        self.collection_names = collection_names
        self.dim = dim

    @abstractmethod
    def add(self,collection_name:str, docs: list[Document], embeddings: list[list[float]]):
        ...

    @abstractmethod
    def search(self,collection_name:str, query_embedding: list[float], k: int = 4) -> list[SearchResult]:
        ...

    @abstractmethod
    def count(self,collection_name:str) -> int:
        ...

    @abstractmethod
    def reset(self,collection_name:str):
        ...
