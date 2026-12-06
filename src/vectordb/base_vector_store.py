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

    def __init__(self, collection: str, dim: int):
        self.collection_name = collection
        self.dim = dim

    @abstractmethod
    def add(self, docs: list[Document], embeddings: list[list[float]]):
        ...

    @abstractmethod
    def search(self, query_embedding: list[float], k: int = 4) -> list[SearchResult]:
        ...

    @abstractmethod
    def count(self) -> int:
        ...

    @abstractmethod
    def reset(self):
        ...
