from src.embedding.base_embedder import BaseEmbedder
from src.vectordb.base_vector_store import BaseVectorStore, SearchResult


class Retriever:
    def __init__(self,
        vector_store: BaseVectorStore,
        embedder: BaseEmbedder,
        top_k: int = 5,
    ):
        self.vector_store = vector_store
        self.embedder = embedder
        self.top_k = top_k


    def search(self,question: str, collection_name:str,
               top_k: int | None = None,
               min_score: float = 0.3, ) -> list[SearchResult] :
        question_vector = self.embedder.embed_query(question)
        search_results: list[SearchResult] = self.vector_store.search(collection_name,question_vector,k=top_k or self.top_k)
        return search_results