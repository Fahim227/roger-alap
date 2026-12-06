from sentence_transformers import SentenceTransformer

from src.embedding.base_embedder import BaseEmbedder


class LocalEmbedder(BaseEmbedder):

    def __init__(self, model: str = "all-MiniLM-L6-v2"):
        self.model_name = model
        self.model = SentenceTransformer(model)

    @property
    def dimension(self) -> int:
        return self.model.get_embedding_dimension()

    def embed_documents(self, text: list[str]) -> list[list[float]]:
        vectors = self.model.encode(text, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
