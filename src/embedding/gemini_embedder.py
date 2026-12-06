import numpy as np
from google import genai
import os
from google.genai import types
from src.embedding.base_embedder import BaseEmbedder


class GeminiEmbedder(BaseEmbedder):

    def __init__(self, model,dim):
        self.client = None
        self.model = model
        self.dim = dim
        self._load_client()

    def _load_client(self):
        self.client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"],
        )

    def embed_documents(self, text: list[str]) -> list[list[float ]]:
        result = self.client.models.embed_content(
            model=self.model,
            contents=text,
            config=types.EmbedContentConfig(
                output_dimensionality=self.dim
            )
        )
        embeddings = result.embeddings

        if embeddings is None:
            raise ValueError("Gemini returned no embeddings")

        vectors: list[list[float]] = []

        for embedding in embeddings:
            if embedding.values is None:
                raise ValueError("Embedding values are None")

            vectors.append(embedding.values)

        return vectors

    @property
    def dimension(self) -> int:
        return self.dim

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]