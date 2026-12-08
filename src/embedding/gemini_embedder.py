from google import genai
import os
import time
from google.genai import errors, types
from src.embedding.base_embedder import BaseEmbedder
from src.utils.helpers import get_logger

BATCH_SIZE = 100
MAX_RETRIES = 5
RATE_LIMIT_WAIT_SEC = 60

log = get_logger("embedding")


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

    def _embed_batch(self, batch: list[str]) -> types.EmbedContentResponse:
        for attempt in range(MAX_RETRIES + 1):
            try:
                return self.client.models.embed_content(
                    model=self.model,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        output_dimensionality=self.dim
                    )
                )
            except errors.ClientError as e:
                if e.code != 429 or attempt == MAX_RETRIES:
                    raise
                log.warning(f"Gemini rate limit hit, waiting {RATE_LIMIT_WAIT_SEC}s (attempt {attempt + 1}/{MAX_RETRIES})")
                time.sleep(RATE_LIMIT_WAIT_SEC)

    def embed_documents(self, text: list[str]) -> list[list[float ]]:
        vectors: list[list[float]] = []

        # Gemini accepts at most 100 texts per request; the free tier also counts
        # each text toward its 100-per-minute quota, so wait and retry on 429
        for i in range(0, len(text), BATCH_SIZE):
            batch = text[i:i + BATCH_SIZE]
            result = self._embed_batch(batch)

            if not result.embeddings:
                raise ValueError("Gemini returned no embeddings")

            for embedding in result.embeddings:
                if embedding.values is None:
                    raise ValueError("Embedding values are None")

                vectors.append(embedding.values)

        return vectors

    @property
    def dimension(self) -> int:
        return self.dim

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]