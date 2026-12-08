from fastapi.params import Depends
from langchain_core.documents import Document

from src.chunking.base_chunker import BaseChunker
from src.embedding.base_embedder import BaseEmbedder

from src.vectordb.base_vector_store import BaseVectorStore


class IngestionService:

    def __init__(self,store:BaseVectorStore, embedder:BaseEmbedder,chunker: BaseChunker):
        self.store = store
        self.embedder = embedder
        self.chunker = chunker

    def ingest_request(self,collection_name: str, docs: list[Document]) -> int:
        chunks = self.chunker.chunk_documents(docs)
        chunk_vectors =  self.embedder.embed_documents([c.page_content for c in chunks])
        self.store.add(collection_name,chunks,chunk_vectors)
        return len(chunks)