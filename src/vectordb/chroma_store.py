import hashlib
import os
import chromadb
from langchain_core.documents import Document

from src.vectordb.base_vector_store import BaseVectorStore, SearchResult


class ChromaStore(BaseVectorStore):

    def __init__(self, collection_names: list[str], dim: int, path: str = "./chroma_db"):
        super().__init__(collection_names, dim)
        self.collections = {}
        self.collection_names= collection_names
        self.persist_directory = path
        self._initialize_store()

    def _initialize_store(self):

        try:
            os.makedirs(self.persist_directory,exist_ok=True)
            self.client = chromadb.PersistentClient(path=self.persist_directory)

            for collection_name in self.collection_names:
                collection = self.client.get_or_create_collection(
                    name=collection_name,
                    metadata={"hnsw:space": "cosine"}
                )

                self.collections[collection_name] = collection

            print(f"Opened collection {self.collection_names}")

        except Exception as e:
            print(f"Failed to create collection {self.collection_names} Error: {e}")
            raise

    @staticmethod
    def _doc_id(doc: Document) -> str:
        # deterministic id so re-ingesting the same chunk overwrites instead of duplicating
        key = f"{doc.metadata.get('source', '')}|{doc.metadata.get('page', '')}|{doc.page_content}"
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]

    @staticmethod
    def _clean_metadata(metadata: dict) -> dict:
        # chroma only accepts str/int/float/bool values
        return {k: v for k, v in metadata.items() if isinstance(v, (str, int, float, bool))}

    def add(self,collection_name:str, docs: list[Document], embeddings: list[list[float]]):
        if len(docs) != len(embeddings):
            raise ValueError("docs and embeddings must have same length")

        print(f"Adding {len(docs)} documents")

        ids = []
        texts = []
        all_metadata = []
        seen = set()
        vectors = []

        for doc, embedding in zip(docs, embeddings):
            doc_id = self._doc_id(doc)
            # identical chunks in one batch would make chroma reject duplicate ids
            if doc_id in seen:
                continue
            seen.add(doc_id)

            metadata = self._clean_metadata(doc.metadata)
            metadata['doc_id'] = doc_id
            metadata['content_length'] = len(doc.page_content)

            ids.append(doc_id)
            texts.append(doc.page_content)
            all_metadata.append(metadata)
            vectors.append(embedding)
        try:
            collection = self.collections[collection_name]
            collection.upsert(
                ids=ids,
                documents=texts,
                metadatas=all_metadata,
                embeddings=vectors
            )
            print(f"Upserted {len(ids)} documents")
        except Exception as e:
            print(f"Failed to add {len(ids)} documents Error: {e}")
            raise

    def search(self,collection_name:str, query_embedding: list[float], k: int = 4) -> list[SearchResult]:
        collection = self.collections[collection_name]
        result = collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        return [
            # cosine distance -> similarity
            SearchResult(text=text, score=1 - distance,distance=distance, metadata=metadata or {})
            for text, metadata, distance in zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]

    def count(self,collection_name:str) -> int:
        return self.collections[collection_name].count()

    def reset(self,collection_name:str):
        try:
            self.client.delete_collection(self.collections[collection_name])
        except Exception:
            pass  # collection did not exist
        self._initialize_store()
