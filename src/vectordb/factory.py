from src.vectordb.base_vector_store import BaseVectorStore
from src.vectordb.chroma_store import ChromaStore


def _chromaVectorStore(**p):
    return  ChromaStore(**p)

PROVIDERS = {"chroma": _chromaVectorStore, }

def get_vector_store(provider:str, collection_names: list[str], dimension: int, **params) -> BaseVectorStore:
    if provider not in PROVIDERS:
        raise ValueError(f"Invalid provider {provider}")
    return  PROVIDERS[provider](collection_names=collection_names, dim=dimension, **params)
