from functools import cached_property

from slugify import slugify

from src.api.jobs import JobStore
from src.pipeline.ingest_service import  IngestionService
from src.chunking.base_chunker import BaseChunker
from src.chunking.factory import get_chunker
from src.embedding.base_embedder import BaseEmbedder
from src.embedding.factory import get_embedder
from src.ingestion.data_loader import DataLoader
from src.llm.factory import get_llm
from src.llm.llm_client import LLmClient
from src.pipeline.query_service import QueryService
from src.prompts.prompt_templates import get_system_prompt
from src.retrieval.retriever import Retriever
from src.utils.helpers import load_config
from src.vectordb.base_vector_store import BaseVectorStore
from src.vectordb.factory import get_vector_store


class Container:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()

    # ---------- helpers ----------
    def _section(self, name: str) -> tuple[dict, dict]:
        """Return (section, params) for a config block, with a clear error if missing."""
        if name not in self.cfg:
            raise KeyError(f"config.yaml is missing the '{name}:' section")
        section = self.cfg[name]
        return section, dict(section.get("params") or {})

    @cached_property
    def get_dataloader(self) -> DataLoader:
        return  DataLoader()

    @cached_property
    def get_chunker(self) -> BaseChunker:
        c, params = self._section("chunking")
        print(f"Chunker: {c['strategy']} {params}")
        return get_chunker(c['strategy'], **params)

    @cached_property
    def get_embedder(self) -> BaseEmbedder:
        c, params = self._section("embeddings")
        print(f"Embedder: {c['provider']} {params}")
        return get_embedder(c['provider'], **params)

    @cached_property
    def get_vector_store(self) -> BaseVectorStore:
        v, params = self._section("vectordb")
        e, e_params = self._section("embeddings")
        # one collection per embedding model → switching models never mixes vectors
        all_collections_names  = []
        for collection_name in v['collections']:
            collection = collection_name
            all_collections_names.append(collection)
        print(f"Vector store: {v['provider']} {params}")
        return get_vector_store(provider=v['provider'], collection_names=all_collections_names,
                                dimension=self.get_embedder.dimension, **params)

    @cached_property
    def llm(self) -> LLmClient:
        l, params = self._section("llm")
        print(f"LLM: {l['provider']} / {params.get('model')}")
        return get_llm(l["provider"], **params)

    # ---------- composed objects (built from other dependencies) ----------
    @cached_property
    def retriever(self) -> Retriever:
        r = self.cfg.get("retrieval", {})
        return Retriever(
            vector_store=self.get_vector_store,
            embedder=self.get_embedder,
            top_k=r.get("top_k", 5),
        )

    @cached_property
    def system_prompt(self) -> str:
        persona = self.cfg.get("prompt", {}).get("persona", "dengue")
        print(f"Prompt persona: {persona}")
        return get_system_prompt(persona)

    @cached_property
    def query_service(self) -> QueryService:
        return QueryService(retriever=self.retriever, llm=self.llm,
                            system_prompt=self.system_prompt)

    @cached_property
    def ingestion_service(self) -> IngestionService:
        return  IngestionService(
            store=self.get_vector_store,
            embedder=self.get_embedder,
            chunker=self.get_chunker,
        )

    @cached_property
    def jobs(self) -> JobStore:
        return JobStore()