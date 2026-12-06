from src.embedding.base_embedder import BaseEmbedder


def _gemini_embedder(**p):
    from src.embedding.gemini_embedder import GeminiEmbedder
    return GeminiEmbedder(**p)

def _local_embedder(**p):
    from src.embedding.local_embedder import LocalEmbedder
    return LocalEmbedder(**p)

PROVIDERS = {"gemini": _gemini_embedder, "local": _local_embedder,}


def get_embedder(provider:str,**params) -> BaseEmbedder:
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown embedder provider: {provider}")
    return PROVIDERS[provider](**params)
