from src.chunking.base_chunker import BaseChunker
from src.chunking.recursive_chunker import RecursiveChunker


def _recursive_chunker(**p)-> BaseChunker:
    return  RecursiveChunker(**p)

STRATEGIES = {"recursive": _recursive_chunker}

def get_chunker(strategy: str,**params)-> BaseChunker:
    if strategy not in STRATEGIES:
        raise ValueError(f"Invalid provider: {strategy}")
    return STRATEGIES[strategy](**params)
